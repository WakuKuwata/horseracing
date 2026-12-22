"""Re-score the fixed obstacle experience candidate with all six settled morning fields."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.source_exclusive180.history import verify_official_file

from . import stable_obstacle_conditional_reliability as frozen

common, baseline, serving, probe = frozen.common, frozen.baseline, frozen.serving, frozen.probe
KEYS = frozen.KEYS
SOURCE = frozen.ROOT / "stable-obstacle-conditional-reliability-20261202-v1"
SUPPLEMENT = frozen.ROOT / "stable-obstacle-morning-settlement-20261202-v1"
CANDIDATE = "c7ecadf0918071c024835b706a3d5cac476604fec105875a35a66a9f0cef1a07"


def _hashed(path, expected, pins):
    found = common.file_sha(path)
    common.require(found == expected, "OBSTACLE_MORNING_RESEARCH_BYTES_CHANGED")
    pins[str(path)] = found
    return path


def _recipe(pins):
    report = frozen._read_input(SOURCE / "report.json", "report_sha", pins)
    for name, sha in report["outputs"].items():
        _hashed(SOURCE / name, sha, pins)
    reg = baseline._read(SOURCE / "registration.json", "registration_sha")
    select = baseline._read(SOURCE / "selection.json", "selection_sha")
    common.require(
        reg["registration_sha"] == select["registration_sha"] == report["registration_sha"]
        and select["selection_sha"] == report["selection_sha"]
        and reg["same_day_odds_used"] is False
        and select["by_family"]["experience"]["id"] == CANDIDATE
        and report["all_periods_improve"] == [CANDIDATE],
        "OBSTACLE_MORNING_RESEARCH_SELECTION_CHANGED",
    )
    script = Path(frozen.__file__)
    _hashed(script, reg["source_pins"][str(script)], pins)
    rule = select["by_family"]["experience"]
    common.require(common.digest({k: v for k, v in rule.items() if k != "id"}) == CANDIDATE,
                   "OBSTACLE_MORNING_RESEARCH_RULE_CHANGED")
    table = json.loads((SOURCE / "coefficients.json").read_bytes())
    (fit,) = (row for row in table if all(row[k] == rule[k] for k in ("family", "focus", "penalty")))
    return report, rule, np.asarray(fit["slopes"])


def _outcomes(dataset, pins):
    supplement = frozen._read_input(SUPPLEMENT / "manifest.json", "manifest_sha", pins)
    common.require(
        supplement["schema_version"] == "jrdb-obstacle-morning-settlement-v1"
        and supplement["parent_manifest_sha"] == dataset["manifest_sha"]
        and supplement["parent_morning_input"] == dataset["files"]["morning-features.parquet"],
        "OBSTACLE_MORNING_SETTLEMENT_PARENT_CHANGED",
    )
    evidence = supplement["official_evidence"]
    day = dt.date.fromisoformat(supplement["race_date"])
    raw = _hashed(Path(evidence["path"]), evidence["sha256"], pins)
    verified = verify_official_file(raw, day)
    common.require(
        verified.source_anchor_sha == evidence["source_anchor_sha"]
        and verified.fetched_at.isoformat() == evidence["fetched_at"],
        "OBSTACLE_MORNING_SETTLEMENT_RECEIPT_CHANGED",
    )
    name = "morning-labels.parquet"
    old = pd.read_parquet(baseline._manifest_file(frozen.DATA, dataset, name))
    actual = pd.read_parquet(_hashed(SUPPLEMENT / name, supplement["files"][name]["sha256"], pins))
    patched = actual.race_id.eq(supplement["race_id"])
    patched_rows = actual.loc[patched]
    common.require(
        actual[KEYS].equals(old[KEYS]) and actual.loc[~patched].equals(old.loc[~patched])
        and patched_rows.race_date.eq(day.isoformat()).all()
        and not old.loc[patched].training_eligible.any()
        and actual.training_eligible.all() and actual.place_training_eligible.all()
        and set(patched_rows.loc[patched_rows.place, "horse_number"]) == set(evidence["place_numbers"]),
        "OBSTACLE_MORNING_SETTLEMENT_FIELD_CHANGED",
    )
    return actual, supplement


def apply_frozen_overlay(rows, baseline_p, slopes, share, family):
    """Return the replayed forecast from keyed pre-race inputs, with no label values."""
    sizes = baseline.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    common.require(
        len(rows) == len(baseline_p) and (sizes >= 3).all()
        and not rows[KEYS].duplicated().any()
        and np.array_equal(rows.field_size.to_numpy(dtype=int), np.repeat(sizes, sizes)),
        "OBSTACLE_MORNING_OVERLAY_FIELD_INVALID",
    )
    geometry = SimpleNamespace(
        rows=rows, sizes=sizes, starts=starts, races=np.repeat(np.arange(len(sizes)), sizes), p=baseline_p,
        mass=np.diff(np.column_stack([np.zeros(len(rows)), baseline_p, np.ones(len(rows))]), axis=1),
        rows_by_size={n: starts[sizes == n, None] + np.arange(n) for n in np.unique(sizes)},
    )
    probe.Panel.check(geometry, baseline_p)
    updated = probe.Panel._balanced(geometry, frozen._design(geometry)[family] @ slopes)
    answer = baseline_p + share * (updated - baseline_p)
    probe.Panel.check(geometry, answer)
    return answer


def _score(rows, settled, base, candidate):
    joined = rows.merge(settled, on=KEYS, how="left", validate="one_to_one")
    common.require(joined[KEYS].equals(rows[KEYS]) and joined.training_eligible.all(),
                   "OBSTACLE_MORNING_SCORING_KEYS_CHANGED")
    panel = frozen._panel(joined, base)
    return frozen._score(panel, candidate, detail=True)


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, release_evidence, dataset = frozen._paths(pins)
    report, rule, slopes = _recipe(pins)
    common.require(report["release_sha"] == release["release_sha"], "OBSTACLE_MORNING_BASELINE_CHANGED")
    features = pd.read_parquet(baseline._manifest_file(frozen.DATA, dataset, "morning-features.parquet"))
    features = features.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    model = lgb.Booster(model_file=str(baseline._manifest_file(folder, release, "model.txt")))
    spec = common.read(baseline._manifest_file(folder, release, "model-inputs.json"))
    base = baseline._probabilities(model, features, spec)
    raw_hash = hashlib.sha256(base.tobytes()).hexdigest()
    common.require(raw_hash == release_evidence["morning"]["original_morning"]["output_sha256"],
                   "OBSTACLE_MORNING_BASE_FORECAST_CHANGED")
    values = apply_frozen_overlay(features, base, slopes, rule["share"], rule["family"])
    actual, settlement = _outcomes(dataset, pins)
    new_race = features.race_id.eq(settlement["race_id"]).to_numpy()
    older = _score(features.loc[~new_race].reset_index(drop=True), actual.loc[~actual.race_id.eq(settlement["race_id"])],
                   base[~new_race], values[~new_race])
    old = report["results"]["morning"]["trials"][CANDIDATE]
    common.require(older == old, "OBSTACLE_PREVIOUS_FIVE_FIELD_REPRODUCTION_CHANGED")
    results = _score(features, actual, base, values)
    additional = _score(features.loc[new_race].reset_index(drop=True), actual.loc[actual.race_id.eq(settlement["race_id"])],
                        base[new_race], values[new_race])
    forecasts = features[KEYS].assign(**{
        f"{name}_{column}": values[:, i]
        for name, values in (("v1", base), ("candidate", values))
        for i, column in enumerate(serving.PROBABILITIES)
    })
    p = store.write_parquet("predictions.parquet", forecasts)
    return store.write_json("report.json", common.seal({
        "scope": "Same sealed v1 and experience slopes. The six original pre-race fields generate both forecasts before supplemental settlement is read. Archived replay, no future live observations.",
        "baseline_release_sha": release["release_sha"], "candidate": rule, "same_day_odds_used": False,
        "parent_report_sha": report["report_sha"], "settlement_manifest_sha": settlement["manifest_sha"],
        "races": features.race_id.nunique(), "runners": len(features), "days": features.race_date.nunique(),
        "v1_values_sha256": raw_hash, "prior_five_fields": older,
        "additional_field": {"race_id": settlement["race_id"], "day": settlement["race_date"],
                             "runners": int(new_race.sum()), "paid_places": len(settlement["official_evidence"]["place_numbers"]),
                             "delta": additional["delta"]},
        "all_six_fields": results, "source_pins": pins,
        "outputs": {p.name: common.file_sha(p)},
    }, "replay_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
