"""Verify and serve the frozen odds-free obstacle clock and KYI overlay."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb import decode, ids
from horseracing_scrape.jrdb.layout import sed
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_obstacle_clock_study as clock
from . import stable_obstacle_idm_release as v2

v1, common, serving, ROOT = v2.v1, v2.common, v2.serving, v2.ROOT
MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-v3"
RULE = "b4562f9edb5a6f4155832c854cafa0402304f4821a8103e51ef38857845e8d92"
RECIPE = {"family": "clock_and_kyi", "clock_version": 1, "penalty": 0.025, "share": 0.65}
KYI = ("kyusha_index", "chokyo_index")
FEATURES = (*KYI, "formal_sed_finish_time", "formal_sed_passing_order")
PARENT_SHA = "8c72bdade516d21cf328828565c5ce1139eac8d1aaab3478e34a75590d83612d"
RESEARCH_SHA = "7c69e37113c83062cc7719a4855d0c520068c6c311042da6ff31684ddb342b36"
STRESS_SHA = "4af7b6fce389314f59272c2f5a9f452a848e3670c868ca29dc49fb75d4798788"
OLDER_SHA = "9f05fb3878a8ef3d5397c4a5f237fc93bd5a9d4971da6fe519d88f91d31f978e"
FILES = ("coefficients.json", "clock-history.parquet", "evaluation.json", "morning-predictions.parquet")


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _runtime_files():
    modules = (clock, clock.src, clock.src.morning, clock.src.candidate_sources, clock.ref.adjustment,
               decode, ids, sed, v2)
    paths = (Path(source).resolve() for source in (__file__, *(module.__file__ for module in modules)))
    return {str(path.relative_to(ROOT)): path for path in paths}


def _coefficients(value):
    value = np.asarray(value, dtype=float)
    common.require(value.shape == (12, 4) and np.isfinite(value).all(), "OBSTACLE_CLOCK_COEFFICIENT_CONTRACT")
    return value


def verify_release(root, release, *, directory=None):
    """Load the verified v2 parent, clock coefficients, and frozen historical clocks."""
    path = Path(directory) / "manifest.json" if directory is not None else release_path(root)
    common.require(v1._read(path, "release_sha") == release, "OBSTACLE_CLOCK_RELEASE_CHANGED")
    sources = _runtime_files()
    common.require(
        release["model"] == MODEL and release["track_code"] == 3
        and release["source"] == "jrdb" and release["features"] == list(FEATURES)
        and release["recipe"] == RULE and release["target_market_prices_used"] is False
        and set(release["files"]) == set(FILES) and set(release["code_sha"]) == set(sources),
        "OBSTACLE_CLOCK_RELEASE_CONTRACT",
    )
    for name, source in sources.items():
        common.require(common.file_sha(source) == release["code_sha"][name], "OBSTACLE_CLOCK_CODE_CHANGED")
    files = {name: v1._manifest_file(path.parent, release, name) for name in FILES}
    evidence = v1._read(files["evaluation.json"], "evaluation_sha")
    coefficients = common.read(files["coefficients.json"])
    parent = v1._read(v2.release_path(root), "release_sha")
    common.require(
        evidence["evaluation_sha"] == release["evaluation_sha"] and evidence["approved"] is True
        and evidence["parent_release_sha"] == release["parent_release_sha"] == parent["release_sha"] == PARENT_SHA
        and release["base_release_sha"] == parent["base_release_sha"]
        and release["model_year"] == parent["model_year"] and release["training_cutoff"] == parent["training_cutoff"]
        and evidence["research_sha"] == RESEARCH_SHA and evidence["stress_sha"] == STRESS_SHA
        and evidence["older_sha"] == OLDER_SHA and coefficients["rule"] == RECIPE
        and common.digest(RECIPE) == RULE and release["history_lag_days"] == clock.src.LAG_DAYS,
        "OBSTACLE_CLOCK_PARENT_CONTRACT",
    )
    v2.verify_release(root, parent)
    history = pd.read_parquet(files["clock-history.parquet"])
    _verify_history(history, release)
    return parent, _coefficients(coefficients["matrix"]), history


def _verify_history(history, release):
    common.require(
        len(history) == release["archive_rows"] and len(history) > 0
        and history.race_date.max() <= clock.src.ARCHIVE_END.isoformat()
        and not history.duplicated(["race_date", "race_id", "horse_id"]).any(),
        "OBSTACLE_CLOCK_ARCHIVE_CONTRACT",
    )


def _numeric(rows, name):
    return pd.to_numeric(rows.get(name, pd.Series(np.nan, index=rows.index)), errors="coerce").to_numpy(
        dtype=float, na_value=np.nan,
    )


def _field_shift(form, kyi, fitted):
    size = len(form)
    panel = SimpleNamespace(starts=np.array([0]), sizes=np.array([size]), races=np.zeros(size, dtype=int))
    finish, early, late, gain, finish_seen, corner_seen, course, course_seen = form.T
    inputs = np.column_stack([finish, finish_seen, course, course_seen, early, late, gain, corner_seen])
    centered = inputs - np.add.reduceat(inputs, panel.starts, axis=0) / size
    indices = clock.ref.adjustment._scale(kyi, panel)
    design = np.column_stack([centered, indices, centered[:, :1] * indices])
    return (design - np.add.reduceat(design, panel.starts, axis=0) / size) @ fitted


def apply(rows, baseline, form, fitted, *, parent_fallback=None):
    """Apply the registered overlay by field, keeping the exact parent values on fallback."""
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(
        baseline.shape == (len(rows), 3) and form.shape == (len(rows), len(clock.HALF_LIVES), 8)
        and (sizes >= 3).all() and not rows[v1.KEYS].duplicated().any()
        and np.array_equal(rows.field_size.to_numpy(dtype=int), np.repeat(sizes, sizes)),
        "OBSTACLE_CLOCK_BAD_ROSTER",
    )
    fitted = _coefficients(fitted)
    indices = np.column_stack([_numeric(rows, key) for key in KYI])
    parent_fallback = parent_fallback or {}
    p, fallback = baseline.copy(), {}
    boundaries = np.r_[0, sizes.cumsum()]
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        race = str(rows.race_id.iloc[start])
        field = slice(start, end)
        base, clocks, kyi = baseline[field], form[field, RECIPE["clock_version"]], indices[field]
        common.require(v2._valid_forecast(base), "OBSTACLE_CLOCK_BAD_PARENT_PROBABILITY")
        if race in parent_fallback:
            fallback[race] = "OBSTACLE_CLOCK_PARENT_FALLBACK"
            continue
        if not (np.isfinite(kyi) & (np.abs(kyi) <= 999.9)).all():
            fallback[race] = "OBSTACLE_CLOCK_KYI_UNAVAILABLE"
            continue
        if not np.isfinite(clocks).all():
            fallback[race] = "OBSTACLE_CLOCK_HISTORY_UNAVAILABLE"
            continue
        adjusted = v2._balanced(base, _field_shift(clocks, kyi, fitted))
        if adjusted is not None:
            adjusted = base + RECIPE["share"] * (adjusted - base)
        if adjusted is not None and v2._valid_forecast(adjusted):
            p[field] = adjusted
        else:
            fallback[race] = "OBSTACLE_CLOCK_ADJUSTMENT_INVALID"
    return p, fallback


def _production_form(root, rows, day, cutoff, archive, parent_proof):
    upper = day - timedelta(days=clock.src.LAG_DAYS)
    members = clock.src._recent_members(Path(root).resolve(), upper, cutoff)
    receipts = [clock.src.morning.reference(member) for member in members]
    common.require(receipts == parent_proof["recent_formal_sed"], "OBSTACLE_CLOCK_FORMAL_RECEIPTS_CHANGED")
    added = []
    for member in members:
        ledger = clock.src._history_frame(clock.src.sed_history(member))
        finishers = ledger.loc[ledger.track_code.eq(3) & ledger.result_status.eq("finished")]
        added.extend(clock.decode_finishers(member, clock.keys(finishers)))
    history = pd.concat([archive, clock.enrich(added)], ignore_index=True) if added else archive
    venue = _numeric(rows, "venue_code")
    distance = _numeric(rows, "distance")
    valid = np.isfinite(venue) & (venue > 0) & np.isfinite(distance) & (distance > 0)
    form = np.full((len(rows), len(clock.HALF_LIVES), 8), np.nan)
    if valid.any():
        usable = rows.loc[valid, ["horse_id", "race_date"]].assign(venue=venue[valid], distance=distance[valid])
        form[valid] = clock.project(usable, history)
    return form


def _predict(root, parent, rows, day, cutoff, fitted, archive, archive_sha, *, on_v1=None, on_v2=None):
    baseline, proof = v2.predict(root, parent, rows, day, cutoff, on_base=on_v1)
    if on_v2 is not None:
        on_v2(baseline.copy(), proof.copy())
    try:
        form = _production_form(root, rows, day, cutoff, archive, proof)
    except (ValueError, OSError):
        # A clock-only source error leaves the already verified parent usable.
        form = np.full((len(rows), len(clock.HALF_LIVES), 8), np.nan)
    values, fallback = apply(rows, baseline, form, fitted, parent_fallback=proof["fallback_races"])
    return values, {
        **proof, "parent_release_sha": parent["release_sha"], "clock_history_sha": archive_sha,
        "clock_history_lag_days": clock.src.LAG_DAYS, "clock_recipe": RULE, "kyi_inputs": list(KYI),
        "parent_fallback_races": proof["fallback_races"], "fallback_races": fallback,
        "adjusted_races": int(rows.race_id.nunique()) - len(fallback),
    }


def predict(root, release, rows, day, cutoff, *, directory=None, on_v1=None, on_v2=None):
    parent, fitted, archive = verify_release(root, release, directory=directory)
    return _predict(root, parent, rows, day, cutoff, fitted, archive,
                    release["files"]["clock-history.parquet"], on_v1=on_v1, on_v2=on_v2)


def _research_check(adoption, pins):
    registered, report, candidates = adoption.configure(pins)
    stress = clock.ref._read_input(
        clock.ref.ROOT / "stable-obstacle-idm-v2-followup-adoption-check-20261202-v1" / "report.json",
        "report_sha", pins,
    )
    older = clock.ref._read_input(
        clock.ref.ROOT / "stable-obstacle-idm-v2-followup-older-20261202-v2" / "report.json",
        "report_sha", pins,
    )
    common.require(
        report["report_sha"] == RESEARCH_SHA and stress["report_sha"] == STRESS_SHA
        and older["report_sha"] == OLDER_SHA and registered["adopted_release_sha"] == PARENT_SHA
        and stress["research_sha"] == RESEARCH_SHA and stress["v2_release_sha"] == PARENT_SHA
        and candidates[RULE] == stress["rules"][RULE] == RECIPE and registered["inputs"] == list(KYI)
        and registered["target_market_prices_used"] is False and stress["same_day_odds_used"] is False
        and all(cell[RULE][head] < 0 for source in (report, older) for cell in source["delta"].values()
                for head in v1.METRICS)
        and all(stress["results"][str(lag)][RULE]["deltas"][m] < 0 for lag in adoption.LAGS for m in v1.METRICS)
        and all(stress["results"][f"missing_{key}"][RULE]["deltas"][m] == 0 for key in KYI for m in v1.METRICS),
        "OBSTACLE_CLOCK_RESEARCH_CONTRACT",
    )
    return report, older


def _replay_morning(adoption, dataset, pins, parent, fitted, archive, archive_sha):
    publisher, study = adoption.publisher, adoption.study
    paper = dataset["original_morning_manifest"]
    manifest = publisher.rank._manifest(
        study.replay._hashed(Path(paper["path"]), paper["sha256"], pins), "jrdb-morning-dataset-v1",
    )
    saved = pd.read_parquet(v1._manifest_file(v2.release_path(ROOT).parent, parent, "morning-predictions.parquet"))
    days = sorted(saved.race_date.unique())
    raw_members = adoption._morning_raw(manifest, days)
    parts, inputs = [], {}
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = publisher.morning.build_features(day, raw_members[stamp], cutoff)
        rows = raw.loc[raw.track_code.eq(3) & raw.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable",
        ).reset_index(drop=True)
        parent_values = []
        p, proof = _predict(ROOT, parent, rows, day, cutoff, fitted, archive, archive_sha,
                            on_v2=lambda values, _: parent_values.append(values))
        common.require(not proof["fallback_races"]
                       and proof["recent_formal_sed"] == dataset["morning_form"][stamp]["formal_sed"],
                       "OBSTACLE_CLOCK_MORNING_INPUTS")
        inputs[stamp] = {"cutoff": cutoff.isoformat(), "formal_sed": proof["recent_formal_sed"],
                         "races": int(rows.race_id.nunique()), "runners": len(rows)}
        parts.append((rows, parent_values[0], p))
    rows = pd.concat([x[0] for x in parts], ignore_index=True)
    baseline, values = (np.concatenate([x[i] for x in parts]) for i in (1, 2))
    pd.testing.assert_frame_equal(rows[v1.KEYS], saved[v1.KEYS], check_exact=True)
    np.testing.assert_array_equal(baseline, saved[[f"candidate_{x}" for x in serving.PROBABILITIES]].to_numpy(float))
    settled, settlement = study.replay._outcomes(dataset, pins)
    labels = rows.merge(settled, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(labels[v1.KEYS].equals(rows[v1.KEYS]) and labels.training_eligible.all()
                   and len(labels) == 65 and labels.race_id.nunique() == 6, "OBSTACLE_CLOCK_MORNING_ROSTER")
    # The paid-place evaluator also reports prior-run groups. Those use the same signed
    # morning projection as in the research and have no bearing on model inference.
    projected = pd.read_parquet(v1._manifest_file(clock.ref.DATA, dataset, "morning-features.parquet"))
    labels = labels.merge(projected[[*v1.KEYS, "jump_starts"]], on=v1.KEYS, validate="one_to_one", sort=False)
    quality = v1._quality(labels, values, {"adopted_idm_v2": baseline})
    forecasts = rows[v1.KEYS].assign(**{
        f"{kind}_{head}": p[:, i]
        for kind, p in (("baseline", baseline), ("candidate", values))
        for i, head in enumerate(serving.PROBABILITIES)
    })
    return forecasts, quality, inputs, settlement


def prepare(output):
    """Package the frozen fit and check the new production path on the original morning cards."""
    from threadpoolctl import threadpool_limits

    from . import stable_obstacle_idm_followup_adoption_check as adoption

    with threadpool_limits(limits=1):
        return _prepare(output, adoption)


def _prepare(output, adoption):
    study, ref = adoption.study, clock.ref
    pins = {str(Path(adoption.__file__)): common.file_sha(Path(adoption.__file__))}
    research, older = _research_check(adoption, pins)
    base, _, evidence, dataset = ref._paths(pins)
    parent = ref._read_input(v2.release_path(ROOT), "release_sha", pins)
    verified_base, _, _ = v2.verify_release(ROOT, parent)
    common.require(parent["release_sha"] == PARENT_SHA and verified_base == base, "OBSTACLE_CLOCK_PARENT_CHANGED")
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    cards, _ = study.shared.verified_cards(dataset, pins)
    comparison = study._comparison_cards(dataset, pins)
    archive, lineage = clock.archive(dataset)
    fitted = _coefficients(adoption.coefficients(rows, cards, comparison, archive, base, evidence, pins, {RULE: RECIPE})[RULE])
    archive_info = {"archive_rows": len(archive)}
    _verify_history(archive, archive_info)
    store = ArtifactStore(Path(output).resolve())
    store.write_json("coefficients.json", {"rule": RECIPE, "matrix": fitted.tolist()})
    archive_path = store.write_parquet("clock-history.parquet", archive)
    forecasts, morning, receipts, settlement = _replay_morning(
        adoption, dataset, pins, parent, fitted, archive, common.file_sha(archive_path),
    )
    expected = research["reports"]["morning"][RULE]["metrics"]
    for kind, score in expected.items():
        np.testing.assert_allclose(
            [morning["metrics"][kind][m] for m in v1.METRICS],
            [score[m] for m in v1.METRICS], rtol=0, atol=1e-12,
        )
    common.require(settlement["manifest_sha"] == research["settlement_sha"], "OBSTACLE_CLOCK_SETTLEMENT_CHANGED")
    store.write_parquet("morning-predictions.parquet", forecasts)
    holdouts = {period: item[RULE] for period, item in research["reports"].items()}
    holdouts["morning"] = morning
    report = common.seal({
        "approved": True, "parent_release_sha": PARENT_SHA, "base_release_sha": base["release_sha"],
        "research_sha": RESEARCH_SHA, "stress_sha": STRESS_SHA, "older_sha": OLDER_SHA,
        "settlement_sha": settlement["manifest_sha"], "source_pins": pins,
        "history_archive_proof": lineage, "morning_inputs": receipts, "holdouts": holdouts,
        "older_holdouts": {period: item[RULE] for period, item in older["reports"].items()},
        "morning_production_scores_reproduced": True,
    }, "evaluation_sha")
    store.write_json("evaluation.json", report)
    return store.write_json("manifest.json", common.seal({
        "model": MODEL, "track_code": 3, "model_year": parent["model_year"], "source": "jrdb",
        "recipe": RULE, "features": list(FEATURES), "target_market_prices_used": False,
        "parent_release_sha": PARENT_SHA, "base_release_sha": base["release_sha"],
        "training_cutoff": parent["training_cutoff"], "evaluation_sha": report["evaluation_sha"],
        **archive_info, "history_lag_days": clock.src.LAG_DAYS,
        "code_sha": {name: common.file_sha(file) for name, file in _runtime_files().items()},
        "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
