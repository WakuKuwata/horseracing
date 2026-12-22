"""Replay the frozen obstacle blend on original morning cards and delayed SED histories."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_joint_experts_replay as experts
from .stable_v7_residual_morning_parity import _morning_raw

v1, replay, common = experts.v1, experts.replay, experts.common
SOURCE = experts.ROOT / "stable-obstacle-joint-experts-20261202-v1"
CASE_ID = "4f37e8e8"
EXTRA_DAYS = (0, 7, 14, 28)


def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, dates, dataset = replay.frozen._paths(pins)
    v1._verified_release(v1.ROOT, release)
    activation = v1.serving.obstacle_activation_path(v1.ROOT)
    active_sha = common.file_sha(activation)
    _, anchor_rule, slopes = replay._recipe(pins)
    form_seal, _ = experts.specialist("shrunk-form", experts.form, pins)
    finish_seal, _ = experts.specialist("finish-mixture", experts.finish, pins)
    selection = replay.frozen._read_input(SOURCE / "selection.json", "selection_sha", pins)
    report = replay.frozen._read_input(SOURCE / "report.json", "report_sha", pins)
    common.require(report["selection_sha"] == selection["selection_sha"], "OBSTACLE_BLEND_SELECTION")
    (code,) = (k for k in selection["rules"] if k.startswith(CASE_ID))
    rule = selection["rules"][code]
    common.require(common.digest(rule) == code, "OBSTACLE_BLEND_RULE_CHANGED")
    (form_rule,) = (r for r in form_seal["choices"] if r["id"] == rule["form"])
    (finish_rule,) = (r for r in finish_seal["chosen"] if r["id"] == rule["finish"])
    common.require(finish_rule["risk"] == "ignore", "OBSTACLE_BLEND_NOT_FINISHER_ONLY")
    coefficient = {tuple(form_rule["spec"]): np.asarray(form_seal["coefficients"][form_rule["id"]])}

    reference, saved_v1 = experts.form._morning_inputs(folder, release, dates, dataset)
    manifest_ref = dataset["original_morning_manifest"]
    manifest_path = replay._hashed(Path(manifest_ref["path"]), manifest_ref["sha256"], pins)
    manifest = publisher.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    days = sorted(reference.race_date.unique())
    members = _morning_raw(manifest, days)
    history = pd.read_parquet(v1._manifest_file(folder, release, "history.parquet"))
    blocks = {lag: [] for lag in EXTRA_DAYS}
    dropped = {lag: [] for lag in EXTRA_DAYS}

    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = publisher.morning.build_features(day, members[stamp], cutoff)
        rows = raw.loc[raw.track_code.eq(3) & raw.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        actual_history, receipts = v1.inputs.production_history(
            v1.ROOT, day, cutoff, history, archive_ready_at=datetime.fromisoformat(release["archive_ready_at"]),
        )
        common.require(receipts == dataset["morning_form"][stamp]["formal_sed"], "OBSTACLE_BLEND_MORNING_RECEIPT")
        for lag in EXTRA_DAYS:
            latest = day - timedelta(days=7 + lag)
            available = actual_history.loc[actual_history.race_date.le(latest.isoformat())]
            blocks[lag].append(v1.inputs.project(rows, available))
            dropped[lag].append(len(actual_history) - len(available))

    panels = {lag: pd.concat(parts, ignore_index=True) for lag, parts in blocks.items()}
    pd.testing.assert_frame_equal(panels[0], reference, check_exact=True)
    original = v1._read(experts.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1/report.json", "replay_sha")
    common.require(original["races"] == panels[0].race_id.nunique() == 6, "OBSTACLE_BLEND_MORNING_SCOPE")
    effective = date.fromisoformat(dates["deployment_requested_date"])
    archive, _ = v1._dataset_rows(replay.frozen.DATA, dataset)
    window, leaves, trees = experts.finish.ABILITIES[finish_rule["ability"]]
    train, tune = v1._training(archive, effective.year + 1, effective, window)
    common.require(tune.race_date.max() < min(days), "OBSTACLE_BLEND_CHRONOLOGY")
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    all_features = pd.concat(list(panels.values()), ignore_index=True)
    with threadpool_limits(limits=1):
        finish_score = experts.finish._ability(train, tune, all_features, leaves, trees)
    scores = {}
    for lag, score in zip(EXTRA_DAYS, np.split(finish_score, len(EXTRA_DAYS)), strict=True):
        features = panels[lag]
        common.require(features[v1.KEYS].equals(reference[v1.KEYS]), "OBSTACLE_BLEND_MORNING_FIELD_BINDING")
        base = v1._probabilities(model, features, spec)
        if lag == 0:
            np.testing.assert_array_equal(base, saved_v1)
        c7 = replay.apply_frozen_overlay(features, base, slopes, anchor_rule["share"], anchor_rule["family"])
        counts = v1.ranking.race.sizes_from_ids(features.race_id.to_numpy())
        finish = v1.v7._marginals(score, counts, [1., 1., 1.])
        finish = (1 - finish_rule["share"]) * c7 + finish_rule["share"] * finish
        form = experts.form._predict(features, base, c7, coefficient, [form_rule])[form_rule["id"]]
        p = rule["form_share"] * form + (1 - rule["form_share"]) * finish
        scores[lag] = (p, {"v1": base, "c7": c7})

    actual, supplement = replay._outcomes(dataset, pins)
    expected = report["reports"]["morning"][code]["metrics"]
    results = {}
    for lag, (candidate, controls) in scores.items():
        features = panels[lag]
        target = features.merge(actual, on=v1.KEYS, how="left", validate="one_to_one")
        common.require(target.training_eligible.all(), "OBSTACLE_BLEND_OFFICIAL_LABELS_INCOMPLETE")
        quality = v1._quality(target, candidate, controls)
        if lag == 0:
            for base, values in expected.items():
                for metric, value in values.items():
                    np.testing.assert_allclose(quality["metrics"][base][metric], value, atol=1e-12, rtol=0)
        results[str(lag)] = {
            "removed_history_rows_over_days": sum(dropped[lag]),
            "changed_jump_starts": int(features.jump_starts.ne(reference.jump_starts).sum()),
            "additional_zero_starts": int((features.jump_starts.eq(0) & reference.jump_starts.ne(0)).sum()),
            "delta": {base: {m: quality["metrics"]["candidate"][m] - quality["metrics"][base][m] for m in v1.METRICS}
                      for base in controls},
            "quality": quality,
        }
    common.require(common.file_sha(activation) == active_sha, "OBSTACLE_BLEND_ACTIVATION_CHANGED")
    store = ArtifactStore(output.resolve())
    return store.write_json("report.json", common.seal({
        "rule_id": code, "rule": rule, "release_sha": release["release_sha"], "source_pins": pins,
        "settlement_sha": supplement["manifest_sha"], "training_last_day": train.race_date.max(),
        "tuning_last_day": tune.race_date.max(), "original_mornings": days, "current_odds_inputs": [],
        "live_activation_file_sha": active_sha, "unchanged_known_six_races": True,
        "additional_lag_days": results,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
