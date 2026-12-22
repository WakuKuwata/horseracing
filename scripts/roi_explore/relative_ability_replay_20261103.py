"""Frozen three-seed relative-ability replay on common official judgement inputs."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


METRIC_SOURCE = ROOT / "scripts/roi_explore/race_bagging_replay_20261103.py"
metrics = module("relative_replay_metrics", METRIC_SOURCE)
FEATURE_SOURCE = ROOT / "scripts/roi_explore/relative_ability_screen_20261103/features.py"
features = module("relative_replay_features", FEATURE_SOURCE)
TRAIN = ROOT / "artifacts/relative-ability-screen-20261103"
ROW = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
OLD_REPLAY = ROOT / "artifacts/race-bagging-replay-20261103"
PLAN = ROOT / "docs/plan/roi-next-methods-20261103.md"
SEEDS = (1, 2, 3)
ARMS = ["relative3_normalized", "weighted3_normalized", "weighted15_normalized", "current_ens15_raw"]
CONFIG = {"candidate": "relative-ability-six-screen-v1", "seeds": SEEDS,
          "arms": ARMS, "extra_features": features.EXTRA,
          "primary_policy": "flat100", "secondary_policy": "budget1000",
          "primary_contrast": ARMS[:2], "threshold_strict_gt": 1.2,
          "bootstrap": {"b": 20000, "seed": 20261103, "family_policies": 2},
          "can_adopt": False, "eligible_for_verdict": False, "outcomes_previously_seen": True}
# Reuse the already-tested evaluator; its first two arms define the paired contrast.
# Only this imported module instance is configured; no frozen source is modified.
metrics.ARMS = ARMS
sha, write = metrics.sha, metrics.write


def folders():
    return {ARMS[0]: [TRAIN / "fits/year_2026" / f"seed_{s:02}" for s in SEEDS],
            ARMS[1]: [ROW / f"seed_{s:02}" / "year_2026/weighted_baseline" for s in SEEDS]}


def add_relative(frame):
    extra = features.relative_features(frame)
    if not extra[["race_id", "horse_id"]].equals(frame[["race_id", "horse_id"]]):
        raise ValueError("Relative features changed starter order")
    if set(features.EXTRA).intersection(frame.columns):
        raise ValueError("Refuse to overwrite relative features")
    result = frame.copy()
    result[features.EXTRA] = extra[features.EXTRA]
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
    return result


def freeze(out):
    # Inspect dependencies before creating the output directory so missing fits
    # cannot leave a partially frozen protocol that looks ready to score.
    paths = [Path(__file__), FEATURE_SOURCE, METRIC_SOURCE, metrics.HELPER,
             metrics.helper.BASE_PATH, PLAN,
             ROOT / "scripts/tests/test_relative_ability_replay_20261103.py",
             TRAIN / "protocol.json", TRAIN / "protocol-sha256.json",
             OLD_REPLAY / "protocol.json", OLD_REPLAY / "output-sha256.json",
             OLD_REPLAY / "independent-audit.json"]
    training = json.loads((TRAIN / "protocol.json").read_text())
    assert sha(TRAIN / "protocol.json") == json.loads((TRAIN / "protocol-sha256.json").read_text())["sha256"]
    for path, digest in training["input_and_source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    old = json.loads((OLD_REPLAY / "output-sha256.json").read_text())
    for path, digest in old.items():
        assert sha(OLD_REPLAY / path) == digest, path
    for cohort, source in (("judged389", metrics.JUDGED / "judged.parquet"),
                           ("nearpost21", metrics.NEARPOST / "predictions.parquet")):
        paths.extend([source, OLD_REPLAY / f"{cohort}.parquet"])
    for arm, fs_list in folders().items():
        for folder in fs_list:
            receipt = json.loads((folder / "receipt.json").read_text())
            spec = json.loads((folder / "feature_spec.json").read_text())
            assert spec["training_cutoff"] < "2026-01-01"
            for name in ("model.txt", "feature_spec.json"):
                assert sha(folder / name) == receipt["hashes"][name]
            if arm == ARMS[0]:
                assert spec["features"][-6:] == features.EXTRA
            paths.extend(folder / n for n in ("model.txt", "feature_spec.json", "receipt.json"))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", {"config": CONFIG,
          "input_source_model_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    print("Relative-ability replay frozen; candidate outcomes not scored")


def run(out):
    protocol = json.loads((out / "protocol.json").read_text())
    assert json.dumps(protocol["config"], sort_keys=True) == json.dumps(CONFIG, sort_keys=True)
    assert sha(out / "protocol.json") == json.loads((out / "protocol-sha256.json").read_text())["sha256"]
    for path, digest in protocol["input_source_model_sha256"].items():
        assert sha(ROOT / path) == digest, path
    frames = {"judged389": pd.read_parquet(metrics.JUDGED / "judged.parquet"),
              "nearpost21": pd.read_parquet(metrics.NEARPOST / "predictions.parquet")}
    reports = {}
    for cohort, original in frames.items():
        original = original.reset_index(drop=True)
        reference = pd.read_parquet(OLD_REPLAY / f"{cohort}.parquet")
        pd.testing.assert_frame_equal(reference[original.columns], original, check_exact=True)
        frame = add_relative(original)
        frame["race_date"] = frame.race_date.astype(str)
        for arm, fs_list in folders().items():
            probabilities = np.vstack([metrics.helper.model_predict(frame, f, "binary") for f in fs_list])
            raw = probabilities.mean(axis=0)
            frame[arm + "_p_raw"] = raw
            frame[arm + "_p"] = metrics.full_field_normalize(raw, frame.race_id)
            frame[arm + "_ev"] = frame[arm + "_p"] * frame.odds
        frame[ARMS[2] + "_p"] = reference.row_normalized_p.to_numpy()
        frame[ARMS[2] + "_ev"] = frame[ARMS[2] + "_p"] * frame.odds
        frame["current_ens15_raw_ev"] = frame.current_ens15 * frame.odds
        policies = {p: metrics.summary(frame, p) for p in ("flat100", "budget1000")}
        # The reused evaluator's historical label is renamed to the actual arms.
        for report in policies.values():
            report["candidate_minus_control"] = report.pop("query_minus_row")
        reports[cohort] = policies
        with (out / f"{cohort}.parquet").open("xb") as f:
            frame.to_parquet(f, index=False)
    write(out / "report.json", {"config": CONFIG, "cohorts": reports})
    write(out / "output-sha256.json", {p.name: sha(p) for p in out.iterdir()
          if p.is_file() and p.name != "output-sha256.json" and not p.name.endswith(".log")})
    print(json.dumps(reports, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.action == "freeze" else run)(args.out.resolve())
