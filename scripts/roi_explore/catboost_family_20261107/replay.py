"""Replay the two native families and their fixed hybrid on frozen full fields."""
# ruff: noqa: E402 -- run fixes numerical pools before imports.
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("catboost_family_replay_run", HERE / "run.py")
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)

import numpy as np
import pandas as pd

ROOT, OUT, metrics = train.ROOT, train.OUT, train.metrics
sha, read, write = train.sha, train.read, train.write
COHORTS = ("judged389", "nearpost21")
CONFIG = {"candidate": "catboost-family-fixed-v1", "arms": list(metrics.ARMS), "contrasts": metrics.CONTRASTS,
    "cohorts": list(COHORTS), "new_fits": 0, "new_features": 0, "native_replay_predictions": 12,
    "primary_policy": "flat100", "secondary_policy": "budget1000", "strict_ev_gt": 1.2,
    "bootstrap": {"b": 4000, "seed": 20261107, "nll_contrast_family": 2, "roi_contrast_policy_family": 4},
    "hybrid": ".5*(mean3(CB p)+mean3(V p)) THEN whole-field normalization",
    "settlement": "official y_win/payout_yen; placeholder won never used",
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def source_paths():
    return [Path(__file__), ROOT / "scripts/tests/test_catboost_family_replay_20261107.py", *train.source_paths()]


def input_paths(out=OUT):
    return [p for cohort in COHORTS for p in (Path(out) / f"replay-{cohort}.parquet", train.V / f"replay-{cohort}.parquet")]


def assert_preserved_input(frame, previous):
    pd.testing.assert_frame_equal(frame, previous, check_exact=True)
    for column in previous:
        if previous[column].dtype.kind in "fc" and previous[column].to_numpy().tobytes() != frame[column].to_numpy().tobytes():
            raise ValueError("Original floating bits changed")


def official_teacher(frame):
    if (not np.isfinite(frame.payout_yen.to_numpy(float)).all() or frame.payout_yen.lt(0).any()
            or not frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all()
            or not frame.groupby("race_id").y_win.sum().eq(1).all()):
        raise ValueError("Official payout and winner teacher disagree")


def score_frame(frame, out, cohort):
    if cohort not in COHORTS:
        raise ValueError("Unregistered replay cohort")
    official_teacher(frame)
    train.validate_whole_fields(frame)
    vectors = {}
    for arm in ("baseline", "catboost"):
        vectors[arm] = []
        for seed in train.SEEDS:
            raw, probabilities = train.predict_native(frame, train.member_dir(arm, seed, 2026, out), arm)
            folder = Path(out) / "replay-predictions" / cohort / arm
            folder.mkdir(parents=True, exist_ok=True)
            pred = train.save_prediction(folder, f"seed_{seed:02}.parquet", frame, raw)
            np.testing.assert_array_equal(pred.p.to_numpy(float), probabilities)
            vectors[arm].append(probabilities)
    result = train.ensemble_frame(frame, vectors["baseline"], vectors["catboost"])
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
    metrics.validate(result)
    return result


def run(out=OUT):
    out = Path(out).resolve()
    protocol = train.verify(out)
    if train.canonical(protocol["config"]["replay"]) != train.canonical(CONFIG):
        raise ValueError("Frozen replay config differs")
    train.require_complete(out)
    reports, outputs = {}, []
    for cohort in COHORTS:
        original = pd.read_parquet(out / f"replay-{cohort}.parquet")
        assert_preserved_input(original, pd.read_parquet(train.V / f"replay-{cohort}.parquet"))
        frame = score_frame(original, out, cohort)
        reports[cohort] = {"accuracy": metrics.accuracy_pair(frame, 4000),
            "accuracy_by_year": {str(y): metrics.accuracy_pair(g.reset_index(drop=True), 4000)
                for y, g in frame.groupby(pd.to_datetime(frame.race_date).dt.year, sort=True)}, "policies": {}}
        for policy in metrics.POLICIES:
            reports[cohort]["policies"][policy], records = metrics.paired_policy(frame, policy, 4000)
            for arm, (_, ledger, races, days) in records.items():
                for suffix, data in (("bets", ledger), ("races", races), ("days", days.reset_index())):
                    path = out / f"{cohort}-{policy}-{arm}-{suffix}.parquet"
                    with path.open("xb") as stream:
                        data.to_parquet(stream, index=False)
                    outputs.append(path)
        path = out / f"{cohort}-ensemble.parquet"
        with path.open("xb") as stream:
            frame.to_parquet(stream, index=False)
        outputs.append(path)
        print(f"catboost_family_replay cohort={cohort} races={frame.race_id.nunique()}", flush=True)
    outputs += [p for p in (out / "replay-predictions").rglob("*.parquet")]
    train.verify(out)
    write(out / "replay-report.json", {"config": CONFIG, "cohorts": reports})
    write(out / "replay-output-sha256.json", {str(p.relative_to(out)): sha(p) for p in [*outputs, out / "replay-report.json"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
