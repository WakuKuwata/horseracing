"""Continuous birth-maturity replay on frozen judgement and near-post full fields."""

# ruff: noqa: E402 -- run sets native thread limits before numerical imports.
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "birth_maturity_replay_training", HERE / "run.py"
)
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT, OUT, metrics = train.ROOT, train.OUT, train.metrics
COHORTS = ("judged389", "nearpost21")
CONFIG = {
    "candidate": "birth-maturity-v1",
    "seeds": list(train.SEEDS),
    "extra_features": train.EXTRA,
    "arms": list(metrics.ARMS),
    "contrasts": metrics.CONTRASTS,
    "cohorts": list(COHORTS),
    "new_fits": 0,
    "primary_policy": "flat100",
    "secondary_policy": "budget1000",
    "strict_ev_gt": 1.2,
    "bootstrap": {
        "b": 4000,
        "seed": 20261106,
        "roi_contrast_policy_family": 4,
        "nll_contrast_family": 2,
    },
    "normalization": "mean3 raw probability FIRST then complete-field normalization",
    "settlement": "official payout per 100 yen; saved placeholder won is never used",
    "topk": "Harville lambda1 diagnostic only, complete labels; nearpost unavailable",
    "can_adopt": False,
    "eligible_for_verdict": False,
    "untouched_holdout": False,
}
sha, write = train.sha, train.write


def source_paths():
    return [
        Path(__file__),
        ROOT / "scripts/tests/test_birth_maturity_replay_20261106.py",
        *train.source_paths(),
    ]


def input_paths():
    return [
        path
        for cohort in COHORTS
        for path in (
            OUT / f"replay-{cohort}.parquet",
            train.STATIC_ROOT / f"replay-{cohort}.parquet",
        )
    ]


def assert_preserved_input(frame, previous):
    pd.testing.assert_frame_equal(frame[previous.columns], previous, check_exact=True)
    for col in previous:
        if previous[col].dtype.kind in "fc" and previous[col].to_numpy().tobytes() != frame[col].to_numpy().tobytes():
            raise ValueError("Original floating bits changed")
    if set(frame.columns) - set(previous.columns) != set(
        train.CONDITION_EXTRA + [train.PROVENANCE_COLUMN]
    ):
        raise ValueError(
            "Replay must append exactly two model inputs and the fixed provenance column"
        )
    if "race_date" in frame:
        train.validate_observation_cutoff(frame)


def predict_model(frame, folder, arm):
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text())
    spec = json.loads((folder / "feature_spec.json").read_text())
    for name in ("model.txt", "feature_spec.json"):
        if sha(folder / name) != receipt["hashes"][name]:
            raise ValueError("Replay model artifact changed")
    if arm not in metrics.ARMS:
        raise ValueError("Unregistered replay arm")
    expected = train.NUM[arm]
    if (
        spec["features"] != expected
        or spec["cats"] != train.base.CAT
        or spec["objective"] != "binary"
        or spec["feature_order"] != expected + train.base.CAT
        or spec["trained_for_year"] != 2026
        or spec["train_through"] != 2025
        or spec["training_cutoff"] >= "2026-01-01"
    ):
        raise ValueError("Replay model feature/temporal contract differs")
    matrix = train.models143.design_matrix(frame, spec["cat_maps"], expected)
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    if (
        booster.current_iteration() != 300
        or booster.num_trees() != 300
        or booster.feature_name() != expected + train.base.CAT
        or not booster.dump_model(num_iteration=1)["objective"].startswith("binary")
    ):
        raise ValueError("Replay native feature/round/objective contract differs")
    return expit(booster.predict(matrix, raw_score=True, num_threads=1))


def score_frame(frame, out):
    result = frame.copy().reset_index(drop=True)
    if train.PROVENANCE_COLUMN in result:
        train.validate_observation_cutoff(result)
    if (
        not result.y_win.eq(result.payout_yen.gt(0).astype(int)).all()
        or not result.groupby("race_id")
        .payout_yen.apply(lambda s: s.gt(0).sum() == 1)
        .all()
    ):
        raise ValueError("Official payout winner and score teacher disagree")
    for arm in metrics.ARMS:
        folders = [train.member_dir(arm, s, 2026, out) for s in train.SEEDS]
        p = np.vstack([predict_model(result, f, arm) for f in folders]).mean(axis=0)
        result[f"{arm}_p_raw"], result[f"{arm}_p"] = (
            p,
            metrics.normalize(p, result.race_id),
        )
    metrics.validate(result)
    return result


def run(out=OUT):
    out = Path(out).resolve()
    protocol = train.verify(out)
    if train.canonical(protocol["config"]["replay"]) != train.canonical(CONFIG):
        raise ValueError("Replay configuration differs")
    for path in source_paths() + input_paths():
        if str(path.relative_to(ROOT)) not in protocol["input_and_source_sha256"]:
            raise ValueError("Missing replay freeze binding")
    complete = json.loads((out / "fit-complete.json").read_text())
    expected = {
        str((train.member_dir("variant", s, y, out) / "receipt.json").relative_to(out))
        for y in train.YEARS
        for s in train.SEEDS
    }
    if complete["new_fits"] != 24 or set(complete["receipts"]) != expected:
        raise ValueError("Replay requires all24 completed candidate bodies")
    for name, digest in complete["receipts"].items():
        if sha(out / name) != digest:
            raise ValueError("Fit receipt differs from completion")
    reports, outputs = {}, []
    for cohort in COHORTS:
        original = pd.read_parquet(out / f"replay-{cohort}.parquet")
        previous = pd.read_parquet(train.STATIC_ROOT / f"replay-{cohort}.parquet")
        assert_preserved_input(original, previous)
        frame = score_frame(original, out)
        reports[cohort] = {
            "accuracy": metrics.accuracy_pair(frame, 4000),
            "accuracy_by_year": {
                str(year): metrics.accuracy_pair(group.reset_index(drop=True), 4000)
                for year, group in frame.groupby(
                    pd.to_datetime(frame.race_date).dt.year, sort=True
                )
            },
            "policies": {},
        }
        for policy in metrics.POLICIES:
            reports[cohort]["policies"][policy], records = metrics.paired_policy(
                frame, policy, 4000
            )
            for arm, (_, ledger, races, days) in records.items():
                for suffix, data in (
                    ("bets", ledger),
                    ("races", races),
                    ("days", days.reset_index()),
                ):
                    path = out / f"{cohort}-{policy}-{arm}-{suffix}.parquet"
                    with path.open("xb") as handle:
                        data.to_parquet(handle, index=False)
                    outputs.append(path)
        path = out / f"{cohort}-ensemble.parquet"
        with path.open("xb") as handle:
            frame.to_parquet(handle, index=False)
        outputs.append(path)
        print(
            f"birth_maturity_replay cohort={cohort} races={frame.race_id.nunique()}",
            flush=True,
        )
    train.verify(out)
    write(out / "replay-report.json", {"config": CONFIG, "cohorts": reports})
    write(
        out / "replay-output-sha256.json",
        {p.name: sha(p) for p in [*outputs, out / "replay-report.json"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
