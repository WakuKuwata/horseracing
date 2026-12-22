"""speed state screen replay on frozen judgement prices and saved near-post feature rows."""

# ruff: noqa: E402 -- run sets native thread limits before numerical imports.
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "speed_state_replay_training", HERE / "run.py"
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
    "candidate": "speed-state-v1",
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
        "seed": 20261104,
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
        ROOT / "scripts/tests/test_speed_state_replay_20261104.py",
        *train.source_paths(),
    ]


def input_paths():
    return [OUT / f"replay-{cohort}.parquet" for cohort in COHORTS]


def predict_model(frame, folder, arm):
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text())
    spec = json.loads((folder / "feature_spec.json").read_text())
    for name in ("model.txt", "feature_spec.json"):
        if sha(folder / name) != receipt["hashes"][name]:
            raise ValueError("Replay model artifact changed")
    expected = train.NUM[arm] if arm in train.NEW_ARMS else train.base.NUM
    if (
        spec["features"] != expected
        or spec["cats"] != train.base.CAT
        or spec["objective"] != "binary"
        or spec["training_cutoff"] >= "2026-01-01"
    ):
        raise ValueError("Replay model feature/temporal contract differs")
    matrix = train.models143.design_matrix(frame, spec["cat_maps"], expected)
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    return expit(booster.predict(matrix, raw_score=True, num_threads=1))


def score_frame(frame, out):
    result = frame.copy().reset_index(drop=True)
    if (
        not result.y_win.eq(result.payout_yen.gt(0).astype(int)).all()
        or not result.groupby("race_id")
        .payout_yen.apply(lambda s: s.gt(0).sum() == 1)
        .all()
    ):
        raise ValueError("Official payout winner and score teacher disagree")
    for arm in metrics.ARMS:
        folders = [
            Path(out) / "fits/year_2026" / arm / f"seed_{s:02}"
            if arm in train.NEW_ARMS
            else train.control_dir(s, 2026)
            for s in train.SEEDS
        ]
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
    for name, digest in complete["receipts"].items():
        if sha(out / name) != digest:
            raise ValueError("Fit receipt differs from completion")
    reports, outputs = {}, []
    for cohort in COHORTS:
        original = pd.read_parquet(out / f"replay-{cohort}.parquet")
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
            f"speed_state_replay cohort={cohort} races={frame.race_id.nunique()}",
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
