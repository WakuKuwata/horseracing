"""Fixed July2026 refreshed V84 replay on frozen judgement and near-post full fields."""

# ruff: noqa: E402 -- run sets native thread limits before numerical imports.
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "quarterly_refresh_replay_training", HERE / "run.py"
)
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)

import pandas as pd

ROOT, OUT, metrics = train.ROOT, train.OUT, train.metrics
COHORTS = ("judged389", "nearpost21")
CONFIG = {
    "candidate": "quarterly-refresh-v1",
    "seeds": list(train.SEEDS),
    "new_features": 0,
    "model_snapshot": "2026-07-01 trained through actual2026-06-21; no October update",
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
        ROOT / "scripts/tests/test_quarterly_refresh_replay_20261106.py",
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
    pd.testing.assert_frame_equal(frame, previous, check_exact=True)
    for c in previous:
        if previous[c].dtype.kind in "fc" and previous[c].to_numpy().tobytes() != frame[c].to_numpy().tobytes():
            raise ValueError("Original floating bits changed")


def score_frame(frame, out, cohort):
    if (not frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all()
            or not frame.groupby("race_id").payout_yen.apply(lambda s: s.gt(0).sum() == 1).all()):
        raise ValueError("Official payout winner and score teacher disagree")
    result = train.predict_replay(cohort, frame, out)
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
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
    train.require_complete(out)
    reports, outputs = {}, []
    for cohort in COHORTS:
        original = pd.read_parquet(out / f"replay-{cohort}.parquet")
        previous = pd.read_parquet(train.STATIC_ROOT / f"replay-{cohort}.parquet")
        assert_preserved_input(original, previous)
        frame = score_frame(original, out, cohort)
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
            f"quarterly_refresh_replay cohort={cohort} races={frame.race_id.nunique()}",
            flush=True,
        )
    train.verify(out)
    write(out / "replay-report.json", {"config": CONFIG, "cohorts": reports})
    outputs += sorted((out / "replay-predictions").rglob("*.parquet"))
    write(out / "replay-output-sha256.json",
          {str(p.relative_to(out)): sha(p) for p in [*outputs, out / "replay-report.json"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
