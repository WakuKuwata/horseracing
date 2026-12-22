"""Frozen full-15-seed normalized race vs row bagging on official judgement quotes."""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts/roi_explore/pl_judged_replay_20261102.py"
spec = importlib.util.spec_from_file_location("bagging_replay_helper", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
QUERY = ROOT / "artifacts/race-bagging-20261103/fits/year_2026"
ROW = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
JUDGED = ROOT / "artifacts/pl-top3-judged-replay-20261102"
NEARPOST = ROOT / "artifacts/pl-top3-nearpost-20261102"
PLAN = ROOT / "docs/plan/race-bagging-replay-20261103.md"
ARMS = ["query_normalized", "row_normalized", "current_ens15_raw"]
CONFIG = {"candidate": "weighted77-query-bagging-normalized-v1", "seeds": list(range(1, 16)),
          "arms": ARMS, "threshold_strict_gt": 1.2,
          "primary_policy": "flat100", "secondary_policy": "budget1000",
          "normalization": "raw mean15, then divide by all started field probability sum",
          "bootstrap": {"b": 20000, "seed": 20261103, "family_policies": 2,
                        "block": "all common eligible race days"},
          "can_adopt": False, "eligible_for_verdict": False, "outcomes_previously_seen": True}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        f.write("\n")


def full_field_normalize(probabilities, ids):
    p = np.asarray(probabilities, float)
    if p.ndim != 1 or len(p) != len(ids) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Invalid full-field probabilities")
    _, group = np.unique(np.asarray(ids), return_inverse=True)
    mass = np.bincount(group, weights=p)
    return p / mass[group]


def stakes(frame, ev_column, policy):
    result = np.zeros(len(frame), dtype=np.int64)
    for positions in frame.groupby("race_id", sort=False).indices.values():
        sub = frame.iloc[positions]
        selected = sub.loc[sub[ev_column].gt(1.2)].copy()
        if policy == "budget1000":
            selected = selected.sort_values([ev_column, "horse_number", "horse_id"],
                                            ascending=[False, True, True], kind="stable").head(10)
        if selected.empty:
            continue
        amount = 100 if policy == "flat100" else 100 * (10 // len(selected))
        if policy not in ("flat100", "budget1000"):
            raise ValueError("Unknown fixed policy")
        local = {idx: i for i, idx in enumerate(sub.index)}
        for index in selected.index:
            result[np.asarray(positions)[local[index]]] = amount
    return result


def summary(frame, policy):
    out, day_stats = {}, {}
    days = sorted(frame.race_date.unique())
    for arm in ARMS:
        amounts = stakes(frame, arm + "_ev", policy)
        returns = amounts / 100 * frame.payout_yen.to_numpy(float)
        table = frame[["race_id", "race_date", "post_time"]].copy()
        table["stake"], table["returned"] = amounts, returns
        daily = table.groupby("race_date")[["stake", "returned"]].sum().reindex(days, fill_value=0)
        day_stats[arm] = daily
        race_profit = table.groupby(["post_time", "race_id"])[["stake", "returned"]].sum().sort_index()
        cum = np.r_[0., np.cumsum(race_profit.returned - race_profit.stake)]
        invested, returned = int(amounts.sum()), int(round(returns.sum()))
        out[arm] = {"n_bets": int((amounts > 0).sum()),
                    "n_hits": int(((amounts > 0) & frame.payout_yen.gt(0)).sum()),
                    "stake_yen": invested, "return_yen": returned, "profit_yen": returned - invested,
                    "roi": returned / invested if invested else None,
                    "max_drawdown_yen": int(np.max(np.maximum.accumulate(cum) - cum)),
                    "profit_with_largest_return_zero_yen": returned - invested - int(max(returns, default=0))}
        frame[arm + "_" + policy + "_stake"] = amounts
    q, r = out[ARMS[0]], out[ARMS[1]]
    q_stake = frame[ARMS[0] + "_" + policy + "_stake"].to_numpy()
    r_stake = frame[ARMS[1] + "_" + policy + "_stake"].to_numpy()
    turnover = {}
    for label, mask in (("added", (q_stake > 0) & (r_stake == 0)),
                        ("removed", (r_stake > 0) & (q_stake == 0)),
                        ("common", (q_stake > 0) & (r_stake > 0))):
        turnover[label] = {"n_bets": int(mask.sum()),
                           "n_winners": int((mask & frame.payout_yen.gt(0).to_numpy()).sum()),
                           "query_stake_yen": int(q_stake[mask].sum()),
                           "row_stake_yen": int(r_stake[mask].sum())}
    contrast = {"roi_difference": q["roi"] - r["roi"] if q["roi"] is not None and r["roi"] is not None else None,
                "profit_difference_yen": q["profit_yen"] - r["profit_yen"],
                "roi_ci95": None, "roi_family95_ci": None,
                "profit_per_race_ci95": None, "profit_per_race_family95_ci": None,
                "undefined_roi_replicates": None}
    if len(days) >= 2:
        counts = np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1 / len(days)), size=20000)
        roi_reps, profit_reps = {}, {}
        races = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
        for arm, table in day_stats.items():
            den, num = counts @ table.stake.to_numpy(), counts @ table.returned.to_numpy()
            roi_reps[arm] = np.divide(num, den, out=np.full(20000, np.nan), where=den > 0)
            profit_reps[arm] = (num - den) / (counts @ races)
        delta = roi_reps[ARMS[0]] - roi_reps[ARMS[1]]
        finite = np.isfinite(delta)
        contrast["undefined_roi_replicates"] = int((~finite).sum())
        if finite.any():
            contrast["roi_ci95"] = np.percentile(delta[finite], [2.5, 97.5]).tolist()
            contrast["roi_family95_ci"] = np.percentile(delta[finite], [1.25, 98.75]).tolist()
        pdiff = profit_reps[ARMS[0]] - profit_reps[ARMS[1]]
        contrast["profit_per_race_ci95"] = np.percentile(pdiff, [2.5, 97.5]).tolist()
        contrast["profit_per_race_family95_ci"] = np.percentile(pdiff, [1.25, 98.75]).tolist()
    return {"n_races": int(frame.race_id.nunique()), "n_days": len(days),
            "arms": out, "query_minus_row": contrast, "selection_turnover": turnover}


def folders():
    return {"query_normalized": [QUERY / f"seed_{s:02}" for s in range(1, 16)],
            "row_normalized": [ROW / f"seed_{s:02}" / "year_2026" / "weighted_baseline" for s in range(1, 16)]}


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    training_protocol = QUERY.parents[1] / "protocol.json"
    training = json.loads(training_protocol.read_text())
    for path, digest in training["input_and_source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    paths = [Path(__file__), HELPER, helper.BASE_PATH, PLAN,
             training_protocol,
             ROOT / "scripts/tests/test_race_bagging_replay_20261103.py",
             JUDGED / "judged.parquet", JUDGED / "parity.json", JUDGED / "prepare-protocol.json",
             NEARPOST / "predictions.parquet", NEARPOST / "parity.json", NEARPOST / "protocol.json"]
    for folder_list in folders().values():
        for folder in folder_list:
            receipt = json.loads((folder / "receipt.json").read_text())
            fs = json.loads((folder / "feature_spec.json").read_text())
            assert fs["training_cutoff"] < "2026-01-01"
            assert fs["train_through"] == 2025 or fs.get("trained_for_year", fs.get("target_year")) == 2026
            for name in ("model.txt", "feature_spec.json"):
                assert sha(folder / name) == receipt["hashes"][name]
            paths.extend(folder / n for n in ("model.txt", "feature_spec.json", "receipt.json"))
    write(out / "protocol.json", {"config": CONFIG,
          "input_source_model_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    print("Replay protocol frozen; new-model outcomes not scored")


def run(out):
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["config"] == CONFIG
    assert sha(out / "protocol.json") == json.loads((out / "protocol-sha256.json").read_text())["sha256"]
    for p, digest in protocol["input_source_model_sha256"].items():
        assert sha(ROOT / p) == digest, p
    frames = {"judged389": pd.read_parquet(JUDGED / "judged.parquet"),
              "nearpost21": pd.read_parquet(NEARPOST / "predictions.parquet")}
    results = {}
    for name, frame in frames.items():
        frame = frame.reset_index(drop=True)
        frame["race_date"] = frame.race_date.astype(str)
        for arm, group in folders().items():
            raw = np.mean(np.vstack([helper.model_predict(frame, folder, "binary") for folder in group]), axis=0)
            frame[arm + "_p_raw"] = raw
            frame[arm + "_p"] = full_field_normalize(raw, frame.race_id)
            frame[arm + "_ev"] = frame[arm + "_p"] * frame.odds
        frame["current_ens15_raw_ev"] = frame.current_ens15 * frame.odds
        results[name] = {policy: summary(frame, policy) for policy in ("flat100", "budget1000")}
        with (out / (name + ".parquet")).open("xb") as f:
            frame.to_parquet(f, index=False)
    write(out / "report.json", {"config": CONFIG, "cohorts": results})
    write(out / "output-sha256.json", {p.name: sha(p) for p in out.iterdir()
          if p.is_file() and p.name != "output-sha256.json" and not p.name.endswith(".log")})
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (freeze if args.action == "freeze" else run)(args.out.resolve())
