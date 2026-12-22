"""Rebuild judgement-time full fields with incumbent parity, then replay fixed PL screen models."""
from __future__ import annotations

import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training import market_ev
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
BASE_PATH = ROOT / "scripts/roi_explore/odds_change_check_20261102.py"
spec = importlib.util.spec_from_file_location("pl_judged_accounting", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
CHAOS = ROOT / "artifacts/roi_explore/missed_20261004/R02_odds_drift/db_chaos.parquet"
ENS = ROOT / "artifacts/market_ev/mev-ens15-v1"
PL = ROOT / "artifacts/pl-top3-screen-20261102/fits/year_2026"
CONTROLS = ROOT / "artifacts/142-roi-policy-model-improvement/models"
PLAN = ROOT / "docs/plan/pl-judged-replay-20261102.md"
ARMS = ["pl_top3", "winner_softmax", "binary_baseline", "current_ens15"]
CONFIG = {"arms": ARMS, "seeds": [1, 2, 3], "threshold": 1.2, "stake_yen": 100,
          "parity_max_abs_ev": 1e-9, "b": 20000, "seed": 20261102, "family": 3,
          "all_outcomes_previously_seen": True, "can_adopt": False}


def softmax(raw, ids):
    _, group = np.unique(np.asarray(ids), return_inverse=True)
    maxes = np.full(group.max() + 1, -np.inf)
    np.maximum.at(maxes, group, raw)
    values = np.exp(raw - maxes[group])
    return values / np.bincount(group, weights=values)[group]


def model_predict(frame, folder, objective):
    recipe = json.loads((folder / "feature_spec.json").read_text())
    assert recipe.get("training_cutoff", "2025-12-31") < "2026-01-01"
    names, cats, maps = recipe["features"], recipe["cats"], recipe["cat_maps"]
    x = frame[names].to_numpy(dtype=np.float32, copy=True)
    cs = [frame[c].astype("string").map(maps[c]).to_numpy(dtype=np.float32, na_value=np.nan) for c in cats]
    matrix = np.column_stack([x] + cs)
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    raw = booster.predict(matrix, raw_score=True, num_threads=1)
    return expit(raw) if objective == "binary" else softmax(raw, frame.race_id)


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    current = market_ev.EnsembleMarketEvModel.load(ENS, "mev-ens15-v1")
    manifest = current.booster_manifest_for_year(2026)
    boosters, _ = current.load_members(manifest)
    members = json.loads(manifest.read_text())["members"]
    paths = [Path(__file__), BASE_PATH, PLAN, CHAOS, base.HISTORY, base.ARCHIVE, base.TIMES,
             ROOT / "scripts/tests/test_pl_judged_replay_20261102.py",
             Path(market_ev.__file__), ENS / "ensemble.spec.json", manifest,
             *[ENS / m["path"] for m in members]]
    base.write(out / "prepare-protocol.json", {"config": CONFIG,
        "inputs_and_source_sha256": {str(p.relative_to(ROOT)): base.sha(p) for p in paths}})
    d = pd.read_parquet(base.HISTORY).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    d["odds"] = d.O_J.to_numpy(float)
    d = market_ev.market_structure(d)
    chaos = pd.read_parquet(CHAOS)
    lookup = {}
    for r in chaos.loc[chaos.status.eq("active")].itertuples():
        lookup.setdefault(str(r.race_id), []).append((float(r.seconds_to_post) / 3600, json.loads(r.field_json)))
    pops = []
    for rid, group in d.groupby("race_id", sort=False):
        if group.source.iloc[0] == "CHAOS":
            matched = [field for hours, field in lookup.get(str(rid), [])
                       if abs(hours - float(group.hours.iloc[0])) < 1e-12]
            if len(matched) != 1:
                raise ValueError("Ambiguous CHAOS snapshot")
            pmap = {h["horse_id"]: h.get("popularity") for h in matched[0]}
            pops.extend(pmap.get(hid) for hid in group.horse_id)
        else:
            pops.extend(group.popularity.tolist())
    d["popularity"] = pd.to_numeric(pd.Series(pops), errors="coerce").to_numpy()
    d["popularity"] = d.popularity.fillna(d.groupby("race_id").odds.rank(method="min"))
    matrix = current.design_matrix(d)
    p = np.mean(np.vstack([b.predict(matrix, num_threads=1) for b in boosters]), axis=0)
    delta = float(np.max(np.abs(p * d.odds.to_numpy(float) - d.EVe_J.to_numpy(float))))
    if delta > 1e-9:
        raise ValueError(f"Incumbent judgement replay failed parity: {delta}")
    d["current_ens15"] = p
    settlement = base.history_frame()[["race_id", "horse_id", "payout_yen", "post_time"]]
    # The decision transform is performed on every complete field before settlement coverage is joined.
    judged = d.merge(settlement, on=["race_id", "horse_id"], how="inner", validate="one_to_one")
    assert judged.race_id.nunique() == 389 and len(judged) == 5254
    with (out / "judged.parquet").open("xb") as handle:
        judged.to_parquet(handle, index=False)
    base.write(out / "parity.json", {"races_before_settlement_filter": int(d.race_id.nunique()),
        "max_abs_incumbent_ev_difference": delta, "official_races": 389, "official_horses": 5254,
        "judged_sha256": base.sha(out / "judged.parquet")})
    print(f"judged full field restored; incumbent EV max difference {delta}")


def score(out):
    prep = json.loads((out / "prepare-protocol.json").read_text())
    assert prep["config"] == CONFIG
    for path, digest in prep["inputs_and_source_sha256"].items():
        assert base.sha(ROOT / path) == digest, path
    paths = [out / "judged.parquet", out / "parity.json", out / "prepare-protocol.json"]
    folders = {}
    for arm in ARMS[:3]:
        folders[arm] = []
        for seed in [1, 2, 3]:
            if arm == "pl_top3":
                folder = PL / f"seed_{seed:02}"
            else:
                folder = CONTROLS / f"seed_{seed:02}" / "year_2026" / ("softmax" if arm == "winner_softmax" else "baseline")
            folders[arm].append(folder)
            receipt = json.loads((folder / "receipt.json").read_text())
            for name in ("model.txt", "feature_spec.json"):
                assert base.sha(folder / name) == receipt["hashes"][name]
            paths.extend(folder / name for name in ("model.txt", "feature_spec.json", "receipt.json"))
    base.write(out / "score-protocol.json", {"config": CONFIG,
        "model_and_inputs_sha256": {str(p.relative_to(ROOT)): base.sha(p) for p in paths}})
    d = pd.read_parquet(out / "judged.parquet")
    for arm, group in folders.items():
        probabilities = [model_predict(d, folder, "binary" if arm == "binary_baseline" else "softmax") for folder in group]
        d[arm] = np.mean(np.vstack(probabilities), axis=0)
    results = {}
    days = sorted(d.race_date.unique())
    counts = np.random.default_rng(20261102).multinomial(len(days), np.full(len(days), 1 / len(days)), size=20000)
    reps, profit_reps = {}, {}
    nr = d.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
    for arm in ARMS:
        chosen = d[arm].to_numpy(float) * d.odds.to_numpy(float) > 1.2
        d[arm + "_selected"] = chosen
        s = d.loc[chosen]
        by = s.groupby("race_date").agg(n=("race_id", "size"), pay=("payout_yen", "sum")).reindex(days, fill_value=0)
        num, den = counts @ by.pay.to_numpy(), counts @ (100 * by.n.to_numpy())
        reps[arm] = np.divide(num, den, out=np.full(20000, np.nan), where=den > 0)
        profit_reps[arm] = (num - den) / (counts @ nr)
        n, ret = len(s), int(s.payout_yen.sum())
        results[arm] = {"n_bets": n, "n_hits": int(s.payout_yen.gt(0).sum()), "stake_yen": 100 * n,
                        "return_yen": ret, "profit_yen": ret - 100 * n,
                        "roi": ret / (100 * n) if n else None, "roi_interval": base.interval(reps[arm])}
    contrasts = {}
    for other in ARMS[1:]:
        delta = reps["pl_top3"] - reps[other]
        finite = delta[np.isfinite(delta)]
        contrasts[other] = {"roi_difference": (results["pl_top3"]["roi"] - results[other]["roi"])
                           if results["pl_top3"]["roi"] is not None and results[other]["roi"] is not None else None,
                           "roi_difference_interval": base.interval(delta),
                           "roi_difference_family95_interval": np.percentile(finite, [100 * .05 / 6, 100 * (1 - .05 / 6)]).tolist() if len(finite) else None,
                           "profit_difference_yen": results["pl_top3"]["profit_yen"] - results[other]["profit_yen"],
                           "profit_difference_per_race_interval": base.interval(profit_reps["pl_top3"] - profit_reps[other])}
    with (out / "predictions.parquet").open("xb") as handle:
        d.to_parquet(handle, index=False)
    base.write(out / "report.json", {"config": CONFIG, "n_races": 389, "n_days": len(days),
                                     "arms": results, "pl_minus": contrasts})
    base.write(out / "output-sha256.json", {p.name: base.sha(p) for p in out.iterdir()
                                            if p.is_file() and p.name != "output-sha256.json"})
    print(json.dumps({"arms": results, "pl_minus": contrasts}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else score)(args.out.resolve())
