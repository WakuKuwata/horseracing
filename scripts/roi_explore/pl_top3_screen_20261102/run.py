"""Frozen 3-seed/8-year market-feature PL top-3 screen; never production."""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE_PATH = ROOT / "scripts/roi_explore/roi_improvement_142/models.py"
_spec = importlib.util.spec_from_file_location("_pl_top3_base142", BASE_PATH)
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
CONTROLS = ROOT / "artifacts/142-roi-policy-model-improvement/models"
OUT = ROOT / "artifacts/pl-top3-screen-20261102"
WEIGHTS = (1.0, .5, .25)
YEARS = tuple(range(2019, 2027))
SEEDS = (1, 2, 3)
CONFIG = {
    "candidate": "market77-pl-top3-screen-v1", "years": YEARS, "seeds": SEEDS,
    "stage_weights": WEIGHTS, "rounds": 300, "from": "2007-01-01", "through": base.UPPER,
    "hessian": "sum_stage weight * max(2*p*(1-p),1e-8)",
    "features": base.FEATURES, "params": base.BASE_PARAMS,
    "bagging_fraction": 1.0, "bagging_freq": 0, "sample_weight": None,
    "label_policy": "unique finished positive integer rank; stop at first ambiguous/missing stage",
    "primary_policy": "all p_mean3 * closing_odds > 1.2, 100 yen each",
    "secondary_policy": "same threshold; 1000 yen/race, max10, equal floor allocation",
    "contrasts": ["pl_top3-minus-winner_softmax", "pl_top3-minus-binary_baseline"],
    "bootstrap": {"b": 4000, "seed": 20261102, "block": "all eligible race days",
                  "family": 2, "interval": "97.5% per contrast, Bonferroni family95%"},
    "untouched_holdout": False, "can_adopt": False, "eligible_for_verdict": False,
    "settlement": "closing_odds_proxy; NOT historical decision-price execution profit",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def stage_plan(labels, counts, weights=WEIGHTS):
    """Plan only training loss rows; late-stage ties keep all earlier valid stages."""
    counts = np.asarray(counts, int)
    if counts.sum() != len(labels):
        raise ValueError("label/group size mismatch")
    order = pd.to_numeric(labels.finish_order, errors="coerce").to_numpy(float)
    status = labels.result_status.astype(str).to_numpy()
    valid = np.isfinite(order) & (order > 0) & (order == np.floor(order)) & (status == "finished")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    stage_indices, stage_counts, stage_targets = [[] for _ in weights], [[] for _ in weights], [[] for _ in weights]
    for start, size in zip(starts, counts, strict=True):
        remaining = np.arange(start, start + size)
        for stage in range(len(weights)):
            if len(remaining) < 2:
                break
            target = remaining[valid[remaining] & (order[remaining] == stage + 1)]
            if len(target) != 1:
                break
            stage_indices[stage].extend(remaining.tolist())
            stage_counts[stage].append(len(remaining))
            stage_targets[stage].extend((remaining == target[0]).astype(float).tolist())
            remaining = remaining[remaining != target[0]]
    return [(np.asarray(idx, int), np.asarray(ns, int), np.asarray(y, float), float(weight))
            for idx, ns, y, weight in zip(stage_indices, stage_counts, stage_targets, weights, strict=True)]


def derivatives(raw, plan):
    gradient = np.zeros(len(raw), float)
    hessian = np.zeros(len(raw), float)
    for idx, counts, target, weight in plan:
        if not len(idx):
            continue
        p = base.race_softmax(np.asarray(raw)[idx], counts)
        gradient[idx] += weight * (p - target)
        hessian[idx] += weight * np.maximum(2 * p * (1 - p), 1e-8)
    return gradient, np.maximum(hessian, 1e-8)


def loss(raw, plan):
    total = 0.
    for idx, counts, target, weight in plan:
        if len(idx):
            p = base.race_softmax(np.asarray(raw)[idx], counts)
            total -= weight * float(np.sum(target * np.log(p)))
    return total


def training_labels(train, year):
    labels = pd.read_parquet(ROWS, columns=["race_id", "horse_id", "race_date", "finish_order", "result_status"],
                             filters=[("race_date", ">=", base.LOWER), ("race_date", "<=", f"{year - 1}-12-31")])
    labels = labels.loc[labels.race_date.between(base.LOWER, f"{year - 1}-12-31")]
    merged = train[["race_id", "horse_id", "race_date"]].merge(
        labels, on=["race_id", "horse_id"], how="left", validate="one_to_one", suffixes=("", "_label"))
    if merged.result_status.isna().any() or not merged.race_date.eq(merged.race_date_label).all():
        raise ValueError("Label key/date/coverage mismatch")
    if not merged.race_date.lt(f"{year}-01-01").all():
        raise ValueError("Future PL label")
    return merged[["finish_order", "result_status"]]


def control_dir(seed, year, arm):
    return CONTROLS / f"seed_{seed:02}" / f"year_{year}" / arm


def freeze():
    OUT.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROWS, BASE_PATH, Path(base.legacy.__file__),
             ROOT / "scripts/tests/test_pl_top3_screen_20261102.py",
             ROOT / "docs/plan/pl-top3-screen-20261102.md"]
    for seed in SEEDS:
        for year in YEARS:
            for arm in ("baseline", "softmax"):
                folder = control_dir(seed, year, arm)
                receipt = json.loads((folder / "receipt.json").read_text())
                for name, digest in receipt["hashes"].items():
                    if sha(folder / name) != digest:
                        raise ValueError("Control artifact hash mismatch")
                paths.extend(folder / name for name in ("receipt.json", "model.txt", "predictions.parquet", "feature_spec.json"))
    write(OUT / "protocol.json", {"config": CONFIG,
          "inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    print("PL protocol frozen; candidate not fitted or scored", flush=True)


def verify():
    if sha(OUT / "protocol.json") != json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]:
        raise ValueError("Protocol changed")
    proto = json.loads((OUT / "protocol.json").read_text())
    if canonical(proto["config"]) != canonical(CONFIG):
        raise ValueError("Recipe changed")
    for path, digest in proto["inputs_and_source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Input changed: {path}")
    return proto


def fit_year(year):
    started = time.monotonic()
    d = base.read_rows(ROWS)
    train = d.loc[d.year.lt(year)].reset_index(drop=True)
    target = d.loc[d.year.eq(year)].reset_index(drop=True)
    assert train.race_date.max() < target.race_date.min()
    maps = base.category_maps(train)
    xtr, xte = base.design_matrix(train, maps), base.design_matrix(target, maps)
    _, counts = base.segments(train.race_id)
    _, target_counts = base.segments(target.race_id)
    labels = training_labels(train, year)
    plan = stage_plan(labels, counts)
    # Baseline guarantees every training race has one winner; PL must keep stage1 exactly.
    assert np.array_equal(plan[0][0], np.arange(len(train)))
    assert np.array_equal(plan[0][2], train.won.to_numpy(float))
    receipts = []
    for seed in SEEDS:
        output = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}"
        if output.exists():
            raise FileExistsError(output)
        for arm in ("baseline", "softmax"):
            fs = json.loads((control_dir(seed, year, arm) / "feature_spec.json").read_text())
            if fs["features"] != base.NUM or fs["cats"] != base.CAT or fs["cat_maps"] != maps:
                raise ValueError("Control categories/features differ")
            cp = pd.read_parquet(control_dir(seed, year, arm) / "predictions.parquet")
            if not cp[["race_id", "horse_id", "race_date", "year"]].equals(target[["race_id", "horse_id", "race_date", "year"]]):
                raise ValueError("Control target keys differ")
        output.mkdir(parents=True)
        fit_started = time.monotonic()
        params = dict(base.BASE_PARAMS, seed=seed, objective=lambda raw, ds: derivatives(raw, plan),
                      metric="None", bagging_fraction=1., bagging_freq=0, boost_from_average=False)
        ds = lgb.Dataset(xtr, train.won.to_numpy(float),
                         categorical_feature=list(range(len(base.NUM), len(base.FEATURES))), feature_name=base.FEATURES)
        booster = lgb.train(params, ds, num_boost_round=300)
        raw = booster.predict(xte, raw_score=True, num_threads=1)
        p = base.race_softmax(raw, target_counts)
        booster.save_model(str(output / "model.txt"))
        loaded = lgb.Booster(model_file=str(output / "model.txt"))
        check = loaded.predict(xte, raw_score=True, num_threads=1)
        np.testing.assert_allclose(raw, check, atol=1e-12, rtol=0)
        pred = target[["race_id", "horse_id", "horse_number", "race_date", "year", "odds", "won", "field_size"]].copy()
        pred["p"] = p
        pred.to_parquet(output / "predictions.parquet", index=False)
        write(output / "feature_spec.json", {"features": base.NUM, "cats": base.CAT, "cat_maps": maps,
              "objective": "PL top3", "stage_weights": WEIGHTS, "training_cutoff": str(train.race_date.max()),
              "target_year": year, "params": {k: v for k, v in params.items() if k != "objective"}})
        receipt = {"year": year, "seed": seed, "train_rows": len(train), "target_rows": len(target),
                   "training_cutoff": str(train.race_date.max()), "rounds": 300,
                   "stage_races": [len(x[1]) for x in plan], "elapsed_s": time.monotonic() - fit_started,
                   "roundtrip_max_abs_difference": float(np.max(np.abs(raw - check))),
                   "hashes": {name: sha(output / name) for name in ("model.txt", "feature_spec.json", "predictions.parquet")}}
        write(output / "receipt.json", receipt)
        receipts.append(receipt)
        print(f"PL year={year} seed={seed} elapsed={receipt['elapsed_s']:.1f}s", flush=True)
    return {"year": year, "elapsed_s": time.monotonic() - started, "fits": receipts}


def fit_all():
    verify()
    started = time.monotonic()
    result = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fit_year, y) for y in YEARS]
        for future in as_completed(futures):
            result.append(future.result())
    verify()
    write(OUT / "fit-complete.json", {"years": sorted(result, key=lambda x: x["year"]),
          "elapsed_s": time.monotonic() - started, "new_fits": 24})


def mean_predictions(year, arm):
    vectors, reference = [], None
    for seed in SEEDS:
        folder = (OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" if arm == "pl_top3"
                  else control_dir(seed, year, arm))
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, digest in receipt["hashes"].items():
            if sha(folder / name) != digest:
                raise ValueError("Saved fit changed")
        d = pd.read_parquet(folder / "predictions.parquet")
        if reference is None:
            reference = d.drop(columns=[c for c in ("p", "p_race", "pred") if c in d]).copy()
        elif not d[["race_id", "horse_id", "odds", "won"]].equals(reference[["race_id", "horse_id", "odds", "won"]]):
            raise ValueError("Ensemble keys/labels/odds mismatch")
        vectors.append(d.p.to_numpy(float))
    reference["p"] = np.mean(vectors, axis=0)
    return reference


def evaluate_frame(frame, policy):
    d = frame.copy()
    selected = d.p.to_numpy() * d.odds.to_numpy() > 1.2
    d["stake_yen"] = selected.astype(int) * 100
    if policy == "budget1000":
        d["score"] = d.p * d.odds
        ranked = d.loc[selected].sort_values(["race_id", "score", "horse_number", "horse_id"],
                                             ascending=[True, False, True, True], kind="stable")
        ranked = ranked.groupby("race_id", sort=False).head(10)
        d["stake_yen"] = 0
        if len(ranked):
            d.loc[ranked.index, "stake_yen"] = (100 * (10 // ranked.groupby("race_id").race_id.transform("size"))).astype(int)
    d["payout_yen"] = d.stake_yen * d.won * d.odds
    d["profit_yen"] = d.payout_yen - d.stake_yen
    races = d.groupby(["race_date", "race_id"], sort=True).agg(stake_yen=("stake_yen", "sum"),
                payout_yen=("payout_yen", "sum"), profit_yen=("profit_yen", "sum")).reset_index()
    days = races.groupby("race_date", sort=True)[["stake_yen", "payout_yen", "profit_yen"]].sum()
    stake, payout = float(d.stake_yen.sum()), float(d.payout_yen.sum())
    cum = np.r_[0., races.profit_yen.cumsum().to_numpy()]
    point = {"n_races": len(races), "n_days": len(days), "n_bets": int(d.stake_yen.gt(0).sum()),
             "n_hits": int((d.stake_yen.gt(0) & d.won).sum()), "stake_yen": stake, "payout_yen": payout,
             "profit_yen": payout - stake, "roi": payout / stake if stake else None,
             "max_drawdown_race_id_order_yen": float(np.max(np.maximum.accumulate(cum) - cum)),
             "profit_without_top5_payouts_yen": payout - stake - float(d.payout_yen.nlargest(5).sum()),
             "winner_nll": base.metrics(d, d.p.to_numpy())["winner_nll"]}
    return point, days, d, races


def score():
    verify()
    if not (OUT / "fit-complete.json").exists():
        raise ValueError("All fixed fits must complete before scoring")
    frames = {arm: pd.concat([mean_predictions(y, arm) for y in YEARS], ignore_index=True)
              for arm in ("pl_top3", "softmax", "baseline")}
    key = ["race_id", "horse_id", "race_date", "year", "odds", "won"]
    assert all(frames[arm][key].equals(frames["pl_top3"][key]) for arm in frames)
    output = {"config": CONFIG, "policies": {}}
    for policy in ("flat100", "budget1000"):
        stats, day_tables, by_year = {}, {}, {}
        for arm, frame in frames.items():
            point, days, bets, races = evaluate_frame(frame, policy)
            stats[arm], day_tables[arm] = point, days
            by_year[arm] = {str(y): evaluate_frame(g.reset_index(drop=True), policy)[0] for y, g in frame.groupby("year")}
            bets.to_parquet(OUT / f"{policy}-{arm}-bets.parquet", index=False)
            races.to_parquet(OUT / f"{policy}-{arm}-races.parquet", index=False)
        dates = day_tables["pl_top3"].index
        rng = np.random.default_rng(20261102)
        counts = rng.multinomial(len(dates), np.full(len(dates), 1 / len(dates)), size=4000)
        rep_roi, rep_profit = {}, {}
        for arm, days in day_tables.items():
            assert days.index.equals(dates)
            den, num = counts @ days.stake_yen.to_numpy(), counts @ days.payout_yen.to_numpy()
            rep_roi[arm] = np.divide(num, den, out=np.full(4000, np.nan), where=den > 0)
            rep_profit[arm] = counts @ days.profit_yen.to_numpy()
        comparisons = {}
        for control in ("softmax", "baseline"):
            delta = rep_roi["pl_top3"] - rep_roi[control]
            good = np.isfinite(delta)
            profit_delta = rep_profit["pl_top3"] - rep_profit[control]
            comparisons[control] = {
                "roi_difference": stats["pl_top3"]["roi"] - stats[control]["roi"],
                "roi_difference_family95_ci": np.percentile(delta[good], [1.25, 98.75]).tolist(),
                "profit_difference_yen": stats["pl_top3"]["profit_yen"] - stats[control]["profit_yen"],
                "profit_difference_family95_ci_yen": np.percentile(profit_delta, [1.25, 98.75]).tolist(),
                "undefined_roi_replicates": int((~good).sum())}
        output["policies"][policy] = {"arms": stats, "comparisons": comparisons, "by_year": by_year}
    for arm, frame in frames.items():
        frame.to_parquet(OUT / f"{arm}-ensemble.parquet", index=False)
    write(OUT / "report.json", output)
    write(OUT / "output-sha256.json", {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != "output-sha256.json"})
    print(json.dumps({k: {"arms": v["arms"], "comparisons": v["comparisons"]} for k, v in output["policies"].items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "fit", "score"])
    args = parser.parse_args()
    {"freeze": freeze, "fit": fit_all, "score": score}[args.command]()
