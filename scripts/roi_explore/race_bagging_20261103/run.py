"""Frozen full 15-seed/8-year query-bagging experiment; no production writes."""
from __future__ import annotations

import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import hashlib
import importlib.util
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[3]
_backend_spec = importlib.util.spec_from_file_location("race_bagging_native_backend", Path(__file__).with_name("native_backend.py"))
backend = importlib.util.module_from_spec(_backend_spec)
_backend_spec.loader.exec_module(backend)
SELECTED_NATIVE = backend.configure()
NATIVE = ROOT / "artifacts/race-bagging-native-20261103"
NATIVE_LIB = NATIVE / "LightGBM/lib_lightgbm.dylib"
SOURCE143 = ROOT / "scripts/roi_explore/roi_improvement_143/models.py"
_spec = importlib.util.spec_from_file_location("race_bagging143", SOURCE143)
models143 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models143)
base = models143.base
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
CONTROLS = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
OUT = ROOT / "artifacts/race-bagging-20261103"
SMOKE = ROOT / "artifacts/race-bagging-20261103-smoke-v3"
YEARS, SEEDS = tuple(range(2019, 2027)), tuple(range(1, 16))
CONFIG = {"candidate": "weighted77-race-bagging-v1", "years": YEARS, "seeds": SEEDS,
          "rounds": 300, "features": base.FEATURES, "base_params": base.BASE_PARAMS,
          "only_changes": ["bagging_by_query=True", "Dataset.group=complete-race counts"],
          "weight_recipe": models143.WEIGHT_RECIPE, "prediction": "mean15 raw THEN full-field normalization",
          "primary_policy": "budget1000", "secondary_policy": "flat100", "threshold_strict_gt": 1.2,
          "bootstrap": {"b": 4000, "seed": 20261103, "family": 2,
                        "block": "all common race days, including no-bet days"},
          "execution_order": list(reversed(YEARS)), "workers": 2, "threads_per_worker": 1,
          "native_backend": "isolated v4.6.0 + query OOB index-tail fix; installed row path unchanged",
          "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
          "settlement": "closing_odds_proxy"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def control_dir(seed, year):
    return CONTROLS / f"seed_{seed:02}" / f"year_{year}" / "weighted_baseline"


def sampling_smoke():
    """Identical seven-row queries must yield bagged leaf counts divisible by seven."""
    SMOKE.mkdir(parents=True, exist_ok=False)
    group = np.full(30, 7, dtype=int)
    n = int(group.sum())
    x = np.repeat(np.arange(30), 7).reshape(-1, 1).astype(float)
    y = (x[:, 0] % 2).astype(float)
    logs = []

    class Logger:
        def info(self, msg):
            logs.append(str(msg))

        def warning(self, msg):
            logs.append(str(msg))

    lgb.register_logger(Logger())
    params = dict(objective="binary", metric="None", verbosity=2, num_threads=1,
                  deterministic=True, force_row_wise=True, learning_rate=.1, num_leaves=31,
                  min_data_in_leaf=1, min_data_in_bin=1, min_sum_hessian_in_leaf=1e-8,
                  max_bin=255, bagging_fraction=.8, bagging_freq=1, seed=123)
    predictions, traces, leaf_counts = {}, {}, {}

    def leaves(node):
        if "leaf_count" in node:
            return [int(node["leaf_count"])]
        return leaves(node["left_child"]) + leaves(node["right_child"])

    for name, query, counts in [("row", False, group), ("row_without_group", False, None),
                                ("full_query", True, group)]:
        before = len(logs)
        ds = lgb.Dataset(x, y, group=counts, free_raw_data=False)
        b = lgb.train(dict(params, bagging_by_query=query), ds, num_boost_round=3)
        predictions[name] = b.predict(x, raw_score=True, num_threads=1)
        traces[name] = logs[before:]
        leaf_counts[name] = [leaves(t["tree_structure"]) for t in b.dump_model()["tree_info"]]
        b.save_model(str(SMOKE / f"{name}.txt"))
    different = float(np.max(np.abs(predictions["row"] - predictions["full_query"])))
    metadata = float(np.max(np.abs(predictions["row"] - predictions["row_without_group"])))
    query_whole = all(c % 7 == 0 for tree in leaf_counts["full_query"] for c in tree)
    row_partial = any(c % 7 != 0 for tree in leaf_counts["row"] for c in tree)
    passed = query_whole and row_partial and metadata <= 1e-12 and different > 1e-8
    write(SMOKE / "report.json", {"status": "pass" if passed else "fail", "lightgbm": lgb.__version__, "group_sizes": group.tolist(),
          "n_rows": n, "query_all_leaf_counts_divisible_by_group_size": query_whole,
          "row_sampling_has_partial_group_leaf_counts": row_partial, "leaf_counts": leaf_counts,
          "group_metadata_only_max_difference": metadata,
          "full_queries_change_model_max_difference": different, "native_traces": traces})
    if not passed:
        raise ValueError("Native whole-query leaf-count proof failed")
    print(f"native query smoke passed: all query leaves divisible by 7, row sampling partial, metadata delta={metadata}", flush=True)


def freeze():
    assert SELECTED_NATIVE == NATIVE_LIB.resolve()
    assert json.loads((NATIVE / "acceptance.json").read_text())["status"] == "pass"
    assert json.loads((NATIVE / "row-parity/report.json").read_text())["status"] == "pass"
    assert json.loads((SMOKE / "report.json").read_text())["status"] == "pass"
    assert lgb.__version__ == "4.6.0"
    OUT.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), Path(__file__).with_name("native_backend.py"), Path(__file__).with_name("native_probe.py"),
             Path(__file__).with_name("native_patch.diff"), NATIVE_LIB,
             NATIVE / "LightGBM/src/boosting/bagging.hpp", NATIVE / "LightGBM/LICENSE",
             NATIVE / "acceptance.json", NATIVE / "row-parity/report.json", NATIVE / "build-receipt.json",
             SOURCE143, Path(base.__file__), Path(base.legacy.__file__), ROWS, WEIGHTS,
             ROOT / "artifacts/143-existing-feature-roi/protocol.json",
             ROOT / "artifacts/143-existing-feature-roi/weights_manifest.json",
             ROOT / "scripts/tests/test_race_bagging_20261103.py",
             ROOT / "docs/plan/race-bagging-20261103.md", SMOKE / "report.json"]
    for seed in SEEDS:
        for year in YEARS:
            folder = control_dir(seed, year)
            receipt = json.loads((folder / "receipt.json").read_text())
            for name, digest in receipt["hashes"].items():
                if sha(folder / name) != digest:
                    raise ValueError("Control artifact hash mismatch")
            paths.extend(folder / n for n in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet"))
    write(OUT / "protocol.json", {"config": CONFIG,
          "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    write(OUT / "runtime.json", {"python": platform.python_version(), "lightgbm": lgb.__version__,
          "numpy": np.__version__, "pandas": pd.__version__, "workers": 2, "threads_each": 1,
          "process_local_native": str(SELECTED_NATIVE), "native_sha256": sha(NATIVE_LIB)})
    print("Race-bagging protocol frozen; no candidate fit or outcome score", flush=True)


def verify():
    if sha(OUT / "protocol.json") != json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]:
        raise ValueError("Protocol changed")
    d = json.loads((OUT / "protocol.json").read_text())
    if canonical(d["config"]) != canonical(CONFIG):
        raise ValueError("Recipe changed")
    for path, digest in d["input_and_source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Frozen input/source changed: {path}")
    return d


def matched_controls(train, target, year, maps, weight_info):
    expected = dict(base.BASE_PARAMS, objective="binary", metric="binary_logloss")
    for seed in SEEDS:
        folder = control_dir(seed, year)
        r = json.loads((folder / "receipt.json").read_text())
        fs = json.loads((folder / "feature_spec.json").read_text())
        assert canonical(r["recipe"]["weights"]) == canonical(weight_info)
        assert r["recipe"]["weights"]["vector_sha256"] == weight_info["vector_sha256"]
        assert r["recipe"]["params"] == dict(expected, seed=seed)
        assert r["recipe"]["train_end"] == str(train.race_date.max())
        assert r["recipe"]["train_rows"] == len(train)
        assert fs["features"] == base.NUM and fs["cats"] == base.CAT and fs["cat_maps"] == maps
        cp = pd.read_parquet(folder / "predictions.parquet", columns=models143.PRED_KEYS)
        assert cp.equals(target[models143.PRED_KEYS].reset_index(drop=True))


def fit_year(year):
    assert SELECTED_NATIVE == NATIVE_LIB.resolve()
    d = base.read_rows(ROWS)
    train, target = d.loc[d.year.lt(year)].reset_index(drop=True), d.loc[d.year.eq(year)].reset_index(drop=True)
    if train.race_date.max() >= target.race_date.min():
        raise ValueError("Non-past training")
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, year, maps, info)
    xtr, xte = base.design_matrix(train, maps), base.design_matrix(target, maps)
    _, groups = base.segments(train.race_id)
    assert groups.sum() == len(train)
    done = []
    for seed in SEEDS:
        folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}"
        folder.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        params = dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss", bagging_by_query=True)
        ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights, group=groups,
                         categorical_feature=list(range(len(base.NUM), len(base.FEATURES))), feature_name=base.FEATURES)
        b = lgb.train(params, ds, num_boost_round=300)
        raw = b.predict(xte, raw_score=True, num_threads=1)
        p = expit(raw)
        b.save_model(str(folder / "model.txt"))
        check = lgb.Booster(model_file=str(folder / "model.txt")).predict(xte, raw_score=True, num_threads=1)
        np.testing.assert_allclose(raw, check, atol=1e-12, rtol=0)
        pred = target[models143.PRED_KEYS].copy()
        pred["p"] = p
        pred.to_parquet(folder / "predictions.parquet", index=False)
        write(folder / "feature_spec.json", {"features": base.NUM, "cats": base.CAT, "cat_maps": maps,
              "objective": "binary", "params": params, "training_cutoff": str(train.race_date.max()),
              "target_year": year, "trained_for_year": year, "train_through": year - 1,
              "weight_vector_sha256": info["vector_sha256"]})
        receipt = {"year": year, "seed": seed, "training_cutoff": str(train.race_date.max()),
                   "train_rows": len(train), "target_rows": len(target), "rounds": int(b.current_iteration()),
                   "group_sha256": hashlib.sha256(groups.tobytes()).hexdigest(), "n_queries": len(groups),
                   "weight_info": info, "roundtrip_max_abs_difference": float(np.max(np.abs(raw - check))),
                   "elapsed_s": time.monotonic() - started,
                   "native_library_sha256": sha(NATIVE_LIB),
                   "hashes": {n: sha(folder / n) for n in ("model.txt", "feature_spec.json", "predictions.parquet")}}
        write(folder / "receipt.json", receipt)
        done.append(receipt)
        print(f"query-bagging year={year} seed={seed} seconds={receipt['elapsed_s']:.1f}", flush=True)
    return {"year": year, "fits": done}


def fit_all():
    assert SELECTED_NATIVE == NATIVE_LIB.resolve()
    verify()
    start = time.monotonic()
    result = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fit_year, y) for y in reversed(YEARS)]
        for future in as_completed(jobs):
            result.append(future.result())
    verify()
    write(OUT / "fit-complete.json", {"years": sorted(result, key=lambda x: x["year"]),
          "new_fits": 120, "elapsed_s": time.monotonic() - start})


def row_parity():
    """A full-size original 143 row-bagging fit validates the isolated compiler/library."""
    assert SELECTED_NATIVE == NATIVE_LIB.resolve()
    folder = NATIVE / "row-parity"
    folder.mkdir(parents=True, exist_ok=False)
    d = base.read_rows(ROWS)
    train, target = d.loc[d.year.lt(2026)].reset_index(drop=True), d.loc[d.year.eq(2026)].reset_index(drop=True)
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, 2026, maps, info)
    xtr, xte = base.design_matrix(train, maps), base.design_matrix(target, maps)
    params = dict(base.BASE_PARAMS, seed=1, objective="binary", metric="binary_logloss", bagging_by_query=False)
    ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights,
                     categorical_feature=list(range(len(base.NUM), len(base.FEATURES))), feature_name=base.FEATURES)
    started = time.monotonic()
    booster = lgb.train(params, ds, num_boost_round=300)
    raw = booster.predict(xte, raw_score=True, num_threads=1)
    p = expit(raw)
    expected = pd.read_parquet(control_dir(1, 2026) / "predictions.parquet").p.to_numpy()
    delta = float(np.max(np.abs(p - expected)))
    old_raw = lgb.Booster(model_file=str(control_dir(1, 2026) / "model.txt")).predict(xte, raw_score=True, num_threads=1)
    booster.save_model(str(folder / "model.txt"))
    report = {"status": "pass" if delta <= 1e-12 else "fail", "maximum_probability_difference": delta,
              "probabilities_bit_equal": bool(np.array_equal(p, expected)),
              "raw_maximum_difference": float(np.max(np.abs(raw - old_raw))),
              "validation_fit_count": 1, "candidate_fits": 0, "train_rows": len(train),
              "training_cutoff": str(train.race_date.max()), "weight_vector_sha256": info["vector_sha256"],
              "elapsed_s": time.monotonic() - started, "native_library_sha256": sha(NATIVE_LIB),
              "control_receipt_sha256": sha(control_dir(1, 2026) / "receipt.json"), "model_sha256": sha(folder / "model.txt")}
    write(folder / "report.json", report)
    if delta > 1e-12:
        raise ValueError(f"Full original row model parity failed: {delta}")
    print(f"full-size row parity passed; max p difference {delta}", flush=True)


def ensemble(year, arm):
    ref, vectors = None, []
    for seed in SEEDS:
        folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" if arm == "race" else control_dir(seed, year)
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, digest in receipt["hashes"].items():
            assert sha(folder / name) == digest
        d = pd.read_parquet(folder / "predictions.parquet")
        if ref is None:
            ref = d[models143.PRED_KEYS].copy()
        else:
            assert ref.equals(d[models143.PRED_KEYS])
        vectors.append(d.p.to_numpy(float))
    raw = np.mean(np.vstack(vectors), axis=0)
    _, counts = base.segments(ref.race_id)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    mass = np.repeat(np.add.reduceat(raw, starts), counts)
    ref["p_raw"], ref["p"] = raw, raw / mass
    np.testing.assert_allclose(np.add.reduceat(ref.p.to_numpy(), starts), 1., atol=1e-12)
    return ref


def evaluate(frame, policy):
    d = frame.copy()
    selected = d.p.to_numpy() * d.odds.to_numpy() > 1.2
    d["stake_yen"] = selected.astype(int) * 100
    if policy == "budget1000":
        d["score"] = d.p * d.odds
        ranked = d.loc[selected].sort_values(["race_id", "score", "horse_number", "horse_id"],
                    ascending=[True, False, True, True], kind="stable").groupby("race_id", sort=False).head(10)
        d["stake_yen"] = 0
        if len(ranked):
            d.loc[ranked.index, "stake_yen"] = 100 * (10 // ranked.groupby("race_id").race_id.transform("size"))
    d["payout_yen"] = d.stake_yen * d.won * d.odds
    d["profit_yen"] = d.payout_yen - d.stake_yen
    races = d.groupby(["race_date", "race_id"], sort=True).agg(stake_yen=("stake_yen", "sum"),
                    payout_yen=("payout_yen", "sum"), profit_yen=("profit_yen", "sum")).reset_index()
    days = races.groupby("race_date", sort=True)[["stake_yen", "payout_yen", "profit_yen"]].sum()
    stake, pay = float(d.stake_yen.sum()), float(d.payout_yen.sum())
    cum = np.r_[0., races.profit_yen.cumsum().to_numpy()]
    point = {"n_races": len(races), "n_days": len(days), "n_bets": int(d.stake_yen.gt(0).sum()),
             "n_hits": int((d.stake_yen.gt(0) & d.won).sum()), "stake_yen": stake, "return_yen": pay,
             "profit_yen": pay - stake, "roi": pay / stake if stake else None,
             "max_drawdown_race_id_order_yen": float(np.max(np.maximum.accumulate(cum) - cum)),
             "profit_top5_returns_zero_yen": pay - stake - float(d.payout_yen.nlargest(5).sum()),
             "winner_nll": base.metrics(d, d.p.to_numpy())["winner_nll"]}
    return point, days, d, races


def score():
    verify()
    assert json.loads((OUT / "fit-complete.json").read_text())["new_fits"] == 120
    frames = {arm: pd.concat([ensemble(y, arm) for y in YEARS], ignore_index=True) for arm in ("row", "race")}
    assert frames["row"][models143.PRED_KEYS].equals(frames["race"][models143.PRED_KEYS])
    result = {"config": CONFIG, "policies": {}}
    for policy in ("budget1000", "flat100"):
        stats, tables, by_year = {}, {}, {}
        for arm, frame in frames.items():
            point, days, bets, races = evaluate(frame, policy)
            stats[arm], tables[arm] = point, days
            by_year[arm] = {str(y): evaluate(g.reset_index(drop=True), policy)[0] for y, g in frame.groupby("year")}
            bets.to_parquet(OUT / f"{policy}-{arm}-bets.parquet", index=False)
            races.to_parquet(OUT / f"{policy}-{arm}-races.parquet", index=False)
        days = tables["row"].index
        assert days.equals(tables["race"].index)
        counts = np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1 / len(days)), size=4000)
        roi, profit = {}, {}
        nr = frames["row"].groupby("race_date").race_id.nunique().reindex(days).to_numpy()
        for arm, table in tables.items():
            num, den = counts @ table.payout_yen.to_numpy(), counts @ table.stake_yen.to_numpy()
            roi[arm] = np.divide(num, den, out=np.full(4000, np.nan), where=den > 0)
            profit[arm] = num - den
        delta, dp = roi["race"] - roi["row"], profit["race"] - profit["row"]
        valid = np.isfinite(delta)
        dr = dp / (counts @ nr)
        comparison = {"roi_difference": stats["race"]["roi"] - stats["row"]["roi"],
             "roi_difference_ci95": np.percentile(delta[valid], [2.5, 97.5]).tolist(),
             "roi_difference_family95_ci": np.percentile(delta[valid], [1.25, 98.75]).tolist(),
             "undefined_roi_replicates": int((~valid).sum()),
             "profit_difference_yen": stats["race"]["profit_yen"] - stats["row"]["profit_yen"],
             "profit_difference_ci95_yen": np.percentile(dp, [2.5, 97.5]).tolist(),
             "profit_difference_family95_ci_yen": np.percentile(dp, [1.25, 98.75]).tolist(),
             "profit_difference_per_race_family95_ci": np.percentile(dr, [1.25, 98.75]).tolist()}
        result["policies"][policy] = {"arms": stats, "comparison": comparison, "by_year": by_year}
    for arm, frame in frames.items():
        frame.to_parquet(OUT / f"{arm}-ensemble.parquet", index=False)
    write(OUT / "report.json", result)
    write(OUT / "output-sha256.json", {p.name: sha(p) for p in OUT.iterdir()
          if p.is_file() and not p.name.endswith(".log") and p.name != "output-sha256.json"})
    print(json.dumps({k: {"arms": v["arms"], "comparison": v["comparison"]} for k, v in result["policies"].items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["smoke", "row-parity", "freeze", "fit", "score"])
    args = ap.parse_args()
    {"smoke": sampling_smoke, "row-parity": row_parity, "freeze": freeze, "fit": fit_all, "score": score}[args.command]()
