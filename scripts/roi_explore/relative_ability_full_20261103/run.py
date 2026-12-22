"""Frozen three-seed screen of original thirteen relative ability features; research only."""
from __future__ import annotations

import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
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
SOURCE143 = ROOT / "scripts/roi_explore/roi_improvement_143/models.py"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


models143 = module("relative_screen143", SOURCE143)
relative = module("relative_screen_features", Path(__file__).with_name("features.py"))
base = models143.base
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
CONTROLS = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
OUT = ROOT / "artifacts/relative-ability-full-20261103"
PREPARED = OUT / "prepared-input.parquet"
AXES_PATH = OUT / "asof-axes.parquet"
REFERENCE6 = ROOT / "artifacts/relative-ability-screen-20261103"
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
NUM = base.NUM + relative.EXTRA
FEATURES = NUM + base.CAT
NATIVE_LIB = Path(lgb.basic._LIB._name).resolve()
ORIGINAL_NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
CONFIG = {"candidate": "roi77-relative-ability13-screen-v1", "years": YEARS, "seeds": SEEDS,
          "new_fits": 24, "rounds": 300, "features": FEATURES, "base_params": base.BASE_PARAMS,
          "extra_features": relative.EXTRA, "comparisons": ["full13-baseline3", "full13-relative6"], "weight_recipe": models143.WEIGHT_RECIPE,
          "prediction": "mean3 raw probabilities THEN full-field normalization",
          "primary_policy": "budget1000", "secondary_policy": "flat100", "threshold_strict_gt": 1.2,
          "bootstrap": {"b": 4000, "seed": 20261103, "family": 4,
                        "block": "all common race days, including no-bet days"},
          "execution_order": list(reversed(YEARS)), "workers": 2, "threads_per_worker": 1,
          "native_backend": "original installed LightGBM 4.6.0, binary row bagging",
          "original_native_sha256": ORIGINAL_NATIVE_SHA,
          "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
          "settlement": "closing_odds_proxy", "stage": "3seed_screen_only"}


def sha(path):
    return base.sha(Path(path))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def control_dir(seed, year):
    return CONTROLS / f"seed_{seed:02}" / f"year_{year}" / "weighted_baseline"


def reference6_dir(seed, year):
    return REFERENCE6 / "fits" / f"year_{year}" / f"seed_{seed:02}"


def assert_original_native():
    if os.environ.get("HORSERACING_QUERY_BAGGING_LIB"):
        raise ValueError("query library environment is forbidden for this row-bagging screen")
    if "race-bagging-native" in str(NATIVE_LIB) or not NATIVE_LIB.is_relative_to(ROOT / "training/.venv"):
        raise ValueError("only the original training venv native library is allowed")
    assert lgb.__version__ == "4.6.0"
    assert sha(NATIVE_LIB) == ORIGINAL_NATIVE_SHA


def prepare():
    assert_original_native()
    OUT.mkdir(parents=True, exist_ok=False)
    d = base.read_rows(ROWS)
    frames = relative.load_history()
    axes = relative.build_axes(frames, d)
    axes.to_parquet(AXES_PATH, index=False)
    inputs = d[[*models143.KEYS, "horse_number", "field_size"]].copy()
    for col in relative.AXES:
        inputs[col] = axes[col]
    additions = relative.relative_features(inputs)
    assert additions[models143.KEYS].equals(d[models143.KEYS])
    for col in relative.EXTRA:
        d[col] = additions[col]
    d.to_parquet(PREPARED, index=False)
    target = d.loc[d.year.isin(YEARS)]
    write(OUT / "input-summary.json", {"rows": len(d), "train_from": str(d.race_date.min()),
          "target_through": str(target.race_date.max()), "target_rows": len(target),
          "target_races": target.race_id.nunique(), "target_days": target.race_date.nunique(),
          "axes_nonmissing": {c: int(axes[c].notna().sum()) for c in relative.AXES},
          "extra_nonmissing": {c: int(d[c].notna().sum()) for c in relative.EXTRA},
          "prepared_sha256": sha(PREPARED), "axes_sha256": sha(AXES_PATH),
          "mutable_horses_read": False, "candidate_fits": 0})
    print("Complete-field original 059 inputs prepared; candidate fits 0", flush=True)


def freeze():
    assert_original_native()
    paths = [Path(__file__), Path(__file__).with_name("features.py"), SOURCE143, Path(base.__file__),
             Path(base.legacy.__file__), ROWS, WEIGHTS, PREPARED, AXES_PATH, OUT / "input-summary.json", NATIVE_LIB,
             ROOT / "artifacts/143-existing-feature-roi/protocol.json",
             ROOT / "artifacts/143-existing-feature-roi/weights_manifest.json",
             ROOT / "scripts/tests/test_relative_ability_full_20261103.py",
             ROOT / "docs/plan/relative-ability-full-20261103.md",
             ROOT / "docs/plan/relative-ability-full-replay-20261103.md",
             REFERENCE6 / "protocol.json", REFERENCE6 / "report.json", REFERENCE6 / "output-sha256.json",
             relative.DATA / "manifest.json", *relative.source_files(),
             *[relative.DATA / f"{n}.parquet" for n in ("races", "race_horses", "race_results")]]
    for seed in SEEDS:
        for year in YEARS:
            folder = control_dir(seed, year)
            receipt = json.loads((folder / "receipt.json").read_text())
            assert all(sha(folder / name) == digest for name, digest in receipt["hashes"].items())
            paths.extend(folder / n for n in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet"))
            prior = reference6_dir(seed, year)
            prior_receipt = json.loads((prior / "receipt.json").read_text())
            assert all(sha(prior / n) == digest for n, digest in prior_receipt["hashes"].items())
            paths.extend(prior / n for n in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet"))
    write(OUT / "protocol.json", {"config": CONFIG,
          "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    write(OUT / "runtime.json", {"python": platform.python_version(), "lightgbm": lgb.__version__,
          "numpy": np.__version__, "pandas": pd.__version__, "workers": 2, "threads_each": 1,
          "original_installed_native": str(NATIVE_LIB), "native_sha256": sha(NATIVE_LIB)})
    print("Three-seed relative ability protocol frozen; candidate fits 0", flush=True)


def verify():
    assert_original_native()
    assert sha(OUT / "protocol.json") == json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]
    d = json.loads((OUT / "protocol.json").read_text())
    assert canonical(d["config"]) == canonical(CONFIG)
    for path, digest in d["input_and_source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Frozen input/source changed: {path}")
    return d


def matched_controls(train, target, year, maps, info):
    for seed in SEEDS:
        folder = control_dir(seed, year)
        receipt = json.loads((folder / "receipt.json").read_text())
        fs = json.loads((folder / "feature_spec.json").read_text())
        assert canonical(receipt["recipe"]["weights"]) == canonical(info)
        assert receipt["recipe"]["weights"]["vector_sha256"] == info["vector_sha256"]
        assert receipt["recipe"]["params"] == dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
        assert receipt["recipe"]["train_end"] == str(train.race_date.max())
        assert receipt["recipe"]["train_rows"] == len(train)
        assert fs["features"] == base.NUM and fs["cats"] == base.CAT and fs["cat_maps"] == maps
        keys = pd.read_parquet(folder / "predictions.parquet", columns=models143.PRED_KEYS)
        assert keys.equals(target[models143.PRED_KEYS].reset_index(drop=True))


def fit_year(year):
    assert_original_native()
    d = pd.read_parquet(PREPARED)
    train, target = d.loc[d.year.lt(year)].reset_index(drop=True), d.loc[d.year.eq(year)].reset_index(drop=True)
    if train.race_date.max() >= target.race_date.min():
        raise ValueError("Non-past training")
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, year, maps, info)
    xtr = models143.design_matrix(train, maps, NUM)
    xte = models143.design_matrix(target, maps, NUM)
    done = []
    for seed in SEEDS:
        folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}"
        folder.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        params = dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
        ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights, feature_name=FEATURES,
                         categorical_feature=list(range(len(NUM), len(FEATURES))))
        booster = lgb.train(params, ds, num_boost_round=300)
        raw = booster.predict(xte, raw_score=True, num_threads=1)
        booster.save_model(str(folder / "model.txt"))
        check = lgb.Booster(model_file=str(folder / "model.txt")).predict(xte, raw_score=True, num_threads=1)
        np.testing.assert_allclose(raw, check, atol=1e-12, rtol=0)
        pred = target[models143.PRED_KEYS].copy()
        pred["p"] = expit(raw)
        pred.to_parquet(folder / "predictions.parquet", index=False)
        write(folder / "feature_spec.json", {"features": NUM, "cats": base.CAT, "cat_maps": maps,
              "feature_order": FEATURES, "objective": "binary", "params": params,
              "training_cutoff": str(train.race_date.max()), "target_year": year,
              "trained_for_year": year, "train_through": year - 1, "screen_seeds": SEEDS,
              "extra_features": relative.EXTRA, "comparisons": ["full13-baseline3", "full13-relative6"], "weight_vector_sha256": info["vector_sha256"]})
        receipt = {"year": year, "seed": seed, "training_cutoff": str(train.race_date.max()),
                   "train_rows": len(train), "target_rows": len(target), "rounds": int(booster.current_iteration()),
                   "weight_info": info, "roundtrip_max_abs_difference": float(np.max(np.abs(raw - check))),
                   "elapsed_s": time.monotonic() - started, "native_library_sha256": sha(NATIVE_LIB),
                   "hashes": {n: sha(folder / n) for n in ("model.txt", "feature_spec.json", "predictions.parquet")}}
        write(folder / "receipt.json", receipt)
        done.append(receipt)
        print(f"full13-screen year={year} seed={seed} seconds={receipt['elapsed_s']:.1f}", flush=True)
    return {"year": year, "fits": done}


def fit_all():
    verify()
    started = time.monotonic()
    result = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fit_year, year) for year in reversed(YEARS)]
        for job in as_completed(jobs):
            result.append(job.result())
    verify()
    write(OUT / "fit-complete.json", {"years": sorted(result, key=lambda x: x["year"]),
          "new_fits": 24, "elapsed_s": time.monotonic() - started})


def ensemble(year, arm):
    ref, vectors = None, []
    for seed in SEEDS:
        if arm == "full13":
            folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}"
        else:
            folder = reference6_dir(seed, year) if arm == "relative6" else control_dir(seed, year)
        receipt = json.loads((folder / "receipt.json").read_text())
        assert all(sha(folder / n) == digest for n, digest in receipt["hashes"].items())
        d = pd.read_parquet(folder / "predictions.parquet")
        if ref is None:
            ref = d[models143.PRED_KEYS].copy()
        else:
            assert ref.equals(d[models143.PRED_KEYS])
        vectors.append(d.p.to_numpy(float))
    raw = np.mean(np.vstack(vectors), axis=0)
    starts, counts = base.segments(ref.race_id)
    ref["p_raw"], ref["p"] = raw, raw / np.repeat(np.add.reduceat(raw, starts), counts)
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
    assert json.loads((OUT / "fit-complete.json").read_text())["new_fits"] == 24
    frames = {arm: pd.concat([ensemble(y, arm) for y in YEARS], ignore_index=True)
              for arm in ("baseline3", "relative6", "full13")}
    assert frames["baseline3"][models143.PRED_KEYS].equals(frames["full13"][models143.PRED_KEYS])
    assert frames["relative6"][models143.PRED_KEYS].equals(frames["full13"][models143.PRED_KEYS])
    result = {"config": CONFIG, "policies": {}}
    for policy in ("budget1000", "flat100"):
        stats, tables, by_year = {}, {}, {}
        for arm, frame in frames.items():
            point, days, bets, races = evaluate(frame, policy)
            stats[arm], tables[arm] = point, days
            by_year[arm] = {str(y): evaluate(g.reset_index(drop=True), policy)[0] for y, g in frame.groupby("year")}
            bets.to_parquet(OUT / f"{policy}-{arm}-bets.parquet", index=False)
            races.to_parquet(OUT / f"{policy}-{arm}-races.parquet", index=False)
        days = tables["baseline3"].index
        assert all(days.equals(table.index) for table in tables.values())
        counts = np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1 / len(days)), size=4000)
        roi, profit = {}, {}
        nr = frames["baseline3"].groupby("race_date").race_id.nunique().reindex(days).to_numpy()
        for arm, table in tables.items():
            num, den = counts @ table.payout_yen.to_numpy(), counts @ table.stake_yen.to_numpy()
            roi[arm] = np.divide(num, den, out=np.full(4000, np.nan), where=den > 0)
            profit[arm] = num - den
        comparisons = {}
        for control in ("baseline3", "relative6"):
            delta = roi["full13"] - roi[control]
            dp = profit["full13"] - profit[control]
            valid = np.isfinite(delta)
            dr = dp / (counts @ nr)
            comparisons[control] = {
                "roi_difference": stats["full13"]["roi"] - stats[control]["roi"],
                "roi_difference_ci95": np.percentile(delta[valid], [2.5, 97.5]).tolist(),
                "roi_difference_family95_ci": np.percentile(delta[valid], [.625, 99.375]).tolist(),
                "undefined_roi_replicates": int((~valid).sum()),
                "profit_difference_yen": stats["full13"]["profit_yen"] - stats[control]["profit_yen"],
                "profit_difference_ci95_yen": np.percentile(dp, [2.5, 97.5]).tolist(),
                "profit_difference_family95_ci_yen": np.percentile(dp, [.625, 99.375]).tolist(),
                "profit_difference_per_race_ci95": np.percentile(dr, [2.5, 97.5]).tolist(),
                "profit_difference_per_race_family95_ci": np.percentile(dr, [.625, 99.375]).tolist()}
        result["policies"][policy] = {"arms": stats, "comparison": comparisons["baseline3"],
                                      "comparisons": comparisons, "by_year": by_year}
    for arm, frame in frames.items():
        frame.to_parquet(OUT / f"{arm}-ensemble.parquet", index=False)
    write(OUT / "report.json", result)
    write(OUT / "output-sha256.json", {p.name: sha(p) for p in OUT.iterdir()
          if p.is_file() and not p.name.endswith(".log") and p.name != "output-sha256.json"})
    print(json.dumps({k: {"arms": v["arms"], "comparisons": v["comparisons"]}
                      for k, v in result["policies"].items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "freeze", "fit", "score"])
    args = parser.parse_args()
    {"prepare": prepare, "freeze": freeze, "fit": fit_all, "score": score}[args.command]()



