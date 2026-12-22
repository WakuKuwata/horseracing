"""Frozen two-arm training validation of the historical corner-derived style rule."""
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


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


models143 = module("style_models143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py")
style = module("style_features", Path(__file__).with_name("features.py"))
base = models143.base
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
DATA = ROOT / "artifacts/143-existing-feature-roi/data"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
OLD = ROOT / "artifacts/143-existing-feature-roi"
OUT = ROOT / "artifacts/style-unification-20261103"
YEARS, SEEDS, ARMS = tuple(range(2019, 2027)), (1, 2, 3), ("weighted77", "pace91")
NATIVE = Path(lgb.basic._LIB._name).resolve()
ORIGINAL_NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
CONFIG = {"candidate": "historical-style-unification-v1", "years": YEARS, "seeds": SEEDS,
          "arms": ARMS, "new_fits": 48, "rounds": 300, "base_params": base.BASE_PARAMS,
          "rule_source": "scripts/killtest_running_style.py::derived_style", "front_max": .25, "closer_min_gain": .14,
          "missing_corner": None, "old_style_fallback": False, "pace_unknown_to_zero_unchanged": True,
          "lag_source": "all STARTED flat market rows before result quality filtering",
          "category_maps": "all 11 maps fixed to original same-year train-only control maps",
          "features": {"weighted77": base.FEATURES, "pace91": base.NUM + style.PACE + base.CAT},
          "prediction": "mean3 raw probabilities THEN full-field normalization",
          "primary_policy": "budget1000", "secondary_policy": "flat100", "threshold_strict_gt": 1.2,
          "bootstrap": {"b": 4000, "seed": 20261103, "roi_family": 4, "nll_family": 2,
                        "block": "all 807 common days, including no-bet days"},
          "accuracy_primary": "equal-race winner NLL", "accuracy_secondary": ["Top1", "multiclass Brier per race", "all-horse ECE10"],
          "workers": 2, "threads_each": 1, "execution_order": list(reversed(YEARS)),
          "original_native_sha256": ORIGINAL_NATIVE_SHA, "stage": "3seed_screen_only",
          "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
          "settlement": "closing_odds_proxy"}


def sha(path):
    return base.sha(Path(path))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def assert_native():
    assert not os.environ.get("HORSERACING_QUERY_BAGGING_LIB")
    assert NATIVE.is_relative_to(ROOT / "training/.venv")
    assert lgb.__version__ == "4.6.0" and sha(NATIVE) == ORIGINAL_NATIVE_SHA


def numeric(arm):
    return base.NUM + (style.PACE if arm == "pace91" else [])


def control_dir(arm, seed, year):
    root, name = ("weighted_models", "weighted_baseline") if arm == "weighted77" else ("models", "pace")
    return OLD / root / f"seed_{seed:02}" / f"year_{year}" / name


def fit_dir(arm, seed, year):
    return OUT / "fits" / f"year_{year}" / arm / f"seed_{seed:02}"


def text_equal(first, second):
    a, b = first.astype("string"), second.astype("string")
    return bool((a.eq(b) | (a.isna() & b.isna())).fillna(False).all())


def prepare():
    assert_native()
    OUT.mkdir(parents=True, exist_ok=False)
    neutral = base.read_rows(ROWS)
    lag = style.load_lag_history(ROWS)
    frames = style.load_history()
    unified_frames, classifications = style.classify_frames(frames)
    lag = style.classify_lag_source(lag, classifications)
    old_lag = style.previous_style(lag, lag)
    assert text_equal(old_lag.prev_running_style, lag.prev_running_style)
    old_prev = style.previous_style(lag, neutral)
    assert text_equal(old_prev.prev_running_style, neutral.prev_running_style)
    new_prev = style.previous_style(lag, neutral, value="unified_style")
    additions = pd.read_parquet(DATA / "additions.parquet", columns=models143.KEYS + style.PACE)
    old_pace = style.pace_features(frames, neutral)
    expected = neutral[models143.KEYS].merge(additions, on=models143.KEYS, validate="one_to_one", sort=False)
    assert old_pace[models143.KEYS].equals(expected[models143.KEYS])
    np.testing.assert_array_equal(old_pace[style.PACE].to_numpy(), expected[style.PACE].to_numpy())
    new_pace = style.pace_features(unified_frames, neutral)
    unaffected = [c for c in style.PACE if c not in style.STYLE_PACE]
    np.testing.assert_array_equal(old_pace[unaffected].to_numpy(), new_pace[unaffected].to_numpy())
    candidate = neutral.copy()
    candidate["prev_running_style"] = new_prev.prev_running_style.to_numpy()
    for col in style.PACE:
        neutral[col], candidate[col] = old_pace[col].to_numpy(), new_pace[col].to_numpy()
    pd.testing.assert_frame_equal(neutral.drop(columns=["prev_running_style"] + style.STYLE_PACE),
                                  candidate.drop(columns=["prev_running_style"] + style.STYLE_PACE))
    parity = []
    for year in YEARS:
        train, target = neutral.loc[neutral.year.lt(year)], neutral.loc[neutral.year.eq(year)].reset_index(drop=True)
        maps = base.category_maps(train)
        for arm in ARMS:
            x = models143.design_matrix(target, maps, numeric(arm))
            for seed in SEEDS:
                folder = control_dir(arm, seed, year)
                fs = json.loads((folder / "feature_spec.json").read_text())
                assert fs["features"] == numeric(arm) and fs["cats"] == base.CAT and fs["cat_maps"] == maps
                assert {"先行", "差し", "中団"}.issubset(maps["prev_running_style"])
                p = expit(lgb.Booster(model_file=str(folder / "model.txt")).predict(x, raw_score=True, num_threads=1))
                saved = pd.read_parquet(folder / "predictions.parquet")
                assert saved[models143.PRED_KEYS].equals(target[models143.PRED_KEYS])
                np.testing.assert_array_equal(p, saved.p.to_numpy())
                parity.append({"arm": arm, "seed": seed, "year": year, "maximum_probability_difference": 0.})
    neutral.to_parquet(OUT / "neutral-input.parquet", index=False)
    candidate.to_parquet(OUT / "candidate-input.parquet", index=False)
    classifications.to_parquet(OUT / "history-classifications.parquet", index=False)
    lag.to_parquet(OUT / "lag-classifications.parquet", index=False)
    new_prev.to_parquet(OUT / "prev-style-provenance.parquet", index=False)
    target = neutral.loc[neutral.year.isin(YEARS)]
    write(OUT / "preparation-audit.json", {"status": "pass", "candidate_fits": 0,
          "raw_lag_rows": len(lag), "eligible_rows": len(neutral), "target_rows": len(target),
          "target_races": target.race_id.nunique(), "target_days": target.race_date.nunique(),
          "neutral_lag_all_rows_equal": True, "neutral_prev_eligible_equal": True, "neutral_pace14_bit_equal": True,
          "pace_other7_bit_equal": True, "other76_and_metadata_bit_equal": True, "saved_control_prediction_parity": parity,
          "classification_counts": classifications.unified_style.fillna("Unknown").value_counts().to_dict(),
          "lag_unknown_reasons": lag.style_reason.value_counts().to_dict(),
          "pace_style_columns_changed": {c: int((~np.isclose(old_pace[c], new_pace[c], atol=0, rtol=0, equal_nan=True)).sum()) for c in style.STYLE_PACE}})
    print("Style inputs prepared, neutral lag/pace14/48 saved model parity PASS; candidate fits 0", flush=True)


def freeze():
    assert_native()
    assert json.loads((OUT / "preparation-audit.json").read_text())["status"] == "pass"
    paths = [Path(__file__), *style.source_files(), Path(models143.__file__), Path(base.__file__),
             Path(base.legacy.__file__), NATIVE, ROWS, WEIGHTS, DATA / "manifest.json", DATA / "additions.parquet",
             *[DATA / f"{n}.parquet" for n in ("races", "race_horses", "race_results")],
             OLD / "protocol.json", OLD / "weights_manifest.json",
             ROOT / "scripts/tests/test_style_unification_20261103.py",
             ROOT / "docs/plan/style-unification-20261103.md", ROOT / "docs/plan/style-unification-replay-20261103.md",
             *[OUT / n for n in ("neutral-input.parquet", "candidate-input.parquet", "history-classifications.parquet",
                                 "lag-classifications.parquet", "prev-style-provenance.parquet", "preparation-audit.json")]]
    for arm in ARMS:
        for year in YEARS:
            for seed in SEEDS:
                folder = control_dir(arm, seed, year)
                r = json.loads((folder / "receipt.json").read_text())
                assert all(sha(folder / n) == digest for n, digest in r["hashes"].items())
                paths.extend(folder / n for n in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet"))
    write(OUT / "protocol.json", {"config": CONFIG, "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    write(OUT / "runtime.json", {"python": platform.python_version(), "lightgbm": lgb.__version__,
          "numpy": np.__version__, "pandas": pd.__version__, "native_library": str(NATIVE), "native_sha256": sha(NATIVE)})
    print("Two-arm 48-fit style protocol frozen", flush=True)


def verify():
    assert_native()
    assert sha(OUT / "protocol.json") == json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]
    d = json.loads((OUT / "protocol.json").read_text())
    assert canonical(d["config"]) == canonical(CONFIG)
    for path, digest in d["input_and_source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"frozen dependency changed: {path}")


def fit_year(year):
    assert_native()
    d = pd.read_parquet(OUT / "candidate-input.parquet")
    neutral = pd.read_parquet(OUT / "neutral-input.parquet")
    train, target = d.loc[d.year.lt(year)].reset_index(drop=True), d.loc[d.year.eq(year)].reset_index(drop=True)
    old_train = neutral.loc[neutral.year.lt(year)].reset_index(drop=True)
    assert train.race_date.max() < target.race_date.min()
    maps = base.category_maps(old_train)
    assert {"先行", "差し", "中団"}.issubset(maps["prev_running_style"])
    observed = set(train.prev_running_style.dropna().astype(str)) | set(target.prev_running_style.dropna().astype(str))
    assert observed.issubset(maps["prev_running_style"])
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    done = []
    for arm in ARMS:
        num, features = numeric(arm), numeric(arm) + base.CAT
        xtr, xte = models143.design_matrix(train, maps, num), models143.design_matrix(target, maps, num)
        for seed in SEEDS:
            old_folder = control_dir(arm, seed, year)
            saved = json.loads((old_folder / "receipt.json").read_text())
            fs = json.loads((old_folder / "feature_spec.json").read_text())
            assert fs["features"] == num and fs["cats"] == base.CAT and fs["cat_maps"] == maps
            params = dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
            assert saved["recipe"]["params"] == params and saved["recipe"]["train_rows"] == len(train)
            assert saved["recipe"]["train_end"] == str(train.race_date.max())
            assert saved["recipe"]["rounds"] == 300
            if arm == "weighted77":
                assert canonical(saved["recipe"]["weights"]) == canonical(info)
            else:
                assert saved["recipe"]["weights"] is None
            assert pd.read_parquet(old_folder / "predictions.parquet", columns=models143.PRED_KEYS).equals(target[models143.PRED_KEYS])
            folder = fit_dir(arm, seed, year)
            folder.mkdir(parents=True, exist_ok=False)
            started = time.monotonic()
            ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights if arm == "weighted77" else None,
                             feature_name=features, categorical_feature=list(range(len(num), len(features))))
            b = lgb.train(params, ds, num_boost_round=300)
            raw = b.predict(xte, raw_score=True, num_threads=1)
            b.save_model(str(folder / "model.txt"))
            loaded = lgb.Booster(model_file=str(folder / "model.txt")).predict(xte, raw_score=True, num_threads=1)
            np.testing.assert_allclose(raw, loaded, rtol=0, atol=1e-12)
            pred = target[models143.PRED_KEYS].copy()
            pred["p"] = expit(raw)
            pred.to_parquet(folder / "predictions.parquet", index=False)
            write(folder / "feature_spec.json", {"features": num, "cats": base.CAT, "cat_maps": maps,
                  "objective": "binary", "params": params, "training_cutoff": str(train.race_date.max()),
                  "trained_for_year": year, "train_through": year - 1, "arm": arm, "screen_seeds": SEEDS,
                  "category_maps_fixed_to_control": True})
            receipt = {"arm": arm, "year": year, "seed": seed, "training_cutoff": str(train.race_date.max()),
                       "train_rows": len(train), "target_rows": len(target), "rounds": int(b.current_iteration()),
                       "weight_info": info if arm == "weighted77" else None,
                       "roundtrip_max_abs_difference": float(np.max(np.abs(raw - loaded))),
                       "native_library_sha256": sha(NATIVE), "elapsed_s": time.monotonic() - started,
                       "control_receipt_sha256": sha(old_folder / "receipt.json"),
                       "hashes": {n: sha(folder / n) for n in ("model.txt", "feature_spec.json", "predictions.parquet")}}
            write(folder / "receipt.json", receipt)
            done.append(receipt)
            print(f"unified-style {arm} year={year} seed={seed} seconds={receipt['elapsed_s']:.1f}", flush=True)
    return {"year": year, "fits": done}


def fit_all():
    verify()
    started, result = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fit_year, year) for year in reversed(YEARS)]
        for job in as_completed(jobs):
            result.append(job.result())
    verify()
    write(OUT / "fit-complete.json", {"new_fits": 48, "years": sorted(result, key=lambda d: d["year"]),
                                     "elapsed_s": time.monotonic() - started})


def ensemble(year, arm, unified):
    ref, vectors = None, []
    for seed in SEEDS:
        folder = fit_dir(arm, seed, year) if unified else control_dir(arm, seed, year)
        receipt = json.loads((folder / "receipt.json").read_text())
        assert all(sha(folder / n) == digest for n, digest in receipt["hashes"].items())
        d = pd.read_parquet(folder / "predictions.parquet")
        if ref is None:
            ref = d[models143.PRED_KEYS].copy()
        else:
            assert ref.equals(d[models143.PRED_KEYS])
        vectors.append(d.p.to_numpy())
    p = np.mean(np.vstack(vectors), axis=0)
    starts, counts = base.segments(ref.race_id)
    ref["p_raw"], ref["p"] = p, p / np.repeat(np.add.reduceat(p, starts), counts)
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


def accuracy(frame):
    starts, counts = base.segments(frame.race_id)
    p, y = frame.p.to_numpy(float), frame.won.to_numpy(float)
    nll = -np.add.reduceat(y * np.log(np.clip(p, 1e-15, 1.)), starts)
    brier = np.add.reduceat((p - y) ** 2, starts)
    tops = frame.sort_values(["race_id", "p", "horse_number", "horse_id"],
                            ascending=[True, False, True, True], kind="stable").groupby("race_id", sort=False).head(1)
    top_hit = tops.set_index("race_id").won.reindex(frame.race_id.iloc[starts]).to_numpy(float)
    races = frame.iloc[starts][["race_id", "race_date"]].reset_index(drop=True)
    races["nll"], races["top1"], races["brier"] = nll, top_hit, brier
    days = races.groupby("race_date", sort=True).agg(nll_sum=("nll", "sum"), n_races=("race_id", "size"))
    point = {"n_races": len(races), "n_rows": len(frame), "winner_nll": float(nll.mean()),
             "top1_accuracy": float(top_hit.mean()), "multiclass_brier": float(brier.mean()),
             "ece10_all_horses": base.expected_calibration_error(y, p, bins=10)}
    return point, days, races


def score():
    verify()
    assert json.loads((OUT / "fit-complete.json").read_text())["new_fits"] == 48
    frames = {f"{arm}-{status}": pd.concat([ensemble(year, arm, status == "unified") for year in YEARS], ignore_index=True)
              for arm in ARMS for status in ("control", "unified")}
    key = next(iter(frames.values()))[models143.PRED_KEYS]
    assert all(key.equals(d[models143.PRED_KEYS]) for d in frames.values())
    result = {"config": CONFIG, "policies": {}, "accuracy": {}}
    acc, acc_days = {}, {}
    for name, frame in frames.items():
        acc[name], acc_days[name], races = accuracy(frame)
        races.to_parquet(OUT / f"{name}-accuracy.parquet", index=False)
    days = acc_days["weighted77-control"].index
    assert all(days.equals(d.index) for d in acc_days.values())
    counts = np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1 / len(days)), size=4000)
    for arm in ARMS:
        control, unified = f"{arm}-control", f"{arm}-unified"
        day = acc_days[control]
        assert np.array_equal(day.n_races.to_numpy(), acc_days[unified].n_races.to_numpy())
        delta = (counts @ (acc_days[unified].nll_sum.to_numpy() - day.nll_sum.to_numpy())) / (counts @ day.n_races.to_numpy())
        result["accuracy"][arm] = {"control": acc[control], "unified": acc[unified],
            "winner_nll_difference": acc[unified]["winner_nll"] - acc[control]["winner_nll"],
            "winner_nll_difference_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
            "winner_nll_difference_family95_ci": np.percentile(delta, [1.25, 98.75]).tolist(),
            "by_year": {status: {str(year): accuracy(g.reset_index(drop=True))[0] for year, g in frames[f"{arm}-{status}"].groupby("year")}
                        for status in ("control", "unified")}}
    for policy in ("budget1000", "flat100"):
        stats, tables, by_year = {}, {}, {}
        for name, frame in frames.items():
            stats[name], tables[name], bets, races = evaluate(frame, policy)
            by_year[name] = {str(y): evaluate(g.reset_index(drop=True), policy)[0] for y, g in frame.groupby("year")}
            bets.to_parquet(OUT / f"{policy}-{name}-bets.parquet", index=False)
            races.to_parquet(OUT / f"{policy}-{name}-races.parquet", index=False)
        assert all(days.equals(d.index) for d in tables.values())
        rois, profits = {}, {}
        for name, table in tables.items():
            num, den = counts @ table.payout_yen.to_numpy(), counts @ table.stake_yen.to_numpy()
            rois[name] = np.divide(num, den, out=np.full(4000, np.nan), where=den > 0)
            profits[name] = num - den
        comparisons = {}
        nr = acc_days["weighted77-control"].n_races.to_numpy()
        for arm in ARMS:
            control, unified = f"{arm}-control", f"{arm}-unified"
            delta, dp = rois[unified] - rois[control], profits[unified] - profits[control]
            valid = np.isfinite(delta)
            dr = dp / (counts @ nr)
            comparisons[arm] = {"roi_difference": stats[unified]["roi"] - stats[control]["roi"],
                "roi_difference_ci95": np.percentile(delta[valid], [2.5, 97.5]).tolist(),
                "roi_difference_family95_ci": np.percentile(delta[valid], [.625, 99.375]).tolist(),
                "undefined_roi_replicates": int((~valid).sum()),
                "profit_difference_yen": stats[unified]["profit_yen"] - stats[control]["profit_yen"],
                "profit_difference_ci95_yen": np.percentile(dp, [2.5, 97.5]).tolist(),
                "profit_difference_family95_ci_yen": np.percentile(dp, [.625, 99.375]).tolist(),
                "profit_difference_per_race_ci95": np.percentile(dr, [2.5, 97.5]).tolist(),
                "profit_difference_per_race_family95_ci": np.percentile(dr, [.625, 99.375]).tolist()}
        result["policies"][policy] = {"arms": stats, "comparisons": comparisons, "by_year": by_year}
    for name, frame in frames.items():
        frame.to_parquet(OUT / f"{name}-ensemble.parquet", index=False)
    write(OUT / "report.json", result)
    write(OUT / "output-sha256.json", {p.name: sha(p) for p in OUT.iterdir()
          if p.is_file() and not p.name.endswith(".log") and p.name != "output-sha256.json"})
    print(json.dumps({"accuracy": {arm: {k: v for k, v in d.items() if k != "by_year"} for arm, d in result["accuracy"].items()},
                      "policies": {k: {"arms": v["arms"], "comparisons": v["comparisons"]} for k, v in result["policies"].items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "freeze", "fit", "score"])
    args = parser.parse_args()
    {"prepare": prepare, "freeze": freeze, "fit": fit_all, "score": score}[args.command]()


