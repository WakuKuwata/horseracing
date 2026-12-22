"""Frozen shared-score cumulative-label screen, isolated from production."""
# Thread limits must be set before numerical libraries are imported.
# ruff: noqa: E402
from __future__ import annotations

import os

for _thread_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/roi-aux-labels-20261115"
ROWS = ROOT / "artifacts/market_ev/mev-ens15-jrdb-v5/rows_v5.parquet"
INCUMBENT = ROOT / "artifacts/market_ev/mev-ens15-jrdb-v5"
RESULTS = ROOT / "artifacts/roi_explore/results"
PLAN = ROOT / "docs/plan/roi-aux-labels-20261115.md"
BASE_PATH = ROOT / "scripts/roi_explore/roi_improvement_142/models.py"
_spec = importlib.util.spec_from_file_location("aux_labels_base142", BASE_PATH)
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)
COHORTS = {
    "judged389": ROOT / "artifacts/pl-top3-judged-replay-20261102/judged.parquet",
    "nearpost21": ROOT / "artifacts/pl-top3-nearpost-20261102/predictions.parquet",
}
YEARS = tuple(range(2019, 2027))
SEEDS = (1, 2, 3)
WEIGHTS = {"control": (1., 0., 0.), "auxiliary": (1., .5, .25)}
HEADS = ("win", "top2", "top3")
KEYS = ["race_id", "horse_id"]
META = KEYS + ["horse_number", "race_date", "year", "field_size", "odds", "won", "y_top2", "y_top3"]
CONFIG = {
    "candidate": "shared-score-cumulative-BCE-v1", "years": YEARS, "seeds": SEEDS,
    "weights": WEIGHTS, "offset": "logit(k/n)-logit(1/n)", "loss_scale": "divide by sum(weights)",
    "features": base.FEATURES, "rounds": 300, "params": base.BASE_PARAMS,
    "train_from": "2007-01-01", "historical_through": "2026-06-26",
    "train_cutoff": "strictly earlier calendar years", "categories": "train-only, missing/unknown NaN",
    "initial_score": "explicit frozen logit(mean training y_win), added at train and predict",
    "population": "whole complete nonwinnerdeadheat field, n>=4, known results, unique keys",
    "known_negative_statuses": ["stopped", "disqualified"], "ties": "event finish_order<=k; no sum-k constraint",
    "policy": {"threshold": 1.2, "comparison": "strict >", "stake_yen": 100, "max_horses": None},
    "primary_contrast": "auxiliary_minus_control", "native_v5_reference_only": [3, 15],
    "bootstrap": {"b": 4000, "seed": 20261115, "block": "all common race dates",
                  "family_metrics": 2, "quantiles": [.0125, .9875]},
    "max_workers": 2, "max_fits": 48, "can_adopt": False, "untouched_holdout": False,
    "limitation": "specific proportional-odds recipe; historical inputs/outcomes already inspected",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, default=list)


def seed_path(seed):
    tag = "armC_binary" + (f"_seed{seed}" if seed != 1 else "")
    return RESULTS / (tag + "_drop-sameday+weightlive_from2007_ens15jrdb5") / "predictions.parquet"


def label_frame(frame):
    """Outcome labels only. Unknown outcomes remain unknown, never silently negative."""
    finish = pd.to_numeric(frame.finish_order, errors="coerce").to_numpy(float)
    status = frame.result_status.astype(str).to_numpy()
    valid = (status == "finished") & np.isfinite(finish) & (finish > 0) & (finish == np.floor(finish))
    known = valid | np.isin(status, CONFIG["known_negative_statuses"])
    labels = np.column_stack([valid & (finish <= k) for k in (1, 2, 3)]).astype(float)
    labels[~known] = np.nan
    return labels


def population(frame):
    d = frame.copy()
    labels = label_frame(d)
    known = np.isfinite(labels).all(axis=1)
    duplicate = d.duplicated(KEYS, keep=False) | d.duplicated(["race_id", "horse_number"], keep=False)
    counts = d.groupby("race_id").race_id.transform("size")
    good = pd.Series(known, index=d.index) & ~duplicate & d.field_size.ge(4) & counts.eq(d.field_size)
    good &= d.race_ok.fillna(False).astype(bool) & ~d.dead_heat.fillna(True).astype(bool)
    good &= np.isfinite(d.odds) & d.odds.ge(1)
    good = good.groupby(d.race_id).transform("all")
    excluded = d.loc[~good].race_id.unique().tolist()
    d["won"], d["y_top2"], d["y_top3"] = labels.T
    d = d.loc[good].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    base.validate_races(d)
    if not (d.won.le(d.y_top2) & d.y_top2.le(d.y_top3)).all():
        raise ValueError("Non-nested event labels")
    return d, {"input_rows": len(frame), "kept_rows": len(d), "kept_races": int(d.race_id.nunique()),
               "excluded_races": excluded, "top2_tied_races": int(d.groupby("race_id").y_top2.sum().gt(2).sum()),
               "top3_tied_races": int(d.groupby("race_id").y_top3.sum().gt(3).sum())}


def offsets(field_sizes):
    n = np.asarray(field_sizes, float)
    if not np.isfinite(n).all() or (n < 4).any() or (n != np.floor(n)).any():
        raise ValueError("Offsets need known integer field size >=4")
    return logit(np.arange(1, 4)[None, :] / n[:, None]) - logit(1 / n)[:, None]


def heads(raw, prior, field_sizes):
    return expit(np.asarray(raw)[:, None] + prior + offsets(field_sizes))


def derivatives(raw, prior, delta, labels, weights):
    weights = np.asarray(weights, float)
    if weights.shape != (3,) or (weights < 0).any() or weights.sum() <= 0 or not np.isfinite(labels).all():
        raise ValueError("Invalid known labels/weights")
    p = expit(np.asarray(raw)[:, None] + prior + delta)
    w = weights / weights.sum()
    return (p - labels) @ w, (p * (1 - p)) @ w


def loss(raw, prior, delta, labels, weights):
    z = np.asarray(raw)[:, None] + prior + delta
    w = np.asarray(weights) / np.sum(weights)
    return float(np.sum((np.logaddexp(0, z) - labels * z) @ w))


def matrix(frame, maps):
    # Explicit 77-column projection is the barrier between labels and model inputs.
    return base.design_matrix(frame[base.FEATURES], maps)


def metadata(frame):
    return frame[META + (["payout_yen"] if "payout_yen" in frame else [])].copy()


def freeze():
    from horseracing_training import market_ev
    OUT.mkdir(parents=True, exist_ok=False)
    raw = pd.read_parquet(ROWS)
    bounded = raw.loc[raw.race_date.between(CONFIG["train_from"], CONFIG["historical_through"])].copy()
    d, inventory = population(bounded)
    d.to_parquet(OUT / "prepared-history.parquet", index=False)
    outcome_cols = ["race_id", "horse_number", "race_date", "finish_order", "result_status", "race_ok", "dead_heat"]
    outcome = raw[outcome_cols].rename(columns={c: "result_" + c for c in outcome_cols[2:]})
    cohort_inventory = {}
    for name, path in COHORTS.items():
        q = pd.read_parquet(path)
        q.race_id = q.race_id.astype(str)
        q = q.merge(outcome, on=["race_id", "horse_number"], how="left", validate="one_to_one")
        if not q.race_date.astype(str).eq(q.result_race_date.astype(str)).all():
            raise ValueError(f"{name} result key/date mismatch")
        for col in ("finish_order", "result_status", "race_ok", "dead_heat"):
            q[col] = q["result_" + col]
        q.year = pd.to_datetime(q.race_date).dt.year
        q, audit = population(q)
        if not q.won.astype(bool).eq(q.payout_yen.gt(0)).all():
            raise ValueError(f"{name} official payout/winner mismatch")
        if q.empty or not q.year.eq(2026).all():
            raise ValueError("Replay must use 2026 out-of-training inputs")
        q.to_parquet(OUT / f"prepared-{name}.parquet", index=False)
        cohort_inventory[name] = audit
    paths = [Path(__file__), HERE / "test_run.py", HERE / "independent_audit.py", PLAN,
             BASE_PATH, Path(base.legacy.__file__), Path(market_ev.__file__), ROWS, *COHORTS.values(),
             INCUMBENT / "ensemble.spec.json", INCUMBENT / "ensemble_2026.json"]
    paths += [INCUMBENT / m["path"] for m in json.loads((INCUMBENT / "ensemble_2026.json").read_text())["members"]]
    paths += [seed_path(s) for s in range(1, 16)]
    paths += list(OUT.glob("prepared-*.parquet"))
    write(OUT / "protocol.json", {"config": CONFIG, "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
          "inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
          "inventory": {"historical": inventory, **cohort_inventory},
          "runtime": {"python": sys.version, "platform": platform.platform(), "lightgbm": lgb.__version__,
                      "numpy": np.__version__, "pandas": pd.__version__,
                      "lightgbm_native_sha256": sha(lgb.basic._LIB._name)}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    print(json.dumps({"status": "frozen", "inventory": {"historical": inventory, **cohort_inventory}}), flush=True)


def verify():
    if sha(OUT / "protocol.json") != json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]:
        raise ValueError("Protocol changed")
    doc = json.loads((OUT / "protocol.json").read_text())
    if canonical(doc["config"]) != canonical(CONFIG):
        raise ValueError("Configuration changed")
    for name, digest in doc["inputs_and_source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Bound input/source changed: {name}")
    return doc


def predict_saved(folder, frame):
    spec = json.loads((folder / "feature_spec.json").read_text())
    if not frame.race_date.gt(spec["training_cutoff"]).all():
        raise ValueError("Prediction is not strictly after training cutoff")
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    raw = booster.predict(matrix(frame, spec["cat_maps"]), raw_score=True, num_threads=1)
    return heads(raw, spec["prior"], frame.field_size.to_numpy())


def fit_year(year):
    d = pd.read_parquet(OUT / "prepared-history.parquet")
    train, target = d.loc[d.year.lt(year)].copy(), d.loc[d.year.eq(year)].copy()
    if train.empty or target.empty or not train.race_date.lt(f"{year}-01-01").all():
        raise ValueError("Missing/non-past annual split")
    maps = base.category_maps(train)
    x, xt = matrix(train, maps), matrix(target, maps)
    labels = train[["won", "y_top2", "y_top3"]].to_numpy(float)
    delta = offsets(train.field_size.to_numpy())
    prior = float(logit(labels[:, 0].mean()))
    cutoff = str(train.race_date.max())
    test_frames = {"historical": target}
    if year == 2026:
        test_frames.update({k: pd.read_parquet(OUT / f"prepared-{k}.parquet") for k in COHORTS})
    receipts = []
    for seed in SEEDS:
        for arm, weights in WEIGHTS.items():
            started = time.monotonic()
            folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" / arm
            folder.mkdir(parents=True, exist_ok=False)
            def objective(raw, _dataset):
                g, h = derivatives(raw, prior, delta, labels, weights)
                return g, np.maximum(h, 1e-12)
            params = dict(base.BASE_PARAMS, objective=objective, seed=seed, metric="None", boost_from_average=False)
            dataset = lgb.Dataset(x, label=labels[:, 0], feature_name=base.FEATURES,
                                  categorical_feature=list(range(len(base.NUM), len(base.FEATURES))))
            booster = lgb.train(params, dataset, num_boost_round=300)
            booster.save_model(str(folder / "model.txt"))
            write(folder / "feature_spec.json", {"features": base.FEATURES, "cat_maps": maps,
                  "prior": prior, "weights": weights, "training_cutoff": cutoff, "year": year, "seed": seed})
            direct = heads(booster.predict(xt, raw_score=True, num_threads=1), prior, target.field_size.to_numpy())
            restored = predict_saved(folder, target)
            difference = float(np.max(np.abs(direct - restored)))
            if difference > 1e-12:
                raise ValueError("Model save/reload changed probabilities")
            for name, frame in test_frames.items():
                p = direct if name == "historical" else predict_saved(folder, frame)
                out = metadata(frame)
                out[["p_" + h for h in HEADS]] = p
                out.to_parquet(folder / f"{name}-predictions.parquet", index=False)
            receipt = {"year": year, "seed": seed, "arm": arm, "train_rows": len(train),
                       "train_races": int(train.race_id.nunique()), "training_cutoff": cutoff,
                       "label_sums": labels.sum(axis=0).tolist(), "rounds": booster.num_trees(),
                       "elapsed_s": time.monotonic() - started, "roundtrip_max_abs_difference": difference,
                       "hashes": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}}
            write(folder / "receipt.json", receipt)
            receipts.append(receipt)
            print(f"year={year} seed={seed} arm={arm} elapsed={receipt['elapsed_s']:.1f}s", flush=True)
            del booster, dataset
    return receipts


def fit_all():
    verify()
    started = time.monotonic()
    receipts = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fit_year, year) for year in YEARS]
        for future in as_completed(futures):
            receipts.extend(future.result())
    if len(receipts) != CONFIG["max_fits"]:
        raise ValueError("Fit count differs")
    write(OUT / "fit-summary.json", {"fits": receipts, "elapsed_s": time.monotonic() - started})


def incumbent_history(frame):
    values = []
    for seed in range(1, 16):
        source = pd.read_parquet(seed_path(seed), columns=KEYS + ["odds", "pred"])
        source["p"] = np.clip((1 + source.pred / 100) / source.odds, 1e-6, 1 - 1e-6)
        merged = frame[KEYS].merge(source[KEYS + ["p"]], on=KEYS, how="left", validate="one_to_one")
        if merged.p.isna().any():
            raise ValueError("Incumbent reference missing historical keys")
        values.append(merged.p.to_numpy())
    return np.mean(values[:3], axis=0), np.mean(values, axis=0)


def incumbent_replay(frame):
    from horseracing_training import market_ev
    model = market_ev.EnsembleMarketEvModel.load(INCUMBENT, "mev-ens15-jrdb-v5")
    boosters, _ = model.load_members(model.booster_manifest_for_year(2026))
    x = model.design_matrix(frame)
    values = [b.predict(x, num_threads=1) for b in boosters]
    return np.mean(values[:3], axis=0), np.mean(values, axis=0)


def ensemble(cohort):
    full = pd.read_parquet(OUT / ("prepared-history.parquet" if cohort == "historical" else f"prepared-{cohort}.parquet"))
    full = full.loc[full.year.isin(YEARS)].reset_index(drop=True)
    result = metadata(full)
    for arm in WEIGHTS:
        by_year = []
        for year in (YEARS if cohort == "historical" else (2026,)):
            members = []
            for seed in SEEDS:
                folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" / arm
                receipt = json.loads((folder / "receipt.json").read_text())
                for name, digest in receipt["hashes"].items():
                    if sha(folder / name) != digest:
                        raise ValueError("Fit artifact changed")
                members.append(pd.read_parquet(folder / f"{cohort}-predictions.parquet"))
            first = members[0][KEYS].copy()
            for member in members[1:]:
                if not member[KEYS].equals(first[KEYS]):
                    raise ValueError("Seed keys/order changed")
            for h in HEADS:
                first[arm + "_" + h] = np.mean([m["p_" + h].to_numpy() for m in members], axis=0)
            by_year.append(first)
        result = result.merge(pd.concat(by_year, ignore_index=True), on=KEYS, how="left", validate="one_to_one")
    p3, p15 = incumbent_history(full) if cohort == "historical" else incumbent_replay(full)
    result["incumbent3_win"], result["incumbent15_win"] = p3, p15
    if cohort == "historical":
        result["payout_yen"] = result.won * result.odds * 100
    for arm in WEIGHTS:
        if not (result[arm + "_win"].le(result[arm + "_top2"]) & result[arm + "_top2"].le(result[arm + "_top3"])).all():
            raise ValueError("Head order violated")
    return result


def bce(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())


def statistics(frame, arm):
    y, p = frame.won.to_numpy(float), frame[arm + "_win"].to_numpy(float)
    sums = frame.groupby("race_id")[arm + "_win"].transform("sum").to_numpy()
    selected = p * frame.odds.to_numpy() > 1.2
    chosen = frame.loc[selected]
    n = len(chosen)
    paid = float(chosen.payout_yen.sum())
    daily = frame.assign(n_bets=selected.astype(int), stake_yen=selected * 100,
                         return_yen=selected * frame.payout_yen).groupby("race_date").agg(
        n_races=("race_id", "nunique"), n_bets=("n_bets", "sum"), stake_yen=("stake_yen", "sum"),
        return_yen=("return_yen", "sum"))
    daily["profit_yen"] = daily.return_yen - daily.stake_yen
    daily["arm"] = arm
    quality = {"winner_nll": float(-np.log(np.clip(p[y == 1] / sums[y == 1], 1e-15, 1)).mean()),
               "win_brier": float(np.mean((y - p) ** 2)), "win_binary_logloss": bce(y, p),
               "win_ece": base.expected_calibration_error(y, p),
               "sum_p_mean": float(frame.groupby("race_id")[arm + "_win"].sum().mean())}
    for h in ("top2", "top3"):
        quality[h + "_binary_logloss"] = bce(frame["y_" + h].to_numpy(), frame[arm + "_" + h].to_numpy()) if arm in WEIGHTS else None
    expected_wins = float(p[selected].sum())
    return {"n_bets": n, "n_hits": int(chosen.won.sum()), "stake_yen": n * 100,
            "return_yen": paid, "profit_yen": paid - n * 100, "roi": paid / (n * 100) if n else None,
            "selected_actual_over_expected_wins": float(chosen.won.sum() / expected_wins) if expected_wins else None,
            **quality}, daily.reset_index()


def compare(frame, bootstrap=True):
    arms, daily = {}, {}
    for arm in [*WEIGHTS, "incumbent3", "incumbent15"]:
        arms[arm], daily[arm] = statistics(frame, arm)
    a, c = arms["auxiliary"], arms["control"]
    contrast = {"roi_difference": a["roi"] - c["roi"] if a["roi"] is not None and c["roi"] is not None else None,
                "profit_difference_yen": a["profit_yen"] - c["profit_yen"],
                "profit_per_race_difference": (a["profit_yen"] - c["profit_yen"]) / frame.race_id.nunique(),
                "nll_difference": a["winner_nll"] - c["winner_nll"],
                "roi_difference_interval": None, "profit_per_race_difference_interval": None}
    if bootstrap and frame.race_date.nunique() > 1:
        n_days = len(daily["control"])
        counts = np.random.default_rng(20261115).multinomial(n_days, np.full(n_days, 1 / n_days), size=4000)
        reps = {}
        profit = {}
        for arm in WEIGHTS:
            by = daily[arm]
            den = counts @ by.stake_yen.to_numpy(float)
            reps[arm] = np.divide(counts @ by.return_yen.to_numpy(float), den,
                                  out=np.full(4000, np.nan), where=den > 0)
            profit[arm] = (counts @ by.profit_yen.to_numpy(float)) / (counts @ by.n_races.to_numpy(float))
        for key, values in [("roi_difference_interval", reps["auxiliary"] - reps["control"]),
                            ("profit_per_race_difference_interval", profit["auxiliary"] - profit["control"])]:
            finite = values[np.isfinite(values)]
            contrast[key] = np.quantile(finite, [.0125, .9875]).tolist() if len(finite) else None
        contrast["undefined_roi_bootstrap_replicates"] = int(np.count_nonzero(~np.isfinite(reps["auxiliary"] - reps["control"])))
    supported = all(contrast[k] is not None and contrast[k][0] > 0 for k in
                    ("roi_difference_interval", "profit_per_race_difference_interval"))
    contrast["roi_and_profit_improvement_supported"] = supported
    return {"n_races": int(frame.race_id.nunique()), "n_horses": len(frame), "n_days": int(frame.race_date.nunique()),
            "arms": arms, "contrasts": {"auxiliary_minus_control": contrast}}, pd.concat(daily.values(), ignore_index=True)


def score():
    verify()
    report = {"config": CONFIG, "cohorts": {}}
    for cohort in ["historical", *COHORTS]:
        frame = ensemble(cohort)
        frame.to_parquet(OUT / f"{cohort}-predictions.parquet", index=False)
        summary, daily = compare(frame)
        summary["settlement"] = "stored closing odds proxy" if cohort == "historical" else "official win payouts at saved pre-race quotes"
        summary["by_year"] = {str(year): compare(group, bootstrap=False)[0] for year, group in frame.groupby("year")}
        report["cohorts"][cohort] = summary
        daily.to_parquet(OUT / f"{cohort}-daily.parquet", index=False)
    supported = [k for k, v in report["cohorts"].items() if v["contrasts"]["auxiliary_minus_control"]["roi_and_profit_improvement_supported"]]
    report["decision"] = {"supported_cohorts": supported, "can_adopt": False,
                          "status": "screen_completed", "untouched_holdout": False,
                          "scope": "one fixed constrained auxiliary-label recipe, 3seed; not all auxiliary methods"}
    write(OUT / "report.json", report)
    write(OUT / "score-sha256.json", {p.name: sha(p) for p in OUT.glob("*.parquet")})
    print(json.dumps({k: v["contrasts"] for k, v in report["cohorts"].items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit", "score"])
    args = parser.parse_args()
    {"freeze": freeze, "fit": fit_all, "score": score}[args.action]()
