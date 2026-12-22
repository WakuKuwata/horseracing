"""Fixed two-arm style-unification replay on historical judgement quotes.

Both pace inputs and new styles are retrospective reconstructions. No database access.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import importlib.util
import json
import platform
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


STYLE_SOURCE = ROOT / "scripts/roi_explore/style_unification_20261103/features.py"
FULL_SOURCE = ROOT / "scripts/roi_explore/relative_ability_full_replay_20261103/run.py"
style = module("style_replay_features", STYLE_SOURCE)
full = module("style_replay_full", FULL_SOURCE)
metrics = full.metrics
sha, write = full.sha, full.write
KEYS = ["race_id", "horse_id"]
OUT = ROOT / "artifacts/style-unification-replay-20261103"
TRAIN = ROOT / "artifacts/style-unification-20261103"
OLD_REPLAY = ROOT / "artifacts/relative-ability-replay-20261103"
RAW = ROOT / "artifacts/market_ev/rows_2007.parquet"
PLAN = ROOT / "docs/plan/style-unification-replay-20261103.md"
NATIVE = Path(lgb.basic._LIB._name).resolve()
NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
SOURCES = full.SOURCES
ARMS = ["weighted77_unified", "weighted77_original", "pace91_unified", "pace91_original"]
PAIRS = [(ARMS[0], ARMS[1]), (ARMS[2], ARMS[3])]
CONFIG = {"candidate": "style-unification-judgement-replay-v1", "seeds": [1, 2, 3],
    "arms": ARMS, "changed": {"weighted77": ["prev_running_style"], "pace91": ["prev_running_style", *style.STYLE_PACE]},
    "lag_pool": "all STARTED flat rows2007 before quality filtering, <=2026-06-26, plus frozen delta STARTED flat",
    "pace_pool": "143 raw plus frozen delta; strict history day<target plus result-free synthetic field",
    "categories": "original same-arm/year train-only dictionaries, unchanged",
    "normalization": "mean3 raw binary p then full started field sum normalization",
    "threshold_strict_gt": 1.2, "policies": ["flat100", "budget1000"],
    "bootstrap": {"b": 20000, "seed": 20261103, "roi_family": 4, "nll_family": 2,
                  "block": "all common eligible days including zero-purchase; one-day CI null"},
    "accuracy": {"nll": "official payout>0 winner", "top1": "p desc, horse_number then horse_id ascending",
                 "brier": "mean race sum((normalized_p-y)^2)", "ece": "all horses equal weight,10 equal-width bins; p=1 in last bin"},
    "new_inputs_retrospectively_reconstructed": True, "pace_original14_retrospectively_reconstructed": True,
    "native_sha256": NATIVE_SHA,
    "outcomes_previously_seen": True, "can_adopt": False, "eligible_for_verdict": False}


def same_styles(left, right):
    return left.astype("string").fillna("<MISSING>").equals(right.astype("string").fillna("<MISSING>"))


def delta_lag_source(history):
    # Frozen inputs use Japanese enum values; accept the flat English equivalents too.
    r = history.races.loc[pd.to_datetime(history.races.race_date).gt("2026-06-26") & history.races.track_type.isin(["turf", "dirt", "芝", "ダ"]),
                          ["race_id", "race_date", "track_type"]]
    return history.race_horses.loc[history.race_horses.entry_status.eq("started"), KEYS + ["running_style"]].merge(
        r, on="race_id", how="inner", validate="many_to_one")


def lag_source(history):
    base = style.load_lag_history(RAW)
    assert len(base) == 919434
    delta = delta_lag_source(history)
    base["race_date"] = pd.to_datetime(base.race_date)
    result = pd.concat([base, delta], ignore_index=True, sort=False)
    style.old.validate_keys(result, "full lag source")
    if result.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous STARTED flat lag appearances")
    return result


def prepare_frame(history, unified, lag, original, *, callback=None):
    retained, coverage = full.target_coverage(original)
    retained = retained.reset_index(drop=True)
    if retained.empty:
        raise ValueError("No complete target fields")
    ref = retained[KEYS + ["race_date", "horse_number", "field_size"]]
    prev_old = style.previous_style(lag, ref)
    prev_new = style.previous_style(lag, ref, value="unified_style")
    if not same_styles(prev_old.prev_running_style, retained.prev_running_style):
        raise ValueError("Neutral previous style fails saved input A/A")
    parts_old, parts_new, ledger = [], [], []
    dates = pd.to_datetime(retained.race_date).dt.strftime("%Y-%m-%d")
    for day in sorted(dates.unique()):
        target = retained.loc[dates.eq(day)].reset_index(drop=True)
        neutral, excluded = full.day_frames(history, target)
        changed, excluded_new = full.day_frames(unified, target)
        assert excluded == excluded_new
        reference = target[KEYS + ["race_date", "horse_number", "field_size"]]
        a = style.pace_features(neutral, reference)
        b = style.pace_features(changed, reference)
        untouched = [c for c in style.PACE if c not in style.STYLE_PACE]
        pd.testing.assert_frame_equal(a[KEYS + untouched], b[KEYS + untouched], check_exact=True)
        parts_old.append(a); parts_new.append(b)
        ledger.append({"day": day, "races": int(target.race_id.nunique()), "history_excluded_races": excluded})
        if callback:
            callback(day, len(target))
    frames = {}
    for label, pieces, previous in [("original", parts_old, prev_old), ("unified", parts_new, prev_new)]:
        additions = pd.concat(pieces, ignore_index=True)
        aligned = retained[KEYS].merge(additions, on=KEYS, how="left", validate="one_to_one", sort=False)
        assert aligned[KEYS].equals(retained[KEYS])
        out = retained.copy()
        out[style.PACE] = aligned[style.PACE]
        if label == "unified":
            out["prev_running_style"] = previous.prev_running_style.to_numpy()
        unchanged = [c for c in retained.columns if c != "prev_running_style"]
        pd.testing.assert_frame_equal(out[unchanged], retained[unchanged], check_exact=True)
        frames[label] = out
    provenance = prev_old.rename(columns={"prev_running_style": "old_prev_style"}).merge(
        prev_new[KEYS + ["prev_running_style"]].rename(columns={"prev_running_style": "unified_prev_style"}),
        on=KEYS, validate="one_to_one", sort=False)
    return frames, provenance, {"coverage": coverage, "days": ledger,
        "original_rows": len(original), "prepared_rows": len(retained), "prepared_races": int(retained.race_id.nunique()),
        "neutral_prev_mismatches": 0, "changed_prev_rows": int((~(prev_old.prev_running_style.astype("string").fillna("<M>") ==
            prev_new.prev_running_style.astype("string").fillna("<M>"))).sum())}


def control_folders(arm):
    base = ROOT / "artifacts/143-existing-feature-roi"
    if arm.startswith("weighted77"):
        return [base / f"weighted_models/seed_{s:02}/year_2026/weighted_baseline" for s in [1, 2, 3]]
    return [base / f"models/seed_{s:02}/year_2026/pace" for s in [1, 2, 3]]


def folders(arm):
    if arm.endswith("original"):
        return control_folders(arm)
    return [TRAIN / "fits/year_2026" / arm.split("_")[0] / f"seed_{s:02}" for s in [1, 2, 3]]


def source_paths():
    return list(dict.fromkeys([Path(__file__), STYLE_SOURCE, FULL_SOURCE, PLAN,
        NATIVE, ROOT / "scripts/tests/test_style_unification_replay_20261103.py", *style.source_files(), *full.source_paths()]))


def assert_native():
    assert not os.environ.get("HORSERACING_QUERY_BAGGING_LIB")
    assert NATIVE.is_relative_to(ROOT / "training/.venv")
    assert lgb.__version__ == "4.6.0" and sha(NATIVE) == NATIVE_SHA


def verify_manifest(folder, filename):
    for name, digest in json.loads((folder / filename).read_text()).items():
        assert sha(folder / name) == digest, str(folder / name)


def prepare(out):
    assert_native()
    out.mkdir(parents=True, exist_ok=False)
    history = full.load_combined(full.OUT)
    unified, classifications = style.classify_frames(history)
    lag = style.classify_lag_source(lag_source(history), classifications)
    paths = [*source_paths(), RAW, *SOURCES.values(), full.OUT / "delta/manifest.json",
        *(full.OUT / "delta" / f"{n}.parquet" for n in ["races", "race_horses", "race_results"]),
        *(style.old.ROOT / "artifacts/143-existing-feature-roi/data" / f"{n}.parquet" for n in ["races", "race_horses", "race_results"]),
        ROOT / "artifacts/143-existing-feature-roi/data/manifest.json",
        OLD_REPLAY / "protocol.json", OLD_REPLAY / "protocol-sha256.json", OLD_REPLAY / "output-sha256.json", OLD_REPLAY / "independent-audit.json",
        *(OLD_REPLAY / f"{c}.parquet" for c in SOURCES)]
    verify_manifest(OLD_REPLAY, "output-sha256.json")
    assert sha(OLD_REPLAY/"protocol.json") == json.loads((OLD_REPLAY/"protocol-sha256.json").read_text())["sha256"]
    validate_protocol(OLD_REPLAY/"protocol.json", "input_source_model_sha256")
    for arm in [ARMS[1], ARMS[3]]:
        for folder in control_folders(arm):
            paths.extend(folder / n for n in ["model.txt", "feature_spec.json", "receipt.json"])
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    reports = {}
    for cohort, path in SOURCES.items():
        original = pd.read_parquet(path).reset_index(drop=True)
        frames, provenance, report = prepare_frame(history, unified, lag, original,
            callback=lambda d, n: print(f"{cohort} day={d} rows={n}", flush=True))
        # Saved old weighted3 means are the body A/A; no candidate model is read here.
        raw = np.mean([metrics.helper.model_predict(frames["original"], f, "binary") for f in control_folders(ARMS[1])], axis=0)
        old = original[KEYS].merge(pd.read_parquet(OLD_REPLAY / f"{cohort}.parquet"), on=KEYS, sort=False, validate="one_to_one")
        assert old[KEYS].equals(original[KEYS])
        expected = frames["original"][KEYS].merge(old[KEYS + ["weighted3_normalized_p_raw"]], on=KEYS, sort=False, validate="one_to_one")
        np.testing.assert_array_equal(raw, expected.weighted3_normalized_p_raw)
        report["weighted77_control_raw_bit_parity"] = True
        for label, frame in frames.items():
            with (out / f"{cohort}-{label}.parquet").open("xb") as handle:
                frame.to_parquet(handle, index=False)
        with (out / f"{cohort}-provenance.parquet").open("xb") as handle:
            provenance.to_parquet(handle, index=False)
        reports[cohort] = report
    validate_protocol(out / "prepare-protocol.json", "input_source_sha256")
    delta_lag = delta_lag_source(history)
    write(out / "prepare-report.json", {"config": CONFIG, "lag_rows": len(lag), "delta_started_flat_rows": len(delta_lag),
        "delta_started_flat_last_day": str(pd.to_datetime(delta_lag.race_date).max().date()), "cohorts": reports, "candidate_predictions": 0,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__}})
    write(out / "prepared-sha256.json", {p.name: sha(p) for p in out.iterdir() if p.is_file() and not p.name.endswith(".log")})


def validate_protocol(path, key):
    protocol = json.loads(path.read_text())
    for name, digest in protocol[key].items():
        assert sha(ROOT / name) == digest, name
    return protocol


def freeze(out):
    assert_native()
    validate_protocol(out / "prepare-protocol.json", "input_source_sha256")
    verify_manifest(out, "prepared-sha256.json")
    assert sha(TRAIN / "protocol.json") == json.loads((TRAIN / "protocol-sha256.json").read_text())["sha256"]
    validate_protocol(TRAIN / "protocol.json", "input_and_source_sha256")
    paths = [*source_paths(), TRAIN / "protocol.json", TRAIN / "protocol-sha256.json", out / "prepared-sha256.json",
             *(out / n for n in json.loads((out / "prepared-sha256.json").read_text()))]
    for arm in ARMS:
        for folder, original in zip(folders(arm), control_folders(arm), strict=True):
            recipe = json.loads((folder / "feature_spec.json").read_text())
            old = json.loads((original / "feature_spec.json").read_text())
            assert recipe["training_cutoff"] < "2026-01-01"
            assert recipe["cat_maps"] == old["cat_maps"]
            assert recipe["features"] == old["features"] and recipe["cats"] == old["cats"]
            receipt = json.loads((folder / "receipt.json").read_text())
            for name in ["model.txt", "feature_spec.json"]:
                assert sha(folder / name) == receipt["hashes"][name]
            paths.extend(folder / n for n in ["model.txt", "feature_spec.json", "receipt.json"])
    write(out / "score-protocol.json", {"config": CONFIG, "input_source_model_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(out / "score-protocol-sha256.json", {"sha256": sha(out / "score-protocol.json")})


def accuracy(frame, arm):
    p = frame[arm + "_p"].to_numpy(float)
    y = frame.payout_yen.gt(0).to_numpy(float)
    if not frame.assign(_y=y).groupby("race_id")._y.sum().eq(1).all():
        raise ValueError("Official winner is not unique")
    work = frame[["race_id", "race_date", "horse_number", "horse_id"]].copy()
    work["p"], work["y"], work["sq"] = p, y, (p-y)**2
    winners = work.loc[work.y.eq(1), ["race_id", "race_date"]].copy()
    winners["nll"] = -np.log(p[y.astype(bool)])
    best = work.sort_values(["p", "horse_number", "horse_id"], ascending=[False, True, True], kind="stable").drop_duplicates("race_id")
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(float(mask.mean()) * abs(float(p[mask].mean() - y[mask].mean()))
              for i in range(10) if (mask := bins == i).any())
    return {"winner_nll": float(winners.nll.mean()), "top1_accuracy": float(best.y.mean()),
            "brier": float(work.groupby("race_id").sq.sum().mean()), "ece": ece}, winners


def evaluate(frame):
    days = sorted(frame.race_date.unique())
    counts = (np.random.default_rng(20261103).multinomial(len(days), np.full(len(days), 1/len(days)), size=20000)
              if len(days) > 1 else None)
    acc, nll = {}, {}
    for arm in ARMS:
        acc[arm], winners = accuracy(frame, arm)
        nll[arm] = winners.groupby("race_date").nll.agg(["sum", "count"]).reindex(days)
    contrasts = {}
    for a, b in PAIRS:
        c = {"difference": acc[a]["winner_nll"] - acc[b]["winner_nll"], "ci95": None, "family95_ci": None}
        if counts is not None:
            delta = (counts @ (nll[a]["sum"] - nll[b]["sum"]).to_numpy()) / (counts @ nll[a]["count"].to_numpy())
            c["ci95"] = np.percentile(delta, [2.5,97.5]).tolist()
            c["family95_ci"] = np.percentile(delta, [1.25,98.75]).tolist()
        contrasts[a] = c
    policies = {}
    n_races = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
    for policy in CONFIG["policies"]:
        stats, daily = {}, {}
        for arm in ARMS:
            amounts = metrics.stakes(frame, arm + "_ev", policy)
            returned = amounts / 100 * frame.payout_yen.to_numpy(float)
            table = frame[["race_id", "race_date", "post_time"]].copy()
            table["stake"], table["returned"] = amounts, returned
            daily[arm] = table.groupby("race_date")[["stake", "returned"]].sum().reindex(days, fill_value=0)
            race = table.groupby(["post_time", "race_id"])[["stake", "returned"]].sum().sort_index()
            cum = np.r_[0., np.cumsum(race.returned-race.stake)]
            stake, ret = int(amounts.sum()), int(round(returned.sum()))
            stats[arm] = {"n_bets": int((amounts>0).sum()), "n_hits": int(((amounts>0)&frame.payout_yen.gt(0)).sum()),
                "stake_yen": stake, "return_yen": ret, "profit_yen": ret-stake, "roi": ret/stake if stake else None,
                "max_drawdown_yen": int(np.max(np.maximum.accumulate(cum)-cum)),
                "profit_with_top5_returns_zero_yen": ret-stake-int(np.sort(returned)[-5:].sum())}
            frame[arm+"_"+policy+"_stake"] = amounts
        contrasts_roi = {}
        for a,b in PAIRS:
            c = {"roi_difference": stats[a]["roi"]-stats[b]["roi"] if stats[a]["roi"] is not None and stats[b]["roi"] is not None else None,
                 "profit_difference_yen": stats[a]["profit_yen"]-stats[b]["profit_yen"],
                 "roi_ci95": None, "roi_family95_ci": None, "profit_ci95_yen": None, "profit_family95_ci_yen": None,
                 "profit_per_race_ci95": None, "profit_per_race_family95_ci": None, "undefined_roi_replicates": None}
            if counts is not None:
                an,ad = counts@daily[a].returned.to_numpy(),counts@daily[a].stake.to_numpy()
                bn,bd = counts@daily[b].returned.to_numpy(),counts@daily[b].stake.to_numpy()
                roi = np.divide(an,ad,out=np.full(20000,np.nan),where=ad>0)-np.divide(bn,bd,out=np.full(20000,np.nan),where=bd>0)
                valid = np.isfinite(roi); c["undefined_roi_replicates"] = int((~valid).sum())
                if valid.any():
                    c["roi_ci95"] = np.percentile(roi[valid],[2.5,97.5]).tolist()
                    c["roi_family95_ci"] = np.percentile(roi[valid],[.625,99.375]).tolist()
                profit = (an-ad)-(bn-bd)
                c["profit_ci95_yen"] = np.percentile(profit,[2.5,97.5]).tolist()
                c["profit_family95_ci_yen"] = np.percentile(profit,[.625,99.375]).tolist()
                c["profit_per_race_ci95"] = np.percentile(profit/(counts@n_races),[2.5,97.5]).tolist()
                c["profit_per_race_family95_ci"] = np.percentile(profit/(counts@n_races),[.625,99.375]).tolist()
            contrasts_roi[a] = c
        policies[policy] = {"arms": stats, "candidate_minus_control": contrasts_roi}
    return {"n_races": int(frame.race_id.nunique()), "n_days": len(days), "accuracy": acc,
            "nll_candidate_minus_control": contrasts, "policies": policies}


def score(out):
    assert_native()
    assert sha(out/"score-protocol.json") == json.loads((out/"score-protocol-sha256.json").read_text())["sha256"]
    protocol = validate_protocol(out/"score-protocol.json", "input_source_model_sha256")
    assert protocol["config"] == CONFIG
    reports = {}
    for cohort in SOURCES:
        frames = {s: pd.read_parquet(out/f"{cohort}-{s}.parquet").reset_index(drop=True) for s in ["original","unified"]}
        result = frames["original"].copy()
        result["race_date"] = result.race_date.astype(str)
        for arm in ARMS:
            frame = frames["unified" if arm.endswith("unified") else "original"]
            predictions = [metrics.helper.model_predict(frame,folder,"binary") for folder in folders(arm)]
            for seed,p in enumerate(predictions,1):
                result[f"{arm}_seed{seed:02}_p_raw"] = p
            raw = np.mean(predictions,axis=0)
            result[arm+"_p_raw"] = raw
            result[arm+"_p"] = metrics.full_field_normalize(raw,result.race_id)
            result[arm+"_ev"] = result[arm+"_p"]*result.odds
        reports[cohort] = evaluate(result)
        with (out/f"{cohort}-predictions.parquet").open("xb") as handle:
            result.to_parquet(handle,index=False)
    write(out/"report.json", {"config": CONFIG,"cohorts": reports})
    write(out/"output-sha256.json", {p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="output-sha256.json" and not p.name.endswith(".log")})
    print(json.dumps(reports,ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","freeze","score"])
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    {"prepare":prepare,"freeze":freeze,"score":score}[args.action](args.out.resolve())
