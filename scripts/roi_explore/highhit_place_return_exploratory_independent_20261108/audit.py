"""No-fit independent recomputation of the single frozen exploratory pass.

No study/scientific helper is imported. Finite-k probabilities use exhaustive
subset enumeration; mean predictions, accounting and decisions use local math.
CLI: python -B audit.py --protocol FROZEN_AUDIT_PROTOCOL.json
Protocol exact keys: recipe, files_sha256, study_protocol_path, score_root,
runtime_path, output_path. No study output or protocol is modified.
"""
# ruff: noqa: E402 -- thread limits precede numerical imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import ctypes
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_place_return_exploratory_independent_20261108/audit.py"
SCORE = "artifacts/highhit-place-return-exploratory-20261108/coordinator-private/run-first"
RECIPE = "highhit_place_return_exploratory_independent_v1"
ORDER = ["race_date", "race_id", "horse_number"]
ID = ORDER + ["horse_id"]
KEYS = ["race_id", "horse_id"]
ARMS = {"market_mean": ["a", "b"], "ability_mean": ["a", "b", "c"]}
WEAK = "legacy_db_internal_consistency_only"
PDF = "qualified_pdf_settlement_fact_only_asof_k_unproven"
SEED, REPS, ALPHA = 20261107, 40000, .05 / 108
FALSE = ["can_adopt", "eligible_for_formal_verdict", "goal_achieved"]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path(relative):
    p = Path(relative)
    need(not p.is_absolute() and ".." not in p.parts, "relative-path")
    resolved = (ROOT / p).resolve()
    need(resolved.is_relative_to(ROOT), "repository-path")
    return resolved


def load(relative):
    return json.loads(path(relative).read_text())


def same(actual, expected, context):
    if expected is None:
        need(actual is None, context)
    else:
        need(actual is not None and np.isclose(actual, expected, rtol=1e-11, atol=1e-10), context)


def equal_values(left, right, columns, context):
    a, b = left.sort_values(ID).reset_index(drop=True), right.sort_values(ID).reset_index(drop=True)
    need(len(a) == len(b), context)
    for name in columns:
        if pd.api.types.is_numeric_dtype(a[name]) and pd.api.types.is_numeric_dtype(b[name]):
            need(np.allclose(a[name].to_numpy(float), b[name].to_numpy(float), rtol=0, atol=1e-10, equal_nan=True), context)
        else:
            need(a[name].fillna("<UNKNOWN>").tolist() == b[name].fillna("<UNKNOWN>").tolist(), context)


def verify_files(mapping):
    for relative, expected in mapping.items():
        need(sha(path(relative)) == expected, "frozen-file-sha")


def verify_runtime(runtime, inputs):
    need(set(runtime) == {"python_executable", "files_sha256", "native_files_sha256"}, "runtime-schema")
    need(str(Path(sys.executable).resolve()) == runtime["python_executable"], "runtime-executable")
    bound = {**runtime["files_sha256"], **runtime["native_files_sha256"]}
    for filename, expected in bound.items():
        need(Path(filename).is_absolute() and sha(filename) == expected, "runtime-file-sha")
    for mod in tuple(sys.modules.values()):
        origin = getattr(mod, "__file__", None)
        if origin is None:
            continue
        p = Path(origin)
        if p.suffix == ".pyc":
            p = Path(importlib.util.source_from_cache(str(p)))
        p = p.resolve()
        source_bound = p.is_relative_to(ROOT) and str(p.relative_to(ROOT)) in inputs
        need(str(p) in bound or source_bound, "unknown-loaded-origin")
    need(sys.platform == "darwin", "fixed-platform")
    lib = ctypes.CDLL(None)
    lib._dyld_image_count.restype = ctypes.c_uint32
    lib._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    lib._dyld_get_image_name.restype = ctypes.c_char_p
    for index in range(lib._dyld_image_count()):
        value = lib._dyld_get_image_name(index)
        if value:
            p = Path(os.fsdecode(value)).resolve()
            if not str(p).startswith(("/System/Library/", "/usr/lib/")):
                need(str(p) in bound, "unknown-loaded-native")


def whole(frame, year):
    need(not frame.empty and not frame.duplicated(KEYS).any() and
         not frame.duplicated(["race_id", "horse_number"]).any(), "whole-identity")
    need(frame.year.eq(year).all() and frame.race_date.str.startswith(str(year)).all(), "whole-year")
    groups = frame.groupby("race_id", sort=False)
    need(groups.size().eq(groups.n.first()).all() and groups.n.nunique().eq(1).all() and
         groups.race_date.nunique().eq(1).all() and frame.n.between(2, 18).all(), "whole-field")
    need(np.array_equal(frame.k, np.where(frame.n <= 7, 2, 3)), "research-k")
    for field, target in [("q", 1), ("p_win", 1), ("p_original", groups.k.first()), ("r0", groups.k.first())]:
        need(np.isfinite(frame[field]).all() and frame[field].between(0, 1).all() and
             np.allclose(groups[field].sum(), target, atol=1e-10, rtol=0), "whole-probabilities")
    inverse = 1 / frame.closing_win_odds
    need(np.allclose(frame.q, inverse / inverse.groupby(frame.race_id).transform("sum"), atol=1e-12, rtol=0), "normalized-win-price")
    p, r = np.clip(frame.p_original, 1e-12, 1 - 1e-12), np.clip(frame.r0, 1e-12, 1 - 1e-12)
    residual = np.log(p / (1 - p)) - np.log(r / (1 - r))
    need(np.allclose(frame.a, np.log(frame.q), atol=1e-12, rtol=0) and
         np.allclose(frame.b, np.log(frame.n / frame.k), atol=1e-12, rtol=0) and
         np.allclose(frame.c, residual, atol=1e-10, rtol=0), "frozen-features")


def enumerate_subsets(frame, score):
    """Independent oracle: enumerate every size-k combination, never DP."""
    counts = frame.groupby("race_id", sort=False).size().to_numpy()
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    need(np.array_equal(np.repeat(frame.race_id.to_numpy()[starts], counts), frame.race_id), "contiguous-field")
    p, logz = np.empty(len(frame)), np.empty(len(frame))
    for n in np.unique(counts):
        k = 2 if n <= 7 else 3
        horse_indices = starts[counts == n, None] + np.arange(n)[None, :]
        combinations = np.array(list(itertools.combinations(range(int(n)), k)), dtype=int)
        scores = score[horse_indices][:, combinations].sum(axis=2)
        shift = scores.max(axis=1, keepdims=True)
        weights = np.exp(scores - shift)
        normalizer = weights.sum(axis=1)
        membership = np.zeros((len(combinations), n))
        membership[np.arange(len(combinations))[:, None], combinations] = 1
        p[horse_indices] = weights @ membership / normalizer[:, None]
        logz[horse_indices] = (np.log(normalizer) + shift[:, 0])[:, None]
    return p, logz


def calibration(frame, record, arm):
    names = ["a"] if arm == "market" else ["a", "c"]
    need(record["feature_order"] == names and record["ddof"] == 0 and record["l2"] == .01 and
         record["bounds"] == [[-5., 5.]] * len(names) and record["initial"] == [0.] * len(names) and
         record["options"] == {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8}, "calibration-recipe")
    year = int(frame.year.iloc[0])
    need(record["train_through"] < f"{year}-01-01", "calibration-cutoff")
    theta = np.asarray(record["theta"])
    standardized = (frame[names].to_numpy(float) - record["mean"]) / record["std"]
    score = np.log(frame.q.to_numpy()) + standardized @ theta
    marginal, logz = enumerate_subsets(frame, score)
    for column, value in [(f"p_{arm}", marginal), (f"score_{arm}", score), (f"logz_{arm}", logz)]:
        need(np.allclose(frame[column], value, atol=1e-10, rtol=0), "enumerated-calibration-prediction")
    need(all(record[field] is False for field in FALSE), "calibration-formal-flags")


def audit_mean(train, future, record, arm, year):
    names = ARMS[arm]
    values = train[["a", "b", "c"]].to_numpy(float)
    mean, sd = values.mean(axis=0), values.std(axis=0)
    zero = sd == 0
    sd[zero] = 1
    count = len(names)
    need(record["train_years"] == ([2024] if year == 2025 else [2024, 2025]) and
         record["apply_year"] == year and record["train_through"] < f"{year}-01-01" and
         record["feature_order"] == ["intercept", *names], "mean-time-recipe")
    need(np.allclose(record["mean"], mean[:count], atol=1e-12, rtol=0) and
         np.allclose(record["std"], sd[:count], atol=1e-12, rtol=0) and
         np.array_equal(record["zero_std"], zero[:count]), "mean-training-statistics")
    theta = np.asarray(record["theta"], float)
    x = np.column_stack([np.ones(len(train)), (train[names].to_numpy() - mean[:count]) / sd[:count]])
    weights = np.reciprocal(train.n.to_numpy(float)) / train.race_id.nunique()
    target = train.return_yen.to_numpy() / 100
    eta, penalty = x @ theta, np.r_[0., theta[1:]]
    loss = np.sum(weights * (np.exp(eta) - target * eta)) + .005 * np.dot(penalty, penalty)
    gradient = np.sum(x * (weights * (np.exp(eta) - target))[:, None], axis=0) + .01 * penalty
    same(record["optimizer"]["objective"], loss, "mean-objective")
    need(np.allclose(record["optimizer"]["gradient"], gradient, atol=1e-9, rtol=1e-10), "mean-gradient")
    same(record["optimizer"]["projected_gradient_inf"], np.max(np.abs(theta - np.clip(theta - gradient, -5, 5))), "mean-projected-gradient")
    z = np.column_stack([np.ones(len(future)), (future[names].to_numpy() - mean[:count]) / sd[:count]])
    need(np.allclose(future[f"mu_{arm}"], np.exp(z @ theta), atol=1e-10, rtol=1e-11), "mean-predictions")
    expected = {"qualified_pdf_settlement"} if year == 2025 else {"qualified_pdf_settlement", "netkeiba"}
    need({item["source_class"] for item in record["teacher_provenance"]} == expected and
         all(record[field] is False for field in FALSE), "mean-teacher-provenance")


def settlement_sources(frames, statuses):
    """Rejoin only saved authoritative facts; do not rerun image qualification."""
    for year in (2024, 2025, 2026):
        if year == 2024:
            relative = "artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01/qualified-started.parquet"
            facts = pd.read_parquet(path(relative), columns=ID + ["official_place_hit", "official_win_hit", "place_return_yen_per100", "win_return_yen_per100"])
            facts = facts.rename(columns={"official_place_hit": "hit", "official_win_hit": "win_hit",
                "place_return_yen_per100": "return_yen", "win_return_yen_per100": "win_return_yen"})
            research = pd.read_parquet(path("artifacts/highhit-place-subset-20261107/score/prepared.parquet"),
                columns=ID + ["y_place"], filters=[("year", "==", 2024)])
            facts = facts.merge(research.rename(columns={"y_place": "y_place_research"}), on=ID, how="left", validate="one_to_one")
        else:
            filename = "training-official-universe.parquet" if year == 2025 else "official-universe.parquet"
            facts = pd.read_parquet(path("artifacts/highhit-place-return-20261107/score/" + filename),
                columns=ID + ["y_place_official", "y_win_official", "place_return_yen", "win_return_yen", "y_place"])
            facts = facts.rename(columns={"y_place_official": "hit", "y_win_official": "win_hit",
                "place_return_yen": "return_yen", "y_place": "y_place_research"})
        need(not facts.duplicated(KEYS).any(), "source-fact-keys")
        source_groups = {rid: set(map(tuple, group[ID].to_numpy())) for rid, group in facts.groupby("race_id")}
        forecast_groups = {rid: set(map(tuple, group[ID].to_numpy())) for rid, group in frames[year].groupby("race_id")}
        accepted = {rid for rid in source_groups.keys() & forecast_groups.keys() if source_groups[rid] == forecast_groups[rid]}
        expected = facts.loc[facts.race_id.isin(accepted)]
        actual = statuses[year].loc[statuses[year].settled]
        if year != 2024:
            need(len(expected) == len(facts) and len(accepted) == {2025: 797, 2026: 2198}[year], "frozen-legacy-universe")
        equal_values(actual, expected, ID + ["hit", "return_yen", "win_hit", "win_return_yen", "y_place_research"], "source-fact-join")
        for hit, amount in [("hit", "return_yen"), ("win_hit", "win_return_yen")]:
            need(actual[hit].isin([0, 1]).all() and np.isfinite(actual[amount]).all() and
                 (actual[amount] >= 0).all() and (actual[amount] % 10 == 0).all() and
                 np.array_equal(actual[amount] > 0, actual[hit] == 1), "source-integer-payout")
        need(np.array_equal(actual.research_teacher_mismatch, actual.y_place_research != actual.hit), "research-horse-mismatch")
        paid_counts = actual.groupby("race_id").hit.sum()
        mismatch = actual.race_id.map(paid_counts).to_numpy() != actual.k.to_numpy()
        need(np.array_equal(actual.research_paid_count_mismatch, mismatch), "research-paid-count-mismatch")


def calibration_training_statistics(score_root):
    train = pd.read_parquet(path("artifacts/highhit-place-subset-20261107/score/prepared.parquet"),
        columns=ID + ["a", "c", "year", "price_consistent"], filters=[("year", ">=", 2021), ("year", "<=", 2023)])
    train = train.loc[train.price_consistent].sort_values(ORDER).reset_index(drop=True)
    need(set(train.year.unique()) == {2021, 2022, 2023} and train.race_date.max() < "2024-01-01", "calibration-train-years")
    values = train[["a", "c"]].to_numpy()
    mean, sd = values.mean(axis=0), values.std(axis=0)
    sd[sd == 0] = 1
    for index, arm in enumerate(("market", "plus_ability")):
        record = load(f"{score_root}/fit-{index + 1:02d}-calibration-2024-{arm}-model.json")
        apply = load(f"{score_root}/calibration-2024-{arm}-application.json")
        count = index + 1
        need(record["train_rows"] == len(train) and record["train_races"] == train.race_id.nunique() and
             record["train_through"] == train.race_date.max(), "calibration-training-scope")
        need(np.allclose(record["mean"], mean[:count], atol=1e-12, rtol=0) and
             np.allclose(record["std"], sd[:count], atol=1e-12, rtol=0), "calibration-training-statistics")
        for field in ("theta", "mean", "std"):
            need(record[field] == apply[field], "calibration-application-model")
        need({p["source_class"] for p in record["teacher_provenance"]} == {"saved_research_teacher"}, "calibration-teacher-provenance")


def selected(forecasts):
    parts = []
    for arm in ARMS:
        for p in (.5, .6, .7):
            for threshold in (1., 1.1, 1.2):
                policy = f"{arm}__place_ge_{round(p * 100):03d}__gross_ge_{round(threshold * 100):03d}"
                chosen = forecasts.loc[(forecasts.p_plus_ability >= p) & (forecasts[f"mu_{arm}"] >= threshold), ID + ["n", "k"]].copy()
                chosen["policy"], chosen["model"] = policy, arm
                chosen["probability_threshold"], chosen["gross_threshold"] = p, threshold
                chosen["p"] = forecasts.loc[chosen.index, "p_plus_ability"]
                chosen["mu"] = forecasts.loc[chosen.index, f"mu_{arm}"]
                chosen["stake_yen"] = 100
                parts.append(chosen)
    return pd.concat(parts, ignore_index=True).sort_values(["policy"] + ORDER).reset_index(drop=True)


def point(bets, universe):
    rows = bets.sort_values(ORDER)
    n = len(rows)
    paid = rows.return_yen.to_numpy(float)
    cumulative = np.r_[0., np.cumsum(paid - 100)]
    streak, longest = 0, 0
    for hit in rows.hit:
        streak = 0 if hit else streak + 1
        longest = max(longest, streak)
    nr, nd = rows.race_id.nunique(), rows.race_date.nunique()
    ur, ud = universe.race_id.nunique(), universe.race_date.nunique()
    return {"n": n, "races": nr, "days": nd, "hits": int(rows.hit.sum()), "stake_yen": 100 * n,
        "return_yen": paid.sum(), "profit_yen": paid.sum() - 100 * n,
        "roi": paid.sum() / (100 * n) if n else None, "hit_rate": rows.hit.sum() / n if n else None,
        "mean_p": rows.p.mean() if n else None,
        "gap_actual_minus_predicted": (rows.hit - rows.p).mean() if n else None,
        "race_coverage": nr / ur if ur else None, "day_coverage": nd / ud if ud else None,
        "max_loss_streak": longest, "max_drawdown_yen": (np.maximum.accumulate(cumulative) - cumulative).max(),
        "points_per_100_races": n * 100 / ur if ur else None, "universe_races": ur, "universe_days": ud,
        "top5_removed_profit_yen": paid.sum() - sum(sorted(paid, reverse=True)[:5]) - 100 * n}


def interval(numerator, denominator):
    good = (denominator > 0) & np.isfinite(numerator) & np.isfinite(denominator)
    return {"ci": np.quantile(numerator[good] / denominator[good], [ALPHA / 2, 1 - ALPHA / 2]).tolist() if good.all() else None,
            "effective_replicates": int(good.sum()), "undefined_replicates": int((~good).sum())}


def sensitivity(bets):
    amounts = bets.sort_values(["return_yen"] + ID, ascending=[False, True, True, True, True], kind="stable").return_yen.to_numpy()
    total, stake = int(sum(amounts)), 100 * len(amounts)
    reduce = max(total - stake, 0)
    removed = 0
    minimum = 0
    while removed < reduce:
        removed += int(amounts[minimum])
        minimum += 1
    top5 = total - int(sum(amounts[:5]))
    return {"top5_paid_zero_return_yen": top5, "top5_paid_zero_profit_yen": top5 - stake,
        "top5_paid_zero_roi": top5 / stake if stake else None,
        "required_return_reduction_yen_for_roi_le_one": reduce,
        "required_return_reduction_fraction": reduce / total if total else None,
        "minimum_highest_return_items_zeroed_for_roi_le_one": minimum,
        "stake_and_selected_keys_fixed": True}


def evaluation(forecasts, selections, summary, saved_daily):
    rng = np.random.default_rng(SEED)
    pools = {}
    for year in (2025, 2026):
        days = sorted(forecasts.loc[forecasts.year == year, "race_date"].unique())
        pools[year] = (days, rng.multinomial(len(days), np.ones(len(days)) / len(days), size=REPS))
    need(summary["bootstrap"]["family"] == 108 and summary["bootstrap"]["replicates"] == REPS and
         summary["bootstrap"]["seed"] == SEED and summary["bootstrap"]["alpha"] == ALPHA and
         summary["bootstrap"]["year_day_pools"] == {str(y): d for y, (d, _) in pools.items()}, "bootstrap-contract")
    bets = selections.merge(forecasts[ID + ["year", "settled", "hit", "return_yen"]], on=ID, how="left", validate="many_to_one")
    need(bets.settled.notna().all() and bets.loc[~bets.settled, ["hit", "return_yen"]].isna().all().all(), "unknown-not-zero")
    policies = [f"{arm}__place_ge_{round(p * 100):03d}__gross_ge_{round(g * 100):03d}"
                for arm in ARMS for p in (.5, .6, .7) for g in (1., 1.1, 1.2)]
    need(len(summary["policies"]) == 54 and len(summary["decisions"]) == 18 and
         {(row["policy"], row["period"]) for row in summary["policies"]} ==
         set(itertools.product(policies, ["main_2025_2026", "late_2026", "diagnostic_2025"])), "all18-allperiods")
    decisions = {}
    for policy in policies:
        chosen = bets.loc[bets.policy == policy]
        known = chosen.loc[chosen.settled]
        vectors = {}
        for year, (days, weights) in pools.items():
            totals = {day: [0., 0., 0., 0., 0., 0.] for day in days}
            for item in known.loc[known.year == year].itertuples():
                row = totals[item.race_date]
                row[0] += 1
                row[1] += item.hit
                row[2] += item.return_yen
                row[3] += item.mu
                row[4] += item.p
                row[5] += item.mu - item.return_yen / 100
            matrix = np.array(list(totals.values()))
            actual = saved_daily.loc[(saved_daily.policy == policy) & (saved_daily.year == year)].sort_values("race_date")
            need(actual.race_date.tolist() == days and np.allclose(actual[["count", "hit", "return_yen", "mu_sum", "p_sum", "gross_error_sum"]], matrix, atol=1e-9, rtol=0), "day-accounting")
            vectors[year] = weights @ matrix
        passed = []
        for period, years in [("main_2025_2026", [2025, 2026]), ("late_2026", [2026]), ("diagnostic_2025", [2025])]:
            row = next(r for r in summary["policies"] if r["policy"] == policy and r["period"] == period)
            f, s = forecasts.loc[forecasts.year.isin(years)], chosen.loc[chosen.year.isin(years)]
            k, u = s.loc[s.settled], f.loc[f.settled]
            metrics = point(k, u)
            for name, expected in metrics.items():
                same(row[name], expected, "point-accounting")
            same(row["mean_mu"], k.mu.mean() if len(k) else None, "mean-mu")
            coverage = row["coverage"]
            for name, expected in {"forecast_rows": len(f), "forecast_races": f.race_id.nunique(), "forecast_days": f.race_date.nunique(),
                "settled_forecast_rows": int(f.settled.sum()), "unknown_forecast_rows": int((~f.settled).sum()),
                "full_forecast_selected_points": len(s), "full_forecast_selected_races": s.race_id.nunique(),
                "settled_selected_points": len(k), "unknown_selected_points": len(s) - len(k),
                "full_forecast_selected_race_coverage": s.race_id.nunique() / f.race_id.nunique()}.items():
                same(coverage[name], expected, "coverage-accounting")
            for name, expected in sensitivity(k).items():
                same(row["sensitivity"][name], expected, "fixed-key-sensitivity")
            need(all(row[field] is False for field in FALSE), "row-formal-flags")
            if period == "diagnostic_2025":
                continue
            values = sum(vectors[year] for year in years)
            intervals = {"roi": interval(values[:, 2], values[:, 0] * 100),
                "hit_rate": interval(values[:, 1], values[:, 0]), "predicted_minus_realized_gross": interval(values[:, 5], values[:, 0])}
            for name, expected in intervals.items():
                actual = row["intervals"][name]
                need(actual["effective_replicates"] == expected["effective_replicates"] and
                     actual["undefined_replicates"] == expected["undefined_replicates"], "bootstrap-effective-reps")
                if expected["ci"] is None:
                    need(actual["ci"] is None, "bootstrap-null")
                else:
                    need(np.allclose(actual["ci"], expected["ci"], atol=1e-9, rtol=1e-11), "bootstrap-interval")
            lower = intervals["roi"]["ci"]
            gate = {"points_ge_300": len(k) >= 300, "purchase_days_ge_50": k.race_date.nunique() >= 50,
                "hit_rate_ge_half": metrics["hit_rate"] is not None and metrics["hit_rate"] >= .5,
                "settlement_universe_race_coverage_ge_tenth": metrics["race_coverage"] is not None and metrics["race_coverage"] >= .1,
                "full_forecast_selection_race_coverage_ge_tenth": coverage["full_forecast_selected_race_coverage"] >= .1,
                "roi_gt_one": metrics["roi"] is not None and metrics["roi"] > 1,
                "corrected_roi_lower_gt_one": lower is not None and lower[0] > 1}
            need(row["exploratory_checks"] == gate, "exploratory-gates")
            passed.append(all(gate.values()))
        decisions[policy] = all(passed)
    for decision in summary["decisions"]:
        need(decision["exploratory_candidate"] == decisions[decision["policy"]] and
             all(decision[field] is False for field in FALSE), "exploratory-decision")
    return sum(decisions.values())


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    need(set(p) == {"recipe", "files_sha256", "study_protocol_path", "score_root", "runtime_path", "output_path"} and
         p["recipe"] == RECIPE and p["score_root"] == SCORE and SOURCE in p["files_sha256"], "audit-protocol")
    output = path(p["output_path"])
    need(not output.exists(), "exclusive-output")
    verify_files(p["files_sha256"])
    study = load(p["study_protocol_path"])
    runtime = load(p["runtime_path"])
    need(runtime == study["runtime"] and all(x in p["files_sha256"] for x in [p["study_protocol_path"], p["runtime_path"], SCORE + "/files-sha256.json"]), "audit-bound-references")
    verify_files(study["files_sha256"])
    verify_runtime(runtime, p["files_sha256"])
    manifest = load(SCORE + "/files-sha256.json")
    output_bindings = {SCORE + "/" + name: expected for name, expected in manifest.items()}
    verify_files(output_bindings)
    frames, statuses = {}, {}
    for year in (2024, 2025, 2026):
        frames[year] = pd.read_parquet(path(f"{SCORE}/year-{year}/forecasts.parquet")).sort_values(ORDER).reset_index(drop=True)
        f = frames[year]
        whole(f, year)
        need(f[["source_class", "coverage_class"]].isna().all().all(), "preseal-source-assertion")
        seal = load(f"{SCORE}/year-{year}/seal-before-settlement.json")
        need(seal["year"] == year and seal["readback_exact"] is True and seal["sealed_before_application_settlement_read"] is True, "prediction-seal")
        need(set(seal["files"]) == ({"forecasts"} if year == 2024 else {"forecasts", "selections"}), "seal-file-set")
        for name, info in seal["files"].items():
            filename = "forecasts.parquet" if name == "forecasts" else "selection-keys.parquet"
            need(Path(info["path"]).resolve() == path(f"{SCORE}/year-{year}/{filename}") and
                 sha(info["path"]) == info["sha256"] and info["readback_exact"] is True, "prediction-seal-sha")
        for arm in ("market", "plus_ability"):
            record = load(f"{SCORE}/calibration-2024-{arm}-application.json") if year == 2024 else load(f"artifacts/highhit-place-subset-20261107/score/models/year_{year}/{arm}.json")
            # Old reused records predate the exploratory formal-verdict fields.
            record = {**record, **{field: record.get(field, False) for field in FALSE}}
            calibration(f, record, arm)
        reference, _ = enumerate_subsets(f, np.log(f.q.to_numpy()))
        need(np.allclose(f.r0, reference, atol=1e-10, rtol=0), "enumerated-reference")
        statuses[year] = pd.read_parquet(path(f"{SCORE}/formal2024-intersection.parquet" if year == 2024 else f"{SCORE}/legacy-{year}-settlement-status.parquet")).sort_values(ORDER).reset_index(drop=True)
        known = statuses[year].loc[statuses[year].settled]
        need(statuses[year].loc[~statuses[year].settled, ["hit", "return_yen", "source_class", "coverage_class"]].isna().all().all(), "unknown-null")
        need(known.source_class.eq("qualified_pdf_settlement" if year == 2024 else "netkeiba").all() and
             known.coverage_class.eq("qualified_started_wholefield" if year == 2024 else "partial").all(), "settlement-source")
        money = known.return_yen.to_numpy(float)
        need(np.isfinite(money).all() and (money >= 0).all() and (money % 10 == 0).all() and
             np.array_equal(money > 0, known.hit == 1), "integer-settlement")
        equal_values(statuses[year], f, ID + ["a", "b", "c", "p_plus_ability"], "forecast-status-identity")
    settlement_sources(frames, statuses)
    calibration_training_statistics(SCORE)
    for year in (2025, 2026):
        train = pd.concat([statuses[y].loc[statuses[y].settled] for y in range(2024, year)], ignore_index=True).sort_values(ORDER).reset_index(drop=True)
        for arm_index, arm in enumerate(ARMS):
            slot = (3 if year == 2025 else 5) + arm_index
            record = load(f"{SCORE}/fit-{slot:02d}-mean-{year}-{arm}-model.json")
            audit_mean(train, frames[year], record, arm, year)
        original = pd.read_parquet(path(f"{SCORE}/year-{year}/selection-keys.parquet"))
        need(original[["source_class", "coverage_class"]].isna().all().all() and
             original.intended_evaluation_source.eq("netkeiba").all(), "selection-before-source-read")
        expected = selected(frames[year])
        a, b = original.sort_values(["policy"] + ORDER).reset_index(drop=True), expected.reset_index(drop=True)
        need(len(a) == len(b) and a[ID + ["policy", "model"]].equals(b[ID + ["policy", "model"]]), "all18-selection-keys")
        columns = ["p", "mu", "stake_yen", "probability_threshold", "gross_threshold"]
        need(np.allclose(a[columns], b[columns], atol=1e-10, rtol=0), "selection-values")
    all_forecasts = pd.concat([statuses[2025], statuses[2026]], ignore_index=True)
    selections = pd.concat([selected(frames[2025]), selected(frames[2026])], ignore_index=True)
    summary = load(SCORE + "/summary.json")
    candidates = evaluation(all_forecasts, selections, summary, pd.read_parquet(path(SCORE + "/policy-days.parquet")))
    ledger = load(SCORE + "/fit-ledger.json")
    need(len(ledger["completed"]) == 6 and ledger["new_real_set_calibrator_fits"] == 2 and ledger["new_real_mean_fits"] == 4 and
         ledger["new_booster_fits"] == 0 and ledger["new_mixture_fits"] == 0 and ledger["new_lambda_fits"] == 0, "fit-ledger")
    need(len(list(path(SCORE).glob("fit-*-attempt.json"))) == 6 and not list(path(SCORE).glob("fit-*-failure.json")), "fit-attempt-count")
    provenance = summary["evaluation_settlement_source_provenance"]
    need(provenance["source_class"] == "netkeiba" and provenance["coverage_class"] == "partial" and
         provenance["partial_is_stored_classification_not_observed_missing"] is True and
         provenance["formal_publication_completeness_authenticated"] is False, "summary-legacy-provenance")
    need(all(summary[field] is False for field in FALSE), "summary-formal-flags")
    verify_files(output_bindings)
    verify_files(p["files_sha256"])
    verify_runtime(runtime, p["files_sha256"])
    need(sha(args.protocol) == protocol_sha, "audit-protocol-changed")
    result = {"status": "PASS_INDEPENDENT_EXPLORATORY_RECOMPUTATION", "protocol_sha256": protocol_sha,
        "source_sha256": sha(path(SOURCE)), "study_protocol_sha256": sha(path(p["study_protocol_path"])),
        "score_manifest_sha256": sha(path(SCORE + "/files-sha256.json")), "summary_sha256": sha(path(SCORE + "/summary.json")),
        "calibrators_enumerated": 6, "reference_years_enumerated": 3, "saved_mean_models_checked": 4,
        "policies_checked": 18, "period_policy_rows_checked": 54, "corrected_interval_families": 108,
        "bootstrap_replicates": REPS, "exploratory_candidates": candidates,
        "study_helpers_imported": False, "new_fits": 0, "DB_calls": 0, "HTTP_calls": 0,
        "all_frozen_inputs_outputs_runtime_SHA_equal": True, **{field: False for field in FALSE}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({"status": result["status"], "policies_checked": 18, "new_fits": 0, "exploratory_candidates": candidates}))


if __name__ == "__main__":
    main()
