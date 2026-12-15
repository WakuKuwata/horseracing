"""Frozen source-migration quality gate; legacy predictions are evaluation-only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass

from horseracing_training.jrdb_feature_cycle179.metrics import evaluate_predictions

from .contract import require

BINARY_HEAD_GATE = {
    "heads": ["top2", "top3"],
    "primary_metric": "ALL_HORSE_RAW_LOGLOSS",
    "noninferiority_margin": 0.002,
    "confidence": 0.95,
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261116,
    "ece_bins": 10,
    "ece_ratio_limit": 1.5,
    "ece_absolute_tolerance": 0.001,
    "reference": "LEGACY_HEAD_OWN_SAVED_PREDICTIONS_AND_LABELS",
    "evaluation_through": "2026-08-23",
}

GATE = {
    "nll_noninferiority_margin": 0.002,
    "confidence": 0.95,
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261116,
    "ece_ratio_limit": 1.5,
    "ece_absolute_tolerance": 0.001,
    "minimum_common_races": 100,
    "minimum_common_days": 20,
    "minimum_common_coverage": 0.95,
    "reference": "LEGACY_SAVED_PREDICTIONS_ON_LEGACY_INPUT_ONLY",
    "evaluation_through": "2026-11-08",
    "binary_head_gate": BINARY_HEAD_GATE,
}


def _full_fields(frame):
    required = {"race_id", "horse_id", "horse_number", "race_date", "won", "odds", "p_raw"}
    require(required <= set(frame), "EVALUATION_COLUMNS_MISSING")
    require(
        not frame.duplicated(["race_id", "horse_id"]).any()
        and not frame.duplicated(["race_id", "horse_number"]).any(),
        "EVALUATION_KEYS_AMBIGUOUS",
    )
    for name in ("won", "odds", "p_raw"):
        values = pd.to_numeric(frame[name], errors="raise").to_numpy(float)
        require(np.isfinite(values).all(), "EVALUATION_NONFINITE")
    require(
        frame.won.isin([0, 1]).all() and frame.odds.ge(1).all() and frame.p_raw.between(0, 1).all(),
        "EVALUATION_VALUES_INVALID",
    )
    require(
        pd.to_datetime(frame.race_date, errors="raise").notna().all()
        and frame.assign(_day=pd.to_datetime(frame.race_date).dt.date)
        .groupby("race_id")
        ._day.nunique()
        .eq(1)
        .all(),
        "EVALUATION_RACE_DATES_INVALID",
    )
    require(
        pd.to_datetime(frame.race_date).between("2007-01-01", GATE["evaluation_through"]).all(),
        "EVALUATION_OUTSIDE_REGISTERED_WINDOW",
    )
    if "field_size" in frame:
        require(
            frame.groupby("race_id").horse_id.transform("size").eq(frame.field_size).all(),
            "EVALUATION_FIELD_INCOMPLETE",
        )
    return frame.sort_values(["race_id", "horse_id"]).reset_index(drop=True).copy()


def compare_saved(candidate, reference, *, bootstrap_replicates=None):
    """Keep whole races only; never run the old model on the new native vocabulary."""
    a, b = map(_full_fields, (candidate, reference))
    by_b = {str(key): part for key, part in b.groupby("race_id")}
    accepted, reasons = (
        [],
        {
            "reference_missing": 0,
            "field_mismatch": 0,
            "labels_or_price_mismatch": 0,
            "incomplete_results": 0,
        },
    )
    for key, part in a.groupby("race_id"):
        other = by_b.get(str(key))
        if other is None:
            reasons["reference_missing"] += 1
            continue
        pairs = ["race_id", "horse_id", "horse_number"]
        if len(part) != len(other) or list(part[pairs].itertuples(index=False, name=None)) != list(
            other[pairs].itertuples(index=False, name=None)
        ):
            reasons["field_mismatch"] += 1
            continue
        if (
            list(pd.to_datetime(part.race_date).dt.date)
            != list(pd.to_datetime(other.race_date).dt.date)
            or not np.array_equal(part.won.to_numpy(), other.won.to_numpy())
            or not np.array_equal(part.odds.to_numpy(), other.odds.to_numpy())
        ):
            reasons["labels_or_price_mismatch"] += 1
            continue
        if any(
            name in subset and not subset[name].fillna(False).astype(bool).all()
            for subset in (part, other)
            for name in ("complete_results", "label_known")
        ):
            reasons["incomplete_results"] += 1
            continue
        accepted.append(key)
    aa, bb = [x.loc[x.race_id.isin(accepted)].copy() for x in (a, b)]
    report = {
        "gate": GATE,
        "status": "INSUFFICIENT",
        "input_races": int(a.race_id.nunique()),
        "reference_races": int(b.race_id.nunique()),
        "common_races": len(accepted),
        "candidate_common_coverage": len(accepted) / a.race_id.nunique() if len(a) else 0,
        "reference_common_coverage": len(accepted) / b.race_id.nunique() if len(b) else 0,
        "excluded": reasons,
        "reference_is_evaluation_only": True,
        "statistical_superiority_claimed": False,
        "bootstrap_replicates_used": bootstrap_replicates or GATE["bootstrap_replicates"],
    }
    if not accepted:
        return report
    ca, co = map(evaluate_predictions, (aa, bb))
    report.update(
        candidate=ca,
        control=co,
        delta_nll=ca["winner_nll"] - co["winner_nll"]
        if ca["winner_nll"] is not None and co["winner_nll"] is not None
        else None,
    )
    if min(ca["n_nll_races"], co["n_nll_races"]) < GATE["minimum_common_races"] or any(
        report[key] < GATE["minimum_common_coverage"]
        for key in ("candidate_common_coverage", "reference_common_coverage")
    ):
        return report
    losses = []
    paired_reference = {key: part for key, part in bb.groupby("race_id")}
    for key, part in aa.groupby("race_id"):
        if part.won.sum() != 1:
            continue
        other = paired_reference[key]
        if any(
            name in subset and not subset[name].fillna(False).astype(bool).all()
            for subset in (part, other)
            for name in ("complete_results", "label_known")
        ):
            continue
        win_a = part.loc[part.won.eq(1), "p_raw"].iloc[0] / part.p_raw.sum()
        win_b = other.loc[other.won.eq(1), "p_raw"].iloc[0] / other.p_raw.sum()
        losses.append(
            {
                "day": str(pd.Timestamp(part.race_date.iloc[0]).date()),
                "difference": -np.log(np.clip(win_a, 1e-15, 1 - 1e-15))
                + np.log(np.clip(win_b, 1e-15, 1 - 1e-15)),
            }
        )
    daily = pd.DataFrame(losses).groupby("day").difference.agg(["sum", "size"]).sort_index()
    report["nll_eligible_days"] = len(daily)
    if len(daily) < GATE["minimum_common_days"]:
        return report
    ci = race_block_ratio_bootstrap_ci_v1(
        daily["sum"].to_numpy(),
        daily["size"].to_numpy(),
        list(daily.index),
        b=bootstrap_replicates or GATE["bootstrap_replicates"],
        seed=GATE["bootstrap_seed"],
        alpha=1 - GATE["confidence"],
    ).row(0)
    ece_limit = max(co["ece"] * GATE["ece_ratio_limit"], co["ece"] + GATE["ece_absolute_tolerance"])
    report.update(
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        ece_limit=ece_limit,
        status="PASS"
        if ci.ci_high < GATE["nll_noninferiority_margin"] and ca["ece"] <= ece_limit
        else "FAIL",
    )
    return report


def _binary_fields(frame, head):
    f = frame.copy()
    saved_name = "y_" + head
    if {"result_status", "finish_order"}.issubset(f):
        status = f.result_status
        order = pd.to_numeric(f.finish_order, errors="raise")
        finished = status.eq("finished")
        require(
            status.isin(["finished", "stopped", "disqualified"]).all()
            and (
                order.loc[finished].ge(1)
                & order.loc[finished].le(18)
                & order.loc[finished].eq(np.floor(order.loc[finished]))
            ).all(),
            "BINARY_OUTCOME_NOT_KNOWN",
        )
        label = (finished & order.le(2 if head == "top2" else 3)).astype(int)
        if saved_name in f:
            require(f[saved_name].eq(label).all(), "BINARY_SAVED_LABEL_DIFFERS")
    else:
        require(saved_name in f, "BINARY_SAVED_LABEL_REQUIRED")
        label = pd.to_numeric(f[saved_name], errors="raise")
        require(label.isin([0, 1]).all(), "BINARY_SAVED_LABEL_INVALID")
    # This helper reuses only the key/price/date validator. Its won column is a
    # temporary binary label, never supplied to the winner-NLL evaluator.
    f["won"] = label
    return _full_fields(f)


def _binary_summary(frame):
    y, p = frame.won.to_numpy(float), frame.p_raw.to_numpy(float)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "logloss": float(np.mean(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(ece_equal_mass(p, y, bins=BINARY_HEAD_GATE["ece_bins"])["ece"]),
        "mean_sum_p": float(frame.groupby("race_id").p_raw.sum().mean()),
        "mean_positive_count": float(frame.groupby("race_id").won.sum().mean()),
        "n_races": int(frame.race_id.nunique()),
        "n_horses": len(frame),
    }


def compare_binary_saved(candidate, reference, *, head, bootstrap_replicates=None):
    """Paired raw BCE for independent heads, with no race normalization.

    The reference must expose its own saved head output as p_raw and its saved
    y_top2/y_top3 (or original finish evidence). It is never inferred on the new
    native vocabulary. Daily bootstrap weights every horse exactly as logloss.
    """
    require(head in BINARY_HEAD_GATE["heads"], "BINARY_HEAD_NOT_REGISTERED")
    scoped = []
    for frame in (candidate, reference):
        require({"race_id", "race_date"} <= set(frame), "EVALUATION_COLUMNS_MISSING")
        dates = pd.to_datetime(frame.race_date, errors="raise")
        require(
            dates.notna().all()
            and frame.assign(_day=dates.dt.date).groupby("race_id")._day.nunique().eq(1).all(),
            "EVALUATION_RACE_DATES_INVALID",
        )
        scoped.append(
            frame.loc[dates.between("2007-01-01", BINARY_HEAD_GATE["evaluation_through"])].copy()
        )
    a, b = (_binary_fields(f, head) for f in scoped)
    by_b = {str(key): part for key, part in b.groupby("race_id")}
    accepted = []
    reasons = {
        "reference_missing": 0,
        "field_mismatch": 0,
        "labels_or_price_mismatch": 0,
        "incomplete_results": 0,
    }
    pairs = ["race_id", "horse_id", "horse_number"]
    for key, part in a.groupby("race_id"):
        other = by_b.get(str(key))
        if other is None:
            reasons["reference_missing"] += 1
            continue
        if len(part) != len(other) or list(part[pairs].itertuples(index=False, name=None)) != list(
            other[pairs].itertuples(index=False, name=None)
        ):
            reasons["field_mismatch"] += 1
            continue
        if (
            list(pd.to_datetime(part.race_date).dt.date)
            != list(pd.to_datetime(other.race_date).dt.date)
            or not np.array_equal(part.won.to_numpy(), other.won.to_numpy())
            or not np.array_equal(part.odds.to_numpy(), other.odds.to_numpy())
        ):
            reasons["labels_or_price_mismatch"] += 1
            continue
        if any(
            name in f and not f[name].fillna(False).astype(bool).all()
            for f in (part, other)
            for name in ("complete_results", "label_known")
        ):
            reasons["incomplete_results"] += 1
            continue
        accepted.append(key)
    report = {
        "gate": GATE,
        "binary_head_gate": BINARY_HEAD_GATE,
        "head": head,
        "status": "INSUFFICIENT",
        "input_races": int(a.race_id.nunique()),
        "reference_races": int(b.race_id.nunique()),
        "common_races": len(accepted),
        "candidate_common_coverage": len(accepted) / a.race_id.nunique() if len(a) else 0,
        "reference_common_coverage": len(accepted) / b.race_id.nunique() if len(b) else 0,
        "excluded": reasons,
        "reference_is_evaluation_only": True,
        "statistical_superiority_claimed": False,
        "probabilities_normalized": False,
        "bootstrap_replicates_used": bootstrap_replicates
        or BINARY_HEAD_GATE["bootstrap_replicates"],
    }
    if not accepted:
        return report
    aa, bb = [f.loc[f.race_id.isin(accepted)].copy() for f in (a, b)]
    ca, co = (_binary_summary(f) for f in (aa, bb))
    days = pd.to_datetime(aa.race_date).dt.date.astype(str)
    report.update(
        candidate=ca,
        control=co,
        delta_logloss=ca["logloss"] - co["logloss"],
        eligible_days=int(days.nunique()),
    )
    if (
        len(accepted) < GATE["minimum_common_races"]
        or days.nunique() < GATE["minimum_common_days"]
        or any(
            report[k] < GATE["minimum_common_coverage"]
            for k in ("candidate_common_coverage", "reference_common_coverage")
        )
    ):
        return report
    losses = []
    for f in (aa, bb):
        p = np.clip(f.p_raw.to_numpy(float), 1e-15, 1 - 1e-15)
        y = f.won.to_numpy(float)
        losses.append(-(y * np.log(p) + (1 - y) * np.log1p(-p)))
    daily = (
        pd.DataFrame({"day": days.to_numpy(), "difference": losses[0] - losses[1]})
        .groupby("day")
        .difference.agg(["sum", "size"])
        .sort_index()
    )
    ci = race_block_ratio_bootstrap_ci_v1(
        daily["sum"].to_numpy(),
        daily["size"].to_numpy(),
        list(daily.index),
        b=report["bootstrap_replicates_used"],
        seed=BINARY_HEAD_GATE["bootstrap_seed"],
        alpha=1 - BINARY_HEAD_GATE["confidence"],
    ).row(0)
    limit = max(
        co["ece"] * BINARY_HEAD_GATE["ece_ratio_limit"],
        co["ece"] + BINARY_HEAD_GATE["ece_absolute_tolerance"],
    )
    report.update(
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        ece_limit=limit,
        status="PASS"
        if ci.ci_high < BINARY_HEAD_GATE["noninferiority_margin"] and ca["ece"] <= limit
        else "FAIL",
    )
    return report
