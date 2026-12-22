"""Fixed annual conditional-k place calibration screen; no production or database access."""

# ruff: noqa: E402 -- thread limits precede numerical imports.
from __future__ import annotations

import os

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = "1"

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/highhit-win-place-20261107/win_proxy.parquet"
PRICES = ROOT / "artifacts/highhit-inventory-20261107/db-results.parquet"
OFFICIAL = SOURCE.with_name("place_official.parquet")
OFFICIAL_RAW = PRICES.with_name("official-place.parquet")
INVENTORY = ROOT / "artifacts/highhit-place-subset-inventory-20261107/inventory.json"
CONTRACT = INVENTORY.with_name("final-contract-metadata.json")
PLAN = ROOT / "docs/plan/highhit-place-subset-20261107.md"
BASE_PATH = ROOT / "scripts/roi_explore/highhit_20261107/metrics.py"
_spec = importlib.util.spec_from_file_location("highhit_place_subset_base", BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
MODELS = {"market": ("a",), "plus_ability": ("a", "c")}
BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": 0.05 / 55}
L2, LOGIT_EPS = 0.01, 1e-12
BOUNDS = (-5.0, 5.0)
OPTIONS = {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8}
INPUT_COLUMNS = (
    ORDER
    + ["horse_id", "n"]
    + [
        f"{prefix}_{head}"
        for prefix in ("p", "y")
        for head in ("win", "top2", "top3", "place")
    ]
)
PRICE_COLUMNS = [
    *KEYS,
    "race_date",
    "horse_number",
    "entry_status",
    "result_status",
    "finish_order",
    "closing_win_odds",
    "n_started",
]
TRAIN_COLUMNS = ORDER + [
    "horse_id",
    "n",
    "k",
    "q",
    "p_original",
    "r0",
    "a",
    "c",
    "original_logit_clipped",
    "r0_logit_clipped",
]
SELECTION_COLUMNS = ORDER + ["horse_id", "n", "k", "r0", "p_market", "p_plus_ability"]


def save_frame(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    descriptor = os.open(Path(path).parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    descriptor = os.open(Path(path).parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def frame_digest(frame, columns):
    return hashlib.sha256(
        frame[columns]
        .to_json(orient="split", index=False, double_precision=15)
        .encode()
    ).hexdigest()


def subset_distribution(scores, k):
    """Batch exact log-space ESP; inclusion=A/(A+B), bounded without clipping."""
    scores = np.asarray(scores, float)
    if (
        scores.ndim != 2
        or not np.isfinite(scores).all()
        or k not in (2, 3)
        or scores.shape[1] <= k
    ):
        raise ValueError("Invalid fixed-k score matrix")
    races, n = scores.shape
    prefix = np.full((races, n + 1, k + 1), -np.inf)
    suffix = np.full_like(prefix, -np.inf)
    prefix[:, :, 0] = suffix[:, :, 0] = 0.0
    for i in range(n):
        for j in range(1, min(k, i + 1) + 1):
            prefix[:, i + 1, j] = np.logaddexp(
                prefix[:, i, j], scores[:, i] + prefix[:, i, j - 1]
            )
    for i in range(n - 1, -1, -1):
        for j in range(1, min(k, n - i) + 1):
            suffix[:, i, j] = np.logaddexp(
                suffix[:, i + 1, j], scores[:, i] + suffix[:, i + 1, j - 1]
            )
    p = np.empty_like(scores)
    for i in range(n):
        excluded = []
        for degree in (k - 1, k):
            terms = np.stack(
                [
                    prefix[:, i, j] + suffix[:, i + 1, degree - j]
                    for j in range(degree + 1)
                ],
                axis=1,
            )
            excluded.append(np.logaddexp.reduce(terms, axis=1))
        included_logmass = scores[:, i] + excluded[0]
        p[:, i] = np.exp(-np.logaddexp(0.0, excluded[1] - included_logmass))
    if not np.allclose(p.sum(axis=1), k, atol=1e-11, rtol=0):
        raise ValueError("Conditional inclusion does not preserve k")
    return p, prefix[:, n, k]


def structure(frame):
    ids = frame.race_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    sizes = np.diff(np.r_[starts, len(frame)])
    if len(starts) != frame.race_id.nunique() or not np.array_equal(
        sizes, frame.n.to_numpy()[starts]
    ):
        raise ValueError("Contiguous whole fields required")
    groups = []
    for n in np.unique(sizes):
        indices = starts[sizes == n, None] + np.arange(n)[None, :]
        k = 2 if n <= 7 else 3
        if not (frame.k.to_numpy()[indices] == k).all():
            raise ValueError("Invalid k routing")
        groups.append((indices, k))
    return groups


def predict_arrays(theta, x, offset, groups):
    score = offset + x @ theta
    p, logz = np.empty(len(score)), np.empty(len(score))
    for indices, k in groups:
        values, normalizer = subset_distribution(score[indices], k)
        p[indices] = values
        logz[indices] = normalizer[:, None]
    return p, score, logz


def objective(theta, x, offset, y, groups):
    p, score, logz = predict_arrays(theta, x, offset, groups)
    races = sum(len(indices) for indices, _ in groups)
    loss = (
        sum(
            float(
                (logz[indices[:, 0]] - (score[indices] * y[indices]).sum(axis=1)).sum()
            )
            for indices, _ in groups
        )
        / races
    )
    return loss + L2 * float(theta @ theta) / 2, x.T @ (p - y) / races + L2 * theta


def add_features(frame):
    frame = frame.copy()
    groups = structure(frame)
    frame["r0"], frame["score_r0"], frame["logz_r0"] = predict_arrays(
        np.empty(0), np.empty((len(frame), 0)), np.log(frame.q.to_numpy(float)), groups
    )
    original, reference = frame.p_original.to_numpy(float), frame.r0.to_numpy(float)
    a, b = (
        np.clip(original, LOGIT_EPS, 1 - LOGIT_EPS),
        np.clip(reference, LOGIT_EPS, 1 - LOGIT_EPS),
    )
    frame["original_logit_clipped"] = a != original
    frame["r0_logit_clipped"] = b != reference
    frame["a"] = np.log(frame.q.to_numpy(float))
    frame["c"] = np.log(a) - np.log1p(-a) - np.log(b) + np.log1p(-b)
    return frame


def prepare(source, prices):
    frame = source[INPUT_COLUMNS].copy()
    if (
        frame.empty
        or frame.isna().any().any()
        or frame.duplicated(KEYS).any()
        or frame.duplicated(["race_id", "horse_number"]).any()
    ):
        raise ValueError("Invalid saved starter identities")
    frame.race_date = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    if (
        not frame.race_id.str.fullmatch(r"\d{12}").all()
        or not frame.race_date.between("2021-01-01", "2026-08-23").all()
        or not frame.n.between(5, 30).all()
        or not np.array_equal(frame.n, np.floor(frame.n))
    ):
        raise ValueError("Invalid date, field or ID scope")
    g = frame.groupby("race_id")
    if (
        not g.size().eq(g.n.first()).all()
        or g.n.nunique().ne(1).any()
        or g.race_date.nunique().ne(1).any()
    ):
        raise ValueError("Saved whole field differs")
    for head, k in (("win", 1), ("top2", 2), ("top3", 3)):
        p, y = frame[f"p_{head}"].to_numpy(float), frame[f"y_{head}"].to_numpy(float)
        if (
            not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
            or not np.isin(y, [0, 1]).all()
            or not np.allclose(g[f"p_{head}"].sum(), k, atol=1e-8, rtol=0)
            or not g[f"y_{head}"].sum().eq(k).all()
        ):
            raise ValueError("Invalid saved head probabilities or labels")
    if (
        np.diff(frame[["p_win", "p_top2", "p_top3"]].to_numpy(), axis=1) < -1e-10
    ).any():
        raise ValueError("Saved heads not monotone")
    for prefix in ("p", "y"):
        if not np.array_equal(
            frame[f"{prefix}_place"],
            np.where(frame.n.le(7), frame[f"{prefix}_top2"], frame[f"{prefix}_top3"]),
        ):
            raise ValueError("Saved place head routing differs")
    raw = prices.loc[
        prices.entry_status.eq("started") & prices.race_id.isin(frame.race_id),
        PRICE_COLUMNS,
    ].copy()
    raw.race_date = pd.to_datetime(raw.race_date).dt.strftime("%Y-%m-%d")
    if (
        len(raw) != len(frame)
        or raw.duplicated(KEYS).any()
        or raw.duplicated(["race_id", "horse_number"]).any()
        or set(map(tuple, raw[KEYS].to_numpy()))
        != set(map(tuple, frame[KEYS].to_numpy()))
        or raw[
            KEYS
            + [
                "horse_number",
                "race_date",
                "closing_win_odds",
                "n_started",
                "result_status",
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Whole started price field differs")
    joined = frame.merge(raw, on=KEYS, validate="one_to_one", suffixes=("", "_raw"))
    if (
        not np.array_equal(joined.race_date, joined.race_date_raw)
        or not np.array_equal(joined.horse_number, joined.horse_number_raw)
        or not np.array_equal(joined.n, joined.n_started)
        or not joined.result_status.isin(["finished", "stopped"]).all()
    ):
        raise ValueError("Raw date, number, field or result status differs")
    finished = joined.loc[joined.result_status.eq("finished")]
    if (
        finished.finish_order.isna().any()
        or finished.finish_order.le(0).any()
        or finished.duplicated(["race_id", "finish_order"]).any()
    ):
        raise ValueError("Missing, invalid or tied finished rank")
    for head, k in (("win", 1), ("top2", 2), ("top3", 3)):
        if not np.array_equal(
            joined[f"y_{head}"],
            (joined.result_status.eq("finished") & joined.finish_order.le(k)).astype(
                int
            ),
        ):
            raise ValueError("Raw saved teacher differs")
    decimals = [Decimal(str(v)) for v in joined.closing_win_odds]
    if any(
        not v.is_finite() or v < 1 or v * 100 != (v * 100).to_integral_value()
        for v in decimals
    ):
        raise ValueError("Invalid whole-field saved price")
    joined["closing_win_odds"] = [float(v) for v in decimals]
    result = (
        joined[INPUT_COLUMNS + ["closing_win_odds"]]
        .sort_values(ORDER)
        .reset_index(drop=True)
    )
    inverse = 1 / result.closing_win_odds
    result["market_overround"] = inverse.groupby(result.race_id).transform("sum")
    result["q"] = inverse / result.market_overround
    result["price_consistent"] = result.market_overround.ge(1)
    result["price_exclusion_reason"] = np.where(
        result.price_consistent, "", "inverse_odds_sum_below_one"
    )
    result["capped_quote"] = result.closing_win_odds.eq(999.9)
    result["k"] = np.where(result.n.le(7), 2, 3)
    result["year"] = result.race_date.str[:4].astype(int)
    result = result.rename(columns={"p_place": "p_original"})
    return add_features(result)


def feature_statistics(train):
    x = train[["a", "c"]].to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    zero = sd == 0
    sd[zero] = 1.0
    return {
        "mean": mean.tolist(),
        "std": sd.tolist(),
        "zero_std": zero.tolist(),
        "ddof": 0,
    }


def clip_counts(frame):
    return {
        name: int(frame[name].sum())
        for name in ("original_logit_clipped", "r0_logit_clipped")
    }


def fit_calibrator(train, labels, model, stats):
    if set(train.columns) != set(TRAIN_COLUMNS):
        raise ValueError("Fit contract forbids payout or availability inputs")
    names = MODELS[model]
    count = len(names)
    mean, sd = np.array(stats["mean"][:count]), np.array(stats["std"][:count])
    x = (train[list(names)].to_numpy(float) - mean) / sd
    offset, y, groups = (
        np.log(train.q.to_numpy(float)),
        np.asarray(labels, float),
        structure(train),
    )
    if len(y) != len(train) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid teacher-only label array")
    if any(
        not np.array_equal(y[indices].sum(axis=1), np.full(len(indices), k))
        for indices, k in groups
    ):
        raise ValueError("True subset must contain exactly k horses")
    start = time.monotonic()
    result = minimize(
        objective,
        np.zeros(count),
        args=(x, offset, y, groups),
        method="L-BFGS-B",
        jac=True,
        bounds=[BOUNDS] * count,
        options=OPTIONS,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Fixed calibrator did not converge:{model}:{result.message}")
    value, gradient = objective(result.x, x, offset, y, groups)
    projected = result.x - np.clip(result.x - gradient, *BOUNDS)
    if not np.isclose(value, result.fun, atol=1e-12, rtol=0) or not np.allclose(
        gradient, result.jac, atol=1e-12, rtol=0
    ):
        raise ValueError("Optimizer objective or gradient differs")
    return {
        "model": model,
        "feature_order": list(names),
        "theta": result.x.tolist(),
        "mean": mean.tolist(),
        "std": sd.tolist(),
        "zero_std": stats["zero_std"][:count],
        "ddof": 0,
        "logit_eps_features_only": LOGIT_EPS,
        "l2": L2,
        "initial": [0.0] * count,
        "bounds": [list(BOUNDS)] * count,
        "options": OPTIONS,
        "offset": "fixed log(q)",
        "train_from": str(train.race_date.min()),
        "train_through": str(train.race_date.max()),
        "train_rows": len(train),
        "train_races": int(train.race_id.nunique()),
        "train_days": int(train.race_date.nunique()),
        "train_clip_counts": clip_counts(train),
        "train_identity_sha256": frame_digest(train, ORDER + ["horse_id"]),
        "train_feature_and_teacher_sha256": frame_digest(
            train.assign(y_place=y),
            ORDER + ["horse_id", "q", "p_original", "r0", "a", "c", "y_place"],
        ),
        "optimizer": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "iterations": int(result.nit),
            "evaluations": int(result.nfev),
            "objective": value,
            "gradient": gradient.tolist(),
            "projected_gradient": projected.tolist(),
            "projected_gradient_inf": float(np.abs(projected).max()),
            "elapsed_seconds": time.monotonic() - start,
        },
    }


def apply_calibrator(frame, record):
    if set(frame.columns) != set(TRAIN_COLUMNS):
        raise ValueError(
            "Prediction contract forbids teacher, payout or availability inputs"
        )
    names = record["feature_order"]
    x = (frame[names].to_numpy(float) - np.array(record["mean"])) / np.array(
        record["std"]
    )
    return predict_arrays(
        np.array(record["theta"]), x, np.log(frame.q.to_numpy(float)), structure(frame)
    )


def annual_predictions(prepared, out=None, years=(2025, 2026)):
    valid = (
        prepared.loc[prepared.price_consistent]
        .sort_values(ORDER)
        .reset_index(drop=True)
    )
    parts, records = [], []
    for year in years:
        train = valid.loc[
            valid.year.ge(2021) & valid.year.lt(year), TRAIN_COLUMNS
        ].copy()
        test = valid.loc[valid.year.eq(year)].copy()
        if (
            train.empty
            or test.empty
            or sorted(train.race_date.str[:4].astype(int).unique())
            != list(range(2021, year))
            or train.race_date.max() >= f"{year}-01-01"
            or train.race_date.max() >= test.race_date.min()
        ):
            raise ValueError("Invalid annual cutoff or warmup")
        labels = valid.loc[
            valid.year.ge(2021) & valid.year.lt(year), "y_place"
        ].to_numpy(float)
        stats, fitted = feature_statistics(train), {}
        for model in MODELS:
            record = fit_calibrator(train, labels, model, stats)
            record.update(
                {
                    "year": int(year),
                    "apply_from": str(test.race_date.min()),
                    "apply_through": str(test.race_date.max()),
                    "apply_rows": len(test),
                    "apply_races": int(test.race_id.nunique()),
                    "apply_clip_counts": clip_counts(test),
                }
            )
            test[f"p_{model}"], test[f"score_{model}"], test[f"logz_{model}"] = (
                apply_calibrator(test[TRAIN_COLUMNS].copy(), record)
            )
            fitted[model] = record
            records.append(record)
            if out is not None:
                directory = Path(out) / "models" / f"year_{year}"
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / f"{model}.json", record)
        for name in ("mean", "std", "zero_std"):
            if fitted["market"][name] != fitted["plus_ability"][name][:1]:
                raise ValueError("Shared market feature statistics differ")
        parts.append(test)
    return pd.concat(parts, ignore_index=True), records


def selectors():
    for model in MODELS:
        for p in (0.5, 0.6, 0.7):
            for gap in (0.0, 0.05, 0.10):
                yield (
                    f"{model}__place_ge_{round(p * 100):03d}__gap_ge_{round(gap * 100):03d}",
                    model,
                    p,
                    gap,
                )


def select_keys(forecast):
    if set(forecast.columns) != set(SELECTION_COLUMNS):
        raise ValueError("Selection contract forbids labels, payouts and availability")
    rows = []
    for name, model, threshold, gap in selectors():
        probability = forecast[f"p_{model}"]
        chosen = forecast.loc[
            probability.ge(threshold) & (probability - forecast.r0).ge(gap)
        ]
        part = chosen[ORDER + ["horse_id", "n", "k", "r0"]].copy()
        part["policy"], part["model"] = name, model
        part["probability_threshold"], part["inclusion_gap_threshold"] = threshold, gap
        part["p"] = chosen[f"p_{model}"].to_numpy(float)
        part["inclusion_gap"] = part.p - part.r0
        part["stake_yen"] = 100
        rows.append(part)
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["policy"] + ORDER)
        .reset_index(drop=True)
    )


def settle(predictions, selections, official, official_raw):
    """Called only after durable all-field predictions and all selection keys exist."""
    cols = ORDER + [
        "horse_id",
        "n",
        "p_place",
        "y_place",
        "y_win",
        "place_return_yen",
        "win_return_yen",
    ]
    official = official[cols].copy()
    if official.empty or official.duplicated(KEYS).any():
        raise ValueError("Invalid official cohort")
    g = official.groupby("race_id")
    if (
        not g.size().eq(g.n.first()).all()
        or official.duplicated(["race_id", "horse_number"]).any()
    ):
        raise ValueError("Incomplete official cohort")
    universe = predictions.merge(
        official,
        on=KEYS,
        how="inner",
        validate="one_to_one",
        suffixes=("", "_official"),
    )
    if len(universe) != len(official):
        raise ValueError("Official cohort not contained in evaluation forecasts")
    for col in ("race_date", "horse_number", "n", "y_place", "y_win"):
        if not np.array_equal(universe[col], universe[col + "_official"]):
            raise ValueError(f"Official source metadata or label differs:{col}")
    if not np.array_equal(universe.p_original, universe.p_place):
        raise ValueError("Official original probability differs")
    dividends = {rid: part for rid, part in official_raw.groupby("race_id", sort=False)}
    for rid, part in universe.groupby("race_id", sort=False):
        values = dividends.get(rid, official_raw.iloc[:0])
        winners = set(part.loc[part.y_place.eq(1), "horse_number"])
        if (
            len(values) != len(winners)
            or values.horse_number.isna().any()
            or values.horse_number.duplicated().any()
            or set(values.horse_number) != winners
        ):
            raise ValueError("Incomplete official place winner set")
        money = [Decimal(str(v)) * 100 for v in values.odds]
        if any(
            not v.is_finite() or v < 100 or v != v.to_integral_value() for v in money
        ):
            raise ValueError("Invalid official dividend units")
        mapping = dict(zip(values.horse_number, money, strict=True))
        if not np.array_equal(
            part.place_return_yen,
            [float(mapping.get(number, 0)) for number in part.horse_number],
        ):
            raise ValueError("Official settlement does not match saved return")
    proxy = np.round(universe.closing_win_odds * 100) * universe.y_win
    if not np.array_equal(universe.win_return_yen, proxy):
        raise ValueError("Same-horse saved win proxy differs")
    outcomes = universe[
        KEYS + ["y_place", "y_win", "p_win", "place_return_yen", "win_return_yen"]
    ]
    status = selections.merge(
        outcomes, on=KEYS, how="left", validate="many_to_one", indicator=True
    )
    status["settlement_status"] = np.where(
        status["_merge"].eq("both"),
        "official_complete",
        "not_in_frozen_official_cohort",
    )
    settled = status.loc[status["_merge"].eq("both")].drop(columns="_merge").copy()
    settled["hit"], settled["return_yen"] = (
        settled.y_place.astype(int),
        settled.place_return_yen,
    )
    return universe, settled, status.drop(columns="_merge")


def quality(frame, probability, score=None, logz=None):
    if frame.empty:
        return {
            "n": 0,
            "races": 0,
            "days": 0,
            "micro_bce": None,
            "race_mean_bce": None,
            "brier": None,
            "ece20": None,
            "set_nll": None,
        }
    p, y = frame[probability].to_numpy(float), frame.y_place.to_numpy(float)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
    bins = np.minimum((p * 20).astype(int), 19)
    set_loss = None
    if score is not None:
        temp = frame[["race_id", logz]].copy()
        temp["chosen_score"] = frame[score].to_numpy(float) * y
        groups = temp.groupby("race_id", sort=False)
        set_loss = float((groups[logz].first() - groups.chosen_score.sum()).mean())
    return {
        "n": len(frame),
        "races": int(frame.race_id.nunique()),
        "days": int(frame.race_date.nunique()),
        "micro_bce": float(loss.mean()),
        "race_mean_bce": float(
            pd.Series(loss).groupby(frame.race_id.to_numpy()).mean().mean()
        ),
        "brier": float(np.square(p - y).mean()),
        "ece20": float(
            np.abs(np.bincount(bins, weights=y - p, minlength=20)).sum() / len(frame)
        ),
        "mean_p": float(p.mean()),
        "hit_rate": float(y.mean()),
        "set_nll": set_loss,
    }


def quality_table(frame):
    return {
        "models": {
            model: quality(frame, f"p_{model}", f"score_{model}", f"logz_{model}")
            for model in MODELS
        },
        "references": {
            "r0": quality(frame, "r0", "score_r0", "logz_r0"),
            "original": quality(frame, "p_original"),
        },
    }


def gate(full, recent):
    def points(row):
        return {
            "roi_gt_one": row["roi"] is not None and row["roi"] > 1,
            "n_at_least_300": row["n"] >= 300,
            "days_at_least_50": row["days"] >= 50,
            "race_coverage_at_least_10pct": row["race_coverage"] is not None
            and row["race_coverage"] >= 0.1,
            "hit_rate_at_least_50pct": row["hit_rate"] is not None
            and row["hit_rate"] >= 0.5,
        }

    whole, later = points(full), points(recent)
    ci = full["intervals"]["roi"]["ci"]
    whole["corrected_roi_lower_gt_one"] = ci is not None and ci[0] > 1
    return {
        "full": whole,
        "recent_2026": later,
        "historical_candidate": all(whole.values()) and all(later.values()),
        "can_adopt": False,
    }


def evaluate(
    predictions, selections, universe, settled, b=40000, seed=20261107, alpha=0.05 / 55
):
    days = sorted(predictions.race_date.unique())
    weights = base.draws(days, b, seed)
    policies, periods, annual, coverage, same_win, day_rows, decisions = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for name, model, threshold, gap in selectors():
        bets = settled.loc[settled.policy.eq(name)]
        row = {
            "policy": name,
            "model": model,
            "probability_threshold": threshold,
            "inclusion_gap_threshold": gap,
            **base.account(bets, universe),
        }
        daily = bets.assign(count=1, p_sum=bets.p, gap_sum=bets.hit - bets.p)
        cols = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
        matrix = base.daily_matrix(daily, days, cols)
        count, hit, _, calibration_gap, returns = (weights @ matrix).T
        row["intervals"] = {
            "roi": base.ratio_ci(returns, count * 100, alpha),
            "hit_rate": base.ratio_ci(hit, count, alpha),
            "gap": base.ratio_ci(calibration_gap, count, alpha),
        }
        day_rows += [
            {
                "policy": name,
                "model": model,
                "race_date": str(day),
                **dict(zip(cols, values.tolist(), strict=True)),
            }
            for day, values in zip(days, matrix, strict=True)
        ]
        recent = None
        for label, year in [("all", None), ("2025", 2025), ("recent_2026", 2026)]:
            subset = universe if year is None else universe.loc[universe.year.eq(year)]
            chosen = bets.loc[bets.race_id.isin(subset.race_id)]
            value = {
                "policy": name,
                "model": model,
                "period": label,
                **base.account(chosen, subset),
            }
            periods.append(value)
            if year is not None:
                annual.append({"year": year, **value})
            if year == 2026:
                recent = value
        decisions.append({"policy": name, "model": model, **gate(row, recent)})
        all_chosen = selections.loc[selections.policy.eq(name)]
        coverage.append(
            {
                "policy": name,
                "all_label": {
                    "n": len(all_chosen),
                    "races": int(all_chosen.race_id.nunique()),
                    "days": int(all_chosen.race_date.nunique()),
                    "race_coverage": float(
                        all_chosen.race_id.nunique() / predictions.race_id.nunique()
                    ),
                    "day_coverage": float(all_chosen.race_date.nunique() / len(days)),
                },
                "official_selected_n": len(bets),
                "unsettled_n": len(all_chosen) - len(bets),
            }
        )
        win = bets.copy()
        win["hit"], win["return_yen"], win["p"] = (
            win.y_win,
            win.win_return_yen,
            win.p_win,
        )
        same_win.append(
            {"policy": name, "diagnostic_only": True, **base.account(win, universe)}
        )
        policies.append(row)
    losses = []
    for model in MODELS:
        p = np.clip(predictions[f"p_{model}"].to_numpy(float), 1e-15, 1 - 1e-15)
        y = predictions.y_place.to_numpy(float)
        losses.append(-(y * np.log(p) + (1 - y) * np.log1p(-p)))
    loss = predictions[["race_id", "race_date"]].copy()
    loss["loss_difference"] = losses[1] - losses[0]
    races = (
        loss.groupby(["race_id", "race_date"], sort=False)
        .loss_difference.mean()
        .reset_index()
    )
    races["race_count"] = 1
    bce_days = (
        races.groupby("race_date", sort=True)[["loss_difference", "race_count"]]
        .sum()
        .reindex(days)
        .reset_index()
    )
    reps = weights @ bce_days[["loss_difference", "race_count"]].to_numpy(float)
    ci = base.ratio_ci(reps[:, 0], reps[:, 1], alpha)
    difference = float(races.loss_difference.mean())
    supported = bool(difference < 0 and ci["ci"] is not None and ci["ci"][1] < 0)
    summary = {
        "cohort": {
            "quality_rows": len(predictions),
            "quality_races": int(predictions.race_id.nunique()),
            "quality_days": len(days),
            "official_rows": len(universe),
            "official_races": int(universe.race_id.nunique()),
            "official_days": int(universe.race_date.nunique()),
        },
        "quality": {
            "all_label": quality_table(predictions),
            "official_diagnostic": quality_table(universe),
            "annual": [
                {
                    "year": int(year),
                    "all_label": quality_table(part),
                    "official_diagnostic": quality_table(
                        universe.loc[universe.year.eq(year)]
                    ),
                }
                for year, part in predictions.groupby("year", sort=True)
            ],
        },
        "primary_bce": {
            "difference_plus_ability_minus_market": difference,
            "interval": ci,
            "accuracy_supported": supported,
            "estimand": "all-label race mean of per-horse place BCE; day loss-difference sum/day race count",
        },
        "policies": policies,
        "selection_coverage": coverage,
        "same_horse_win_proxy_diagnostic": same_win,
        "bootstrap": {
            "b": b,
            "seed": seed,
            "alpha": alpha,
            "family": "18 x ROI/hit/calibration-gap plus paired BCE =55",
            "common_days": len(days),
        },
        "selection_gap_is_ev": False,
        "price_basis": "stored completed win prices as q input; official place settlement, not executable historical quotes",
        "can_adopt": False,
        "new_booster_fits": 0,
        "prior_family": "same theta-zero distribution as existing normalized_independent",
        "limitations": [
            "already observed historical research",
            "original six-member native booster bytes unavailable",
            "p_place is derived from original six-member win plus past lambda",
            "official payout coverage nonuniform",
            "conditional on saved fitted calibrators; not refit uncertainty",
        ],
        "ordering": ORDER,
        "ordering_caveat": "within-day race_id not verified actual post chronology",
    }
    decision = {
        "status": "PASS",
        "cells": decisions,
        "accuracy_supported": supported,
        "any_historical_candidate": any(x["historical_candidate"] for x in decisions),
        "ability_joint_target_supported": supported
        and any(
            x["historical_candidate"] and x["model"] == "plus_ability"
            for x in decisions
        ),
        "can_adopt": False,
        "eligible_for_verdict": False,
    }
    return summary, periods, annual, pd.DataFrame(day_rows), bce_days, decision


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Fixed bootstrap differs")
    bound = {}
    for name, digest in protocol["inputs_and_source_sha256"].items():
        path = (Path(name) if Path(name).is_absolute() else ROOT / name).resolve()
        if base.sha(path) != digest:
            raise ValueError(f"Frozen binding changed:{name}")
        bound[str(path)] = digest
    required = [
        SOURCE,
        PRICES,
        OFFICIAL,
        OFFICIAL_RAW,
        INVENTORY,
        CONTRACT,
        PLAN,
        BASE_PATH,
        Path(__file__),
    ]
    if not all(str(path.resolve()) in bound for path in required):
        raise ValueError("Required source/input/plan not frozen")
    inventory = json.loads(INVENTORY.read_text())
    if (
        inventory["status"] != "PASS_FOR_LIMITED_DESIGN_NOT_SCORED"
        or not inventory["all_checks_pass"]
    ):
        raise ValueError("Original provenance metadata audit not PASS")
    for name, digest in inventory["inputs_sha256"].items():
        if bound.get(str((ROOT / name).resolve())) != digest:
            raise ValueError(
                "Original inventoried provenance must be frozen at same bytes"
            )
    if (
        len(inventory["cache_records"]) != 36
        or len(inventory["coefficient_records"]) != 36
    ):
        raise ValueError("Missing 2021-inclusive six-member provenance")
    for row in inventory["cache_records"]:
        if not row["sufficient"] or row["oof_pred_through"] >= f"{row['year']}-01-01":
            raise ValueError("Future original base calibration")
    for row in inventory["coefficient_records"]:
        if row["fit_last_day"] >= f"{row['year']}-01-01":
            raise ValueError("Future original annual correction")
    for row in inventory["topk_head_fits"]:
        if row["fallback"] or row["fit_through"] >= f"{row['year']}-01-01":
            raise ValueError("Future original Topk lambda")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("New immutable output directory required")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    source = pd.read_parquet(SOURCE, columns=INPUT_COLUMNS)
    raw = pd.read_parquet(PRICES, columns=PRICE_COLUMNS)
    prepared = prepare(source, raw)
    contract = json.loads(CONTRACT.read_text())
    if (
        len(prepared) != 261443
        or prepared.race_id.nunique() != 19106
        or prepared.loc[~prepared.price_consistent].race_id.nunique() != 25
        or prepared.capped_quote.sum() != 5
        or prepared.loc[prepared.capped_quote].race_id.nunique() != 5
    ):
        raise ValueError("Frozen original price quality scope differs")
    args.out.mkdir(parents=True, exist_ok=False)
    save_frame(args.out / "raw-forecast-inputs.parquet", source)
    save_frame(
        args.out / "raw-started-prices.parquet",
        raw.loc[raw.entry_status.eq("started") & raw.race_id.isin(source.race_id)],
    )
    save_frame(args.out / "prepared.parquet", prepared)
    save_frame(
        args.out / "excluded-price-races.parquet",
        prepared.loc[
            ~prepared.price_consistent,
            ORDER[:2] + ["n", "market_overround", "price_exclusion_reason"],
        ].drop_duplicates("race_id"),
    )
    predictions, models = annual_predictions(prepared, args.out)
    if (
        len(models) != 4
        or len(predictions) != contract["quality_eval2025_2026"]["rows"]
        or predictions.race_id.nunique() != 5607
    ):
        raise ValueError("Fixed four-fit evaluation scope differs")
    save_frame(args.out / "predictions.parquet", predictions)
    selections = select_keys(predictions[SELECTION_COLUMNS].copy())
    save_frame(args.out / "selection-keys.parquet", selections)
    write_json(
        args.out / "selection-before-settlement.json",
        {
            "prediction_sha256": base.sha(args.out / "predictions.parquet"),
            "selection_sha256": base.sha(args.out / "selection-keys.parquet"),
            "official_value_parse_before_this_receipt": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    universe, settled, status = settle(
        predictions,
        selections,
        pd.read_parquet(OFFICIAL),
        pd.read_parquet(OFFICIAL_RAW),
    )
    if len(universe) != 41542 or universe.race_id.nunique() != 2995:
        raise ValueError("Frozen official ROI cohort differs")
    save_frame(args.out / "official-universe.parquet", universe)
    save_frame(args.out / "policy-bets.parquet", settled)
    save_frame(args.out / "selection-settlement-status.parquet", status)
    summary, periods, annual, daily, bce_days, decision = evaluate(
        predictions, selections, universe, settled, **BOOTSTRAP
    )
    summary.update(
        {
            "source_protocol_sha256": base.sha(args.protocol),
            "main_small_calibrator_fits": len(models),
            "price_quality": {
                "original_rows": len(prepared),
                "original_races": int(prepared.race_id.nunique()),
                "excluded_races": 25,
                "cap_rows": int(prepared.capped_quote.sum()),
                "cap_races": int(prepared.loc[prepared.capped_quote].race_id.nunique()),
                "cap_rule": "999.9 retained as historical capped quote unlike old joint sentinel exclusion; never a selector",
            },
            "clip_counts_all_prepared": clip_counts(prepared),
        }
    )
    save_frame(args.out / "policy-days.parquet", daily)
    save_frame(args.out / "bce-days.parquet", bce_days)
    for name, value in [
        ("summary.json", summary),
        ("periods.json", periods),
        ("annual.json", annual),
        ("decision.json", decision),
        (
            "fit-ledger.json",
            {
                "main_small_calibrator_fits": 4,
                "new_booster_fits": 0,
                "records": [{"model": r["model"], "year": r["year"]} for r in models],
            },
        ),
    ]:
        write_json(args.out / name, value)
    verify_protocol(protocol)
    write_json(
        args.out / "files-sha256.json",
        {
            str(p.relative_to(args.out)): base.sha(p)
            for p in sorted(args.out.rglob("*"))
            if p.is_file()
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "main_small_calibrator_fits": 4,
                "new_booster_fits": 0,
                "quality_races": 5607,
                "official_races": 2995,
                "historical_candidates": sum(
                    x["historical_candidate"] for x in decision["cells"]
                ),
                "ability_joint_target_supported": decision[
                    "ability_joint_target_supported"
                ],
                "can_adopt": False,
            }
        )
    )


if __name__ == "__main__":
    main()
