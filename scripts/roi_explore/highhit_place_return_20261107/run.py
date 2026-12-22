"""One prior-year direct PLACE gross-mean screen, with two fixed pricing regressors."""

# ruff: noqa: E402 -- limits precede numerical imports.
from __future__ import annotations
import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
SUBSET_PATH = ROOT / "scripts/roi_explore/highhit_place_subset_20261107/run.py"
_spec = importlib.util.spec_from_file_location(
    "highhit_place_return_subset", SUBSET_PATH
)
subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(subset)
base = subset.base
SOURCE = ROOT / "artifacts/highhit-place-subset-20261107/score/predictions.parquet"
ORIGIN_PROTOCOL = SOURCE.parent.parent / "protocol.json"
ORIGIN_MANIFEST = SOURCE.with_name("files-sha256.json")
ORIGIN_AUDIT = ROOT / "artifacts/highhit-place-subset-independent-20261107/audit.json"
ORIGIN_AUDIT_PROTOCOL = ORIGIN_AUDIT.with_name("protocol-retry01.json")
OFFICIAL, OFFICIAL_RAW = subset.OFFICIAL, subset.OFFICIAL_RAW
PLAN = ROOT / "docs/plan/highhit-place-return-20261107.md"
TEST_PATH = ROOT / "scripts/tests/test_highhit_place_return_20261107.py"
INPUT_BINDINGS = ROOT / "artifacts/highhit-place-return-20261107/input-bindings.json"
KEYS, ORDER = subset.KEYS, subset.ORDER
MODELS = {"market_mean": ("a", "b"), "ability_mean": ("a", "b", "c")}
BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": 0.05 / 54}
BANDS = (0.0, 0.5, 0.75, 1.0, 1.1, 1.2, 1.5, 2.0, np.inf)
L2, BOUNDS = 0.01, (-5.0, 5.0)
OPTIONS = {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8}
SOURCE_COLUMNS = ORDER + [
    "horse_id",
    "n",
    "k",
    "year",
    "closing_win_odds",
    "q",
    "r0",
    "p_original",
    "a",
    "c",
    "p_plus_ability",
    "p_win",
    "price_consistent",
    "capped_quote",
]
MODEL_COLUMNS = ORDER + ["horse_id", "n", "k", "year", "a", "b", "c"]
SELECT_COLUMNS = ORDER + [
    "horse_id",
    "n",
    "k",
    "p_plus_ability",
    "mu_market_mean",
    "mu_ability_mean",
]
LABEL_COLUMNS = KEYS + ["race_date", "horse_number", "y_place", "y_win"]


def prepare_forecasts(source):
    frame = source[SOURCE_COLUMNS].copy()
    if (
        frame.empty
        or frame.isna().any().any()
        or frame.duplicated(KEYS).any()
        or frame.duplicated(["race_id", "horse_number"]).any()
        or not frame.race_id.str.fullmatch(r"\d{12}").all()
        or not frame.race_date.between("2025-01-01", "2026-08-23").all()
        or not frame.price_consistent.eq(True).all()
    ):
        raise ValueError("Invalid frozen forecast identity or scope")
    if not np.array_equal(
        frame.race_date.str[:4].astype(int), frame.year
    ) or not np.array_equal(frame.k, np.where(frame.n.le(7), 2, 3)):
        raise ValueError("Forecast year or k differs")
    g = frame.groupby("race_id")
    if (
        not g.size().eq(g.n.first()).all()
        or g.n.nunique().ne(1).any()
        or g.race_date.nunique().ne(1).any()
    ):
        raise ValueError("Forecast whole field differs")
    values = frame[["q", "r0", "p_original", "p_plus_ability", "p_win"]].to_numpy(float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not frame.q.gt(0).all()
    ):
        raise ValueError("Frozen probability domain differs")
    for col, target in [
        ("q", np.ones(g.ngroups)),
        ("p_win", np.ones(g.ngroups)),
        ("r0", g.k.first()),
        ("p_original", g.k.first()),
        ("p_plus_ability", g.k.first()),
    ]:
        if not np.allclose(g[col].sum(), target, atol=1e-10, rtol=0):
            raise ValueError("Frozen whole-field probability sum differs")
    odds = frame.closing_win_odds.to_numpy(float)
    if not np.isfinite(odds).all() or (odds < 1).any():
        raise ValueError("Invalid saved win price")
    inverse = 1 / frame.closing_win_odds
    total = inverse.groupby(frame.race_id).transform("sum")
    if (total < 1).any() or not np.allclose(
        frame.q, inverse / total, atol=1e-12, rtol=0
    ):
        raise ValueError("Frozen price quality/q differs")
    p, r = (
        np.clip(frame.p_original, 1e-12, 1 - 1e-12),
        np.clip(frame.r0, 1e-12, 1 - 1e-12),
    )
    c = np.log(p) - np.log1p(-p) - np.log(r) + np.log1p(-r)
    if not np.allclose(frame.a, np.log(frame.q), atol=1e-12, rtol=0) or not np.allclose(
        frame.c, c, atol=1e-12, rtol=0
    ):
        raise ValueError("Frozen a/c feature differs")
    frame["b"] = np.log(frame.n / frame.k)
    return frame.sort_values(ORDER).reset_index(drop=True)


def validate_model_frame(frame, year):
    if set(frame.columns) != set(MODEL_COLUMNS):
        raise ValueError(
            "Predictor contract forbids teachers, payouts and availability"
        )
    if (
        frame.empty
        or frame.duplicated(KEYS).any()
        or not frame.year.eq(year).all()
        or not frame.race_date.str.startswith(str(year)).all()
        or frame[MODEL_COLUMNS].isna().any().any()
        or not np.isfinite(frame[["a", "b", "c"]].to_numpy(float)).all()
    ):
        raise ValueError("Fixed model year/identity/features differ")
    g = frame.groupby("race_id")
    if not g.size().eq(g.n.first()).all() or g.race_date.nunique().ne(1).any():
        raise ValueError("Incomplete model training/application field")


def feature_statistics(train):
    validate_model_frame(train, 2025)
    x = train[["a", "b", "c"]].to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    zero = sd == 0
    sd[zero] = 1.0
    return {
        "mean": mean.tolist(),
        "std": sd.tolist(),
        "zero_std": zero.tolist(),
        "ddof": 0,
    }


def matrix(frame, names, mean, sd):
    return np.column_stack(
        [
            np.ones(len(frame)),
            (frame[list(names)].to_numpy(float) - np.asarray(mean)) / np.asarray(sd),
        ]
    )


def objective(theta, x, target, weights):
    eta = x @ theta
    mu = np.exp(eta)
    penalty = theta.copy()
    penalty[0] = 0.0
    value = float(weights @ (mu - target * eta)) + L2 * float(penalty @ penalty) / 2
    gradient = x.T @ (weights * (mu - target)) + L2 * penalty
    return value, gradient


def fit_mean(train, target, model, stats):
    validate_model_frame(train, 2025)
    target = np.asarray(target, float)
    if len(target) != len(train) or not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("Invalid separate official gross teacher")
    names = MODELS[model]
    k = len(names)
    mean, sd = stats["mean"][:k], stats["std"][:k]
    x = matrix(train, names, mean, sd)
    weights = 1 / train.n.to_numpy(float) / train.race_id.nunique()
    if not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Race-balanced weights differ")
    started = time.monotonic()
    result = minimize(
        objective,
        np.zeros(k + 1),
        args=(x, target, weights),
        method="L-BFGS-B",
        jac=True,
        bounds=[BOUNDS] * (k + 1),
        options=OPTIONS,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(
            f"Fixed mean regression did not converge:{model}:{result.message}"
        )
    loss, gradient = objective(result.x, x, target, weights)
    if (
        not np.isfinite(loss)
        or not np.isfinite(gradient).all()
        or not np.isclose(result.fun, loss, atol=1e-12, rtol=0)
        or not np.allclose(result.jac, gradient, atol=1e-12, rtol=0)
    ):
        raise ValueError("Optimizer objective/jacobian differs")
    projected = result.x - np.clip(result.x - gradient, *BOUNDS)
    return {
        "model": model,
        "feature_order": ["intercept", *names],
        "theta": result.x.tolist(),
        "mean": mean,
        "std": sd,
        "zero_std": stats["zero_std"][:k],
        "ddof": 0,
        "l2_slopes_only": L2,
        "intercept_penalty": 0.0,
        "bounds": [list(BOUNDS)] * (k + 1),
        "initial": [0.0] * (k + 1),
        "options": OPTIONS,
        "train_year": 2025,
        "apply_year": 2026,
        "train_from": str(train.race_date.min()),
        "train_through": str(train.race_date.max()),
        "train_rows": len(train),
        "train_races": int(train.race_id.nunique()),
        "train_days": int(train.race_date.nunique()),
        "train_identity_sha256": subset.frame_digest(train, ORDER + ["horse_id"]),
        "train_features_teacher_sha256": subset.frame_digest(
            train.assign(gross_teacher=target),
            ORDER + ["horse_id", "a", "b", "c", "gross_teacher"],
        ),
        "optimizer": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "iterations": int(result.nit),
            "evaluations": int(result.nfev),
            "objective": loss,
            "gradient": gradient.tolist(),
            "projected_gradient": projected.tolist(),
            "projected_gradient_inf": float(np.abs(projected).max()),
            "elapsed_seconds": time.monotonic() - started,
        },
    }


def predict_mean(frame, record, year=2026):
    validate_model_frame(frame, year)
    if (
        record["train_through"] >= "2026-01-01"
        or record["train_year"] != 2025
        or record["apply_year"] != 2026
    ):
        raise ValueError("Future mean coefficients")
    x = matrix(frame, record["feature_order"][1:], record["mean"], record["std"])
    mu = np.exp(x @ np.asarray(record["theta"]))
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError("Invalid unmodified gross mean prediction")
    return mu


def selectors():
    for model in MODELS:
        for p in (0.5, 0.6, 0.7):
            for gross in (1.0, 1.1, 1.2):
                yield (
                    f"{model}__place_ge_{round(p * 100):03d}__gross_ge_{round(gross * 100):03d}",
                    model,
                    p,
                    gross,
                )


def select_keys(forecast):
    if set(forecast.columns) != set(SELECT_COLUMNS):
        raise ValueError("Selector contract forbids labels, payouts and availability")
    rows = []
    for name, model, p, gross in selectors():
        mask = forecast.p_plus_ability.ge(p) & forecast[f"mu_{model}"].ge(gross)
        chosen = forecast.loc[mask]
        part = chosen[ORDER + ["horse_id", "n", "k"]].copy()
        part["policy"], part["model"] = name, model
        part["probability_threshold"], part["gross_threshold"] = p, gross
        part["p"] = chosen.p_plus_ability.to_numpy(float)
        part["mu"] = chosen[f"mu_{model}"].to_numpy(float)
        part["stake_yen"] = 100
        rows.append(part)
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["policy"] + ORDER)
        .reset_index(drop=True)
    )


def attach_labels(forecasts, labels, year):
    labels = labels[LABEL_COLUMNS].copy()
    if (
        labels.duplicated(KEYS).any()
        or not labels.race_date.str.startswith(str(year)).all()
        or not labels[["y_place", "y_win"]].isin([0, 1]).all().all()
    ):
        raise ValueError("Invalid dated original teacher projection")
    result = forecasts.merge(
        labels, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_label")
    )
    if (
        result.y_place.isna().any()
        or not np.array_equal(result.race_date, result.race_date_label)
        or not np.array_equal(result.horse_number, result.horse_number_label)
    ):
        raise ValueError("Saved teacher full-field/date/number mismatch")
    expected = result.groupby("race_id").k.first()
    if (
        not np.array_equal(result.groupby("race_id").y_place.sum(), expected)
        or not result.groupby("race_id").y_win.sum().eq(1).all()
    ):
        raise ValueError("Original teacher cardinality differs")
    return result.drop(columns=["race_date_label", "horse_number_label"])


def official_join(forecasts, labels, official, raw_payout, selections, year):
    if (
        not forecasts.year.eq(year).all()
        or not official.race_date.str.startswith(str(year)).all()
        or not raw_payout.race_id.str.startswith(str(year)).all()
    ):
        raise ValueError("Official join must use only one fixed year")
    enriched = attach_labels(forecasts, labels, year)
    return subset.settle(enriched, selections, official, raw_payout)


def mean_diagnostics(frame, model):
    if frame.empty:
        return {
            "n": 0,
            "races": 0,
            "mean_realized_gross": None,
            "mean_mu": None,
            "race_mean_quasi_loss": None,
            "bins": [],
        }
    mu = frame[f"mu_{model}"].to_numpy(float)
    target = frame.place_return_yen.to_numpy(float) / 100
    loss = mu - target * np.log(mu)
    bins = []
    for lower, upper in zip(BANDS[:-1], BANDS[1:], strict=True):
        selected = (mu >= lower) & (mu < upper)
        bins.append(
            {
                "lower": lower,
                "upper": None if np.isinf(upper) else upper,
                "n": int(selected.sum()),
                "mean_realized_gross": float(target[selected].mean())
                if selected.any()
                else None,
                "mean_mu": float(mu[selected].mean()) if selected.any() else None,
            }
        )
    return {
        "n": len(frame),
        "races": int(frame.race_id.nunique()),
        "mean_realized_gross": float(target.mean()),
        "mean_mu": float(mu.mean()),
        "race_mean_quasi_loss": float(
            pd.Series(loss).groupby(frame.race_id.to_numpy()).mean().mean()
        ),
        "bins": bins,
    }


def diagnostic_gate(row):
    ci = row["intervals"]["roi"]["ci"]
    checks = {
        "roi_gt_one": row["roi"] is not None and row["roi"] > 1,
        "corrected_roi_lower_gt_one": ci is not None and ci[0] > 1,
        "n_at_least_300": row["n"] >= 300,
        "purchase_days_at_least_50": row["days"] >= 50,
        "hit_rate_at_least_50pct": row["hit_rate"] is not None
        and row["hit_rate"] >= 0.5,
        "official_race_coverage_at_least_10pct": row["race_coverage"] is not None
        and row["race_coverage"] >= 0.1,
    }
    return {
        "checks": checks,
        "single_year_diagnostic_pass": all(checks.values()),
        "multi_period_condition_met": False,
        "joint_candidate": False,
        "can_adopt": False,
    }


def evaluate(
    predictions,
    selections,
    universe,
    settled,
    train_diagnostics,
    b=40000,
    seed=20261107,
    alpha=0.05 / 54,
):
    days = sorted(predictions.race_date.unique())
    weights = base.draws(days, b, seed)
    policies, day_rows, months, coverage, win_rows, decisions = [], [], [], [], [], []
    for name, model, p, gross in selectors():
        bets = settled.loc[settled.policy.eq(name)]
        row = {
            "policy": name,
            "model": model,
            "probability_threshold": p,
            "gross_threshold": gross,
            **base.account(bets, universe),
        }
        row["mean_mu"] = float(bets.mu.mean()) if len(bets) else None
        row["predicted_minus_realized_gross"] = (
            row["mean_mu"] - row["roi"] if len(bets) else None
        )
        daily = bets.assign(
            count=1,
            p_sum=bets.p,
            mu_sum=bets.mu,
            gross_error_sum=bets.mu - bets.return_yen / 100,
        )
        cols = ["count", "hit", "p_sum", "mu_sum", "gross_error_sum", "return_yen"]
        matrix = base.daily_matrix(daily, days, cols)
        count, hit, _, _, gap, returns = (weights @ matrix).T
        row["intervals"] = {
            "roi": base.ratio_ci(returns, count * 100, alpha),
            "hit_rate": base.ratio_ci(hit, count, alpha),
            "predicted_minus_realized_gross": base.ratio_ci(gap, count, alpha),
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
        for month in sorted(universe.race_date.str[:7].unique()):
            u = universe.loc[universe.race_date.str.startswith(month)]
            chosen = bets.loc[bets.race_date.str.startswith(month)]
            months.append(
                {
                    "policy": name,
                    "model": model,
                    "month": month,
                    "mean_mu": float(chosen.mu.mean()) if len(chosen) else None,
                    **base.account(chosen, u),
                }
            )
        all_selected = selections.loc[selections.policy.eq(name)]
        coverage.append(
            {
                "policy": name,
                "all_forecast_selected_n": len(all_selected),
                "all_forecast_selected_races": int(all_selected.race_id.nunique()),
                "all_forecast_selected_days": int(all_selected.race_date.nunique()),
                "all_forecast_race_coverage": float(
                    all_selected.race_id.nunique() / predictions.race_id.nunique()
                ),
                "all_forecast_day_coverage": float(
                    all_selected.race_date.nunique() / len(days)
                ),
                "official_selected_n": len(bets),
                "unsettled_n": len(all_selected) - len(bets),
            }
        )
        win = bets.copy()
        win["hit"], win["return_yen"], win["p"] = (
            win.y_win,
            win.win_return_yen,
            win.p_win,
        )
        win_rows.append(
            {"policy": name, "diagnostic_only": True, **base.account(win, universe)}
        )
        decisions.append({"policy": name, **diagnostic_gate(row)})
        policies.append(row)
    summary = {
        "scope": "Previously observed2026-only pricing screen, not independent multi-year or executable-quote proof",
        "cohort": {
            "forecast_rows": len(predictions),
            "forecast_races": int(predictions.race_id.nunique()),
            "forecast_days": len(days),
            "official_rows": len(universe),
            "official_races": int(universe.race_id.nunique()),
            "official_days": int(universe.race_date.nunique()),
        },
        "policies": policies,
        "selection_coverage": coverage,
        "mean_diagnostics": {
            "training2025": train_diagnostics,
            "evaluation2026": {
                model: mean_diagnostics(universe, model) for model in MODELS
            },
        },
        "same_horse_win_proxy_diagnostic": win_rows,
        "bootstrap": {
            "b": b,
            "seed": seed,
            "alpha": alpha,
            "family": "18 x ROI/hit/gross calibration gap=54",
            "common_all_forecast_days": len(days),
        },
        "probability_component": "same frozen phase5 p_plus_ability for both arms, no new probability fits",
        "control_label": "market-feature gross regressor with common ability probability eligibility; not market-only strategy",
        "gross_gap_unit": "(sum mu - sum return_yen/100)/N, predicted minus realized per100yen multiplier",
        "price_basis": "q derived from stored completed WIN prices, official PLACE settlement; not executable expected return",
        "mean_fit_count": 2,
        "new_probability_fits": 0,
        "new_booster_fits": 0,
        "multi_period_condition_met": False,
        "joint_candidate": False,
        "can_adopt": False,
        "ordering": ORDER,
        "ordering_caveat": "race_id within day is not verified post chronology",
        "limitations": [
            "historical outcomes already inspected",
            "fitted-model conditional day CIs omit refit and research selection uncertainty",
            "official coverage limited/nonuniform",
            "original six-member native booster bytes unavailable",
            "mean predictions can be misspecified and miscalibrated inside eligibility/selection domains",
        ],
    }
    decision = {
        "status": "PASS",
        "cells": decisions,
        "any_single_year_diagnostic_pass": any(
            x["single_year_diagnostic_pass"] for x in decisions
        ),
        "multi_period_condition_met": False,
        "joint_candidate": False,
        "can_adopt": False,
        "eligible_for_verdict": False,
    }
    return summary, pd.DataFrame(day_rows), months, decision


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Fixed54-family bootstrap differs")
    bound = {}
    for name, digest in protocol["inputs_and_source_sha256"].items():
        p = (Path(name) if Path(name).is_absolute() else ROOT / name).resolve()
        if base.sha(p) != digest:
            raise ValueError(f"Frozen binding changed:{name}")
        bound[str(p)] = digest
    required = [
        SOURCE,
        ORIGIN_PROTOCOL,
        ORIGIN_MANIFEST,
        ORIGIN_AUDIT,
        ORIGIN_AUDIT_PROTOCOL,
        OFFICIAL,
        OFFICIAL_RAW,
        PLAN,
        TEST_PATH,
        INPUT_BINDINGS,
        SUBSET_PATH,
        subset.BASE_PATH,
        Path(__file__),
    ]
    if not all(str(p.resolve()) in bound for p in required):
        raise ValueError("All input/source/test/plan/origin/audit bindings required")
    registered = json.loads(INPUT_BINDINGS.read_text())
    for name, record in registered["bindings"].items():
        if bound.get(str((ROOT / name).resolve())) != record["sha256"]:
            raise ValueError("Registered prefit input binding differs")
    origin = json.loads(ORIGIN_PROTOCOL.read_text())
    for name, digest in origin["inputs_and_source_sha256"].items():
        path = (Path(name) if Path(name).is_absolute() else ROOT / name).resolve()
        if bound.get(str(path)) != digest:
            raise ValueError("Original phase5 provenance must remain frozen")
    manifest = json.loads(ORIGIN_MANIFEST.read_text())
    for name, digest in manifest.items():
        if bound.get(str((SOURCE.parent / name).resolve())) != digest:
            raise ValueError("Original phase5 outputs must be frozen")
    audit = json.loads(ORIGIN_AUDIT.read_text())
    if (
        audit["status"] != "PASS"
        or not audit["pre_post_bindings_equal"]
        or audit["protocol_sha256"] != base.sha(ORIGIN_AUDIT_PROTOCOL)
    ):
        raise ValueError("Original independent audit must PASS at bound bytes")
    qa = json.loads(ORIGIN_AUDIT_PROTOCOL.read_text())
    for name, digest in qa["inputs_and_source_sha256"].items():
        path = (Path(name) if Path(name).is_absolute() else ROOT / name).resolve()
        if bound.get(str(path)) != digest:
            raise ValueError("Original independent audit inputs must be frozen")


def labels_for(year):
    return pd.read_parquet(
        SOURCE, columns=LABEL_COLUMNS, filters=[("year", "==", year)]
    )


def payouts_for(year):
    official = pd.read_parquet(
        OFFICIAL,
        filters=[
            ("race_date", ">=", f"{year}-01-01"),
            ("race_date", "<=", f"{year}-12-31"),
        ],
    )
    raw = pd.read_parquet(
        OFFICIAL_RAW,
        filters=[
            ("race_id", ">=", f"{year}00000000"),
            ("race_id", "<=", f"{year}99999999"),
        ],
    )
    return official, raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("New immutable output required")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    prepared = prepare_forecasts(pd.read_parquet(SOURCE, columns=SOURCE_COLUMNS))
    if len(prepared) != 77310 or prepared.race_id.nunique() != 5607:
        raise ValueError("Frozen full prediction scope differs")
    prior = prepared.loc[prepared.year.eq(2025)].copy()
    future = prepared.loc[prepared.year.eq(2026)].copy()
    empty = pd.DataFrame(columns=KEYS)
    train, _, _ = official_join(
        prior, labels_for(2025), *payouts_for(2025), empty, 2025
    )
    if (
        len(train) != 11189
        or train.race_id.nunique() != 797
        or train.race_date.nunique() != 109
    ):
        raise ValueError("Frozen2025training cohort differs")
    if (
        len(future) != 31079
        or future.race_id.nunique() != 2251
        or future.race_date.nunique() != 70
    ):
        raise ValueError("Frozen2026forecast scope differs")
    args.out.mkdir(parents=True, exist_ok=False)
    subset.save_frame(args.out / "prepared-forecast-inputs.parquet", prepared)
    subset.save_frame(args.out / "training-official-universe.parquet", train)
    model_input = train[MODEL_COLUMNS].copy()
    target = train.place_return_yen.to_numpy(float) / 100
    stats = feature_statistics(model_input)
    models = []
    directory = args.out / "models"
    directory.mkdir()
    for model in MODELS:
        record = fit_mean(model_input, target, model, stats)
        record.update(
            {
                "apply_from": str(future.race_date.min()),
                "apply_through": str(future.race_date.max()),
                "apply_rows": len(future),
                "apply_races": int(future.race_id.nunique()),
            }
        )
        subset.write_json(directory / f"{model}.json", record)
        future[f"mu_{model}"] = predict_mean(future[MODEL_COLUMNS].copy(), record)
        train[f"mu_{model}"] = predict_mean(model_input, record, year=2025)
        models.append(record)
    for key in ("mean", "std", "zero_std"):
        if models[0][key] != models[1][key][:2]:
            raise ValueError("Shared feature statistics differ")
    subset.save_frame(args.out / "training-predictions.parquet", train)
    subset.save_frame(args.out / "predictions.parquet", future)
    selections = select_keys(future[SELECT_COLUMNS].copy())
    subset.save_frame(args.out / "selection-keys.parquet", selections)
    subset.write_json(
        args.out / "selection-before-settlement.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "predictions_sha256": base.sha(args.out / "predictions.parquet"),
            "selection_sha256": base.sha(args.out / "selection-keys.parquet"),
            "evaluation2026_settlement_values_read_before_receipt": False,
            "historical_outcomes_previously_inspected": True,
        },
    )
    universe, settled, status = official_join(
        future, labels_for(2026), *payouts_for(2026), selections, 2026
    )
    if len(universe) != 30353 or universe.race_id.nunique() != 2198:
        raise ValueError("Frozen2026official cohort differs")
    for name, frame in [
        ("official-universe.parquet", universe),
        ("policy-bets.parquet", settled),
        ("selection-settlement-status.parquet", status),
    ]:
        subset.save_frame(args.out / name, frame)
    diagnostics = {model: mean_diagnostics(train, model) for model in MODELS}
    summary, daily, months, decision = evaluate(
        future, selections, universe, settled, diagnostics, **BOOTSTRAP
    )
    summary["source_protocol_sha256"] = base.sha(args.protocol)
    summary["training_scope"] = {
        "year": 2025,
        "rows": len(train),
        "races": 797,
        "days": 109,
        "from": str(train.race_date.min()),
        "through": str(train.race_date.max()),
    }
    subset.save_frame(args.out / "policy-days.parquet", daily)
    for name, value in [
        ("summary.json", summary),
        ("months.json", months),
        ("decision.json", decision),
        (
            "fit-ledger.json",
            {
                "real_small_mean_fits": 2,
                "new_probability_fits": 0,
                "new_booster_fits": 0,
                "records": [
                    {"model": m["model"], "train_year": 2025, "apply_year": 2026}
                    for m in models
                ],
            },
        ),
    ]:
        subset.write_json(args.out / name, value)
    verify_protocol(protocol)
    subset.write_json(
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
                "mean_fits": 2,
                "new_probability_fits": 0,
                "official2026_races": 2198,
                "single_year_diagnostic_passes": sum(
                    x["single_year_diagnostic_pass"] for x in decision["cells"]
                ),
                "joint_candidate": False,
                "can_adopt": False,
            }
        )
    )


if __name__ == "__main__":
    main()
