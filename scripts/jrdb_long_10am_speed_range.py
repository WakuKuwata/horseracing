"""Compare conditional JRDB clock mean versus mean and predictive range."""

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts import jrdb_long_10am_full_single_winner as base
from scripts import jrdb_long_10am_relative_top3 as prior
from scripts import jrdb_long_10am_full_single_purchase_replay as replay


C, E, O = base.C, base.E, base.O
OUT = base.OUT.with_name("sk-10am-long-speed-range-20261127")
REG, DATA, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
EVIDENCE = OUT.parent / "sk-10am-clock-pretrain-20261124/clock-evidence.json"
META = base.META
KEYS = ["race_id", "horse_id", "race_date"]
YEAR_CLOCK = range(2011, 2027)
YEAR_REPLAY = range(2013, 2027)
STATIC = ("distance", "field_size", "age", "jockey_weight", "career_starts", "days_since_last",
          "dist_change", "class_change", "prev_finish_pct", "prev_last3f_rank", "jrdb197_s_mean3_idm")
HISTORY = ("last", "mean3", "sd5", "count")
FEATURES = (
    *STATIC, "is_dirt", "venue_number",
    *(f"history_{value}" for value in HISTORY), *(f"surface_{value}" for value in HISTORY),
    "peer_mean", "peer_surface_mean",
)
CANDIDATES = {
    "clock_mean": ("predicted_mean",),
    "clock_mean_and_range": ("predicted_mean", "predicted_downside", "predicted_upside"),
}
ROUNDS = 56
PARAMETERS = {
    "learning_rate": 0.08, "num_leaves": 15, "min_data_in_leaf": 240, "lambda_l2": 10,
    "verbosity": -1, "seed": 1, "num_threads": 1, "force_col_wise": True, "deterministic": True,
}
RANGE = {"q10": 0.1, "q90": 0.9}
RIDGE, COEFFICIENT_LIMIT = 0.01, 0.5


def register():
    if not REG.exists():
        sources = {"code": __file__, "clock_evidence": EVIDENCE, "base": base.INPUTS,
                   "paired": prior.REPORT, "objective": O.__file__, "metrics": replay.__file__}
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": datetime.now(UTC).isoformat(),
            "sources": {key: E.as_ref(path) for key, path in sources.items()},
            "clock_years": list(YEAR_CLOCK), "replay_years": list(YEAR_REPLAY),
            "features": list(FEATURES), "regression_rounds": ROUNDS, "regression_parameters": PARAMETERS,
            "quantiles": RANGE, "history_lag_days": 7,
            "target": "Prior-condition standardized SED finish clock, minus the actual eligible field mean. "
                      "Require at least two verified finish times. Positive is faster.",
            "history_features": "Same horse's last, mean3, sd5, and count of clocks with a strict 7-day lag. "
                                "Construct both all-course and same-surface histories. Opponent features average "
                                "others' eligible clock means on the registered field. No morning market input to clock heads.",
            "variance_features": "Q10/Q90 from the same data and features as the mean. Order endpoints, "
                                 "then use nonnegative mean-to-endpoint spreads.",
            "winner_models": CANDIDATES, "winner_ridge": RIDGE, "coefficient_limit": COEFFICIENT_LIMIT,
            "anchor": "Preserve incumbent (fold-specific annual-204 recipe) race mass. "
                      "Fit regularized linear score offsets on past-only clock forecasts and observed winners. "
                      "For a candidate invalid in a race, retain the entire incumbent race.",
            "scope": "2013–2026 same 30,885 races and exact 10am odds, exploratory retrospective. "
                     "Saved clock evidence ends in 2025; official 2026 winners/payouts support the 2026 prediction comparison.",
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for reference in reg["sources"].values():
        E.verified(reference)
    return reg


def history_features(frame, observations, group, prefix):
    source = observations.sort_values([*group, "day"]).copy()
    counts = source.groupby(group, sort=False)
    source[f"{prefix}_last"] = source.clock_target
    source[f"{prefix}_count"] = counts.cumcount() + 1
    source[f"{prefix}_mean3"] = counts.clock_target.rolling(3, min_periods=1).mean().droplevel(list(range(len(group))))
    source[f"{prefix}_sd5"] = counts.clock_target.rolling(5, min_periods=2).std().droplevel(list(range(len(group))))
    values = [f"{prefix}_{name}" for name in HISTORY]
    asof = pd.merge_asof(
        frame[group].assign(cutoff=frame.day - pd.Timedelta(days=7), row=frame.index).sort_values("cutoff"),
        source[[*group, "day", *values]].sort_values("day"), left_on="cutoff", right_on="day",
        by=group, direction="backward", allow_exact_matches=True,
    ).set_index("row").sort_index()
    observed = asof.day.notna()
    assert asof.index.equals(frame.index) and asof.loc[observed, "day"].le(asof.loc[observed, "cutoff"]).all()
    asof[f"{prefix}_count"] = asof[f"{prefix}_count"].fillna(0)
    return asof[values]


def prepare(reg):
    sources = reg["sources"]
    evidence = C.read(E.verified(sources["clock_evidence"]))
    frame_ref = C.sealed(C.read(E.verified(sources["base"])), "inputs_sha")["features"]
    frame = pd.read_parquet(E.verified(frame_ref), columns=[*META, *STATIC, "track_type", "venue_code"],
                            filters=[("year", ">=", 2010)])
    report = C.sealed(C.read(E.verified(sources["paired"])), "report_sha")
    paired_ref = report["predictions"]
    paid = pd.read_parquet(E.verified(paired_ref), columns=META)
    pd.testing.assert_frame_equal(frame[META], paid[META], check_exact=True, check_dtype=False)
    assert frame.race_id.nunique() == 37605 and len(frame) == 525967
    clock = pd.read_parquet(E.verified(evidence["clock_labels"]), columns=KEYS + ["clock_target", "reference_last_day"])
    assert clock.reference_last_day.lt(clock.race_date).all() and not clock.duplicated(KEYS).any()
    track = pd.read_parquet(E.verified(evidence["canonical_results"]), columns=KEYS + ["track_type"],
                           filters=[("race_date", ">=", "2010-01-01"), ("race_date", "<", "2026-01-01")])
    clock = clock.merge(track, on=KEYS, how="left", validate="one_to_one", sort=False)
    assert clock.track_type.notna().all() and not clock.duplicated(["horse_id", "race_date"]).any()
    clock["day"] = pd.to_datetime(clock.race_date)
    frame["day"] = pd.to_datetime(frame.race_date)
    frame["is_dirt"] = frame.track_type.eq("ダ").astype(float)
    frame["venue_number"] = pd.to_numeric(frame.venue_code, errors="raise")
    frame.track_type = frame.track_type.astype(str)
    clock.track_type = clock.track_type.astype(str)
    assert frame.track_type.isin(["芝", "ダ"]).all()
    frame = frame.join(history_features(frame, clock, ["horse_id"], "history"))
    frame = frame.join(history_features(frame, clock, ["horse_id", "track_type"], "surface"))
    for original, feature in (("history_mean3", "peer_mean"), ("surface_mean3", "peer_surface_mean")):
        known = frame[original].notna()
        values = frame[original].fillna(0)
        num = values.groupby(frame.race_id, sort=False).transform("sum") - values
        denom = known.groupby(frame.race_id, sort=False).transform("sum") - known.astype(int)
        frame[feature] = num.div(denom.where(denom.gt(0)))
    assert frame.history_count.ge(frame.surface_count).all()
    race_clock = clock.groupby("race_id", sort=False).clock_target
    valid = race_clock.transform("size").ge(2)
    clock["clock_target"] = (clock.clock_target - race_clock.transform("mean")).where(valid)
    frame = frame.merge(clock[KEYS + ["clock_target"]], on=KEYS, how="left", sort=False, validate="one_to_one")
    pd.testing.assert_frame_equal(frame[META], paid[META], check_exact=True, check_dtype=False)
    assert not np.isinf(frame[list(FEATURES)].to_numpy(float)).any()
    paths = {"features": OUT / "clock-inputs.parquet", "labels": OUT / "clock-labels.parquet"}
    frame[META + list(FEATURES)].to_parquet(paths["features"], index=False)
    frame[META + ["clock_target"]].to_parquet(paths["labels"], index=False)
    coverage = frame.groupby("year").agg(
        rows=("clock_target", "size"), clock_labels=("clock_target", "count"),
        horse_history=("history_last", "count"), same_surface_history=("surface_last", "count"),
    )
    C.write(DATA, C.seal({
        "registration_sha": reg["registration_sha"], "coverage_by_year": coverage.to_dict(orient="index"),
        "files": {k: E.as_ref(v) for k, v in paths.items()}, "paired": paired_ref,
        "clock_labels_source": evidence["clock_labels"], "canonical_source": evidence["canonical_results"],
    }, "inputs_sha"), immutable=True)


def fit_clocks(reg, data):
    feat, label = [E.verified(data["files"][name]) for name in ("features", "labels")]
    matrix = pd.read_parquet(feat)
    observed = pd.read_parquet(label)
    pd.testing.assert_frame_equal(matrix[META], observed[META], check_exact=True, check_dtype=False)
    columns = reg["features"]
    x = matrix[columns].to_numpy(float)
    y = observed.clock_target.to_numpy(float)
    clock_root = OUT / "clock-models"
    clock_root.mkdir(exist_ok=True)
    forecasts, refs = [], {}
    for year in reg["clock_years"]:
        fold = clock_root / str(year)
        train = matrix.year.lt(year).to_numpy() & np.isfinite(y)
        held = matrix.year.eq(year).to_numpy()
        assert matrix.loc[train, "year"].max() == year - 1
        assert matrix.loc[train, "race_date"].max() < matrix.loc[held, "race_date"].min()
        assert not set(matrix.loc[train, "race_id"]).intersection(matrix.loc[held, "race_id"])
        if not fold.exists():
            start = monotonic()
            dataset = lgb.Dataset(x[train], label=y[train], feature_name=columns)
            fitted = {}
            with TemporaryDirectory(dir=clock_root, prefix=f"{year}-") as tmp:
                dest = Path(tmp) / "complete"
                dest.mkdir()
                values = matrix.loc[held, META].copy()
                for name, alpha in {"mean": None, **reg["quantiles"]}.items():
                    objective = {"objective": "regression"} if alpha is None else {"objective": "quantile", "alpha": alpha}
                    model = lgb.train({**reg["regression_parameters"], **objective}, dataset, num_boost_round=reg["regression_rounds"])
                    path = dest / f"{name}.txt"
                    model.save_model(str(path))
                    predicted = model.predict(x[held], num_threads=1)
                    np.testing.assert_array_equal(predicted, lgb.Booster(model_file=str(path)).predict(x[held], num_threads=1))
                    values[f"predicted_{name}"] = predicted
                    fitted[name] = {"path": str(fold / path.name), "sha256": E.sha(path), "rounds": model.current_iteration()}
                pred = dest / "forecast.parquet"
                values.to_parquet(pred, index=False)
                C.write(dest / "fit.json", C.seal({
                    "registration_sha": reg["registration_sha"], "inputs_sha": data["inputs_sha"],
                    "forecast_year": year, "train_rows": int(train.sum()), "train_races": int(matrix.loc[train, "race_id"].nunique()),
                    "last_train_date": matrix.loc[train, "race_date"].max(), "first_forecast_date": matrix.loc[held, "race_date"].min(),
                    "models": fitted, "forecast": {"path": str(fold / pred.name), "sha256": E.sha(pred)},
                    "native_model_replay_equal": True, "seconds": monotonic() - start,
                }, "fit_sha"), immutable=True)
                dest.rename(fold)
            print(f"clock {year}: {train.sum():,} targets, mean/Q10/Q90, {monotonic() - start:.1f}s", flush=True)
        receipt = C.sealed(C.read(fold / "fit.json"), "fit_sha")
        assert receipt["registration_sha"] == reg["registration_sha"] and receipt["inputs_sha"] == data["inputs_sha"]
        assert receipt["forecast_year"] == year and receipt["last_train_date"] < receipt["first_forecast_date"]
        for ref in receipt["models"].values():
            E.verified(ref)
        saved = pd.read_parquet(E.verified(receipt["forecast"]))
        pd.testing.assert_frame_equal(saved[META], matrix.loc[held, META].reset_index(drop=True), check_exact=True, check_dtype=False)
        saved["clock_target"] = y[held]
        forecasts.append(saved)
        refs[str(year)] = E.as_ref(fold / "fit.json")
    return pd.concat(forecasts, ignore_index=True), refs


def centered(values, sizes):
    means = np.add.reduceat(values, np.r_[0, sizes.cumsum()[:-1]], axis=0) / sizes[:, None]
    return values - np.repeat(means, sizes, axis=0)


def fitted_winner(train, test, names, reg):
    sizes = O.sizes_from_ids(train.race_id)
    size_test = O.sizes_from_ids(test.race_id)
    won = train.won.to_numpy()
    offset = np.log(train.current.to_numpy())
    x = centered(train[list(names)].to_numpy(), sizes)
    xt = centered(test[list(names)].to_numpy(), size_test)
    scale = np.maximum(x.std(axis=0), 1e-3)
    x, xt = x / scale, xt / scale
    lambda_ = reg["winner_ridge"]

    def objective(coef):
        p = O.probabilities(offset + x @ coef, sizes)
        return (-np.log(p[won]).mean() + lambda_ * np.sum(coef**2) / 2,
                (x.T @ (p - won)) / len(sizes) + lambda_ * coef)

    limit = reg["coefficient_limit"]
    fitted = minimize(objective, np.zeros(len(names)), jac=True, method="L-BFGS-B", bounds=[(-limit, limit)] * len(names),
                      options={"ftol": 1e-13, "gtol": 1e-9})
    assert fitted.success and fitted.fun <= objective(np.zeros(len(names)))[0] + 1e-12
    base_ = test.current.to_numpy()
    mass = test.current.groupby(test.race_id, sort=False).transform("sum").to_numpy()
    derived = O.probabilities(np.log(base_) + xt @ fitted.x, size_test) * mass
    failed = test.race_id.loc[~pd.Series(derived, index=test.index).between(0, 1)].unique()
    derived = np.where(test.race_id.isin(failed), base_, derived)
    np.testing.assert_allclose(pd.Series(derived, index=test.index).groupby(test.race_id, sort=False).sum(),
                               test.groupby("race_id", sort=False).current.sum(), atol=1e-12, rtol=0)
    return derived, {"coefficients": dict(zip(names, fitted.x)), "scales": dict(zip(names, scale)),
                     "fallback_races": len(failed), "optimized_training_objective": fitted.fun}


def clock_quality(frame):
    valid = frame.loc[frame.clock_target.notna()]
    if valid.empty:
        return {"n": 0}
    assert (valid.year <= 2025).all()
    target = valid.clock_target.to_numpy()
    low = valid.predicted_q10.to_numpy()
    high = valid.predicted_q90.to_numpy()
    mean = valid.predicted_mean.to_numpy()
    return {
        "n": len(valid), "mean_mae": float(np.abs(mean - target).mean()),
        "mean_rmse": float(np.sqrt(np.square(mean - target).mean())),
        "q10_pinball": float(np.maximum(0.1 * (target - low), -0.9 * (target - low)).mean()),
        "q90_pinball": float(np.maximum(0.9 * (target - high), -0.1 * (target - high)).mean()),
        "q10_q90_coverage": float(((target >= np.minimum(low, high)) & (target <= np.maximum(low, high))).mean()),
        "crosses": int((low > high).sum()),
    }


def compare(reg, inputs, clock, refs):
    paired = pd.read_parquet(E.verified(inputs["paired"]), columns=META + [
        "won", "actual_return_yen", "current", "payout_forecast", "threshold", "buy_live_current", "buy_display_current",
    ], filters=[("year", ">=", reg["clock_years"][0])])
    pd.testing.assert_frame_equal(paired[META], clock[META], check_exact=True, check_dtype=False)
    rows = paired.join(clock.drop(columns=META))
    low = np.minimum(rows.predicted_q10, rows.predicted_q90)
    high = np.maximum(rows.predicted_q10, rows.predicted_q90)
    rows["predicted_downside"] = np.maximum(0, rows.predicted_mean - low)
    rows["predicted_upside"] = np.maximum(0, high - rows.predicted_mean)
    assert np.isfinite(rows[["current", "predicted_mean", "predicted_downside", "predicted_upside"]]).all().all()
    replay_rows, models = [], {}
    for year in reg["replay_years"]:
        train, test = rows.loc[rows.year.lt(year)], rows.loc[rows.year.eq(year)].copy()
        assert train.year.max() == year - 1 and train.race_date.max() < test.race_date.min()
        models[str(year)] = {"races": int(train.race_id.nunique()), "training_through": train.race_date.max()}
        for m, names in reg["winner_models"].items():
            test[m], models[str(year)][m] = fitted_winner(train, test, names, reg)
            test[f"buy_live_{m}"] = test[m].mul(test.payout_forecast).gt(test.threshold)
            test[f"buy_display_{m}"] = test[m].mul(test.odds).gt(1.20)
        replay_rows.append(test)
    paired_eval = pd.concat(replay_rows, ignore_index=True)
    assert paired_eval.race_id.nunique() == 30885 and len(paired_eval) == 429847
    periods = {"pool": paired_eval, "recent": paired_eval.loc[paired_eval.year.ge(2024)],
               **{str(year): g for year, g in paired_eval.groupby("year")}}
    result = {}
    for label, sample in periods.items():
        arm_results = {}
        winners = sample.loc[sample.won]
        for arm in ("current", *CANDIDATES):
            stats = {rule: replay.reproduce_stats(sample, arm, sample[f"buy_{rule}_{arm}"]) for rule in ("live", "display")}
            daily = sample.actual_return_yen.sub(100).mul(
                sample[f"buy_live_{arm}"].astype(int) - sample.buy_live_current.astype(int)).groupby(sample.race_date).sum()
            delta = float(np.log(winners.current / winners[arm]).mean())
            if arm != "current":
                np.testing.assert_allclose(delta, stats["live"]["nll"] - arm_results["current"]["live"]["nll"], atol=1e-12, rtol=0)
            arm_results[arm] = {**stats, "nll_delta": delta, "profit_delta": int(daily.sum()),
                                **{f"profit_delta_excluding_best_{n}_days": int(daily.sum() - daily.loc[daily.gt(0)].nlargest(n).sum()) for n in (5, 10)}}
        result[label] = {"races": int(sample.race_id.nunique()), "clock_quality": clock_quality(sample), "methods": arm_results}
    saved = OUT / "paired-predictions-and-tickets.parquet"
    paired_eval.to_parquet(saved, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(DATA), "predictions": E.as_ref(saved),
        "clock_fits": refs, "winner_models": models, "results": result, "production_changes": 0,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    reg = register()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    if not DATA.exists():
        prepare(reg)
    data = C.sealed(C.read(DATA), "inputs_sha")
    assert data["registration_sha"] == reg["registration_sha"]
    compare(reg, data, *fit_clocks(reg, data))


if __name__ == "__main__":
    main()
