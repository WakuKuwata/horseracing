"""Test morning within-band residual learning on previously held-out incumbent scores."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from scripts import jrdb_long_10am_full_single_winner as base
from scripts import jrdb_long_10am_relative_top3 as relative


C, E, O = base.C, base.E, base.O
OUT = base.OUT.with_name("sk-10am-long-incumbent-residual-20261127")
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
META, CURRENT = base.META, base.ANCHOR
YEARS = tuple(y for y in base.YEARS if y >= 2013)
TEMPERATURE, RESIDUAL = "incumbent_temperature", "incumbent_residual"
METHODS = (CURRENT, TEMPERATURE, RESIDUAL)
RULES = relative.RULES
STATIC = (
    "log_market_probability", "field_size", "career_starts", "prev_finish_pct", "class_change",
    "dist_change", "days_since_last", "jrdb197_s_mean3_idm", "jrdb179_workout_index",
    "jrdb179_finish_index", "jrdb197_k_idm_rank_frac", "jrdb197_k_log_odds_over_kijun", "jockey_excess_365",
)
ADDED = ("morning_rank", "anchor_log_band_share", "anchor_log_share_over_market")
PARAMETERS = {
    "learning_rate": 0.04, "num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 240,
    "lambda_l2": 25.0, "metric": "None", "num_threads": 1, "deterministic": True, "force_row_wise": True,
    "seed": 1, "verbosity": -1,
}


def registration():
    prior = base.registration()
    if not REG.exists():
        refs = {"code": __file__, "base_inputs": base.INPUTS, "relative_report": relative.REPORT,
                "objective_code": O.__file__, "metrics_and_replay_code": relative.replay.__file__}
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": datetime.now(UTC).isoformat(),
            "references": {name: E.as_ref(path) for name, path in refs.items()},
            "years": list(YEARS), "first_train_year": 2010, "rounds": 60, "parameters": PARAMETERS,
            "display_threshold": prior["settings"]["threshold"], "stake": prior["settings"]["stake"],
            "features": [*STATIC, *ADDED], "temperature_bounds": [0.5, 1.5],
            "fit": "Within each past race's observed winning band, learn a score adjustment from a fixed offset "
                   "log(incumbent probability). A singleton winning band has no gradient. "
                   "The rank-preserving control fits one positive exponent on past top-band wins.",
            "apply": "Score only rank<=3 by minimum tied rank and retain the exact saved raw band mass. "
                     "If any adjusted probability is out of range, retain the incumbent for that entire band.",
            "retrospective": True, "same_incumbent_recipe_all_years": False,
            "historical_exact_feature_release_proven": False,
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for ref in reg["references"].values():
        E.verified(ref)
    return reg


def prepare(reg):
    baseline = C.sealed(C.read(E.verified(reg["references"]["relative_report"])), "report_sha")
    archived = C.sealed(C.read(E.verified(reg["references"]["base_inputs"])), "inputs_sha")
    paired = pd.read_parquet(E.verified(baseline["predictions"]), columns=META + ["band", CURRENT, "won"])
    frame = pd.read_parquet(E.verified(archived["features"]), columns=META + list(STATIC), filters=[("year", ">=", 2010)])
    pd.testing.assert_frame_equal(frame[META], paired[META], check_exact=True, check_dtype=False)
    assert len(frame) == 525967 and frame.race_id.nunique() == 37605
    assert np.isfinite(paired[CURRENT]).all() and paired[CURRENT].between(0, 1, inclusive="right").all()
    rank = frame.odds.groupby(frame.race_id, sort=False).rank(method="min")
    band = pd.cut(rank, [0, 3, 9, 18], labels=["1–3", "4–9", "10+"])
    assert band.equals(paired.band)
    group = [frame.race_id, band]
    market = frame.odds.rdiv(1)
    np.testing.assert_allclose(np.log(market / market.groupby(frame.race_id, sort=False).transform("sum")),
                               frame.log_market_probability, rtol=0, atol=1e-12)
    log_q = np.log(market / market.groupby(group, sort=False, observed=True).transform("sum"))
    log_p = np.log(paired[CURRENT] / paired[CURRENT].groupby(group, sort=False, observed=True).transform("sum"))
    prepared = frame.assign(band=band, incumbent=paired[CURRENT], morning_rank=rank, anchor_log_band_share=log_p,
                            anchor_log_share_over_market=log_p - log_q)
    assert not np.isinf(prepared[reg["features"]].to_numpy(float)).any()
    path = OUT / "model-inputs.parquet"
    prepared.to_parquet(path, index=False)
    C.write(INPUTS, C.seal({
        "registration_sha": reg["registration_sha"], "features": E.as_ref(path), "paired": baseline["predictions"],
        "races": int(frame.race_id.nunique()), "rows": len(frame),
    }, "inputs_sha"), immutable=True)


def winning_groups(train, won):
    winning_band = train.loc[won, ["race_id", "band"]].set_index("race_id", verify_integrity=True).band
    assert winning_band.size == train.race_id.nunique()
    group = train.loc[train.band.eq(train.race_id.map(winning_band))]
    sizes = group.groupby("race_id", sort=False).race_id.transform("size")
    return group.loc[sizes.ge(2)], int(sizes.eq(1).sum())


def fit_temperature(top_winning, won, bounds):
    sizes = O.sizes_from_ids(top_winning.race_id)
    offset = top_winning.anchor_log_band_share.to_numpy()
    target = won.loc[top_winning.index].to_numpy()
    O.validate_labels(target, sizes)

    def nll(exponent):
        return -np.log(O.probabilities(offset * exponent, sizes)[target]).mean()

    fit = minimize_scalar(nll, method="bounded", bounds=bounds, options={"xatol": 1e-10})
    assert fit.success and bounds[0] <= fit.x <= bounds[1] and fit.fun <= nll(1) + 1e-12
    return float(fit.x)


def fit(year, reg, inputs):
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        return
    start = monotonic()
    past = [("year", "<", year)]
    source = E.verified(inputs["features"])
    train = pd.read_parquet(source, filters=past)
    targets = pd.read_parquet(E.verified(inputs["paired"]), columns=META + ["won"], filters=past)
    held = pd.read_parquet(source, filters=[("year", "==", year)])
    pd.testing.assert_frame_equal(train[META], targets[META], check_exact=True, check_dtype=False)
    assert train.year.min() == reg["first_train_year"] and train.year.max() == year - 1
    assert train.race_date.max() < held.race_date.min() and held.year.eq(year).all()
    assert not set(train.race_id).intersection(held.race_id)
    groups, singletons = winning_groups(train, targets.won)
    top_winning = groups.loc[groups.band.eq("1–3")]
    exponent = fit_temperature(top_winning, targets.won, reg["temperature_bounds"])
    sizes = O.sizes_from_ids(groups.race_id)
    labels = targets.won.loc[groups.index].to_numpy(float)
    initial = groups.anchor_log_band_share.to_numpy()
    loss = O.conditional_objective(sizes, labels)
    verified_offset = False

    def objective(scores, dataset):
        nonlocal verified_offset
        if not verified_offset:
            np.testing.assert_array_equal(scores, initial)
            verified_offset = True
        return loss(scores, dataset)

    columns = reg["features"]
    X = groups[columns].to_numpy(float)
    data = lgb.Dataset(X, label=labels, init_score=initial, feature_name=columns)
    print(f"{year}: {len(sizes):,} historical winning bands, temperature {exponent:.6f}", flush=True)
    model = lgb.train({**reg["parameters"], "objective": objective}, data, num_boost_round=reg["rounds"])
    assert model.current_iteration() == reg["rounds"] and verified_offset
    top = held.loc[held.band.eq("1–3")]
    xt = top[columns].to_numpy(float)
    initial_test = top.anchor_log_band_share.to_numpy()
    test_groups = O.sizes_from_ids(top.race_id)

    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{year}-") as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        model_path, forecast = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(model_path))
        raw = model.predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1))
        top[META].assign(
            temperature_share=O.probabilities(initial_test * exponent, test_groups),
            residual_share=O.probabilities(initial_test + raw, test_groups),
        ).to_parquet(forecast, index=False)
        body = {
            "year": year, "train_first": train.race_date.min(), "train_last": train.race_date.max(),
            "test_first": held.race_date.min(), "training_races": int(train.race_id.nunique()),
            "training_informative_groups": len(sizes), "singleton_groups": singletons, "train_rows": len(groups),
            "training_groups_by_band": {str(k): int(v) for k, v in groups.groupby("band", observed=True).race_id.nunique().items()},
            "temperature": exponent, "temperature_training_races": int(top_winning.race_id.nunique()),
            "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
            "offset_verified": verified_offset, "native_replay_equal": True, "seconds": monotonic() - start,
            "files": {f.name: {"path": str(folder / f.name), "sha256": E.sha(f)} for f in (model_path, forecast)},
        }
        assert body["training_races"] == len(sizes) + singletons
        C.write(stage / "fit.json", C.seal(body, "fit_sha"), immutable=True)
        stage.rename(folder)


def replace_top_band(rows, top, shares):
    band = rows.loc[top, ["race_id", CURRENT]]
    mass = band[CURRENT].groupby(band.race_id, sort=False).transform("sum")
    new = pd.Series(shares, index=band.index).mul(mass)
    invalid = ~new.between(0, 1)
    fallback = band.race_id.loc[invalid].unique()
    use = new.where(~band.race_id.isin(fallback), band[CURRENT])
    values = rows[CURRENT].copy()
    values.loc[top] = use
    return values, fallback


def profit_diagnostics(frame, stake, reference):
    candidate = frame[f"buy_live_{RESIDUAL}"].astype(int)
    baseline = frame[f"buy_live_{reference}"].astype(int)
    profit = frame.actual_return_yen.sub(stake).mul(candidate - baseline).groupby(frame.race_date).sum()
    total = int(profit.sum())
    return {"difference_yen": total, **{
        f"excluding_best_{n}_days_yen": total - int(profit.loc[profit.gt(0)].nlargest(n).sum()) for n in (5, 10)
    }}


def evaluate(reg, inputs):
    prior = C.sealed(C.read(E.verified(reg["references"]["relative_report"])), "report_sha")
    rows = pd.read_parquet(E.verified(inputs["paired"]), filters=[("year", ">=", YEARS[0])])
    assert rows.race_id.nunique() == 30885
    top = rows.band.eq("1–3")
    forecasts, fits, temperatures = [], {}, {}
    for year in YEARS:
        path = OUT / "fits" / str(year) / "fit.json"
        receipt = C.sealed(C.read(path), "fit_sha")
        assert receipt["year"] == year and receipt["registration_sha"] == reg["registration_sha"]
        assert receipt["inputs_sha"] == inputs["inputs_sha"] and receipt["train_last"][:4] == str(year - 1)
        assert receipt["train_last"] < receipt["test_first"] and receipt["offset_verified"] and receipt["native_replay_equal"]
        files = {key: E.verified(ref) for key, ref in receipt["files"].items()}
        forecasts.append(pd.read_parquet(files["forecast.parquet"]))
        fits[str(year)] = E.as_ref(path)
        temperatures[str(year)] = receipt["temperature"]
    held = pd.concat(forecasts, ignore_index=True)
    pd.testing.assert_frame_equal(held[META], rows.loc[top, META].reset_index(drop=True), check_exact=True, check_dtype=False)
    fallback = {}
    for method, share in ((TEMPERATURE, "temperature_share"), (RESIDUAL, "residual_share")):
        rows[method], fallback[method] = replace_top_band(rows, top, held[share].to_numpy())
        np.testing.assert_array_equal(rows.loc[~top, method], rows.loc[~top, CURRENT])
        band_mass = rows.groupby(["race_id", "band"], observed=True)[[CURRENT, method]].sum()
        np.testing.assert_allclose(band_mass[CURRENT], band_mass[method], rtol=0, atol=1e-12)
        for rule, value, threshold in (("live", rows.payout_forecast, rows.threshold),
                                       ("display", rows.odds, reg["display_threshold"])):
            buy = rows[method].mul(value).gt(threshold)
            np.testing.assert_array_equal(buy.loc[~top], rows.loc[~top, f"buy_{rule}_{CURRENT}"])
            rows[f"buy_{rule}_{method}"] = buy

    scopes = {**{str(y): f for y, f in rows.groupby("year")}, "recent": rows.loc[rows.year.ge(2024)], "pool": rows}
    results = {}
    for period, frame in scopes.items():
        top_win = frame.won & frame.band.eq("1–3")
        races = int(frame.race_id.nunique())
        methods = {}
        for method in METHODS:
            stats = {rule: relative.replay.reproduce_stats(frame, method, frame[f"buy_{rule}_{method}"]) for rule in RULES}
            stats["display"]["stake_yen"] = stats["display"]["points"] * reg["stake"]
            if method == CURRENT and period != "pool":
                assert all(stats[r] == prior["results"][period]["methods"][CURRENT][r] for r in RULES)
            delta = np.log(frame.loc[top_win, CURRENT] / frame.loc[top_win, method]).mean()
            np.testing.assert_allclose(stats["live"]["nll"] - methods.get(CURRENT, stats)["live"]["nll"],
                                       delta * top_win.sum() / races, rtol=0, atol=1e-12)
            methods[method] = {**stats, "conditional_nll_delta": delta,
                               "invalid_fallback_races": int(frame.loc[frame.race_id.isin(fallback.get(method, [])), "race_id"].nunique())}
        results[period] = {"races": races, "top_band_wins": int(top_win.sum()), "methods": methods,
                           "live_profit_change": {ref: profit_diagnostics(frame, reg["stake"], ref) for ref in (CURRENT, TEMPERATURE)}}

    output = OUT / "paired-predictions-and-tickets.parquet"
    columns = META + ["band", "won", "actual_return_yen", "payout_forecast", "threshold"]
    columns += [*METHODS, *[f"buy_{rule}_{m}" for rule in RULES for m in METHODS]]
    rows[columns].to_parquet(output, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
        "fits": fits, "predictions": E.as_ref(output), "purchase_rule": prior["purchase_rule"],
        "temperatures": temperatures, "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    reg = registration()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    if not INPUTS.exists():
        prepare(reg)
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    assert inputs["registration_sha"] == reg["registration_sha"]
    (OUT / "fits").mkdir(mode=0o700, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, YEARS, [reg] * len(YEARS), [inputs] * len(YEARS)))
    evaluate(reg, inputs)


if __name__ == "__main__":
    main()
