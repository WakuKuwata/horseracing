"""Walk-forward benchmark of market odds and a single JRDB winner model."""

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import metrics as M
from scripts import jrdb_long_10am_settlement as baseline
from scripts.jrdb_production201 import features as sk


C, E, O = baseline.C, baseline.E, baseline.O
OUT = baseline.ART / "sk-10am-long-single-winner-20261126"
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
KEYS = E.C.KEYS
META = KEYS + ["race_date", "year", "horse_number", "odds"]
FEATURES = [*sk.S_FEATURES, *sk.K_FEATURES, "log_market_probability"]
METHODS = ("market", "single_jrdb", "current")
YEARS = baseline.YEARS


def load_registration():
    if not REG.exists():
        source = C.sealed(C.read(baseline.REPORT), "report_sha")
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "code": E.as_ref(__file__), "objective_code": E.as_ref(O.__file__), "metrics_code": E.as_ref(M.__file__),
            "metric_contract": "NLL normalized by race; Logloss, Brier, 10-bin equal mass ECE and bets use raw values.",
            "current_report": E.as_ref(baseline.REPORT), "current_probabilities_and_payouts": source["paired_predictions"],
            "baseline_inputs": source["inputs"], "market_registration": E.as_ref(E.REGISTRATION),
            "features": FEATURES, "historical_exact_quote_release_proven": False,
            "first_training_year": 2007, "evaluation_years": YEARS, "threshold": baseline.THRESHOLD, "stake": baseline.STAKE,
            "fit": "One LightGBM per evaluation year. Init score log(10am market q), supervised only by the official winner. "
                   "Inference adds the native raw score to log(q) and applies softmax over the complete race field.",
            "parameters": {**E.MARKET_PARAMS, "seed": 1}, "rounds": E.MARKET_ROUNDS,
            "folds": {str(year): [2007, year - 1] for year in YEARS}, "tuning": False,
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for key in ("code", "objective_code", "metrics_code", "market_registration", "current_report"):
        E.verified(reg[key])
    return reg


def prepare(reg):
    previous = C.sealed(C.read(E.verified(reg["baseline_inputs"])), "inputs_sha")
    market = E.registration()
    known = reg["features"][:-1]
    columns = META + ["q", "won", "field_size", "jrdb197_k_kijun_odds", *[c for c in known if c != "jrdb197_k_kijun_odds"]]
    assert len(known) == 88 and len(set(known)) == 88 and set(known) <= set(market["numeric"])
    cohorts = [pd.read_parquet(E.verified(market["data"][key]), columns=columns) for key in ("training", "evaluation")]
    fixed = pd.read_parquet(E.verified(reg["current_probabilities_and_payouts"]), columns=META + ["won", "field_size"])
    later = pd.concat(cohorts, ignore_index=True)
    pd.testing.assert_frame_equal(later[fixed.columns], fixed, check_exact=True)
    assert len(later) == 525967 and later.race_id.nunique() == 37605
    early = pd.read_parquet(E.verified(previous["bootstrap_training"]), columns=columns)
    assert early.race_id.nunique() == 6764 and early.race_date.max() < later.race_date.min()
    rows = pd.concat([early, later], ignore_index=True)
    scope = O.group_profile(rows)
    assert rows.race_date.str[:4].eq(rows.year.astype(str)).all()
    inverse = rows.odds.rdiv(1)
    market_prob = inverse.div(inverse.groupby(rows.race_id, sort=False).transform("sum"))
    np.testing.assert_allclose(rows.q, market_prob, rtol=0, atol=1e-12)
    ratio_key = "jrdb197_k_log_odds_over_kijun"
    valid = rows.jrdb197_k_kijun_odds.gt(0)
    ratio = np.log(rows.odds.loc[valid] / rows.jrdb197_k_kijun_odds.loc[valid])
    np.testing.assert_allclose(rows.loc[valid, ratio_key], ratio, rtol=0, atol=1e-12)
    assert rows.loc[~valid, ratio_key].isna().all()
    assert np.isfinite(market_prob).all() and market_prob.gt(0).all()
    assert not np.isinf(rows[known].to_numpy(dtype=float)).any()
    predictors, labels = OUT / "morning-features.parquet", OUT / "official-win-labels.parquet"
    rows[META + known].assign(market=market_prob, log_market_probability=np.log(market_prob)).to_parquet(predictors, index=False)
    rows[META].assign(won=rows.won).to_parquet(labels, index=False)
    C.write(INPUTS, C.seal({"registration_sha": reg["registration_sha"], "features": E.as_ref(predictors),
                            "labels": E.as_ref(labels), "field_scope": scope,
                            "races_by_year": {str(y): int(n) for y, n in rows.groupby("year").race_id.nunique().items()}},
                           "inputs_sha"), immutable=True)


def fit(year):
    reg = load_registration()
    prepared = C.sealed(C.read(INPUTS), "inputs_sha")
    assert prepared["registration_sha"] == reg["registration_sha"]
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        return
    start = monotonic()
    hist = [("year", "<", year)]
    feature_file = E.verified(prepared["features"])
    train = pd.read_parquet(feature_file, filters=hist)
    labels = pd.read_parquet(E.verified(prepared["labels"]), filters=hist)
    held = pd.read_parquet(feature_file, filters=[("year", "==", year)])
    assert train[META].equals(labels[META]) and train.race_date.max() < held.race_date.min()
    assert train.year.min() == 2007 and train.year.max() == year - 1
    assert set(train.race_id).isdisjoint(held.race_id) and held.year.eq(year).all()
    sizes = O.sizes_from_ids(train.race_id.to_numpy())
    official = labels.won.to_numpy(float)
    objective = O.conditional_objective(sizes, official)
    initial = train.log_market_probability.to_numpy(float)
    first_callback_verified = False

    def objective_with_offset_check(score, dataset):
        nonlocal first_callback_verified
        if not first_callback_verified:
            np.testing.assert_array_equal(score, initial)
            first_callback_verified = True
        return objective(score, dataset)

    columns = reg["features"]
    dataset = lgb.Dataset(train[columns], label=official, init_score=initial)
    print(f"single model {year}: training on {len(sizes):,} preceding races", flush=True)
    model = lgb.train({**reg["parameters"], "objective": objective_with_offset_check}, dataset,
                      num_boost_round=reg["rounds"])
    assert model.current_iteration() == reg["rounds"] and first_callback_verified
    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{year}-") as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        path, forecast = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(path))
        raw = model.predict(held[columns], raw_score=True, num_threads=1)
        saved = lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(saved.predict(held[columns], raw_score=True, num_threads=1), raw)
        held_sizes = O.sizes_from_ids(held.race_id.to_numpy())
        p = O.probabilities(held.log_market_probability.to_numpy(float) + raw, held_sizes)
        held[META + ["market"]].assign(single_jrdb=p, single_raw_market_adjustment=raw).to_parquet(forecast, index=False)
        refs = {key: {"path": str(folder / src.name), "sha256": E.sha(src)}
                for key, src in (("model", path), ("forecast", forecast))}
        body = {"registration_sha": reg["registration_sha"], "inputs_sha": prepared["inputs_sha"], "year": year,
                "train_first": train.race_date.min(), "train_last": train.race_date.max(), "train_races": len(sizes),
                "test_first": held.race_date.min(), "test_last": held.race_date.max(), "test_races": len(held_sizes),
                "offset_in_first_training_callback": first_callback_verified, "native_replay_equal": True,
                "seconds": monotonic() - start, **refs}
        C.write(stage / "fit.json", C.seal(body, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"single model {year}: completed in {monotonic() - start:.1f}s", flush=True)


def summarize(rows):
    won = rows.won.to_numpy(bool)
    values = {}
    for method in METHODS:
        p = M.validate_probs(rows[method], where=method)
        mass = rows[method].groupby(rows.race_id, sort=False).transform("sum")
        nll, excluded = M.winner_nll((p / mass.to_numpy())[won])
        assert not excluded and np.isfinite(nll)
        chosen = rows[method].mul(rows.odds).gt(baseline.THRESHOLD)
        tickets = rows.loc[chosen]
        spend = len(tickets) * baseline.STAKE
        gross = int(tickets.actual_return_yen.sum())
        values[method] = {"nll": nll, "logloss": M.log_loss_label(p, won), "brier": M.brier_label(p, won),
                          "ece": M.ece_equal_mass(p, won)["ece"], "points": len(tickets), "stake_yen": spend,
                          "return_yen": gross, "profit_yen": gross - spend, "roi": gross / spend if spend else None}
    return {"races": rows.race_id.nunique(), "starters": len(rows), "methods": values}


def evaluate(reg):
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    previous = C.sealed(C.read(E.verified(reg["current_report"])), "report_sha")
    fixed = pd.read_parquet(E.verified(reg["current_probabilities_and_payouts"]))
    frames, fits = [], {}
    for year in YEARS:
        receipt = OUT / "fits" / str(year) / "fit.json"
        fold = C.sealed(C.read(receipt), "fit_sha")
        assert fold["year"] == year and fold["registration_sha"] == reg["registration_sha"] and fold["inputs_sha"] == inputs["inputs_sha"]
        assert fold["train_last"][:4] == str(year - 1) and fold["train_last"] < fold["test_first"]
        assert fold["offset_in_first_training_callback"] and fold["native_replay_equal"]
        E.verified(fold["model"])
        forecasts = pd.read_parquet(E.verified(fold["forecast"]))
        origin = fixed.loc[fixed.year.eq(year)].reset_index(drop=True)
        pd.testing.assert_frame_equal(origin[META], forecasts[META], check_dtype=False, check_exact=True)
        forecasts = forecasts.drop(columns=META)
        frames.append(origin.join(forecasts).assign(current=origin.p_win_10am))
        fits[str(year)] = E.as_ref(receipt)
    rows = pd.concat(frames, ignore_index=True)
    pd.testing.assert_frame_equal(rows[list(fixed)], fixed, check_exact=True)
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967
    np.testing.assert_array_equal(rows.actual_return_yen, np.where(rows.won, rows.win_payoff_yen, 0))
    assert rows.current.mul(rows.odds).gt(baseline.THRESHOLD).equals(rows.selected_10am)
    for method in ("market", "single_jrdb"):
        np.testing.assert_allclose(rows.groupby("race_id")[method].sum(), 1, rtol=0, atol=1e-12)

    pooled = summarize(rows)
    recent = summarize(rows.loc[rows.year.ge(2024)])
    years = {str(y): summarize(group) for y, group in rows.groupby("year")}
    for key, result in [("pooled", pooled), *years.items()]:
        stored = previous["results"][key]
        for new, old in (("points", "bets"), ("return_yen", "official_return_yen"), ("profit_yen", "profit_yen"), ("roi", "roi")):
            assert result["methods"]["current"][new] == stored[old]
    for method in METHODS:
        for key in ("points", "stake_yen", "return_yen", "profit_yen"):
            assert pooled["methods"][method][key] == sum(year["methods"][method][key] for year in years.values())
    output = OUT / "paired-predictions-and-tickets.parquet"
    keep = META + ["won", "actual_return_yen", *METHODS, "single_raw_market_adjustment"]
    rows[keep].assign(**{f"buy_{key}": rows[key].mul(rows.odds).gt(baseline.THRESHOLD) for key in METHODS}).to_parquet(output, index=False)
    record = {"state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS), "fits": fits,
              "forecast_file": E.as_ref(output), "pool": pooled, "recent": recent, "yearly": years,
              "market_max_purchase_score": float(rows.market.mul(rows.odds).max()),
              "period": [rows.race_date.min(), rows.race_date.max()]}
    print(C.write(REPORT, C.seal(record, "report_sha"), immutable=True), flush=True)


def main():
    reg = load_registration()
    if not INPUTS.exists():
        prepare(reg)
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    (OUT / "fits").mkdir(exist_ok=True, mode=0o700)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, YEARS))
    evaluate(reg)


if __name__ == "__main__":
    main()
