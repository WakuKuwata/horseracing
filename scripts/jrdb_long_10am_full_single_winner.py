"""Expanded-input single model and crossed popularity-band replays."""

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_long_10am_simple_winner as prior


C, E, O, M = prior.C, prior.E, prior.O, prior.M
OUT = prior.baseline.ART / "sk-10am-long-full-single-winner-20261127"
REG, INPUTS, REPORT = (OUT / f"{name}.json" for name in ("registration", "inputs", "report"))
META, YEARS = prior.META, prior.YEARS
ANCHOR, SMALL, FULL = "current", "single_jrdb", "full_single"
METHODS = (ANCHOR, SMALL, FULL, "full_band_mass", "full_within_band", "small_band_mass", "small_within_band")


def registration():
    if not REG.exists():
        source = E.registration()
        smaller = prior.load_registration()
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "code": E.as_ref(__file__), "market_registration": E.as_ref(E.REGISTRATION),
            "small_report": E.as_ref(prior.REPORT), "small_registration": E.as_ref(prior.REG),
            "metrics_code": E.as_ref(M.__file__), "objective_code": E.as_ref(O.__file__),
            "encoding_code": E.as_ref(design_matrix.__code__.co_filename),
            "numeric": [*source["numeric"], "log_market_probability"], "categorical": source["categorical"],
            "fit": "Identical goal, year range and settings as the earlier 89-column model; expanded to all 234 incumbent S+K winner inputs plus the existing market log probability.",
            "settings": {key: smaller[key] for key in ("parameters", "rounds", "folds", "threshold", "stake", "metric_contract")},
            "popularity_bands": [[1, 3], [4, 9], [10, 18]],
            "crossed_probability": "Within each race, swap just band distribution or within-band conditional shares from either single model; retain current race total probability for both diagnostic arms.",
            "leaderboard_is_retrospective": True, "original_exact_historical_feature_release_proven": False,
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for key in ("code", "market_registration", "small_report", "small_registration", "metrics_code", "objective_code", "encoding_code"):
        E.verified(reg[key])
    return reg


def prepare(reg):
    old = prior.load_registration()
    source = E.registration()
    stored = C.sealed(C.read(E.verified(old["baseline_inputs"])), "inputs_sha")
    full = [c for c in reg["numeric"] if c != "log_market_probability"] + reg["categorical"]
    assert len(full) == len(set(full)) == 234 and full == source["numeric"] + source["categorical"]
    assert not set(full) & {"won", "close", "win_payoff_yen", "finish_order", "result_status", "actual_return_yen", "p_win_10am"}
    fields = list(dict.fromkeys([*META, *full, "won", "field_size", "q"]))
    bootstrap_file = E.verified(stored["bootstrap_training"])
    sources = [bootstrap_file, *(E.verified(source["data"][k]) for k in ("training", "evaluation"))]
    frame = pd.concat([pd.read_parquet(path, columns=fields) for path in sources], ignore_index=True)
    old_inputs = C.sealed(C.read(prior.INPUTS), "inputs_sha")
    known = pd.read_parquet(E.verified(old_inputs["features"]), columns=META + ["market", "log_market_probability"])
    labels = pd.read_parquet(E.verified(old_inputs["labels"]))
    pd.testing.assert_frame_equal(frame[META], known[META], check_exact=True, check_dtype=False)
    pd.testing.assert_frame_equal(frame[META + ["won"]], labels, check_exact=True, check_dtype=False)
    np.testing.assert_allclose(frame.q, known.market, rtol=0, atol=1e-12)
    assert O.group_profile(frame) == old_inputs["field_scope"]
    features = OUT / "morning-features.parquet"
    frame.assign(log_market_probability=known.log_market_probability).drop(columns="won").to_parquet(features, index=False)
    C.write(INPUTS, C.seal({"registration_sha": reg["registration_sha"], "features": E.as_ref(features),
                            "labels": old_inputs["labels"], "field_scope": old_inputs["field_scope"]}, "inputs_sha"), immutable=True)


def fit(year):
    reg = registration()
    inputs = C.sealed(C.read(INPUTS), "inputs_sha")
    assert reg["registration_sha"] == inputs["registration_sha"]
    folder = OUT / "fits" / str(year)
    if (folder / "fit.json").exists():
        return
    start = monotonic()
    feature_path = E.verified(inputs["features"])
    training_filter = [("year", "<", year)]
    train = pd.read_parquet(feature_path, filters=training_filter)
    labels = pd.read_parquet(E.verified(inputs["labels"]), filters=training_filter)
    held = pd.read_parquet(feature_path, filters=[("year", "==", year)])
    pd.testing.assert_frame_equal(train[META], labels[META], check_exact=True, check_dtype=False)
    assert train.race_date.max() < held.race_date.min() and held.year.eq(year).all()
    assert [train.year.min(), train.year.max()] == reg["settings"]["folds"][str(year)]
    assert set(train.race_id).isdisjoint(held.race_id)
    sizes = O.sizes_from_ids(train.race_id.to_numpy())
    y = labels.won.to_numpy(float)
    offset = train.log_market_probability.to_numpy(float)
    objective = O.conditional_objective(sizes, y)
    checked = False

    def offset_objective(scores, dataset):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(scores, offset)
            checked = True
        return objective(scores, dataset)

    numeric, categorical = reg["numeric"], reg["categorical"]
    maps, observed = category_maps(train, categorical)
    schema = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": observed}
    schema_file = C.write(folder.parent / f"{year}-encoding.json", C.seal(schema, "schema_sha"), immutable=True)
    xs, xt = design_matrix(train, schema), design_matrix(held, schema)
    data = lgb.Dataset(xs, label=y, init_score=offset, feature_name=numeric + categorical,
                       categorical_feature=list(range(len(numeric), len(numeric) + len(categorical))))
    print(f"full-feature single model {year}: {len(sizes):,} past races", flush=True)
    rounds = reg["settings"]["rounds"]
    model = lgb.train({**reg["settings"]["parameters"], "objective": offset_objective}, data, num_boost_round=rounds)
    assert model.current_iteration() == rounds and checked
    with TemporaryDirectory(dir=folder.parent, prefix=f"fit-{year}-") as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        path, forecast = stage / "model.txt", stage / "forecast.parquet"
        model.save_model(str(path))
        value = model.predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(lgb.Booster(model_file=str(path)).predict(xt, raw_score=True, num_threads=1), value)
        p = O.probabilities(held.log_market_probability.to_numpy(float) + value, O.sizes_from_ids(held.race_id.to_numpy()))
        held[META].assign(full_single=p, full_raw_market_adjustment=value).to_parquet(forecast, index=False)
        members = {k: {"path": str(folder / f.name), "sha256": E.sha(f)} for k, f in (("model", path), ("forecast", forecast))}
        body = {"registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"], "year": year,
                "train_first": train.race_date.min(), "train_last": train.race_date.max(), "test_first": held.race_date.min(),
                "train_races": len(sizes), "encoding": E.as_ref(schema_file), "offset_verified": checked,
                "native_replay_equal": True, "seconds": monotonic() - start, **members}
        C.write(stage / "fit.json", C.seal(body, "fit_sha"), immutable=True)
        stage.rename(folder)
    print(f"full-feature single model {year}: done in {monotonic() - start:.1f}s", flush=True)


def crossings(rows):
    rank = rows.odds.groupby(rows.race_id, sort=False).rank(method="min")
    rows["band"] = pd.cut(rank, [0, 3, 9, 18], labels=["1–3", "4–9", "10+"])
    assert rows.band.notna().all()
    group = [rows.race_id, rows.band]
    race_mass = rows[ANCHOR].groupby(rows.race_id, sort=False).transform("sum")
    base_band = rows[ANCHOR].groupby(group, sort=False, observed=True).transform("sum")
    for prefix, method in (("full", FULL), ("small", SMALL)):
        single_band = rows[method].groupby(group, sort=False, observed=True).transform("sum")
        rows[f"{prefix}_band_mass"] = (rows[ANCHOR] / base_band) * single_band * race_mass
        rows[f"{prefix}_within_band"] = (rows[method] / single_band) * base_band
        np.testing.assert_allclose(rows[f"{prefix}_band_mass"].groupby(group, observed=True).transform("sum"), single_band * race_mass, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rows[f"{prefix}_within_band"].groupby(group, observed=True).transform("sum"), base_band, rtol=0, atol=1e-12)
        for item in (f"{prefix}_band_mass", f"{prefix}_within_band"):
            np.testing.assert_allclose(rows[item].groupby(rows.race_id, sort=False).transform("sum"), race_mass, rtol=0, atol=1e-12)
    return rows


def summarize(rows, settings):
    won = rows.won.to_numpy(bool)
    values = {}
    for method in METHODS:
        p = M.validate_probs(rows[method], where=method)
        mass = rows[method].groupby(rows.race_id, sort=False).transform("sum")
        nll, excluded = M.winner_nll((p / mass.to_numpy())[won])
        assert not excluded and np.isfinite(nll)
        mask = rows[method].mul(rows.odds).gt(settings["threshold"])
        n = int(mask.sum())
        spend = n * settings["stake"]
        gross = int(rows.loc[mask, "actual_return_yen"].sum())
        values[method] = {"nll": nll, "logloss": M.log_loss_label(p, won), "brier": M.brier_label(p, won),
                          "ece": M.ece_equal_mass(p, won)["ece"], "points": n, "stake_yen": spend,
                          "return_yen": gross, "profit_yen": gross - spend, "roi": gross / spend if spend else None}
    return {"races": rows.race_id.nunique(), "methods": values}


def evaluate(reg):
    proof = C.sealed(C.read(INPUTS), "inputs_sha")
    original = C.sealed(C.read(E.verified(reg["small_report"])), "report_sha")
    fixed = pd.read_parquet(E.verified(original["forecast_file"]))
    pieces, receipts = [], {}
    for year in YEARS:
        pin = OUT / "fits" / str(year) / "fit.json"
        fit = C.sealed(C.read(pin), "fit_sha")
        assert fit["year"] == year and fit["registration_sha"] == reg["registration_sha"] and fit["inputs_sha"] == proof["inputs_sha"]
        assert fit["train_last"][:4] == str(year - 1) and fit["train_last"] < fit["test_first"]
        assert fit["offset_verified"] and fit["native_replay_equal"]
        for key in ("model", "encoding"):
            E.verified(fit[key])
        held = pd.read_parquet(E.verified(fit["forecast"]))
        anchor = fixed.loc[fixed.year.eq(year)].reset_index(drop=True)
        pd.testing.assert_frame_equal(anchor[META], held[META], check_dtype=False, check_exact=True)
        pieces.append(anchor.join(held.drop(columns=META)))
        receipts[str(year)] = E.as_ref(pin)
    rows = crossings(pd.concat(pieces, ignore_index=True))
    pd.testing.assert_frame_equal(rows[fixed.columns], fixed, check_exact=True)
    assert len(rows) == 525967 and rows.race_id.nunique() == 37605
    combined = {"pool": rows, "recent": rows.loc[rows.year.ge(2024)]}
    results = {key: summarize(value, reg["settings"]) for key, value in combined.items()}
    results["yearly"] = {str(y): summarize(v, reg["settings"]) for y, v in rows.groupby("year")}
    checks = [(results[k], original[k]) for k in combined]
    checks += [(results["yearly"][str(y)], original["yearly"][str(y)]) for y in YEARS]
    for candidate, existing in checks:
        for method in (ANCHOR, SMALL):
            assert candidate["methods"][method] == existing["methods"][method]
        for prefix, name in (("small", SMALL), ("full", FULL)):
            measure = candidate["methods"]
            np.testing.assert_allclose(measure[f"{prefix}_band_mass"]["nll"] + measure[f"{prefix}_within_band"]["nll"],
                                       measure[ANCHOR]["nll"] + measure[name]["nll"], rtol=0, atol=1e-12)
    out = OUT / "paired-predictions-and-tickets.parquet"
    rows.assign(**{f"buy_{name}": rows[name].mul(rows.odds).gt(reg["settings"]["threshold"]) for name in METHODS}).to_parquet(out, index=False)
    C.write(REPORT, C.seal({"state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
                           "fits": receipts, "forecasts": E.as_ref(out), **results}, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    reg = registration()
    if not INPUTS.exists():
        prepare(reg)
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    (OUT / "fits").mkdir(mode=0o700, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, YEARS))
    evaluate(reg)


if __name__ == "__main__":
    main()
