"""Measure the increment from forecast-relative body weight on past-only folds."""

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_full_single_purchase_replay as replay
from scripts import jrdb_long_10am_midband_winner_replay as comparison
from scripts import jrdb_long_10am_relative_top3 as prior
from scripts import jrdb_long_10am_settlement as settlement


C, E, O = settlement.C, settlement.E, settlement.O
OUT = settlement.ART / "sk-10am-expected-weight-20261127"
REG, INPUTS, REPORT = (OUT / f"{k}.json" for k in ("registration", "inputs", "report"))
META, KEYS = prior.META, list(E.C.KEYS)
CURRENT, RAW, SURPRISE = "current", "raw_weight", "weight_surprise"
METHODS = (CURRENT, RAW, SURPRISE)
REGRESSION_YEARS = tuple(range(2008, 2027))
TEST_YEARS = tuple(range(2010, 2027))
HISTORY_FIELDS = ("horse_id", "race_date", "weight")
WEIGHT_PREDICTORS = ("age", "sex_code", "season_sin", "season_cos", "days_since_weight",
                     "previous_weight", "median_last3_weight", "count_weight_starts")
WEIGHT_WIN_FEATURES = {RAW: ("weight", "weight_minus_previous"), SURPRISE: ("weight", "weight_minus_expected")}
COMMON_PARAMETERS = {"learning_rate": .05, "metric": "None", "num_threads": 1, "deterministic": True,
                     "force_row_wise": True, "seed": 1, "verbosity": -1}


def registration():
    if not REG.exists():
        refs = {"code": __file__, "settlement": settlement.REPORT, "native_history": E.C.BASE_ROWS,
                "previous_replay": prior.REPORT, "objective": O.__file__, "replay_metrics": replay.__file__}
        C.write(REG, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "created_at": datetime.now(UTC).isoformat(),
            "references": {k: E.as_ref(p) for k, p in refs.items()},
            "evaluation_years": list(TEST_YEARS), "expected_forecast_years": list(REGRESSION_YEARS),
            "expected_inputs": list(WEIGHT_PREDICTORS), "winner_inputs": {k: list(v) for k, v in WEIGHT_WIN_FEATURES.items()},
            "expected_params": {**COMMON_PARAMETERS, "objective": "regression", "num_leaves": 31, "min_data_in_leaf": 120},
            "winner_params": {**COMMON_PARAMETERS, "num_leaves": 7, "max_depth": 3,
                              "min_data_in_leaf": 350, "lambda_l2": 25.0},
            "rounds": {"expected": 90, "winner": 60},
            "history": "Native JRDB/JRA weight readings 300–700 kg from dates strictly before the subject race, last and last-three median.",
            "expected": "Predict this day's measurement from age, sex, month, rest and prior weights. Year-forward predictions only.",
            "winner": "Fit two same-capacity race winner logit increments on identical preceding races and a uniform log(10am market probability) offset. "
                      "This provides aligned 2008–2009 warmup without pre-2010 incumbent scores. Both use measured kg, and differ in the second weight feature. "
                      "Apply each raw increment to the incumbent logits at evaluation and preserve the incumbent raw probability total.",
            "payoff_threshold": 1.20, "stake_yen": 100,
            "bootstrap": {"samples": 5000, "seed": 179, "interval": .95},
            "historical": "Timing proxy combining historical measured weights with frozen 10am prices; measured race weight is a post-weighing input.",
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for ref in reg["references"].values():
        E.verified(ref)
    return reg


def chronological_history(target, readings):
    source = readings.loc[readings.weight.between(300, 700), list(HISTORY_FIELDS)].copy()
    assert not source.duplicated(["horse_id", "race_date"]).any()
    source["measure_day"] = pd.to_datetime(source.race_date)
    source = source.sort_values(["horse_id", "measure_day"], kind="stable")
    groups = source.groupby("horse_id", sort=False)
    source["median_last3_weight"] = groups.weight.rolling(3, min_periods=1).median().droplevel(0)
    source["count_weight_starts"] = groups.cumcount().add(1)
    source = source.rename(columns={"weight": "previous_weight"})
    fields = ["horse_id", "measure_day", "previous_weight", "median_last3_weight", "count_weight_starts"]
    dated = target[["horse_id", "race_date"]].copy()
    dated["measure_day"] = pd.to_datetime(dated.race_date)
    dated["_source_day"] = dated.measure_day
    dated["_order"] = np.arange(len(dated))
    source["prior_day"] = source.measure_day
    history = pd.merge_asof(dated.sort_values("measure_day", kind="stable"),
                            source[fields + ["prior_day"]].sort_values("measure_day", kind="stable"),
                            on="measure_day", by="horse_id", allow_exact_matches=False).sort_values("_order")
    date = history.prior_day
    assert (date.isna() | date.lt(history._source_day)).all()
    history["days_since_weight"] = history._source_day.sub(date).dt.days
    history["count_weight_starts"] = history.count_weight_starts.fillna(0)
    month = pd.to_datetime(target.race_date).dt.month
    angle = (month - 1) * (2 * np.pi / 12)
    history.index = target.index
    return target.assign(
        sex_code=target.sex.map({"牝": 0, "牡": 1, "セ": 2}), season_sin=np.sin(angle), season_cos=np.cos(angle),
        **{k: history[k] for k in ("days_since_weight", "previous_weight", "median_last3_weight", "count_weight_starts")},
        weight_history_last_date=history.prior_day.dt.strftime("%Y-%m-%d"),
    )


def prepare(reg):
    current = C.sealed(C.read(E.verified(reg["references"]["previous_replay"])), "report_sha")
    long = C.sealed(C.read(E.verified(reg["references"]["settlement"])), "report_sha")
    long_inputs = C.sealed(C.read(E.verified(long["inputs"])), "inputs_sha")
    native = pd.read_parquet(E.verified(reg["references"]["native_history"]),
                             columns=KEYS + ["race_date", "year", "age", "sex", "weight"])
    assert not native.duplicated(KEYS).any()
    weight = chronological_history(native, native)
    weight_inputs = OUT / "weight-history-features.parquet"
    weight.to_parquet(weight_inputs, index=False)

    fixed = pd.read_parquet(E.verified(current["predictions"]), columns=META + [
        CURRENT, "won", "actual_return_yen", "payout_forecast", "threshold", "buy_live_current", "buy_display_current",
    ])
    long_rows = pd.read_parquet(E.verified(long["paired_predictions"]), columns=META + ["won", "p_win_10am", "actual_return_yen"])
    pd.testing.assert_frame_equal(fixed[META + ["won", "actual_return_yen"]], long_rows[META + ["won", "actual_return_yen"]],
                                  check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(fixed[CURRENT], long_rows.p_win_10am)
    warmup = pd.read_parquet(E.verified(long_inputs["bootstrap_training"]), columns=META + ["won"])
    all_runners = pd.concat([warmup, fixed], ignore_index=True)
    weight_key = weight[KEYS + ["race_date", "weight", "previous_weight"]]
    all_runners = all_runners.merge(weight_key, on=KEYS + ["race_date"], validate="one_to_one", sort=False)
    assert len(all_runners) == len(warmup) + len(fixed)
    assert all_runners.weight.between(300, 700).all()
    assert all_runners.loc[all_runners.year.ge(2010), "race_id"].nunique() == 37605 and len(fixed) == 525967
    runners_path = OUT / "cohort.parquet"
    all_runners.to_parquet(runners_path, index=False)
    C.write(INPUTS, C.seal({
        "registration_sha": reg["registration_sha"], "weight_inputs": E.as_ref(weight_inputs), "cohort": E.as_ref(runners_path),
        "historical_races": 37605, "paired_rows": len(fixed), "warmup_races": int(warmup.race_id.nunique()),
    }, "inputs_sha"), immutable=True)


def expected_matrix(frame):
    return frame[list(WEIGHT_PREDICTORS)].to_numpy(float)


def expected_years(reg, inputs):
    data = pd.read_parquet(E.verified(inputs["weight_inputs"]))
    output, receipts = [], {}
    for year in REGRESSION_YEARS:
        folder = OUT / "expected-fits" / str(year)
        path = folder / "fit.json"
        if not path.exists():
            train = data.loc[data.year.lt(year) & data.weight.between(300, 700)]
            held = data.loc[data.year.eq(year)]
            assert train.race_date.max() < held.race_date.min() and train.year.max() == year - 1
            matrix = lgb.Dataset(expected_matrix(train), label=train.weight.to_numpy(float), feature_name=list(WEIGHT_PREDICTORS))
            model = lgb.train(reg["expected_params"], matrix, num_boost_round=reg["rounds"]["expected"])
            with TemporaryDirectory(dir=folder.parent, prefix=f"expected-{year}-") as tmp:
                stage = Path(tmp) / "complete"
                stage.mkdir()
                model_path, forecasts = stage / "model.txt", stage / "forecast.parquet"
                model.save_model(str(model_path))
                x = expected_matrix(held)
                expected = model.predict(x, num_threads=1)
                np.testing.assert_array_equal(expected, lgb.Booster(model_file=str(model_path)).predict(x, num_threads=1))
                assert np.isfinite(expected).all() and (expected > 0).all()
                held[KEYS + ["race_date"]].assign(expected_weight=expected).to_parquet(forecasts, index=False)
                record = {"year": year, "train_last": train.race_date.max(), "test_first": held.race_date.min(),
                          "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
                          "train_rows": len(train), "forecast_rows": len(held),
                          "files": {f.name: {"path": str(folder / f.name), "sha256": E.sha(f)} for f in (model_path, forecasts)}}
                C.write(stage / "fit.json", C.seal(record, "fit_sha"), immutable=True)
                stage.rename(folder)
            print(f"Expected weight {year}: {len(train):,} prior measurements", flush=True)
        fitted = C.sealed(C.read(path), "fit_sha")
        assert fitted["year"] == year and fitted["train_last"][:4] == str(year - 1) and fitted["train_last"] < fitted["test_first"]
        assert fitted["registration_sha"] == reg["registration_sha"] and fitted["inputs_sha"] == inputs["inputs_sha"]
        resolved = {name: E.verified(ref) for name, ref in fitted["files"].items()}
        output.append(pd.read_parquet(resolved["forecast.parquet"]))
        receipts[str(year)] = E.as_ref(path)
    return pd.concat(output, ignore_index=True), receipts


def apply_winner(frame, model, method):
    init = frame[CURRENT].to_numpy(float)
    assert np.isfinite(init).all() and (init > 0).all()
    sizes = O.sizes_from_ids(frame.race_id)
    raw = model.predict(frame[list(WEIGHT_WIN_FEATURES[method])].to_numpy(float), raw_score=True, num_threads=1)
    p = O.probabilities(np.log(init) + raw, sizes)
    group_mass = frame[CURRENT].groupby(frame.race_id, sort=False).transform("sum")
    values = pd.Series(p * group_mass, index=frame.index)
    bad = frame.loc[~values.between(0, 1), "race_id"].unique()
    result = values.where(~frame.race_id.isin(bad), frame[CURRENT])
    np.testing.assert_allclose(result.groupby(frame.race_id, sort=False).sum(),
                               frame[CURRENT].groupby(frame.race_id, sort=False).sum(), rtol=0, atol=1e-12)
    return result, len(bad)


def winner_years(reg, inputs, data):
    replayed, receipts = [], {}
    for year in TEST_YEARS:
        train = data.loc[data.year.lt(year)]
        current = data.loc[data.year.eq(year)].copy()
        assert train.year.min() == 2008 and train.year.max() == year - 1 and train.race_date.max() < current.race_date.min()
        sizes = O.sizes_from_ids(train.race_id)
        target = train.won.to_numpy(float)
        inverse = train.odds.rdiv(1)
        initial = np.log(inverse.div(inverse.groupby(train.race_id, sort=False).transform("sum")).to_numpy(float))
        objective = O.conditional_objective(sizes, target)
        year_fits = {}
        for method, fields in reg["winner_inputs"].items():
            folder = OUT / "winner-fits" / str(year) / method
            path = folder / "fit.json"
            if not path.exists():
                checked = False

                def offset_objective(scores, dataset):
                    nonlocal checked
                    if not checked:
                        np.testing.assert_array_equal(scores, initial)
                        checked = True
                    return objective(scores, dataset)

                matrix = lgb.Dataset(train[fields].to_numpy(float), label=target, init_score=initial, feature_name=fields)
                model = lgb.train({**reg["winner_params"], "objective": offset_objective}, matrix, num_boost_round=reg["rounds"]["winner"])
                assert checked and model.current_iteration() == reg["rounds"]["winner"]
                with TemporaryDirectory(dir=folder.parent, prefix=f"winner-{method}-") as temp:
                    stage = Path(temp) / "complete"
                    stage.mkdir()
                    model_path = stage / "model.txt"
                    model.save_model(str(model_path))
                    cloned = lgb.Booster(model_file=str(model_path))
                    first_prediction, n = apply_winner(current, model, method)
                    second_prediction, _ = apply_winner(current, cloned, method)
                    np.testing.assert_array_equal(first_prediction, second_prediction)
                    record = {"year": year, "method": method, "train_last": train.race_date.max(),
                              "test_first": current.race_date.min(), "train_races": len(sizes), "train_rows": len(train),
                              "registration_sha": reg["registration_sha"], "inputs_sha": inputs["inputs_sha"],
                              "model": {"path": str(folder / model_path.name), "sha256": E.sha(model_path)}, "fallback_races": n}
                    C.write(stage / "fit.json", C.seal(record, "fit_sha"), immutable=True)
                    stage.rename(folder)
            receipt = C.sealed(C.read(path), "fit_sha")
            assert receipt["registration_sha"] == reg["registration_sha"] and receipt["inputs_sha"] == inputs["inputs_sha"]
            assert receipt["year"] == year and receipt["method"] == method and receipt["train_last"][:4] == str(year - 1)
            assert receipt["train_last"] < receipt["test_first"]
            model = lgb.Booster(model_file=str(E.verified(receipt["model"])))
            current[method], fallbacks = apply_winner(current, model, method)
            assert fallbacks == receipt["fallback_races"]
            year_fits[method] = E.as_ref(path)
        replayed.append(current)
        receipts[str(year)] = year_fits
        print(f"Winner {year}: two matched updates trained on {len(sizes):,} prior races", flush=True)
    return pd.concat(replayed, ignore_index=True), receipts


def measured_features(frame, expected):
    return frame.assign(expected_weight=expected, weight_minus_previous=frame.weight - frame.previous_weight,
                        weight_minus_expected=frame.weight - expected)


def assess(reg, data, expected_fits, winner_fits):
    prev = C.sealed(C.read(E.verified(reg["references"]["previous_replay"])), "report_sha")
    fixed = pd.read_parquet(E.verified(prev["predictions"]), columns=META + [CURRENT, "buy_live_current", "buy_display_current"])
    pd.testing.assert_frame_equal(data[fixed.columns], fixed, check_exact=True, check_dtype=False)
    for m in METHODS[1:]:
        data[f"buy_live_{m}"] = data[m].mul(data.payout_forecast).gt(data.threshold)
        data[f"buy_display_{m}"] = data[m].mul(data.odds).gt(reg["payoff_threshold"])

    scopes = {**{str(y): frame for y, frame in data.groupby("year")}, "recent": data.loc[data.year.ge(2024)], "pool": data}
    out = {}
    for name, rows in scopes.items():
        measures = {}
        for m in METHODS:
            values = {rule: replay.reproduce_stats(rows, m, rows[f"buy_{rule}_{m}"]) for rule in ("live", "display")}
            values["display"]["stake_yen"] = values["display"]["points"] * reg["stake_yen"]
            if m == CURRENT:
                assert all(values[rule] == prev["results"][name]["methods"][m][rule] for rule in ("live", "display"))
            measures[m] = values
        paired_weight = rows.loc[rows.previous_weight.notna()]
        result = {"races": int(rows.race_id.nunique()), "methods": measures, "weight_quality": {
            "rows": len(rows), "expected_mae": float(rows.weight_minus_expected.abs().mean()),
            "with_previous": len(paired_weight),
            "matched_expected_mae": float(paired_weight.weight_minus_expected.abs().mean()),
            "matched_previous_mae": float(paired_weight.weight_minus_previous.abs().mean()),
        }}
        if name in ("pool", "recent"):
            result["paired_day_comparisons"] = {
                f"{method}_vs_{reference}": comparison.daily_comparison(rows, method, reference, reg["bootstrap"])
                for method, reference in ((RAW, CURRENT), (SURPRISE, CURRENT), (SURPRISE, RAW))
            }
        out[name] = result
    path = OUT / "paired-predictions-and-tickets.parquet"
    data.to_parquet(path, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "inputs": E.as_ref(INPUTS),
        "predictions": E.as_ref(path), "expected_fits": expected_fits, "winner_fits": winner_fits,
        "purchase_rule": prev["purchase_rule"], "results": out,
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
    assert reg["registration_sha"] == inputs["registration_sha"]
    (OUT / "expected-fits").mkdir(exist_ok=True)
    for year in TEST_YEARS:
        (OUT / "winner-fits" / str(year)).mkdir(parents=True, exist_ok=True)
    forecasts, expected_fits = expected_years(reg, inputs)
    frame = pd.read_parquet(E.verified(inputs["cohort"]), filters=[("year", ">=", 2008)])
    joined = frame.merge(forecasts, on=KEYS + ["race_date"], validate="one_to_one", sort=False)
    assert len(joined) == len(frame) and joined[META].equals(frame[META])
    matched = measured_features(joined, joined.expected_weight)
    replayed, winner_fits = winner_years(reg, inputs, matched)
    assess(reg, replayed, expected_fits, winner_fits)


if __name__ == "__main__":
    main()
