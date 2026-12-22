"""Evaluate the locked clock-residual 204 recipe on the 2018–2020 benchmark."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_clock_residual_model as live_clock
from scripts import jrdb_older_204_benchmark as benchmark

C, E, O, BASE, W = benchmark.C, benchmark.E, benchmark.O, benchmark.BASE, benchmark.W
ART = C.ROOT / "artifacts"
OUT = ART / "sk-10am-older-clock204-20261126"
REG, REPORT = (OUT / f"{n}.json" for n in ("registration", "report"))
EXPERIMENT = ART / "sk-10am-clock-residual204-20261124"
ENGINE = runpy.run_path(str(EXPERIMENT / "experiment.py"))
YEARS, EARLIER, SEEDS = benchmark.YEARS, (2015, 2016, 2017), benchmark.SEEDS
ROLES = ("winner", "market", "old112")
WORKERS, PENALTY, EXPECTED_RIDGE, LOGIT_CAP = 4, .002, .002, .20


def register():
    old = benchmark.registration()
    reference = C.sealed(C.read(benchmark.REPORT), "report_sha")
    C.sealed(C.read(benchmark.OUT / "usage-audit.json"), "audit_sha")
    E.verified(reference["predictions"])
    original = ENGINE["registration"]()
    selected = E.read(EXPERIMENT / "selection-and-models.json")
    assert E.verified(selected["registration"]) == EXPERIMENT / "registration.json"
    assert selected["selected_scope"] == "all" and selected["penalty"] == PENALTY
    assert original["ridge_for_expected_clock"] == EXPECTED_RIDGE and original["s_k_logit_bound"] == LOGIT_CAP
    ENGINE["check_gradient"]()
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_NEW_FITS", "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(__file__), "benchmark": E.as_ref(benchmark.REPORT),
        "benchmark_registration": E.as_ref(benchmark.REG), "prior_usage": E.as_ref(benchmark.OUT / "usage-audit.json"),
        "earlier_folds": list(EARLIER), "evaluation_years": list(YEARS), "extra_204_heads": list(ROLES),
        "clock_experiment": E.as_ref(EXPERIMENT / "registration.json"),
        "clock_rule": E.as_ref(EXPERIMENT / "selection-and-models.json"),
        "clock_folds": {str(y): original["clock_folds"][str(y)] for y in range(2011, 2021)},
        "clock_expectation": {"start_oof_year": 2011, "ridge": EXPECTED_RIDGE, "use_only_oof_rows_before_forecast_year": True},
        "winner_correction": {"scope": "all", "preceding_oof_years": 3, "ridge": PENALTY, "logit_bound": LOGIT_CAP,
                              "fixed_recipe_selected_later_in_2022_23": True},
        "frozen_seed_numbers": list(SEEDS), "underlying_head_settings": old["heads"],
        "primary_exponent": 1.0, "later_exponent_sensitivity": old["fixed_later_production_calibration_sensitivity"],
        "selection_used_2018_2020_outcomes": False, "candidate_tuning_on_this_cohort": False,
        "evaluation_scope_primary": [90, 150], "purchase_threshold": benchmark.prior.D.THRESHOLD,
        "payout_basis": "single-win actual payout in sealed benchmark, 100 yen per point",
    }, "registration_sha"), immutable=True)


def registration():
    r = C.sealed(C.read(REG), "registration_sha")
    for k in ("code", "benchmark", "benchmark_registration", "clock_experiment", "clock_rule", "prior_usage"):
        E.verified(r[k])
    return r


def fit_dir(year, role, seed):
    return OUT / "oof-fits" / str(year) / role / f"{seed:02d}"


def fit_group(task):
    year, role = task
    r = registration()
    reg = benchmark.registration()
    missing = [s for s in SEEDS if not (fit_dir(year, role, s) / "fit.json").exists()]
    if not missing:
        return
    held = benchmark.market_rows(reg, year, training=False)
    source = r["underlying_head_settings"][role]
    start = None
    if role == "old112":
        numeric, categorical = (reg["old112_columns"][k] for k in ("numeric", "categorical"))
        columns = list(dict.fromkeys(E.FIELDS + ["race_ok", "complete_results"] + numeric + categorical))
        raw = pd.read_parquet(E.verified(reg["old112_data"]), columns=columns,
                              filters=[("race_date", "<", f"{year}-01-01")])
        train = benchmark.old_runner._eligible(raw)
        del raw
        target = train.won.to_numpy(float)
        objective = "binary"
    else:
        train = benchmark.market_rows(reg, year, training=True)
        mr = E.registration()
        numeric, categorical = mr["numeric"], mr["categorical"]
        sizes = O.sizes_from_ids(train.race_id.to_numpy())
        if role == "market":
            keys = E.C.KEYS
            close = pd.read_parquet(E.verified(reg["source"]["closing-labels"]), columns=keys + ["q_close"])
            aligned = train[keys].merge(close, on=keys, how="left", sort=False, validate="one_to_one")
            assert aligned[keys].equals(train[keys]) and aligned.q_close.notna().all()
            target = aligned.q_close.to_numpy(np.float32)
            start = np.log(train.q.to_numpy(float))
            train["lead_minutes"], held["lead_minutes"] = benchmark.lead(train), benchmark.lead(held)
            numeric = numeric + ["lead_minutes"]
            objective = E.market_objective(sizes, target)
        else:
            target = train.won.to_numpy(float)
            objective = O.conditional_objective(sizes, target)
    assert train.race_date.min()[:4] == str(source["first_year"])
    assert train.race_date.max()[:4] == str(year - 1) and set(train.race_id).isdisjoint(held.race_id)
    maps, seen = category_maps(train, categorical)
    schema = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": seen}
    x, xt = (design_matrix(rows, schema) for rows in (train, held))
    folder = fit_dir(year, role, 1).parent
    schema_file = C.write(folder / "schema.json", C.seal(schema, "schema_sha"), immutable=True)
    trace = {"registration_sha": r["registration_sha"], "train_first": train.race_date.min(),
             "train_last": train.race_date.max(), "training_races": train.race_id.nunique(),
             "training_rows": len(train), "year": year, "role": role, "schema": E.as_ref(schema_file),
             "rounds": source["rounds"], "closing_target_train_only": role == "market"}
    frame = held[E.FIELDS]
    del train, held
    for seed in missing:
        destination = fit_dir(year, role, seed)
        started = monotonic()
        W["emit"]("older_clock_oof_fit_started", year=year, role=role, seed=seed)
        dataset = lgb.Dataset(x, label=target, init_score=start, feature_name=numeric+categorical,
                              categorical_feature=list(range(len(numeric), len(numeric)+len(categorical))))
        model = lgb.train({**source["params"], "objective": objective, "seed": seed}, dataset,
                          num_boost_round=source["rounds"])
        assert model.current_iteration() == source["rounds"]
        with TemporaryDirectory(dir=folder, prefix=f"fit-{seed}-") as work:
            stage = Path(work) / "complete"
            stage.mkdir()
            native, predictions = stage / "model.txt", stage / "predictions.parquet"
            model.save_model(str(native))
            reloaded = lgb.Booster(model_file=str(native))
            forecast = reloaded.predict(xt, raw_score=role != "old112", num_threads=1)
            np.testing.assert_array_equal(forecast, model.predict(xt, raw_score=role != "old112", num_threads=1))
            frame.assign(score=forecast).to_parquet(predictions, index=False)
            artifacts = {k: {"path": str(destination / f.name), "sha256": E.sha(f)} for k,f in
                         (("model", native), ("predictions", predictions))}
            C.write(stage / "fit.json", C.seal({**trace, **artifacts, "seed": seed, "native_replay_equal": True,
                                               "seconds": monotonic()-started}, "fit_sha"), immutable=True)
            stage.rename(destination)
        W["emit"]("older_clock_oof_fit_finished", year=year, role=role, seed=seed, seconds=round(monotonic()-started,2))


def member(reg, year, role, seed, rows):
    path = fit_dir(year, role, seed) / "fit.json"
    fit = C.sealed(C.read(path), "fit_sha")
    assert fit["registration_sha"] == reg["registration_sha"] and fit["native_replay_equal"]
    assert (fit["year"], fit["role"], fit["seed"]) == (year, role, seed)
    assert fit["train_last"] < rows.race_date.min()
    E.verified(fit["model"])
    E.verified(fit["schema"])
    saved = pd.read_parquet(E.verified(fit["predictions"]))
    assert saved[E.FIELDS].equals(rows[E.FIELDS])
    return saved.score.to_numpy(float), E.as_ref(path)


def annual_clock_inputs(reg):
    clock_reg = ENGINE["clock_registration"]()
    gram, target, count = {}, {}, {}
    yield_rows = {}
    for year in range(2011, 2021):
        frame = ENGINE["metadata"](clock_reg, year, year)
        forecasts, ref = ENGINE["read_oof"](clock_reg, year, frame)
        assert ref == reg["clock_folds"][str(year)]
        clock = forecasts[ENGINE["FEATURE"]["clock"]].to_numpy(float)
        matrix = ENGINE["expected_clock_matrix"](frame)
        gram[year], target[year], count[year] = matrix.T @ matrix, matrix.T @ clock, len(frame)
        if year < EARLIER[0]:
            continue
        eligible = [int(s) for s in gram if s < year]
        entries = sum(count[s] for s in eligible)
        a = sum(gram[s] for s in eligible) / entries
        b = sum(target[s] for s in eligible) / entries
        beta = np.linalg.solve(a + EXPECTED_RIDGE * np.eye(a.shape[0]), b)
        residual = ENGINE["apply_expected_clock"](frame, clock, beta)
        yield_rows[year] = (frame.assign(clock=clock, residual_clock=residual),
                            {"years_used": eligible, "coefficients": beta.tolist(), "rows": entries,
                             "saved_oof": ref})
    return yield_rows


def build_inputs(reg):
    ref = C.sealed(C.read(E.verified(reg["benchmark"])), "report_sha")
    reference = pd.read_parquet(E.verified(ref["predictions"]))
    base_reg = benchmark.registration()
    timed = annual_clock_inputs(reg)
    models = {}
    fields = E.FIELDS + ["q"]
    all_rows = []
    for year, (frame, trace) in timed.items():
        assert frame.year.eq(year).all()
        if year in EARLIER:
            out = {role: [member(reg, year, role, seed, frame) for seed in SEEDS] for role in ROLES}
            models[str(year)] = {role: [pin for _, pin in fits] for role, fits in out.items()}
            groups = benchmark.combine(frame, *( [v for v, _ in out[role]] for role in ROLES ))
            p204 = groups.market_adjusted
            old = [v for v, _ in out["old112"]]
        else:
            groups = reference.loc[reference.year.eq(year)].reset_index(drop=True)
            assert groups[fields].equals(frame[fields])
            held = benchmark.market_rows(base_reg, year, training=False)
            old, refs = benchmark.members(base_reg, year, "old112", held)
            models[str(year)] = {"frozen_benchmark": reg["benchmark"], "old112_native_reuse": refs}
            p204 = groups.market_adjusted
            frame["gross"] = groups.gross
        c112 = (1-E.CONDITIONAL_WEIGHT)*np.mean(old, axis=0)
        raw = c112 + E.CONDITIONAL_WEIGHT*p204.to_numpy(float)
        np.testing.assert_array_equal(raw, groups.historical204)
        np.testing.assert_array_equal(BASE["calibrate"](frame, raw)[0], groups.production_calibration)
        all_rows.append(frame.assign(c112=c112, p204=p204, historical204=raw,
                                     production_calibration=groups.production_calibration))
    table = pd.concat(all_rows, ignore_index=True)
    return table, {str(y): info for y, (_, info) in timed.items()}, models


def learn_predict(reg, rows, expectations):
    predictions, fitted = [], {}
    for year in YEARS:
        train = rows.loc[rows.year.between(year - 3, year - 1)].reset_index(drop=True)
        held = rows.loc[rows.year.eq(year)].reset_index(drop=True)
        assert train.race_date.max() < held.race_date.min() and set(train.year) == set(range(year - 3, year))
        fit = ENGINE["fit_small"](train, train.residual_clock.to_numpy(float), PENALTY)
        parent = ENGINE["native_parent"](held, held.residual_clock.to_numpy(float), fit)
        live = live_clock.corrected_parent(held, held.p204.to_numpy(float), held.clock.to_numpy(float),
                                            {"expectation": np.asarray(expectations[str(year)]["coefficients"]),
                                             "scale": fit["scale"], "bound": LOGIT_CAP, "beta": np.asarray(fit["beta"])})
        np.testing.assert_allclose(parent, live, rtol=0, atol=1e-13)
        raw = held.c112.to_numpy(float) + E.CONDITIONAL_WEIGHT*parent
        cal = BASE["calibrate"](held, raw)[0]
        sizes = O.sizes_from_ids(held.race_id.to_numpy())
        starts = np.r_[0, sizes.cumsum()[:-1]]
        np.testing.assert_allclose(np.add.reduceat(raw, starts), np.add.reduceat(held.historical204.to_numpy(float), starts),
                                   atol=1e-12, rtol=0)
        predictions.append(held.assign(clock204=raw, clock_calibrated=cal, clock_parent=parent))
        fitted[str(year)] = fit
    return pd.concat(predictions, ignore_index=True), fitted


def summarize(rows):
    reports = {"races": rows.race_id.nunique(), "days": rows.race_date.nunique()}
    for key, base, candidate in (("primary_no_calibration", "historical204", "clock204"),
                                 ("later_calibration_sensitivity", "production_calibration", "clock_calibrated")):
        left, right = (rows[E.FIELDS].assign(p_raw=rows[c]) for c in (candidate, base))
        ticket = benchmark.prior.ticket_report(rows.assign(annual204=rows[base], clock=rows[candidate]), ("annual204", "clock"))
        reports[key] = {"quality": E.compare_pair(left, right), "tickets": ticket}
    return reports


def evaluate(reg):
    rows, expectations, inputs = build_inputs(reg)
    forecast, fitted = learn_predict(reg, rows, expectations)
    assert forecast.race_id.nunique()==6715 and forecast.gross.notna().all()
    early = forecast.loc[forecast.lead_minutes.between(90,150)]
    assert early.race_id.nunique()==1061
    path = OUT / "paired-predictions.parquet"
    forecast[E.FIELDS + ["year", "lead_minutes", "gross", "historical204", "clock204",
                        "production_calibration", "clock_calibrated", "p204", "clock_parent"]].to_parquet(path, index=False)
    model = C.write(OUT / "historical-models.json", C.seal({"registration": E.as_ref(REG), "expectations": expectations,
                                                         "clock_corrections": fitted, "oof_204_inputs": inputs},
                                                         "models_sha"), immutable=True)
    results = {scope: {str(k): summarize(panel) for k,panel in [("pooled", g), *g.groupby("year")]}
               for scope,g in (("90_to_150", early), ("all", forecast))}
    print(C.write(REPORT, C.seal({"status": "COMPLETED", "registration": E.as_ref(REG), "models": E.as_ref(model),
                                 "predictions": E.as_ref(path), "new_auxiliary_fits": 27,
                                 "clock_head_reuse_verified": True, "runtime_clock_math_matches": True,
                                 "baseline_bit_equal_to_benchmark": True, "results": results, "production_changes": 0},
                                 "report_sha"), immutable=True), flush=True)


def main():
    if not REG.exists():
        register()
    reg = registration()
    if not REPORT.exists():
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(fit_group, [(y, role) for y in EARLIER for role in ROLES]))
        evaluate(reg)


if __name__ == "__main__":
    main()
