"""Freeze a historical annual-204 replay benchmark on 2018–2020 JRDB 10am races."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_204_error_attribution as attribution
from scripts import jrdb_maternal_clock_features as payouts
from scripts import jrdb_pedigree_profile_retrain as prior
from scripts.jrdb_feature_probe182 import runner as old_runner

C, E, O, BASE, EARLY, W = prior.C, prior.E, prior.O, prior.BASE, prior.EARLY, prior.W
ART = C.ROOT / "artifacts"
OUT = ART / "sk-10am-older-204-benchmark-20261126"
REG, PREP, REPORT = (OUT / f"{s}.json" for s in ("registration", "cohort", "report"))
OLD = ART / "jrdb-feature-probe182/training/registration.json"
PROV = ART / "source-exclusive180/dataset-base/provenance.json"
PARENTS = ART / "sk-10am-blend209/registration.json"
YEARS = (2018, 2019, 2020)
SEEDS = (1, 2, 3)
EXPECTED = {2018: (2224, 360, 109), 2019: (2247, 349, 110), 2020: (2244, 352, 109)}
WORKERS = 4


def old_reference(year, seed):
    folder = E.T._saved_dir("jrdb-feature-probe182", "C112", year, seed)
    manifest = old_runner.sealed(old_runner.read(folder / "manifest.json"), "manifest_sha")
    spec = E.read(folder / "feature_spec.json")
    assert manifest["registration_sha"] == E.read(OLD)["registration_sha"]
    assert manifest["job"] == {"arm": "C112", "year": year, "seed": seed}
    assert manifest["train_from"] == "2007-01-01" and manifest["training_cutoff"] == f"{year - 1}-12-31"
    assert manifest["params"] == {**old_runner.FIXED_PARAMS, "seed": seed} and len(spec["features"]) == 112
    refs = {"model": E.as_ref(folder / "model.txt"), "schema": E.as_ref(folder / "feature_spec.json"),
            "manifest": E.as_ref(folder / "manifest.json")}
    assert refs["model"]["sha256"] == manifest["model_sha"] and refs["schema"]["sha256"] == manifest["feature_spec_sha"]
    return refs


def register():
    registration = E.registration()
    archived = old_runner.sealed(old_runner.read(OLD), "registration_sha")
    old_data, numeric, cat = old_runner.input_schema(archived, "C112")
    assert old_data["file_sha"] == E.sha(old_data["path"])
    assert set(numeric + cat) <= set(registration["numeric"] + registration["categorical"])
    source = registration["data"]
    training = pd.read_parquet(E.verified(source["training"]), columns=E.FIELDS + ["year", "q", "post_hhmm"],
                               filters=[("year", ">=", min(YEARS)), ("year", "<=", max(YEARS))])
    audit = {str(y): {"races": frame.race_id.nunique(),
                       "90_to_150": frame.loc[lead(frame).between(90, 150), "race_id"].nunique(),
                       "days": frame.race_date.nunique()} for y, frame in training.groupby("year")}
    assert [(v["races"], v["90_to_150"], v["days"]) for v in audit.values()] == list(EXPECTED.values())
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_REPLAY_FITS", "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(__file__), "market_registration": E.as_ref(E.REGISTRATION),
        "old112_registration": E.as_ref(OLD), "parent_reference": E.as_ref(PARENTS),
        "payout_provenance": E.as_ref(PROV), "source": source,
        "evaluation_years": list(YEARS), "seeds": list(SEEDS), "counts": audit,
        "old112_data": {"path": old_data["path"], "sha256": old_data["file_sha"]},
        "old112_columns": {"numeric": numeric, "categorical": cat},
        "old112_reuse": {str(y): [old_reference(y, s) for s in SEEDS] for y in (2019, 2020)},
        "heads": {
            "winner": {"first_year": 2010, "rounds": W["ROUNDS"], "params": W["PARAMS"]},
            "market": {"first_year": 2010, "rounds": E.MARKET_ROUNDS, "params": E.MARKET_PARAMS},
            "old112": {"first_year": 2007, "rounds": old_runner.ROUNDS, "params": old_runner.FIXED_PARAMS},
        },
        "model_weight": E.CONDITIONAL_WEIGHT, "market_weight": E.CORRECTION_WEIGHT,
        "market_clip": E.MOVE_LIMIT, "historical_reference_exponent": 1.0,
        "fixed_later_production_calibration_sensitivity": BASE["CALIBRATION_EXPONENT"],
        "primary_scope": [90, 150], "price_scope": "JRDB 10:00 win prices; scheduled minutes to post",
        "evaluation_label_usage": "Previously used by earlier programs; use as supplementary historical robustness, not globally untouched.",
        "scope_excludes_final_odds_at_inference": True,
        "future_candidate_selection_on_this_cohort": False,
    }, "registration_sha"), immutable=True)


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    for key in ("code", "market_registration", "old112_registration", "parent_reference"):
        E.verified(reg[key])
    return reg


def lead(rows):
    return (rows.post_hhmm // 100 - 10) * 60 + rows.post_hhmm % 100


def market_rows(reg, year, *, training):
    mr = E.registration()
    features = list(dict.fromkeys(E.FIELDS + ["q", "year", "post_hhmm"] + mr["numeric"] + mr["categorical"]))
    filters = [("year", "<", year)] if training else [("year", "==", year)]
    rows = pd.read_parquet(E.verified(reg["source"]["training"]), columns=features, filters=filters)
    O.group_profile(rows)
    assert rows.year.between(2010, year - 1).all() if training else rows.year.eq(year).all()
    inv = 1 / rows.odds
    np.testing.assert_allclose(rows.q, inv / inv.groupby(rows.race_id, sort=False).transform("sum"), atol=1e-12, rtol=0)
    return rows


def registered_cohort(reg):
    cols = E.FIELDS + ["year", "q", "post_hhmm"]
    held = pd.read_parquet(E.verified(reg["source"]["training"]), columns=cols,
                           filters=[("year", ">=", min(YEARS)), ("year", "<=", max(YEARS))])
    payout_refs = {}
    pay = payouts.read_payouts(held, payout_refs)
    assert pay.race_id.is_unique and set(pay.race_id) == set(held.race_id)
    prov = C.read(E.verified(reg["payout_provenance"]))
    assert C.digest(prov["canonical_raw_watermark"]) == prov["canonical_raw_watermark_sha"]
    allowed = {v["data_date"].replace("-", ""): v["sha256"] for v in prov["canonical_raw_watermark"]
               if v["kind"] == "HJC" and v["source"] == "jrdb" and v["bytes_verified"] is True}
    assert len(payout_refs) == 328 and all(allowed.get(Path(p).parent.name) == digest for p, digest in payout_refs.items())
    data = held.merge(pay, on="race_id", sort=False, validate="many_to_one")
    assert data[E.FIELDS].equals(held[E.FIELDS])
    data["gross"] = np.where(data.won, data.win_payoff_yen, 0)
    data["lead_minutes"] = lead(data)
    path = OUT / "10am-cohort.parquet"
    data.to_parquet(path, index=False)
    C.write(PREP, C.seal({"registration_sha": reg["registration_sha"], "cohort": E.as_ref(path),
                         "archived_HJC_sources": payout_refs, "races": data.race_id.nunique(),
                         "horses": len(data), "primary_count": data.loc[data.lead_minutes.between(90, 150), "race_id"].nunique(),
                         "days": data.race_date.nunique(),
                         "historical_exact_quote_delivery_time_proven": False}, "cohort_sha"), immutable=True)
    W["emit"]("older_204_cohort_ready", races=data.race_id.nunique(), days=data.race_date.nunique())


def fit_dir(year, role, seed):
    return OUT / "fits" / str(year) / role / f"{seed:02d}"


def fit_group(task):
    year, role, seeds = task
    reg = registration()
    seeds = [s for s in seeds if not (fit_dir(year, role, s) / "fit.json").exists()]
    if not seeds:
        return
    held = market_rows(reg, year, training=False)
    spec = reg["heads"][role]
    initial = None
    if role == "old112":
        assert year == 2018
        numeric, categorical = (reg["old112_columns"][k] for k in ("numeric", "categorical"))
        columns = list(dict.fromkeys(E.FIELDS + ["race_ok", "complete_results"] + numeric + categorical))
        raw = pd.read_parquet(E.verified(reg["old112_data"]), columns=columns, filters=[("race_date", "<", "2018-01-01")])
        train = old_runner._eligible(raw)
        del raw
        label = train.won.to_numpy(float)
        objective = "binary"
    else:
        train = market_rows(reg, year, training=True)
        mr = E.registration()
        numeric, categorical = mr["numeric"], mr["categorical"]
        sizes = O.sizes_from_ids(train.race_id.to_numpy())
        if role == "market":
            keys = E.C.KEYS
            close = pd.read_parquet(E.verified(reg["source"]["closing-labels"]), columns=keys + ["q_close"])
            aligned = train[keys].merge(close, on=keys, how="left", sort=False, validate="one_to_one")
            assert aligned[keys].equals(train[keys]) and aligned.q_close.notna().all()
            label = aligned.q_close.to_numpy(np.float32)
            initial = np.log(train.q.to_numpy(float))
            train["lead_minutes"], held["lead_minutes"] = lead(train), lead(held)
            numeric = numeric + ["lead_minutes"]
            objective = E.market_objective(sizes, label)
        else:
            label = train.won.to_numpy(float)
            objective = O.conditional_objective(sizes, label)
    assert train.race_date.min()[:4] == str(spec["first_year"])
    assert train.race_date.max()[:4] == str(year - 1) and set(train.race_id).isdisjoint(held.race_id)
    maps, seen = category_maps(train, categorical)
    manifest = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": seen}
    x, xt = (design_matrix(f, manifest) for f in (train, held))
    folder = fit_dir(year, role, 1).parent
    sh = C.write(folder / "schema.json", C.seal(manifest, "schema_sha"), immutable=True)
    trace = {
        "registration_sha": reg["registration_sha"], "role": role, "year": year,
        "training_first": train.race_date.min(), "training_last": train.race_date.max(),
        "training_races": train.race_id.nunique(), "training_rows": len(train), "forecast_rows": len(held),
        "feature_schema": E.as_ref(sh), "rounds": spec["rounds"],
        "market_closing_labels_for_training_only": role == "market",
    }
    frame = held[E.FIELDS]
    del train, held
    for seed in seeds:
        dest = fit_dir(year, role, seed)
        W["emit"]("older_204_fit_started", year=year, role=role, seed=seed)
        started = monotonic()
        dataset = lgb.Dataset(x, label=label, init_score=initial, feature_name=numeric+categorical,
                              categorical_feature=list(range(len(numeric), len(numeric)+len(categorical))))
        model = lgb.train({**spec["params"], "objective": objective, "seed": seed}, dataset, num_boost_round=spec["rounds"])
        assert model.current_iteration() == spec["rounds"]
        with TemporaryDirectory(dir=folder, prefix=f"fit-{seed}-") as work:
            stage = Path(work) / "complete"
            stage.mkdir()
            candidate, forecasts = stage / "model.txt", stage / "predictions.parquet"
            model.save_model(str(candidate))
            replay = lgb.Booster(model_file=str(candidate))
            prediction = replay.predict(xt, raw_score=role != "old112", num_threads=1)
            np.testing.assert_array_equal(prediction, model.predict(xt, raw_score=role != "old112", num_threads=1))
            frame.assign(score=prediction).to_parquet(forecasts, index=False)
            assets = {k: {"path": str(dest / p.name), "sha256": E.sha(p)} for k, p in
                      (("model", candidate), ("predictions", forecasts))}
            C.write(stage / "fit.json", C.seal({**trace, **assets, "seed": seed, "native_replay_equal": True,
                                               "seconds": monotonic()-started}, "fit_sha"), immutable=True)
            stage.rename(dest)
        W["emit"]("older_204_fit_finished", year=year, role=role, seed=seed, seconds=round(monotonic()-started,2))


def members(reg, year, role, held):
    parts, refs = [], []
    for seed in SEEDS:
        if role == "old112" and year in (2019, 2020):
            source = reg["old112_reuse"][str(year)][seed-1]
            spec = E.read(E.verified(source["schema"]))
            model = lgb.Booster(model_file=str(E.verified(source["model"])))
            assert model.feature_name() == spec["features"] and spec["training_cutoff"] < held.race_date.min()
            parts.append(model.predict(design_matrix(held, spec), num_threads=1))
            refs.append(source)
        else:
            path = fit_dir(year, role, seed) / "fit.json"
            fit = C.sealed(C.read(path), "fit_sha")
            assert (fit["year"], fit["role"], fit["seed"]) == (year, role, seed) and fit["native_replay_equal"]
            assert fit["registration_sha"] == reg["registration_sha"]
            E.verified(fit["model"])
            E.verified(fit["feature_schema"])
            frame = pd.read_parquet(E.verified(fit["predictions"]))
            assert fit["training_last"] < held.race_date.min() and frame[E.FIELDS].equals(held[E.FIELDS])
            parts.append(frame.score.to_numpy(float))
            refs.append(E.as_ref(path))
    return parts, refs


def combine(rows, win, market, old112):
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    p_head = np.mean([O.probabilities(x, sizes) for x in win], axis=0)
    bump = E.CORRECTION_WEIGHT * BASE["R"].movement(np.mean(market, axis=0), rows.q.to_numpy(float), sizes)
    adjusted = O.probabilities(np.log(p_head) + bump, sizes)
    mixture = (1-E.CONDITIONAL_WEIGHT) * np.mean(old112, axis=0) + E.CONDITIONAL_WEIGHT * adjusted
    calibrated = BASE["calibrate"](rows, mixture)[0]
    return rows[E.FIELDS + ["year", "q"]].assign(winner_head=p_head, market_adjusted=adjusted,
                                                historical204=mixture, production_calibration=calibrated)


def reproduce_2021():
    p = E.read(PARENTS)
    year = 2021
    rows = market_rows(registration(), year, training=False)
    win, move, old = [], [], []
    for role, out in (("winner", win), ("market", move)):
        for seed in SEEDS:
            fit = E.read(PARENTS.parent / "fits" / str(year) / role / str(seed) / "result.json")
            assert fit["training_through"] < rows.race_date.min() and fit["registration_sha"] == E.sha(PARENTS)
            predictions = pd.read_parquet(E.verified(fit["prediction"]))
            assert rows[E.FIELDS].equals(predictions[E.FIELDS])
            out.append(predictions.raw_score.to_numpy(float))
    for ref in p["old112_models"][str(year)]:
        model = lgb.Booster(model_file=str(E.verified(ref["model"])))
        old.append(model.predict(design_matrix(rows, E.read(E.verified(ref["schema"]))), num_threads=1))
    replay = combine(rows, win, move, old)
    upstream = E.read(PARENTS.parent / "blend-model.json")
    expected = pd.read_parquet(E.verified(upstream["oof"]))
    expected = expected.loc[expected.year.eq(year)].reset_index(drop=True)
    assert expected[E.FIELDS].equals(replay[E.FIELDS])
    np.testing.assert_array_equal(replay.market_adjusted, expected.p204)
    np.testing.assert_array_equal(replay.historical204, (1-E.CONDITIONAL_WEIGHT)*expected.p112 + E.CONDITIONAL_WEIGHT*expected.p204)
    return {"fold": year, "races": len(win[0]) and replay.race_id.nunique(), "archived_parent_and_blend_bit_equal": True,
            "source": upstream["oof"]}


def summarize(frame):
    quality, tickets = {}, {}
    baseline = frame[E.FIELDS].assign(p_raw=frame.q)
    for arm in ("winner_head", "market_adjusted", "historical204", "production_calibration"):
        quality[arm] = E.compare_pair(frame[E.FIELDS].assign(p_raw=frame[arm]), baseline)
        if arm in ("historical204", "production_calibration"):
            indices = frame.index[(frame[arm]*frame.odds).gt(prior.D.THRESHOLD)]
            tickets[arm] = prior.D.ROI["result"](frame, indices, frame.gross, prior.D.STAKE)[0]
    return {"races": frame.race_id.nunique(), "horses": len(frame), "quality_vs_odds_only": quality,
            "tickets_fixed_threshold": tickets}


def evaluate(reg):
    proof = C.sealed(C.read(PREP), "cohort_sha")
    assert proof["registration_sha"] == reg["registration_sha"]
    cohort = pd.read_parquet(E.verified(proof["cohort"]))
    results, refs = [], {}
    for year in YEARS:
        held = market_rows(reg, year, training=False)
        ref = cohort.loc[cohort.year.eq(year)].reset_index(drop=True)
        assert held[E.FIELDS].equals(ref[E.FIELDS])
        p = {role: members(reg, year, role, held) for role in ("winner", "market", "old112")}
        panel = combine(held, *(v[0] for v in p.values()))
        results.append(panel.assign(gross=ref.gross, lead_minutes=ref.lead_minutes))
        refs[str(year)] = {role: item[1] for role, item in p.items()}
    data = pd.concat(results, ignore_index=True)
    assert len(data)==92212 and data.race_id.nunique()==6715 and data[E.FIELDS].equals(cohort[E.FIELDS])
    path = OUT / "historical-reference-predictions.parquet"
    data.to_parquet(path, index=False)
    early = data.loc[data.lead_minutes.between(90, 150)]
    comparisons = {scope: {str(k): summarize(f) for k,f in [("pooled", p), *p.groupby("year")]}
                   for scope, p in (("90_to_150", early), ("all", data))}
    print(C.write(REPORT, C.seal({"status": "COMPLETED", "registration": E.as_ref(REG),
                                  "cohort": E.as_ref(PREP), "predictions": E.as_ref(path),
                                  "baseline_AA": reproduce_2021(), "results": comparisons,
                                  "fit_receipts": refs, "new_fits": 21, "reused_fits": 6,
                                  "candidate_fits_or_selection": 0, "production_changes": 0}, "report_sha"), immutable=True), flush=True)


def main():
    if not REG.exists():
        register()
    reg = registration()
    if not PREP.exists():
        registered_cohort(reg)
    if REPORT.exists():
        return
    # Test the composition on a known prior fold before spending compute.
    print(reproduce_2021(), flush=True)
    tasks = [(y, role, SEEDS) for y in YEARS for role in ("winner", "market")]
    tasks.append((2018, "old112", SEEDS))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit_group, tasks))
    evaluate(reg)


if __name__ == "__main__":
    main()
