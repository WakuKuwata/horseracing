"""Extend the frozen 2026 out-of-year 10:00 forecast on the archived CLR/S+K panel."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval.jrdb_production204 import CALIBRATION_EXPONENT, calibrate_win
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.source_exclusive180.runner import _eligible
from scripts import jrdb_annual15_forward as annual
from scripts import jrdb_older_204_benchmark as benchmark
from scripts import jrdb_10am_winner_lifecycle as lifecycle
from scripts.jrdb_10am_feature_winner import DERIVED
from scripts.jrdb_loop_probe197 import fit as frozen
from scripts.jrdb_loop_probe197 import odds_timing
from scripts.jrdb_morning184 import common as C


E = benchmark.E
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
CANARY_DAY = "2026-11-01"
EXTENSION_DAYS = ("2026-11-07", "2026-11-08")
ANNUAL_REPORT = annual.RESEARCH / "report.json"
SHORT = E.PREVIOUS / "registration.json"
EVALUATION_YEAR = 2026


def frozen_rows(days, market):
    base = frozen.C.BASE_ROWS
    declared = E.read(SHORT)["data_and_model_source_hashes"]
    digest = C.file_sha(base)
    C.require(digest == market["canonical_base_sha"] == declared[str(base)], "ANNUAL_EARLY_BASE_CHANGED")
    refs = {str(base): digest}
    data = pd.read_parquet(base, filters=[("race_date", "in", list(days))])
    for name in ("S", "K"):
        scope = frozen.G.GROUPS[name]
        path = frozen.C.ART / "features" / scope["file"]
        digest = C.file_sha(path)
        C.require(digest == declared[str(path)], "ANNUAL_EARLY_FEATURES_CHANGED")
        records = pd.read_parquet(path, columns=frozen.C.KEYS + list(scope["numeric"]),
                                  filters=[("race_id", "in", data.race_id.unique().tolist())])
        joined = data.merge(records, on=frozen.C.KEYS, how="inner", sort=False, validate="one_to_one")
        C.require(len(data) == len(joined) == len(records), "ANNUAL_EARLY_FEATURE_KEYS_CHANGED")
        data = joined
        refs[str(path)] = digest
    return _eligible(data).reset_index(drop=True), refs


def replace_prices(data, prices):
    prices = prices.copy().rename(columns={"day": "race_date"})
    prices["post_hhmm"] = pd.to_numeric(prices.post_time.astype(str).str[:5].str.replace(":", "", regex=False), errors="coerce")
    C.require(not prices.duplicated(KEYS).any(), "ANNUAL_EARLY_DUPLICATE_PRICE_KEYS")
    count = prices.loc[prices.odds10_win.ge(1) & np.isfinite(prices.odds10_win)].groupby("race_id").size()
    merged = data.merge(prices[KEYS + ["odds10_win", "post_hhmm"]], on=KEYS, how="left", sort=False, validate="one_to_one")
    field = merged.race_id
    valid = (merged.odds10_win.ge(1) & np.isfinite(merged.odds10_win) & merged.post_hhmm.between(1130, 1830)
             & merged.post_hhmm.mod(100).lt(60) & field.map(count).eq(merged.field_size))
    whole = valid.groupby(field).transform("all") & merged.groupby("race_id").post_hhmm.transform("nunique").eq(1)
    result = merged.loc[whole].sort_values(frozen.C.KEYS).reset_index(drop=True)
    return odds_timing.swap(result, result.odds10_win).assign(year=EVALUATION_YEAR)


def loaders(market):
    refs = {}

    def load(item):
        path = E.verified(item)
        refs[str(path)] = item["sha256"]
        return lgb.Booster(model_file=str(path))

    annual_plan = annual.registration()
    C.require(E.verified(annual_plan["historical_report"]) == ANNUAL_REPORT, "ANNUAL_EARLY_REPORT_CHANGED")
    study = E.read(ANNUAL_REPORT)
    protocol = E.read(E.verified(study["registration"]))
    C.require(protocol["train_last"] < "2026-01-01" and protocol["evaluation_year"] == EVALUATION_YEAR,
              "ANNUAL_EARLY_WRONG_TRAINING_PERIOD")
    C.require(study["models"] == annual_plan["models"] and len(study["models"]) == len(study["fit_receipts"]) == 15,
              "ANNUAL_EARLY_WINNER_FITS_CHANGED")
    annual_schema = E.read(E.verified(annual_plan["feature_spec"]))
    refs[annual_plan["feature_spec"]["path"]] = annual_plan["feature_spec"]["sha256"]
    annual_models = []
    market_models = []
    old_models = []
    short_models = []
    for seed, (model_ref, fit_ref) in enumerate(zip(study["models"], study["fit_receipts"], strict=True), 1):
        meta = E.read(E.verified(fit_ref))
        C.require(meta["seed"] == seed and meta["model"] == model_ref and meta["test_year"] == EVALUATION_YEAR
                  and meta["train_end"] == protocol["train_last"] and meta["native_replay_equal"],
                  "ANNUAL_EARLY_WINNER_FITS_CHANGED")
        refs[fit_ref["path"]] = fit_ref["sha256"]
        annual_models.append(load(model_ref))
        pin = benchmark.old_reference(EVALUATION_YEAR, seed)
        old_schema = E.read(E.verified(pin["schema"]))
        C.require(old_schema["training_cutoff"] <= "2025-12-31", "ANNUAL_EARLY_WRONG_TRAINING_PERIOD")
        refs.update({item["path"]: item["sha256"] for item in pin.values()})
        old_models.append((load(pin["model"]), old_schema))
        short_path = E.PREVIOUS / "fits" / f"seed-{seed:02d}"
        short_receipt = E.read(short_path / "result.json")
        C.require(short_receipt["registration_sha"] == C.file_sha(SHORT) == market["baseline_registration_sha"],
                  "ANNUAL_EARLY_SHORT_FITS_CHANGED")
        refs[str(short_path / "result.json")] = C.file_sha(short_path / "result.json")
        short_models.append(load({"path": str(short_path / "model.txt"), "sha256": short_receipt["model_sha"]}))

    short_schema = E.read(SHORT)
    C.require(max(short_schema["training_years"]) < EVALUATION_YEAR and max(market["long_training_years"]) < EVALUATION_YEAR,
              "ANNUAL_EARLY_WRONG_TRAINING_PERIOD")
    for seed in E.MARKET_SEEDS:
        path = E.OUT / "fits" / "long_market" / str(seed) / "result.json"
        meta = E.read(path)
        C.require(meta["seed"] == seed and meta["mode"] == "long_market" and meta["reg_sha"] == C.file_sha(E.REGISTRATION)
                  and meta["native_replay_equal"], "ANNUAL_EARLY_MARKET_FITS_CHANGED")
        refs[str(path)] = C.file_sha(path)
        market_models.append(load(meta["model"]))
    market_schema = {"numeric": market["numeric"] + ["lead_minutes"], "categorical": market["categorical"],
                     "cat_maps": market["long_category_maps"], "observed_categories": market["long_observed_categories"]}
    refs.update({str(path): C.file_sha(path) for path in (ANNUAL_REPORT, annual.REG, E.REGISTRATION, SHORT)})
    refs[study["registration"]["path"]] = study["registration"]["sha256"]
    return (annual_models, annual_schema, market_models, market_schema, old_models, short_models, short_schema), refs, protocol["train_last"]


def annual_probabilities(data, loaded):
    if data.empty:
        return np.empty(0)
    annual_models, annual_schema, market_models, market_schema, old_models, short_models, short_schema = loaded
    sizes = E.O.sizes_from_ids(data.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()]
    q = data.q.to_numpy(float)
    np.testing.assert_allclose(np.add.reduceat(q, starts[:-1]), 1., atol=1e-12, rtol=0)
    lead = (data.post_hhmm // 100 - 10) * 60 + data.post_hhmm % 100
    C.require(lead.between(90, 510).all(), "ANNUAL_EARLY_LEAD_OUT_OF_RANGE")
    value = design_matrix(data, annual_schema)
    parent = np.mean([E.O.probabilities(model.predict(value, raw_score=True, num_threads=1), sizes) for model in annual_models], axis=0)
    price_matrix = design_matrix(data.assign(lead_minutes=lead), market_schema)
    shifts = np.mean([model.predict(price_matrix, raw_score=True, num_threads=1) for model in market_models], axis=0)
    bump = E.CORRECTION_WEIGHT * benchmark.BASE["R"].movement(shifts, q, sizes)
    old = np.mean([model.predict(design_matrix(data, spec), num_threads=1) for model, spec in old_models], axis=0)
    short_values = design_matrix(data, short_schema)
    # The frozen 2026 recipe selected the year on the second axis of the
    # seed panel before its mean, then recovered the old112 contribution.
    short = np.asfortranarray(np.stack([E.O.probabilities(model.predict(short_values, raw_score=True, num_threads=1), sizes)
                                        for model in short_models])).mean(axis=0)
    old_contribution = (1 - E.CONDITIONAL_WEIGHT) * old + E.CONDITIONAL_WEIGHT * short - E.CONDITIONAL_WEIGHT * short
    adjusted = E.O.probabilities(np.log(parent) + bump, sizes)
    mix = old_contribution + E.CONDITIONAL_WEIGHT * adjusted
    return np.concatenate([calibrate_win(mix[a:b].tolist(), CALIBRATION_EXPONENT)[0]
                           for a, b in zip(starts[:-1], starts[1:], strict=True)])


def replay(prices, columns):
    """Return staged rows and source pins; caller must verify official labels before use."""
    market = E.registration()
    rows, input_refs = frozen_rows((CANARY_DAY, *EXTENSION_DAYS), market)
    archive = pd.read_parquet(E.verified(market["data"]["evaluation"]), filters=[("race_date", "==", CANARY_DAY)])
    check_prices = archive[KEYS + ["odds", "post_hhmm"]].rename(columns={"odds": "odds10_win"})
    check_prices["post_time"] = (check_prices.post_hhmm.astype(int).floordiv(100).astype(str).str.zfill(2) + ":"
                                 + check_prices.post_hhmm.astype(int).mod(100).astype(str).str.zfill(2))
    # Restrict the canary to its registered whole fields; the supplied
    # extension prices independently determine the replay's new fields.
    mask = rows.race_date.eq(CANARY_DAY) & rows.race_id.isin(archive.race_id.unique())
    old = replace_prices(rows.loc[mask], check_prices)
    pd.testing.assert_frame_equal(old[archive.columns], archive, check_dtype=False, check_exact=True)
    loaded, model_refs, train_last = loaders(market)
    report = E.read(ANNUAL_REPORT)
    control = pd.read_parquet(E.verified(report["predictions"]), filters=[("race_date", "==", CANARY_DAY)])
    pd.testing.assert_frame_equal(old[E.FIELDS], control[E.FIELDS], check_dtype=False, check_exact=True)
    score = annual_probabilities(old, loaded)
    np.testing.assert_array_equal(score, control.annual15.to_numpy(float))
    target_prices = prices.loc[prices.day.isin(EXTENSION_DAYS)]
    new = replace_prices(rows.loc[rows.race_date.isin(EXTENSION_DAYS)], target_prices)
    result = new[lifecycle.META + [name for name in columns if name not in DERIVED] + ["won"]].assign(
        current=annual_probabilities(new, loaded))
    evidence = {"implementation": E.as_ref(Path(__file__).resolve()), "native_rows": input_refs, "model_sources": model_refs,
                "canary_input": market["data"]["evaluation"], "canary_predictions": report["predictions"],
                "canary": {"race_date": CANARY_DAY, "races": int(old.race_id.nunique()), "rows": len(old),
                           "exact_annual204_parity": True}, "baseline_training_through": train_last,
                "extension": {day: {"races": int(part.race_id.nunique()), "rows": len(part)}
                              for day, part in result.groupby("race_date")},
                "labels_require_official_confirmation": True}
    return result, evidence
