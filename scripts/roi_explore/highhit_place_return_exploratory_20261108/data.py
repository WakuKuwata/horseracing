"""Predictor projections, whole-field joins and durable phase barriers.

No loader in this module infers a settlement from missing data. This is an
exploratory use of previously observed data, not an unseen evaluation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
IDENTITY = ORDER + ["horse_id"]
TRAIN = IDENTITY + ["n", "k", "q", "p_original", "r0", "a", "c",
                    "original_logit_clipped", "r0_logit_clipped"]
PREDICTORS = TRAIN + ["year", "closing_win_odds", "p_win",
                      "price_consistent", "capped_quote"]
CAL_OUTPUT = [f"{prefix}_{model}" for model in ("market", "plus_ability")
              for prefix in ("p", "score", "logz")]
MODEL = IDENTITY + ["n", "k", "year", "a", "b", "c"]
SELECT = IDENTITY + ["n", "k", "p_plus_ability", "mu_market_mean", "mu_ability_mean"]
PREPARED = "artifacts/highhit-place-subset-20261107/score/prepared.parquet"
SAVED = "artifacts/highhit-place-subset-20261107/score/predictions.parquet"
LEGACY = {
    2025: "artifacts/highhit-place-return-20261107/score/training-official-universe.parquet",
    2026: "artifacts/highhit-place-return-20261107/score/official-universe.parquet",
}
FORMAL = "artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01/qualified-started.parquet"
FORMAL_COLUMNS = IDENTITY + ["official_place_hit", "official_win_hit",
    "place_return_yen_per100", "win_return_yen_per100", "settlement_fact_qualified",
    "official_amount_image_QA", "forecast_k_asof_known", "model_training_eligible"]
LEGACY_COLUMNS = IDENTITY + ["n", "k", "year", "race_date_official",
    "horse_number_official", "n_official", "y_place", "y_win",
    "y_place_official", "y_win_official", "place_return_yen", "win_return_yen"]
WEAK = "legacy_db_internal_consistency_only"
FORMAL_BASIS = "qualified_pdf_settlement_fact_only_asof_k_unproven"
SOURCE_CATEGORY_INVENTORY = "artifacts/highhit-next-roi-readiness-20261108/source-category-inventory.json"
SOURCE_CATEGORY_SHA = "d742cd727af5d83874db6df45a4af127157f83d8b5615e8000ed50cfc48bb710"


def teacher_provenance(basis):
    if basis == WEAK:
        return {"teacher_basis": basis, "source_class": "netkeiba", "coverage_class": "partial",
                "inventory_path": SOURCE_CATEGORY_INVENTORY, "inventory_sha256": SOURCE_CATEGORY_SHA,
                "partial_is_stored_classification_not_observed_missing": True,
                "formal_publication_completeness_authenticated": False}
    if basis == FORMAL_BASIS:
        return {"teacher_basis": basis, "source_class": "qualified_pdf_settlement",
                "coverage_class": "qualified_started_wholefield", "asof_k_proven": False}
    return {"teacher_basis": basis, "source_class": "saved_research_teacher", "coverage_class": None}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(Path(path).parent)


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_frame(path, frame):
    """Exclusive save plus exact value/schema readback before returning a seal."""
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(Path(path).parent)
    actual = pd.read_parquet(path)
    pd.testing.assert_frame_equal(actual, frame, check_exact=True)
    return {"path": str(Path(path).resolve()), "sha256": sha(path),
            "rows": len(frame), "readback_exact": True}


def flags(frame, teacher_basis):
    result = frame.copy()
    result["teacher_basis"] = teacher_basis
    result["intended_evaluation_source"] = "netkeiba" if teacher_basis == WEAK else None
    result["intended_evaluation_coverage_class"] = "partial" if teacher_basis == WEAK else None
    # Pre-seal prediction/selection rows have no settlement source assertion.
    # Post-join source classes already present are preserved only for known facts.
    for name in ("source_class", "coverage_class"):
        if name not in result:
            result[name] = None
    result["study_legacy_db_internal_consistency_only"] = True
    result["can_adopt"] = False
    result["eligible_for_formal_verdict"] = False
    result["goal_achieved"] = False
    return result


def validate_field(frame, years):
    require(not frame.empty and not frame[IDENTITY + ["n", "k", "year"]].isna().any().any(),
            "Missing forecast identity")
    require(not frame.duplicated(KEYS).any() and
            not frame.duplicated(["race_id", "horse_number"]).any(), "Duplicate forecast identity")
    require(frame.race_id.str.fullmatch(r"\d{12}").all() and
            frame.race_date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all(), "Malformed dated identity")
    require(set(frame.year.unique()) == set(years) and
            np.array_equal(frame.race_date.str[:4].astype(int), frame.year), "Forecast year set differs")
    pd.to_datetime(frame.race_date, format="%Y-%m-%d", errors="raise")
    require(np.array_equal(frame.k, np.where(frame.n.le(7), 2, 3)) and
            frame.n.ge(2).all() and frame.horse_number.ge(1).all(), "Research n/k differs")
    groups = frame.groupby("race_id")
    require(groups.size().eq(groups.n.first()).all() and groups.n.nunique().eq(1).all() and
            groups.k.nunique().eq(1).all() and groups.race_date.nunique().eq(1).all(), "Incomplete whole field")


def healthy_predictors(raw, years, calibrated=False):
    columns = PREDICTORS + (CAL_OUTPUT if calibrated else [])
    require(set(raw.columns) == set(columns), "Predictor projection includes nonpredictors")
    groups = raw.groupby("race_id")
    require(groups.price_consistent.nunique(dropna=False).eq(1).all(), "Partial-race price health")
    result = raw.loc[raw.price_consistent.eq(True), columns].sort_values(ORDER).reset_index(drop=True)
    validate_field(result, years)
    require(not result.isna().any().any(), "Missing healthy predictor")
    pcols = ["q", "r0", "p_original", "p_win"] + (["p_market", "p_plus_ability"] if calibrated else [])
    values = result[pcols].to_numpy(float)
    require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all() and
            result.q.gt(0).all(), "Invalid probability domain")
    groups = result.groupby("race_id")
    for column in pcols:
        target = 1 if column in {"q", "p_win"} else groups.k.first()
        require(np.allclose(groups[column].sum(), target, rtol=0, atol=1e-10), "Probability sum differs")
    odds = result.closing_win_odds.to_numpy(float)
    require(np.isfinite(odds).all() and (odds >= 1).all(), "Invalid closing win odds")
    inverse = 1 / result.closing_win_odds
    total = inverse.groupby(result.race_id).transform("sum")
    require(total.ge(1).all() and np.allclose(result.q, inverse / total, rtol=0, atol=1e-12),
            "Closing-price normalization differs")
    p = np.clip(result.p_original.to_numpy(float), 1e-12, 1 - 1e-12)
    r = np.clip(result.r0.to_numpy(float), 1e-12, 1 - 1e-12)
    c = np.log(p) - np.log1p(-p) - np.log(r) + np.log1p(-r)
    require(np.allclose(result.a, np.log(result.q), atol=1e-12, rtol=0) and
            np.allclose(result.c, c, atol=1e-12, rtol=0), "Frozen a/c features differ")
    require(np.array_equal(result.original_logit_clipped, p != result.p_original.to_numpy(float)) and
            np.array_equal(result.r0_logit_clipped, r != result.r0.to_numpy(float)), "Clip flags differ")
    result["b"] = np.log(result.n / result.k)
    return result


def read_predictors(path, years, calibrated=False):
    return healthy_predictors(pd.read_parquet(path, columns=PREDICTORS + (CAL_OUTPUT if calibrated else []),
        filters=[("year", "in", list(years))]), years, calibrated)


def research_labels(train, years):
    """Only this small dated projection decodes calibration research teachers."""
    require(set(years) == {2021, 2022, 2023} and train.year.max() <= 2023,
            "2024+ teacher forbidden for calibration")
    labels = pd.read_parquet(ROOT / PREPARED, columns=IDENTITY + ["year", "y_place"],
        filters=[("year", ">=", 2021), ("year", "<=", 2023)])
    result = train[IDENTITY].merge(labels, on=IDENTITY, how="left", validate="one_to_one")
    require(result.y_place.isin([0, 1]).all() and result.year.le(2023).all(), "Research label alignment differs")
    return result.y_place.to_numpy(float)


def seal_phase(out, year, forecasts, selections=None):
    directory = Path(out) / f"year-{year}"
    directory.mkdir()
    receipts = {"forecasts": save_frame(directory / "forecasts.parquet", forecasts)}
    if selections is not None:
        receipts["selections"] = save_frame(directory / "selection-keys.parquet", selections)
    receipt = {"year": year, "sealed_before_application_settlement_read": True,
               "readback_exact": True, "files": receipts}
    path = directory / "seal-before-settlement.json"
    write_json(path, receipt)
    return path


def require_seal(path, year, selections):
    receipt = json.loads(Path(path).read_text())
    require(receipt["year"] == year and receipt["readback_exact"] is True and
            receipt["sealed_before_application_settlement_read"] is True and
            ("selections" in receipt["files"]) == selections, "Missing phase seal")
    for info in receipt["files"].values():
        require(info["readback_exact"] is True and sha(info["path"]) == info["sha256"], "Phase seal SHA differs")


def validate_money(frame, hit_col, paid_col):
    paid = frame[paid_col].to_numpy(float)
    hit = frame[hit_col].to_numpy()
    require(np.isin(hit, [0, 1]).all() and np.isfinite(paid).all() and (paid >= 0).all() and
            np.equal(paid, np.floor(paid)).all() and np.equal(paid % 10, 0).all() and
            np.array_equal(paid > 0, hit == 1) and (paid[hit == 1] >= 100).all(),
            "Settlement amount/hit or per100 yen unit differs")


def intersect_whole_fields(forecasts, facts):
    """Entire source race is retained only when all identities match, not horsewise."""
    require(not facts.duplicated(KEYS).any() and not facts.duplicated(["race_id", "horse_number"]).any(),
            "Duplicate settlement keys")
    joined = forecasts[IDENTITY + ["n"]].merge(facts[IDENTITY], on=IDENTITY,
        how="outer", indicator=True, validate="one_to_one")
    statuses = joined.groupby("race_id")["_merge"].apply(lambda x: bool(x.eq("both").all()))
    accepted = set(statuses.index[statuses])
    retained = facts.loc[facts.race_id.isin(accepted)].copy()
    require(not retained.empty, "No whole-field settlement intersection")
    ledger = pd.DataFrame({"race_id": statuses.index, "whole_field_intersection": statuses.to_numpy()})
    ledger["forecast_present"] = ledger.race_id.isin(forecasts.race_id)
    ledger["source_present"] = ledger.race_id.isin(facts.race_id)
    return retained, ledger


def join_teachers(forecasts, facts):
    common = facts[IDENTITY + ["hit", "return_yen", "win_hit", "win_return_yen", "teacher_basis", "y_place_research",
                              "source_class", "coverage_class"]]
    result = forecasts.merge(common, on=IDENTITY, how="left", validate="one_to_one", indicator="settlement_merge")
    result["settled"] = result.settlement_merge.eq("both")
    require(result.loc[result.settled, ["hit", "return_yen", "win_hit", "win_return_yen"]].notna().all().all(),
            "Missing value within settled field")
    result["settlement_teacher_basis"] = result.teacher_basis
    result = result.drop(columns=["teacher_basis", "settlement_merge"])
    result = flags(result, WEAK if result.year.min() >= 2025 else FORMAL_BASIS)
    result["y_place_settled"] = result.hit
    result["research_teacher_mismatch"] = pd.array([pd.NA] * len(result), dtype="boolean")
    result.loc[result.settled, "research_teacher_mismatch"] = result.loc[result.settled, "y_place_research"].ne(result.loc[result.settled, "hit"]).to_numpy()
    result["research_paid_count_mismatch"] = pd.array([pd.NA] * len(result), dtype="boolean")
    known = result.loc[result.settled]
    mismatches = known.groupby("race_id").hit.sum().ne(known.groupby("race_id").k.first())
    result.loc[result.settled, "research_paid_count_mismatch"] = known.race_id.map(mismatches).to_numpy()
    require(result.loc[~result.settled, ["hit", "return_yen", "source_class", "coverage_class"]].isna().all().all(),
            "Unknown settlement was zero-filled or assigned a source")
    return result


def load_formal(forecasts, seal):
    require_seal(seal, 2024, False)
    facts = pd.read_parquet(ROOT / FORMAL, columns=FORMAL_COLUMNS)
    require(facts.race_date.str.startswith("2024").all() and
            facts.settlement_fact_qualified.eq(True).all() and facts.official_amount_image_QA.eq(True).all() and
            facts.forecast_k_asof_known.eq(False).all() and facts.model_training_eligible.eq(False).all(),
            "Formal settlement/asof boundaries differ")
    for hit, money in [("official_place_hit", "place_return_yen_per100"), ("official_win_hit", "win_return_yen_per100")]:
        validate_money(facts, hit, money)
    facts = facts.rename(columns={"official_place_hit": "hit", "official_win_hit": "win_hit",
        "place_return_yen_per100": "return_yen", "win_return_yen_per100": "win_return_yen"})
    facts["teacher_basis"] = FORMAL_BASIS
    provenance = teacher_provenance(FORMAL_BASIS)
    facts["source_class"], facts["coverage_class"] = provenance["source_class"], provenance["coverage_class"]
    retained, ledger = intersect_whole_fields(forecasts, facts)
    # Only after 2024 forecast sealing; these are diagnostics, not calibrator input.
    research = pd.read_parquet(ROOT / PREPARED, columns=IDENTITY + ["y_place"], filters=[("year", "==", 2024)])
    retained = retained.merge(research.rename(columns={"y_place": "y_place_research"}),
        on=IDENTITY, how="left", validate="one_to_one")
    require(retained.y_place_research.isin([0, 1]).all(), "Formal diagnostic research teacher differs")
    return join_teachers(forecasts, retained), flags(ledger, FORMAL_BASIS)


def load_legacy(forecasts, year, seal, expected_sha):
    require_seal(seal, year, True)
    path = ROOT / LEGACY[year]
    require(sha(path) == expected_sha, "Frozen legacy SHA differs")
    facts = pd.read_parquet(path, columns=LEGACY_COLUMNS)
    validate_field(facts, {year})
    require(facts.race_id.nunique() == {2025: 797, 2026: 2198}[year], "Frozen legacy universe changed")
    require(np.array_equal(facts.race_date, facts.race_date_official) and
            np.array_equal(facts.horse_number, facts.horse_number_official) and
            np.array_equal(facts.n, facts.n_official), "Legacy identity differs")
    for hit, money in [("y_place_official", "place_return_yen"), ("y_win_official", "win_return_yen")]:
        validate_money(facts, hit, money)
    require(np.array_equal(facts.y_place, facts.y_place_official) and
            np.array_equal(facts.y_win, facts.y_win_official), "Frozen legacy teacher gate changed")
    facts = facts.rename(columns={"y_place_official": "hit", "y_win_official": "win_hit", "place_return_yen": "return_yen"})
    facts["y_place_research"] = facts.y_place
    facts["teacher_basis"] = WEAK
    provenance = teacher_provenance(WEAK)
    facts["source_class"], facts["coverage_class"] = provenance["source_class"], provenance["coverage_class"]
    retained, ledger = intersect_whole_fields(forecasts, facts)
    require(len(retained) == len(facts), "Frozen legacy universe not wholly present in forecasts")
    return join_teachers(forecasts, retained), flags(ledger, WEAK)
