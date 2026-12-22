"""Chronological, original-SED physical features for an optional v21 dirt refit."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_forecast as publisher
from .stable_v15_maturity_load import KEYS, _formal_loads, c


ROOT = publisher.ROOT
OUT = ROOT / "artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-v21-body-load-20261205-v1"
BASELINE = "jrdb-stable-pl-flat-annual-ukc-age-v21"
BASELINE_JULY_SHA = "754c7c1d0382cfd800319a85f457fd1ea4b3e405bebf3bc4fff0cb774bf10a52"
CONFIRMATION = ("2025-11-02", "2026-11-02")  # End exclusive.
FEATURES = ("sed_dirt_older_mass_rate_90d", "sed_dirt_assigned_load_per_mass_iqr")
CARD_FIELDS = [*KEYS, "track_code", "carried_weight", "ukc_actual_age_days"]
HISTORY_FIELDS = [*KEYS, "weight", "jockey_weight"]
WINDOW_DAYS, LAG_DAYS, MAX_RUNS = 365, 7, 5
MATURE_AGE_DAYS, MIN_MASS_SPAN_DAYS, MAX_LAST_MASS_AGE_DAYS = 2192, 60, 120
RANK_ONLY = {"verified_archive_rank_only", "verified_recent_rank_only"}


def _checked_history(tables):
    all_rows = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=HISTORY_FIELDS)
    c.require(
        not all_rows[KEYS].isna().any().any()
        and not all_rows.duplicated(["race_date", "horse_id"]).any(),
        "DIRT_BODY_LOAD_DUPLICATE_RUN",
    )
    return all_rows.sort_values(["horse_id", "race_date"], ignore_index=True)


def _completed(member):
    """Only finishers whose exact formal member contains an admissible mass."""
    runs = _formal_loads(member)
    status = publisher._previous_rows(member)
    members = runs[["race_id", "horse_id", "horse_number"]].itertuples(index=False, name=None)
    completed = np.fromiter(
        (status.get(key, (None, None))[0] == "finished" for key in members), dtype=bool, count=len(runs)
    )
    runs = runs.assign(
        weight=pd.to_numeric(runs.weight), jockey_weight=pd.to_numeric(runs.jockey_weight),
    )
    return runs.loc[completed & runs.track_code.eq(2) & runs.weight.between(350, 650), HISTORY_FIELDS]


def archive_history(first, last, *, root=ROOT):
    """Verify and parse reconstructed historical editions. No target cards are read."""
    c.require(first <= last, "DIRT_BODY_LOAD_ARCHIVE_WINDOW")
    release = publisher.serving.artifact_root(root) / "release/manifest.json"
    signed = publisher._sealed(release, "release_sha")
    days, provenance = publisher.long_dataset._inventory(root, first, last)
    c.require(provenance == signed["archive"], "DIRT_BODY_LOAD_ARCHIVE_INVENTORY_DIFFERS")
    collected, nonformal, unavailable, tables = {}, [], [], []
    for day, original in sorted(days.items()):
        refs = original.get("SED", [])
        if not refs:
            unavailable.append(day.isoformat())
            continue
        c.require(len(refs) == 1, "DIRT_BODY_LOAD_AMBIGUOUS_SED_EDITION")
        member = publisher.long_dataset._member(root, refs[0], day)
        if not publisher.morning.has_formal_details(member):
            nonformal.append(day.isoformat())
            continue
        collected[day.isoformat()] = publisher.morning.reference(member)["member_sha256"]
        tables.append(_completed(member))
    rows = _checked_history(tables)
    return rows, {
        "archive": provenance,
        "source_release_sha": signed["release_sha"],
        "requested_window_inclusive": [first.isoformat(), last.isoformat()],
        "formal_sed_sha_by_date": collected,
        "nonformal_dates": nonformal,
        "missing_sed_dates": unavailable,
        "valid_prior_dirt_runs": len(rows),
        "prior_races": int(rows.race_id.nunique()),
        "prior_runs_by_year": dict(sorted(Counter(rows.race_date.str[:4]).items())),
        "archive_basis": "signed historical reconstructed original, D−7 simulation; no exact past publication timestamp asserted",
    }


def recent_history(day, cutoff, last_archive, history_receipts):
    """Require the publisher-admitted formal versions for the 365-day runtime window."""
    last = day - timedelta(days=LAG_DAYS)
    first = day - timedelta(days=WINDOW_DAYS)
    c.require(
        cutoff.utcoffset() is not None and cutoff.astimezone(publisher.serving.JST).date() == day,
        "DIRT_BODY_LOAD_RUNTIME_CUTOFF",
    )
    expected = {
        item["data_date"]: item["member_sha256"]
        for item in history_receipts
        if item.get("kind") == "SED" and item.get("history_role") not in RANK_ONLY
        and max(first, last_archive + timedelta(days=1)) <= date.fromisoformat(item["data_date"]) <= last
    }
    if not expected:
        return _checked_history([]), expected
    targets = {date.fromisoformat(stamp) for stamp in expected}
    actual, tables = {}, []
    for member in publisher._recent(last, cutoff, after=last_archive, days=targets):
        stamp = member.day.isoformat()
        ref = publisher.morning.reference(member)
        c.require(
            ref["member_sha256"] == expected.get(stamp)
            and publisher.morning.available(member) <= cutoff,
            "DIRT_BODY_LOAD_RUNTIME_SOURCE_DIFFERS",
        )
        actual[stamp] = ref["member_sha256"]
        tables.append(_completed(member))
    c.require(actual == expected, "DIRT_BODY_LOAD_RUNTIME_FORMAL_DAY_MISSING")
    return _checked_history(tables), actual


def _day_number(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype(np.int64)


def _quantile(sorted_values, count, fraction):
    """Linear interpolation over the finite prefix of the sorted rows."""
    position = (count - 1) * fraction
    low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
    row = np.arange(len(count))
    left, right = sorted_values[row, low], sorted_values[row, high]
    return left + (right - left) * (position - low)


def _project_group(target, prior_dates, prior_mass, prior_load):
    target_dates = target["day"].to_numpy()
    end = np.searchsorted(prior_dates, target_dates - LAG_DAYS, side="right")
    indices = end[:, None] - np.arange(1, MAX_RUNS + 1)
    bounded = np.maximum(indices, 0)
    age = target_dates[:, None] - prior_dates[bounded]
    valid = (indices >= 0) & (age <= WINDOW_DAYS)
    mass = np.where(valid, prior_mass[bounded], np.nan)
    load = prior_load[bounded]
    count = valid.sum(axis=1)
    trend, iqr = np.full(len(target), np.nan), np.full(len(target), np.nan)
    support = count >= 3
    if not support.any():
        return trend, iqr
    typical = np.full(len(target), np.nan)
    typical[support] = np.nanmedian(mass[support], axis=1)
    oldest = age[np.arange(len(target)), np.maximum(count - 1, 0)]
    mature = (
        support & (target.ukc_actual_age_days.to_numpy() >= MATURE_AGE_DAYS)
        & (oldest - age[:, 0] >= MIN_MASS_SPAN_DAYS)
        & (age[:, 0] <= MAX_LAST_MASS_AGE_DAYS)
    )
    if mature.any():
        newest, older = np.triu_indices(MAX_RUNS, k=1)
        spans = age[mature][:, older] - age[mature][:, newest]
        differences = mass[mature][:, newest] - mass[mature][:, older]
        slopes = np.full(differences.shape, np.nan)
        np.divide(differences, spans, out=slopes, where=spans > 0)
        trend[mature] = np.nanmedian(slopes, axis=1) * 9000.0 / typical[mature]
    comparable = valid & (load >= 40) & (load <= 70)
    assigned = target.carried_weight.to_numpy()
    ratio_count = comparable.sum(axis=1)
    prior_ratio = (ratio_count >= 3) & (assigned >= 40) & (assigned <= 70)
    if prior_ratio.any():
        ratios = np.full(mass.shape, np.nan)
        np.divide(load, mass, out=ratios, where=comparable)
        sorted_ratios = np.sort(ratios[prior_ratio], axis=1)
        sample_size = ratio_count[prior_ratio]
        median = _quantile(sorted_ratios, sample_size, 0.5)
        width = _quantile(sorted_ratios, sample_size, 0.75) - _quantile(sorted_ratios, sample_size, 0.25)
        iqr[prior_ratio] = (
            (assigned[prior_ratio] / typical[prior_ratio] - median) / np.maximum(width, 0.0025)
        ).clip(-4.0, 4.0)
    return trend, iqr


def project(rows, history):
    """Append the two frozen features. Only the whitelisted pre-race columns participate."""
    cards = rows[CARD_FIELDS].reset_index(drop=True)
    c.require(not cards.duplicated(KEYS).any(), "DIRT_BODY_LOAD_TARGET_KEYS")
    cards = cards.loc[cards.track_code.eq(2)].copy()
    past = history[HISTORY_FIELDS]
    c.require(
        not past.duplicated(["horse_id", "race_date"]).any()
        and pd.to_numeric(past.weight).between(350, 650).all(),
        "DIRT_BODY_LOAD_PAST_SCHEMA",
    )
    cards["day"] = _day_number(cards.race_date)
    past = past.sort_values(["horse_id", "race_date"], ignore_index=True).assign(day=lambda r: _day_number(r.race_date))
    for name in ("carried_weight", "ukc_actual_age_days"):
        cards[name] = pd.to_numeric(cards[name]).to_numpy(dtype=float, na_value=np.nan)
    all_dates = past.day.to_numpy()
    all_mass = pd.to_numeric(past.weight).to_numpy(dtype=float, na_value=np.nan)
    all_load = pd.to_numeric(past.jockey_weight).to_numpy(dtype=float, na_value=np.nan)
    past_horses = past.groupby("horse_id", sort=False).indices
    values = np.full((len(rows), len(FEATURES)), np.nan)
    for horse, target in cards.groupby("horse_id", sort=False):
        if horse in past_horses:
            p = past_horses[horse]
            values[target.index, :] = np.column_stack(
                _project_group(target, all_dates[p], all_mass[p], all_load[p])
            )
    return rows.assign(**dict(zip(FEATURES, values.T, strict=True)))


def assert_boundaries():
    day = date(2024, 7, 1)
    target = pd.DataFrame([[day.isoformat(), "r0", "h0", 1, 2, 56., 2300.]], columns=CARD_FIELDS)
    past = pd.DataFrame(
        [[(day - timedelta(days=ago)).isoformat(), f"r{ago}", "h0", 1, mass, 53.]
         for ago, mass in [(150, 475.), (85, 480.), (45, 490.)]], columns=HISTORY_FIELDS,
    )
    def append(age):
        added = pd.DataFrame([[(day - timedelta(days=age)).isoformat(), f"r{age}", "h0", 1, 550., 65.]],
                             columns=HISTORY_FIELDS)
        return pd.concat([past, added], ignore_index=True)

    original = project(target, past)[list(FEATURES)]
    c.require(original.notna().all().all(), "DIRT_BODY_LOAD_FIXTURE_MUST_HAVE_SIGNAL")
    for prohibited in (0, 6, 366):
        pd.testing.assert_frame_equal(original, project(target, append(prohibited))[list(FEATURES)], check_exact=True)
    boundary = project(target, append(7))[list(FEATURES)]
    c.require(original.ne(boundary).all().all(), "DIRT_BODY_LOAD_DMINUS7_FIXTURE_MUST_CHANGE")
    changed = target.assign(weight=850.0, jockey_weight=68.0, win_odds=1.001, place_odds=323.0)
    pd.testing.assert_frame_equal(original, project(changed, past)[list(FEATURES)], check_exact=True)


def physical_audit(output):
    """Seal source-only coverage and feature design with no holdout scores or fit."""
    from . import stable_goal_annual_dirt_v20_ukc_age as v21

    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    approval = v21.OUT.with_name("stable-goal-dirt-new-ukc-age-july-20261205-v1") / "report.json"
    baseline = v21.flat.production._doc(approval, "report_sha", pins)
    c.require(baseline["report_sha"] == BASELINE_JULY_SHA, "DIRT_BODY_LOAD_V21_BASELINE_SHA")
    audit = v21.OUT.with_name("stable-goal-morning-availability-cycle01-20261204-v1")
    source = v21.flat.production._doc(audit / "inputs.json", "inputs_sha", pins)
    path = audit / "dirt_archive_full.parquet"
    verification = v21.flat._checked_file(path, source["files"][path.name], pins)
    # Real settled 2024 cards only. Neither official outcomes nor current odds are projected.
    frame = pd.read_parquet(verification, columns=[*KEYS, "track_code", "carried_weight", "age"],
                            filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2025-01-01")])
    cards, _, _ = v21.ukc._attach_archival(frame, pins)
    dates = pd.to_datetime(cards.race_date).dt.date
    history, proof = archive_history(dates.min() - timedelta(days=WINDOW_DAYS), dates.max() - timedelta(days=LAG_DAYS))
    c.require(not proof["missing_sed_dates"] and not proof["nonformal_dates"], "DIRT_BODY_LOAD_DEVELOPMENT_SOURCE_GAP")
    assert_boundaries()
    projected = project(cards, history)
    coverage = {name: {
        "runners": int(projected[name].notna().sum()),
        "races": int(projected.loc[projected[name].notna(), "race_id"].nunique()),
        "p10": float(projected[name].quantile(0.1)),
        "p90": float(projected[name].quantile(0.9)),
    } for name in FEATURES}
    return store.write_json("physical-preregistration.json", c.seal({
        "baseline": BASELINE, "baseline_july_sha": BASELINE_JULY_SHA,
        "hypothesis": "Prior older-horse mass trajectory and variance-scaled assigned burden carry additional signal at the dirt foundation beyond exact age",
        "fixed_features": list(FEATURES),
        "history_rules": {"range_inclusive_days_before_forecast": [LAG_DAYS, WINDOW_DAYS],
                          "finished_dirt_runs_max": MAX_RUNS, "body_mass_kg": [350, 650],
                          "historical_and_assigned_carried_kg": [40, 70]},
        "trajectory": {"minimum_measurements": 3, "minimum_age_days": MATURE_AGE_DAYS,
                       "minimum_measurement_span_days": MIN_MASS_SPAN_DAYS,
                       "max_last_measurement_age_days": MAX_LAST_MASS_AGE_DAYS,
                       "formula": "median pairwise slope kg/day × 9000 / own median mass kg"},
        "load_ratio": {"minimum_ratios": 3, "iqr_floor": 0.0025, "clipped_range": [-4, 4],
                       "formula": "(assigned KYI kg / own median mass − median past SED kg per mass) / past IQR"},
        "candidate_holdout_interval_end_exclusive": list(CONFIRMATION),
        "common_corrected_graph_and_roster_pending": True,
        "same_day_sed_or_jra_prices_used": False, "saved_morning_used": False,
        "fits_or_candidate_scores": False,
        "structural_clock_checks": {"D_and_D−6_ignored": True, "D−7_active": True, "D−366_ignored": True,
                                    "target_mass_and_target_odds_mutation_unchanged": True},
        "development_cards_2024": {"runners": len(cards), "races": int(cards.race_id.nunique()),
                                   "days": int(cards.race_date.nunique()), "feature_coverage": coverage},
        "formal_source_proof": proof, "source_pins": pins,
    }, "registration_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(physical_audit(args.output))
