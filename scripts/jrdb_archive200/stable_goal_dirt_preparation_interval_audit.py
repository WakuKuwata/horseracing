"""Audit signed stable-entry dates and exact earlier starts for a dirt feature study."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.research179 import layouts
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_ukc_age_july as native
from . import stable_goal_dirt_new_connection_history as signed

c, flat, fitting, publisher = signed.c, signed.flat, signed.fitting, native.publisher
KEYS = signed.KEYS
OUT = signed.OUT.with_name("stable-goal-dirt-preparation-interval-audit-20261205-v1")
LAYOUT = layouts.research_layout("KYI")
FIELDS = {f.name: f for f in LAYOUT.fields}
LAG = 7
YEARS = ("2024", "2025")
DATED = ("entry_date", "starts_since_entry", "provided_stable_days")


def _decode(member, horses):
    data_day = member.day
    matched = []
    records, bad, _ = split_records(member.raw, LAYOUT.record_length - 2)
    c.require(not bad and records, "DIRT_PREPARATION_KYI_FRAMING")
    for line, _, raw in records:
        ident = race_id_from_key(raw[:8].decode("ascii"), file_year=data_day.year)
        if ident is None:
            continue
        son = horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=data_day.year
        )
        number = int(raw[8:10])
        key = (ident, son, number)
        if key not in horses:
            continue
        values = []
        for name in DATED:
            try:
                values.append(decode_field(raw, FIELDS[name], line))
            except JrdbDecodeError:
                values.append(None)
        matched.append((data_day.isoformat(), *key, *values))
    block = pd.DataFrame(matched, columns=[*KEYS, *DATED])
    c.require(not block.duplicated(KEYS).any(), "DIRT_PREPARATION_KYI_RUNNER_DUPLICATE")
    return block


def _attach_archival(rows, pins):
    ld = publisher.long_dataset
    begin, end = map(date.fromisoformat, (rows.race_date.min(), rows.race_date.max()))
    common, proof = ld._inventory(c.ROOT, begin, end)
    signed_release = flat.production._doc(
        flat.refinement.RELEASE / "manifest.json", "release_sha", pins
    )
    c.require(signed_release["archive"] == proof, "DIRT_PREPARATION_KYI_ORIGINAL_SCOPE")
    index = c.ROOT / proof["path"]
    flat._checked_file(index, proof["sha256"], pins)
    flat._checked_file(
        index.with_name("qualification.final.json"), proof["qualification_sha256"], pins
    )
    members, results, missing = {}, [], []
    for stamp, field in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        ref = ld._single(common.get(day, {}), "KYI")
        if ref is None:
            missing.append(stamp)
            continue
        member = ld._member(c.ROOT, ref, day)
        keys = set(field[list(KEYS[1:])].itertuples(index=False, name=None))
        results.append(_decode(member, keys))
        members[stamp] = publisher.morning.reference(member)["member_sha256"]
    sources = pd.concat(results, ignore_index=True)
    projected = rows.merge(
        sources.assign(exact_kyi_key=True), on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        projected[KEYS], rows[KEYS], check_exact=True, check_dtype=False
    )
    return projected, members, missing


def _previous(cases, pins):
    base = flat.refinement.RELEASE
    signed_release = flat.production._doc(base / "manifest.json", "release_sha", pins)
    receipt = flat.production._doc(base / "previous-runs.json", "previous_sha", pins)
    c.require(
        receipt["release_sha"] == signed_release["release_sha"],
        "DIRT_PREPARATION_PRIOR_STABLE_RELEASE",
    )
    path = flat._checked_file(
        base / receipt["file"]["path"], receipt["file"]["sha256"], pins
    )
    history = pd.read_parquet(
        path, columns=[*KEYS, "status"], filters=[("race_date", "<", "2026-01-01")]
    )
    history = history.loc[history.horse_id.isin(cases.horse_id)]
    c.require(
        not history.duplicated(KEYS).any()
        and history.status.isin(("finished", "stopped", "disqualified")).all(),
        "DIRT_PREPARATION_PRIOR_OFFICIAL_KEYS",
    )
    history = history.sort_values([*KEYS], kind="stable")
    # Existing publisher breaks true same-day ties by race identifier. Withhold
    # ambiguous histories for this feature even when its existing gap matches.
    multiple = history.duplicated(["race_date", "horse_id"], keep=False)
    previous = history.assign(_ambiguous=multiple).drop_duplicates(
        ["race_date", "horse_id"], keep="last"
    )
    previous = previous[[*KEYS, "_ambiguous"]].rename(
        columns={
            "race_date": "signed_previous_day",
            "race_id": "signed_previous_race",
            "horse_number": "signed_previous_number",
        }
    )
    previous = previous.assign(_prior_time=pd.to_datetime(previous.signed_previous_day))
    ordered = cases.assign(
        _asof_day=pd.to_datetime(cases.race_date) - pd.Timedelta(days=LAG)
    )
    indexed = pd.merge_asof(
        ordered.sort_values("_asof_day", kind="stable"),
        previous.sort_values("_prior_time", kind="stable"),
        left_on="_asof_day",
        right_on="_prior_time",
        by="horse_id",
        direction="backward",
    )
    date_gap = (pd.to_datetime(indexed.race_date) - indexed._prior_time).dt.days
    matched = (
        indexed.previous_days_ago.notna()
        & date_gap.notna()
        & indexed.previous_days_ago.eq(date_gap).fillna(False)
    )
    traced = matched & ~indexed._ambiguous.eq(True)
    c.require(date_gap.dropna().ge(LAG).all(), "DIRT_PREPARATION_PRIOR_RACE_FUTURE")
    indexed = indexed.assign(signed_previous_date_key_matches=traced)
    return flat._order(indexed), receipt["previous_sha"]


def _features(rows, trusted_gap):
    entered = pd.to_datetime(rows.entry_date, errors="coerce")
    today = pd.to_datetime(rows.race_date)
    days = (today - entered).dt.days
    gap = pd.to_numeric(rows.previous_days_ago, errors="coerce")
    nth = pd.to_numeric(rows.starts_since_entry, errors="coerce")
    has_cycle = days.gt(0) & days.le(730) & nth.between(1, 99)
    valid = has_cycle & trusted_gap & gap.ge(LAG) & days.lt(gap) & nth.eq(1)
    days_since_entry = days.where(valid).astype(float)
    in_stable = days_since_entry / gap.where(gap.gt(0))
    return (
        rows.assign(
            entry_days_after_known_previous_start=days_since_entry,
            stable_preparation_fraction=in_stable,
        ),
        has_cycle,
        valid,
    )


def _census(rows, anchor, valid):
    matched = rows.exact_kyi_key.eq(True)
    past = rows.signed_previous_date_key_matches
    date_value = pd.to_datetime(rows.entry_date, errors="coerce")
    race_day = pd.to_datetime(rows.race_date)
    date_delta = (race_day - date_value).dt.days
    provided = pd.to_numeric(rows.provided_stable_days, errors="coerce")
    both_dates = anchor & provided.between(0, 999)
    initial = pd.to_numeric(rows.starts_since_entry, errors="coerce").eq(1)
    return {
        "field_runners": len(rows),
        "field_races": rows.race_id.nunique(),
        "available_complete_key_runners": int(matched.sum()),
        "documented_past_stable_entry_and_valid_nth_runners": int(anchor.sum()),
        "certified_preceding_start_available_runners": int(past.sum()),
        "same_day_entry_date": int(date_delta.eq(0).sum()),
        "future_entry_date": int(date_delta.lt(0).sum()),
        "first_start_after_entry_with_both_dates": int((anchor & initial & past).sum()),
        "entry_strictly_between_previous_start_and_target": int(valid.sum()),
        "races_with_at_least_one_eligible_runner": rows.loc[valid, "race_id"].nunique(),
        "eligible_runner_share": float(valid.mean()),
        "provided_days_comparison_runners": int(both_dates.sum()),
        "provided_and_computed_equal_when_both_filled": int(
            (both_dates & provided.eq(date_delta)).sum()
        ),
        "eligible_stable_days_p10_p50_p90": [
            float(x)
            for x in rows.loc[valid, "entry_days_after_known_previous_start"].quantile(
                [0.10, 0.50, 0.90]
            )
        ]
        if valid.any()
        else [],
        "eligible_fraction_p10_p50_p90": [
            float(x)
            for x in rows.loc[valid, "stable_preparation_fraction"].quantile(
                [0.10, 0.50, 0.90]
            )
        ]
        if valid.any()
        else [],
    }


def _native(pins):
    day = native.TECH_DAY
    cutoff = publisher.morning_cutoff(day)
    originals = native.INFERENCE.collector._members(day, cutoff)
    card, _ = native._native_program(day, cutoff, originals)
    member = originals["KYI"]
    available = publisher.morning.available(member)
    c.require(
        available <= cutoff
        and member.day == day
        and member.kind == "KYI"
        and member.variant == "morning",
        "DIRT_PREPARATION_NATIVE_ACTUAL_KYI_AVAILABLE",
    )
    path = flat.refinement.RELEASE / "manifest.json"
    manifest = flat.production._doc(path, "release_sha", pins)
    card, prior_receipts, previous_sha, _ = publisher._history_with_form(
        manifest, path, card, day, cutoff
    )
    keys = set(card[list(KEYS[1:])].itertuples(index=False, name=None))
    facts = _decode(member, keys)
    joined = card.merge(
        facts.assign(exact_kyi_key=True), on=KEYS, how="left", validate="one_to_one"
    )
    # This is the publisher's already verified strict D−7 latest known prior start.
    # The separate retrospective audit proves physical match against prior run rows.
    joined["signed_previous_date_key_matches"] = joined.previous_days_ago.ge(
        LAG
    ).fillna(False)
    c.require(
        not set(signed.LABELS).intersection(joined)
        and joined.previous_days_ago.dropna().ge(LAG).all(),
        "DIRT_PREPARATION_NATIVE_NO_LABEL_OR_SHORT_GAP",
    )
    projected, anchor, valid = _features(
        joined, joined.signed_previous_date_key_matches
    )
    after, _, _ = _features(
        joined.assign(**signed.parent.ODDS_PROBES),
        joined.signed_previous_date_key_matches,
    )
    for name in (
        "entry_days_after_known_previous_start",
        "stable_preparation_fraction",
    ):
        pd.testing.assert_series_equal(after[name], projected[name], check_exact=True)
    return {
        "cutoff": cutoff.isoformat(),
        "KYI": publisher.morning.reference(member),
        "publisher_archival_previous_sha": previous_sha,
        "latest_prior_approved_date": max(ref["data_date"] for ref in prior_receipts),
        "previous_start_basis": "Publisher's strict date-lagged previous_days_ago derived from verified as-of sources. Independently matched physical prior-run keys are checked in the archival 2024/2025 comparison.",
        "counts": _census(projected, anchor, valid),
        "same_day_JRA_quote_mutation_bitwise": True,
        "uses_saved_scores_or_target_outcomes": False,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (layouts, signed, fitting, native, publisher)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read = flat.production._doc
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "dirt_archive_full.parquet"
    path = flat._checked_file(fitting.OUT / name, source["files"][name], pins)
    selected = pd.read_parquet(
        path,
        columns=[*KEYS, "previous_days_ago"],
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2026-01-01")],
    )
    target = flat._order(selected)
    dated, originals, missing = _attach_archival(target, pins)
    joined, old_receipt = _previous(dated, pins)
    projected, anchor, valid = _features(
        joined, joined.signed_previous_date_key_matches
    )
    statistics = {}
    for year, rows in projected.groupby(projected.race_date.str[:4], sort=True):
        statistics[year] = _census(rows, anchor.loc[rows.index], valid.loc[rows.index])
    proof = c.seal(
        {
            "intended_gate": "Verified dated KYI 11a stable entry, documented first start since entry, prior official signed runner-key date matching the existing D−7 gap, and entry strictly after that prior start and before the target date. Fraction divides documented stable days by known inter-start days. Withhold blanks, uncertain starts and inconsistent dates.",
            "intended_numeric_predictors": [
                "entry_days_after_known_previous_start",
                "stable_preparation_fraction",
            ],
            "variant_rationale": "Older broad M1 included stable days and a layoff-threshold interaction on an older baseline. This mechanism conditions on an actual entry between two starts, uses normalized elapsed-time proportion, and exposes a different contrast from past comeback outcomes.",
            "modern_period_for_source_coverage_only": list(YEARS),
            "archived_KYI_date_member_hashes": originals,
            "missing_archived_KYI_dates": missing,
            "signed_official_prior_runs_sha": old_receipt,
            "archived_reconstructed_not_verified_original_publication_times": True,
            "source_coverage": statistics,
            "native_09_jst_label_free": _native(pins),
            "used_current_target_result_or_probability_loss": False,
            "actual_model_fits": 0,
            "source_pins": dict(pins),
        },
        "audit_sha",
    )
    return store.write_json("coverage-audit.json", proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output), flush=True)
