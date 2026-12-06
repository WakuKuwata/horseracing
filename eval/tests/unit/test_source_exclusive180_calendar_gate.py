"""Activation requires actual scheduled race proof, never fabricated weekdays."""

import datetime as dt

import pytest

from horseracing_eval import source_exclusive180 as C


def seal(value):
    value["activation_sha"] = C.digest({k: v for k, v in value.items() if k != "activation_sha"})
    return value


def fixture():
    policy = dict(
        source_contract_version=C.VERSION,
        allowed_sources=["jrdb", "jra_official"],
        netkeiba_enabled=False,
        jrdb_enabled=True,
        near_post_source="jra_official",
        jrdb_interval_seconds=5,
        jra_official_interval_seconds=10,
    )
    first, last = dt.date(2026, 11, 1), dt.date(2026, 12, 31)
    schedule = {f"2026-11-{n:02d}": ["03", "05", "08"] for n in [14, 15, 21, 22, 23, 28, 29]}
    days = []
    for n in range((last - first).days + 1):
        day = (first + dt.timedelta(days=n)).isoformat()
        venues = schedule.get(day, [])
        days.append(
            dict(
                day=day,
                venues=venues,
                state="scheduled" if venues else "closed",
                raw_sha256="b" * 64,
                evidence_ref="invented source cell",
            )
        )
    calendar = dict(
        status="OFFICIAL_CALENDAR_VERIFIED",
        source="jra_official",
        source_contract_version=C.VERSION,
        source_contract_sha=C.CONTRACT_SHA,
        coverage_from=first.isoformat(),
        coverage_through=last.isoformat(),
        venues_by_day=schedule,
        raw_files=[dict(path="/invented/calendar.pdf", sha256="b" * 64, source="jra_official")],
        calendar_day_proof=dict(
            status="COMPLETE", basis="OFFICIAL_SOURCE_CELLS", unknown_days=[], days=days
        ),
    )
    calendar["receipt_sha"] = C.digest(calendar)
    coverage = []
    for day, nichime in [("2026-11-14", 3), ("2026-11-15", 4)]:
        for venue in ["03", "05", "08"]:
            for race in range(1, 13):
                coverage.append(
                    dict(
                        race_id=f"2026{venue}03{nichime:02d}{race:02d}",
                        day=day,
                        state="published",
                        expected_entries=10,
                        observed_entries=10,
                    )
                )
    quality = dict(
        status="PASS",
        source_contract_sha=C.CONTRACT_SHA,
        source_contract_version=C.VERSION,
        registration_sha="r" * 64,
    )
    value = dict(
        status="ACTIVE",
        source_contract_sha=C.CONTRACT_SHA,
        source_contract_version=C.VERSION,
        legacy_model_fallback_allowed=False,
        registration_sha=quality["registration_sha"],
        quality_file_sha="a" * 64,
        model_year=2026,
        serving_from="2026-11-09",
        serving_through="2026-12-31",
        official_calendar=calendar,
        history_watermark=dict(
            status="NATIVE_HISTORY_COMPLETE",
            source_contract_sha=C.CONTRACT_SHA,
            unexplained_races=0,
            base_through="2026-11-08",
            history_days=["2026-11-14", "2026-11-15"],
            race_coverage=coverage,
        ),
    )
    return seal(value), policy, quality


def validate(value, policy, quality, day=dt.date(2026, 11, 21)):
    return C.validate_activation(
        value, policy=policy, quality=quality, quality_file_sha="a" * 64, day=day
    )


def test_nov21_needs_only_actual_previous_scheduled_days():
    value, policy, quality = fixture()
    assert validate(value, policy, quality) is value
    assert value["history_watermark"]["history_days"] == ["2026-11-14", "2026-11-15"]


def test_nov22_refuses_missing_nov21_results():
    value, policy, quality = fixture()
    with pytest.raises(ValueError, match="SCHEDULED_HISTORY_MISSING"):
        validate(value, policy, quality, dt.date(2026, 11, 22))


@pytest.mark.parametrize(
    "mutation",
    [
        "venue",
        "one_race",
        "duplicate",
        "state",
        "counts",
        "wrong_year",
        "noncanonical",
        "mixed_meeting",
        "observed_float",
        "observed_bool",
    ],
)
def test_incomplete_or_inconsistent_race_proof_refuses(mutation):
    value, policy, quality = fixture()
    wm = value["history_watermark"]
    rows = wm["race_coverage"]
    if mutation == "venue":
        wm["race_coverage"] = [
            r for r in rows if not (r["day"] == "2026-11-14" and r["race_id"][4:6] == "03")
        ]
    elif mutation == "one_race":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(dict(rows[0]))
    elif mutation == "state":
        rows[0]["state"] = "cancelled"
    elif mutation == "counts":
        rows[0]["observed_entries"] = 9
    elif mutation == "wrong_year":
        for r in rows:
            r["race_id"] = "2025" + r["race_id"][4:]
    elif mutation == "noncanonical":
        for r in rows:
            r["race_id"] = "year" + r["race_id"][4:]
    elif mutation == "mixed_meeting":
        rows[0]["race_id"] = rows[0]["race_id"][:6] + "04" + rows[0]["race_id"][8:]
    elif mutation == "observed_float":
        rows[0]["observed_entries"] = 10.0
    else:
        rows[0].update(expected_entries=1, observed_entries=True)
    seal(value)
    with pytest.raises(ValueError):
        validate(value, policy, quality)


def test_explicit_obstacle_scope_exclusion_closes_a_race():
    value, policy, quality = fixture()
    value["history_watermark"]["race_coverage"][0]["state"] = "excluded_obstacle_scope"
    assert validate(seal(value), policy, quality) is value


@pytest.mark.parametrize(
    "mutation",
    [
        "calendar_missing",
        "calendar_unknown",
        "calendar_cell_missing",
        "calendar_gap",
        "day_not_listed",
    ],
)
def test_complete_calendar_and_history_day_membership_required(mutation):
    value, policy, quality = fixture()
    cal = value["official_calendar"]
    if mutation == "calendar_missing":
        value["official_calendar"] = None
    elif mutation == "calendar_unknown":
        cal["calendar_day_proof"]["unknown_days"] = ["2026-11-20"]
    elif mutation == "calendar_cell_missing":
        cal["calendar_day_proof"]["days"].pop()
    elif mutation == "calendar_gap":
        cal["coverage_through"] = "2026-11-19"
    else:
        value["history_watermark"]["history_days"] = ["2026-11-14"]
    if value.get("official_calendar"):
        cal["receipt_sha"] = C.digest({k: v for k, v in cal.items() if k != "receipt_sha"})
    with pytest.raises(ValueError):
        validate(seal(value), policy, quality)


@pytest.mark.parametrize(
    "mutation",
    [
        "activation_none",
        "quality_none",
        "policy_none",
        "watermark_none",
        "coverage_none",
        "coverage_row_none",
        "coverage_row_list",
        "race_id_list",
        "history_days_none",
        "history_days_mapping",
        "expected_none",
        "observed_none",
    ],
)
def test_malformed_metadata_raises_typed_value_error(mutation):
    value, policy, quality = fixture()
    wm = value["history_watermark"]
    if mutation == "activation_none":
        value = None
    elif mutation == "quality_none":
        quality = None
    elif mutation == "policy_none":
        policy = None
    elif mutation == "watermark_none":
        value["history_watermark"] = None
    elif mutation == "coverage_none":
        wm["race_coverage"] = None
    elif mutation == "coverage_row_none":
        wm["race_coverage"][0] = None
    elif mutation == "coverage_row_list":
        wm["race_coverage"][0] = []
    elif mutation == "race_id_list":
        wm["race_coverage"][0]["race_id"] = []
    elif mutation == "history_days_none":
        wm["history_days"] = None
    elif mutation == "history_days_mapping":
        wm["history_days"] = {"2026-11-14": True, "2026-11-15": True}
    elif mutation == "expected_none":
        wm["race_coverage"][0]["expected_entries"] = None
    else:
        wm["race_coverage"][0]["observed_entries"] = None
    if value is not None:
        seal(value)
    with pytest.raises(ValueError):
        validate(value, policy, quality)
