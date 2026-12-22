import datetime

import pytest

from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import (
    make_archive_receipt,
    make_binding,
    make_decoded_row_id,
    make_member_receipt,
)
from tests._jrdb_research179_synth import row


def test_cyb_left_aligned_integer_and_00_do_not_become_missing():
    data = row(
        "CYB",
        {
            "workout_index": "60 ",
            "finish_index": " 58",
            "course_slope": "00",
            "course_wood": "01",
            "quantity_grade": "A",
        },
    )
    got = decode_research_bytes(data, "CYB", data_date=datetime.date(2026, 11, 7))
    values = got.rows[0]["validated_values"]
    assert values["workout_index"] == 60 and values["finish_index"] == 58
    assert values["course_slope"] == 0 and values["course_wood"] == 1
    assert values["course_dirt"] is None
    assert got.rows[0]["field_permissions"]["workout_index"] == "HISTORICAL_ONLY"


def test_cha_unverified_clock_remains_audit_only_and_enum_validation():
    got = decode_research_bytes(
        row("CHA", {"workout_date": "20261104", "ten_raw": "123", "work_kind": "3", "rider": "9"}),
        "CHA",
    )
    item = got.rows[0]
    assert item["validated_values"]["ten_raw"] == 123
    assert item["unit_status"]["ten_raw"] == "UNVERIFIED"
    assert item["field_permissions"]["ten_raw"] == "UNVERIFIED"
    assert item["validated_values"]["rider"] is None
    assert item["field_missing_reasons"]["rider"] == "INVALID"


@pytest.mark.parametrize("kind", ["KYI", "CYB", "CHA", "SKB"])
def test_framing_rejects_bad_row_but_keeps_good_rows(kind):
    raw = row(kind, terminator=b"\n") + b"bad\n"
    result = decode_research_bytes(raw, kind)
    assert len(result.rows) == 1 and len(result.rejected_rows) == 1
    with pytest.raises(ValueError, match="no valid"):
        decode_research_bytes(b"bad\n", kind)


def test_kyi_missing_blinker_is_unknown_and_blood_registration_is_preserved():
    item = decode_research_bytes(row("KYI", {"blood_reg_no": "20123456"}), "KYI").rows[0]
    assert item["validated_values"]["blinker_code"] is None
    assert item["field_missing_reasons"]["blinker_code"] == "UNKNOWN"
    assert item["validated_values"]["blood_reg_no"] == "20123456"


def test_receipts_keep_archive_members_reobservations_and_kyi_bindings_distinct():
    a = make_archive_receipt(
        b"invented archive", source_url_sha256="a" * 64, fetched_at="2026-11-01T12:00:00+00:00"
    )
    later = make_archive_receipt(
        b"invented archive", source_url_sha256="a" * 64, fetched_at="2026-11-02T12:00:00+00:00"
    )
    m1 = make_member_receipt(a, "CHA261107.txt", b"one", kind="CHA", data_date="2026-11-07")
    m2 = make_member_receipt(a, "CHA261108.txt", b"two", kind="CHA", data_date="2026-11-08")
    assert a["archive_sha256"] == later["archive_sha256"]
    assert a["receipt_id"] != later["receipt_id"]
    d1 = make_decoded_row_id(m1["member_sha256"], 1, "b" * 64)
    d2 = make_decoded_row_id(m2["member_sha256"], 1, "b" * 64)
    assert d1 != d2
    b1 = make_binding(m1, {"decoded_row_id": d1}, selected_kyi_member_sha="c" * 64)
    b2 = make_binding(m1, {"decoded_row_id": d1}, selected_kyi_member_sha="d" * 64)
    assert b1["observation_id"] != b2["observation_id"]
    assert b1["evidence_class"] == "HISTORICAL_REVISED"


def test_changed_codebook_cannot_reuse_a_decoded_row_identity():
    raw = row("KYI", {"transport_code": "1"})
    unknown = decode_research_bytes(raw, "KYI").rows[0]
    known = decode_research_bytes(raw, "KYI", codebooks={"transport_code": {"1", "2"}}).rows[0]
    assert unknown["decoded_row_id"] != known["decoded_row_id"]
    assert unknown["validated_values"]["transport_code"] is None
    assert known["validated_values"]["transport_code"] == "1"


def test_yearly_member_and_legacy_unknown_receipt_cannot_become_original():
    for variant in ("archive", "unknown"):
        parent = make_archive_receipt(
            b"invented",
            source_url_sha256="a" * 64,
            fetched_at="2026-11-07T12:00:00Z",
            requested_variant=variant,
        )
        member = make_member_receipt(
            parent, "CHA261108.txt", b"member", kind="CHA", data_date="2026-11-08"
        )
        assert member["edition"] != "daily"
        with pytest.raises(ValueError, match="cannot be original"):
            make_binding(
                member,
                {"decoded_row_id": "b" * 64},
                selected_kyi_member_sha="c" * 64,
                evidence_class="ORIGINAL_OBSERVED",
                ready_at="2026-11-07T13:00:00Z",
            )


@pytest.mark.parametrize(
    "requested_date,matched", [(None, None), ("2026-11-07", False), ("2026-11-08", True)]
)
def test_original_daily_requires_explicit_exact_target_correspondence(requested_date, matched):
    parent = make_archive_receipt(
        b"invented",
        source_url_sha256="a" * 64,
        fetched_at="2026-11-07T12:00:00Z",
        requested_variant="daily",
        requested_kind="CHA",
        requested_date=requested_date,
    )
    member = make_member_receipt(
        parent, "CHA261108.txt", b"member", kind="CHA", data_date="2026-11-08"
    )
    assert member["target_match"] is matched
    kwargs = dict(
        selected_kyi_member_sha="c" * 64,
        evidence_class="ORIGINAL_OBSERVED",
        ready_at="2026-11-07T13:00:00Z",
    )
    if matched:
        assert (
            make_binding(member, {"decoded_row_id": "b" * 64}, **kwargs)["evidence_class"]
            == "ORIGINAL_OBSERVED"
        )
    else:
        with pytest.raises(ValueError, match="correspondence"):
            make_binding(member, {"decoded_row_id": "b" * 64}, **kwargs)
