import numpy as np
import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179.records import (
    ArchiveReceipt,
    ContractError,
    DecodedRow,
    EvidenceClass,
    MemberReceipt,
    ObservationBinding,
    aware_utc,
    canonical_frame_sha,
    identity_sha,
)

SHA = "a" * 64


def test_aware_only_and_canonical_identity():
    with pytest.raises(ContractError):
        aware_utc("2026-11-01T09:00:00")
    assert aware_utc("2026-11-01T09:00:00+09:00").hour == 0
    assert identity_sha({"a": 1, "b": 2}) == identity_sha({"b": 2, "a": 1})
    with pytest.raises(ContractError):
        identity_sha({"bad": float("nan")})


def test_decode_identity_does_not_replace_observation():
    row = DecodedRow(SHA, 1, "b" * 64, "202605050101", 1)
    other_day = DecodedRow("c" * 64, 1, "b" * 64, "202605050102", 1)
    assert row.decoded_row_id != other_day.decoded_row_id
    a = ObservationBinding(
        "receipt-1",
        row.decoded_row_id,
        SHA,
        "2021100001",
        "2026-11-01T00:00:00Z",
        "2026-11-01T00:01:00Z",
    )
    b = ObservationBinding(
        "receipt-2",
        row.decoded_row_id,
        SHA,
        "2021100001",
        "2026-11-02T00:00:00Z",
        "2026-11-02T00:01:00Z",
    )
    assert a.observation_id != b.observation_id
    assert a.evidence_class == EvidenceClass.UNKNOWN


def test_archive_and_member_are_separate():
    archive = ArchiveReceipt("receipt", SHA, "b" * 64, "2026-11-01T00:00:00Z")
    member = MemberReceipt(
        "member", archive.receipt_id, SHA, "c" * 64, "KYI261101.txt", "KYI", "2026-11-01"
    )
    assert member.archive_sha256 != member.member_sha256
    with pytest.raises(ContractError):
        DecodedRow(SHA, 1, SHA, "wrong", 1)


def test_frame_identity_is_semantic_and_missing_is_not_zero():
    frame = pd.DataFrame(
        {"race_id": ["2", "1"], "horse_number": [1, 1], "value": [float("nan"), 2.0]}
    )
    assert canonical_frame_sha(frame) == canonical_frame_sha(frame.iloc[::-1])
    changed = frame.fillna(0)
    assert canonical_frame_sha(changed) != canonical_frame_sha(frame)


def test_frame_identity_handles_arrays_and_nested_missing_without_array_truth():
    array = pd.DataFrame({"nested": [np.array([1.0, np.nan]), {"v": np.array([2.0, 3.0])}]})
    lists = pd.DataFrame({"nested": [[1.0, None], {"v": [2.0, 3.0]}]})
    assert canonical_frame_sha(array) == canonical_frame_sha(lists)
    assert identity_sha(np.array([1, 2])) == identity_sha([1, 2])
    assert canonical_frame_sha(pd.DataFrame({"v": [{"x": None}]})) != canonical_frame_sha(
        pd.DataFrame({"v": [{}]})
    )
