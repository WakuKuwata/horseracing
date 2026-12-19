"""Native projection uses only pinned frames and per-column source receipts."""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from horseracing_live import source_exclusive180 as L
from horseracing_training.source_exclusive180.dataset import NativeDataset, native_frame_sha

DAY = dt.date(2026, 11, 21)
CUTOFF = dt.datetime(2026, 11, 21, 9, 57, tzinfo=L.JST)
RID = "202605050101"
ROOT = Path(__file__).resolve().parents[3]
POLICY = json.loads((ROOT / "config/source-exclusive180.json").read_bytes())


@pytest.fixture
def data():
    history_row = {c: None for c in L.RAW_COLUMNS}
    history_row.update(
        race_id="202605040101",
        horse_id="2023100001",
        horse_number=1,
        race_date=pd.Timestamp("2026-11-08"),
        running_style="2",
        sire_line="1104",
        damsire_line="1102",
        jockey_id="jrdb:jockey:00123",
        trainer_id="jrdb:trainer:00456",
        odds=4.0,
        result_status="finished",
        finish_order=1,
    )
    raw = pd.DataFrame([history_row])
    history = NativeDataset(
        raw,
        pd.DataFrame(),
        pd.DataFrame(),
        {
            "source_contract_version": L.VERSION,
            "source_contract_sha": L.CONTRACT_SHA,
            "status": "DATA_READY",
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": native_frame_sha(raw),
        },
    )
    native = []
    for n in (1, 2):
        row = {c: None for c in L.JRDB_COLUMNS}
        row.update(
            race_id=RID,
            horse_id=f"202310000{n}",
            horse_number=n,
            race_date=DAY.isoformat(),
            frame=1,
            sex="牡",
            age=3,
            jockey_weight=55.0,
            venue_code="05",
            race_number=1,
            distance=1600,
            track_type="芝",
            race_class="1勝",
            sire_line="1104",
            damsire_line="1102",
            jockey_id="jrdb:jockey:00123",
            trainer_id="jrdb:trainer:00456",
            post_time="2026-11-21T10:00:00+09:00",
            entry_status="started",
        )
        native.append(row)
    entry = {
        "source_contract_version": L.VERSION,
        "source_contract_sha": L.CONTRACT_SHA,
        "status": "STAGED",
        "decode_profile": "jrdb_canonical",
        "legacy_mapping_dependency": False,
        "horse_master_used_as_identity_only": True,
        "day": DAY.isoformat(),
        "entries": 2,
        "races": 1,
        "raw_sha256": {"BAC": "a" * 64, "KYI": "b" * 64, "UKC": "c" * 64},
        "observed_at": "2026-11-20T20:00:00+09:00",
        "native_rows": native,
    }
    receipts = []
    for kind in ("header", "odds", "changes"):
        receipt = {
            "source_contract_version": L.VERSION,
            "source_contract_sha": L.CONTRACT_SHA,
            "source": "jra_official",
            "race_id": RID,
            "race_date": DAY.isoformat(),
            "kind": kind,
            "source_url": "https://www.jra.go.jp/JRADB/accessD.html",
            "body_sha256": "d" * 64,
            "observed_at": (CUTOFF - dt.timedelta(seconds=10)).isoformat(),
            "rows": [],
        }
        if kind == "odds":
            receipt["official_at"] = (CUTOFF - dt.timedelta(seconds=15)).isoformat()
        if kind == "changes":
            receipt["person_changes_state"] = "none"
        for n in (1, 2):
            values = {
                "header": {
                    "post_time": "2026-11-21T10:00:00+09:00",
                    "going": "良",
                    "weather": "晴",
                },
                "odds": {"odds": 2.0 + n},
                "changes": {"entry_status": "started"},
            }[kind]
            receipt["rows"].append(
                {"horse_id": f"202310000{n}", "horse_number": n, "values": values}
            )
        receipts.append(receipt)
    return history, entry, receipts


def project(data, **kwargs):
    history, entry, receipts = data
    values = dict(
        entry_receipt=entry,
        expected_entry_receipt_sha=L.identity_sha(entry),
        official_receipts=receipts,
        expected_official_receipt_shas=[L.identity_sha(r) for r in receipts],
        expected_history_sha=history.audit["raw_rows_sha"],
        day=DAY,
        cutoff=CUTOFF,
        policy=POLICY,
    )
    values.update(kwargs)
    return L.build_native_live_projection(history, **values)


def test_pure_projection_reads_no_business_db_or_network_and_preserves_history(data, monkeypatch):
    import socket
    import sqlalchemy

    def forbidden(*a, **k):
        pytest.fail("forbidden IO")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(sqlalchemy, "create_engine", forbidden)
    original = data[0].raw_rows.copy(deep=True)
    result = project(data)
    assert L.validate_native_live_projection(result) is result
    assert result.audit["status"] == "NATIVE_LIVE_READY"
    assert len(result.raw_rows) == 3 and len(result.current_rows) == 2
    assert set(result.current_rows.jockey_id) == {"jrdb:jockey:00123"}
    assert (
        result.current_rows.popularity.isna().all()
        and result.current_rows.running_style.isna().all()
    )
    assert (
        result.current_rows[["finish_order", "result_status", "last_3f", "margin_sec"]]
        .isna()
        .all()
        .all()
    )
    assert result.audit["business_db_reads"] == result.audit["requests_sent"] == 0
    pd.testing.assert_frame_equal(data[0].raw_rows, original)
    proof = result.field_evidence
    assert set(proof[proof.column == "odds"].source) == {"jra_official"}
    assert set(proof[proof.column == "sire_line"].body_sha256) == {"c" * 64}


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("header", "OFFICIAL_HEADER_OR_STATUS_PROOF_MISSING"),
        ("changes", "OFFICIAL_HEADER_OR_STATUS_PROOF_MISSING"),
        ("odds", "LIVE_ODDS_PROOF_MISSING"),
    ],
)
def test_missing_official_input_refuses_without_db_fallback(data, kind, reason):
    data[2][:] = [r for r in data[2] if r["kind"] != kind]
    with pytest.raises(L.ProjectionNotReady, match=reason):
        project(data)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("source", "netkeiba", "OFFICIAL_SOURCE_REQUIRED"),
        ("source_url", "https://race.netkeiba.com/x", "OFFICIAL_ORIGIN_REQUIRED"),
        ("body_sha256", "unproved", "OFFICIAL_BODY_SHA_REQUIRED"),
        ("race_date", "2026-11-20", "OFFICIAL_RECEIPT_SCOPE_DIFFERS"),
        ("observed_at", "2026-11-21T09:58:00+09:00", "OFFICIAL_OBSERVATION_OUTSIDE_CUTOFF"),
    ],
)
def test_official_origin_and_clock_require_proof(data, field, value, reason):
    data[2][0][field] = value
    with pytest.raises(L.ProjectionNotReady, match=reason):
        project(data)


def test_pinned_receipts_and_history_cannot_change(data):
    with pytest.raises(L.ProjectionNotReady, match="PINNED_RECEIPT_CHANGED"):
        project(data, expected_entry_receipt_sha="0" * 64)
    data[0].raw_rows.loc[0, "odds"] = 99.0
    with pytest.raises(L.ProjectionNotReady, match="PINNED_HISTORY_CHANGED"):
        project(data)


@pytest.mark.parametrize(
    "column,value", [("jockey_id", "01234"), ("sire_line", "旧系統"), ("running_style", "逃げ")]
)
def test_native_categories_cannot_fall_back_to_legacy_values(data, column, value):
    data[1]["native_rows"][0][column] = value
    with pytest.raises(L.ProjectionNotReady, match="NON_NATIVE"):
        project(data)


def test_result_columns_and_official_person_mapping_are_not_silently_adopted(data):
    data[2][2]["rows"][0]["values"]["finish_order"] = 1
    with pytest.raises(L.ProjectionNotReady, match="OFFICIAL_COLUMN_NOT_ALLOWED"):
        project(data)
    del data[2][2]["rows"][0]["values"]["finish_order"]
    data[2][2]["person_changes_state"] = "unresolved"
    with pytest.raises(L.ProjectionNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
        project(data)


def test_quote_age_limit_is_optional_and_final_odds_are_rejected(data):
    data[2][1]["observed_at"] = "2026-11-21T09:56:00+09:00"
    data[2][1]["official_at"] = "2026-11-21T09:55:00+09:00"
    assert not project(data).current_rows.empty
    with pytest.raises(L.ProjectionNotReady, match="LIVE_QUOTE_TIME_INVALID"):
        project(data, max_odds_age_seconds=30)
    data[2][1]["official_at"] = None
    with pytest.raises(L.ProjectionNotReady, match="AWARE_RECEIPT_TIME_REQUIRED"):
        project(data)


def test_unverified_jockey_cannot_replace_native_id(data):
    data[2][2]["rows"][0]["values"]["jockey_id"] = "jrdb:jockey:10620"
    with pytest.raises(L.ProjectionNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
        project(data)


def test_official_whole_field_is_required(data):
    data[2][1]["rows"].pop()
    with pytest.raises(L.ProjectionNotReady, match="OFFICIAL_WHOLE_FIELD_DIFFERS"):
        project(data)


def test_cancelled_horse_stays_in_scope_proof_but_not_model_rows(data):
    data[2][2]["rows"][1]["values"]["entry_status"] = "cancelled"
    data[2][1]["rows"][1]["values"]["odds"] = None
    result = project(data)
    assert result.audit["whole_field_entries"] == 2 and result.audit["active_entries"] == 1
    assert result.current_rows.horse_number.tolist() == [1]


def test_latest_official_column_wins_independently_of_receipt_order(data):
    newer = copy.deepcopy(data[2][1])
    newer["observed_at"] = (CUTOFF - dt.timedelta(seconds=5)).isoformat()
    newer["rows"][0]["values"]["odds"] = 8.0
    data[2].insert(0, newer)
    result = project(data)
    assert result.current_rows.iloc[0].odds == 8.0


def test_header_disagreement_and_started_race_refuse(data):
    data[2][0]["rows"][0]["values"]["going"] = "重"
    with pytest.raises(L.ProjectionNotReady, match="RACE_HEADER_INCONSISTENT"):
        project(data)
    data[2][0]["rows"][1]["values"]["going"] = "重"
    for item in data[2][0]["rows"]:
        item["values"]["post_time"] = CUTOFF.isoformat()
    with pytest.raises(L.ProjectionNotReady, match="CURRENT_RACE_ALREADY_STARTED"):
        project(data)


@pytest.mark.parametrize("frame", ["current_rows", "raw_rows", "field_evidence"])
def test_projection_mutation_cannot_reach_predictor_unnoticed(data, frame):
    result = project(data)
    value = getattr(result, frame)
    value.iloc[0, 0] = "mutated"
    with pytest.raises(L.ProjectionNotReady, match="NATIVE_PROJECTION_FRAME_CHANGED"):
        L.validate_native_live_projection(result)


def test_unknown_native_code_is_na_and_skipped_kyi_style_is_not_invented(data):
    data[1]["native_rows"][0]["sire_line"] = "0000"
    assert pd.isna(project(data).current_rows.iloc[0].sire_line)
    data[1]["native_rows"][0]["running_style"] = "3"
    with pytest.raises(L.ProjectionNotReady, match="KYI_RUNNING_STYLE_NOT_PROVIDED"):
        project(data)


def test_explicit_race_scope_keeps_whole_field_after_another_race_started(data):
    earlier = copy.deepcopy(data[1]["native_rows"])
    for row in earlier:
        row["race_id"] = "202605050102"
        row["post_time"] = "2026-11-21T09:00:00+09:00"
    data[1]["native_rows"].extend(earlier)
    data[1]["entries"], data[1]["races"] = 4, 2
    result = project(data, race_ids=[RID])
    assert result.audit["race_ids"] == [RID]
    assert result.audit["entry_receipt_races"] == 2 and result.audit["whole_field_entries"] == 2
    with pytest.raises(L.ProjectionNotReady, match="EXPLICIT_RACE_SCOPE_INVALID"):
        project(data, race_ids=["202605050103"])


def test_evidence_rows_have_deterministic_column_order(data):
    proof = project(data).field_evidence
    assert list(
        proof[["race_id", "horse_number", "horse_id", "column"]].itertuples(index=False, name=None)
    ) == sorted(
        proof[["race_id", "horse_number", "horse_id", "column"]].itertuples(index=False, name=None)
    )


def fast_history(data):
    from horseracing_live.source_exclusive180_seal import (
        FAST_FRAME_CODEC,
        fast_frame_sha,
        fast_seal_runtime,
    )

    history = data[0]
    pin = fast_frame_sha(history.raw_rows)
    history.audit.update(
        fast_frame_sha=pin, frame_sha_codec=FAST_FRAME_CODEC, frame_sha_runtime=fast_seal_runtime()
    )
    return pin


def test_fast_projection_never_calls_historical_json_seal(data, monkeypatch):
    pin = fast_history(data)

    def forbidden(*args):
        pytest.fail("fast projection serialized historical JSON")

    monkeypatch.setattr(L, "native_frame_sha", forbidden)
    result = project(data, expected_history_fast_sha=pin)
    assert result.audit["frame_sha_codec"] == L.FAST_FRAME_CODEC
    assert result.audit["history_raw_rows_sha"] == data[0].audit["raw_rows_sha"]
    assert L.validate_native_live_projection(result) is result


@pytest.mark.parametrize("proof", ["fast_sha", "old_sha", "codec", "runtime"])
def test_fast_history_requires_external_pin_and_old_manifest(data, proof):
    pin = fast_history(data)
    if proof == "fast_sha":
        data[0].audit["fast_frame_sha"] = "f" * 64
    elif proof == "old_sha":
        data[0].audit["raw_rows_sha"] = "f" * 64
    elif proof == "codec":
        data[0].audit["frame_sha_codec"] = "unknown"
    else:
        data[0].audit["frame_sha_runtime"] = {}
    kwargs = {"expected_history_fast_sha": pin}
    if proof == "old_sha":
        kwargs["expected_history_sha"] = "a" * 64
    with pytest.raises(L.ProjectionNotReady, match="PINNED_HISTORY"):
        project(data, **kwargs)


def test_fast_history_detects_actual_postload_value_change(data):
    pin = fast_history(data)
    data[0].raw_rows.loc[0, "odds"] = 99.0
    with pytest.raises(L.ProjectionNotReady, match="PINNED_HISTORY_CHANGED"):
        project(data, expected_history_fast_sha=pin)


@pytest.mark.parametrize("field", ["raw_rows", "current_rows", "field_evidence"])
def test_fast_projection_rechecks_all_mutable_frames(data, field):
    result = project(data, expected_history_fast_sha=fast_history(data))
    f = getattr(result, field)
    c = "provided" if field == "field_evidence" else "horse_number"
    f.loc[f.index[0], c] = False if field == "field_evidence" else 18
    with pytest.raises(L.ProjectionNotReady, match="NATIVE_PROJECTION_FRAME_CHANGED"):
        L.validate_native_live_projection(result)


@pytest.mark.parametrize("changed", ["frame_sha_codec", "frame_sha_runtime"])
def test_fast_projection_rejects_forged_codec_or_runtime(data, changed):
    result = project(data, expected_history_fast_sha=fast_history(data))
    result.audit[changed] = "unknown" if changed == "frame_sha_codec" else {}
    result.audit["projection_sha"] = L.identity_sha(
        {k: v for k, v in result.audit.items() if k != "projection_sha"}
    )
    with pytest.raises(
        L.ProjectionNotReady, match="NATIVE_PROJECTION_(CODEC_UNKNOWN|RUNTIME_CHANGED)"
    ):
        L.validate_native_live_projection(result)
