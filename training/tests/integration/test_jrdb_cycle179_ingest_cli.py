"""Invented fixed-length bytes traverse the actual decode/prepare CLI boundary."""

from __future__ import annotations

import datetime as dt
import json
import socket

import pandas as pd
import pytest
from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import make_archive_receipt, make_member_receipt

from horseracing_training.jrdb_feature_cycle179 import cli, model
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("ingest acceptance cannot access network")

    monkeypatch.setattr(socket.socket, "connect", deny)


def fixed_row(kind, number=1, **values):
    layout = research_layout(kind)
    data = bytearray(b" " * (layout.record_length - 2))
    values = {"race_key": "05264101", "horse_number": f"{number:02d}", **values}
    for field in layout.fields:
        if field.name in values:
            raw = str(values[field.name]).encode("cp932")
            assert len(raw) <= field.length
            data[field.start - 1 : field.start - 1 + field.length] = raw.ljust(field.length)
    return bytes(data) + b"\r\n"


def fixture_inputs(store, *, duplicate_kyi=False, malformed=False):
    receipts = []
    data = {
        "KYI": fixed_row(
            "KYI",
            blood_reg_no="21100001",
            blinker_code="1",
            transport_code="1",
            rest_reason="01",
            entry_date="20261001",
        )
        + fixed_row("KYI", 2, blood_reg_no="21100002"),
        "CYB": fixed_row("CYB", quantity_grade="A", training_type="01", course_slope="01"),
        "CHA": fixed_row(
            "CHA",
            workout_date="20261104",
            reps="1",
            course="01",
            work_kind="3",
            furlongs="4",
            ten_raw="123",
            middle_raw="124",
            last_raw="125",
        ),
        "SKB": fixed_row("SKB", blood_reg_no="21100001", race_date="20261108", gear_code_1="001"),
    }
    if malformed:
        data["CYB"] = b"malformed\n"
    for kind, raw in data.items():
        store.put_blob(raw)
        parent = make_archive_receipt(
            b"invented-compressed-" + kind.encode(),
            source_url_sha256="a" * 64,
            fetched_at="2026-11-07T12:00:00Z",
            requested_variant="daily",
            requested_kind=kind,
            requested_date="2026-11-08",
        )
        receipts.append(
            make_member_receipt(parent, f"{kind}261108.txt", raw, kind=kind, data_date="2026-11-08")
        )
        if kind == "KYI" and duplicate_kyi:
            parent2 = make_archive_receipt(
                b"invented-compressed-KYI",
                source_url_sha256="a" * 64,
                fetched_at="2026-11-07T12:01:00Z",
                requested_variant="daily",
                requested_kind=kind,
                requested_date="2026-11-08",
            )
            receipts.append(
                make_member_receipt(
                    parent2, "KYI261108.txt", raw, kind=kind, data_date="2026-11-08"
                )
            )
    store.write_json("receipts.json", {"member_receipts": receipts})
    store.write_json(
        "catalog.json",
        {
            "codebooks": {
                "transport_code": ["1"],
                "rest_reason": ["01"],
                "training_type": ["01"],
                "course": ["01"],
            }
        },
    )


def invoke(store, owner, capsys, *arguments):
    exit_code = cli.main(
        [*map(str, arguments), "--artifact-root", str(store.root)],
        owner_root=owner,
        clock=lambda: dt.datetime(2026, 11, 7, 13, tzinfo=dt.UTC),
    )
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return exit_code, result


def test_actual_decode_prepare_preserves_full_field_lineage_and_unknown_codes(tmp_path, capsys):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    fixture_inputs(store)
    exit_code, decoded = invoke(
        store,
        tmp_path,
        capsys,
        "decode",
        "--receipt-manifest",
        store.path("receipts.json"),
        "--catalog",
        store.path("catalog.json"),
        "--out",
        "decoded.json",
    )
    assert exit_code == 0 and decoded["status"] == "COMPLETE"
    assert decoded["rows"] == 5 and decoded["join_unresolved"] == 0
    observations = store.read_parquet(decoded["observations_path"])
    assert set(observations.horse_id) == {"2021100001", "2021100002"}
    assert set(observations.evidence_class) == {"ORIGINAL_OBSERVED"}
    assert observations.ready_at.eq("2026-11-07T13:00:00+00:00").all()
    cha = observations.loc[observations.kind.eq("CHA")].iloc[0]
    assert cha["raw_field_codes"]["ten_raw"] == "123"
    assert cha["field_permissions"]["ten_raw"] == "UNVERIFIED"
    assert cha["validated_values"]["course"] == "01"
    baseline = pd.DataFrame({name: [1.0, 1.0] for name in model.BASELINE_NUM})
    for name in model.BASELINE_CAT:
        baseline[name] = "invented"
    baseline["race_id"] = "202605040101"
    baseline["horse_id"] = ["2021100001", "2021100002"]
    baseline["horse_number"] = [1, 2]
    baseline["race_date"] = "2026-11-08"
    baseline["track_type"] = "芝"
    baseline["entry_status"] = "started"
    baseline["result_status"] = "finished"
    baseline["finish_order"] = [1, 2]
    baseline["odds"] = [2.0, 3.0]
    store.write_parquet("base.parquet", baseline)
    annual = {
        str(year): {
            "rows": 1000,
            "supplied": 1000,
            "nonblank_codes": 200,
            "valid_codes": 200,
            "semantic_verified": True,
            "edition_verified": True,
        }
        for year in range(2017, 2027)
    }
    store.write_json("readiness.json", {"annual_by_group": {"E1": annual}, "synthetic": True})
    exit_code, prepared = invoke(
        store,
        tmp_path,
        capsys,
        "prepare",
        "--observations",
        store.path("decoded.json"),
        "--base-rows",
        store.path("base.parquet"),
        "--mode",
        "historical_revised",
        "--readiness",
        store.path("readiness.json"),
    )
    assert exit_code == 1 and prepared["status"] == "INCOMPARABLE"
    assert prepared["ready_groups"] == ["E1"]
    rows = store.read_parquet(prepared["rows_path"])
    assert rows[["race_id", "horse_id"]].equals(baseline[["race_id", "horse_id"]])
    assert rows["jrdb179_blinker_first"].iloc[0] == 1
    assert rows["jrdb179_blinker_first"].isna().iloc[1]
    assert set(name for name in rows if name.startswith("jrdb179_")) == {
        "jrdb179_blinker_code",
        "jrdb179_blinker_first",
        "jrdb179_blinker_rewear",
    }
    assert "won" not in rows and "finish_order" not in rows
    labels = store.read_parquet(prepared["labels_path"])
    assert labels.won.tolist() == [1, 0]


def test_reobserved_identical_kyi_content_is_not_an_ambiguous_mapping(tmp_path, capsys):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    fixture_inputs(store, duplicate_kyi=True)
    exit_code, decoded = invoke(
        store,
        tmp_path,
        capsys,
        "decode",
        "--receipt-manifest",
        store.path("receipts.json"),
        "--catalog",
        store.path("catalog.json"),
    )
    assert exit_code == 0 and decoded["join_unresolved"] == 0
    kyi = store.read_parquet(decoded["kyi_path"])
    assert len(kyi) == 2 and not kyi.duplicated(["race_id", "horse_number", "member_sha256"]).any()
    observations = store.read_parquet(decoded["observations_path"])
    assert len(observations) == 7
    assert observations.observation_id.nunique() == 7


def test_all_invalid_member_is_reported_without_losing_other_sources(tmp_path, capsys):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    fixture_inputs(store, malformed=True)
    exit_code, decoded = invoke(
        store,
        tmp_path,
        capsys,
        "decode",
        "--receipt-manifest",
        store.path("receipts.json"),
        "--catalog",
        store.path("catalog.json"),
    )
    assert exit_code == 1 and decoded["status"] == "PARTIAL"
    assert decoded["rows"] == 4 and decoded["rejected"] >= 1
    assert decoded["join_unresolved"] == 0
