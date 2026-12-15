"""Invented daily archives → sealed input → V5 quote qualification; zero external IO."""

from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from horseracing_db.models import Horse, IdMapping, RaceHorse
from horseracing_live.near_post import frame_sha256
from horseracing_scrape.jrdb.layout import layout_for
from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import (
    make_archive_receipt,
    make_member_receipt,
)
from horseracing_training.jrdb_feature_cycle179.cli import _decode
from horseracing_training.jrdb_feature_cycle179.features import (
    GROUP_FEATURES,
    SCHEMA_SHA,
    _builder_sha,
)
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_CAT, BASELINE_NUM
from horseracing_training.jrdb_feature_cycle179.records import (
    identity_sha,
    canonical_json,
    sha256_bytes,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.market_ev import market_structure
from scripts.jrdb179_forward import qualify as Q

REPOSITORY = Path(__file__).resolve().parents[2]
DAY = dt.date(2026, 11, 21)
JST = dt.timezone(dt.timedelta(hours=9))
RID, X, Y = "202605050101", "2021100001", "2021100002"


class Clock:
    def __init__(self, hour=8, minute=50):
        self.now = dt.datetime.combine(DAY, dt.time(hour, minute), JST)

    def __call__(self):
        return self.now


def public_proof_fixture():
    path = REPOSITORY / "live/tests/unit/test_jrdb_shadow_index179.py"
    spec = importlib.util.spec_from_file_location(
        "qualification_index_test_factory", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, proof = module.proof.__wrapped__()
    return proof


def raw_member(kind):
    layout = research_layout(kind)
    rows = []
    for n, hid, name in [(1, X, "テストイチ"), (2, Y, "テストニ")]:
        row = bytearray(b" " * (layout.record_length - 2))
        values = {
            "race_key": "05265101",
            "horse_number": f"{n:02d}",
            "blood_reg_no": hid[2:],
            "course_type": "1",
            "training_type": "99",
            "workout_index": str(60 + 5 * n),
            "finish_index": str(54 + 6 * n),
            "week_before_index": str(59 + 4 * n),
            "quantity_grade": "A",
            "entry_date": "20261101",
            "starts_since_entry": "02",
            "provided_stable_days": "020",
        }
        for field in layout.fields:
            if field.name in values:
                row[field.slice] = (
                    values[field.name].encode("cp932").ljust(field.length)
                )
        if kind == "KYI":
            adopted = layout_for("KYI")
            for field_name, value in {"horse_name": name, "cancelled": "0"}.items():
                field = adopted.field(field_name)
                row[field.slice] = value.encode("cp932").ljust(field.length)
        rows.append(bytes(row) + b"\r\n")
    return b"".join(rows)


def baseline():
    rows = pd.DataFrame({name: [0.0, 0.0] for name in BASELINE_NUM})
    for name in BASELINE_CAT:
        rows[name] = ["unknown", None]
    rows["race_id"] = [RID, RID]
    rows["horse_id"] = [X, "nk:" + Y]
    rows["horse_number"] = [1, 2]
    rows["race_date"] = pd.to_datetime([DAY, DAY])
    rows["year"] = [2026, 2026]
    rows["days_since_last"] = [10.0, 70.0]
    rows["odds"] = [2.0, 3.0]
    rows["popularity"] = [1, 2]
    return market_structure(rows)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("TEST_FORBIDS_EXTERNAL_IO_OR_NEW_FIT")

    import socket
    import psycopg

    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(psycopg, "connect", forbid)
    monkeypatch.setattr(lgb, "train", forbid)
    monkeypatch.setattr(Q, "ROOT", tmp_path)
    art = tmp_path / "artifacts/jrdb-feature-cycle179"
    monkeypatch.setattr(Q, "ART", art)
    store = ArtifactStore(art, owner_root=tmp_path)
    proof = public_proof_fixture()
    for expected, raw in proof["blobs"].items():
        assert store.put_blob(raw) == expected
    anchor = {"trusted_review_sha": proof["trusted_review_sha"]}
    review = proof["independent_review"]
    for name, digest in [
        ("component_path", review["component_audit_sha"]),
        ("revision_path", review["revision_audit_sha"]),
        ("review_path", proof["trusted_review_sha"]),
    ]:
        anchor[name] = str(
            store.write_bytes("proof/" + name + ".json", proof["blobs"][digest])
        )
    base = baseline()
    morning_dir = tmp_path / "artifacts/near_post" / DAY.isoformat()
    morning_dir.mkdir(parents=True)
    morning_path = morning_dir / f"features-{frame_sha256(base)[:12]}.parquet"
    base.to_parquet(morning_path, index=False)
    v5_dir = tmp_path / "artifacts/market_ev/invented-v5"
    v5_dir.mkdir(parents=True)
    v5_manifest = v5_dir / "ensemble_2026.json"
    v5_manifest.write_text('{"synthetic":"no real model or fitting"}')
    runtime = {
        "year": 2026,
        "groups": list(Q.GROUPS),
        "recipe": "union-T2-M1",
        "operational_registration_sha": "a" * 64,
        "baseline_feature_contract_sha": "b" * 64,
        "index_proof_anchor": anchor,
        "schema_sha": identity_sha(
            {
                "base_schema": SCHEMA_SHA,
                "groups": tuple(Q.GROUPS),
                "feature_order": tuple(c for g in Q.GROUPS for c in GROUP_FEATURES[g]),
            }
        ),
        "builder_sha": _builder_sha(),
        "v5_version": "mev-ens15-jrdb-v5",
        "v5_dir": str(v5_dir),
        "model_files": {str(v5_manifest): sha256_bytes(v5_manifest.read_bytes())},
    }
    runtime_path = store.write_json("synthetic/runtime.json", runtime)
    capture = {
        "status": "COMPLETE",
        "runtime_registration_sha": "a" * 64,
        "runtime_file_sha": sha256_bytes(runtime_path.read_bytes()),
        "errors": [],
        "archive_receipts": [],
        "member_receipts": [],
        "dry_run": False,
        "requests_sent": 2,
        "unresolved": [],
    }
    for kind in ("KYI", "CYB"):
        raw = raw_member(kind)
        name = f"{kind}261121.txt"
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(name, raw)
        packed = stream.getvalue()
        store.put_blob(raw)
        store.put_blob(packed)
        archive = make_archive_receipt(
            packed,
            source_url_sha256="c" * 64,
            requested_at="2026-11-20T23:20:00Z",
            fetched_at="2026-11-20T23:20:01Z",
            processing_completed_at="2026-11-20T23:20:02Z",
            requested_variant="daily",
            requested_kind=kind,
            requested_date=DAY,
        )
        member = make_member_receipt(archive, name, raw, kind=kind, data_date=DAY)
        capture["archive_receipts"].append(archive)
        capture["member_receipts"].append(member)
    capture_path = store.write_json("synthetic/capture.json", capture)
    catalog_path = store.write_json(
        "synthetic/catalog.json", {"codebooks": {"course_type": ["1", "2", "3"]}}
    )
    decoded = _decode(
        SimpleNamespace(receipt_manifest=str(capture_path), catalog=str(catalog_path)),
        store,
        tmp_path,
        lambda: dt.datetime(2026, 11, 21, 8, 30, tzinfo=JST),
    )
    assert decoded["status"] == "COMPLETE" and decoded["rows"] == 4
    decode_path = store.write_json("synthetic/decode.json", decoded)
    checks = []

    def verify(path):
        checks.append(str(path))
        assert Path(path) == runtime_path
        return runtime

    monkeypatch.setattr(Q, "verify_runtime", verify)
    engine = create_engine("sqlite://")
    for table in (Horse.__table__, RaceHorse.__table__, IdMapping.__table__):
        table.create(engine)
    stamp = dt.datetime(2026, 11, 20, tzinfo=dt.UTC)
    with Session(engine) as session:
        session.add_all(
            [
                Horse(
                    horse_id=X,
                    horse_name="テストイチ",
                    created_at=stamp,
                    updated_at=stamp,
                ),
                Horse(
                    horse_id="nk:" + Y,
                    horse_name="テストニ",
                    created_at=stamp,
                    updated_at=stamp,
                ),
                RaceHorse(
                    race_id=RID,
                    horse_id=X,
                    horse_number=1,
                    entry_status="started",
                    created_at=stamp,
                    updated_at=stamp,
                ),
                RaceHorse(
                    race_id=RID,
                    horse_id="nk:" + Y,
                    horse_number=2,
                    entry_status="started",
                    created_at=stamp,
                    updated_at=stamp,
                ),
            ]
        )
        session.commit()
    clock = Clock()
    predictions = {
        "v5": lambda rows: np.array([0.6, 0.4]),
        "b179": lambda rows: np.array([0.59, 0.41]),
        "candidate": lambda rows: np.array([0.61, 0.39]),
    }
    monkeypatch.setattr(Q, "load_predictors", lambda runtime: predictions)
    quote = {
        "decision_quote_id": "synthetic-quote",
        "race_id": RID,
        "race_date": DAY.isoformat(),
        "captured_at": dt.datetime(2026, 11, 21, 10, tzinfo=JST),
        "official_at": dt.datetime(2026, 11, 21, 9, 59, 59, tzinfo=JST),
        "post_time": dt.datetime(2026, 11, 21, 10, 3, tzinfo=JST),
        "ensemble_version": runtime["v5_version"],
        "features_sha256": frame_sha256(base),
        "ensemble_manifest_sha256": sha256_bytes(v5_manifest.read_bytes()),
        "field": [
            {"horse_id": X, "horse_number": 1, "win_odds": 2.0, "popularity": 1},
            {
                "horse_id": "nk:" + Y,
                "horse_number": 2,
                "win_odds": 3.0,
                "popularity": 2,
            },
        ],
        "pred": [{"horse_number": 1, "p_ens": 0.6}, {"horse_number": 2, "p_ens": 0.4}],
    }
    result = SimpleNamespace(
        root=tmp_path,
        store=store,
        base=base,
        morning_path=morning_path,
        capture_path=capture_path,
        decode_path=decode_path,
        runtime_path=runtime_path,
        runtime=runtime,
        engine=engine,
        clock=clock,
        predictions=predictions,
        quote=quote,
        checks=checks,
    )
    yield result
    engine.dispose()


def seal(p, *, clock=None):
    return Q.freeze_day(
        DAY,
        morning_path=p.morning_path,
        capture_path=p.capture_path,
        decode_path=p.decode_path,
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=clock or p.clock,
    )


def qualification(p, sealed, quote=None):
    p.clock.now = dt.datetime(2026, 11, 21, 10, tzinfo=JST)
    return Q.qualify_day(
        DAY,
        input_manifest=sealed["input_manifest"],
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=p.clock,
        quote_batch=[quote or p.quote],
        predictors=p.predictions,
    )


def test_original_cas_to_strict_seal_to_same_quote_prediction(prepared):
    p = prepared
    sealed = seal(p)
    manifest, base, addition = Q.load_qualified_input(
        sealed["input_manifest"], p.runtime, p.store
    )
    assert sealed["status"] == "SEALED_ORIGINAL_INPUT" and len(base) == 2
    assert addition.frame.jrdb179_workout_index.tolist() == [65, 70]
    assert addition.frame.jrdb179_finish_index.tolist() == [60, 66]
    assert addition.frame.jrdb179_week_before_index.tolist() == [63, 67]
    assert addition.frame.jrdb179_workout_minus_week_before.tolist() == [2, 3]
    assert addition.frame.horse_id.tolist() == [X, "nk:" + Y]
    assert (
        manifest["source_indices_authorized"] == 2
        and manifest["may_start_horizon"] is False
    )
    result = qualification(p, sealed)
    assert (
        result["status"] == "READY_FOR_FORWARD_REGISTRATION"
        and result["eligible_records"] == 1
    )
    assert result["horizon_started"] is False and result["new_fits"] == 0
    record = result["records"][0]
    assert (
        record["status"] == "PREDICTED" and record["baseline_replay_max_abs_diff"] == 0
    )
    prices = [x["odds"] for x in record["predictions"]["v5"]]
    assert prices == [2.0, 3.0]
    assert all(
        [x["odds"] for x in record["predictions"][arm]] == prices
        for arm in ["b179", "candidate"]
    )


def test_start_after_0900_and_late_completion_cannot_seal(prepared):
    p = prepared
    p.clock.now = dt.datetime(2026, 11, 21, 9, 0, 1, tzinfo=JST)
    with pytest.raises(ValueError, match="NOT_CURRENT_MORNING_BEFORE_0900"):
        seal(p)
    calls = []

    def crossing():
        calls.append(1)
        return (
            dt.datetime(2026, 11, 21, 8, 50, tzinfo=JST)
            if len(calls) <= 5
            else dt.datetime(2026, 11, 21, 9, 0, 1, tzinfo=JST)
        )

    with pytest.raises(ValueError, match="0900|CUTOFF"):
        seal(p, clock=crossing)
    assert not p.store.path(
        f"forward-inputs/{p.runtime['operational_registration_sha']}/{DAY}/qualified-input.json"
    ).exists()


def test_other_day_or_changed_source_verification_never_commits_input(
    prepared, monkeypatch
):
    p = prepared
    p.clock.now = dt.datetime(2026, 11, 22, 8, 50, tzinfo=JST)
    with pytest.raises(ValueError, match="MORNING_DATE_OR_FIELD_INVALID"):
        Q.freeze_day(
            DAY + dt.timedelta(days=1),
            morning_path=p.morning_path,
            capture_path=p.capture_path,
            decode_path=p.decode_path,
            runtime_path=p.runtime_path,
            engine=p.engine,
            store=p.store,
            clock=p.clock,
        )
    p.clock.now = dt.datetime(2026, 11, 21, 8, 50, tzinfo=JST)
    calls = []

    def source_changed(path):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("SYNTHETIC_SOURCE_CHANGED")
        return p.runtime

    monkeypatch.setattr(Q, "verify_runtime", source_changed)
    with pytest.raises(ValueError, match="SYNTHETIC_SOURCE_CHANGED"):
        seal(p)
    assert not p.store.path(
        f"forward-inputs/{p.runtime['operational_registration_sha']}/{DAY}/qualified-input.json"
    ).exists()


@pytest.mark.parametrize(
    "what", ["base_bytes", "capture_bytes", "feature_mask", "identity_receipt"]
)
def test_sealed_bytes_mask_or_bridge_tampering_is_rejected(prepared, what):
    p = prepared
    sealed = seal(p)
    manifest = Q.read(sealed["input_manifest"])
    if what == "base_bytes":
        path = p.store.path(manifest["base_path"])
        path.write_bytes(path.read_bytes() + b"changed")
    elif what == "capture_bytes":
        p.capture_path.write_bytes(p.capture_path.read_bytes() + b" ")
    elif what == "feature_mask":
        core = p.store.read_json(manifest["core_freeze_path"])
        path = p.store.path(core["frame_path"])
        frame = p.store.read_parquet(core["frame_path"])
        frame.loc[0, "jrdb179_workout_index"] = np.nan
        frame.to_parquet(path, index=False)
    else:
        ref = next(iter(manifest["identity_bridges"].values()))
        path = p.store.path(ref["path"])
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        Q.load_qualified_input(sealed["input_manifest"], p.runtime, p.store)


def test_wrong_saved_v5_probability_is_refused_without_starting_horizon(prepared):
    p = prepared
    sealed = seal(p)
    wrong = copy.deepcopy(p.quote)
    wrong["pred"][0]["p_ens"] = 0.5
    result = qualification(p, sealed, wrong)
    assert (
        result["status"] == "INPUT_QUALIFICATION_REFUSED"
        and result["eligible_records"] == 0
    )
    assert (
        result["records"][0]["reason"] == "REFUSED_REPLAY"
        and result["horizon_started"] is False
    )


def test_wrong_v5_manifest_identity_is_refused_even_if_probability_matches(prepared):
    p = prepared
    sealed = seal(p)
    wrong = dict(p.quote, ensemble_manifest_sha256="f" * 64)
    try:
        result = qualification(p, sealed, wrong)
    except ValueError as exc:
        assert "MANIFEST" in str(exc)
    else:
        assert (
            result["eligible_records"] == 0
            and result["status"] != "READY_FOR_FORWARD_REGISTRATION"
        )


def test_missing_saved_v5_quote_waits_and_never_uses_invented_probability(prepared):
    p = prepared
    sealed = seal(p)
    old = dict(p.quote, ensemble_version="mev-ens15-v1")
    result = qualification(p, sealed, old)
    assert result["status"] == "WAITING_ORIGINAL_INPUT"
    assert result["reasons"] == ["NO_SAVED_V5_DECISION_QUOTE"]
    assert result["records"] == [] and result["horizon_started"] is False


def test_watcher_restart_reuses_durable_receipt_without_predicting_quote_twice(
    prepared, monkeypatch
):
    p = prepared
    sealed = seal(p)
    p.clock.now = dt.datetime(2026, 11, 21, 10, tzinfo=JST)
    calls = []

    def v5(rows):
        calls.append(1)
        return np.array([0.6, 0.4])

    monkeypatch.setattr(
        Q, "load_predictors", lambda runtime: dict(p.predictions, v5=v5)
    )
    monkeypatch.setattr(Q, "load_quote_snapshots", lambda engine, day: [p.quote])
    result = Q.watch_day(
        DAY,
        input_manifest=sealed["input_manifest"],
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=p.clock,
        sleep=lambda seconds: None,
    )
    assert result["status"] == "READY_FOR_FORWARD_REGISTRATION" and calls == [1]
    again = Q.watch_day(
        DAY,
        input_manifest=sealed["input_manifest"],
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=p.clock,
        sleep=lambda seconds: None,
    )
    assert again["reused_completed_qualification"] is True and calls == [1]


def test_live_field_identity_change_after_seal_is_refused(prepared):
    p = prepared
    sealed = seal(p)
    # Fixture-only mutation, outside the query_only read paths being tested.
    with p.engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA query_only=OFF")
        connection.commit()
        with Session(bind=connection) as session:
            session.get(RaceHorse, (RID, "nk:" + Y)).horse_number = 3
            session.commit()
    with pytest.raises(ValueError, match="MORNING_FIELD_MISMATCH|IDENTITY_CHANGED"):
        qualification(p, sealed)


@pytest.mark.parametrize("which", ["morning", "capture"])
def test_source_symlinks_are_rejected_before_resolution(prepared, which):
    p = prepared
    if which == "morning":
        link = p.morning_path.with_name("linked-" + p.morning_path.name)
        link.symlink_to(p.morning_path)
        p.morning_path = link
    else:
        link = p.store.path("synthetic/linked-capture.json")
        link.symlink_to(p.capture_path)
        p.capture_path = link
    with pytest.raises(ValueError, match="INPUT_SYMLINK_REFUSED"):
        seal(p)


@pytest.mark.parametrize(
    "field,reason",
    [
        ("runtime_registration_sha", "CAPTURE_RUNTIME_IDENTITY_DIFFERS"),
        ("runtime_file_sha", "CAPTURE_RUNTIME_FILE_CHANGED"),
    ],
)
def test_capture_runtime_semantic_identity_and_file_hash_are_distinct_guards(
    prepared, field, reason
):
    p = prepared
    capture = Q.read(p.capture_path)
    capture[field] = "f" * 64
    p.capture_path.write_bytes(canonical_json(capture) + b"\n")
    with pytest.raises(ValueError, match=reason):
        seal(p)


def test_other_day_cannot_use_an_existing_seal(prepared):
    p = prepared
    sealed = seal(p)
    with pytest.raises(ValueError, match="INPUT_DAY_MISMATCH"):
        Q.qualify_day(
            DAY + dt.timedelta(days=1),
            input_manifest=sealed["input_manifest"],
            runtime_path=p.runtime_path,
            engine=p.engine,
            store=p.store,
            clock=p.clock,
            quote_batch=[p.quote],
            predictors=p.predictions,
        )
