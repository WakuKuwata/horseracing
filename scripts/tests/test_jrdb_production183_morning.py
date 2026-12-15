"""Invented original CHA/KYI: no real supplier, database, fit, or alias reads."""

import copy
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pandas as pd
import pytest

from scripts.jrdb_production183 import morning as M
from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import make_archive_receipt, make_member_receipt
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

DAY = dt.date(2026, 11, 21)
BEFORE = dt.datetime(2026, 11, 20, 23, 30, tzinfo=dt.UTC)
AFTER = dt.datetime(2026, 11, 21, 3, tzinfo=dt.UTC)


def record(kind, number=1, **fields):
    layout = research_layout(kind)
    raw = bytearray(b" " * (layout.record_length - 2))
    values = {"race_key": "05265101", "horse_number": f"{number:02d}", **fields}
    for field in layout.fields:
        if field.name in values:
            raw[field.slice] = str(values[field.name]).encode("cp932").ljust(field.length)
    return bytes(raw) + b"\r\n"


def source(proof, kind, raw, *, fetched=BEFORE-dt.timedelta(minutes=20), member_name=None):
    name = member_name or f"{kind}261121.txt"
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, raw)
    packed = stream.getvalue()
    archive = make_archive_receipt(packed, source_url_sha256=M.source_url_sha256(M.url_single(kind, DAY)),
        fetched_at=fetched, requested_at=fetched-dt.timedelta(seconds=1), processing_completed_at=fetched+dt.timedelta(seconds=1),
        requested_variant="daily", requested_kind=kind, requested_date=DAY)
    member = make_member_receipt(archive, name, raw, kind=kind, data_date=DAY)
    proof[kind.lower()+"_archive"] = archive
    proof[kind.lower()+"_member"] = member
    proof["blobs"][hashlib.sha256(raw).hexdigest()] = raw
    proof["blobs"][hashlib.sha256(packed).hexdigest()] = packed


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    import httpx
    import lightgbm
    import psycopg
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    def forbidden(*_a, **_k):
        pytest.fail("DB/HTTP/fit/legacy lookup forbidden")

    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(lightgbm, "train", forbidden)
    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(upsert_jrdb, "bloodline_for", forbidden)
    monkeypatch.setattr(upsert_jrdb, "load_person_map", forbidden)
    monkeypatch.setattr(vocab, "translator_or_none", forbidden)
    proof = {"blobs": {}}
    source(proof, "KYI", record("KYI", blood_reg_no="21100001") + record("KYI", 2, blood_reg_no="21100002"))
    source(proof, "CHA", record("CHA", weekday="木", workout_date="20261119", reps=1, course="01", work_kind="2", work_state="01", rider="3", furlongs=5, paired_result="1", paired_kind="2", paired_age="03", paired_class="01"))
    entry = {"source_contract_version": M.VERSION, "source_contract_sha": M.CONTRACT_SHA,
        "decode_profile": "jrdb_canonical", "legacy_mapping_dependency": False, "status": "COMMITTED",
        "day": DAY.isoformat(), "observed_at": (BEFORE-dt.timedelta(minutes=10)).isoformat(),
        "raw_sha256": {"BAC": "b"*64, "KYI": proof["kyi_member"]["member_sha256"], "UKC": "c"*64},
        "entries": 2, "races": 1, "native_rows": [
            {"race_id": "202605050101", "horse_id": f"202110000{n}", "horse_number": n, "race_date": DAY.isoformat(), "entry_status": "started"}
            for n in (1, 2)]}
    activation = {"source_contract_version": M.VERSION, "source_contract_sha": M.CONTRACT_SHA,
        "workout_schema_sha": M.SCHEMA_SHA, "workout_inputs": {}, "jrdb112_adoption": {"fake": True}, "status": "ACTIVE"}
    return SimpleNamespace(root=tmp_path, proof=proof, entry=entry, activation=activation)


def create(f, *, proof=None, clock=lambda: BEFORE):
    env, path = M.create_workout(entry_receipt=f.entry, expected_entry_receipt_sha=M.identity_sha(f.entry),
        proof_inputs=proof or f.proof, activation=f.activation, out=f.root/"morning", clock=clock)
    metadata = {"manifest_path": str(path), "file_sha": M.file_sha(path)}
    f.activation["workout_inputs"][DAY.isoformat()] = metadata
    return env, metadata


def load(f, metadata, clock=lambda: AFTER):
    return M.load_workout(metadata, entry_receipt=f.entry, expected_entry_receipt_sha=M.identity_sha(f.entry), activation=f.activation, clock=clock)


def projection(f):
    return SimpleNamespace(audit={"day": DAY.isoformat(), "cutoff": AFTER.isoformat(), "entry_receipt_sha": M.identity_sha(f.entry),
        "entry_raw_sha256": f.entry["raw_sha256"]}, current_rows=pd.DataFrame(f.entry["native_rows"]))


def test_raw_replay_preserves_both_horses_and_three_unknown_categories(fixture):
    env, metadata = create(fixture)
    loaded = load(fixture, metadata)
    frame = M.validate_workout(projection(fixture), loaded, fixture.activation)
    assert len(frame) == 2 and len(frame.columns) == 15
    assert frame.loc[0, "jrdb179_workout_days"] == 2
    assert frame.loc[0, "jrdb179_work_kind"] == "2"
    assert frame.loc[1, list(M.T_FEATURES)].isna().all()
    assert frame[list(M.UNVERIFIED)].isna().all().all()
    assert env["audit"]["future_workout_observations_excluded"] == 0
    assert env["new_fits"] == env["database_reads"] == env["http_requests"] == 0


def test_future_date_excludes_entire_observation_without_dropping_horse(fixture):
    source(fixture.proof, "CHA", record("CHA", workout_date="20261122", reps=2, rider="2", work_kind="1"))
    env, metadata = create(fixture)
    assert load(fixture, metadata)["frame"][list(M.T_FEATURES)].isna().all().all()
    assert env["audit"]["future_workout_observations_excluded"] == 1


@pytest.mark.parametrize("mutation", ["late", "yearly", "bad_url", "bad_bytes", "bad_parent", "duplicate", "wrong_day", "wrong_blood", "wrong_kyi"])
def test_invalid_raw_correspondence_cannot_seal(fixture, mutation):
    proof = copy.deepcopy(fixture.proof)
    if mutation == "late":
        source(proof, "CHA", record("CHA"), fetched=AFTER)
    elif mutation == "yearly":
        proof["cha_member"]["edition"] = "archive"
    elif mutation == "bad_url":
        proof["cha_archive"]["source_url_sha256"] = "a"*64
    elif mutation == "bad_bytes":
        proof["blobs"][proof["cha_member"]["member_sha256"]] += b"changed"
    elif mutation == "bad_parent":
        proof["cha_member"]["parent_archive_receipt_id"] = "a"*64
    elif mutation == "duplicate":
        source(proof, "CHA", record("CHA")*2)
    elif mutation == "wrong_day":
        proof["cha_archive"]["requested_date"] = "2026-11-20"
    elif mutation == "wrong_blood":
        fixture.entry["native_rows"][0]["horse_id"] = "2021100003"
    elif mutation == "wrong_kyi":
        fixture.entry["raw_sha256"]["KYI"] = "a"*64
    with pytest.raises(M.WorkoutNotReady):
        create(fixture, proof=proof)


def test_creation_after_cutoff_or_different_day_is_refused(fixture):
    with pytest.raises(M.WorkoutNotReady, match="AFTER_0900"):
        create(fixture, clock=lambda: AFTER)
    with pytest.raises(M.WorkoutNotReady, match="CURRENT_DAY"):
        create(fixture, clock=lambda: BEFORE-dt.timedelta(days=1))


def test_crossing_cutoff_during_publication_marks_input_unusable(fixture):
    times = iter([BEFORE, BEFORE, BEFORE, AFTER])
    with pytest.raises(M.WorkoutNotReady, match="AFTER_0900"):
        create(fixture, clock=lambda: next(times))
    assert (fixture.root/"morning/unusable.json").exists()


@pytest.mark.parametrize("mutation", ["frame", "seal", "raw", "entry", "unregistered", "nextday"])
def test_loaded_input_and_projection_are_not_trusted_flags(fixture, mutation):
    _env, metadata = create(fixture)
    loaded = load(fixture, metadata)
    current = projection(fixture)
    if mutation == "frame":
        loaded["frame"].loc[0,"jrdb179_reps"] = 9
    elif mutation == "seal":
        loaded["seal"]["status"] = "AUTHORIZED"
    elif mutation == "raw":
        store=ArtifactStore(Path(metadata["manifest_path"]).parent)
        sha=fixture.proof["cha_member"]["member_sha256"]
        store.path("blobs/sha256"+"/"+sha).write_bytes(b"changed")
    elif mutation == "entry":
        current.audit["entry_raw_sha256"] = {"KYI":"a"*64}
    elif mutation == "unregistered":
        fixture.activation["workout_inputs"] = {}
    else:
        current.audit["cutoff"] = (AFTER+dt.timedelta(days=1)).isoformat()
    with pytest.raises(M.WorkoutNotReady):
        M.validate_workout(current, loaded, fixture.activation)


def test_current_cancellation_can_select_a_subset_but_cannot_add_a_horse(fixture):
    _env, metadata = create(fixture)
    loaded = load(fixture, metadata)
    current = projection(fixture)
    current.current_rows=current.current_rows.iloc[:1]
    assert len(M.validate_workout(current, loaded, fixture.activation)) == 2
    current.current_rows.loc[0,"horse_id"] = "2021100099"
    with pytest.raises(M.WorkoutNotReady, match="CURRENT_FIELD"):
        M.validate_workout(current, loaded, fixture.activation)


def test_register_uses_a_registered_entry_and_preserves_old_values(fixture):
    _env, metadata = create(fixture)
    entry_path=fixture.root/"entry.json"
    entry_path.write_text(json.dumps(fixture.entry))
    fixture.activation["entry_receipts"]={DAY.isoformat(): {"path":str(entry_path),"file_sha":M.file_sha(entry_path),"semantic_sha":M.identity_sha(fixture.entry)}}
    fixture.activation["workout_inputs"]={}
    fixture.activation["activation_sha"]=M.identity_sha(fixture.activation)
    config=fixture.root/"config.json"
    config.write_text(json.dumps(fixture.activation))
    got=M.register_workout(config, metadata["manifest_path"], clock=lambda: AFTER)
    saved=json.loads(config.read_text())
    assert saved["workout_inputs"][DAY.isoformat()]==got==metadata
    assert saved["entry_receipts"]==fixture.activation["entry_receipts"]
    assert saved["activation_sha"]==M.identity_sha({k:v for k,v in saved.items() if k!="activation_sha"})


def test_cli_refusal_has_exit_two_and_does_not_print_external_values(fixture, capsys):
    assert M.main(["register", "--config", str(fixture.root/"absent"), "--manifest", str(fixture.root/"alsoabsent")]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "WORKOUT_REGULAR_FILE_REQUIRED"


def test_shared_180_registration_lock_refuses_without_reading_or_replacing_config(fixture):
    config = fixture.root / "config.json"
    original = b"unchanged bytes; lock must precede JSON and raw-input reads"
    config.write_bytes(original)
    lock = config.with_name(config.name + ".morning180.lock")
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(M.WorkoutNotReady, match="WORKOUT_CONFIG_REGISTRATION_BUSY"):
            M.register_workout(config, fixture.root / "absent-input.json", clock=lambda: AFTER)
        assert config.read_bytes() == original
        assert not list(fixture.root.glob(".workout-register-*"))
    finally:
        os.close(descriptor)
