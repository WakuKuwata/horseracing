"""Invented raw daily files/proof capsules; no supplier, DB, legacy rows or fits."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib

import pandas as pd
import pytest

from live.tests.unit import test_jrdb_shadow_index179 as invented
from scripts.source_exclusive180 import morning as M
from horseracing_scrape.jrdb.research179.receipts import digest, make_member_receipt
from horseracing_training.jrdb_feature_cycle179 import features as F
from horseracing_training.source_exclusive180.dataset import (
    NativeDataset,
    native_frame_sha,
)

BEFORE = dt.datetime(2026, 11, 20, 23, 25, tzinfo=dt.UTC)
AFTER = dt.datetime(2026, 11, 21, 3, tzinfo=dt.UTC)
DAY = dt.date(2026, 11, 21)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import httpx
    import psycopg
    import lightgbm
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    def forbidden(*a, **k):
        pytest.fail("DB/HTTP/fit/legacy mapping read")

    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(lightgbm, "train", forbidden)
    monkeypatch.setattr(upsert_jrdb, "bloodline_for", forbidden)
    monkeypatch.setattr(upsert_jrdb, "load_person_map", forbidden)
    monkeypatch.setattr(vocab, "translator_or_none", forbidden)
    obs, proof = invented.proof.__wrapped__()
    # These bytes are invented, so the approved codebook trust anchor is isolated too.
    codebook = b"invented approved management codebook"
    code_sha = hashlib.sha256(codebook).hexdigest()
    proof["blobs"][code_sha] = codebook
    monkeypatch.setattr(M, "REST_CODEBOOK_SHA", code_sha)
    for kind in ("KYI", "CYB"):
        key = kind.lower()
        a = {k: v for k, v in proof[key + "_archive"].items() if k != "receipt_id"}
        a["source_url_sha256"] = M.source_url_sha256(M.url_single(kind, DAY))
        a["receipt_id"] = digest(a)
        proof[key + "_archive"] = a
        old = proof[key + "_member"]
        proof[key + "_member"] = make_member_receipt(
            a,
            old["member_name"],
            proof["blobs"][old["member_sha256"]],
            kind=kind,
            data_date=DAY,
        )
    raw = pd.DataFrame(
        [
            {
                "race_id": "202605040101",
                "horse_id": obs["horse_id"],
                "horse_number": 1,
                "race_date": pd.Timestamp("2026-09-01"),
            }
        ]
    )
    hsha = native_frame_sha(raw)
    history = NativeDataset(
        raw,
        pd.DataFrame(),
        pd.DataFrame(),
        {
            "status": "DATA_READY",
            "source_contract_version": M.VERSION,
            "source_contract_sha": M.CONTRACT_SHA,
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": hsha,
        },
    )
    entry = {
        "status": "COMMITTED",
        "source_contract_version": M.VERSION,
        "source_contract_sha": M.CONTRACT_SHA,
        "decode_profile": "jrdb_canonical",
        "legacy_mapping_dependency": False,
        "day": DAY.isoformat(),
        "observed_at": "2026-11-20T23:21:00Z",
        "raw_sha256": {
            "BAC": "b" * 64,
            "KYI": proof["kyi_member"]["member_sha256"],
            "UKC": "c" * 64,
        },
        "entries": 1,
        "races": 1,
        "native_rows": [
            {
                "race_id": obs["race_id"],
                "horse_id": obs["horse_id"],
                "horse_number": 1,
                "race_date": DAY.isoformat(),
                "entry_status": "started",
            }
        ],
    }
    extra = tuple(c for g in M.GROUPS for c in F.GROUP_FEATURES[g])
    activation = {
        "source_contract_version": M.VERSION,
        "source_contract_sha": M.CONTRACT_SHA,
        "additional_schema_sha": M.identity_sha(
            {"base_schema": F.SCHEMA_SHA, "groups": M.GROUPS, "feature_order": extra}
        ),
        "additional_builder_sha": F._builder_sha(),
        "trusted_t2_review_sha": proof["trusted_review_sha"],
    }
    return dict(
        history=history,
        entry=entry,
        hsha=hsha,
        proof=proof,
        activation=activation,
        out=tmp_path / "morning",
    )


def create(env, **kw):
    args = dict(
        entry_receipt=env["entry"],
        expected_entry_receipt_sha=M.identity_sha(env["entry"]),
        expected_history_sha=env["hsha"],
        proof_inputs=env["proof"],
        activation=env["activation"],
        out=env["out"],
        clock=lambda: BEFORE,
    )
    args.update(kw)
    return M.create_native_morning(env["history"], **args)


def load(env, path, **kw):
    args = dict(
        history=env["history"],
        entry_receipt=env["entry"],
        expected_entry_receipt_sha=M.identity_sha(env["entry"]),
        expected_history_sha=env["hsha"],
        activation=env["activation"],
        clock=lambda: AFTER,
    )
    args.update(kw)
    return M.load_native_morning(
        {"manifest_path": str(path), "file_sha": M._file_sha(path)}, **args
    )


def test_native_raw_authorization_freeze_and_replay_after_0900(env):
    before = copy.deepcopy(env["entry"])
    envelope, path = create(env)
    addition = load(env, path)
    assert env["entry"] == before and addition["freeze"].eligible
    assert envelope["legacy_derived_reads"] == 0 and envelope["authorized_rows"] == 1
    assert addition["freeze"].frame.jrdb179_workout_index.iloc[0] == 65
    assert addition["freeze"].frame.jrdb179_finish_index.iloc[0] == 60
    assert addition["freeze"].frame.jrdb179_workout_minus_week_before.iloc[0] == 2
    assert len(addition["authorization_decisions"]) == 1
    assert (
        addition["authorization_decisions"][0].observation["horse_id"] == "2021100001"
    )
    assert addition["seal"]["frame_sha"] == native_frame_sha(addition["freeze"].frame)
    base = M.ArtifactStore(env["out"]).read_parquet("native-base.parquet")
    assert base.days_since_last.iloc[0] == 81 and set(base) == set(
        M.KEYS + ["days_since_last"]
    )


def test_loader_reauthorizes_instead_of_accepting_saved_flags(env, monkeypatch):
    _, path = create(env)
    monkeypatch.setattr(M, "authorize_cyb_batch", lambda observations, **kwargs: ())
    with pytest.raises(M.MorningNotReady, match="MORNING_T2_RAW_PROOF_NOT_AUTHORIZED"):
        load(env, path)


@pytest.mark.parametrize("at", [AFTER, dt.datetime(2026, 11, 22, 0, tzinfo=dt.UTC)])
def test_creation_after_0900_or_on_a_different_day_is_refused(env, at):
    with pytest.raises(M.MorningNotReady):
        create(env, clock=lambda: at)
    assert not env["out"].exists()


def test_existing_day_output_is_immutable(env):
    _, path = create(env)
    sha = M._file_sha(path)
    with pytest.raises(M.MorningNotReady, match="MORNING_OUTPUT_ALREADY_USED"):
        create(env)
    assert M._file_sha(path) == sha


@pytest.mark.parametrize(
    "mutation",
    [
        "entry_kyi",
        "horse_id",
        "missing_cyb",
        "archive_variant",
        "raw_bytes",
        "trusted_review",
        "schema",
        "history",
        "public_blob",
    ],
)
def test_source_context_or_raw_proof_changes_never_authorize(env, mutation):
    if mutation == "entry_kyi":
        env["entry"]["raw_sha256"]["KYI"] = "f" * 64
    elif mutation == "horse_id":
        env["entry"]["native_rows"][0]["horse_id"] = "2021999999"
    elif mutation == "missing_cyb":
        env["proof"]["blobs"].pop(env["proof"]["cyb_member"]["member_sha256"])
    elif mutation == "archive_variant":
        env["proof"]["cyb_archive"]["requested_variant"] = "archive"
    elif mutation == "raw_bytes":
        env["proof"]["blobs"][env["proof"]["cyb_member"]["member_sha256"]] = b"changed"
    elif mutation == "trusted_review":
        env["activation"]["trusted_t2_review_sha"] = "f" * 64
    elif mutation == "schema":
        env["activation"]["additional_schema_sha"] = "f" * 64
    elif mutation == "history":
        env["history"].raw_rows.loc[0, "horse_id"] = "2021999999"
    else:
        env["proof"]["blobs"][
            env["proof"]["component_audit"]["sources"][0]["blob_sha"]
        ] = b"changed public evidence"
    with pytest.raises(ValueError):
        create(env)
    assert not (env["out"] / "morning-input.json").exists()


@pytest.mark.parametrize(
    "mutation", ["proof_file", "freeze_frame", "entry_context", "wrong_day"]
)
def test_loader_rejects_mutated_artifact_or_context(env, mutation):
    _, path = create(env)
    kw = {}
    if mutation == "proof_file":
        (env["out"] / "raw-proof-bundle.json").write_text("{}")
    elif mutation == "freeze_frame":
        s = M.ArtifactStore(env["out"])
        m = s.read_json(path)
        p = s.path(m["freeze_path"])
        p.write_bytes(b"changed")
    elif mutation == "entry_context":
        env["entry"]["native_rows"][0]["horse_id"] = "2021999999"
    else:
        kw["clock"] = lambda: AFTER + dt.timedelta(days=1)
    with pytest.raises(ValueError):
        load(env, path, **kw)


def test_authorization_work_that_crosses_0900_never_publishes(env, monkeypatch):
    now = [BEFORE]
    real = M.authorize_cyb_batch

    def delayed(*args, **kwargs):
        decisions = real(*args, **kwargs)
        now[0] = M.morning_cutoff(DAY) + dt.timedelta(seconds=1)
        return decisions

    monkeypatch.setattr(M, "authorize_cyb_batch", delayed)
    with pytest.raises(M.MorningNotReady, match="MORNING_CREATION_AFTER_0900"):
        create(env, clock=lambda: now[0])
    assert not (env["out"] / "morning-input.json").exists()


def test_publication_crossing_0900_leaves_unusable_marker_and_cannot_load(
    env, monkeypatch
):
    now = [BEFORE]
    real = M.ArtifactStore.write_json

    def delayed(store, name, value):
        path = real(store, name, value)
        if name == "morning-input.json":
            now[0] = M.morning_cutoff(DAY) + dt.timedelta(seconds=1)
        return path

    monkeypatch.setattr(M.ArtifactStore, "write_json", delayed)
    with pytest.raises(M.MorningNotReady, match="MORNING_CREATION_AFTER_0900"):
        create(env, clock=lambda: now[0])
    assert (env["out"] / "unusable.json").exists()
    with pytest.raises(M.MorningNotReady, match="MORNING_PUBLICATION_UNUSABLE"):
        load(env, env["out"] / "morning-input.json")


def proof_bundle(env, tmp_path):
    import json

    proof = env["proof"]
    cas = M.ArtifactStore(tmp_path / "cas")
    for raw in proof["blobs"].values():
        cas.put_blob(raw)
    paths = {}
    for name, sha in (
        ("component_path", proof["independent_review"]["component_audit_sha"]),
        ("revision_path", proof["independent_review"]["revision_audit_sha"]),
        ("review_path", proof["trusted_review_sha"]),
    ):
        path = tmp_path / (name + ".json")
        path.write_bytes(proof["blobs"][sha])
        paths[name] = str(path)
    anchor = tmp_path / "anchor.json"
    anchor.write_text(
        json.dumps(paths | {"trusted_review_sha": proof["trusted_review_sha"]})
    )
    capture = tmp_path / "capture.json"
    capture.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "errors": [],
                "member_receipts": [proof[k + "_member"] for k in ("kyi", "cyb")],
                "archive_receipts": [proof[k + "_archive"] for k in ("kyi", "cyb")],
            }
        )
    )
    args = dict(
        capture_path=capture,
        capture_file_sha=M._file_sha(capture),
        cas_root=cas.root,
        anchor_path=anchor,
        anchor_file_sha=M._file_sha(anchor),
        out=tmp_path / "bundle",
    )
    return M.prepare_proof_bundle(**args), args


def runtime_fixture(env, tmp_path, monkeypatch):
    import json
    from horseracing_eval.source_exclusive180 import digest

    config = copy.deepcopy(env["activation"]) | {
        "history_raw_rows_sha": env["hsha"],
        "source_mode_started_at": "2026-11-16T00:00:00+00:00",
        "activated_at": "2026-11-16T01:00:00+00:00",
    }
    config["activation_sha"] = digest(config)
    path = tmp_path / "activation.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(M, "ROOT", tmp_path)

    def runtime(config_path, policy_path, day, clock):
        return dict(
            config=json.loads(path.read_bytes()),
            config_file_sha=M._file_sha(path),
            history=env["history"],
            entry=env["entry"],
            entry_sha=M.identity_sha(env["entry"]),
        )

    monkeypatch.setattr(M, "_load_runtime_for_morning", runtime)
    return path


def test_raw_only_prepare_bundle_and_create_from_config(env, tmp_path, monkeypatch):
    (value, path), _ = proof_bundle(env, tmp_path)
    inputs = M.read_proof_bundle(path, M._file_sha(path))
    assert set(inputs["blobs"]) == M._needed(inputs, env["proof"]["trusted_review_sha"])
    assert value["legacy_derived_reads"] == 0
    config = runtime_fixture(env, tmp_path, monkeypatch)
    result, manifest = M.create_from_config(
        config_path=config,
        policy_path="unused",
        day=DAY,
        proof_bundle_path=path,
        proof_bundle_file_sha=M._file_sha(path),
        out=env["out"],
        clock=lambda: BEFORE,
    )
    assert result["authorized_rows"] == 1
    assert load(env, manifest)["freeze"].eligible


def test_prepare_partial_capture_refuses_without_more_io(env, tmp_path):
    import json

    (_, _), args = proof_bundle(env, tmp_path)
    capture = args["capture_path"]
    value = json.loads(capture.read_bytes())
    value["status"] = "PARTIAL"
    capture.write_text(json.dumps(value))
    args.update(capture_file_sha=M._file_sha(capture), out=tmp_path / "partial")
    with pytest.raises(M.MorningNotReady, match="COMPLETE_DAILY_CAPTURE"):
        M.prepare_proof_bundle(**args)
    assert not args["out"].exists()


def test_register_is_revalidated_atomic_and_preserves_fence(env, tmp_path, monkeypatch):
    from horseracing_eval.source_exclusive180 import digest
    import json

    _, manifest = create(env)
    config = runtime_fixture(env, tmp_path, monkeypatch)
    original = config.read_bytes()
    args = dict(
        config_path=config,
        policy_path="unused",
        manifest_path=manifest,
        manifest_file_sha=M._file_sha(manifest),
        clock=lambda: AFTER,
    )
    result = M.register_native_morning(**args)
    assert result["morning_inputs"][DAY.isoformat()]["file_sha"] == M._file_sha(
        manifest
    )
    assert result["source_mode_started_at"] == "2026-11-16T00:00:00+00:00"
    assert result["activated_at"] == "2026-11-16T01:00:00+00:00"
    assert result["activation_sha"] == digest(
        {k: v for k, v in result.items() if k != "activation_sha"}
    )
    archive = tmp_path / "artifacts/source-exclusive180/deployment/config-archive"
    assert (
        archive / (hashlib.sha256(original).hexdigest() + ".json")
    ).read_bytes() == original
    registered = config.read_bytes()
    assert json.loads(registered) == M.register_native_morning(**args)
    assert config.read_bytes() == registered
    assert config.stat().st_mode & 0o777 == 0o600


def test_register_changed_raw_proof_does_not_change_config(env, tmp_path, monkeypatch):
    _, manifest = create(env)
    config = runtime_fixture(env, tmp_path, monkeypatch)
    before = config.read_bytes()
    (env["out"] / "raw-proof-bundle.json").write_text("{}")
    with pytest.raises(M.MorningNotReady):
        M.register_native_morning(
            config_path=config,
            policy_path="unused",
            manifest_path=manifest,
            manifest_file_sha=M._file_sha(manifest),
            clock=lambda: AFTER,
        )
    assert config.read_bytes() == before


@pytest.mark.parametrize(
    "payload", [[], {"manifest_path": "/does/not/exist", "file_sha": "a" * 64}]
)
def test_loader_malformed_input_is_typed_unavailable(env, payload):
    with pytest.raises(M.MorningNotReady):
        M.load_native_morning(
            payload,
            history=env["history"],
            entry_receipt=env["entry"],
            expected_entry_receipt_sha=M.identity_sha(env["entry"]),
            expected_history_sha=env["hsha"],
            activation=env["activation"],
            clock=lambda: AFTER,
        )


@pytest.mark.parametrize("error_type", [ValueError, M.MorningNotReady])
def test_cli_generic_uppercase_value_error_cannot_disclose_message(
    env, monkeypatch, capsys, error_type
):
    def fail(**kwargs):
        raise error_type("SYNTHETIC_PRIVATE_TOKEN_123")

    monkeypatch.setattr(M, "create_from_config", fail)
    result = M.main(
        [
            "create",
            "--date",
            DAY.isoformat(),
            "--config",
            "unused",
            "--policy",
            "unused",
            "--proof-bundle",
            "unused",
            "--proof-bundle-sha",
            "a" * 64,
            "--out",
            "unused",
        ]
    )
    captured = capsys.readouterr().out
    assert result == 1 and "SYNTHETIC_PRIVATE_TOKEN" not in captured
    assert '"reason": "' + error_type.__name__ + '"' in captured


def test_capture_plan_only_two_explicit_daily_targets_no_requests(
    env, tmp_path, monkeypatch, capsys
):
    import json
    from scripts.source_exclusive180 import manual

    monkeypatch.setattr(
        manual,
        "strict_policy",
        lambda path: ({"capture_only_dates": [DAY.isoformat()]}, "a" * 64),
    )
    path = tmp_path / "capture-plan.json"
    assert (
        M.main(
            [
                "capture-plan",
                "--date",
                DAY.isoformat(),
                "--policy",
                "unused",
                "--out",
                str(path),
            ]
        )
        == 0
    )
    value = json.loads(path.read_bytes())
    assert len(value["targets"]) == 2
    assert {t["kind"] for t in value["targets"]} == {"KYI", "CYB"}
    assert all(
        t["variant"] == "daily" and t["data_date"] == DAY.isoformat()
        for t in value["targets"]
    )
    assert '"requests_sent": 0' in capsys.readouterr().out


@pytest.mark.parametrize("invalid", ["busy", "mode", "hardlink"])
def test_register_lock_refusal_keeps_config_and_archive_unchanged(
    env, tmp_path, monkeypatch, invalid
):
    import fcntl
    import os

    _, manifest = create(env)
    config = runtime_fixture(env, tmp_path, monkeypatch)
    before = config.read_bytes()
    lock = config.with_name(config.name + ".morning180.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if invalid == "busy":
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif invalid == "mode":
            os.chmod(lock, 0o644)
        else:
            os.link(lock, tmp_path / "second-lock-name")
        with pytest.raises(M.MorningNotReady, match="MORNING_CONFIG_"):
            M.register_native_morning(
                config_path=config,
                policy_path="unused",
                manifest_path=manifest,
                manifest_file_sha=M._file_sha(manifest),
                clock=lambda: AFTER,
            )
    finally:
        os.close(fd)
    assert config.read_bytes() == before
    assert not (tmp_path / "artifacts").exists()
