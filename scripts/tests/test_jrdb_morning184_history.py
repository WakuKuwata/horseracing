"""Synthetic originals and temporary config only: no network, DB or fitting."""

import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_morning184 import history as H
from scripts.tests.test_source_exclusive180_history import base_raw
from scripts.tests.test_source_exclusive180_rolling_history import (
    bundle,
    calendar,
    page,
)

DAY = dt.date(2026, 11, 22)
PRIOR = DAY - dt.timedelta(days=1)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    import socket

    import httpx
    import lightgbm
    import psycopg
    import sqlalchemy

    def forbidden(*_args, **_kwargs):
        pytest.fail("External IO, database and model fitting forbidden")

    for obj, name in (
        (httpx.Client, "request"),
        (lightgbm, "train"),
        (psycopg, "connect"),
        (socket, "create_connection"),
        (sqlalchemy, "create_engine"),
    ):
        monkeypatch.setattr(obj, name, forbidden)
    root = tmp_path
    config_dir = root / "config"
    config_dir.mkdir()
    source_policy = Path(__file__).resolve().parents[2] / "config/source-exclusive180.json"
    policy = put(config_dir / "source-operations.json", json.loads(source_policy.read_bytes()))
    artifact_root = root / "artifacts/runs"
    artifact_root.mkdir(parents=True)
    original_root = root / "artifacts/base"
    original_root.mkdir()
    raw = base_raw()
    raw_path = original_root / "raw.parquet"
    raw.to_parquet(raw_path, index=False)
    watermark = {
        "status": "NATIVE_HISTORY_COMPLETE",
        "base_through": "2026-11-08",
        "through": "2026-11-08",
        "verified_through": "2026-11-08",
        "source_contract_sha": H.contract.CONTRACT_SHA,
        "history_days": [],
        "race_coverage": [],
        "rows_added": 0,
        "unexplained_races": 0,
        "explicitly_unavailable": {},
        "raw_rows_sha": H.native_frame_sha(raw),
    }
    manifest = {
        "status": "DATA_READY",
        "history_watermark": watermark,
        "raw_rows_sha": watermark["raw_rows_sha"],
        "raw_file_sha": H.file_sha(raw_path),
    }
    manifest_path = put(original_root / "manifest.json", manifest)
    quality_path = put(root / "artifacts/quality.json", {"status": "PASS"})
    cal = calendar([PRIOR])
    config = {
        "status": "ACTIVE",
        "source_contract_sha": H.contract.CONTRACT_SHA,
        "source_contract_version": H.contract.VERSION,
        "history_raw_path": str(raw_path),
        "history_raw_file_sha": H.file_sha(raw_path),
        "history_raw_rows_sha": watermark["raw_rows_sha"],
        "history_manifest_path": str(manifest_path),
        "history_manifest_file_sha": H.file_sha(manifest_path),
        "history_watermark": watermark,
        "quality_path": str(quality_path),
        "quality_file_sha": H.file_sha(quality_path),
        "official_calendar_file_sha": "c" * 64,
        "entry_receipts": {},
        "morning_inputs": {},
        "workout_inputs": {"2026-11-14": {"original": "keep"}},
        "jrdb112_adoption": {"original": "keep"},
        "completed_receipt_shas": {"original": "keep"},
        "code_hashes": {"original": "keep"},
        "source_mode_started_at": "immutable-original",
    }
    config["activation_sha"] = H.identity_sha(config)
    config_path = put(config_dir / "model.json", config)
    settings = SimpleNamespace(
        owner_root=root,
        model_config_path=config_path,
        policy_path=policy,
        database_profile=root / "private.env",
        artifact_root=artifact_root,
    )
    data_dir = root / "artifacts/raw"
    data_dir.mkdir()
    native = bundle(data_dir, PRIOR)
    official = page(data_dir, PRIOR)
    rows = [{"race_id": f"2026050505{number:02d}", "track_type": "芝"} for number in range(1, 13)]
    entry = {"native_rows": rows}
    state = SimpleNamespace(
        settings=settings,
        config=config_path,
        original=copy.deepcopy(config),
        out=artifact_root / "2026-11-22/morning/history",
        now=dt.datetime(2026, 11, 22, 8, tzinfo=H.JST),
        calls=[],
        native=native,
        official=official,
        has_page=True,
        required=[PRIOR],
        cal=cal,
        validation=[],
    )

    def context(_settings, target):
        c = H.read(config_path)
        m = H.read(c["history_manifest_path"])
        needed = [
            day
            for day in state.required
            if day > dt.date.fromisoformat(c["history_watermark"]["through"])
        ]
        return (
            root,
            config_path,
            policy,
            artifact_root,
            c,
            m,
            state.cal,
            state.required,
            needed,
        )

    monkeypatch.setattr(H, "_context", context)
    monkeypatch.setattr(H, "_entry", lambda *_: (entry, native))
    monkeypatch.setattr(H, "_pages", lambda *_: [official] if state.has_page else [])
    monkeypatch.setattr(
        H.contract,
        "validate_activation",
        lambda value, **kwargs: state.validation.append(copy.deepcopy(value)),
    )
    return state


def run(env, **kwargs):
    return H.ensure_history(env.settings, DAY, env.out, clock=lambda: env.now, **kwargs)


def test_already_ready_is_read_only_without_creating_output(env):
    env.required = []
    before = env.config.read_bytes()
    value = run(env)
    assert value["status"] == "UNCHANGED" and value["requests_sent"] == 0
    assert env.config.read_bytes() == before and not env.out.exists()


def test_real_incremental_recipe_and_cumulative_publication_preserve_adoption(env):
    before = H.read(env.config)
    value = run(env)
    assert value["status"] == "READY" and value["requests_sent"] == 0
    current = H.read(env.config)
    for key in (
        before.keys() - {"activation_sha"} - set(k for k in before if k.startswith("history_"))
    ):
        assert current[key] == before[key]
    actual_consumer = pd.read_parquet(current["history_raw_path"])
    assert str(actual_consumer.frame.dtype) == "Int64"
    assert actual_consumer.frame.iloc[0] == 1 and actual_consumer.frame.iloc[1:].isna().all()
    assert H.native_frame_sha(actual_consumer) == current["history_raw_rows_sha"]
    assert current["history_watermark"]["base_through"] == "2026-11-08"
    assert current["history_watermark"]["history_days"] == [str(PRIOR)]
    assert len(current["history_watermark"]["race_coverage"]) == 12
    assert H.read(current["history_fast_seal_path"])["canonical_verified_before_sealing"] is True
    assert current["activation_sha"] == H.identity_sha(
        {k: v for k, v in current.items() if k != "activation_sha"}
    )
    again = run(env)
    assert again["status"] == "UNCHANGED"


@pytest.mark.parametrize("group", ["morning_inputs", "workout_inputs"])
def test_history_cannot_change_after_current_day_seal(env, group):
    value = H.read(env.config)
    value[group][str(DAY)] = {"manifest_path": "already sealed"}
    put(env.config, value)
    before = env.config.read_bytes()
    result = run(env)
    assert result["reason"] == "HISTORY_CURRENT_DAY_ALREADY_SEALED"
    assert env.config.read_bytes() == before and not env.out.exists()


def test_0900_cutoff_is_not_backdated(env):
    env.now = env.now.replace(hour=9)
    before = env.config.read_bytes()
    assert run(env)["reason"] == "HISTORY_UPDATE_AFTER_0900"
    assert env.config.read_bytes() == before and not env.out.exists()


def test_only_missing_venue_uses_native_results_callback(env):
    env.has_page = False

    def results(day, race_id, out, clock):
        env.calls.append((day, race_id))
        env.has_page = True
        return {"status": "NATIVE_RESULTS_COMMITTED", "requests_sent": 4}

    value = run(env, results_runner=results)
    assert value["status"] == "READY" and value["requests_sent"] == 4
    assert env.calls == [(PRIOR, "202605050501")]


@pytest.mark.parametrize(
    "reason,state,expected",
    [
        ("FetchRefused", "NOT_STARTED", "HISTORY_OFFICIAL_SOURCE_REFUSED"),
        (
            "OtherSafeCode",
            "COMMIT_NOT_CONFIRMED",
            "HISTORY_SETTLEMENT_COMMIT_UNCONFIRMED",
        ),
    ],
)
def test_source_refusal_or_unknown_commit_stops_without_retry(env, reason, state, expected):
    env.has_page = False
    env.cal["venues_by_day"][str(PRIOR)] = ["05", "08"]
    before = env.config.read_bytes()

    def results(*args):
        env.calls.append(args)
        return {
            "status": "NOT_READY",
            "reasons": [reason],
            "business_write_state": state,
            "requests_sent": 1,
        }

    value = run(env, results_runner=results)
    assert value["reason"] == expected and value["retryable"] is False
    assert len(env.calls) == 1 and env.config.read_bytes() == before


def test_incomplete_official_raw_never_updates_watermark(env):
    env.has_page = False
    before = env.config.read_bytes()
    result = run(
        env,
        results_runner=lambda *_: {
            "status": "NATIVE_RESULTS_COMMITTED",
            "requests_sent": 1,
        },
    )
    assert result["reason"] == "HISTORY_OFFICIAL_RAW_INCOMPLETE"
    assert env.config.read_bytes() == before


def test_competing_config_update_is_not_overwritten(env):
    env.has_page = False

    def results(*args):
        value = H.read(env.config)
        value["other_operator_field"] = "must stay"
        put(env.config, value)
        env.has_page = True
        return {"status": "NATIVE_RESULTS_COMMITTED", "requests_sent": 1}

    value = run(env, results_runner=results)
    assert value["reason"] == "HISTORY_CONFIG_CONCURRENTLY_CHANGED"
    assert H.read(env.config)["other_operator_field"] == "must stay"


def test_shared_morning_lock_prevents_registration(env):
    lock = env.config.with_name(env.config.name + ".morning180.lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    before = env.config.read_bytes()
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(env)["reason"] == "HISTORY_CONFIG_REGISTRATION_BUSY"
    finally:
        os.close(fd)
    assert env.config.read_bytes() == before


def test_cumulative_merge_retains_previous_coverage_and_refuses_cancelled(env):
    previous = {
        "base_through": "2026-11-08",
        "through": "2026-11-15",
        "history_days": ["2026-11-15"],
        "race_coverage": [
            {
                "race_id": "old",
                "state": "published",
                "expected_entries": 2,
                "observed_entries": 2,
            }
        ],
    }
    incremental = {
        "status": "NATIVE_HISTORY_COMPLETE",
        "through": "2026-11-21",
        "history_days": ["2026-11-21"],
        "unexplained_races": 0,
        "unresolved_count": 0,
        "race_coverage": [
            {
                "race_id": "new",
                "state": "published",
                "expected_entries": 3,
                "observed_entries": 3,
            }
        ],
    }
    merged = H.merge_watermark(previous, incremental, [dt.date(2026, 11, 15), PRIOR])
    assert merged["base_through"] == "2026-11-08" and len(merged["race_coverage"]) == 2
    incremental["race_coverage"][0]["state"] = "cancelled"
    with pytest.raises(
        H.HistoryNotReady, match="HISTORY_CANCELLED_OR_INCOMPLETE_SCOPE_UNSUPPORTED"
    ):
        H.merge_watermark(previous, incremental, [dt.date(2026, 11, 15), PRIOR])


def test_foreign_exception_text_is_not_exposed(env, monkeypatch):
    monkeypatch.setattr(H, "_context", lambda *_: (_ for _ in ()).throw(ValueError("secret-token")))
    value = run(env)
    assert value["reason"] == "HISTORY_ADVANCEMENT_FAILED" and "secret-token" not in str(value)


def test_fast_seal_metadata_is_reverified_before_a_ready_claim(tmp_path):
    config = {
        "history_manifest_file_sha": "a" * 64,
        "history_raw_file_sha": "b" * 64,
        "history_raw_rows_sha": "c" * 64,
    }
    seal = {
        "status": "NATIVE_HISTORY_FAST_SEAL_READY",
        "source_contract_sha": H.contract.CONTRACT_SHA,
        "source_contract_version": H.contract.VERSION,
        "manifest_file_sha": config["history_manifest_file_sha"],
        "raw_file_sha": config["history_raw_file_sha"],
        "raw_rows_sha": config["history_raw_rows_sha"],
        "canonical_verified_before_sealing": True,
        "frame_sha_codec": H.seals.FAST_FRAME_CODEC,
        "frame_sha_runtime": H.seals.fast_seal_runtime(),
        "seal_source_sha": H.file_sha(H.seals.__file__),
    }
    seal["seal_sha"] = H.identity_sha(seal)
    path = put(tmp_path / "fast.json", seal)
    config.update(history_fast_seal_path=str(path), history_fast_seal_file_sha=H.file_sha(path))
    assert H._verify_fast_seal(config) == seal
    seal["raw_rows_sha"] = "changed"
    seal["seal_sha"] = H.identity_sha({k: v for k, v in seal.items() if k != "seal_sha"})
    put(path, seal)
    config["history_fast_seal_file_sha"] = H.file_sha(path)
    with pytest.raises(H.HistoryNotReady, match="HISTORY_BASE_FAST_SEAL_INVALID"):
        H._verify_fast_seal(config)
