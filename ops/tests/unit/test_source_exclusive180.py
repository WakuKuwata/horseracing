"""Native dispatch never invokes the legacy pipeline or exposes child output."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from horseracing_db.enums import JobStatus

from horseracing_ops import source_exclusive180 as S
from horseracing_ops import worker


def policy(*, exclusive=True):
    value = {
        "netkeiba_enabled": not exclusive,
        "jrdb_enabled": True,
        "shared_limiter_enabled": True,
        "collection_paused": False,
        "source_interval_seconds": 10,
        "ops_fetch_min_interval_seconds": 10,
        "jrdb_interval_seconds": 5,
        "jra_official_interval_seconds": 10,
        "near_post_source": "jra_official" if exclusive else "netkeiba",
    }
    if exclusive:
        value.update(source_contract_version=S.VERSION, allowed_sources=["jrdb", "jra_official"])
    return value


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ROOT", tmp_path)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy()))
    profile = tmp_path / "private-profile.env"
    profile.write_text("PRIVATE_TEST_PLACEHOLDER")
    profile.chmod(0o600)
    config = tmp_path / "config.json"
    entry = tmp_path / "morning/entries/entry-receipt.json"
    entry.parent.mkdir(parents=True)
    entry.write_text(
        json.dumps(
            {
                "status": "COMMITTED",
                "source_contract_version": S.VERSION,
                "source_contract_sha": S.CONTRACT_SHA,
                "day": "2026-11-21",
                "native_rows": [{"race_id": "202605050701", "race_date": "2026-11-21"}],
            }
        )
    )
    config.write_text(
        json.dumps(
            {
                "status": "ACTIVE",
                "source_contract_version": S.VERSION,
                "source_contract_sha": S.CONTRACT_SHA,
                "entry_receipts": {
                    "2026-11-21": {"path": str(entry), "file_sha": S.file_sha(entry)},
                },
            }
        )
    )
    for name in ("live/.venv/bin/python", "scripts/source_exclusive180/service.py"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("synthetic installed file")
    monkeypatch.setenv(S.POLICY_ENV, str(path))
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
    monkeypatch.setenv("HORSERACING_SOURCE180_DATABASE_PROFILE", str(profile))
    monkeypatch.setenv("HORSERACING_SOURCE180_MODEL_CONFIG", str(config))
    return path


def job(kind="refresh_race"):
    return SimpleNamespace(
        job_type=kind,
        ingestion_job_id=uuid.uuid4(),
        scope_value="202605050701"
        if kind in {"refresh_race", "predict", "recommend"}
        else "2026-11-21",
        summary={"untrusted": "secret"},
        retry_count=0,
        status=JobStatus.RUNNING,
    )


def successful_launch(command, **kwargs):
    def arg(name):
        return command[command.index(name) + 1]

    out = Path(arg("--out"))
    rid = arg("--race-id") if "--race-id" in command else None
    run_id = str(uuid.uuid4())
    version = "mev-ens15-native180-t2m1-v1"
    shared = dict(
        source_contract_version=S.VERSION,
        source_contract_sha=S.CONTRACT_SHA,
        run_id=run_id,
        model_version=version,
        race_id=rid,
    )
    body = {
        **shared,
        "status": "PREPARED",
        "legacy_model_fallback": False,
        "race_date": arg("--date"),
    }
    prepared = out / "compute-receipt.json"
    prepared.write_text(json.dumps(body))
    marker = out / "compute-receipt.committed.json"
    marker.write_text(
        json.dumps(
            {
                **shared,
                "status": "COMMITTED",
                "receipt_file_sha": S.file_sha(prepared),
                "receipt_path": str(prepared),
            }
        )
    )
    result = {
        **shared,
        "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1",
        "status": "NATIVE_REFRESH_COMMITTED",
        "action": arg("--action"),
        "day": arg("--date"),
        "business_write_state": "COMMITTED",
        "owner_fallback": False,
        "legacy_model_fallback": False,
        "old_model_rows_written": 0,
        "main_prediction_rows_written": 0,
        "decision_rows_written": 0,
        "receipt_path": str(prepared),
        "receipt_file_sha": S.file_sha(prepared),
        "commit_marker_path": str(marker),
    }
    (out / "result.json").write_text(json.dumps(result))
    return SimpleNamespace(
        returncode=0, stdout="secret DSN must never be recorded", stderr="private member response"
    )


def test_explicit_legacy_policy_preserves_worker_runner(configured, monkeypatch):
    configured.write_text(json.dumps(policy(exclusive=False)))
    old = Mock()
    monkeypatch.setattr(worker, "run_one", old)
    session, task, fetcher = Mock(), job(), object()
    worker._run_claimed(session, task, fetcher=fetcher)
    old.assert_called_once_with(session, task, fetcher=fetcher)
    assert S.allow_legacy_fetcher()
    session.commit.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"source_contract_version": None},
        {"allowed_sources": None},
        {"allowed_sources": ["jrdb", "netkeiba"]},
        {"netkeiba_enabled": True},
        {"jrdb_enabled": False},
        {"shared_limiter_enabled": False},
        {"jra_official_interval_seconds": 4},
        {"jrdb_interval_seconds": True},
        {"near_post_source": "netkeiba"},
        {"netkeiba_enabled": "false"},
    ],
)
def test_policy_errors_are_terminal_without_old_fetch_or_runner(configured, monkeypatch, change):
    value = policy()
    value.update(change)
    configured.write_text(json.dumps(value))
    old = Mock(side_effect=AssertionError("old runner called"))
    monkeypatch.setattr(worker, "run_one", old)
    session, task = Mock(), job()
    worker._run_claimed(session, task, fetcher=object())
    assert task.status == JobStatus.FAILED and task.retry_count == 0
    assert task.summary["native_status"] == "FAILED"
    old.assert_not_called()
    assert not S.allow_legacy_fetcher()


@pytest.mark.parametrize("key", ["source_contract_version", "allowed_sources"])
def test_half_present_contract_keys_refuse_legacy_fallback(configured, key):
    value = policy()
    del value[key]
    configured.write_text(json.dumps(value))
    task = job()
    assert S.dispatch_claimed(Mock(), task, launch=Mock())
    assert task.status == JobStatus.FAILED
    assert task.error_message == "SOURCE_CONTRACT_KEYS_INCOMPLETE"


@pytest.mark.parametrize("exclusive,binding", [(True, "wrong"), (False, S.VERSION)])
def test_env_contract_disagreement_fails_closed(configured, monkeypatch, exclusive, binding):
    configured.write_text(json.dumps(policy(exclusive=exclusive)))
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", binding)
    task = job()
    assert S.dispatch_claimed(Mock(), task, launch=Mock())
    assert task.status == JobStatus.FAILED


@pytest.mark.parametrize("kind", ["predict", "recommend", "refresh_range"])
def test_mainlineage_jobs_are_skipped_before_subprocess(configured, kind):
    task, launch = job(kind), Mock()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SKIPPED
    assert task.summary["reason"] == "legacy_model_not_source_exclusive"
    launch.assert_not_called()


@pytest.mark.parametrize(
    "variable", ["HORSERACING_SOURCE180_DATABASE_PROFILE", "HORSERACING_SOURCE180_MODEL_CONFIG"]
)
def test_missing_explicit_runtime_is_not_ready_without_launch(configured, monkeypatch, variable):
    monkeypatch.setenv(variable, str(configured.parent / "missing-file"))
    task, launch = job(), Mock()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SKIPPED and task.summary["native_status"] == "NOT_READY"
    launch.assert_not_called()


def test_successful_native_dispatch_binds_receipts_and_discards_stdout(configured, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "private must not be inherited")
    observed = {}

    def launch(command, **kwargs):
        observed.update(command=command, kwargs=kwargs)
        return successful_launch(command, **kwargs)

    task = job()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SUCCEEDED
    assert task.summary["native_status"] == "NATIVE_REFRESH_COMMITTED"
    assert "secret" not in json.dumps(task.summary)
    assert "private member response" not in json.dumps(task.summary)
    assert "DATABASE_URL" not in observed["kwargs"]["env"]
    assert observed["kwargs"]["stdout"] == S.subprocess.DEVNULL
    assert observed["kwargs"]["timeout"] == 600
    assert "--send" in observed["command"] and "--race-id" in observed["command"]
    assert observed["command"][observed["command"].index("--date") + 1] == "2026-11-21"


def test_worker_exclusive_success_never_passes_existing_fetcher_to_legacy(configured, monkeypatch):
    old = Mock(side_effect=AssertionError("old route called"))
    monkeypatch.setattr(worker, "run_one", old)
    monkeypatch.setattr(S.subprocess, "run", successful_launch)
    task = job()
    worker._run_claimed(Mock(), task, fetcher=object())
    assert task.status == JobStatus.SUCCEEDED
    old.assert_not_called()
    assert not S.allow_legacy_fetcher()


@pytest.mark.parametrize("origin", ["manual_ui", "daily_bulk", "corner_backfill"])
def test_only_manual_commit_is_indexed_for_t30(configured, origin):
    task = job()
    task.summary = {"refresh_origin": origin}
    assert S.dispatch_claimed(Mock(), task, launch=successful_launch)
    assert task.status == JobStatus.SUCCEEDED
    index = S.ROOT / "artifacts/source-exclusive180/service/2026-11-21/manual-refresh" / task.scope_value
    files = list(index.glob("*.json"))
    if origin != "manual_ui":
        assert not files
        return
    published, = files
    body = json.loads(published.read_text())
    assert body["job_id"] == str(task.ingestion_job_id)
    assert body["result_file_sha"] == task.summary["native_result_file_sha"]
    assert body["commit_file_sha"] == task.summary["native_commit_file_sha"]


@pytest.mark.parametrize("failure", ["wrong_model", "missing_commit", "wrong_contract"])
def test_unqualified_child_output_is_terminal_failure(configured, failure):
    def launch(command, **kwargs):
        process = successful_launch(command, **kwargs)
        out = Path(command[command.index("--out") + 1])
        if failure == "missing_commit":
            (out / "compute-receipt.committed.json").unlink()
        else:
            path = out / "result.json"
            value = json.loads(path.read_text())
            value["model_version" if failure == "wrong_model" else "source_contract_sha"] = (
                "legacy-invalid"
            )
            path.write_text(json.dumps(value))
        return process

    task = job()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED and task.retry_count == 0


def test_timeout_or_private_exception_is_never_recorded_or_retried(configured):
    task = job()
    launch = Mock(side_effect=RuntimeError("postgresql://private secret"))
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED and task.retry_count == 0
    assert task.error_message == "NATIVE_DISPATCH_FAILED"
    assert "private" not in json.dumps(task.summary)


def test_native_dispatch_state_commit_failure_never_saves_or_logs_driver_text(
    configured, monkeypatch, caplog, capsys
):
    marker = "SYNTHETIC_PRIVATE_TOKEN_123"
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", S.VERSION)
    monkeypatch.setattr(S.subprocess, "run", successful_launch)
    session = Mock()
    session.commit.side_effect = [ValueError(marker), ValueError(marker), None]
    task = job()
    worker._run_claimed(session, task)
    assert task.status == JobStatus.FAILED and task.retry_count == 0
    assert task.error_message == "NATIVE_DISPATCH_STATE_UNAVAILABLE"
    assert task.summary["reason"] == "NATIVE_DISPATCH_STATE_UNAVAILABLE"
    assert marker not in json.dumps(task.summary) + caplog.text + capsys.readouterr().out


def test_native_outer_failure_while_db_remains_down_exposes_only_fixed_exception(
    configured, monkeypatch, caplog
):
    import traceback

    marker = "SYNTHETIC_PRIVATE_TOKEN_123"
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", S.VERSION)
    monkeypatch.setattr(S, "dispatch_claimed", Mock(side_effect=ValueError(marker)))
    session = Mock()
    session.commit.side_effect = ValueError(marker)
    task = job()
    with pytest.raises(RuntimeError, match="^NATIVE_DISPATCH_STATE_UNAVAILABLE$") as caught:
        worker._run_claimed(session, task)
    formatted = "".join(traceback.format_exception(caught.type, caught.value, caught.tb))
    assert marker not in formatted + caplog.text + json.dumps(task.summary)
    assert task.retry_count == 0


def test_legacy_outer_failure_keeps_existing_retry_behavior(configured, monkeypatch):
    configured.write_text(json.dumps(policy(exclusive=False)))
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
    monkeypatch.setattr(worker, "run_one", Mock(side_effect=ValueError("legacy fixture error")))
    session, task = Mock(), job()
    task.max_retry = 0
    worker._run_claimed(session, task)
    assert task.status == JobStatus.FAILED
    assert task.error_message == "legacy fixture error"


@pytest.mark.parametrize("kind", ["refresh_day", "expected_return"])
def test_date_scoped_jobs_use_native_day_idle_contract(configured, kind):
    observed = {}

    def launch(command, **kwargs):
        observed["command"] = command
        observed["timeout"] = kwargs["timeout"]
        out = Path(command[command.index("--out") + 1])
        value = {
            "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1",
            "source_contract_version": S.VERSION,
            "source_contract_sha": S.CONTRACT_SHA,
            "status": "NATIVE_DAY_IDLE",
            "action": command[command.index("--action") + 1],
            "day": "2026-11-21",
            "race_id": None,
            "races": [],
            "requests_sent": 0,
            "business_rows_written": 0,
            "business_write_state": "NOT_STARTED",
            "owner_fallback": False,
            "legacy_model_fallback": False,
            "old_model_rows_written": 0,
            "main_prediction_rows_written": 0,
            "decision_rows_written": 0,
        }
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=0)

    task = job(kind)
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SUCCEEDED
    assert task.summary["native_status"] == "NATIVE_DAY_IDLE"
    assert "--race-id" not in observed["command"]
    assert observed["timeout"] == 3600
    assert observed["command"][observed["command"].index("--action") + 1] == (
        "quote" if kind == "expected_return" else "refresh"
    )


@pytest.mark.parametrize("reused", [False, True])
def test_day_entry_job_reports_verified_count_without_child_refreshes(configured, reused):
    config = configured.parent / "config.json"
    model = json.loads(config.read_text())
    metadata = model["entry_receipts"]["2026-11-21"]
    receipt = Path(metadata["path"])
    body = json.loads(receipt.read_text())
    body.update(write_profile="current", decode_profile="jrdb_canonical",
                legacy_mapping_dependency=False, entries=1, races=1)
    receipt.write_text(json.dumps(body))
    metadata["file_sha"] = S.file_sha(receipt)
    metadata["semantic_sha"] = S.hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    config.write_text(json.dumps(model))

    def launch(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        value = {
            "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1", "action": "refresh",
            "source_contract_version": S.VERSION, "source_contract_sha": S.CONTRACT_SHA,
            "status": "NATIVE_DAY_ENTRIES_READY", "day": "2026-11-21", "race_id": None,
            "requests_sent": 0 if reused else 3, "business_rows_written": 0 if reused else 2,
            "business_write_state": "NOT_STARTED" if reused else "COMMITTED",
            "owner_fallback": False, "legacy_model_fallback": False,
            "old_model_rows_written": 0, "main_prediction_rows_written": 0,
            "decision_rows_written": 0, "entry_reused": reused,
            "entry_receipt_path": str(receipt), "entry_receipt_file_sha": metadata["file_sha"],
        }
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=0)

    task = job("refresh_day")
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SUCCEEDED
    assert task.summary["races"] == 1
    assert task.summary["kind"] == ("entries_reused" if reused else "entries")
    assert "race_ids" not in task.summary


@pytest.mark.parametrize("partial", [False, True])
def test_day_commits_validate_every_race_and_keep_partial_proof(configured, partial):
    def launch(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        rid = "202605050701"
        child = out / "races" / rid
        child.mkdir(parents=True)
        child_command = list(command)
        child_command[child_command.index("--out") + 1] = str(child)
        child_command.extend(["--race-id", rid])
        successful_launch(child_command, **kwargs)
        execution = json.loads((child / "result.json").read_text())
        value = {
            **execution,
            "race_id": None,
            "status": "NOT_READY" if partial else "NATIVE_DAY_REFRESH_COMMITTED",
            "races": [execution],
            "business_write_state": "COMMIT_NOT_CONFIRMED" if partial else "COMMITTED",
            "business_rows_written": None if partial else 1,
            "reasons": ["NATIVE_SCOPE_NOT_READY"] if partial else [],
        }
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=2 if partial else 0)

    task = job("refresh_day")
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == (JobStatus.FAILED if partial else JobStatus.SUCCEEDED)
    assert len(task.summary["native_receipts"]) == 1
    assert task.retry_count == 0


def test_day_timeout_covers_the_maximum_36_race_fanout(configured):
    def launch(command, **kwargs):
        assert kwargs["timeout"] == S.DAY_SERVICE_TIMEOUT_SECONDS == 3600
        out = Path(command[command.index("--out") + 1])
        children = []
        for venue in ("05", "08", "03"):
            for number in range(1, 13):
                rid = f"2026{venue}0507{number:02d}"
                child = out / "races" / rid
                child.mkdir(parents=True)
                child_command = list(command)
                child_command[child_command.index("--out") + 1] = str(child)
                child_command.extend(["--race-id", rid])
                successful_launch(child_command, **kwargs)
                children.append(json.loads((child / "result.json").read_text()))
        value = {**children[0], "race_id": None, "races": children,
                 "status": "NATIVE_DAY_REFRESH_COMMITTED", "business_write_state": "COMMITTED"}
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=0)

    task = job("refresh_day")
    S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SUCCEEDED
    assert len(task.summary["native_receipts"]) == 36


def test_bad_later_day_receipt_does_not_erase_verified_commit_proof(configured):
    def launch(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        children = []
        for number in (1, 2):
            rid = f"2026050507{number:02d}"
            child = out / "races" / rid
            child.mkdir(parents=True)
            child_command = list(command)
            child_command[child_command.index("--out") + 1] = str(child)
            child_command.extend(["--race-id", rid])
            successful_launch(child_command, **kwargs)
            children.append(json.loads((child / "result.json").read_text()))
        (out / "races/202605050702/compute-receipt.committed.json").unlink()
        value = {**children[0], "race_id": None, "races": children,
                 "status": "NATIVE_DAY_REFRESH_COMMITTED", "business_write_state": "COMMITTED"}
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=0)

    task = job("refresh_day")
    S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED and task.retry_count == 0
    assert [row["race_id"] for row in task.summary["native_receipts"]] == ["202605050701"]
    assert Path(task.summary["native_receipts"][0]["native_receipt_path"]).is_file()


def refused_child(out, rid):
    folder = out / "races" / rid
    folder.mkdir(parents=True, exist_ok=True)
    body = {"status": "NOT_READY", "source_contract_version": S.VERSION,
            "source_contract_sha": S.CONTRACT_SHA, "day": "2026-11-21", "race_id": rid,
            "reasons": ["NATIVE_OFFICIAL_RESULT_PENDING"], "requests_sent": 1,
            "business_rows_written": 0, "business_write_state": "REFUSED", "committed": False}
    path = folder / "race-result.json"
    path.write_text(json.dumps(body))
    return {**body, "child_result_path": str(path), "child_result_file_sha": S.file_sha(path)}


@pytest.mark.parametrize("pending_first", [True, False])
def test_partial_day_keeps_commits_and_typed_refusals_without_retry(configured, pending_first):
    def launch(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        rid = "202605050702"
        child = out / "races" / rid
        child.mkdir(parents=True)
        child_command = list(command)
        child_command[child_command.index("--out") + 1] = str(child)
        child_command.extend(["--race-id", rid])
        successful_launch(child_command, **kwargs)
        committed = json.loads((child / "result.json").read_text())
        pending = refused_child(out, "202605050701")
        value = {**committed, "race_id": None, "status": "NATIVE_DAY_REFRESH_PARTIAL",
                 "business_write_state": "PARTIALLY_COMMITTED",
                 "races": [pending, committed] if pending_first else [committed, pending]}
        (out / "result.json").write_text(json.dumps(value))
        return SimpleNamespace(returncode=2)

    task = job("refresh_day")
    S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.PARTIAL and task.retry_count == 0
    assert task.summary["native_status"] == "NATIVE_DAY_REFRESH_PARTIAL"
    assert task.summary["reason"] == "NATIVE_DAY_RACE_NOT_COMMITTED"
    assert [r["race_id"] for r in task.summary["native_receipts"]] == ["202605050702"]
    assert [r["race_id"] for r in task.summary["native_race_failures"]] == ["202605050701"]


@pytest.mark.parametrize("status", [JobStatus.FAILED, JobStatus.PARTIAL, JobStatus.SUCCEEDED])
def test_batch_reports_verified_native_progress_without_child_jobs(status):
    from horseracing_ops.routers.jobs import get_batch

    session, task = Mock(), job("refresh_day")
    task.status = status
    task.summary = {
        "native_receipts": [{"race_id": "202605050701"}],
        "native_race_failures": [] if status == JobStatus.SUCCEEDED else [{"race_id": "202605050702"}],
    }
    session.get.return_value = task
    batch = get_batch(str(task.ingestion_job_id), session=session)
    assert batch.status == status
    assert batch.succeeded == 1 and batch.skipped == (status != JobStatus.SUCCEEDED)
    assert batch.total == batch.succeeded + batch.skipped and batch.children == []


def test_all_day_children_refused_is_failed_not_ready_without_commit_proof(configured):
    def launch(command, **kwargs):
        successful_launch(command, **kwargs)
        out = Path(command[command.index("--out") + 1])
        path = out / "result.json"
        value = json.loads(path.read_text())
        value.update(status="NOT_READY", business_write_state="REFUSED",
                     reasons=["NATIVE_DAY_RACES_UNAVAILABLE"],
                     races=[refused_child(out, "202605050701")])
        path.write_text(json.dumps(value))
        return SimpleNamespace(returncode=2)

    task = job("refresh_day")
    S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED and task.retry_count == 0
    assert task.summary["native_status"] == "NOT_READY"
    assert task.summary["native_receipts"] == []
    assert len(task.summary["native_race_failures"]) == 1


def test_real_single_race_service_shape_retains_races_duplicate(configured):
    def launch(command, **kwargs):
        process = successful_launch(command, **kwargs)
        path = Path(command[command.index("--out") + 1]) / "result.json"
        value = json.loads(path.read_text())
        value["races"] = [{"race_id": value["race_id"], "status": value["status"]}]
        path.write_text(json.dumps(value))
        return process

    task = job()
    S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SUCCEEDED


@pytest.mark.parametrize("kind,grace", [("refresh_race", 660), ("refresh_day", 3660), ("expected_return", 3660)])
def test_native_orphan_grace_tracks_service_children_even_when_policy_is_unknown(monkeypatch, kind, grace):
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", S.VERSION)
    monkeypatch.setenv(S.POLICY_ENV, "/missing/policy.json")
    now = dt.datetime(2026, 11, 21, 1, 0, tzinfo=dt.UTC)
    monkeypatch.setattr(worker, "_now", lambda: now)
    task = job(kind)
    task.started_at = now - dt.timedelta(seconds=grace - 1)
    task.max_retry = 5
    session = Mock()
    session.scalars.return_value.all.return_value = [task]
    assert worker.recover_orphaned(session, inflight=set()) == 0
    assert task.status == JobStatus.RUNNING
    task.started_at = now - dt.timedelta(seconds=grace)
    assert worker.recover_orphaned(session, inflight=set()) == 1
    assert task.status == JobStatus.QUEUED and task.retry_count == 1


@pytest.mark.parametrize("kind", ["refresh_race", "refresh_day"])
def test_legacy_io_orphans_still_recover_immediately(monkeypatch, kind):
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
    task = job(kind)
    task.started_at = dt.datetime.now(dt.UTC)
    task.max_retry = 5
    session = Mock()
    session.scalars.return_value.all.return_value = [task]
    assert worker.recover_orphaned(session, inflight=set()) == 1
    assert task.status == JobStatus.QUEUED and task.retry_count == 1


@pytest.mark.parametrize("recovery", ["shutdown", "stale"])
@pytest.mark.parametrize("kind,grace", [("refresh_race", 660), ("refresh_day", 3660), ("expected_return", 3660)])
def test_native_shutdown_and_stale_recovery_respect_detached_child_grace(monkeypatch, recovery, kind, grace):
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", S.VERSION)
    monkeypatch.setenv(S.POLICY_ENV, "/unavailable/policy.json")
    now = dt.datetime(2026, 11, 21, 1, 0, tzinfo=dt.UTC)
    monkeypatch.setattr(worker, "_now", lambda: now)
    task = job(kind)
    task.started_at = now - dt.timedelta(seconds=grace - 1)
    task.max_retry = 5
    monkeypatch.setattr(worker, "inflight_ids", lambda: {task.ingestion_job_id})
    session = Mock()
    session.scalars.return_value.all.return_value = [task]
    recover = worker.requeue_inflight if recovery == "shutdown" else worker.recover_stale
    assert recover(session) == 0
    assert task.status == JobStatus.RUNNING
    task.started_at = now - dt.timedelta(seconds=grace)
    assert recover(session) == 1
    assert task.status == JobStatus.QUEUED and task.retry_count == 1


def test_legacy_shutdown_still_requeues_io_immediately(monkeypatch):
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
    task = job()
    task.started_at = dt.datetime.now(dt.UTC)
    task.max_retry = 5
    monkeypatch.setattr(worker, "inflight_ids", lambda: {task.ingestion_job_id})
    session = Mock()
    session.scalars.return_value.all.return_value = [task]
    assert worker.requeue_inflight(session) == 1
    assert task.status == JobStatus.QUEUED


def test_race_absent_from_registered_entries_is_skipped(configured):
    task, launch = job(), Mock()
    task.scope_value = "202605050702"
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.SKIPPED
    assert task.summary["reason"] == "NATIVE_RACE_DATE_UNAVAILABLE"
    launch.assert_not_called()


def test_modified_entry_receipt_cannot_supply_race_date(configured):
    entry = configured.parent / "morning/entries/entry-receipt.json"
    entry.write_text(entry.read_text() + "\n")
    task, launch = job(), Mock()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED
    assert task.summary["reason"] == "NATIVE_ENTRY_RECEIPT_INVALID"
    launch.assert_not_called()


def settlement_launch(command, *, filled=None, enriched=None, **kwargs):
    out = Path(command[command.index("--out") + 1])
    day = command[command.index("--date") + 1]
    rid = command[command.index("--race-id") + 1]
    common = dict(source_contract_version=S.VERSION, source_contract_sha=S.CONTRACT_SHA, day=day)
    written = 2 + (enriched if enriched is not None else filled or 0)

    def signed(value, field):
        import hashlib

        value[field] = hashlib.sha256(
            json.dumps(
                value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        return value

    source = signed(
        {
            **common,
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1",
            "status": "PREPARED",
            "race_id": rid,
            "official_receipt_shas": ["a" * 64],
            "entry_receipt_sha": "b" * 64,
            "source_policy_sha256": "c" * 64,
        },
        "receipt_sha",
    )
    source_path = out / "settlement-source.json"
    source_path.write_text(json.dumps(source))
    body = signed(
        {
            **common,
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_WRITE_V1",
            "status": "STAGED",
            "race_ids": [rid],
            "official_receipt_shas": source["official_receipt_shas"],
            "entry_receipt_sha": source["entry_receipt_sha"],
            "source_policy_sha256": source["source_policy_sha256"],
            "payout_unit": "JPY_PER_100_YEN",
            "fact_rows_inserted": 2,
            **({"last_3f_rows_filled": filled} if filled is not None else {}),
            **({"result_rows_enriched": enriched} if enriched is not None else {}),
            "legacy_results_modified": 0,
            "prediction_rows_written": 0,
            "decision_rows_written": 0,
            "purchase_rows_written": 0,
            "horse_rows_written": 0,
            "new_fits": 0,
        },
        "receipt_sha",
    )
    path = out / "settlement-receipt.json"
    path.write_text(json.dumps(body))
    marker = signed(
        {
            **common,
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1",
            "status": "COMMITTED",
            "race_id": rid,
            "receipt_path": str(path),
            "receipt_file_sha": S.file_sha(path),
            "receipt_sha": body["receipt_sha"],
            "source_path": str(source_path),
            "source_file_sha": S.file_sha(source_path),
            "written": written,
        },
        "commit_sha",
    )
    marker_path = out / "settlement-receipt.committed.json"
    marker_path.write_text(json.dumps(marker))
    result = {
        **common,
        "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1",
        "action": command[command.index("--action") + 1],
        "race_id": rid,
        "status": "NATIVE_RESULTS_COMMITTED",
        "business_write_state": "COMMITTED",
        "business_rows_written": written,
        "owner_fallback": False,
        "legacy_model_fallback": False,
        "old_model_rows_written": 0,
        "main_prediction_rows_written": 0,
        "decision_rows_written": 0,
        "receipt_path": str(path),
        "receipt_file_sha": S.file_sha(path),
        "commit_marker_path": str(marker_path),
    }
    (out / "result.json").write_text(json.dumps(result))
    return SimpleNamespace(returncode=0)


@pytest.mark.parametrize("filled,enriched", [(None, None), (15, None), (11, 11), (0, 4)])
def test_post_race_settlement_requires_raw_commit_proof_but_no_model_run(configured, filled, enriched):
    task = job()
    assert S.dispatch_claimed(
        Mock(), task,
        launch=lambda command, **kwargs: settlement_launch(command, filled=filled, enriched=enriched),
    )
    assert task.status == JobStatus.SUCCEEDED
    assert task.summary["native_status"] == "NATIVE_RESULTS_COMMITTED"
    assert task.summary["native_receipt_kind"] == "settlement"
    assert "model_version" not in task.summary and "run_id" not in task.summary


@pytest.mark.parametrize("damage", ["source_changed", "missing_commit", "pretend_prediction"])
def test_settlement_cannot_bypass_original_proof_or_predictive_model_gate(configured, damage):
    def launch(command, **kwargs):
        process = settlement_launch(command, **kwargs)
        out = Path(command[command.index("--out") + 1])
        if damage == "source_changed":
            (out / "settlement-source.json").write_text("{}")
        elif damage == "missing_commit":
            (out / "settlement-receipt.committed.json").unlink()
        else:
            path = out / "result.json"
            result = json.loads(path.read_text())
            result["status"] = "NATIVE_REFRESH_COMMITTED"
            path.write_text(json.dumps(result))
        return process

    task = job()
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    assert task.status == JobStatus.FAILED and task.retry_count == 0


@pytest.mark.parametrize("kind", ["refresh_day", "expected_return"])
def test_mixed_pre_and_post_day_receipts_only_settle_for_refresh(configured, kind):
    def launch(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        races = []
        for rid, execute in [
            ("202605050701", successful_launch),
            ("202605050702", settlement_launch),
        ]:
            child = out / "races" / rid
            child.mkdir(parents=True)
            args = list(command)
            args[args.index("--out") + 1] = str(child)
            args.extend(["--race-id", rid])
            execute(args, **kwargs)
            races.append(json.loads((child / "result.json").read_text()))
        result = {
            **races[0],
            "race_id": None,
            "status": "NATIVE_DAY_REFRESH_COMMITTED",
            "races": races,
        }
        (out / "result.json").write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    task = job(kind)
    assert S.dispatch_claimed(Mock(), task, launch=launch)
    if kind == "refresh_day":
        assert task.status == JobStatus.SUCCEEDED
        assert [r["native_receipt_kind"] for r in task.summary["native_receipts"]] == [
            "prediction",
            "settlement",
        ]
    else:
        assert task.status == JobStatus.FAILED
        assert task.error_message == "NATIVE_QUOTE_SETTLEMENT_FORBIDDEN"


@pytest.mark.parametrize(("interval", "accepted"), [(5, True), (5.0, True), (4.99, False)])
def test_official_interval_floor_is_five_seconds(tmp_path, interval, accepted):
    # spec 206: the user lowered the JRA official interval from 10 s to 5 s on 2026-12-05.
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({**policy(), "jra_official_interval_seconds": interval}))
    env = {S.POLICY_ENV: str(path)}
    if accepted:
        assert S.source_mode(env=env)[0] != "legacy"
    else:
        with pytest.raises(S.DispatchRefused, match="SOURCE_INTERVAL_INVALID"):
            S.source_mode(env=env)
