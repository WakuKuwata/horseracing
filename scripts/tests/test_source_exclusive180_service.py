"""Native runtime wiring uses synthetic artifacts/SQLite and never external services."""

from __future__ import annotations

import datetime as dt
from contextlib import contextmanager
import json
from types import SimpleNamespace
import uuid

import pytest
from sqlalchemy import event, select
from sqlalchemy.schema import CreateTable

from horseracing_db.models.core import Jockey, Race, RaceHorse
from horseracing_db.models.market_ev import MarketEvPrediction
from horseracing_db.models.provenance import RaceFieldProvenance, RaceHorseFieldProvenance
from horseracing_training.source_exclusive180.production import NativePrediction
from horseracing_training.source_exclusive180.dataset import native_frame_sha
from horseracing_training.source_exclusive180.dataset import NativeDataset
from scripts.source_exclusive180 import service as S
from scripts.tests.test_source_exclusive180_manual import setup as setup
from scripts.tests.test_source_exclusive180_entries import (
    bundle as bundle,
    session as session,
    POLICY,
    DAY,
    NOW,
    RID,
)
from training.tests.unit.test_source_exclusive180_production import (
    projection as projection,
    CUTOFF,
)


class FakeBackend:
    requests_sent = 0
    database_connected = False

    def __init__(self):
        self.calls = []

    def load_runtime(self, config, day, policy):
        self.calls.append("load")
        return {
            "entry": {
                "day": DAY.isoformat(),
                "native_rows": [
                    {
                        "race_id": RID,
                        "horse_id": "2023100001",
                        "race_date": DAY.isoformat(),
                        "post_time": "2026-11-21T10:00:00+09:00",
                    }
                ],
            }
        }

    def load_entry_runtime(self, config, day, policy):
        value = self.load_runtime(config, day, policy)
        self.calls[-1] = "entry-load"
        return value

    def race_boundary(self, profile, runtime, day, rid):
        self.calls.append(("boundary", rid))
        return dt.datetime.fromisoformat(
            next(
                r["post_time"]
                for r in runtime["entry"]["native_rows"]
                if r["race_id"] == rid
            )
        )

    def results(self, profile, policy, sha, runtime, day, rid, output):
        self.calls.append(("results", rid))
        self.requests_sent += 2
        return {
            "status": "NATIVE_RESULTS_COMMITTED",
            "business_rows_written": 3,
            "race_id": rid,
            "receipt_path": str(output / "settlement-receipt.json"),
            "receipt_file_sha": "a" * 64,
            "commit_marker_path": str(output / "settlement-receipt.committed.json"),
        }

    def refresh(self, profile, policy, sha, runtime, day, rid, output):
        self.calls.append(("refresh", rid))
        self.requests_sent += 2
        return {
            "status": "NATIVE_REFRESH_COMMITTED",
            "business_rows_written": 5,
            "race_id": rid,
            "run_id": str(uuid.uuid4()),
            "model_version": S.MODEL_VERSIONS["win77"],
            "receipt_path": str(output / "compute-receipt.json"),
            "receipt_file_sha": "a" * 64,
            "commit_marker_path": str(output / "compute-receipt.committed.json"),
        }

    def entries(
        self,
        profile,
        manifest,
        day,
        policy,
        write_profile,
        *,
        policy_path,
        expected_policy_sha,
    ):
        assert S.M.strict_policy(policy_path)[1] == expected_policy_sha
        self.calls.append("entries")
        return {"status": "COMMITTED", "entries": 2, "races": 1}

    def collect_entries(self, profile, policy, sha, day, output):
        self.calls.append("collect-entries")
        self.requests_sent += 1
        value = {"synthetic": "explicitly approved raw manifest"}
        path = S.M.publish(output, "source-entry-manifest.json", value)
        return value, path


@pytest.fixture
def settlement_env(bundle, monkeypatch):
    from scripts.tests import test_source_exclusive180_settlement as T

    yield from T.env.__wrapped__(bundle, monkeypatch)


def run(
    setup,
    *,
    action="refresh",
    backend=None,
    send=True,
    race_id=RID,
    clock=lambda: CUTOFF,
    **kwargs,
):
    return S.run_service(
        action,
        DAY,
        race_id=race_id,
        policy_path=setup.policy,
        database_profile=setup.profile,
        output=setup.root / "artifacts/runtime",
        send=send,
        backend=backend,
        clock=clock,
        **kwargs,
    )


def test_default_plan_never_reads_private_profile_or_connects(setup, monkeypatch):
    backend = FakeBackend()
    setup.profile.unlink()
    monkeypatch.setattr(
        S.M, "read_profile", lambda _: pytest.fail("private profile read")
    )
    result = run(setup, backend=backend, send=False)
    assert result["status"] == "DRY_RUN" and backend.calls == []
    assert result["requests_sent"] == result["business_rows_written"] == 0


def test_model_activation_missing_refuses_before_db_and_http(setup):
    result = run(setup, model_config=setup.root / "absent.json")
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "NATIVE_MODEL_ACTIVATION_NOT_INSTALLED"
    ]
    assert result["requests_sent"] == result["business_rows_written"] == 0


def test_native_runtime_has_no_old_backend_and_loads_models_before_quote(setup):
    backend = FakeBackend()
    result = run(setup, backend=backend)
    assert result["status"] == "NATIVE_REFRESH_COMMITTED"
    assert result["kind"] == "SOURCE_EXCLUSIVE180_SERVICE_V1"
    assert result["races"][0]["kind"] == "SOURCE_EXCLUSIVE180_RACE_RESULT_V1"
    assert backend.calls == ["entry-load", ("boundary", RID), "load", ("refresh", RID)]
    assert not result["legacy_model_fallback"] and result["old_model_rows_written"] == 0
    assert (
        result["main_prediction_rows_written"] == result["decision_rows_written"] == 0
    )
    assert result["requests_sent"] == 2


@pytest.mark.parametrize("action,wait", [("refresh", True), ("quote", False)])
def test_only_refresh_waits_for_capture_window(setup, monkeypatch, action, wait):
    backend = FakeBackend()

    def runtime_backend(*, clock, wait_for_capture):
        assert wait_for_capture is wait
        return backend

    def refuse(*args):
        raise S.CaptureWindowRefused("https://www.jra.go.jp")

    monkeypatch.setattr(S, "RuntimeBackend", runtime_backend)
    monkeypatch.setattr(backend, "refresh", refuse)
    result = run(setup, action=action)
    assert result["reasons"] == ["NATIVE_CAPTURE_WINDOW_ACTIVE"]
    assert result["business_write_state"] == "REFUSED"
    assert result["business_rows_written"] == 0


@pytest.fixture
def next_day_entries(setup, monkeypatch):
    from scripts.tests import test_source_exclusive180_activate as activation
    from scripts.tests.test_source_exclusive180_calendar import calendar

    monkeypatch.setattr(S, "ROOT", setup.root)
    day = DAY + dt.timedelta(days=1)
    stamp = day.isoformat()
    config_path, receipt_path = activation.setup(setup.root, monkeypatch)
    config, receipt = S._read(config_path), S._read(receipt_path)
    cal = calendar()
    cal_path = activation.write(setup.root / "calendar.json", cal)
    config.update(
        official_calendar=cal, official_calendar_path=str(cal_path),
        official_calendar_file_sha=S.M.file_sha(cal_path),
        legacy_model_fallback_allowed=False,
    )
    config.pop("activation_sha")
    config["activation_sha"] = S.identity_sha(config)
    activation.write(config_path, config)
    setup.value["capture_only_dates"] = [stamp]
    activation.write(setup.policy, setup.value)
    receipt["day"] = stamp
    for row in receipt["native_rows"]:
        row.update(race_date=stamp, post_time=f"{stamp}T10:00:00+09:00")
    receipt["native_rows"].append({
        **receipt["native_rows"][0], "race_id": "202608050601", "venue_code": "08",
    })
    receipt.update(entries=3, races=2)
    receipt["receipt_sha"] = S.identity_sha(receipt)

    class EntriesBackend:
        requests_sent = 0
        database_connected = False

        def load_entry_runtime(self, config, target, policy):
            return S.load_entry_runtime(config, day=target)

        def collect_entries(self, profile, policy, sha, target, output, *, before_send):
            assert target == day
            before_send("https://jrdb.com/member/")
            self.requests_sent += 3
            manifest = {
                "day": stamp, "venues": ["05", "08"],
                "files": {k: {"sha256": v} for k, v in receipt["raw_sha256"].items()},
            }
            return manifest, S.M.publish(output, "entry-manifest.json", manifest)

        def entries(self, profile, manifest, target, policy, write_profile, *, before_commit, **kw):
            assert target == day and write_profile == "current"
            before_commit()
            return receipt

        def verify_entry_rows(self, profile, target, recovered):
            assert target == day and recovered["native_rows"] == receipt["native_rows"]
            assert recovered["entry_import_origin"] == "day_refresh"

    def refresh(suffix, *, backend=None, target=day, clock=lambda: CUTOFF):
        return S.run_service(
            "refresh", target, policy_path=setup.policy, database_profile=setup.profile,
            output=setup.root / "artifacts" / suffix, model_config=config_path, send=True,
            backend=backend or EntriesBackend(), clock=clock,
        )

    return SimpleNamespace(run=refresh, config=config_path, backend=EntriesBackend, day=day)


@pytest.mark.parametrize("hours_after_cutoff", [0, 18])
def test_day_refresh_registers_missing_entries_before_or_on_race_day(
    next_day_entries, hours_after_cutoff,
):
    first = next_day_entries.run("first", clock=lambda: CUTOFF + dt.timedelta(hours=hours_after_cutoff))
    assert first["status"] == "NATIVE_DAY_ENTRIES_READY", first["reasons"]
    assert first["requests_sent"] == 3 and first["business_rows_written"] == 5
    assert not first["entry_reused"]
    assert first["entry_receipt_file_sha"] == S.M.file_sha(first["entry_receipt_path"])

    second = next_day_entries.run("second")
    assert second["status"] == first["status"] and second["entry_reused"]
    assert second["entry_receipt_path"] == first["entry_receipt_path"]
    assert second["requests_sent"] == second["business_rows_written"] == 0


def test_day_entries_ready_exits_successfully_for_ops(next_day_entries, monkeypatch):
    outcome = next_day_entries.run("first")
    assert outcome["status"] == "NATIVE_DAY_ENTRIES_READY"
    monkeypatch.setattr(S, "run_service", lambda *args, **kwargs: outcome)
    assert S.main([
        "--action", "refresh", "--date", str(next_day_entries.day),
        "--policy", "unused", "--database-profile", "unused", "--out", "unused",
    ]) == 0


def test_day_refresh_recovers_committed_entries_without_collecting_again(next_day_entries, monkeypatch):
    from scripts.source_exclusive180 import activate

    def registration_busy(**kwargs):
        raise ValueError("NATIVE_CONFIG_REGISTRATION_BUSY")

    with monkeypatch.context() as patch:
        patch.setattr(activate, "_register_entry_locked", registration_busy)
        first = next_day_entries.run("first")
    assert first["reasons"] == ["NATIVE_DAY_ENTRY_REGISTRATION_PENDING"]
    assert first["requests_sent"] == 3
    assert first["business_write_state"] == "COMMITTED"
    assert S._read(next_day_entries.config)["entry_receipts"] == {}
    recovered = next_day_entries.run("recovered")
    assert recovered["status"] == "NATIVE_DAY_ENTRIES_READY" and not recovered["entry_reused"]
    assert recovered["requests_sent"] == 0


def test_day_refresh_refuses_dates_after_tomorrow_without_source_requests(next_day_entries):
    result = next_day_entries.run("too-far", target=next_day_entries.day + dt.timedelta(days=1))
    assert result["reasons"] == ["NATIVE_NEXT_DAY_ENTRIES_ONLY"]
    assert result["requests_sent"] == result["business_rows_written"] == 0


def test_day_refresh_does_not_reissue_an_unconfirmed_write(next_day_entries, monkeypatch):
    backend = next_day_entries.backend()

    def commit_unconfirmed(*args, before_commit, **kwargs):
        before_commit()
        raise OSError("synthetic connection failure")

    monkeypatch.setattr(backend, "entries", commit_unconfirmed)
    first = next_day_entries.run("first", backend=backend)
    assert first["business_write_state"] == "COMMIT_NOT_CONFIRMED"
    assert first["requests_sent"] == 3
    second = next_day_entries.run("second")
    assert second["reasons"] == ["NATIVE_DAY_ENTRY_COMMIT_UNCONFIRMED"]
    assert second["requests_sent"] == 0


def test_day_refresh_can_retry_a_known_precommit_refusal(next_day_entries, monkeypatch):
    backend = next_day_entries.backend()

    def rejected(*args, **kwargs):
        raise S.ServiceNotReady("SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE")

    monkeypatch.setattr(backend, "entries", rejected)
    stopped = next_day_entries.run("first", backend=backend)
    assert stopped["business_write_state"] == "NOT_STARTED"
    assert next_day_entries.run("second")["status"] == "NATIVE_DAY_ENTRIES_READY"


def test_day_refresh_serializes_competing_imports(next_day_entries):
    from scripts.jrdb_morning184.common import lock

    journal = S.ROOT / "artifacts/source-exclusive180/service" / str(next_day_entries.day) / "day-entries"
    with lock(journal / "import.lock"):
        result = next_day_entries.run("busy")
    assert result["reasons"] == ["NATIVE_DAY_ENTRY_IMPORT_IN_PROGRESS"]
    assert result["requests_sent"] == 0


def test_day_fanout_uses_only_approved_native_entries(setup):
    backend = FakeBackend()
    result = run(setup, backend=backend, race_id=None)
    assert result["status"] == "NATIVE_DAY_REFRESH_COMMITTED"
    assert len(result["races"]) == 1 and result["races"][0]["race_id"] == RID
    assert "/races/" + RID + "/" in result["races"][0]["receipt_path"]


def test_day_after_posts_is_idle_without_http_or_writes(setup):
    backend = FakeBackend()
    result = S.run_service(
        "quote",
        DAY,
        race_id=None,
        policy_path=setup.policy,
        database_profile=setup.profile,
        output=setup.root / "artifacts/runtime",
        send=True,
        backend=backend,
        clock=lambda: CUTOFF + dt.timedelta(hours=5),
    )
    assert result["status"] == "NATIVE_DAY_IDLE" and result["races"] == []
    assert result["requests_sent"] == result["business_rows_written"] == 0
    assert backend.calls == ["entry-load", ("boundary", RID)]


def test_failure_after_http_never_claims_zero_or_retries_legacy(setup):
    class Failed(FakeBackend):
        def refresh(self, *a):
            self.requests_sent = 3
            raise S.ServiceNotReady("OFFICIAL_RACE_NOT_PUBLISHED")

    backend = Failed()
    result = run(setup, backend=backend)
    assert (
        result["reasons"] == ["OFFICIAL_RACE_NOT_PUBLISHED"]
        and result["requests_sent"] == 3
    )
    assert (
        result["business_rows_written"] is None
        and result["business_write_state"] == "COMMIT_NOT_CONFIRMED"
    )


def test_results_never_calls_old_alias_writer(setup):
    backend = FakeBackend()
    result = run(setup, backend=backend, action="results")
    assert result["reasons"] == ["NATIVE_RESULTS_RACE_NOT_STARTED"]
    assert backend.calls == ["entry-load", ("boundary", RID)]
    assert result["business_rows_written"] == result["requests_sent"] == 0


def test_refresh_after_post_dispatches_results_without_loading_models_or_history(setup):
    backend = FakeBackend()
    result = run(setup, backend=backend, clock=lambda: CUTOFF + dt.timedelta(hours=1))
    assert result["status"] == "NATIVE_RESULTS_COMMITTED"
    assert backend.calls == ["entry-load", ("boundary", RID), ("results", RID)]
    assert "load" not in backend.calls


def test_explicit_quote_after_post_does_not_fetch_price_or_fall_back_to_results(setup):
    backend = FakeBackend()
    result = run(
        setup,
        backend=backend,
        action="quote",
        clock=lambda: CUTOFF + dt.timedelta(hours=1),
    )
    assert result["reasons"] == ["NATIVE_QUOTE_RACE_ALREADY_STARTED"]
    assert backend.calls == ["entry-load", ("boundary", RID)]


def test_day_refresh_can_commit_results_and_forecasts_in_one_native_scope(setup):
    class Mixed(FakeBackend):
        def load_entry_runtime(self, *a):
            base = super().load_entry_runtime(*a)
            base["entry"]["native_rows"].append(
                {
                    "race_id": "202605050102",
                    "horse_id": "2023100002",
                    "race_date": DAY.isoformat(),
                    "post_time": "2026-11-21T13:00:00+09:00",
                }
            )
            return base

    backend = Mixed()
    result = run(
        setup,
        backend=backend,
        race_id=None,
        clock=lambda: CUTOFF + dt.timedelta(hours=1),
    )
    assert result["status"] == "NATIVE_DAY_REFRESH_COMMITTED"
    assert [r["status"] for r in result["races"]] == [
        "NATIVE_RESULTS_COMMITTED",
        "NATIVE_REFRESH_COMMITTED",
    ]
    assert backend.calls.index(("results", RID)) < backend.calls.index("load")


class ThreeRaceBackend(FakeBackend):
    def load_entry_runtime(self, *a):
        base = super().load_entry_runtime(*a)
        for number, hour in ((2, 13), (3, 14)):
            base["entry"]["native_rows"].append(
                {
                    "race_id": f"2026050501{number:02d}",
                    "horse_id": f"202310000{number}",
                    "race_date": DAY.isoformat(),
                    "post_time": f"2026-11-21T{hour:02d}:00:00+09:00",
                }
            )
        return base


class FakeSignals:
    SIGALRM = 14
    ITIMER_REAL = 0

    def __init__(self):
        self.handler = "original-handler"
        self.remaining = 0
        self.alarms = []
        self.elapsed = 0

    def getsignal(self, number):
        return self.handler

    def getitimer(self, which):
        return self.remaining, 0

    def signal(self, number, handler):
        self.handler = handler

    def alarm(self, seconds):
        self.alarms.append(seconds)
        self.remaining = seconds

    def advance(self, seconds):
        self.elapsed += seconds
        if self.remaining and seconds >= self.remaining:
            self.remaining = 0
            self.handler(self.SIGALRM, None)
        self.remaining = max(0, self.remaining - seconds)


@pytest.mark.parametrize("day_scope,seconds", [(False, 590), (True, 3590)])
def test_cli_alarm_uses_shorter_deadline_and_restores_prior_handler(
    monkeypatch, day_scope, seconds
):
    signals = FakeSignals()
    monkeypatch.setattr(S, "signal", signals)
    with pytest.raises(S.NativeRuntimeDeadline):
        with S.runtime_deadline(send=True, day_scope=day_scope):
            signals.advance(seconds)
    assert (
        signals.alarms == [seconds, 0]
        and signals.handler == "original-handler"
        and signals.remaining == 0
    )
    assert signals.elapsed == seconds


def test_dry_cli_never_installs_signal_and_unsupported_send_refuses(monkeypatch):
    monkeypatch.setattr(S, "signal", object())
    with S.runtime_deadline(send=False, day_scope=True):
        pass
    with pytest.raises(S.ServiceNotReady, match="NATIVE_SELF_DEADLINE_UNSUPPORTED"):
        with S.runtime_deadline(send=True, day_scope=True):
            pytest.fail("unsupported platform proceeded")


def test_cli_deadline_is_fatal_after_partial_commits_and_cancels_alarm(
    setup, monkeypatch, capsys
):
    signals = FakeSignals()
    monkeypatch.setattr(S, "signal", signals)
    events = []

    class Timed(ThreeRaceBackend):
        def race_boundary(self, *a):
            return CUTOFF - dt.timedelta(minutes=1)

        def results(self, *a):
            rid = a[-2]
            if rid == RID:
                return super().results(*a)
            try:
                events.append("transaction-begin")
                signals.advance(3590)
                events.append("commit")
            except BaseException:
                events.append("rollback")
                raise

    backend = Timed()
    monkeypatch.setattr(S, "RuntimeBackend", lambda **k: backend)
    original_run = S.run_service
    monkeypatch.setattr(
        S, "run_service", lambda *a, **k: original_run(*a, clock=lambda: CUTOFF, **k)
    )
    output = setup.root / "artifacts/deadline"
    code = S.main(
        [
            "--action",
            "refresh",
            "--date",
            DAY.isoformat(),
            "--policy",
            str(setup.policy),
            "--database-profile",
            str(setup.profile),
            "--out",
            str(output),
            "--send",
        ]
    )
    assert code == 2 and events == ["transaction-begin", "rollback"]
    result = json.loads((output / "result.json").read_bytes())
    assert result["reasons"] == ["NATIVE_RUNTIME_SELF_DEADLINE_EXCEEDED"]
    assert len(result["races"]) == 1 and result["races"][0]["committed"]
    assert (
        result["business_write_state"] == "COMMIT_NOT_CONFIRMED"
        and result["business_rows_written"] is None
    )
    assert ("boundary", "202605050103") not in backend.calls
    assert signals.alarms == [3590, 0] and signals.handler == "original-handler"
    assert json.loads(capsys.readouterr().out)["status"] == "NOT_READY"


def test_unsupported_cli_send_writes_refusal_without_starting_runtime(
    setup, monkeypatch, capsys
):
    monkeypatch.setattr(S, "signal", object())
    monkeypatch.setattr(
        S, "run_service", lambda *a, **k: pytest.fail("unsupported send executed")
    )
    output = setup.root / "artifacts/no-alarm"
    code = S.main(
        [
            "--action",
            "quote",
            "--date",
            DAY.isoformat(),
            "--race-id",
            RID,
            "--policy",
            str(setup.policy),
            "--database-profile",
            str(setup.profile),
            "--out",
            str(output),
            "--send",
        ]
    )
    assert code == 2
    result = json.loads((output / "result.json").read_bytes())
    assert result["reasons"] == ["NATIVE_SELF_DEADLINE_UNSUPPORTED"]
    assert result["requests_sent"] == result["business_rows_written"] == 0
    capsys.readouterr()


def test_manual_native_cli_reuses_service_self_deadline(setup, monkeypatch, capsys):
    monkeypatch.setattr(S, "signal", object())
    monkeypatch.setattr(
        S, "run_service", lambda *a, **k: pytest.fail("manual bypassed deadline guard")
    )
    output = setup.root / "artifacts/manual-deadline"
    assert (
        S.M.main(
            [
                "quote",
                "--date",
                DAY.isoformat(),
                "--race-id",
                RID,
                "--policy",
                str(setup.policy),
                "--database-profile",
                str(setup.profile),
                "--out",
                str(output),
                "--send",
            ]
        )
        == 2
    )
    result = json.loads((output / "result.json").read_bytes())
    assert result["reasons"] == ["NATIVE_SELF_DEADLINE_UNSUPPORTED"]
    capsys.readouterr()


@pytest.mark.parametrize("typed", [False, True])
def test_arbitrary_uppercase_error_text_never_reaches_result_or_stdout(
    setup, monkeypatch, capsys, typed
):
    secret = "PRIVATE_MEMBER_TOKEN_123"

    class Private(FakeBackend):
        def refresh(self, *a):
            raise S.ServiceNotReady(secret) if typed else ValueError(secret)

    backend = Private()
    monkeypatch.setattr(S, "RuntimeBackend", lambda **k: backend)
    monkeypatch.setattr(S, "signal", FakeSignals())
    original = S.run_service
    monkeypatch.setattr(
        S, "run_service", lambda *a, **k: original(*a, clock=lambda: CUTOFF, **k)
    )
    output = setup.root / "artifacts/private-error"
    assert (
        S.main(
            [
                "--action",
                "quote",
                "--date",
                DAY.isoformat(),
                "--race-id",
                RID,
                "--policy",
                str(setup.policy),
                "--database-profile",
                str(setup.profile),
                "--out",
                str(output),
                "--send",
            ]
        )
        == 2
    )
    saved = (output / "result.json").read_text()
    stdout = capsys.readouterr().out
    assert secret not in saved + stdout
    assert json.loads(saved)["reasons"] == [
        "ServiceNotReady" if typed else "ValueError"
    ]


def test_known_source_contract_and_calendar_typed_literals_remain_actionable():
    from horseracing_eval.source_exclusive180 import SourceNotReady
    from horseracing_eval.source_calendar180 import CalendarNotReady

    assert (
        S.safe_reason(SourceNotReady("SOURCE_ACTIVATION_INVALID"))
        == "SOURCE_ACTIVATION_INVALID"
    )
    assert (
        S.safe_reason(CalendarNotReady("CALENDAR_DATE_INVALID"))
        == "CALENDAR_DATE_INVALID"
    )
    assert S.safe_reason(ValueError("SOURCE_ACTIVATION_INVALID")) == "ValueError"


def test_pending_result_does_not_stop_later_day_quotes_and_child_is_durable(setup):
    from scripts.source_exclusive180.official import OfficialNotReady

    class Pending(ThreeRaceBackend):
        def results(self, *a):
            self.calls.append("pending-result")
            self.requests_sent += 3
            raise OfficialNotReady("OFFICIAL_RACE_NOT_PUBLISHED")

    backend = Pending()
    result = run(
        setup,
        backend=backend,
        race_id=None,
        clock=lambda: CUTOFF + dt.timedelta(hours=1),
    )
    assert (
        result["status"] == "NATIVE_DAY_REFRESH_PARTIAL"
        and result["business_write_state"] == "PARTIALLY_COMMITTED"
    )
    assert (
        result["committed_races"] == 2
        and result["not_ready_races"] == 1
        and result["business_rows_written"] == 10
    )
    failed = result["races"][0]
    assert failed["status"] == "NOT_READY" and failed["reasons"] == [
        "OFFICIAL_RACE_NOT_PUBLISHED"
    ]
    assert (
        failed["business_rows_written"] == 0
        and failed["business_write_state"] == "REFUSED"
        and not failed["committed"]
    )
    assert result["requests_sent"] == 7 and [
        r["requests_sent"] for r in result["races"]
    ] == [3, 2, 2]
    assert (
        result["races"][1]["status"]
        == result["races"][2]["status"]
        == "NATIVE_REFRESH_COMMITTED"
    )
    from pathlib import Path

    child = json.loads(Path(failed["child_result_path"]).read_bytes())
    assert child == {
        k: v
        for k, v in failed.items()
        if k not in {"child_result_path", "child_result_file_sha"}
    }
    assert S.M.file_sha(failed["child_result_path"]) == failed["child_result_file_sha"]


def test_all_race_inputs_unavailable_stays_not_ready_and_preserves_each_refusal(setup):
    from horseracing_live.source_exclusive180 import ProjectionNotReady

    class NoPrices(ThreeRaceBackend):
        def refresh(self, *a):
            self.calls.append("no-quote")
            raise ProjectionNotReady("LIVE_ODDS_PROOF_MISSING")

    backend = NoPrices()
    result = run(setup, backend=backend, action="quote", race_id=None)
    assert (
        result["status"] == "NOT_READY" and result["business_write_state"] == "REFUSED"
    )
    assert result["business_rows_written"] == 0 and len(result["races"]) == 3
    assert all(
        r["reasons"] == ["LIVE_ODDS_PROOF_MISSING"] and not r["committed"]
        for r in result["races"]
    )


def test_day_policy_change_is_fatal_even_when_error_looks_race_recoverable(setup):
    from scripts.source_exclusive180.official import OfficialNotReady

    class Changed(ThreeRaceBackend):
        def refresh(self, *a):
            self.calls.append("policy-change")
            changed_policy(setup)
            raise OfficialNotReady("OFFICIAL_RACE_NOT_PUBLISHED")

    backend = Changed()
    result = run(
        setup,
        backend=backend,
        race_id=None,
        clock=lambda: CUTOFF + dt.timedelta(hours=1),
    )
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "SOURCE_POLICY_CHANGED_DURING_DAY"
    ]
    assert (
        len(result["races"]) == 1
        and result["races"][0]["status"] == "NATIVE_RESULTS_COMMITTED"
    )
    assert ("boundary", "202605050103") not in backend.calls


def test_day_contract_failure_remains_fatal_and_no_later_race_is_attempted(setup):
    from horseracing_training.source_exclusive180.production import NativeUnavailable

    class BadContract(ThreeRaceBackend):
        def results(self, *a):
            raise NativeUnavailable("NATIVE_SOURCE_CONTRACT_REQUIRED")

    backend = BadContract()
    result = run(
        setup,
        backend=backend,
        race_id=None,
        clock=lambda: CUTOFF + dt.timedelta(hours=1),
    )
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "NATIVE_SOURCE_CONTRACT_REQUIRED"
    ]
    assert (
        "boundary",
        "202605050102",
    ) not in backend.calls and "load" not in backend.calls


def test_single_race_pending_result_keeps_existing_refusal_behavior(setup):
    from scripts.source_exclusive180.official import OfficialNotReady

    class Pending(FakeBackend):
        def results(self, *a):
            raise OfficialNotReady("OFFICIAL_RACE_NOT_PUBLISHED")

    result = run(setup, backend=Pending(), clock=lambda: CUTOFF + dt.timedelta(hours=1))
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "OFFICIAL_RACE_NOT_PUBLISHED"
    ]
    assert result["races"] == []


def test_entries_requires_explicit_raw_manifest_and_target_profile(setup):
    result = run(setup, backend=FakeBackend(), action="entries")
    assert result["reasons"] == ["EXPLICIT_WRITE_PROFILE_REQUIRED"]


def test_entry_collection_is_explicit_and_does_not_load_prediction_model(setup):
    backend = FakeBackend()
    result = run(
        setup,
        backend=backend,
        action="entries",
        write_profile="current",
        collect_entries=True,
    )
    assert (
        result["status"] == "NATIVE_ENTRIES_COMMITTED" and result["requests_sent"] == 1
    )
    assert backend.calls == ["collect-entries", "entries"]
    assert result["entry_input_manifest_file_sha"]


def entry_input(bundle, tmp_path):
    return {
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        "day": DAY.isoformat(),
        "decode_profile": "jrdb_canonical",
        "observed_at": NOW.isoformat(),
        "files": {
            f.kind: {"path": str(tmp_path / f.name), "sha256": f.sha256}
            for f in bundle.files
        },
    }


def changed_policy(setup):
    setup.value["jrdb_interval_seconds"] = 6
    setup.policy.write_text(json.dumps(setup.value))


def test_entries_policy_changed_before_execution_never_opens_transaction(
    setup, bundle, tmp_path, monkeypatch
):
    pin = S.M.strict_policy(setup.policy)[1]
    changed_policy(setup)
    monkeypatch.setattr(
        S,
        "bound_session",
        lambda *a, **k: pytest.fail("DB opened under replaced policy"),
    )
    with pytest.raises(
        S.ServiceNotReady, match="SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE"
    ):
        S.RuntimeBackend(clock=lambda: NOW).entries(
            object(),
            entry_input(bundle, tmp_path),
            DAY,
            setup.value,
            "current",
            policy_path=setup.policy,
            expected_policy_sha=pin,
        )


def test_entries_policy_rechecked_after_database_binding_before_writer(
    setup, bundle, tmp_path, monkeypatch
):
    pin = S.M.strict_policy(setup.policy)[1]
    events = []

    @contextmanager
    def bound(*a, **k):
        events.append("bound")
        changed_policy(setup)
        try:
            yield None
        except Exception:
            events.append("rollback")
            raise

    monkeypatch.setattr(S, "bound_session", bound)
    monkeypatch.setattr(
        S,
        "write_native_entries",
        lambda *a, **k: pytest.fail("writer used replaced policy"),
    )
    with pytest.raises(
        S.ServiceNotReady, match="SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE"
    ):
        S.RuntimeBackend(clock=lambda: NOW).entries(
            object(),
            entry_input(bundle, tmp_path),
            DAY,
            setup.value,
            "current",
            policy_path=setup.policy,
            expected_policy_sha=pin,
        )
    assert events == ["bound", "rollback"]


def test_entries_policy_changed_during_write_rolls_back_every_native_row(
    setup, bundle, tmp_path, session, monkeypatch
):
    from sqlalchemy import func

    pin = S.M.strict_policy(setup.policy)[1]
    events = []

    @contextmanager
    def bound(*a, **k):
        # Explicit SQLite outer BEGIN reproduces PostgreSQL's actual transaction;
        # SQLite otherwise defers BEGIN until after a released savepoint.
        session.connection().exec_driver_sql("BEGIN")
        try:
            yield session
            session.commit()
            events.append("commit")
        except Exception:
            session.rollback()
            events.append("rollback")
            raise

    original = S.write_native_entries

    def write(*a, **k):
        receipt = original(*a, **k)
        changed_policy(setup)
        return receipt

    monkeypatch.setattr(S, "bound_session", bound)
    monkeypatch.setattr(S, "write_native_entries", write)
    with pytest.raises(
        S.ServiceNotReady, match="SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE"
    ):
        S.RuntimeBackend(clock=lambda: NOW).entries(
            object(),
            entry_input(bundle, tmp_path),
            DAY,
            setup.value,
            "current",
            policy_path=setup.policy,
            expected_policy_sha=pin,
        )
    assert events == ["rollback"]
    assert session.scalar(select(func.count()).select_from(Race)) == 0
    assert session.scalar(select(func.count()).select_from(RaceHorse)) == 0


def test_collection_policy_replacement_prevents_entry_backend_call(setup):
    class Changed(FakeBackend):
        def collect_entries(self, *a):
            response = super().collect_entries(*a)
            changed_policy(setup)
            return response

    backend = Changed()
    result = run(
        setup,
        backend=backend,
        action="entries",
        write_profile="current",
        collect_entries=True,
    )
    assert result["reasons"] == ["SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE"]
    assert backend.calls == ["collect-entries"]
    assert result["business_rows_written"] == 0


@pytest.fixture
def pending(session, bundle, projection, tmp_path):
    # The entry fixture creates a minimal guard table. Replace it with the real EV schema.
    with session.bind.begin() as con:
        con.exec_driver_sql("DROP TABLE market_ev_predictions")
        con.exec_driver_sql(
            str(CreateTable(MarketEvPrediction.__table__).compile(session.bind))
        )
    entry_receipt = S.write_native_entries(
        session,
        bundle,
        policy=POLICY,
        day=DAY,
        write_profile="current",
        observed_at=NOW,
        now=NOW,
    )
    session.commit()
    frame = projection.current_rows[
        ["race_id", "horse_id", "horse_number", "race_date", "odds"]
    ].copy()
    frame["p_raw"], frame["p_top2_raw"], frame["p_top3_raw"] = (
        0.12345678901234567,
        0.4,
        0.6,
    )
    audit = {
        "head": "win77",
        "binding_sha": "f" * 64,
        "projection_sha": projection.audit["projection_sha"],
        "prediction_rows_sha": native_frame_sha(frame),
        "legacy_model_fallback": False,
        "completed_at": CUTOFF.isoformat(),
    }
    prediction = NativePrediction(frame, audit)
    # Reconstruct the exact pinned official test receipts from per-column evidence values.
    from training.tests.unit import test_source_exclusive180_production as T

    # The projection fixture's corresponding raw receipts have deterministic definitions.
    official = []
    for kind in ("header", "odds", "changes"):
        r = {
            "source_contract_version": T.L.VERSION,
            "source_contract_sha": T.L.CONTRACT_SHA,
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
            r["official_at"] = (CUTOFF - dt.timedelta(seconds=15)).isoformat()
        if kind == "changes":
            r["person_changes_state"] = "none"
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
            r["rows"].append(
                {"horse_id": f"202310000{n}", "horse_number": n, "values": values}
            )
        official.append(r)
    runtime = {
        "config_file_sha": "a" * 64,
        "config": {"activation_sha": "b" * 64},
        "entry_sha": "c" * 64,
    }
    run_id = uuid.uuid4()
    receipt = S.prepare_compute_receipt(
        runtime=runtime,
        projection=projection,
        prediction=prediction,
        official={
            "receipts": official,
            "receipt_shas": [S.identity_sha(r) for r in official],
        },
        run_id=run_id,
        policy_sha="e" * 64,
    )
    path = tmp_path / "compute-receipt.json"
    path.write_bytes(S.canonical_json(receipt))
    return SimpleNamespace(
        session=session,
        projection=projection,
        prediction=prediction,
        official=official,
        run_id=run_id,
        path=path,
        sha=S.M.file_sha(path),
        receipt=receipt,
        entry_receipt=entry_receipt,
    )


def persist(pending, **kwargs):
    options = dict(
        projection=pending.projection,
        prediction=pending.prediction,
        official_receipts=pending.official,
        run_id=pending.run_id,
        receipt_path=pending.path,
        receipt_file_sha=pending.sha,
        model_version=S.MODEL_VERSIONS["win77"],
        computed_at=CUTOFF,
        clock=lambda: CUTOFF + dt.timedelta(seconds=1),
    )
    options.update(kwargs)
    return S.persist_native_refresh(pending.session, **options)


def test_current_official_fields_and_new_ev_are_same_atomic_run_without_horse_reads(
    pending,
):
    seen = []

    def forbid(_con, _cursor, statement, *args):
        assert (
            "from horses" not in statement.lower()
            and "id_mappings" not in statement.lower()
        )
        seen.append(statement)

    event.listen(pending.session.bind, "before_cursor_execute", forbid)
    written = persist(pending)
    rows = list(pending.session.scalars(select(MarketEvPrediction)))
    assert len(rows) == written["market_rows"] == 2
    assert all(
        r.model_version == S.MODEL_VERSIONS["win77"] and r.run_id == pending.run_id
        for r in rows
    )
    assert all(
        # SQLite Numeric's test-only float adapter returns ten decimal places;
        # PostgreSQL uses Decimal without this conversion.
        float(r.win_prob)
        == pytest.approx(pending.prediction.frame.iloc[0].p_raw, abs=1e-9)
        for r in rows
    )
    assert all(
        r.booster == str(pending.path) and r.booster_sha256 == pending.sha for r in rows
    )
    assert pending.session.get(Race, RID).weather == "晴"
    assert {float(r.odds) for r in pending.session.scalars(select(RaceHorse))} == {
        3.0,
        4.0,
    }
    assert (
        written["main_prediction_rows_written"] == written["decision_rows_written"] == 0
    )


def test_raw_float_receipt_keeps_model_precision(pending):
    assert (
        pending.receipt["predictions"][0]["p_raw"]
        == pending.prediction.frame.iloc[0].p_raw
    )


@pytest.mark.parametrize("reaches_post", [False, True])
def test_lock_delay_allows_older_quote_until_post(pending, reaches_post):
    now = [CUTOFF]
    post = dt.datetime.fromisoformat(pending.projection.audit["post_times"][RID])

    def delay(_con, _cursor, statement, *args):
        if "FROM races" in statement:
            now[0] = post if reaches_post else CUTOFF + dt.timedelta(seconds=90)

    event.listen(pending.session.bind, "before_cursor_execute", delay)
    if reaches_post:
        with pytest.raises(S.ServiceNotReady, match="NATIVE_RUNTIME_WRITE_AFTER_POST"):
            persist(pending, clock=lambda: now[0])
        assert list(pending.session.scalars(select(MarketEvPrediction))) == []
        assert pending.session.get(Race, RID).weather is None
    else:
        written = persist(pending, clock=lambda: now[0])
        rows = list(pending.session.scalars(select(MarketEvPrediction)))
        assert len(rows) == written["market_rows"] == 2
        assert pending.session.get(Race, RID).weather == "晴"


def test_early_write_stops_when_the_official_window_closes_under_lock(pending):
    now = [CUTOFF]
    post = dt.datetime.fromisoformat(pending.projection.audit["post_times"][RID])
    minimum_remaining = (post - CUTOFF).total_seconds() - 1

    def delay(_con, _cursor, statement, *args):
        if "FROM races" in statement:
            now[0] = CUTOFF + dt.timedelta(seconds=1)

    event.listen(pending.session.bind, "before_cursor_execute", delay)
    with pytest.raises(S.ServiceNotReady, match="NATIVE_EARLY_SK_WINDOW_ELAPSED"):
        persist(pending, clock=lambda: now[0], minimum_seconds_to_post=minimum_remaining)
    assert list(pending.session.scalars(select(MarketEvPrediction))) == []
    assert pending.session.get(Race, RID).weather is None


def test_modified_prepared_receipt_cannot_be_written(pending):
    pending.path.write_text("{}")
    with pytest.raises(S.ServiceNotReady, match="RUNTIME_FILE_SHA_DIFFERS"):
        persist(pending)
    assert list(pending.session.scalars(select(MarketEvPrediction))) == []


def test_cancellation_refusal_rolls_back_header_and_ev_together(pending):
    row = pending.session.get(RaceHorse, (RID, "2023100001"))
    row.entry_status = "cancelled"
    pending.session.commit()
    with pytest.raises(
        S.ServiceNotReady, match="NATIVE_RUNTIME_CANCELLATION_REVERSAL_REFUSED"
    ):
        persist(pending)
    assert pending.session.get(Race, RID).weather is None
    assert list(pending.session.scalars(select(MarketEvPrediction))) == []


def test_newer_existing_quote_is_not_overwritten_by_late_worker(pending):
    pending.session.get(Race, RID).win_odds_observed_at = CUTOFF
    for row in pending.session.scalars(select(RaceHorse)):
        row.odds = 9 + row.horse_number
    pending.session.commit()
    with pytest.raises(
        S.ServiceNotReady, match="NATIVE_RUNTIME_NEWER_DATABASE_QUOTE_EXISTS"
    ):
        persist(pending)
    assert pending.session.get(Race, RID).weather is None
    assert {float(r.odds) for r in pending.session.scalars(select(RaceHorse))} == {
        10.0,
        11.0,
    }


@pytest.mark.parametrize(
    ("source", "post_shift_minutes", "accepted"),
    [("jra_official", 0, True), ("jra_official", 1, False), ("jrdb", 0, False)],
)
def test_newer_post_proof_is_preserved_only_for_the_same_official_post(
    pending, source, post_shift_minutes, accepted
):
    session = pending.session
    post = dt.datetime.fromisoformat(pending.projection.audit["post_times"][RID])
    race = session.get(Race, RID)
    race.post_time = post + dt.timedelta(minutes=post_shift_minutes)
    keys = {"race_id": RID, "field_group": "post_time"}
    proof = session.get(RaceFieldProvenance, keys)
    if proof is None:
        proof = RaceFieldProvenance(**keys)
        session.add(proof)
    observed = CUTOFF - dt.timedelta(seconds=5)
    proof.source, proof.observed_at = source, observed
    session.commit()

    if accepted:
        assert persist(pending)["market_rows"] == 2
    else:
        with pytest.raises(S.ServiceNotReady, match="NATIVE_RUNTIME_NEWER_DATABASE_HEADER_EXISTS"):
            persist(pending)
        assert list(session.scalars(select(MarketEvPrediction))) == []
    assert race.post_time.replace(tzinfo=CUTOFF.tzinfo) == post + dt.timedelta(minutes=post_shift_minutes)
    assert proof.source == source
    assert proof.observed_at.replace(tzinfo=CUTOFF.tzinfo) == observed


def test_settled_race_refuses_without_mutating_current_fields(pending):
    from sqlalchemy import text

    pending.session.execute(
        text("INSERT INTO race_results(race_id) VALUES (:r)"), {"r": RID}
    )
    pending.session.commit()
    with pytest.raises(S.ServiceNotReady, match="NATIVE_RUNTIME_RESULTS_ALREADY_EXIST"):
        persist(pending)
    assert pending.session.get(Race, RID).weather is None


def test_old_market_version_is_preserved_and_never_reused(pending):
    from decimal import Decimal

    old = MarketEvPrediction(
        race_id=RID,
        horse_id="2023100001",
        model_version="legacy-frozen",
        horse_number=1,
        win_prob=Decimal(".9"),
        odds_used=Decimal("3"),
        expected_return=Decimal("2.7"),
        odds_observed_at=CUTOFF,
        result_pending_at_compute=True,
        booster="legacy.txt",
        booster_sha256="0" * 64,
        logic_version="legacy",
        run_id=uuid.uuid4(),
        computed_at=CUTOFF + dt.timedelta(minutes=1),
    )
    pending.session.add(old)
    pending.session.commit()
    persist(pending)
    rows = list(pending.session.scalars(select(MarketEvPrediction)))
    assert (
        len(rows) == 3
        and old.model_version == "legacy-frozen"
        and float(old.win_prob) == 0.9
    )
    assert {r.model_version for r in rows} == {
        "legacy-frozen",
        S.MODEL_VERSIONS["win77"],
    }


@pytest.mark.parametrize("head", ["win77", "win100"])
def test_newer_native_compute_in_either_series_cannot_be_overwritten(pending, head):
    from decimal import Decimal

    newer = MarketEvPrediction(
        race_id=RID,
        horse_id="2023100001",
        model_version=S.MODEL_VERSIONS[head],
        horse_number=1,
        win_prob=Decimal(".8"),
        odds_used=Decimal("3"),
        expected_return=Decimal("2.4"),
        odds_observed_at=CUTOFF - dt.timedelta(seconds=10),
        result_pending_at_compute=True,
        booster="newer-native-receipt.json",
        booster_sha256="0" * 64,
        logic_version="native180:newer",
        run_id=uuid.uuid4(),
        computed_at=CUTOFF + dt.timedelta(seconds=1),
    )
    pending.session.add(newer)
    pending.session.commit()
    with pytest.raises(S.ServiceNotReady, match="SOURCE_NEWER_NATIVE_COMPUTE_EXISTS"):
        persist(pending)
    rows = list(pending.session.scalars(select(MarketEvPrediction)))
    assert (
        len(rows) == 1
        and rows[0].run_id == newer.run_id
        and float(rows[0].win_prob) == 0.8
    )
    assert pending.session.get(Race, RID).weather is None
    assert all(r.odds is None for r in pending.session.scalars(select(RaceHorse)))


@pytest.mark.parametrize(
    ("early", "lead", "head", "weight", "reason", "adoption"),
    [
        (False, 3, "win77", None, None, None),
        (True, 89, "winSK", 0.648, None, None),
        (True, 89, "winSK", 0.5, "NATIVE_EARLY_SK_BLEND_REQUIRED", None),
        (True, 89, "win77", None, "NATIVE_EARLY_SK_BLEND_REQUIRED", None),
        (True, 60, "winSK", 0.5, "NATIVE_EARLY_SK_WINDOW_ELAPSED", None),
        (True, 89, "winSK10", 0.648, None, "jrdb_sk10am_adoption"),
        (True, 89, "winSK", 0.648, "NATIVE_EARLY_SK_BLEND_REQUIRED", "jrdb_sk10am_adoption"),
        (False, 15, "winSK", 0.5, None, "jrdb_sk10am_adoption"),
        (True, 89, "winSK204", 0.648, None, "jrdb_sk_market_adoption"),
        (True, 89, "winSK10", 0.648, "NATIVE_EARLY_SK_BLEND_REQUIRED", "jrdb_sk_market_adoption"),
        (False, 15, "winSK", 0.5, None, "jrdb_sk_market_adoption"),
        (False, 15, "win77", None, None, "official_jockey_sources"),
    ],
)
def test_runtime_commits_matching_receipt_marker_and_only_native_series(
    setup, pending, monkeypatch, early, lead, head, weight, reason, adoption
):
    post = dt.datetime.fromisoformat(pending.projection.audit["post_times"][RID])
    computed = post - dt.timedelta(minutes=lead)
    for receipt in pending.official:
        receipt["observed_at"] = (computed - dt.timedelta(seconds=10)).isoformat()
        if receipt["kind"] == "odds":
            receipt["official_at"] = (computed - dt.timedelta(seconds=15)).isoformat()
    jockey_changed = adoption == "official_jockey_sources"
    if jockey_changed:
        notice = next(r for r in pending.official if r["kind"] == "changes")
        notice["rows"][0]["values"].update(jockey_id="jrdb:jockey:10620", jockey_weight=54.0)
        notice.update(
            person_changes_state="verified",
            supporting_body_sha256=["a" * 64],
            jockey_changes={"1": {
                "match": "name_and_birth_date",
                "previous_jockey_id": "jrdb:jockey:00123",
                "jockey_id": "jrdb:jockey:10620",
                "jra_jockey_id": "01200",
                "jockey_name": "変更後騎手",
                "entry_body_sha256": "a" * 64,
                "kza_sha256": "b" * 64,
                "jra_profiles_sha256": "c" * 64,
            }},
        )
    raw = pending.projection.raw_rows.loc[
        pending.projection.raw_rows.race_id != RID
    ].copy()
    sha = native_frame_sha(raw)
    history = NativeDataset(
        raw,
        None,
        None,
        {
            "source_contract_version": S.VERSION,
            "source_contract_sha": S.CONTRACT_SHA,
            "status": "DATA_READY",
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": sha,
        },
    )
    config_path = setup.root / "config.json"
    config_path.write_text('{"synthetic":true}')
    runtime = {
        "history": history,
        "entry": pending.entry_receipt,
        "entry_sha": S.identity_sha(pending.entry_receipt),
        "production": object(),
        "config_path": str(config_path),
        "config_file_sha": S.M.file_sha(config_path),
        "config_bytes": config_path.read_bytes(),
        "config": {"history_raw_rows_sha": sha, "activation_sha": "a" * 64},
    }
    if adoption:
        runtime["config"][adoption] = {"synthetic": True}

    @contextmanager
    def fake_session(profile, *, read_only=False):
        yield pending.session
        if not read_only:
            pending.session.commit()

    monkeypatch.setattr(S, "bound_session", fake_session)

    observed_quote = {"observed_at": (computed - dt.timedelta(seconds=10)).isoformat()}
    captures = []
    capture_evidence = {"status": "CAPTURED", "available_at": computed.isoformat()}

    def record_quote(quote):
        captures.append(quote)
        return capture_evidence

    def predict(_production, projection, **_):
        assert captures == [observed_quote]
        if jockey_changed:
            row = projection.current_rows.loc[projection.current_rows.horse_number == 1].iloc[0]
            assert row.jockey_id == "jrdb:jockey:10620"
            assert row.jockey_weight == 54.0
        frame = projection.current_rows[
            ["race_id", "horse_id", "horse_number", "race_date", "odds"]
        ].copy()
        frame["p_raw"], frame["p_top2_raw"], frame["p_top3_raw"] = 0.2, 0.4, 0.6
        return NativePrediction(
            frame,
            {
                "head": head,
                "binding_sha": "f" * 64,
                "projection_sha": projection.audit["projection_sha"],
                "prediction_rows_sha": native_frame_sha(frame),
                "legacy_model_fallback": False,
                "completed_at": computed.isoformat(),
                **(
                    {"sk_blend": {
                        "weights": {"win112": 1.0 - weight, "winSK": weight},
                        "time_policy": S.SK_TIME_BLEND_POLICY,
                    }}
                    if weight is not None else {}
                ),
            },
        )

    monkeypatch.setattr(S, "predict_native", predict)
    backend = S.RuntimeBackend(
        clock=lambda: computed, require_early_sk=early, quote_recorder=record_quote
    )
    monkeypatch.setattr(
        backend,
        "collect",
        lambda *a: {
            "receipts": pending.official,
            "receipt_shas": [S.identity_sha(r) for r in pending.official],
            "win_place_quotes": {RID: observed_quote},
        },
    )
    output = setup.root / "artifacts/committed"
    args = (
        S.M.read_profile(setup.profile),
        setup.policy,
        S.M.strict_policy(setup.policy)[1],
        runtime,
        DAY,
        RID,
        output,
    )
    if reason:
        with pytest.raises(S.ServiceNotReady, match=reason):
            backend.refresh(*args)
        assert not (output / "compute-receipt.json").exists()
        assert list(pending.session.scalars(select(MarketEvPrediction))) == []
        return

    result = backend.refresh(*args)
    receipt = json.loads((output / "compute-receipt.json").read_bytes())
    assert receipt["official_win_place_snapshot"] == capture_evidence
    marker = json.loads((output / "compute-receipt.committed.json").read_bytes())
    assert (
        result["status"] == "NATIVE_REFRESH_COMMITTED"
        and marker["status"] == "COMMITTED"
    )
    assert marker["written"] == len(receipt["predictions"]) == 2
    assert marker["receipt_file_sha"] == S.M.file_sha(output / "compute-receipt.json")
    assert marker["receipt_sha"] == receipt["receipt_sha"]
    assert (output / "model-config.snapshot.json").read_bytes() == runtime[
        "config_bytes"
    ]
    assert (
        S.M.file_sha(output / "model-config.snapshot.json")
        == receipt["model_config_file_sha"]
    )
    assert receipt["model_config_snapshot_path"] == str(
        output / "model-config.snapshot.json"
    )
    rows = list(pending.session.scalars(select(MarketEvPrediction)))
    assert {str(r.run_id) for r in rows} == {marker["run_id"]}
    assert all(r.model_version == S.MODEL_VERSIONS[head] for r in rows)
    if jockey_changed:
        horse = pending.session.get(RaceHorse, (RID, "2023100001"))
        assert horse.jockey_id == "jrdb:jockey:10620"
        assert float(horse.jockey_weight) == 54.0
        assert pending.session.get(Jockey, horse.jockey_id).jockey_name == "変更後騎手"
        proof = pending.session.get(RaceHorseFieldProvenance, (RID, horse.horse_id, "jockey"))
        assert proof.source == "jra_official"
        assert receipt["official_receipts"][-1]["jockey_changes"]["1"]["jra_jockey_id"] == "01200"
    if early:
        assert receipt["prediction_audit"]["sk_blend"]["weights"]["winSK"] == 0.648


def test_manual_quote_delegates_only_to_native_service(setup):
    backend = FakeBackend()
    result = S.M.run_manual(
        "quote",
        DAY,
        policy_path=setup.policy,
        database_profile=setup.profile,
        output=setup.root / "artifacts/manual-connected",
        send=True,
        service_backend=backend,
        race_id=RID,
        clock=lambda: CUTOFF,
    )
    assert result["status"] == "NATIVE_REFRESH_COMMITTED"
    assert backend.calls == ["entry-load", ("boundary", RID), "load", ("refresh", RID)]


def test_runtime_preload_binds_history_parquet_audit_fastseal_and_entry_receipt(
    pending, tmp_path, monkeypatch
):
    raw = pending.projection.raw_rows.loc[
        pending.projection.raw_rows.race_id != RID
    ].copy()
    canonical = native_frame_sha(raw)
    rawpath = tmp_path / "raw.parquet"
    raw.to_parquet(rawpath, index=False)
    manifest = {
        "status": "DATA_READY",
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        "identity_bytes_verified": True,
        "legacy_id_fallback": False,
        "raw_rows_sha": canonical,
    }
    fast = {
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        "raw_rows_sha": canonical,
        "frame_sha_codec": S.FAST_FRAME_CODEC,
        "fast_frame_sha": S.fast_frame_sha(raw),
        "frame_sha_runtime": S.fast_seal_runtime(),
    }
    quality = {
        "status": "PASS",
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        "registration_sha": "a" * 64,
        "legacy_mapping_dependency": False,
        "heads": {h: "PASS" for h in S.MODEL_VERSIONS},
    }

    def save(name, value):
        path = tmp_path / name
        path.write_bytes(S.canonical_json(value))
        return str(path), S.M.file_sha(path)

    mp, ms = save("history.json", manifest)
    fp, fs = save("fast.json", fast)
    qp, qs = save("quality.json", quality)
    ep, es = save("entry.json", pending.entry_receipt)
    config = {
        "status": "ACTIVE",
        "source_contract_version": S.VERSION,
        "source_contract_sha": S.CONTRACT_SHA,
        "legacy_model_fallback_allowed": False,
        "model_year": 2026,
        "serving_from": "2026-11-09",
        "serving_through": "2026-12-31",
        "registration_sha": "a" * 64,
        "registration_path": "unused-test-registration.json",
        "registration_file_sha": "b" * 64,
        "quality_path": qp,
        "quality_file_sha": qs,
        "history_manifest_path": mp,
        "history_manifest_file_sha": ms,
        "history_raw_path": str(rawpath),
        "history_raw_file_sha": S.M.file_sha(rawpath),
        "history_raw_rows_sha": canonical,
        "history_fast_seal_path": fp,
        "history_fast_seal_file_sha": fs,
        "entry_receipts": {
            DAY.isoformat(): {
                "path": ep,
                "file_sha": es,
                "semantic_sha": S.identity_sha(pending.entry_receipt),
            }
        },
        "history_watermark": {
            "status": "NATIVE_HISTORY_COMPLETE",
            "source_contract_sha": S.CONTRACT_SHA,
            "unexplained_races": 0,
            "verified_through": "2026-11-20",
            "base_through": "2026-11-08",
            "history_days": ["2026-11-14", "2026-11-15"],
            "race_coverage": [
                {
                    "race_id": f"2026{venue}05{date_index:02d}{race_no:02d}",
                    "day": day,
                    "state": "published",
                    "expected_entries": 2,
                    "observed_entries": 2,
                }
                for date_index, day in enumerate(("2026-11-14", "2026-11-15"), 1)
                for venue in ("03", "05", "08")
                for race_no in range(1, 13)
            ],
        },
    }
    # Entirely invented source cells and full venue coverage; no private calendar
    # or research artifact is consulted by this contract-only fixture.
    from scripts.tests.test_source_exclusive180_calendar import calendar

    config["official_calendar"] = calendar()
    config["activation_sha"] = S.identity_sha(config)
    cp, _ = save("activation.json", config)
    calls = []
    monkeypatch.setattr(
        S,
        "load_native_production",
        lambda *a, **k: calls.append("frozen-models") or object(),
    )
    loaded = S.load_runtime(cp, day=DAY, policy=POLICY)
    assert calls == ["frozen-models"] and loaded["entry_sha"] == S.identity_sha(
        pending.entry_receipt
    )
    assert loaded["history"].audit["fast_frame_sha"] == S.fast_frame_sha(raw)
    assert loaded["additions"] is None
    from scripts.source_exclusive180 import morning

    pointer = {
        "manifest_path": str(tmp_path / "invented-morning.json"),
        "file_sha": "f" * 64,
    }
    config["morning_inputs"] = {DAY.isoformat(): pointer}
    config["activation_sha"] = S.identity_sha(
        {k: v for k, v in config.items() if k != "activation_sha"}
    )
    cp, _ = save("activation.json", config)
    seen = []
    sentinel = {"freeze": "synthetic-validated-freeze"}

    def morning_loader(metadata, **kwargs):
        seen.append((metadata, kwargs))
        return sentinel

    monkeypatch.setattr(morning, "load_native_morning", morning_loader)
    attached = S.load_runtime(cp, day=DAY, policy=POLICY)
    assert (
        attached["additions"] is sentinel
        and attached["morning_input_status"] == "VERIFIED"
    )
    assert seen[0][0] == pointer and seen[0][1]["expected_history_sha"] == canonical
    assert seen[0][1]["expected_entry_receipt_sha"] == S.identity_sha(
        pending.entry_receipt
    )

    def unprovided(*args, **kwargs):
        raise morning.MorningNotReady("MORNING_PINNED_REGULAR_FILE_REQUIRED")

    monkeypatch.setattr(morning, "load_native_morning", unprovided)
    unattached = S.load_runtime(cp, day=DAY, policy=POLICY)
    assert (
        unattached["additions"] is None
        and unattached["morning_input_reason"] == "MORNING_PINNED_REGULAR_FILE_REQUIRED"
    )
    rawpath.write_bytes(b"modified")
    with pytest.raises(S.ServiceNotReady, match="NATIVE_HISTORY_FILE_CHANGED"):
        S.load_runtime(cp, day=DAY, policy=POLICY)


def test_settlement_runtime_uses_only_entry_proof_and_new_writer(
    setup, settlement_env, monkeypatch
):
    from scripts.tests.test_source_exclusive180_settlement import receipts, AFTER

    session, entry = settlement_env
    setup.policy.write_text(json.dumps(POLICY))
    pin = S.M.strict_policy(setup.policy)[1]
    official = receipts(entry)
    for r in official:
        r["source_policy_sha256"] = pin
    config_path = setup.root / "config.json"
    config_path.write_text('{"status":"MODEL_NOT_REQUIRED_FOR_RESULTS"}')
    runtime = {
        "entry": entry,
        "entry_sha": S.identity_sha(entry),
        "config_path": str(config_path),
        "config_file_sha": S.M.file_sha(config_path),
    }

    @contextmanager
    def bound(profile, **kwargs):
        yield session
        session.commit()

    monkeypatch.setattr(S, "bound_session", bound)
    monkeypatch.setattr(
        S,
        "load_native_production",
        lambda *a, **k: pytest.fail("result loaded a model"),
    )
    monkeypatch.setattr(
        S, "predict_native", lambda *a, **k: pytest.fail("result made a prediction")
    )
    backend = S.RuntimeBackend(clock=lambda: AFTER)
    monkeypatch.setattr(
        backend,
        "collect",
        lambda *a, **k: {
            "receipts": official,
            "receipt_shas": [S.identity_sha(r) for r in official],
        },
    )
    output = setup.root / "artifacts/settlement"
    result = backend.results(
        S.M.read_profile(setup.profile), setup.policy, pin, runtime, DAY, RID, output
    )
    assert result["status"] == "NATIVE_RESULTS_COMMITTED"
    marker = json.loads((output / "settlement-receipt.committed.json").read_bytes())
    writer = json.loads((output / "settlement-receipt.json").read_bytes())
    assert (
        marker["status"] == "COMMITTED"
        and marker["receipt_sha"] == writer["receipt_sha"]
    )
    assert marker["written"] == writer["fact_rows_inserted"]
    assert marker["receipt_file_sha"] == S.M.file_sha(
        output / "settlement-receipt.json"
    )
