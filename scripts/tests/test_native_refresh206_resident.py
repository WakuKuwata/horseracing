"""Spec 206 phase 1: the resident scheduler loop and the opt-in history-proof memo. No real config."""

import datetime as dt
import functools
import types

import pandas as pd
import pytest

from scripts.native_refresh206 import resident as R
from scripts.source_exclusive180 import service

JST = dt.timezone(dt.timedelta(hours=9))


def module(path, **attrs):
    value = types.ModuleType(path.stem)
    value.__file__ = str(path)
    vars(value).update(attrs)
    return value


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    return tmp_path


def test_watch_reports_a_changed_source_file(repo):
    a = repo / "a.py"
    a.write_text("X = 1\n")
    watch = R.SourceWatch({"a": module(a)})
    assert watch.changed() is None
    a.write_text("X = 2\n")
    assert watch.changed() == "SOURCE_CHANGED:a.py"


def test_watch_ignores_files_outside_the_repository(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("venv") / "lib.py"
    outside.write_text("X = 1\n")
    venv = repo / ".venv" / "pkg.py"
    venv.parent.mkdir()
    venv.write_text("X = 1\n")
    watch = R.SourceWatch({"o": module(outside), "v": module(venv)})
    assert watch.files == {}


def test_a_module_imported_and_edited_during_the_tick_is_a_change(repo):
    modules = {}
    watch = R.SourceWatch(modules)
    late = repo / "late.py"
    late.write_text("X = 1\n")
    modules["late"] = module(late)
    started = late.stat().st_mtime_ns
    assert watch.observe(since_ns=started) == "SOURCE_CHANGED_DURING_TICK:late.py"
    assert watch.observe(since_ns=started + 1) is None
    assert set(watch.files) == {late.resolve()}


def test_function_caches_of_repository_modules_are_cleared(repo, tmp_path_factory):
    calls = []

    @functools.lru_cache(maxsize=1)
    def ours():
        calls.append(1)
        return len(calls)

    @functools.lru_cache(maxsize=1)
    def theirs():
        return object()

    outside = tmp_path_factory.mktemp("venv") / "lib.py"
    modules = {"a": module(repo / "a.py", ours=ours), "b": module(outside, theirs=theirs)}
    ours()
    kept = theirs()
    assert R.clear_function_caches(modules) == 1
    assert ours() == 2 and theirs() is kept


class Clock:
    def __init__(self, start):
        self.now = start
        self.mono = 0.0

    def wall(self):
        return self.now

    def monotonic(self):
        return self.mono

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.advance(seconds)

    def advance(self, seconds):
        self.mono += seconds
        self.now += dt.timedelta(seconds=seconds)


@pytest.fixture
def loop(monkeypatch):
    monkeypatch.setattr(R, "EAGER", ())
    enabled = []
    monkeypatch.setattr(service, "enable_history_proof_memo", lambda: enabled.append(1), raising=False)
    monkeypatch.setattr(service, "HISTORY_PROOF_COUNTS", {"full": 0, "memo": 0}, raising=False)
    clock = Clock(dt.datetime(2026, 12, 7, 1, 0, tzinfo=dt.UTC))
    clock.slept = []
    return clock, enabled


def drive(clock, tick, **kwargs):
    options = dict(send=True, interval=60, max_hours=6, max_rss_mb=10**9)
    options.update(kwargs)
    return R.run(
        "settings.json", clock=clock.wall, monotonic=clock.monotonic, sleep=clock.sleep, tick=tick,
        wall_ns=lambda: 2**62, **options,
    )


def test_cadence_has_no_backlog_and_a_failing_tick_does_not_stop_the_loop(loop, capsys):
    clock, enabled = loop
    durations = iter([5, 200, 5, 5])
    seen = []

    def tick(settings, *, send):
        seen.append((settings, send))
        clock.advance(next(durations))
        if len(seen) == 2:
            raise ValueError("BOOM")
        return {"status": "MEETING_AUTOMATION_ACTIVE"}

    assert drive(clock, tick, max_ticks=4) == 0
    assert enabled == [1] and len(seen) == 4
    # 5 s tick -> sleep 55; 200 s overrun -> next tick at once (no catch-up); then back to cadence.
    assert clock.slept == [55.0, 0.0, 55.0]
    out = capsys.readouterr().out
    assert '"status":"NOT_READY"' in out and '"resident206":"TICK"' in out


def test_exits_at_the_jst_day_change_and_after_the_lifetime(loop):
    clock, _ = loop
    clock.now = dt.datetime(2026, 12, 7, 14, 58, tzinfo=dt.UTC)  # 23:58 JST
    ticks = []
    assert drive(clock, lambda s, send: ticks.append(1) or {}) == 0
    assert len(ticks) == 2  # 23:58, 23:59; the 00:00 JST check exits before a third tick
    clock2 = Clock(dt.datetime(2026, 12, 7, 1, 0, tzinfo=dt.UTC))
    clock2.slept = []
    ticks.clear()
    assert drive(clock2, lambda s, send: ticks.append(1) or {}, max_hours=0.05) == 0
    assert len(ticks) == 3  # 0, 60, 120 s; 180 s >= 0.05 h


def test_exits_when_a_loaded_source_changes_between_ticks(loop, monkeypatch, repo):
    clock, _ = loop
    source = repo / "scheduler.py"
    source.write_text("V = 1\n")
    monkeypatch.setitem(R.sys.modules, "fake_scheduler206", module(source))

    def tick(settings, *, send):
        source.write_text("V = 2\n")
        return {}

    assert drive(clock, tick, max_ticks=5) == 0
    assert clock.slept == [60.0]


def test_exits_on_the_rss_limit(loop):
    clock, _ = loop
    ticks = []
    assert drive(clock, lambda s, send: ticks.append(1) or {}, max_rss_mb=0) == 0
    assert ticks == []


def test_sigterm_inside_a_tick_finishes_it_and_between_ticks_exits_at_once(loop):
    import os
    import signal

    clock, _ = loop
    ticks = []

    def tick(settings, *, send):
        ticks.append(1)
        os.kill(os.getpid(), signal.SIGTERM)
        return {}

    assert drive(clock, tick, max_ticks=5) == 0
    assert ticks == [1] and clock.slept == []

    def sleep(seconds):
        os.kill(os.getpid(), signal.SIGTERM)

    clock.sleep = sleep
    ticks.clear()
    with pytest.raises(SystemExit) as stopped:
        drive(clock, lambda s, send: ticks.append(1) or {}, max_ticks=5)
    assert stopped.value.code == 0 and ticks == [1]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL or callable(signal.getsignal(signal.SIGTERM))


def test_an_unreadable_source_at_start_exits_before_any_tick(loop, monkeypatch, repo):
    clock, _ = loop
    monkeypatch.setitem(R.sys.modules, "gone206", module(repo / "gone.py"))
    ticks = []
    assert drive(clock, lambda s, send: ticks.append(1) or {}) == 0
    assert ticks == []


phase1 = pytest.mark.skipif(
    not hasattr(service, "_prove_history_rows"), reason="spec 206 phase-1 patch not applied to service.py"
)


@pytest.fixture
def proofs(monkeypatch):
    calls = []
    monkeypatch.setattr(service, "native_frame_sha", lambda frame: calls.append(len(frame)) or "s" * 64)
    monkeypatch.setattr(service, "HISTORY_PROOF_COUNTS", {"full": 0, "memo": 0})
    monkeypatch.setattr(service, "_HISTORY_PROOFS", None)
    return calls


@phase1
def test_without_opt_in_every_load_proves_the_history_in_full(proofs):
    frame = pd.DataFrame({"a": [1]})
    for _ in range(3):
        service._prove_history_rows(frame, ("k",), ("s" * 64, "s" * 64))
    assert proofs == [1, 1, 1] and service._HISTORY_PROOFS is None


@phase1
def test_opt_in_proves_each_key_once_and_never_remembers_a_failure(proofs):
    service.enable_history_proof_memo()
    frame = pd.DataFrame({"a": [1]})
    good = ("s" * 64, "s" * 64)
    service._prove_history_rows(frame, ("k1",), good)
    service._prove_history_rows(frame, ("k1",), good)
    service._prove_history_rows(frame, ("k2",), good)
    assert proofs == [1, 1]
    assert service.HISTORY_PROOF_COUNTS == {"full": 2, "memo": 1}
    for _ in range(2):
        with pytest.raises(service.ServiceNotReady, match="NATIVE_HISTORY_SEMANTIC_SHA_DIFFERS"):
            service._prove_history_rows(frame, ("k3",), ("t" * 64, "t" * 64))
    assert len(proofs) == 4 and ("k3",) not in service._HISTORY_PROOFS


@phase1
def test_the_memo_is_bounded(proofs):
    service.enable_history_proof_memo()
    frame = pd.DataFrame({"a": [1]})
    for index in range(9):
        service._prove_history_rows(frame, (index,), ("s" * 64, "s" * 64))
    assert len(service._HISTORY_PROOFS) <= 4


def test_each_tick_starts_from_the_environment_at_start(loop, monkeypatch):
    clock, _ = loop
    monkeypatch.setenv("HORSERACING_KEEP206", "1")
    monkeypatch.delenv("HORSERACING_JRA_MIN_INTERVAL_S", raising=False)
    seen = []

    def tick(settings, *, send):
        seen.append((R.os.environ.get("HORSERACING_JRA_MIN_INTERVAL_S"), R.os.environ.get("HORSERACING_KEEP206")))
        R.os.environ["HORSERACING_JRA_MIN_INTERVAL_S"] = "5"  # what validate_startup does
        R.os.environ.pop("HORSERACING_KEEP206")
        return {}

    drive(clock, tick, max_ticks=2)
    assert seen == [(None, "1"), (None, "1")]
