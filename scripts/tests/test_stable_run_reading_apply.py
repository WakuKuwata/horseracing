"""v42's production commands (apply, activate, stop, rollback) in a sandbox: the real two files, the real patch and
206's own re-pinning, on a temporary tree and a copy of the release records. Nothing live is written."""

import contextlib
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_run_reading import bundle, release

REAL, STAGED = c.ROOT, c.ROOT / "artifacts/stable-run-reading/staging-v1"
WEEKDAY, MEETING = dt.date(2026, 12, 23), dt.date(2026, 12, 26)
TOMORROW = max(MEETING, dt.datetime.now(s.JST).date() + dt.timedelta(days=1))  # v40 itself starts on 12-26


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    if release.tree() != "base" or not STAGED.exists():
        pytest.skip("already applied, or the staged bundles are not on this machine")
    root = tmp_path / "repo"
    for name in j3.MODULES:
        (root / name).parent.mkdir(parents=True)
        (root / name).write_bytes((REAL / name).read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    phase0 = root / "phase0.py"  # stands for the files 206's phase 0 changed
    phase0.write_text("INTERVAL_FLOOR = 5\n")
    (root / "base.txt").write_text(f"{'0' * 64}  phase0.py\n")
    (root / "after.txt").write_text(f"{c.file_sha(phase0)}  phase0.py\n")
    policy = root / "config/policy.json"
    policy.parent.mkdir()
    policy.write_text(json.dumps({r206.INTERVAL_KEY: r206.AFTER_INTERVAL, "capture_only_dates": []}))
    model = c.seal({"code_hashes": {str(phase0): c.file_sha(phase0)}, "entry_receipts": {"2026-12-20": {}},
                    "official_calendar": {"venues_by_day": {MEETING.isoformat(): ["06"]}},
                    "quality_path": str(policy), "quality_file_sha": "unused"}, "activation_sha")
    settings = c.seal({"artifact_root": str(root / "runs"), "inference_code_hashes": model["code_hashes"],
                       "code_hashes": {str(p): c.file_sha(p) for p in (phase0, *(root / n for n in j3.MODULES))},
                       "policy_file_sha": c.file_sha(policy)}, "settings_sha")
    for name, value in {
        "ROOT": root, "BASE_SHAS": root / "base.txt", "AFTER_SHAS": root / "after.txt", "POLICY": policy,
        "MODEL": c.write(root / "config/model.json", model), "SETTINGS": c.write(root / "config/settings.json", settings),
        "MODEL_LOCK": root / "config/model.lock", "TEN_AM_RELEASE": root / "tenam/release.json",
        "PLIST": tmp_path / "none.plist", "SERVER_PLIST": tmp_path / "none-server.plist",
    }.items():
        monkeypatch.setattr(r206, name, value)
    monkeypatch.setattr(r206, "_verify_fresh", lambda today: None)
    monkeypatch.setattr(r206.contract, "load_policy", lambda p: json.loads(Path(p).read_text()))
    monkeypatch.setattr(r206.contract, "validate_activation", lambda *a, **k: None)
    monkeypatch.setattr(r206.C, "load_settings", lambda p: c.sealed(c.read(p), "settings_sha"))
    monkeypatch.setattr(r206, "_load_production", lambda model: None)
    monkeypatch.setattr(r206, "_validate_serving", lambda policy: None)
    monkeypatch.setattr(release, "TREE", root)
    monkeypatch.setattr(j3, "_activation_locks", contextlib.nullcontext)  # the live lock is not touched
    report = tmp_path / "preflight.json"
    c.write(report, c.seal({"tools": release._tools(), "after": j3._shas(release.AFTER), "staged": r2027._staged(STAGED)},
                           "report_sha"))

    def state():
        return {p: Path(p).read_bytes() for p in (*(root / n for n in j3.MODULES), r206.MODEL, r206.SETTINGS)}

    yield root, report, state


def test_apply_pins_everything_and_rollback_restores_the_bytes(sandbox):
    root, report, state = sandbox
    before = state()
    with pytest.raises(c.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        release.apply(root / "day", STAGED, report, today=MEETING)
    assert state() == before
    release.apply(root / "out", STAGED, report, today=WEEKDAY)
    pins = c.sealed(c.read(r206.SETTINGS), "settings_sha")["code_hashes"]
    assert release.tree() == "patched" and all(pins[p] == c.file_sha(p) for p in release.PINS)
    assert all(pins[str(root / n)] == c.file_sha(root / n) for n in j3.MODULES)
    assert r206.check(today=WEEKDAY)["stale_pins"] == []
    release.rollback(root / "out", today=WEEKDAY)
    assert state() == before and release.tree() == "base"


def test_a_report_of_other_tools_or_bundles_is_refused(sandbox, monkeypatch):
    root, report, state = sandbox
    before = state()
    monkeypatch.setattr(r2027, "_staged", lambda folder: {})
    with pytest.raises(c.AutomationNotReady, match="RUN_READING_PREFLIGHT_IS_OLD"):
        release.apply(root / "out", STAGED, report, today=WEEKDAY)
    assert state() == before


@pytest.mark.skipif(TOMORROW >= dt.date(2026, 12, 30), reason="needs a December day to start on")
def test_activate_twice_then_stop_from_the_top(sandbox, tmp_path, monkeypatch):
    """On a copy of the live records: v40, v10 and the 2027 extension are already active there and must not change."""
    root, report, _ = sandbox
    live, copy = s.artifact_root(REAL), tmp_path / "forecast"
    shutil.copytree(live, copy, ignore=lambda path, names: [
        n for n in names if n.endswith(".lock") or (Path(path) == live and n.startswith("20"))])
    below = {p: p.read_bytes() for p in copy.rglob("*.json")}
    monkeypatch.setattr(s, "artifact_root", lambda _: copy)
    with pytest.raises(c.AutomationNotReady, match="RUN_READING_NOT_DEPLOYED"):
        release.activate(STAGED, report, TOMORROW)
    monkeypatch.setattr(release, "TREE", REAL)
    with release.wiring():  # the process that activates has read the patched files
        monkeypatch.setattr(s, "artifact_root", lambda _: copy)
        monkeypatch.setattr(release, "TREE", root)
        release.apply(root / "out", STAGED, report, today=WEEKDAY)
        first = release.activate(STAGED, report, TOMORROW)
        files = {p: p.read_bytes() for p in copy.rglob("*.json")}
        assert release.activate(STAGED, report, TOMORROW) == first
        assert {p: p.read_bytes() for p in copy.rglob("*.json")} == files and below.items() <= files.items()
        assert first == {TOMORROW.isoformat(): bundle.MODEL, chain.FROM: bundle.MODEL}
        with pytest.raises(c.AutomationNotReady, match="RUN_READING_ALREADY_ACTIVE"):
            release.rollback(root / "out", today=WEEKDAY)
        now, january = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=5), dt.date(2027, 1, 5)

        def serves(day):
            return s.release_for(REAL, day, now=now)["model_version"]

        assert serves(dt.date(2026, 12, 31)) == bundle.MODEL and serves(dt.date(2027, 7, 1)) == s.TURF_CLOCK_PROFILE_MODEL
        assert s.obstacle_release_for(REAL, january, now=now)["model_version"] == s.OBSTACLE_INDEX_MODEL
        assert release.stop("reading", january) == [bundle.MODEL]
        assert serves(january) == bundle.PARENT_MODEL and serves(dt.date(2027, 1, 4)) == bundle.MODEL
        after = january + dt.timedelta(days=1)
        assert len(release.stop("extension", after)) == 14
        assert serves(after) == s.TURF_CLOCK_PROFILE_MODEL
        assert s.obstacle_release_for(REAL, after, now=now)["model_version"] == s.OBSTACLE_COLLATERAL_MODEL
