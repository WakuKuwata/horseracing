"""Spec 209: previous-day forecast automation. No network, no database, no real config."""

import datetime as dt
import json

import pytest

from scripts.eve_auto209 import run as R
from scripts.jrdb_morning184 import common as C
from scripts.source_exclusive180 import manual

JST = R.JST
DAY = dt.date(2026, 12, 20)
EVE = dt.date(2026, 12, 19)


def at(hour, minute=0, day=EVE):
    return dt.datetime.combine(day, dt.time(hour, minute), JST)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += dt.timedelta(seconds=seconds)


class FakeOps:
    """Each submitted job runs for `run_polls` polls, then ends with the scripted outcome."""

    def __init__(self, outcomes=None, run_polls=1, queued_forever=False):
        self.outcomes = outcomes or {}
        self.run_polls, self.queued_forever = run_polls, queued_forever
        self.submitted, self.jobs = [], {}

    def submit(self, race_id):
        self.submitted.append(race_id)
        job_id = f"job-{len(self.submitted)}"
        status, reason = self.outcomes.get(race_id, [("succeeded", None)]).pop(0) \
            if self.outcomes.get(race_id) else ("succeeded", None)
        self.jobs[job_id] = {"polls": 0, "status": status, "reason": reason}
        return {"job_id": job_id, "status": "queued", "reused": False}

    def job(self, job_id):
        job = self.jobs[job_id]
        job["polls"] += 1
        if self.queued_forever:
            return {"status": "queued"}
        if job["polls"] <= self.run_polls:
            return {"status": "running"}
        return {"status": job["status"], "reason": job["reason"]}


def rows(day=DAY):
    flat = [(f"20260605{d:02d}{n:02d}", f"h{d}{n}{k}", k, "芝") for d in (1,) for n in (1, 2) for k in (1, 2, 3)]
    jump = [(f"2026060501{3:02d}", f"j{k}", k, "障") for k in (1, 2, 3)]
    return flat + jump


@pytest.fixture
def setup(tmp_path, monkeypatch):
    receipt = tmp_path / "entry-receipt.json"

    def write_receipt(data=None):
        data = rows() if data is None else data
        receipt.write_text(json.dumps({"native_rows": [
            {"race_id": r, "horse_id": h, "horse_number": n, "track_type": t} for r, h, n, t in data
        ]}))
        return {"path": str(receipt), "file_sha": C.file_sha(receipt), "semantic_sha": "x"}

    config_path = tmp_path / "model.json"

    def write_config(registered=True):
        config = {"official_calendar": {"venues_by_day": {DAY.isoformat(): ["06"]}}}
        if registered:
            config["entry_receipts"] = {DAY.isoformat(): write_receipt()}
        config_path.write_text(json.dumps(config))

    write_config()
    policy = {"collection_paused": False, "capture_only_dates": [DAY.isoformat()]}
    monkeypatch.setattr(manual, "strict_policy", lambda path: (policy, "sha"))
    env = {
        "HORSERACING_SOURCE180_DATABASE_PROFILE": str(tmp_path / "profile.env"),
        "HORSERACING_SOURCE_POLICY_PATH": str(tmp_path / "policy.json"),
        "HORSERACING_SOURCE180_MODEL_CONFIG": str(config_path),
    }
    db = {(r, h, n) for r, h, n, _ in rows()}
    return {"env": env, "policy": policy, "write_config": write_config, "db": db, "root": tmp_path / "out"}


def tick(setup, clock, ops, *, launch=None, db=None, send=True):
    def refuse(*args, **kwargs):
        raise AssertionError("entry import must not run")

    return R.tick(
        send=send, env=setup["env"], clock=clock, ops=ops, launch=launch or refuse,
        db_rows=lambda env, day: setup["db"] if db is None else db, sleep=clock.sleep, root=setup["root"],
    )


def test_rounds_follow_the_clock_and_never_replay_a_backlog():
    assert R.round_for(at(18, 59)) is None
    assert R.round_for(at(19)) == "first"
    assert R.round_for(at(20)) == "retry"
    assert R.round_for(at(21, 29)) == "retry"
    assert R.round_for(at(21, 30)) == "update"
    assert R.round_for(at(23, 30)) is None
    assert R.target(at(19)) == DAY


@pytest.mark.parametrize("change", ["paused", "no_meeting", "not_approved"])
def test_non_target_days_send_nothing(setup, change):
    if change == "paused":
        setup["policy"]["collection_paused"] = True
    elif change == "no_meeting":
        setup["policy"]["capture_only_dates"] = []
        setup["write_config"]()
        config = json.loads(open(setup["env"]["HORSERACING_SOURCE180_MODEL_CONFIG"]).read())
        config["official_calendar"]["venues_by_day"] = {}
        open(setup["env"]["HORSERACING_SOURCE180_MODEL_CONFIG"], "w").write(json.dumps(config))
    else:
        setup["policy"]["capture_only_dates"] = ["2026-12-27"]
    ops = FakeOps()
    report = tick(setup, Clock(at(19)), ops)
    assert report["status"] == "NO_EVE_TARGET"
    assert ops.submitted == []
    assert not setup["root"].exists()


def test_outside_window_and_plan_only_send_nothing(setup):
    ops = FakeOps()
    assert tick(setup, Clock(at(18)), ops)["status"] == "OUTSIDE_WINDOW"
    assert tick(setup, Clock(at(19)), ops, send=False)["status"] == "PLAN_ONLY"
    assert ops.submitted == []


def test_first_round_submits_flat_races_one_at_a_time(setup):
    ops = FakeOps()
    report = tick(setup, Clock(at(19)), ops)
    assert report["status"] == "DONE"
    assert ops.submitted == ["202606050101", "202606050102"]  # jump race excluded
    assert [r["status"] for r in report["results"]] == ["succeeded", "succeeded"]
    state = json.loads((setup["root"] / DAY.isoformat() / "state.json").read_text())
    assert all(a["job_id"] for r in state["races"].values() for a in r["attempts"])
    assert list((setup["root"] / DAY.isoformat() / "rounds").glob("first-*.json"))


def test_retry_only_waiting_or_conflict_reasons_and_cap(setup):
    ops = FakeOps(outcomes={
        "202606050101": [("skipped", "HISTORY_SELECTED_ENTRY_RAW_MISSING")] * 3,
        "202606050102": [("skipped", "EVE_JRDB_REFERENCE_UNAVAILABLE")],
    })
    tick(setup, Clock(at(19)), ops)
    tick(setup, Clock(at(20)), ops)
    tick(setup, Clock(at(20, 30)), ops)
    tick(setup, Clock(at(21)), ops)  # third retry refused by the cap
    assert ops.submitted == ["202606050101", "202606050102", "202606050101", "202606050101"]


def test_update_recomputes_each_race_once(setup):
    ops = FakeOps()
    tick(setup, Clock(at(19)), ops)
    tick(setup, Clock(at(21, 30)), ops)
    tick(setup, Clock(at(22)), ops)
    assert ops.submitted == ["202606050101", "202606050102"] * 2


def test_missing_entries_are_imported_synchronously_once(setup):
    setup["write_config"](registered=False)
    calls = []

    def launch(command, **kwargs):
        calls.append((command, kwargs))
        out = command[command.index("--out") + 1]
        assert command[command.index("--action") + 1] == "refresh"
        assert command[command.index("--date") + 1] == DAY.isoformat()
        assert "--send" in command and "DATABASE_URL" not in kwargs["env"]
        assert kwargs["timeout"] <= R.ENTRY_TIMEOUT
        open(f"{out}/result.json", "w").write(json.dumps({"status": "NATIVE_DAY_ENTRIES_READY"}))
        setup["write_config"](registered=True)

    ops = FakeOps()
    report = tick(setup, Clock(at(19)), ops, launch=launch)
    assert report["status"] == "DONE" and len(calls) == 1
    assert ops.submitted == ["202606050101", "202606050102"]


def test_unpublished_entries_stop_and_retry_later(setup):
    setup["write_config"](registered=False)

    def launch(command, **kwargs):
        out = command[command.index("--out") + 1]
        open(f"{out}/result.json", "w").write(json.dumps({
            "status": "NOT_READY", "business_write_state": "NOT_STARTED",
            "reasons": ["NATIVE_DAY_ENTRY_VENUES_DIFFER"],
        }))

    ops = FakeOps()
    report = tick(setup, Clock(at(19)), ops, launch=launch)
    assert report == {**report, "status": "STOPPED", "reason": "NATIVE_DAY_ENTRY_VENUES_DIFFER"}
    assert ops.submitted == []
    assert tick(setup, Clock(at(20)), ops, launch=launch)["reason"] == "NATIVE_DAY_ENTRY_VENUES_DIFFER"


def test_unconfirmed_entry_write_blocks_automatic_reruns(setup):
    setup["write_config"](registered=False)

    def launch(command, **kwargs):
        out = command[command.index("--out") + 1]
        open(f"{out}/result.json", "w").write(json.dumps({
            "status": "FAILED", "business_write_state": "STARTED", "reasons": ["X_FAILED"],
        }))

    tick(setup, Clock(at(19)), FakeOps(), launch=launch)
    report = tick(setup, Clock(at(20)), FakeOps())
    assert report["reason"] == "EVE_AUTO_ENTRY_COMMIT_UNCONFIRMED"


def test_entry_import_refused_near_the_deadline(setup):
    setup["write_config"](registered=False)
    report = tick(setup, Clock(at(23, 29) + dt.timedelta(seconds=30)), FakeOps())
    assert report["reason"] == "EVE_AUTO_ENTRY_WINDOW_CLOSED"


def test_database_mismatch_reimports_then_stops_before_submitting(setup):
    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        out = command[command.index("--out") + 1]
        open(f"{out}/result.json", "w").write(json.dumps({"status": "NATIVE_DAY_ENTRIES_READY"}))

    ops = FakeOps()
    report = tick(setup, Clock(at(19)), ops, launch=launch, db=set(sorted(setup["db"])[1:]))
    assert len(calls) == 1
    assert report["reason"] == "EVE_AUTO_ENTRIES_DIFFER_FROM_DATABASE"
    assert ops.submitted == []


def test_stalled_queue_stops_the_round(setup):
    ops = FakeOps(queued_forever=True)
    report = tick(setup, Clock(at(19)), ops)
    assert ops.submitted == ["202606050101"]
    assert report["results"][0]["reason"] == "EVE_AUTO_QUEUE_TIMEOUT"


def test_resume_waits_on_an_accepted_job_without_resubmitting(setup):
    ops = FakeOps()
    folder = setup["root"] / DAY.isoformat()
    C.write(folder / "state.json", {
        "schema_version": R.SCHEMA, "race_date": DAY.isoformat(), "entries": [],
        "races": {"202606050101": {"attempts": [
            {"round": "first", "intent_at": at(19).isoformat(), "job_id": "job-0", "status": None},
        ]}},
    })
    ops.jobs["job-0"] = {"polls": 0, "status": "succeeded", "reason": None}
    tick(setup, Clock(at(19, 30)), ops)
    assert ops.submitted == ["202606050102"]


def test_resume_after_lost_post_counts_a_new_attempt(setup):
    ops = FakeOps()
    folder = setup["root"] / DAY.isoformat()
    C.write(folder / "state.json", {
        "schema_version": R.SCHEMA, "race_date": DAY.isoformat(), "entries": [],
        "races": {"202606050101": {"attempts": [
            {"round": "first", "intent_at": at(19).isoformat(), "job_id": None, "status": None},
        ]}},
    })
    tick(setup, Clock(at(19, 30)), ops)
    state = json.loads((folder / "state.json").read_text())
    attempts = state["races"]["202606050101"]["attempts"]
    assert [a["status"] for a in attempts] == ["unconfirmed", "succeeded"]


def test_concurrent_round_is_refused(setup):
    folder = setup["root"] / DAY.isoformat()
    with C.lock(folder / "run.lock"):
        with pytest.raises(C.AutomationNotReady, match="AUTOMATION_ALREADY_ACTIVE"):
            tick(setup, Clock(at(19)), FakeOps())
