"""180 T017: the policy reader (absent = stopped, malformed = refused, fingerprint without
content) and the state files (atomic, broken = empty, pruning, monthly tick log, tick lock)."""

from __future__ import annotations

import datetime
import json
import threading

import pytest

from horseracing_ops.autopilot import STAGES
from horseracing_ops.autopilot.policy import PolicyUnreadable, config_fingerprint, load_policy
from horseracing_ops.autopilot.state import StateFile, TickLog, empty_state, prune, tick_lock

from .autopilot_fixtures import SAT, t


def _policy(tmp_path, **doc):
    p = tmp_path / "source-operations.json"
    p.write_text(json.dumps({"collection_paused": False, **doc}))
    return p


def test_absent_keys_mean_stopped(tmp_path):
    pol = load_policy(_policy(tmp_path))
    assert not pol.active and pol.mode == "record" and not any(pol.stages.values())


def test_collection_paused_stops_everything(tmp_path):
    pol = load_policy(_policy(tmp_path, collection_paused=True, autopilot_enabled=True,
                              autopilot_stages={s: True for s in STAGES}))
    assert not pol.active and not pol.stage_on("payouts")


@pytest.mark.parametrize("doc", [
    {"autopilot_enabled": "yes"},
    {"autopilot_mode": "dry"},
    {"autopilot_stages": {"payouts": True}},
    {"autopilot_stages": {s: 1 for s in STAGES}},
    {"netkeiba_enabled": "no"},
])
def test_malformed_is_refused(tmp_path, doc):
    with pytest.raises(PolicyUnreadable):
        load_policy(_policy(tmp_path, **doc))


def test_fingerprint_has_names_and_mtimes_only(tmp_path):
    secret = tmp_path / ".env.jrdb"
    secret.write_text("JRDB_MEMBER_PASSWORD=hunter2")
    fp = config_fingerprint((secret, tmp_path / "missing.json"))
    assert fp[0][0] == ".env.jrdb" and isinstance(fp[0][1], int) and fp[1] == ["missing.json", None]
    assert "hunter2" not in json.dumps(fp)


def test_state_roundtrip_broken_and_atomic(tmp_path):
    sf = StateFile(tmp_path / "state.json")
    assert sf.load() == empty_state()
    st = empty_state()
    st["last_tick_at"] = "x"
    sf.save(st)
    assert sf.load()["last_tick_at"] == "x"
    assert not list(tmp_path.glob(".state.*"))  # no temp file left
    (tmp_path / "state.json").write_text("{broken")
    assert sf.load() == empty_state()


def test_prune_drops_old_days_but_keeps_uncleared_notices():
    st = empty_state()
    old = (SAT - datetime.timedelta(days=40)).isoformat()
    st["attempts"] = {f"{old}/entries": {}, f"{SAT}/entries": {}}
    st["enqueued"] = {f"{old}/R": [], f"{SAT}/R": []}
    st["calendar"] = {old: {}, "_index": {}}
    st["notified"] = {f"{old}/payouts/x": {"cleared_at": "c"},
                      f"{old}/payouts/y": {"cleared_at": None}}
    st["outages"] = [{"race_day": old}, {"race_day": SAT.isoformat()}]
    out = prune(st, SAT)
    assert list(out["attempts"]) == [f"{SAT}/entries"] and list(out["enqueued"]) == [f"{SAT}/R"]
    assert list(out["calendar"]) == ["_index"]
    assert list(out["notified"]) == [f"{old}/payouts/y"]
    assert out["outages"] == [{"race_day": SAT.isoformat()}]


def test_tick_log_is_monthly_and_appends(tmp_path):
    log = TickLog(tmp_path)
    p1 = log.append({"a": 1}, t(SAT, 10))
    log.append({"a": 2}, t(SAT, 11))
    assert p1.name == "ticks-202611.jsonl" and len(p1.read_text().splitlines()) == 2


def test_tick_lock_is_exclusive(tmp_path):
    lock = tmp_path / "tick.lock"
    with tick_lock(lock) as a:
        assert a
        out = {}

        def other():
            with tick_lock(lock) as b:
                out["b"] = b

        th = threading.Thread(target=other)
        th.start()
        th.join()
        assert out["b"] is False
    with tick_lock(lock) as c:
        assert c
