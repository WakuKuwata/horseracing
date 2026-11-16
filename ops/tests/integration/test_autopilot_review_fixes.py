"""180 codex implementation review (2026-11-16): DB down notified on the 3rd tick (#8), status
readable during a tick (#12), races the official page cancels are not walked (#7), the index is
refreshed so a weekday holiday becomes a candidate (#6)."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.state import tick_lock
from horseracing_ops.autopilot.tick import TickDeps, run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    jrdb_file,
    live_deps,
    live_policy,
    seed_day,
    t,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)
MON = datetime.date(2026, 11, 23)  # 勤労感謝の日


def test_db_down_notifies_on_the_third_tick_once(tmp_path):
    sent: list = []
    deps = TickDeps(database_url="postgresql+psycopg://x:y@127.0.0.1:1/none",
                    state_dir=tmp_path, artifacts=tmp_path,
                    policy_loader=lambda: live_policy(payouts=True), fingerprint=lambda: [],
                    executor=None, sender=sent.append, clock=lambda: t(D, 10))
    for _ in range(4):
        assert run_tick(deps).exit_code == 2
    assert len(sent) == 1 and "DB" in sent[0]["body"]


def test_status_is_readable_while_a_tick_holds_the_lock(engine, session, tmp_path):
    seed_day(session, D, 1)
    deps = live_deps(engine, tmp_path, live_policy(payouts=True), Clock(t(D, 18)), None)
    deps.write_state = False
    with tick_lock(tmp_path / "state" / "tick.lock") as got:
        assert got
        res = run_tick(deps, record=True)
    assert res.exit_code == 0 and D.isoformat() in res.record["days"]


def test_cancelled_race_is_not_walked(engine, session, tmp_path):
    a, b = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    sf = sessionmaker(bind=engine, expire_on_commit=False)

    def calendar(_s):
        return {"jobs": [], "calendar": {"listed": True, "venues": {"05": [1, 2]},
                                         "cancelled": {"05": [2]}, "error": None,
                                         "listed_dates": [D.isoformat()]}}

    ex = FakeWrappers(sf, {f"jra_ops.sh calendar {D}": calendar})
    deps = live_deps(engine, tmp_path, live_policy(official_results=True), Clock(t(D, 18)), ex)
    res = run_tick(deps)
    raced = {v.race_id for v in res.verdicts if v.stage == "official_results" and v.race_id}
    assert raced == {a}


def test_weekday_holiday_becomes_a_candidate_through_the_index(engine, session, tmp_path):
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    calls = []

    def calendar(_s):
        calls.append(1)
        return {"jobs": [], "calendar": {"listed": True, "venues": {"05": [1]}, "cancelled": {},
                                         "error": None,
                                         "listed_dates": [MON.isoformat()],
                                         "covered_from": MON.isoformat(),
                                         "covered_to": MON.isoformat()}}

    ex = FakeWrappers(sf, {f"jra_ops.sh calendar {MON}": calendar,
                           f"jrdb_ops.sh fetch {MON} --kinds BAC KYI UKC":
                               lambda s: {"jobs": [{"reason_code": "not_published"}]}})
    # Sunday 15:30 with an empty cache: Monday is not a weekend day, the index refresh finds it
    deps = live_deps(engine, tmp_path, live_policy(entries=True), Clock(t(MON, 15, 30, plus=-1)),
                     ex)
    res = run_tick(deps)
    assert calls and MON.isoformat() in res.record["days"]
    assert any(c[:3] == ("jrdb_ops.sh", "fetch", MON.isoformat()) for c in ex.calls)
