"""180 T055 (SC-009): the simulated situations, end to end through ``run_tick`` on the test DB
with fake wrappers (no production DB, no member site)."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.stages import formal_from
from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    calendar_answer,
    jrdb_file,
    live_deps,
    live_policy,
    results,
    seed_day,
    t,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)


def _v(res, stage, day=D, race=None):
    return next(v for v in res.verdicts if v.stage == stage and v.day == day and v.race_id == race)


def test_busy_with_a_manual_run_is_waiting_not_failure(engine, session, tmp_path):
    a, b = seed_day(session, D, 2, first=(10, 0))
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    for r in (a, b):
        results(session, r)
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    ex = FakeWrappers(sf, {
        f"jra_ops.sh calendar {D}": calendar_answer(D, [a, b]),
        f"jrdb_ops.sh fetch {D} --kinds HJC": lambda s: {"jobs": [], "exit_code": 3,
                                                         "error": "busy: jrdb 20261121"},
        f"jrdb_ops.sh fetch {D} --kinds SED": lambda s: {"jobs": [], "exit_code": 3},
    })
    deps = live_deps(engine, tmp_path, live_policy(payouts=True), Clock(t(D, 17)), ex)
    run_tick(deps)
    deps.clock.now = t(D, 17, 10)
    res = run_tick(deps)
    v = _v(res, "payouts")
    assert (v.state, v.reason) == ("waiting", "busy") and not v.notify


def test_auth_refusal_blocks_until_the_configuration_changes(engine, session, tmp_path):
    seed_day(session, D, 1)
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    ex = FakeWrappers(sf, {
        f"jrdb_ops.sh fetch {D} --kinds BAC KYI UKC": lambda s: {
            "jobs": [{"reason_code": "refused_auth"}], "exit_code": 1},
    })
    fp = {"v": [["p", 1]]}
    sent: list = []
    deps = live_deps(engine, tmp_path, live_policy(entries=True), Clock(t(D, 16, plus=-1)), ex,
                     sent)
    deps.fingerprint = lambda: fp["v"]
    run_tick(deps)
    deps.clock.now = t(D, 18, plus=-1)
    res = run_tick(deps)
    assert _v(res, "entries").reason == "config_refused"
    assert sum(1 for c in ex.calls if c[1] == "fetch") == 1  # not retried
    assert any("config_refused" in m["key"] for m in sent)
    fp["v"] = [["p", 2]]  # the operator fixed config/.env.jrdb
    deps.clock.now = t(D, 18, 10, plus=-1)
    run_tick(deps)
    assert sum(1 for c in ex.calls if c[1] == "fetch") == 2


def test_resume_after_sleep_picks_up_carried_stages(engine, session, tmp_path):
    """Asleep from Saturday 15:00 to the next Friday 10:00: the night's payouts and the
    Thursday formal step are both still done (no window was skipped), and one resume notice."""

    a, b = seed_day(session, D, 2, first=(10, 0))
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    ex = FakeWrappers(sf, {
        f"jra_ops.sh results {D}": lambda s: [results(s, r) for r in (a, b)] and None,
        f"jrdb_ops.sh fetch {D} --kinds HJC": lambda s: {"jobs": [{"reason_code": "fetched"}]},
        f"jrdb_ops.sh fetch {D} --kinds SED SRB": lambda s: {"jobs": [{"reason_code": "fetched"}]},
    })
    sent: list = []
    pol = live_policy(official_results=True, payouts=True, formal=True)
    deps = live_deps(engine, tmp_path, pol, Clock(t(D, 9, 30)), ex, sent)
    run_tick(deps)  # Saturday morning, then the Mac sleeps
    deps.clock.now = formal_from(D) + datetime.timedelta(hours=18)  # Friday 10:00
    res = run_tick(deps)
    called = {" ".join(c[:2]) for c in ex.calls}
    assert "jra_ops.sh results" in called
    assert any(m["kind"] == "resume" for m in sent)
    assert res.record["days"][D.isoformat()]["kind"] == "open"
    deps.clock.now += datetime.timedelta(minutes=30)
    run_tick(deps)
    assert any(c[-2:] == ("SED", "SRB") for c in ex.calls)  # the Thursday step was carried
    assert any(c[-1] == "HJC" for c in ex.calls)


def test_approval_resumes_the_stage(engine, session, tmp_path):
    a, b = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    for r in (a, b):
        results(session, r)
    held = jrdb_file(session, "HJC", D, "held")
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    ex = FakeWrappers(sf, {f"jra_ops.sh calendar {D}": calendar_answer(D, [a, b]),
                           f"jrdb_ops.sh payouts {D} --profile current":
                               lambda s: {"jobs": [], "exit_code": 0}})
    deps = live_deps(engine, tmp_path, live_policy(payouts=True), Clock(t(D, 18)), ex)
    assert _v(run_tick(deps), "payouts").reason == "held_present"
    held.status = "fetched"  # the operator approved it (apply-held)
    session.merge(held)
    session.commit()
    deps.clock.now = t(D, 18, 10)
    run_tick(deps)
    assert any(c[1] == "payouts" for c in ex.calls)


def test_budget_exhausted_actions_are_skipped_and_retried(engine, session, tmp_path):
    a, b = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    ex = FakeWrappers(sf, {})
    deps = live_deps(engine, tmp_path, live_policy(official_results=True), Clock(t(D, 18)), ex)
    deps.budget_s = 40  # less than the reserve + one action
    res = run_tick(deps)
    assert any(x.get("skipped") == "budget" for x in res.record["actions"])
    assert not any(c[1] == "results" for c in ex.calls)
    deps.budget_s = 540
    deps.clock.now = t(D, 18, 10)
    run_tick(deps)
    assert any(c[1] == "results" for c in ex.calls)
