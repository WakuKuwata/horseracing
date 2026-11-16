"""180 T054: states that match two or more rows pick the upper one (first match wins)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.stages import entries, formal, formal_from, payouts, race_refresh

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, job, policy, races, t

R = races(SAT, 2)
ALL = set(R)
A = min(ALL)


def test_entries_held_beats_applied_and_persons():
    e = ev(SAT, R, files={"KYI": [fv("KYI", "applied", applied=ALL), fv("KYI", "held")]},
           race_static_jrdb=frozenset(ALL), persons_ready=False)
    assert entries(e, dc(SAT, ALL), ctx(t(SAT, 16, plus=-1))).reason == "held_present"


def test_entries_throttle_beats_fetch_but_not_the_switch():
    att = {f"{SAT}/entries": {"outcome": "waiting", "reason_code": "not_published",
                              "last_at": t(SAT, 15, 55, plus=-1).isoformat()}}
    e = ev(SAT, {})
    assert entries(e, dc(SAT, None), ctx(t(SAT, 16, plus=-1), attempts=att)).action is None
    v = entries(e, dc(SAT, None), ctx(t(SAT, 16, plus=-1), attempts=att,
                                      pol=policy(entries=False)))
    assert v.state == "disabled"


def test_payouts_old_applied_plus_new_held_is_held():
    cur = fv("HJC", "applied", applied=ALL)
    e = ev(SAT, R, results_rows=frozenset(ALL), files={"HJC": [cur, fv("HJC", "held")]})
    e.file_races = {cur.file_id: frozenset(ALL)}
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 20))).reason == "held_present"


def test_payouts_missing_results_beats_held():
    e = ev(SAT, R, results_rows=frozenset({A}), files={"HJC": [fv("HJC", "held")]})
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 20))).reason == "awaiting_all_results"


def test_formal_held_beats_pending_limit():
    at = formal_from(SAT)
    e = ev(SAT, R, files={"SED": [fv("SED", "partially_applied", applied={A},
                                     pending=ALL - {A}, edition="formal", fetched_at=at)],
                          "SRB": [fv("SRB", "held", edition="formal")]})
    v = formal(e, dc(SAT, ALL), ctx(at + datetime.timedelta(days=2)))
    assert v.reason == "held_present"


def test_refresh_applied_beats_in_flight_and_missed():
    post = t(SAT, 12)
    rid = f"{SAT.year}05050101"
    e = ev(SAT, {rid: post}, refresh_jobs={rid: [job(started=post - datetime.timedelta(minutes=50)),
                                                job("queued", started=None)]})
    v = race_refresh(e, dc(SAT, {rid}), ctx(post - datetime.timedelta(minutes=2)))[0]
    assert v.state == "applied"
