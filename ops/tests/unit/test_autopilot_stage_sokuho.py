"""180 T040: sokuho S1〜S4."""

from __future__ import annotations

from horseracing_ops.autopilot.stages import sokuho

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, races, t

R = races(SAT, 2)
ALL = set(R)


def test_s1_formal_present_and_moot_after_the_formal_window():
    e = ev(SAT, R, files={"SED": [fv("SED", "applied", edition="formal")]})
    assert sokuho(e, dc(SAT, ALL), ctx(t(SAT, 20))).state == "applied"
    v = sokuho(ev(SAT, R), dc(SAT, ALL), ctx(t(SAT, 16, plus=5)))
    assert (v.state, v.reason) == ("disabled", "formal_window")  # not "applied" (codex impl #11)


def test_s2_sokuho_present():
    e = ev(SAT, R, files={"SED": [fv("SED", "fetched", edition="sokuho")]})
    v = sokuho(e, dc(SAT, ALL), ctx(t(SAT, 20)))
    assert v.state == "applied" and v.reason is None


def test_s3_s4():
    e = ev(SAT, R, results_rows=frozenset({min(ALL)}))
    assert sokuho(e, dc(SAT, ALL), ctx(t(SAT, 17))).reason == "awaiting_all_results"
    e = ev(SAT, R, results_rows=frozenset(ALL))
    v = sokuho(e, dc(SAT, ALL), ctx(t(SAT, 17)))
    assert v.action.argv == ("jrdb_ops.sh", "fetch", SAT.isoformat(), "--kinds", "SED")
