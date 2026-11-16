"""180 T028: stop / reminder / resume notices with fixed send counts (codex tasks #7)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot import notify as N
from horseracing_ops.autopilot.stages import Verdict

from .autopilot_fixtures import SAT, t

H = datetime.timedelta(hours=1)


def _v(reason="persons_unreviewed", notify=True, race=None):
    return Verdict(SAT, "entries", "blocked", reason, race_id=race, notify=notify,
                   todo="レビュー")


def test_send_counts_first_reminder_clear_recur():
    ledger: dict = {}
    t0 = t(SAT, 16, plus=-1)
    first = N.plan([_v()], ledger, t0)
    assert [m["kind"] for m in first] == ["stop"]  # 初回: 1 通
    assert N.plan([_v()], ledger, t0 + 11 * H) == []  # 12 時間未満: 0 通
    rem = N.plan([_v()], ledger, t0 + 12 * H)
    assert [m["kind"] for m in rem] == ["reminder"]  # 12 時間到達: 督促 1 通
    assert N.plan([_v()], ledger, t0 + 30 * H) == []  # 以後は送らない
    assert N.plan([], ledger, t0 + 31 * H) == []  # 解消
    key = f"{SAT}/entries/persons_unreviewed"
    assert ledger[key]["cleared_at"]
    again = N.plan([_v()], ledger, t0 + 32 * H)
    assert [m["kind"] for m in again] == ["stop"]  # 再発は新しい初回


def test_race_level_verdicts_are_one_notice_with_a_count():
    msgs = N.plan([_v("missed", race="A"), _v("missed", race="B")], {}, t(SAT, 12))
    assert len(msgs) == 1 and "(2 レース)" in msgs[0]["body"]


def test_non_notifying_verdicts_send_nothing():
    assert N.plan([_v(notify=False)], {}, t(SAT, 12)) == []


def test_resume_message_and_sender_failure_is_swallowed():
    m = N.resume_message({"from": t(SAT, 10).isoformat(), "to": t(SAT, 13).isoformat(),
                          "race_day": SAT.isoformat(), "races_missed": ["a", "b"]})
    assert m["kind"] == "resume" and "2" in m["body"]

    def boom(_):
        raise RuntimeError

    N.send_all([m], boom)  # no exception


def test_osascript_escaping(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv

    monkeypatch.setattr(N.subprocess, "run", fake_run)
    N.osascript_sender({"body": 'a "quoted" \\ text'})
    assert seen["argv"][0] == "osascript" and '\\"quoted\\"' in seen["argv"][2]
