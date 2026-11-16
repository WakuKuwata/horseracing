"""The decision table (contracts/stages.md) as pure functions: (time, evidence, past attempts) →
one verdict per (day, stage) — and per race for ``race_refresh`` / ``official_results``.

Each stage's rows are evaluated top-down, first match wins. Nothing here touches the DB, the
network or a file; the tick feeds the evidence in and runs the actions out.

Deviation recorded in tasks.md (T049): ``masters`` only fetches KZA/CZA. The persons dry-run needs
operator-chosen inputs (profiles, target codes); the persons gate itself is read by ``entries``
(``persons_readiness``) and stops there."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

from horseracing_scrape.jrdb.files import SED_FORMAL_WEEKDAY

from . import JST
from .calendar import DayCalendar
from .evidence import DayEvidence, JobInfo
from .policy import AutopilotPolicy

MIN = datetime.timedelta(minutes=1)
HOUR = datetime.timedelta(hours=1)
THROTTLE = {
    "entries": 20 * MIN,
    "official_results": 20 * MIN,
    "payouts": 20 * MIN,
    "sokuho": 20 * MIN,
    "formal": 30 * MIN,
    "masters": 30 * MIN,
}
RECHECK_EVERY = 3 * HOUR
PRIORITY = {
    "race_refresh": 0,
    "payouts": 1,
    "official_results": 2,
    "entries": 3,
    "formal": 4,
    "sokuho": 5,
    "masters": 6,
}
REFRESH_BEFORE = 60 * MIN
REFRESH_STOP = 5 * MIN
REFRESH_RETRY_AFTER = 30 * MIN
LATE_AFTER_LAST_POST = 3 * HOUR
FORMAL_PENDING_LIMIT = 24 * HOUR
FAILURES_TO_NOTIFY = 3
#: netkeiba's 通過順 are published the next day: the back-fill is queued once from D+1 09:00
#: (also for a carried-over day) and the race is reported stopped if 6 h later it still lacks them
BACKFILL_WAIT = 6 * HOUR


@dataclass(frozen=True)
class Action:
    stage: str
    day: datetime.date
    kind: str  # run | enqueue
    argv: tuple[str, ...] = ()
    race_id: str | None = None
    origin: str | None = None
    recheck: bool = False

    @property
    def priority(self) -> int:
        return PRIORITY[self.stage]

    @property
    def attempt_key(self) -> str:
        base = f"{self.day.isoformat()}/{self.stage}"
        return base + ("/recheck" if self.recheck else "")


@dataclass
class Verdict:
    day: datetime.date
    stage: str
    state: str  # applied | waiting | blocked | unknown | disabled
    reason: str | None = None
    race_id: str | None = None
    action: Action | None = None
    notify: bool = False
    races_done: int | None = None
    races_expected: int | None = None
    last_success_at: str | None = None
    todo: str | None = None

    def view(self) -> dict:
        out = {
            "date": self.day.isoformat(),
            "stage": self.stage,
            "state": self.state,
            "reason": self.reason,
        }
        for k in ("race_id", "races_done", "races_expected", "last_success_at", "todo"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        if self.action is not None:
            out["action"] = " ".join(self.action.argv) if self.action.kind == "run" else (
                f"enqueue {self.action.origin} {self.action.race_id}"
            )
        if self.notify:
            out["notify"] = True
        return out


@dataclass
class Ctx:
    now: datetime.datetime
    policy: AutopilotPolicy
    attempts: dict = field(default_factory=dict)  # attempt key → dict
    enqueued: dict = field(default_factory=dict)  # "D/rid" → [ {job_id, reused, at, origin} ]
    fingerprint: list = field(default_factory=list)

    @property
    def local(self) -> datetime.datetime:
        return self.now.astimezone(JST)


# --------------------------------------------------------------------------- helpers


def at(day: datetime.date, hh: int, mm: int = 0, *, plus_days: int = 0) -> datetime.datetime:
    return datetime.datetime.combine(
        day + datetime.timedelta(days=plus_days), datetime.time(hh, mm), tzinfo=JST
    )


def formal_from(day: datetime.date) -> datetime.datetime:
    """The first moment a fetch of ``day``'s SED is classified 正式 (``files.sed_edition``)."""

    offset = (SED_FORMAL_WEEKDAY - day.weekday()) % 7 or 7
    return at(day, 16, plus_days=offset)


def last_post(ev: DayEvidence) -> datetime.datetime | None:
    posts = [p for p in ev.races.values() if p is not None]
    return max(posts) if posts else None


def _parse(ts: str | None) -> datetime.datetime | None:
    return datetime.datetime.fromisoformat(ts) if ts else None


def common(stage: str, day: datetime.date, ctx: Ctx, *, key: str | None = None) -> Verdict | None:
    """C2/C3 (switches), C5 (refused until the configuration changes), C6 (throttle after a
    waiting / failed attempt). C1 (DB down) and C4 (closed day) are the tick's."""

    if not ctx.policy.stage_on(stage):
        return Verdict(day, stage, "disabled", "switched_off")
    att = ctx.attempts.get(key or f"{day.isoformat()}/{stage}")
    if not att:
        return None
    if att.get("outcome") == "refused":
        if att.get("config_fingerprint") == ctx.fingerprint:
            return Verdict(day, stage, "blocked", "config_refused", notify=True,
                           todo="設定・認証を確かめる(config/.env.jrdb・policy)")
        return None
    last = _parse(att.get("last_at"))
    if att.get("outcome") in ("waiting", "failed") and last is not None:
        if ctx.now - last < THROTTLE.get(stage, 20 * MIN):
            reason = att.get("reason_code") or "throttled"
            failing = int(att.get("consecutive_failures", 0)) >= FAILURES_TO_NOTIFY
            # the notice itself comes from failing_verdicts() on every tick while it lasts
            return Verdict(day, stage, "waiting", "run_failing" if failing else reason)
    return None


def _run(stage: str, day: datetime.date, *argv: str, recheck: bool = False) -> Action:
    return Action(stage, day, "run", tuple(argv), recheck=recheck)


def _recheck_due(ctx: Ctx, action_key: str) -> bool:
    att = ctx.attempts.get(action_key)
    if att and att.get("outcome") == "refused" and att.get("config_fingerprint") == ctx.fingerprint:
        return False  # C5 also for the re-check fetch (codex impl #3)
    last = _parse(att.get("last_at")) if att else None
    return last is None or ctx.now - last >= RECHECK_EVERY


def _recheck_refused(ctx: Ctx, action_key: str) -> bool:
    att = ctx.attempts.get(action_key)
    return bool(att and att.get("outcome") == "refused"
                and att.get("config_fingerprint") == ctx.fingerprint)


def repeated_too_soon(ctx: Ctx, action: Action) -> bool:
    """The same command for the same stage/day ran less than the stage's interval ago, whatever
    it returned (codex impl #9: a 正式版 run that leaves races pending is exit 0)."""

    att = ctx.attempts.get(action.attempt_key)
    if not att or att.get("argv") != list(action.argv):
        return False
    last = _parse(att.get("last_at"))
    return last is not None and ctx.now - last < THROTTLE.get(action.stage, 20 * MIN)


def failing_verdicts(ctx: Ctx) -> list[Verdict]:
    """A notifying verdict for every stage whose attempts keep failing (3+ in a row), on every
    tick until one succeeds — so a tick that retries does not clear the notice (codex impl #10).
    Refusals on a re-check fetch are reported the same way."""

    out = []
    for key, att in ctx.attempts.items():
        parts = key.split("/")
        try:
            day = datetime.date.fromisoformat(parts[0])
        except ValueError:
            continue
        stage = parts[1] if len(parts) > 1 else "?"
        if int(att.get("consecutive_failures", 0)) >= FAILURES_TO_NOTIFY:
            out.append(Verdict(day, stage, "waiting", "run_failing", notify=True,
                               todo="ticks の actions で終了コードを見る"))
        elif len(parts) > 2 and parts[2] == "recheck" and _recheck_refused(ctx, key):
            out.append(Verdict(day, stage, "blocked", "config_refused", notify=True,
                               todo="設定・認証を確かめる(config/.env.jrdb・policy)"))
    return out


# --------------------------------------------------------------------------- entries


def entries(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> Verdict:
    day, stage = ev.day, "entries"
    if v := common(stage, day, ctx):
        return v
    if ctx.now < at(day, 15, plus_days=-1):
        return Verdict(day, stage, "waiting", "not_yet")  # E1
    if ev.has_status(("KYI", "BAC", "UKC"), "held"):
        return Verdict(day, stage, "blocked", "held_present", notify=True,
                       todo=f"jrdb_ops.sh show-held {day} → apply-held")  # E2
    kyi = ev.current("KYI")
    db = set(ev.races)
    if kyi is not None and db and db <= kyi.applied_races() and db <= ev.race_static_jrdb:
        done = len(db)
        if cal.expected is not None and set(cal.expected) <= db:
            return Verdict(day, stage, "applied", races_done=done,
                           races_expected=len(cal.expected))  # E3
        late = ctx.now >= at(day, 20, plus_days=-1)
        return Verdict(day, stage, "unknown", "calendar_unconfirmed", notify=late,
                       races_done=done)  # E4
    if not ev.versions("KYI"):
        if ctx.now >= at(day, 23, 59):
            return Verdict(day, stage, "blocked", "kyi_never_arrived", notify=True,
                           todo="JRDB の当日ファイル・緊急モード(178 manual §3)")
        return Verdict(day, stage, "waiting", "to_fetch",
                       action=_run(stage, day, "jrdb_ops.sh", "fetch", day.isoformat(),
                                   "--kinds", "BAC", "KYI", "UKC"))  # E5
    if ev.persons_ready is False:
        return Verdict(day, stage, "blocked", "persons_unreviewed", notify=True,
                       todo=f"騎手・調教師のレビュー {ev.persons_unreviewed} 件"
                       "(jrdb_ops.sh persons)")
    if ev.persons_ready is None:
        return Verdict(day, stage, "blocked", "kyi_text_missing", notify=True,
                       todo="artifacts/jrdb/KYI の展開済みテキストを確かめる")
    return Verdict(day, stage, "waiting", "to_write",
                   action=_run(stage, day, "jrdb_ops.sh", "entries", day.isoformat(),
                               "--profile", "current"))  # E7


# --------------------------------------------------------------------------- race_refresh


def _refresh_ok(j: JobInfo, since: datetime.datetime) -> bool:
    return (
        j.status == "succeeded"
        and j.started_at is not None
        and j.started_at >= since
        and bool(j.summary.get("odds_written_by"))
        and bool(j.summary.get("predict_job_id"))
    )


def race_refresh(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> list[Verdict]:
    day, stage = ev.day, "race_refresh"
    if v := common(stage, day, ctx):
        return [v]
    out = []
    for rid in sorted(ev.races):
        post = ev.races[rid]
        if post is None:
            out.append(Verdict(day, stage, "waiting", "post_time_unknown", race_id=rid))
            continue
        since = post - REFRESH_BEFORE
        jobs = ev.refresh_jobs.get(rid, [])
        if ctx.now < since:
            out.append(Verdict(day, stage, "waiting", "not_yet", race_id=rid))  # R1
            continue
        if any(_refresh_ok(j, since) for j in jobs):
            out.append(Verdict(day, stage, "applied", race_id=rid))  # R2
            continue
        if any(j.status in ("queued", "running") for j in jobs):
            out.append(Verdict(day, stage, "waiting", "in_flight", race_id=rid))  # R3
            continue
        no_predict = [
            j for j in jobs
            if j.status == "succeeded" and j.started_at is not None and j.started_at >= since
            and j.summary.get("odds_written_by") and not j.summary.get("predict_job_id")
        ]
        if len(no_predict) >= 2:
            out.append(Verdict(day, stage, "blocked", "predict_not_enqueued", race_id=rid,
                               notify=True, todo="ops の predict_on_refresh を確かめる"))  # R4
            continue
        if ctx.now > post - REFRESH_STOP:
            out.append(Verdict(day, stage, "blocked", "missed_window", race_id=rid))  # R5
            continue
        mine = ctx.enqueued.get(f"{day.isoformat()}/{rid}", [])
        act = Action(stage, day, "enqueue", race_id=rid, origin="daily_bulk")
        if not mine:
            out.append(Verdict(day, stage, "waiting", "to_enqueue", race_id=rid, action=act))
        elif len(mine) == 1 and ctx.now - _parse(mine[0]["at"]) >= REFRESH_RETRY_AFTER:
            out.append(Verdict(day, stage, "waiting", "to_enqueue_again", race_id=rid,
                               action=act))  # R7
        elif len(mine) == 1:
            out.append(Verdict(day, stage, "waiting", "retry_wait", race_id=rid))
        else:
            out.append(Verdict(day, stage, "waiting", "retry_exhausted", race_id=rid))  # R8
    return out


# --------------------------------------------------------------------------- official_results


def official_results(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> list[Verdict]:
    day, stage = ev.day, "official_results"
    if v := common(stage, day, ctx):
        return [v]
    out: list[Verdict] = []
    need_fetch = False
    lp = last_post(ev)
    late = lp is not None and ctx.now >= lp + LATE_AFTER_LAST_POST
    for rid in sorted(ev.races):
        post = ev.races[rid]
        due = (post + 10 * MIN) if post is not None else at(day, 23, 59)
        if ctx.now < due:
            out.append(Verdict(day, stage, "waiting", "not_yet", race_id=rid))  # O1
            continue
        if rid in ev.corners_ok:
            out.append(Verdict(day, stage, "applied", race_id=rid))  # O2
            continue
        if rid in ev.results_rows:
            src = ev.results_source.get(rid)
            if src == "jrdb":
                out.append(Verdict(day, stage, "blocked", "results_without_corners_jrdb",
                                   race_id=rid, notify=True, todo="178 段 3a の修復を判断"))
            elif src == "netkeiba":
                key = f"{day.isoformat()}/{rid}"
                sent = [e for e in ctx.enqueued.get(key, [])
                        if e.get("origin") == "corner_backfill"]
                waited = bool(sent) and ctx.now >= _parse(sent[0]["at"]) + BACKFILL_WAIT
                if ctx.policy.netkeiba_enabled and not waited:
                    act = None
                    if not sent and ctx.now >= at(day, 9, plus_days=1):
                        act = Action(stage, day, "enqueue", race_id=rid,
                                     origin="corner_backfill")
                    out.append(Verdict(day, stage, "waiting", "netkeiba_corner_backfill",
                                       race_id=rid, action=act))  # O4
                else:
                    out.append(Verdict(day, stage, "blocked",
                                       "results_without_corners_netkeiba", race_id=rid,
                                       notify=True, todo="178 段 3a の修復を判断"))  # O5
            elif src == "jra_official":
                out.append(Verdict(day, stage, "blocked", "results_without_corners_official",
                                   race_id=rid, notify=True, todo="公式ページの通過順を確かめる"))
            else:
                out.append(Verdict(day, stage, "blocked", "results_no_provenance",
                                   race_id=rid, notify=True, todo="成績の来歴を確かめる"))
            continue
        need_fetch = True
        out.append(Verdict(day, stage, "waiting", "awaiting_results", race_id=rid,
                           notify=late))  # O6
    if need_fetch:
        if ev.jra_results_running:
            out.append(Verdict(day, stage, "waiting", "in_flight"))
        else:
            out.append(Verdict(day, stage, "waiting", "to_fetch",
                               action=_run(stage, day, "jra_ops.sh", "results",
                                           day.isoformat())))
    return out


# --------------------------------------------------------------------------- payouts


def payouts(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> Verdict:
    day, stage = ev.day, "payouts"
    if not ctx.policy.stage_on(stage):
        return Verdict(day, stage, "disabled", "switched_off")
    if cal.expected is None:
        return Verdict(day, stage, "unknown", cal.reason or "calendar_unconfirmed",
                       notify=ctx.now >= at(day, 21))  # P1
    expected = set(cal.expected)
    recheck_key = f"{day.isoformat()}/{stage}/recheck"
    fetch = ("jrdb_ops.sh", "fetch", day.isoformat(), "--kinds", "HJC")
    lp = last_post(ev)
    missing = expected - set(ev.results_rows)
    if missing:
        late = lp is not None and ctx.now >= lp + LATE_AFTER_LAST_POST
        return Verdict(day, stage, "waiting", "awaiting_all_results", notify=late,
                       races_done=len(expected) - len(missing),
                       races_expected=len(expected))  # P2
    if ev.has_status(("HJC",), "held"):
        return Verdict(day, stage, "blocked", "held_present", notify=True,
                       todo=f"jrdb_ops.sh show-held {day} → apply-held <新版> --replaces <現行>")
    cur = ev.current("HJC")
    if cur is not None and expected <= cur.applied_races():
        act = None
        if ctx.now < at(day, 12, plus_days=1) and _recheck_due(ctx, recheck_key):
            act = _run(stage, day, *fetch, recheck=True)
        return Verdict(day, stage, "applied", action=act, races_done=len(expected),
                       races_expected=len(expected))  # P4
    if cur is not None and not expected <= ev.file_races.get(cur.file_id, frozenset()):
        act = None
        if ctx.now < at(day, 12, plus_days=2) and _recheck_due(ctx, recheck_key):
            act = _run(stage, day, *fetch, recheck=True)
        return Verdict(day, stage, "blocked", "partial_version", action=act, notify=True,
                       todo="完全版の到着を待ち apply-held <新版> --replaces <部分版>")  # P5
    if v := common(stage, day, ctx):
        return v
    if not ev.versions("HJC"):
        return Verdict(day, stage, "waiting", "to_fetch", action=_run(stage, day, *fetch))  # P6
    return Verdict(day, stage, "waiting", "to_write",
                   action=_run(stage, day, "jrdb_ops.sh", "payouts", day.isoformat(),
                               "--profile", "current"))  # P7 / P8


# --------------------------------------------------------------------------- sokuho


def sokuho(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> Verdict:
    day, stage = ev.day, "sokuho"
    if not ctx.policy.stage_on(stage):
        return Verdict(day, stage, "disabled", "switched_off")
    if ev.versions("SED", edition="formal"):
        return Verdict(day, stage, "applied", "formal_present")  # S1
    if ctx.now >= formal_from(day) and not ev.versions("SED", edition="sokuho"):
        return Verdict(day, stage, "disabled", "formal_window")  # moot once the 正式版 is due
    if ev.versions("SED", edition="sokuho"):
        return Verdict(day, stage, "applied")  # S2
    if v := common(stage, day, ctx):
        return v
    expected = set(cal.expected) if cal.expected is not None else set(ev.races)
    if not expected or expected - set(ev.results_rows):
        return Verdict(day, stage, "waiting", "awaiting_all_results")  # S3
    return Verdict(day, stage, "waiting", "to_fetch",
                   action=_run(stage, day, "jrdb_ops.sh", "fetch", day.isoformat(),
                               "--kinds", "SED"))  # S4


# --------------------------------------------------------------------------- formal


def formal(ev: DayEvidence, cal: DayCalendar, ctx: Ctx) -> Verdict:
    day, stage = ev.day, "formal"
    if not ctx.policy.stage_on(stage):
        return Verdict(day, stage, "disabled", "switched_off")
    if ctx.now < formal_from(day):
        return Verdict(day, stage, "waiting", "not_yet")  # F1
    if ev.has_status(("SED", "SRB"), "held"):
        return Verdict(day, stage, "blocked", "held_present", notify=True,
                       todo=f"jrdb_ops.sh show-held {day} → apply-held")  # F2
    if cal.expected is None:
        return Verdict(day, stage, "unknown", cal.reason or "calendar_unconfirmed")
    expected = set(cal.expected)
    fetch = ("jrdb_ops.sh", "fetch", day.isoformat(), "--kinds", "SED", "SRB")
    recheck_key = f"{day.isoformat()}/{stage}/recheck"
    cur = ev.current("SED", edition="formal")
    if cur is not None and expected <= cur.applied_races():
        act = None
        if (
            cur.fetched_at is not None
            and ctx.now < cur.fetched_at + datetime.timedelta(days=7)
            and _recheck_due(ctx, recheck_key)
        ):
            act = _run(stage, day, *fetch, recheck=True)
        return Verdict(day, stage, "applied", action=act, races_done=len(expected),
                       races_expected=len(expected))  # F3
    if v := common(stage, day, ctx):
        return v
    versions = ev.versions("SED", edition="formal")
    if not versions:
        return Verdict(day, stage, "waiting", "to_fetch", action=_run(stage, day, *fetch))  # F4
    latest = versions[-1]
    pending = latest.races_with("pending")
    if (
        pending
        and latest.fetched_at is not None
        and ctx.now - latest.fetched_at > FORMAL_PENDING_LIMIT
    ):
        return Verdict(day, stage, "blocked", "awaiting_official_results", notify=True,
                       races_done=len(latest.applied_races()), races_expected=len(expected),
                       todo="公式の成績を確かめるか --allow-before-official-results を判断")  # F5
    return Verdict(day, stage, "waiting", "to_write",
                   action=_run(stage, day, "jrdb_ops.sh", "results", day.isoformat(),
                               "--profile", "current"))  # F6


# --------------------------------------------------------------------------- masters


def masters_file_day(thursday: datetime.date) -> datetime.date:
    return thursday + datetime.timedelta(days=2)


def masters(thursday: datetime.date, present: dict[str, bool], ctx: Ctx) -> Verdict:
    fd = masters_file_day(thursday)
    stage = "masters"
    if not ctx.policy.stage_on(stage):
        return Verdict(fd, stage, "disabled", "switched_off")
    if ctx.now < at(thursday, 16, 30):
        return Verdict(fd, stage, "waiting", "not_yet")  # M1
    if present.get("KZA") and present.get("CZA"):
        return Verdict(fd, stage, "applied")  # M2
    if v := common(stage, fd, ctx):
        if v.reason == "not_published" and ctx.now >= at(fd, 12):
            v.notify = True
        return v
    return Verdict(fd, stage, "waiting", "to_fetch",
                   action=_run(stage, fd, "jrdb_ops.sh", "fetch", fd.isoformat(),
                               "--kinds", "KZA", "CZA"))  # M3


# --------------------------------------------------------------------------- attempts


def classify(result) -> str:
    """An ActionResult → the attempt outcome the throttle and the refusal rule read."""

    reasons = set(result.reason_codes)
    if result.refused:
        return "none"
    if result.exit_code == 2 or reasons & {"refused_auth", "refused_rate"}:
        return "refused"
    if result.exit_code == 3 or "busy" in reasons:
        return "waiting"
    if reasons and reasons <= {"not_published"}:
        return "waiting"
    if result.timed_out or result.exit_code not in (0,):
        return "failed"
    if reasons & {"error"}:
        return "failed"
    return "progress"


def record_attempt(ctx: Ctx, action: Action, result) -> dict:
    outcome = classify(result)
    prev = ctx.attempts.get(action.attempt_key) or {}
    failures = int(prev.get("consecutive_failures", 0))
    failures = failures + 1 if outcome == "failed" else 0 if outcome == "progress" else failures
    reason = None
    if result.reason_codes:
        reason = sorted(set(result.reason_codes))[0] if len(set(result.reason_codes)) == 1 else (
            "not_published" if set(result.reason_codes) <= {"not_published"} else "mixed"
        )
    if result.exit_code == 3:
        reason = "busy"
    entry = {
        "last_at": ctx.now.isoformat(),
        "exit_code": result.exit_code,
        "reason_code": reason,
        "outcome": outcome,
        "consecutive_failures": failures,
        "config_fingerprint": ctx.fingerprint if outcome == "refused" else None,
        "argv": list(action.argv),
    }
    if outcome != "none":
        ctx.attempts[action.attempt_key] = entry
    return entry


__all__ = [
    "Action",
    "Ctx",
    "PRIORITY",
    "Verdict",
    "at",
    "classify",
    "common",
    "failing_verdicts",
    "repeated_too_soon",
    "entries",
    "formal",
    "formal_from",
    "masters",
    "masters_file_day",
    "official_results",
    "payouts",
    "race_refresh",
    "record_attempt",
    "sokuho",
]
