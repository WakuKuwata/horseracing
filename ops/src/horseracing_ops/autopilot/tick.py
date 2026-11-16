"""One tick: judge once, run what is due within the budget, record, notify, exit (research D1).

Order: lock → policy → state → days → calendar (live) → evidence (READ ONLY) → verdicts →
actions by priority within the budget → outage → notifications → tick record → state.

Record mode (``autopilot_mode: record`` or ``--record``) sends no request and writes nothing to
the DB: the executor refuses every command, ``enqueue_race`` is never called, the calendar is
read from the cache only, and every verdict that would act is logged as ``unknown(record_mode)``
with what it would have done."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from . import JRDB_ARTIFACTS, JST, STATE_DIR
from . import calendar as cal
from . import evidence as E
from . import notify as N
from . import stages as S
from .actions import RecordExecutor, enqueue_refresh
from .policy import AutopilotPolicy, PolicyUnreadable, config_fingerprint, load_policy
from .state import StateFile, TickLog, prune, tick_lock

BUDGET_S = 9 * 60
RESERVE_S = 30
LOOKBACK_DAYS = 14
DB_FAILURES_TO_NOTIFY = 3
INDEX_STALE = datetime.timedelta(hours=12)
OUTAGE_GAP = datetime.timedelta(minutes=25)


@dataclass
class TickResult:
    tick_id: str
    exit_code: int
    record: dict
    verdicts: list = field(default_factory=list)


@dataclass
class TickDeps:
    database_url: str
    state_dir: Path = STATE_DIR
    artifacts: Path = JRDB_ARTIFACTS
    policy_loader: Callable[[], AutopilotPolicy] = load_policy
    fingerprint: Callable[[], list] = config_fingerprint
    executor: object | None = None  # SubprocessExecutor / FixtureExecutor; None → record
    sender: Callable[[dict], None] = N.osascript_sender
    clock: Callable[[], datetime.datetime] = lambda: datetime.datetime.now(datetime.UTC)
    budget_s: float = BUDGET_S
    write_state: bool = True  # False (status): no lock, no state, no tick record, no notice


def readonly_engine(url: str):
    return create_engine(url, connect_args={"options": "-c default_transaction_read_only=on"})


def target_days(today: datetime.date, cache: dict, known: set[datetime.date]) -> list:
    start = today - datetime.timedelta(days=LOOKBACK_DAYS)
    days = {d for d in known if start <= d <= today + datetime.timedelta(days=2)}
    for i in range(3):  # today .. today+2: candidate days even without a signal yet
        d = today + datetime.timedelta(days=i)
        if cal.is_candidate(d, cache):
            days.add(d)
    return sorted(days)


def thursdays(today: datetime.date) -> list[datetime.date]:
    this = today - datetime.timedelta(days=(today.weekday() - 3) % 7)
    return [this - datetime.timedelta(days=7), this]


def judge_all(session, days, *, today, ctx: S.Ctx, cache: dict, artifacts: Path):
    verdicts: list[S.Verdict] = []
    day_views: dict[str, dict] = {}
    evidences: dict = {}
    for d in days:
        ev = E.read_day(session, d, artifacts=artifacts)
        kyi = ev.current("KYI")
        dc = cal.judge(
            d,
            today=today,
            cache=cache,
            db_races=set(ev.races),
            has_jrdb_files=bool(ev.files.get("KYI") or ev.files.get("BAC")),
            kyi_races=set(kyi.race_status) if kyi else None,
        )
        day_views[d.isoformat()] = {
            "kind": dc.kind,
            "expected": len(dc.expected) if dc.expected is not None else None,
            "expected_source": dc.source,
            "reason": dc.reason,
        }
        if dc.kind == "closed":
            continue
        if dc.source == "calendar" and dc.expected is not None:
            # races the official page shows cancelled are not walked by any stage
            ev.races = {r: p for r, p in ev.races.items() if r in dc.expected}
        evidences[d] = ev
        if dc.kind == "unknown":
            # a candidate day without any signal: only the entries stage looks for the files
            if d >= today:
                verdicts.append(S.entries(ev, dc, ctx))
            continue
        if d >= today:  # a past day's entries are never re-run automatically
            verdicts.append(S.entries(ev, dc, ctx))
        if d == today:
            verdicts.extend(S.race_refresh(ev, dc, ctx))
        if d <= today:
            verdicts.extend(S.official_results(ev, dc, ctx))
            verdicts.append(S.payouts(ev, dc, ctx))
            verdicts.append(S.sokuho(ev, dc, ctx))
            verdicts.append(S.formal(ev, dc, ctx))
    for th in thursdays(today):
        present = E.masters_present(session, S.masters_file_day(th))
        verdicts.append(S.masters(th, present, ctx))
    return verdicts, day_views, evidences


def detect_outage(state: dict, now: datetime.datetime, evidences: dict) -> dict | None:
    last = state.get("last_tick_at")
    if not last:
        return None
    prev = datetime.datetime.fromisoformat(last)
    if now - prev <= OUTAGE_GAP:
        return None
    for d, ev in sorted(evidences.items()):
        posts = sorted(p for p in ev.races.values() if p is not None)
        if not posts:
            continue
        window = (posts[0] - S.REFRESH_BEFORE, posts[-1])
        if prev < window[1] and now > window[0]:
            missed = [
                rid
                for rid, post in sorted(ev.races.items())
                if post is not None
                and prev < post - S.REFRESH_STOP
                and now > post - S.REFRESH_BEFORE
                and not any(S._refresh_ok(j, post - S.REFRESH_BEFORE)
                            for j in ev.refresh_jobs.get(rid, []))
            ]
            return {
                "from": prev.astimezone(JST).isoformat(),
                "to": now.astimezone(JST).isoformat(),
                "race_day": d.isoformat(),
                "races_missed": missed,
            }
    return None


def run_tick(deps: TickDeps, *, record: bool = False) -> TickResult:
    t0 = time.monotonic()
    now = deps.clock()
    tick_id = now.astimezone(JST).strftime("%Y%m%dT%H%M%S")
    if not deps.write_state:  # status: reads only, so it never waits for a running tick
        return _run_locked(deps, now=now, tick_id=tick_id, record=True, t0=t0)
    with tick_lock(deps.state_dir / "tick.lock") as got:
        if not got:
            return TickResult(tick_id, 0, {"tick_id": tick_id, "skipped": "tick_running"})
        return _run_locked(deps, now=now, tick_id=tick_id, record=record, t0=t0)


def _run_locked(deps: TickDeps, *, now, tick_id: str, record: bool, t0: float) -> TickResult:
    log = TickLog(deps.state_dir)
    sf_state = StateFile(deps.state_dir / "state.json")
    try:
        policy = deps.policy_loader()
    except PolicyUnreadable as exc:
        rec = {"tick_id": tick_id, "error": f"policy_unreadable: {exc}"}
        log.append(rec, now)
        return TickResult(tick_id, 2, rec)
    record_mode = record or policy.mode == "record" or deps.executor is None
    executor = RecordExecutor() if record_mode else deps.executor
    today = now.astimezone(JST).date()
    state = prune(sf_state.load(), today)
    cache = state["calendar"]
    fingerprint = deps.fingerprint()
    ctx = S.Ctx(now=now, policy=policy, attempts=state["attempts"], enqueued=state["enqueued"],
                fingerprint=fingerprint)
    rec: dict = {"tick_id": tick_id, "mode": "record" if record_mode else "live",
                 "enabled": policy.active, "days": {}, "verdicts": [], "actions": [],
                 "notifications": []}
    ro = readonly_engine(deps.database_url)
    try:
        with ro.connect() as probe:
            probe.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 — C1: the DB is down → nothing is judged
        rec["error"] = f"source_down: {type(exc).__name__}"
        ro.dispose()
        if deps.write_state:
            n = int(state.get("db_failures", 0)) + 1
            state["db_failures"] = n
            if n == DB_FAILURES_TO_NOTIFY:  # once per outage (reset on the next success)
                msg = {"key": f"{today}/db/source_down", "kind": "stop",
                       "body": f"{today:%m/%d} DB に接続できない({n} 回連続)"
                               "— Docker・スタックを確かめる"}
                N.send_all([msg], deps.sender)
                rec["notifications"] = [{"key": msg["key"], "kind": "stop"}]
            log.append(rec, now)
            sf_state.save(state)
        return TickResult(tick_id, 2, rec)
    state["db_failures"] = 0
    try:
        ro_sf = sessionmaker(bind=ro, expire_on_commit=False)
        with ro_sf() as s:
            known = E.race_days(s, today - datetime.timedelta(days=LOOKBACK_DAYS),
                                today + datetime.timedelta(days=2))
            known |= E.jrdb_days(s, today - datetime.timedelta(days=LOOKBACK_DAYS),
                                 today + datetime.timedelta(days=2))
        days = target_days(today, cache, known)
        # calendar (live only, and only while some stage is on)
        if not record_mode and policy.active and any(policy.stages.values()):
            idx = cache.get(cal.INDEX_KEY) or {}
            stale = (not idx.get("fetched_at")
                     or now - datetime.datetime.fromisoformat(idx["fetched_at"]) >= INDEX_STALE)
            probe_day = today + datetime.timedelta(days=1)
            if stale and probe_day not in days:
                days = sorted({*days, probe_day})  # one calendar call refreshes the index span
            for d in days:
                forced = stale and d == probe_day
                if d < today or not (forced or cal.needs_fetch(d, now=now, cache=cache)):
                    continue
                budget = deps.budget_s - (time.monotonic() - t0) - RESERVE_S
                if budget < 60:
                    break
                res = executor.run(("jra_ops.sh", "calendar", d.isoformat()), budget_s=budget)
                rec["actions"].append({"stage": "calendar", "date": d.isoformat(),
                                       **res.log_view()})
                answer = (res.payload or {}).get("calendar")
                if answer is not None:
                    cal.record(cache, d, answer, now=now)
                    stale = False
            days = target_days(today, cache, known)
        with ro_sf() as s:
            s.execute(text("SET TRANSACTION READ ONLY"))
            verdicts, day_views, evidences = judge_all(
                s, days, today=today, ctx=ctx, cache=cache, artifacts=deps.artifacts
            )
            s.rollback()
        rec["days"] = day_views
        # actions
        todo = sorted((v for v in verdicts if v.action is not None),
                      key=lambda v: (v.action.priority, v.day, v.race_id or ""))
        write_sf = None
        for v in todo:
            a = v.action
            if record_mode:
                v.state, v.reason = "unknown", "record_mode"
                continue
            remaining = deps.budget_s - (time.monotonic() - t0) - RESERVE_S
            if a.kind == "enqueue":
                if write_sf is None:
                    from horseracing_db.session import create_db_engine

                    write_sf = sessionmaker(bind=create_db_engine(deps.database_url),
                                            expire_on_commit=False)
                try:
                    job_id, reused = enqueue_refresh(write_sf, a.race_id, origin=a.origin,
                                                     trace_id=f"autopilot:{tick_id}")
                except Exception as exc:  # noqa: BLE001 — lock timeout etc.: next tick retries
                    rec["actions"].append({"stage": a.stage, "date": a.day.isoformat(),
                                           "enqueue": a.origin, "race_id": a.race_id,
                                           "error": type(exc).__name__})
                    continue
                key = f"{a.day.isoformat()}/{a.race_id}"
                ctx.enqueued.setdefault(key, []).append(
                    {"job_id": job_id, "reused": reused, "at": now.isoformat(),
                     "origin": a.origin}
                )
                rec["actions"].append({"stage": a.stage, "date": a.day.isoformat(),
                                       "enqueue": a.origin, "race_id": a.race_id,
                                       "job_id": job_id, "reused": reused})
                continue
            if remaining < 60:
                rec["actions"].append({"stage": a.stage, "date": a.day.isoformat(),
                                       "skipped": "budget"})
                continue
            if not a.recheck and S.repeated_too_soon(ctx, a):
                v.state, v.reason, v.action = "waiting", "throttled", None
                continue
            res = executor.run(a.argv, budget_s=remaining)
            attempt = S.record_attempt(ctx, a, res)
            rec["actions"].append({"stage": a.stage, "date": a.day.isoformat(),
                                   **res.log_view(), "outcome": attempt["outcome"]})
        outage = detect_outage(state, now, evidences)
        verdicts.extend(S.failing_verdicts(ctx))  # kept while the failures last (codex #10)
        messages = N.plan(verdicts, state["notified"], now) if deps.write_state else []
        if outage is not None:
            state["outages"].append(outage)
            messages.append(N.resume_message(outage))
        if deps.write_state:
            N.send_all(messages, deps.sender)
        rec["notifications"] = [{"key": m["key"], "kind": m["kind"]} for m in messages]
        rec["verdicts"] = [v.view() for v in verdicts]
        rec["duration_s"] = round(time.monotonic() - t0, 2)
        if deps.write_state:
            log.append(rec, now)
            state["last_tick_at"] = now.isoformat()
            sf_state.save(state)
        return TickResult(tick_id, 0, rec, verdicts)
    finally:
        ro.dispose()


__all__ = ["TickDeps", "TickResult", "detect_outage", "judge_all", "readonly_engine",
           "run_tick", "target_days", "thursdays"]
