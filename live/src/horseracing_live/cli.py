"""Operator CLI for live serving (Feature 019). live-serve / list-pending / refresh (050)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from collections import Counter

from horseracing_betting.kelly_types import KellyConfig
from horseracing_db.models import Race
from horseracing_db.session import create_db_engine
from horseracing_probability.chaos_artifact import ChaosArtifactError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .chaos_capture import (
    ChaosCaptureReport,
    NetkeibaOddsFetcher,
    capture_chaos,
    load_current_chaos_artifact,
)
from .orchestrate import collect_prospective, list_pending, live_serve, refresh_range


def _displayed_ensemble_version() -> str:
    """The displayed 期待回収率 version (eval registry) — default artifact dir name (2026-11-10)."""
    from horseracing_eval.attention_rules import DISPLAYED_MARKET_EV_MODEL_VERSION

    return DISPLAYED_MARKET_EV_MODEL_VERSION


def _default_scrape_fn(session: Session, race_id):
    """Fresh pre-race odds capture for the prospective collection. Returns the CAPTURE completion
    timestamp (now) on success, or None to SKIP (never fall back to stale/closing odds). Uses the
    008 polite netkeiba win-odds scrape; if it fails or is blocked, the race is skipped (the
    instrument only fills with genuinely captured pre-race odds — the operational dependency)."""
    from horseracing_scrape.fetch import PoliteFetcher
    from horseracing_scrape.pipeline import scrape_odds
    from horseracing_scrape.urls import win_odds_url

    try:
        with PoliteFetcher() as fetcher:
            summary = scrape_odds(session, urls=[win_odds_url(race_id)], fetcher=fetcher)
        if getattr(summary, "error_count", 0):
            return None
        return datetime.datetime.now(datetime.UTC)
    except Exception:  # noqa: BLE001 — scrape unavailable ⇒ skip, do not use stale odds
        return None


def _validate_and_calib(args) -> tuple[str, str | None] | None:
    """Feature 076: shared calib-arg validation for the live commands. Returns (mode, path) or None
    on a validation error (caller prints + returns 2)."""
    from horseracing_betting.cli import _validate_calib_args

    try:
        return _validate_calib_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return None


def _cmd_collect_prospective(session: Session, args) -> int:
    """Feature 065: record prospective win bets on freshly-captured pre-race odds for pending races
    on a date (thin bundle over collect_prospective; scrape/settle stay separate commands)."""
    from horseracing_probability.calib_activation import ActivationError
    from horseracing_probability.calib_manifest import ManifestError

    mp = _validate_and_calib(args)
    if mp is None:
        return 2
    mode, path = mp
    ids = list_pending(session, date=args.date)
    try:
        from horseracing_betting.cli import _resolve_win_odds_cap

        rep = collect_prospective(
            session,
            race_ids=ids,
            scrape_fn=_default_scrape_fn,
            win_odds_cap=_resolve_win_odds_cap(args),  # T029: 本番既定に追随(shadow は本番の影)
            calib_manifest=path,
            calib_mode=mode,
        )
    except (ActivationError, ManifestError) as exc:  # Feature 076: fail-closed before the loop
        print(f"ERROR: manifest activation failed: {type(exc).__name__}: {exc}")
        return 1
    print(
        f"collect-prospective {args.date}  pending={rep.n_races} generated={rep.generated} "
        f"weak_pretime={rep.weak_pretime}"
    )
    print(
        f"  skip: not_pending={rep.skip_not_pending} no_odds={rep.skip_no_odds} "
        f"no_run={rep.skip_no_run} exists={rep.skip_exists} post_time={rep.skip_post_time} "
        f"errors={rep.errors}"
    )
    return 0


def _parse_date(s: str) -> datetime.date:
    return datetime.date.fromisoformat(s)


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


_ELIGIBLE_SKIP_REASONS = frozenset(
    {
        "already_captured",
        "outside_primary_horizon",
        "result_settled",
        "post_time_unknown",
        "post_time_elapsed",
        "min_seconds_to_post",
        "concurrent_capture",
        "no_started_horses",
        "field_too_small",
    }
)


def _capture_json(report: ChaosCaptureReport, *, elapsed_s: float) -> str:
    return json.dumps(
        {
            "race_id": report.race_id,
            "outcome": report.status,
            "reason": report.reason,
            "capture_strength": report.capture_strength,
            "confirmation_eligible": report.confirmation_eligible,
            "seconds_to_post": report.seconds_to_post,
            "chaos_snapshot_id": (
                None if report.chaos_snapshot_id is None else str(report.chaos_snapshot_id)
            ),
            "elapsed_s": elapsed_s,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _daily_horizon_refused(
    session: Session,
    target_date: datetime.date,
    *,
    command_started_at: datetime.datetime,
) -> bool:
    """Judge the date once, using its latest known post time and the current horizon."""

    latest_post_time = session.scalar(
        select(func.max(Race.post_time)).where(Race.race_date == target_date)
    )
    if latest_post_time is None:
        return False
    try:
        artifact = load_current_chaos_artifact(target_date)
    except ChaosArtifactError:
        # Preserve capture's fail-closed, per-race artifact_unavailable result.
        return False
    upper_s = int(artifact.preregistration["primary_horizon"]["maximum_seconds_to_post"])
    return (latest_post_time - command_started_at).total_seconds() > upper_s


def _cmd_live_serve(session: Session, args) -> int:
    from horseracing_probability.calib_activation import ActivationError
    from horseracing_probability.calib_manifest import ManifestError

    mp = _validate_and_calib(args)
    if mp is None:
        return 2
    mode, path = mp
    cfg = KellyConfig(bankroll=args.bankroll, allocation=args.allocation)
    try:
        rep = live_serve(
            session,
            race_id=args.race_id,
            model_version=args.model_version,
            recommend=not args.no_recommend,
            cfg=cfg,
            threshold=args.threshold,
            top_k=args.top_k,
            calib_manifest=path,
            calib_mode=mode,
        )
    except (ActivationError, ManifestError) as exc:  # Feature 076: fail-closed
        print(f"ERROR: manifest activation failed: {type(exc).__name__}: {exc}")
        return 1
    if rep.rejected:
        print(f"REJECTED race={rep.race_id}: {rep.reason}")
        for k, (ok, reason) in rep.guards.items():
            print(f"  guard {k:<16} {'ok' if ok else 'FAIL'}  {reason}")
        return 1
    print(f"LIVE race={rep.race_id} ({rep.race_date})  prediction_run={rep.prediction_run_id}")
    print(f"  horses={rep.n_horses}  recommendations={rep.n_recommendations} (Kelly, SHADOW)")
    if rep.recommend_skipped_reason:
        print(f"  recommendations skipped: {rep.recommend_skipped_reason}")
    print(f"  odds_as_of={rep.odds_as_of}  computed_at={rep.computed_at}")
    print("  ※ live Kelly は shadow（記録のみ・実資金執行なし）。cutoff=race_date（004 継承）")
    return 0


def _cmd_list_pending(session: Session, args) -> int:
    ids = list_pending(session, date=args.date)
    print(f"result-pending races on {args.date}: {len(ids)}")
    for rid in ids:
        print(f"  {rid}")
    return 0


def _cmd_capture_chaos(session: Session, args) -> int:
    """Feature 084: freeze fresh market observations with per-race isolation."""
    from .chaos_politeness import deadline_for, make_capture_fetcher

    command_started_at = _now()
    if args.min_seconds_to_post < 0:
        print("ERROR: --min-seconds-to-post must be non-negative")
        return 2

    capture_trigger = getattr(args, "trigger", None) or (
        "explicit_command" if args.race_id is not None else "daily_operational"
    )
    deadline_s = getattr(args, "capture_deadline_seconds", None)
    if deadline_s is None:
        deadline_s = deadline_for(capture_trigger)
    if not math.isfinite(deadline_s) or deadline_s <= 0:
        print("ERROR: --capture-deadline-seconds must be positive")
        return 2

    if (
        args.date is not None
        and not getattr(args, "allow_outside_horizon", False)
        and _daily_horizon_refused(
            session,
            args.date,
            command_started_at=command_started_at,
        )
    ):
        print(
            "ERROR: latest post_time is beyond the primary horizon; "
            "use --allow-outside-horizon to run intentionally"
        )
        return 2

    race_ids = [args.race_id] if args.race_id is not None else list_pending(session, date=args.date)
    raw_fetcher = make_capture_fetcher(database_url=getattr(args, "database_url", None))
    fetcher = NetkeibaOddsFetcher(raw_fetcher)
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    strength_counts: Counter[str] = Counter()
    skipped_eligible = 0
    skipped_unfetchable = 0
    json_report: ChaosCaptureReport | None = None
    json_elapsed_s = 0.0

    try:
        for race_id in race_ids:
            started = time.monotonic()
            deadline = started + float(deadline_s)
            set_deadline = getattr(raw_fetcher, "set_deadline", None)
            if set_deadline is not None:
                set_deadline(deadline)
            try:
                report = capture_chaos(
                    session,
                    race_id=race_id,
                    fetcher=fetcher,
                    artifact=None,
                    capture_trigger=capture_trigger,
                    capture_policy_version="capture_policy_v1",
                    deadline=deadline,
                    min_seconds_to_post=args.min_seconds_to_post,
                )
                if report.changed:
                    session.commit()
                else:
                    session.rollback()
            except Exception as exc:  # noqa: BLE001 — one bad race must not abort the date
                session.rollback()
                report = ChaosCaptureReport(
                    race_id,
                    "failed",
                    f"error:{type(exc).__name__}",
                )

            elapsed_s = time.monotonic() - started
            status_counts[report.status] += 1
            if report.captured:
                strength_counts[str(report.capture_strength)] += 1
            else:
                reason_counts[report.reason] += 1
            if report.status == "skipped":
                if report.reason in _ELIGIBLE_SKIP_REASONS:
                    skipped_eligible += 1
                else:
                    skipped_unfetchable += 1
            if args.race_id is not None:
                json_report = report
                json_elapsed_s = elapsed_s
    finally:
        close = getattr(raw_fetcher, "close", None)
        if close is not None:
            close()

    if getattr(args, "json", False):
        assert json_report is not None
        print(_capture_json(json_report, elapsed_s=json_elapsed_s))
        return 0

    print(
        f"capture-chaos races={len(race_ids)} captured={status_counts['captured']} "
        f"skipped_eligible={skipped_eligible} "
        f"skipped_unfetchable={skipped_unfetchable} "
        f"rejected={status_counts['rejected']} failed={status_counts['failed']}"
    )
    rejected_text = (
        " ".join(f"{reason}={count}" for reason, count in sorted(reason_counts.items())) or "none"
    )
    strength_text = " ".join(
        f"{strength}={strength_counts[strength]}"
        for strength in ("confirmatory", "weak", "unknown")
    )
    print(f"  rejected by reason: {rejected_text}")
    print(f"  capture_strength: {strength_text}")
    return 0


def _cmd_refresh(session: Session, args) -> int:
    """Feature 050: one-command product update — predict backfill THEN recommend backfill."""
    from horseracing_betting.cli import _validate_calib_args
    from horseracing_probability.calib_activation import ActivationError
    from horseracing_probability.calib_manifest import ManifestError

    try:
        mode, path = _validate_calib_args(
            args
        )  # Feature 076: abs path / mode↔manifest contradiction
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2
    try:
        rep = refresh_range(
            session,
            date_from=args.from_,
            date_to=args.to,
            force=args.force,
            calib_manifest=path,
            calib_mode=mode,
            use_materialized=args.use_materialized,
            materialized_path=args.materialized_path if args.use_materialized else None,
        )
    except (ActivationError, ManifestError) as exc:  # Feature 076: preflight fail-closed (T018)
        print(f"ERROR: manifest activation failed: {type(exc).__name__}: {exc}")
        return 1
    print(f"refresh {rep.date_from}..{rep.date_to}")
    if rep.predict is not None:
        p = rep.predict
        print(
            f"  predict:   generated={p['generated']} skip_exists={p['skip_exists']} "
            f"skip_no_started={p['skip_no_started']} error_days={p['error_days']}"
        )
    else:
        print(f"  predict:   FAILED — {rep.predict_error}")
    if rep.recommend is not None:
        r = rep.recommend
        print(
            f"  recommend: races={r['races']} generated={r['generated']} "
            f"topped_up={r['topped_up']} skip_exists={r['skip_exists']} "
            f"skip_no_run={r['skip_no_run']} skip_no_odds={r['skip_no_odds']} "
            f"error={r['error']}"
        )
    else:
        print(f"  recommend: FAILED — {rep.recommend_error}")
    for e in (rep.predict or {}).get("errors", []):
        print(f"  predict error {e['day']}: {e['error']}")
    return 0 if rep.ok else 1


def _cmd_near_post_capture(args) -> int:
    """Feature 174: one manually started race day of near-post decision records."""
    from pathlib import Path

    from . import near_post as np_
    from .chaos_politeness import make_capture_fetcher

    repo = Path(__file__).resolve().parents[3]
    policy_path = Path(args.policy) if args.policy else np_.DEFAULT_POLICY_PATH
    out_path = Path(args.out) if args.out else None
    if out_path is not None and out_path.exists():
        print(f"ERROR: --out {out_path} exists (append-only)")
        return 2
    now = np_._now()
    try:
        policy = np_.load_capture_policy(policy_path)
        np_.assert_day_allowed(policy, args.date, today=now.astimezone(np_.JST).date())
    except np_.NearPostRefused as exc:
        print(f"REFUSED: {exc}")
        return 2
    quote_source = policy.get(np_.POLICY_SOURCE_KEY, np_.SOURCE)  # 178 T064a
    fresh, detail = (
        (True, "official") if quote_source == np_.SOURCE_OFFICIAL else np_.robots_fresh(now)
    )
    if not fresh and not args.dry_run:
        print(f"REFUSED: robots: {detail}")
        return 2
    ensemble_dir = (
        Path(args.ensemble_dir) if args.ensemble_dir else repo / "artifacts/market_ev" / _displayed_ensemble_version()
    )
    single_dir = (
        Path(args.single_dir) if args.single_dir else repo / "artifacts/market_ev/mev-binary-v2"
    )
    engine = create_db_engine(args.database_url)
    with Session(engine) as session:
        races = np_.day_races(session, args.date)
        if not races:
            print(f"REFUSED: no races with post_time on {args.date} (ingest the entries first)")
            return 2
        schedule = np_.schedule_day(races)
        print(
            f"near-post-capture date={args.date} races={len(schedule)} dry_run={args.dry_run} "
            f"first_target={schedule[0].target_at.isoformat()} robots={'fresh' if fresh else detail}",
            flush=True,
        )
        predictor = np_.ProductionPredictor(
            ensemble_dir=ensemble_dir, single_dir=single_dir, year=args.date.year
        )
        day_features = np_.build_day_features(session.connection(), args.date)
        session.rollback()
        print(
            f"features built rows={len(day_features.frame)} sha256={day_features.sha256[:12]}",
            flush=True,
        )
        saved = np_.save_day_features(day_features, args.features_dir or np_.DEFAULT_FEATURES_DIR)
        print(
            f"features parquet {'written ' + str(saved) if saved else 'not written (exists or failed)'}",
            flush=True,
        )
        fetcher = None
        if not args.dry_run:
            if quote_source == np_.SOURCE_OFFICIAL:
                # the official route's own startup checks; a refusal is final — never netkeiba
                from horseracing_scrape.jra.fetch import JraFetcher
                from horseracing_scrape.jra.policy import StartupRefused, validate_startup

                try:
                    ctx = validate_startup(policy_path=policy_path, database_url=args.database_url)
                except StartupRefused as exc:
                    print(f"REFUSED: official source: {exc.code}: {exc}")
                    return 2
                fetcher = JraFetcher(policy=ctx.policy)
            else:
                fetcher = make_capture_fetcher(
                    database_url=args.database_url, deadline_s=np_.DEADLINE_S
                )
        print(f"quote source: {quote_source}", flush=True)
        try:
            summary = np_.run_day(
                session,
                day=args.date,
                schedule=schedule,
                fetcher=fetcher,
                predictor=predictor,
                day_features=day_features,
                dry_run=args.dry_run,
                quote_source=quote_source,
            )
        finally:
            close = getattr(fetcher, "close", None)
            if close is not None:
                close()
    doc = summary.as_dict()
    doc["policy_approval"] = policy["approved"]
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in doc.items() if k != "races"}, ensure_ascii=False))
    return 3 if summary.stopped_early else 0


def _cmd_near_post_score(args) -> int:
    """175: score the decision quotes of [--from, --to] (read-only; writes one new JSON)."""
    import functools
    import uuid
    from pathlib import Path

    from horseracing_eval import decision_quote_scoring as dqs

    from . import near_post as np_
    from . import near_post_score as nps

    run_id = uuid.uuid4().hex[:12]
    computed_at = np_._now()
    repo = Path(__file__).resolve().parents[3]
    try:
        rule_sha = nps.assert_rule_frozen()
        if args.date_from > args.date_to:
            raise nps.ScoreRefused("--from must not be after --to")
        out_path = (
            Path(args.out)
            if args.out
            else nps.default_out_path(args.date_from, args.date_to, run_id)
        )
        if out_path.exists():
            raise nps.ScoreRefused(f"--out {out_path} exists (append-only)")
        cands, cands_sha = [], None
        if args.candidate:
            cands, cands_sha = nps.load_candidates(
                Path(args.candidates) if args.candidates else nps.DEFAULT_CANDIDATES_PATH,
                names=args.candidate,
                year=args.date_from.year,
            )
    except (nps.ScoreRefused, OSError, ValueError) as exc:
        print(f"REFUSED: {exc}")
        return 2
    features_dir = Path(args.features_dir) if args.features_dir else np_.DEFAULT_FEATURES_DIR
    ens_version = args.ensemble_version or _displayed_ensemble_version()
    ensemble_dir = (
        Path(args.ensemble_dir) if args.ensemble_dir else repo / "artifacts/market_ev" / ens_version
    )
    single_dir = (
        Path(args.single_dir) if args.single_dir else repo / "artifacts/market_ev/mev-binary-v2"
    )
    engine = create_db_engine(args.database_url)
    with Session(engine) as session:
        # 2026-11-10: only the quotes of ONE ensemble version are scored (never pooled)
        records = nps.load_quote_records(
            session, date_from=args.date_from, date_to=args.date_to, ensemble_version=ens_version
        )
        other_versions = nps.count_other_ensemble_quotes(
            session, date_from=args.date_from, date_to=args.date_to, ensemble_version=ens_version
        )
        print(
            f"near-post-score from={args.date_from} to={args.date_to} ensemble={ens_version} "
            f"rows={len(records)} other_ensemble_rows={other_versions} "
            f"candidates={[c.name for c in cands]}",
            flush=True,
        )
        candidate_races: dict = {}
        replay_stats = None
        if cands:

            @functools.cache
            def predictor_for(year: int):
                return np_.ProductionPredictor(
                    ensemble_dir=ensemble_dir, single_dir=single_dir, year=year,
                    ensemble_version=ens_version,
                )

            @functools.cache
            def ensemble_for(name: str, year: int):
                cand = next(c for c in cands if c.name == name)
                return nps.CandidateEnsemble(cand, year=year)

            def rebuild(day):
                df = np_.build_day_features(session.connection(), day)
                session.rollback()
                return df

            candidate_races, replay_stats = nps.candidate_races(
                records,
                cands,
                predictor_for=predictor_for,
                features_dir=features_dir,
                rebuild=rebuild,
                ensemble_for=ensemble_for,
            )
        session.rollback()
    report = dqs.build_report(
        records,
        candidates={
            c.name: {
                "registered_on": c.registered_on.isoformat(),
                "mark_rule": {"threshold": c.threshold},
            }
            for c in cands
        },
        candidate_races=candidate_races,
        tz=np_.JST,
    )
    for p in report["paired"]:
        cand = next(c for c in cands if c.name == p["name"])
        p["kind"] = cand.kind
        p["artifact_sha256"] = cand.artifact_sha256
    doc = nps.assemble(
        report,
        date_from=args.date_from,
        date_to=args.date_to,
        n_rows=len(records),
        rule_sha=rule_sha,
        candidates_sha=cands_sha,
        run_id=run_id,
        computed_at=computed_at,
        replay_stats=replay_stats,
    )
    doc["ensemble_version"] = ens_version
    doc["quotes_other_ensemble_version"] = other_versions
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8"
    )
    for line in nps.summary_lines(doc):
        print(line)
    print(f"written {out_path}")
    return 0


def _cmd_source_probe(args) -> int:
    """178 US0 (T022): the three probes. ``official-odds`` builds the 176 fetcher through the
    startup checks (shared slot), reads nothing but post times from the DB and writes nothing."""
    import json as _json
    from pathlib import Path

    from horseracing_live import source_probe as sp

    day = args.date
    out = Path(args.out) if args.out else sp.DEFAULT_PROBE_DIR / f"{day.isoformat()}.jsonl"
    engine = create_db_engine(args.database_url)
    if args.mode == "arrivals":
        from horseracing_scrape.jrdb.fetch import (
            JrdbFetcher,
            credentials_from_env,
            interval_from_env,
        )

        fetcher = JrdbFetcher(
            credentials=credentials_from_env(), min_interval_s=max(interval_from_env(), 10.0)
        )
        until = (
            datetime.datetime.fromisoformat(args.until)
            if args.until
            else datetime.datetime.combine(day, datetime.time(20, 0), tzinfo=sp.JST)
        )
        recs = sp.run_arrivals(day, head=fetcher.head, out_path=out, until=until)
        print(_json.dumps({"mode": "arrivals", "records": len(recs), "out": str(out)}))
        return 0
    with Session(engine) as session:
        if args.mode == "dependencies":
            rec = sp.probe_dependencies(session, day)
            sp.append_record(out, rec)
            print(_json.dumps(rec, ensure_ascii=False, default=str))
            return 0
        cfg_path = (
            Path(args.config)
            if args.config
            else sp.DEFAULT_PROBE_DIR / f"{day.isoformat()}-config.json"
        )
        cfg = sp.build_config(session, day, modes=("official-odds",))
        sp.freeze_config(cfg, cfg_path)
        from horseracing_scrape.jra.fetch import JraFetcher
        from horseracing_scrape.jra.policy import StartupRefused, validate_startup

        try:
            ctx = validate_startup(
                policy_path=Path(args.policy) if args.policy else None,
                database_url=args.database_url,
            )
        except StartupRefused as exc:
            print(_json.dumps({"error": exc.code, "message": str(exc)}, ensure_ascii=False))
            return 2
        fetcher = JraFetcher(policy=ctx.policy)
        recs = sp.run_official_odds(session, cfg, fetcher=fetcher, out_path=out)
        print(_json.dumps(sp.summarize_official_odds(recs), ensure_ascii=False))
        return 0


def _cmd_source_trial(args) -> int:
    """178 US3.5 (T065): the isolation trial on a REPLICA. Refuses the production DATABASE_URL."""
    import json as _json
    import os
    from pathlib import Path

    from horseracing_live import source_trial as st
    from horseracing_scrape.jra.fetch import JraFetcher
    from horseracing_scrape.jra.policy import StartupRefused, validate_startup
    from horseracing_scrape.jrdb.rebuild import db_identity

    day = args.date
    files_dir = Path(args.files_dir)
    if not files_dir.is_absolute():
        print("ERROR: --files-dir must be absolute")
        return 2
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        a, b = create_db_engine(args.db_url), create_db_engine(env_url)
        try:
            same = db_identity(a) == db_identity(b)
        finally:
            a.dispose()
            b.dispose()
        if same:
            print("REFUSED: --db-url is the process DATABASE_URL (the trial needs a replica)")
            return 2
    out = Path(args.out) if args.out else st.DEFAULT_TRIAL_DIR / f"{day.isoformat()}.jsonl"
    cfg_path = (
        Path(args.config)
        if args.config
        else st.DEFAULT_TRIAL_DIR / f"{day.isoformat()}-config.json"
    )
    arrivals = st.arrivals_from_probe(Path(args.arrivals), day) if args.arrivals else None
    if arrivals is not None:
        arrivals = {**st.default_arrivals(day), **arrivals}
    delay = {args.delay_kind: st.parse_duration(args.by)} if args.delay_kind else None
    emergency_at = datetime.datetime.fromisoformat(args.emergency_at) if args.emergency_at else None
    policy_path = Path(args.policy) if args.policy else None
    try:
        ctx = validate_startup(policy_path=policy_path, database_url=args.db_url)
    except StartupRefused as exc:
        print(_json.dumps({"error": exc.code, "message": str(exc)}, ensure_ascii=False))
        return 2
    fetcher = JraFetcher(policy=ctx.policy)
    repo = Path(__file__).resolve().parents[3]
    from . import near_post as np_

    predictor = np_.ProductionPredictor(
        ensemble_dir=Path(args.ensemble_dir)
        if args.ensemble_dir
        else repo / "artifacts/market_ev" / _displayed_ensemble_version(),
        single_dir=Path(args.single_dir)
        if args.single_dir
        else repo / "artifacts/market_ev/mev-binary-v2",
        year=day.year,
    )
    block = st.block_outbound_except(st.ALLOWED_HOSTS) if not args.no_outbound_block else None
    import contextlib

    with block or contextlib.nullcontext():
        summary = st.run_trial(
            day,
            db_url=args.db_url,
            files_dir=files_dir,
            out_path=out,
            config_path=cfg_path,
            policy_path=policy_path or np_.DEFAULT_POLICY_PATH,
            jra_fetcher=fetcher,
            predictor=predictor,
            arrivals=arrivals,
            arrivals_basis="probe" if args.arrivals else "default",
            delay=delay,
            emergency_at=emergency_at,
            replay_mode="realtime",
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        )
    print(_json.dumps(summary.to_json(), ensure_ascii=False, default=str))
    return summary.exit_code


def main(argv: list[str] | None = None) -> int:
    from horseracing_db.source_guard180 import cli_gate

    refused = cli_gate("live", argv=argv)
    if refused is not None:
        return refused
    parser = argparse.ArgumentParser(prog="live")
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("live-serve", help="predict + recommend for an upcoming (pending) race")
    ls.add_argument("race_id")
    ls.add_argument("--model-version", default=None)
    ls.add_argument("--no-recommend", action="store_true")
    ls.add_argument("--bankroll", type=float, default=100.0)
    ls.add_argument("--allocation", choices=["exact", "heuristic"], default="exact")
    ls.add_argument("--threshold", type=float, default=1.0)
    ls.add_argument("--top-k", type=int, default=5)
    from horseracing_betting.cli import _add_calib_manifest_args

    _add_calib_manifest_args(ls)  # Feature 076: stage-λ (serving) + two-gamma (recommend)
    ls.add_argument("--database-url", default=None)

    lp = sub.add_parser("list-pending", help="list valid result-pending races on a date")
    lp.add_argument("--date", type=_parse_date, required=True)
    lp.add_argument("--database-url", default=None)

    rf = sub.add_parser(
        "refresh",
        help="one-command product update: predict backfill → recommend backfill "
        "over a date range (050)",
    )
    rf.add_argument("--from", dest="from_", type=_parse_date, required=True)
    rf.add_argument("--to", type=_parse_date, required=True)
    rf.add_argument(
        "--force",
        action="store_true",
        help="re-generate predictions (044 append-only); recommendations stay "
        "group-wise idempotent",
    )
    rf.add_argument(
        "--use-materialized",
        action="store_true",
        help="055: prediction stage reads as-of features from the 025 parquet "
        "(bit-parity, fail-closed; recommend stage builds no features)",
    )
    rf.add_argument("--materialized-path", default="../artifacts/features.parquet")
    from horseracing_betting.cli import _add_calib_manifest_args

    _add_calib_manifest_args(rf)  # Feature 076: --calib-manifest / --calib-mode (both stages)
    rf.add_argument("--database-url", default=None)

    cp = sub.add_parser(
        "collect-prospective",
        help="065: record prospective win bets on freshly-captured pre-race odds "
        "for pending races on a date (fills the shadow-log)",
    )
    cp.add_argument("--date", type=_parse_date, required=True)
    cp.add_argument(
        "--win-odds-cap",
        dest="win_odds_cap",
        type=float,
        default=None,
        help="064 T029: unspecified = production default (21.0)",
    )
    cp.add_argument(
        "--no-win-odds-cap",
        dest="no_win_odds_cap",
        action="store_true",
        help="T029: legacy uncapped policy — a CONTROL lane, no longer the shadow of "
        "production (codex: 波及させないなら明示 control として扱う)",
    )
    from horseracing_betting.cli import _add_calib_manifest_args as _acm

    _acm(cp)  # Feature 076: manifest two-gamma for prospective recommendations
    cp.add_argument("--database-url", default=None)

    cc = sub.add_parser(
        "capture-chaos",
        help="084: freeze fresh pre-race odds and the top-3 chaos readout",
    )
    target = cc.add_mutually_exclusive_group(required=True)
    target.add_argument("--race-id", default=None)
    target.add_argument("--date", type=_parse_date, default=None)
    cc.add_argument(
        "--min-seconds-to-post",
        type=int,
        default=0,
        help="skip a race when fewer than this many seconds remain (default: 0)",
    )
    cc.add_argument(
        "--trigger",
        choices=(
            "daily_operational",
            "predict_manual",
            "predict_auto",
            "explicit_command",
        ),
        default=None,
    )
    cc.add_argument("--json", action="store_true")
    cc.add_argument("--capture-deadline-seconds", type=float, default=None)
    cc.add_argument("--allow-outside-horizon", action="store_true")
    cc.add_argument("--database-url", default=None)

    npc = sub.add_parser(
        "near-post-capture",
        help="174: one race day — freeze the T−3 min quote + predictions per race (manual start)",
    )
    npc.add_argument("--date", type=_parse_date, required=True)
    npc.add_argument(
        "--dry-run", action="store_true", help="no fetch, no write: times and gates only"
    )
    npc.add_argument("--policy", default=None, help="config/source-operations.json (default)")
    npc.add_argument("--ensemble-dir", default=None)
    npc.add_argument("--single-dir", default=None)
    npc.add_argument("--out", default=None, help="summary JSON path (append-only: must not exist)")
    npc.add_argument(
        "--features-dir",
        default=None,
        help="175: where the morning feature rows are saved (default artifacts/near_post)",
    )
    npc.add_argument("--database-url", default=None)

    nps_p = sub.add_parser(
        "near-post-score",
        help="175: score the decision quotes of a date range (read-only; one new JSON per run)",
    )
    nps_p.add_argument("--from", dest="date_from", type=_parse_date, required=True)
    nps_p.add_argument("--to", dest="date_to", type=_parse_date, required=True)
    nps_p.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="registered candidate name (repeatable; none = incumbent only)",
    )
    nps_p.add_argument("--candidates", default=None, help="candidates.json (default: specs/175)")
    nps_p.add_argument(
        "--features-dir", default=None, help="morning parquet dir (default artifacts/near_post)"
    )
    nps_p.add_argument("--ensemble-dir", default=None)
    nps_p.add_argument(
        "--ensemble-version", default=None,
        help="score only the quotes captured with this ensemble (default: the displayed version)",
    )
    nps_p.add_argument("--single-dir", default=None)
    nps_p.add_argument("--out", default=None, help="report JSON path (append-only: must not exist)")
    nps_p.add_argument("--database-url", default=None)

    sp = sub.add_parser(
        "source-probe",
        help="178: 段 0 診断 — 公式 T−3 取得率 / netkeiba 依存の棚卸し / JRDB 到着時刻 (DB には書かない)",
    )
    sp.add_argument("--date", type=_parse_date, required=True)
    sp.add_argument("--mode", required=True, choices=["official-odds", "dependencies", "arrivals"])
    sp.add_argument(
        "--config",
        default=None,
        help="frozen probe config JSON (default artifacts/jrdb/probe/<date>-config.json)",
    )
    sp.add_argument(
        "--out",
        default=None,
        help="records JSONL (default artifacts/jrdb/probe/<date>.jsonl, append)",
    )
    sp.add_argument("--policy", default=None)
    sp.add_argument(
        "--until", default=None, help="arrivals: stop at this time (ISO, JST); default 20:00"
    )
    sp.add_argument("--database-url", default=None)

    tr = sub.add_parser(
        "source-trial",
        help="178 US3.5: 隔離複製で JRDB 到着再生+公式 T−3 捕捉の運用成立試験 (netkeiba 供給 0)",
    )
    tr.add_argument("--date", type=_parse_date, required=True)
    tr.add_argument(
        "--db-url", required=True, help="the REPLICA (the production DATABASE_URL is refused)"
    )
    tr.add_argument(
        "--files-dir", required=True, help="artifacts/jrdb layout: <KIND>/<yyyymmdd>/*.txt"
    )
    tr.add_argument(
        "--arrivals", default=None, help="段 0 arrivals JSONL (default: the member-site schedule)"
    )
    tr.add_argument("--delay-kind", default=None, help="inject a delay for this kind (e.g. KYI)")
    tr.add_argument("--by", default=None, help="delay duration (2h / 30m / 90s)")
    tr.add_argument(
        "--emergency-at",
        default=None,
        help="ISO time to check for missing entries (default 08:00 JST)",
    )
    tr.add_argument(
        "--out", default=None, help="records JSONL (default artifacts/jrdb/trial/<date>.jsonl)"
    )
    tr.add_argument(
        "--config", default=None, help="frozen trial config (default …/<date>-config.json)"
    )
    tr.add_argument("--policy", default=None)
    tr.add_argument("--cache-dir", default=None, help="HTTP cache dir that must be empty")
    tr.add_argument("--ensemble-dir", default=None)
    tr.add_argument("--single-dir", default=None)
    tr.add_argument(
        "--no-outbound-block", action="store_true", help="debug only: do not block non-JRA sockets"
    )

    args = parser.parse_args(argv)
    if args.command == "source-trial":
        if bool(args.delay_kind) != bool(args.by):
            parser.error("--delay-kind and --by go together")
        return _cmd_source_trial(args)
    if args.command == "source-probe":
        return _cmd_source_probe(args)
    if args.command == "near-post-capture":
        return _cmd_near_post_capture(args)
    if args.command == "near-post-score":
        return _cmd_near_post_score(args)
    if args.command == "capture-chaos":
        if args.json and args.date is not None:
            parser.error("--json is only valid with --race-id")
        if args.allow_outside_horizon and args.race_id is not None:
            parser.error("--allow-outside-horizon is only valid with --date")
    engine = create_db_engine(args.database_url)
    with Session(engine) as session:
        if args.command == "live-serve":
            return _cmd_live_serve(session, args)
        if args.command == "list-pending":
            return _cmd_list_pending(session, args)
        if args.command == "refresh":
            return _cmd_refresh(session, args)
        if args.command == "collect-prospective":
            return _cmd_collect_prospective(session, args)
        if args.command == "capture-chaos":
            return _cmd_capture_chaos(session, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
