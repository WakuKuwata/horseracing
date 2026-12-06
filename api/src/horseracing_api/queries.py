"""ORM read queries (Feature 014) — SELECT only, never commit. The single place that touches the DB.

Race listing uses a total stable order (race_date DESC NULLS LAST, venue_code NULLS LAST,
race_number NULLS LAST, race_id) and computes total/has_next on the FILTERED query. Recommendations
are restricted to exotic bet types (win recommendations store a dict selection — out of this
endpoint's list[int] contract).
"""

from __future__ import annotations

import dataclasses
import datetime
from decimal import Decimal

from horseracing_db.enums import AdoptionStatus, BetType, EntryStatus, ResultStatus
from horseracing_db.models import (
    AttentionCheckpoint,
    AttentionPick,
    AttentionRaceScan,
    DiagnosticRun,
    ExoticOdds,
    Horse,
    IngestionJob,
    Jockey,
    MarketEvPrediction,
    ModelVersion,
    OfficialWinPayout,
    PredictionRun,
    Race,
    RaceHorse,
    RacePrediction,
    RaceResult,
    Recommendation,
    Trainer,
)
from horseracing_eval import attention_rules
from sqlalchemy import and_, case, exists, func, select
from sqlalchemy.orm import Session, aliased


def _filtered_races(date: datetime.date | None, venue: str | None):
    stmt = select(Race)
    if date is not None:
        stmt = stmt.where(Race.race_date == date)
    if venue is not None:
        stmt = stmt.where(Race.venue_code == venue)
    return stmt


def list_races(
    session: Session, *, date: datetime.date | None, venue: str | None, page: int, page_size: int
) -> tuple[list[Race], int]:
    base = _filtered_races(date, venue)
    total = session.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = session.scalars(
        base.order_by(
            Race.race_date.desc().nulls_last(),
            Race.venue_code.asc().nulls_last(),
            Race.race_number.asc().nulls_last(),
            Race.race_id.asc(),
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), int(total)


def get_race(session: Session, race_id: str) -> Race | None:
    return session.get(Race, race_id)


def race_horses(session: Session, race_id: str):
    """Entry rows joined with horse/jockey/trainer NAMES (so the UI shows names, not ids).

    Use the jockey as published in the JRA result when present. Before settlement the name
    and carried weight come from the entry.
    """
    return session.execute(
        select(
            RaceHorse.horse_number, RaceHorse.horse_id, RaceHorse.frame,
            RaceHorse.entry_status, RaceHorse.age, RaceHorse.sex,
            RaceHorse.weight, RaceHorse.weight_diff,
            case(
                (RaceResult.jra_jockey_name.is_not(None), RaceResult.jra_jockey_weight),
                else_=func.coalesce(RaceResult.jra_jockey_weight, RaceHorse.jockey_weight),
            ).label("jockey_weight"),
            RaceHorse.odds, RaceHorse.popularity,
            case((RaceResult.jra_jockey_name.is_(None), RaceHorse.jockey_id)).label("jockey_id"),
            RaceHorse.trainer_id,
            Horse.horse_name,
            func.coalesce(RaceResult.jra_jockey_name, Jockey.jockey_name).label("jockey_name"),
            Trainer.trainer_name,
        )
        .select_from(RaceHorse)
        .outerjoin(Horse, Horse.horse_id == RaceHorse.horse_id)
        .outerjoin(
            RaceResult,
            and_(
                RaceResult.race_id == RaceHorse.race_id,
                RaceResult.horse_id == RaceHorse.horse_id,
            ),
        )
        .outerjoin(Jockey, Jockey.jockey_id == RaceHorse.jockey_id)
        .outerjoin(Trainer, Trainer.trainer_id == RaceHorse.trainer_id)
        .where(RaceHorse.race_id == race_id)
        .order_by(RaceHorse.horse_number.asc().nulls_last(), RaceHorse.horse_id.asc())
    ).all()


def run_predictions(session: Session, *, run_id, race_id: str):
    """(horse_number, horse_id, entry_status, win, top2, top3, explanation) — started horses."""
    return session.execute(
        select(
            RaceHorse.horse_number, RaceHorse.horse_id, RaceHorse.entry_status,
            RacePrediction.win_prob, RacePrediction.top2_prob, RacePrediction.top3_prob,
            RacePrediction.explanation,  # Feature 040 (JSONB or None)
        )
        .join(RacePrediction, RacePrediction.horse_id == RaceHorse.horse_id)
        .where(RaceHorse.race_id == race_id)
        .where(RacePrediction.prediction_run_id == run_id)
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
        .order_by(RaceHorse.horse_number.asc().nulls_last(), RaceHorse.horse_id.asc())
    ).all()


def win_odds(session: Session, race_id: str):
    """(horse_number, horse_id, odds, updated_at) for started horses with odds."""
    return session.execute(
        select(RaceHorse.horse_number, RaceHorse.horse_id, RaceHorse.odds, RaceHorse.updated_at)
        .where(RaceHorse.race_id == race_id)
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
        .order_by(RaceHorse.horse_number.asc().nulls_last(), RaceHorse.horse_id.asc())
    ).all()


def canonical_win_odds(session: Session, race_id: str) -> dict[int, float]:
    """{horse_number -> win odds} for started horses with valid (>0) odds (010 input population)."""
    out: dict[int, float] = {}
    for horse_number, _hid, odds, _u in win_odds(session, race_id):
        if horse_number is None or odds is None or float(odds) <= 0.0:
            continue
        out[int(horse_number)] = float(odds)
    return out


def started_win_odds_by_horse(session: Session, race_id: str) -> dict[str, Decimal | None]:
    """Feature 137: {horse_id -> current win odds (Decimal or None)} for every STARTED horse.

    The key set is the race's current started field (compared with the stored market-ev rows).
    """
    return {hid: odds for (_number, hid, odds, _updated) in win_odds(session, race_id)}


def market_ev_rows(
    session: Session, race_id: str, *, model_version: str
) -> list[MarketEvPrediction]:
    """Feature 137/138: stored market-aware expected-return rows of ``model_version`` for the race.

    Independent of the win-model selection. The caller names the market-aware version explicitly
    (138 D8: the column shows the registry's displayed version; the panel also reads the
    single-seed series) — there is no "newest version wins" selection any more. The table keeps the
    latest compute only, so these rows ARE the latest values. Empty list = not computed yet.
    """
    return list(
        session.scalars(
            select(MarketEvPrediction)
            .where(MarketEvPrediction.race_id == race_id)
            .where(MarketEvPrediction.model_version == model_version)
            .order_by(
                MarketEvPrediction.horse_number.asc().nulls_last(),
                MarketEvPrediction.horse_id.asc(),
            )
        )
    )


def prior_start_counts(session: Session, race_id: str) -> dict[str, int]:
    """Feature 021 US3: {horse_id -> number of STARTED races strictly BEFORE this race's date}.

    Leak-safe data-backing signal: uses entries (not results), date strictly before the target race.
    Horses with no prior starts are absent (caller treats absent as 0 = weak backing).
    """
    target = session.get(Race, race_id)
    if target is None or target.race_date is None:
        return {}
    horse_ids = list(
        session.scalars(
            select(RaceHorse.horse_id)
            .where(RaceHorse.race_id == race_id)
            .where(RaceHorse.entry_status == EntryStatus.STARTED)
        )
    )
    if not horse_ids:
        return {}
    rows = session.execute(
        select(RaceHorse.horse_id, func.count())
        .join(Race, Race.race_id == RaceHorse.race_id)
        .where(RaceHorse.horse_id.in_(horse_ids))
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
        .where(Race.race_date < target.race_date)
        .group_by(RaceHorse.horse_id)
    ).all()
    return {hid: int(c) for hid, c in rows}


def race_has_results(session: Session, race_id: str) -> bool:
    """True if any race_results exist (Feature 021: odds_source final vs prerace)."""
    return session.scalar(
        select(func.count()).select_from(RaceResult).where(RaceResult.race_id == race_id)
    ) not in (None, 0)


def race_ids_with_results(session: Session, race_ids: list[str]) -> set[str]:
    """The subset of race_ids that have any race_results (bulk, one query for a listing page)."""
    if not race_ids:
        return set()
    rows = session.scalars(
        select(RaceResult.race_id).where(RaceResult.race_id.in_(race_ids)).distinct()
    ).all()
    return set(rows)


def win_odds_as_of(session: Session, race_id: str):
    """Max updated_at across started-horse win odds (Feature 021 odds audit), or None."""
    return session.scalar(
        select(func.max(RaceHorse.updated_at))
        .where(RaceHorse.race_id == race_id)
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
    )


def model_metrics_summary(session: Session, model_version: str) -> tuple[bool, dict | None]:
    """(exists, metrics_summary) for a model_version (Feature 021 US2 calibration read-only)."""
    row = session.get(ModelVersion, model_version)
    if row is None:
        return False, None
    return True, (row.metrics_summary or None)


def real_exotic_odds(session: Session, race_id: str) -> list[ExoticOdds]:
    return list(
        session.scalars(
            select(ExoticOdds).where(ExoticOdds.race_id == race_id).order_by(ExoticOdds.bet_type)
        )
    )


def exotic_recommendations(
    session: Session, race_id: str, *, prediction_run_id=None
) -> list[Recommendation]:
    """Persisted recommendations for the run — ALL bet types incl. win (Feature 045).

    Feature 043: scoped to a single prediction_run so append-only re-generations / older runs
    are NOT mixed into the display. ``prediction_run_id=None`` (no run for the race) → empty.
    Feature 045: win rows (real win odds; dict selection in the DB) are now included — the
    router normalises their selection to [horse_number] so one list[int] contract serves all.
    """
    if prediction_run_id is None:
        return []
    return list(
        session.scalars(
            select(Recommendation)
            .where(Recommendation.race_id == race_id)
            .where(Recommendation.prediction_run_id == prediction_run_id)
            .where(Recommendation.bet_type.in_(BetType.ALL))
            .order_by(Recommendation.bet_type, Recommendation.computed_at.desc())
        )
    )


def prospective_win_recommendations(session: Session) -> list[Recommendation]:
    """Feature 065: ALL prospective WIN recommendations ACROSS RUNS (not active-run scoped — a
    prospective bet can live on any of the append-only live runs, codex). Narrowed to win rows whose
    logic_version carries the ``prospective=1`` token; the exact-token filter + real-odds predicate
    is applied downstream in shadow_log_summary."""
    return list(
        session.scalars(
            select(Recommendation)
            .where(Recommendation.bet_type == BetType.WIN)
            .where(Recommendation.logic_version.contains("prospective=1"))
            .order_by(Recommendation.computed_at.asc())
        )
    )


def race_finish_map(
    session: Session, race_id: str
) -> tuple[dict[str, tuple[int | None, str]], int]:
    """Feature 049: official finishing map for a race (read-only, for the WIN backtest display).

    Returns (finish_map, n_winners): finish_map maps horse_id → (finish_order, result_status) for
    every result row; empty ⇒ the race has no official result yet (unsettled). n_winners = count of
    FINISHED horses at finish_order==1 (>1 ⇒ dead heat). Display-only — never a model feature (II).
    """
    rows = session.execute(
        select(RaceResult.horse_id, RaceResult.finish_order, RaceResult.result_status)
        .where(RaceResult.race_id == race_id)
    ).all()
    finish_map = {hid: (fo, st) for hid, fo, st in rows}
    n_winners = sum(
        1 for fo, st in finish_map.values() if fo == 1 and st == ResultStatus.FINISHED
    )
    return finish_map, n_winners


# --- horse / jockey profiles (Feature 029) — factual career aggregates, read-only ---------------
# 母数規則 (research D2): 出走数=entry_status='started'; 着順率の分子=finished & finish_order;
# 平均着順=完走のみ。取消/除外は出走数に含めない; 中止/失格は出走数に含むが率/平均から除外。


@dataclasses.dataclass
class HorseProfileData:
    horse: Horse
    starts: int
    wins: int
    seconds_in: int
    shows_in: int
    avg_finish: float | None


def horse_profile(session: Session, horse_id: str) -> HorseProfileData | None:
    """Identity + pedigree (names) + career aggregates. None when the horse does not exist."""
    horse = session.get(Horse, horse_id)
    if horse is None:
        return None
    starts = session.scalar(
        select(func.count())
        .select_from(RaceHorse)
        .where(RaceHorse.horse_id == horse_id)
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
    ) or 0
    wins, seconds_in, shows_in, avg_finish = session.execute(
        select(
            func.count().filter(RaceResult.finish_order == 1),
            func.count().filter(RaceResult.finish_order <= 2),
            func.count().filter(RaceResult.finish_order <= 3),
            func.avg(RaceResult.finish_order),
        )
        .where(RaceResult.horse_id == horse_id)
        .where(RaceResult.result_status == ResultStatus.FINISHED)
        .where(RaceResult.finish_order.is_not(None))
    ).one()
    return HorseProfileData(
        horse=horse, starts=int(starts), wins=int(wins), seconds_in=int(seconds_in),
        shows_in=int(shows_in), avg_finish=(float(avg_finish) if avg_finish is not None else None),
    )


def horse_history(session: Session, horse_id: str, *, page: int, page_size: int):
    """(rows, total) of the horse's entries (newest first); None when the horse does not exist."""
    if session.get(Horse, horse_id) is None:
        return None
    base = (
        select(RaceHorse.race_id)
        .where(RaceHorse.horse_id == horse_id)
    )
    total = session.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = session.execute(
        select(
            Race.race_id, Race.race_date, Race.venue_code, Race.race_number, Race.race_name,
            Race.race_class, Race.distance, Race.track_type,
            RaceHorse.horse_number, RaceHorse.popularity, RaceHorse.odds, RaceHorse.entry_status,
            RaceResult.finish_order, RaceResult.finish_time, RaceResult.last_3f,
            RaceResult.result_status,
        )
        .select_from(RaceHorse)
        .join(Race, Race.race_id == RaceHorse.race_id)
        .outerjoin(
            RaceResult,
            (RaceResult.race_id == RaceHorse.race_id) & (RaceResult.horse_id == RaceHorse.horse_id),
        )
        .where(RaceHorse.horse_id == horse_id)
        .order_by(Race.race_date.desc().nulls_last(), Race.race_id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), int(total)


@dataclasses.dataclass
class JockeyProfileData:
    jockey: Jockey
    mounts: int
    wins: int
    seconds_in: int
    shows_in: int
    avg_finish: float | None


def jockey_profile(session: Session, jockey_id: str) -> JockeyProfileData | None:
    """Identity + riding aggregates (mounts/wins/placings/avg). None when the jockey is unknown."""
    jockey = session.get(Jockey, jockey_id)
    if jockey is None:
        return None
    mounts = session.scalar(
        select(func.count())
        .select_from(RaceHorse)
        .where(RaceHorse.jockey_id == jockey_id)
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
    ) or 0
    wins, seconds_in, shows_in, avg_finish = session.execute(
        select(
            func.count().filter(RaceResult.finish_order == 1),
            func.count().filter(RaceResult.finish_order <= 2),
            func.count().filter(RaceResult.finish_order <= 3),
            func.avg(RaceResult.finish_order),
        )
        .select_from(RaceHorse)
        .join(
            RaceResult,
            (RaceResult.race_id == RaceHorse.race_id) & (RaceResult.horse_id == RaceHorse.horse_id),
        )
        .where(RaceHorse.jockey_id == jockey_id)
        .where(RaceResult.result_status == ResultStatus.FINISHED)
        .where(RaceResult.finish_order.is_not(None))
    ).one()
    return JockeyProfileData(
        jockey=jockey, mounts=int(mounts), wins=int(wins), seconds_in=int(seconds_in),
        shows_in=int(shows_in), avg_finish=(float(avg_finish) if avg_finish is not None else None),
    )


def jockey_history(session: Session, jockey_id: str, *, page: int, page_size: int):
    """(rows, total) of the jockey's mounts (newest first); None when the jockey does not exist."""
    if session.get(Jockey, jockey_id) is None:
        return None
    base = select(RaceHorse.race_id).where(RaceHorse.jockey_id == jockey_id)
    total = session.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = session.execute(
        select(
            Race.race_id, Race.race_date, Race.venue_code, Race.race_number, Race.race_name,
            RaceHorse.horse_id, Horse.horse_name,
            RaceResult.finish_order, RaceResult.result_status,
        )
        .select_from(RaceHorse)
        .join(Race, Race.race_id == RaceHorse.race_id)
        .outerjoin(Horse, Horse.horse_id == RaceHorse.horse_id)
        .outerjoin(
            RaceResult,
            (RaceResult.race_id == RaceHorse.race_id) & (RaceResult.horse_id == RaceHorse.horse_id),
        )
        .where(RaceHorse.jockey_id == jockey_id)
        .order_by(Race.race_date.desc().nulls_last(), Race.race_id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), int(total)


def list_model_versions(session: Session) -> list[ModelVersion]:
    """Feature 051: all model_versions for the admin registry — deterministic order
    (active first → created_at DESC → model_version), same spirit as select_prediction_run."""
    from sqlalchemy import case
    active_first = case((ModelVersion.adoption_status == AdoptionStatus.ACTIVE, 0), else_=1)
    return list(
        session.scalars(
            select(ModelVersion).order_by(
                active_first, ModelVersion.created_at.desc(), ModelVersion.model_version
            )
        )
    )


def available_models_for_race(session: Session, race_id: str) -> list[ModelVersion]:
    """Feature 057: models that have a persisted prediction_run for ``race_id`` (i.e. selectable on
    the race-detail view). Deterministic order: active-first → created_at DESC → model_version (same
    rule as list_model_versions / select_prediction_run, constitution V reproducibility). Read-only.
    """
    from sqlalchemy import case
    with_runs = (
        select(PredictionRun.model_version)
        .where(PredictionRun.race_id == race_id)
        .distinct()
    )
    active_first = case((ModelVersion.adoption_status == AdoptionStatus.ACTIVE, 0), else_=1)
    return list(
        session.scalars(
            select(ModelVersion)
            .where(ModelVersion.model_version.in_(with_runs))
            .order_by(active_first, ModelVersion.created_at.desc(), ModelVersion.model_version)
        )
    )


def active_model_version(session: Session) -> str | None:
    """Feature 052: the single ACTIVE model_version (None when no model is active)."""
    return session.scalar(
        select(ModelVersion.model_version)
        .where(ModelVersion.adoption_status == AdoptionStatus.ACTIVE)
        .order_by(ModelVersion.model_version.desc())
        .limit(1)
    )


def coverage_by_date(session: Session, date_from, date_to) -> list[dict]:
    """Feature 052: per-day product coverage (admin console) — grouped SQL, constant query count.

    For each race day in [date_from, date_to]: total races, races with any win odds, races with
    official results, races PREDICTED BY THE ACTIVE MODEL (same semantics as the 044 backfill
    idempotency — the coverage that matters operationally; 0 everywhere when no model is active),
    and races with recommendations. Read-only aggregation; days come from ``races`` only.
    """
    def _per_day(stmt) -> dict:
        return {d: int(n) for d, n in session.execute(stmt).all()}

    base = (
        select(Race.race_date, func.count(Race.race_id))
        .where(Race.race_date >= date_from)
        .where(Race.race_date <= date_to)
        .group_by(Race.race_date)
    )
    races = _per_day(base)

    odds = _per_day(
        select(Race.race_date, func.count(func.distinct(RaceHorse.race_id)))
        .join(RaceHorse, RaceHorse.race_id == Race.race_id)
        .where(Race.race_date >= date_from)
        .where(Race.race_date <= date_to)
        .where(RaceHorse.odds.is_not(None))
        .group_by(Race.race_date)
    )
    results = _per_day(
        select(Race.race_date, func.count(func.distinct(RaceResult.race_id)))
        .join(RaceResult, RaceResult.race_id == Race.race_id)
        .where(Race.race_date >= date_from)
        .where(Race.race_date <= date_to)
        .group_by(Race.race_date)
    )
    recs = _per_day(
        select(Race.race_date, func.count(func.distinct(Recommendation.race_id)))
        .join(Recommendation, Recommendation.race_id == Race.race_id)
        .where(Race.race_date >= date_from)
        .where(Race.race_date <= date_to)
        .group_by(Race.race_date)
    )
    active = active_model_version(session)
    predicted: dict = {}
    if active is not None:
        predicted = _per_day(
            select(Race.race_date, func.count(func.distinct(PredictionRun.race_id)))
            .join(PredictionRun, PredictionRun.race_id == Race.race_id)
            .where(Race.race_date >= date_from)
            .where(Race.race_date <= date_to)
            .where(PredictionRun.model_version == active)
            .group_by(Race.race_date)
        )

    return [
        {
            "date": d,
            "n_races": races[d],
            "n_with_odds": odds.get(d, 0),
            "n_with_results": results.get(d, 0),
            "n_predicted_active": predicted.get(d, 0),
            "n_with_recommendations": recs.get(d, 0),
        }
        for d in sorted(races)
    ]


def market_ev_coverage_rows(
    session: Session, date_from, date_to, *, model_version: str
) -> list:
    """B11: the stored ``market_ev_predictions`` rows of ONE model version for every race in
    [date_from, date_to], as light column rows (race_id, race_date, model_version, logic_version,
    booster, win_prob, odds_used) — what the coverage page needs to count races by their stored
    state (computed / quote provenance / mixture computable) without loading ORM objects."""
    stmt = (
        select(
            MarketEvPrediction.race_id,
            Race.race_date,
            MarketEvPrediction.model_version,
            MarketEvPrediction.logic_version,
            MarketEvPrediction.booster,
            MarketEvPrediction.win_prob,
            MarketEvPrediction.odds_used,
        )
        .join(Race, Race.race_id == MarketEvPrediction.race_id)
        .where(Race.race_date >= date_from)
        .where(Race.race_date <= date_to)
        .where(MarketEvPrediction.model_version == model_version)
        .order_by(MarketEvPrediction.race_id, MarketEvPrediction.horse_id)
    )
    return list(session.execute(stmt).all())


def list_jobs(
    session: Session, *, status: str | None, job_type: str | None, limit: int
) -> list[IngestionJob]:
    """Feature 052: ingestion_jobs history for the admin console — newest first, exact-match
    filters (unknown values simply return empty, never an error)."""
    stmt = select(IngestionJob)
    if status is not None:
        stmt = stmt.where(IngestionJob.status == status)
    if job_type is not None:
        stmt = stmt.where(IngestionJob.job_type == job_type)
    stmt = stmt.order_by(
        IngestionJob.created_at.desc(), IngestionJob.ingestion_job_id
    ).limit(limit)
    return list(session.scalars(stmt))


def latest_diagnostic_run(session: Session, kind: str) -> DiagnosticRun | None:
    """Feature 054: newest persisted diagnostic run of a kind (read-only transcription source)."""
    return session.scalars(
        select(DiagnosticRun)
        .where(DiagnosticRun.kind == kind)
        .order_by(DiagnosticRun.computed_at.desc(), DiagnosticRun.diagnostic_run_id)
        .limit(1)
    ).first()


# --- Feature 138: 注目条件 (attention conditions) — read-only ------------------------------
# Every read is narrowed to the CURRENT rule set (plan D25) and checkpoint records also to the
# current selection policy. Registry attributes are read at call time (``attention_rules.X``),
# never copied at import, so a go-live date set later is honoured after the API restarts.


def attention_scan_for_race(session: Session, race_id: str) -> AttentionRaceScan | None:
    """The race's first-computation record (None = no ensemble computation yet)."""
    return session.get(AttentionRaceScan, (race_id, attention_rules.RULE_SET_VERSION))


def attention_scans_for_races(
    session: Session, race_ids: list[str]
) -> dict[str, AttentionRaceScan]:
    if not race_ids:
        return {}
    rows = session.scalars(
        select(AttentionRaceScan)
        .where(AttentionRaceScan.race_id.in_(race_ids))
        .where(AttentionRaceScan.rule_set_version == attention_rules.RULE_SET_VERSION)
    ).all()
    return {row.race_id: row for row in rows}


def attention_picks_for_races(session: Session, race_ids: list[str]) -> list[AttentionPick]:
    """Pick AND void rows of the races (current rule set), in a stable order."""
    if not race_ids:
        return []
    return list(
        session.scalars(
            select(AttentionPick)
            .where(AttentionPick.race_id.in_(race_ids))
            .where(AttentionPick.rule_set_version == attention_rules.RULE_SET_VERSION)
            .order_by(AttentionPick.race_id, AttentionPick.horse_id, AttentionPick.rule_id,
                      AttentionPick.kind, AttentionPick.pick_id)
        )
    )


def attention_picks_for_race(session: Session, race_id: str) -> list[AttentionPick]:
    return attention_picks_for_races(session, [race_id])


def attention_picks_for_date(session: Session, date: datetime.date) -> list[AttentionPick]:
    """Pick and void rows of every race held on ``date`` (races.race_date)."""
    return list(
        session.scalars(
            select(AttentionPick)
            .join(Race, Race.race_id == AttentionPick.race_id)
            .where(Race.race_date == date)
            .where(AttentionPick.rule_set_version == attention_rules.RULE_SET_VERSION)
            .order_by(AttentionPick.race_id, AttentionPick.horse_id, AttentionPick.rule_id,
                      AttentionPick.kind, AttentionPick.pick_id)
        )
    )


def races_by_id(session: Session, race_ids: list[str]) -> dict[str, Race]:
    if not race_ids:
        return {}
    return {r.race_id: r for r in session.scalars(select(Race).where(Race.race_id.in_(race_ids)))}


def entries_for_races(session: Session, race_ids: list[str]):
    """(race_id, horse_id, horse_number, entry_status, odds, horse_name) of every entry."""
    if not race_ids:
        return []
    return session.execute(
        select(
            RaceHorse.race_id, RaceHorse.horse_id, RaceHorse.horse_number,
            RaceHorse.entry_status, RaceHorse.odds, Horse.horse_name,
        )
        .select_from(RaceHorse)
        .outerjoin(Horse, Horse.horse_id == RaceHorse.horse_id)
        .where(RaceHorse.race_id.in_(race_ids))
        .order_by(RaceHorse.race_id, RaceHorse.horse_number.asc().nulls_last(),
                  RaceHorse.horse_id)
    ).all()


def market_ev_rows_since(
    session: Session, *, model_version: str, since: datetime.date
) -> list[tuple[MarketEvPrediction, Race]]:
    """Every stored row of ``model_version`` for races held on/after ``since`` with its race
    (B8 /market-ev/prospective). Latest-only table, so these ARE the current values."""
    return list(
        session.execute(
            select(MarketEvPrediction, Race)
            .join(Race, Race.race_id == MarketEvPrediction.race_id)
            .where(MarketEvPrediction.model_version == model_version)
            .where(Race.race_date >= since)
            .order_by(
                Race.race_date, MarketEvPrediction.race_id,
                MarketEvPrediction.horse_number.asc().nulls_last(), MarketEvPrediction.horse_id,
            )
        ).all()
    )


def race_results_for_races(session: Session, race_ids: list[str]):
    """(race_id, horse_id, finish_order, result_status) of every result row of the races."""
    if not race_ids:
        return []
    return session.execute(
        select(RaceResult.race_id, RaceResult.horse_id, RaceResult.finish_order,
               RaceResult.result_status)
        .where(RaceResult.race_id.in_(race_ids))
    ).all()


def official_win_payouts_for_races(session: Session, race_ids: list[str]):
    """(race_id, horse_number, payout_yen) of every official win payout row of the races."""
    if not race_ids:
        return []
    return session.execute(
        select(OfficialWinPayout.race_id, OfficialWinPayout.horse_number,
               OfficialWinPayout.payout_yen)
        .where(OfficialWinPayout.race_id.in_(race_ids))
    ).all()


def races_on_date(session: Session, date: datetime.date) -> list[Race]:
    """Every race held on ``date`` in board order (venue, race number, race_id; unknown last) —
    the population of the day listing (B7 /market-ev/day)."""
    return list(
        session.scalars(
            select(Race)
            .where(Race.race_date == date)
            .order_by(
                Race.venue_code.asc().nulls_last(),
                Race.race_number.asc().nulls_last(),
                Race.race_id.asc(),
            )
        )
    )


def started_win_odds_by_race(
    session: Session, race_ids: list[str]
) -> dict[str, dict[str, Decimal | None]]:
    """``started_win_odds_by_horse`` for several races at once: {race_id -> {horse_id -> odds}}.

    A race without any started entry is ABSENT (the caller treats absent as an empty field, which
    the per-race shaping reports as ``field_changed`` — same as the single-race path)."""
    if not race_ids:
        return {}
    rows = session.execute(
        select(RaceHorse.race_id, RaceHorse.horse_id, RaceHorse.odds)
        .where(RaceHorse.race_id.in_(race_ids))
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
    ).all()
    out: dict[str, dict[str, Decimal | None]] = {}
    for race_id, horse_id, odds in rows:
        out.setdefault(race_id, {})[horse_id] = odds
    return out


def market_ev_rows_for_races(
    session: Session, race_ids: list[str], *, model_version: str
) -> list[MarketEvPrediction]:
    """``market_ev_rows`` for several races at once (latest-only table)."""
    if not race_ids:
        return []
    return list(
        session.scalars(
            select(MarketEvPrediction)
            .where(MarketEvPrediction.race_id.in_(race_ids))
            .where(MarketEvPrediction.model_version == model_version)
            .order_by(
                MarketEvPrediction.race_id,
                MarketEvPrediction.horse_number.asc().nulls_last(),
                MarketEvPrediction.horse_id,
            )
        )
    )


def _rule_pick_races(rule_ids: list[str]):
    return (
        select(AttentionPick.race_id)
        .where(AttentionPick.rule_set_version == attention_rules.RULE_SET_VERSION)
        .where(AttentionPick.rule_id.in_(rule_ids))
    )


def attention_tally_rows(session: Session, rule_ids: list[str]):
    """Every ``kind='pick'`` row of the rules (current rule set, NO date filter) with what is known
    about it now: voided?, the race has any result?, the horse's own result, the race's number of
    winners (finished at 1st), the horse's CURRENT stored win odds, the official win payout of the
    pick's 馬番 (the number frozen on the pick), whether the race has any official win payout
    row at all and whether the race's payout rows name exactly its winners (139 D11, race level:
    the set of 馬番 — ``race_horses.horse_number`` — of its 1st-place finishers equals the set of
    paid 馬番; a winner without a 馬番 never matches). That last one is the SQL form of
    ``attention_rules.race_payout_consistent`` (training computes it in Python with that
    function). Classification happens in the eval registry (``classify_pick``), not here."""
    if not rule_ids:
        return []
    void = aliased(AttentionPick)
    own = aliased(RaceResult)
    anyres = aliased(RaceResult)
    winner = aliased(RaceResult)
    own_pay = aliased(OfficialWinPayout)
    anypay = aliased(OfficialWinPayout)
    voided = exists().where(
        void.voids_pick_id == AttentionPick.pick_id,
        void.kind == "void",
        void.rule_set_version == AttentionPick.rule_set_version,
    )
    has_result = exists().where(anyres.race_id == AttentionPick.race_id)
    payout_known = exists().where(anypay.race_id == AttentionPick.race_id)
    # race-level consistency = no winner without a payout row on its 馬番 AND no payout row whose
    # 馬番 is not a winner's (both directions of the set equality)
    w1 = aliased(RaceResult)
    w1_entry = aliased(RaceHorse)
    w1_pay = aliased(OfficialWinPayout)
    winner_unpaid = (
        select(w1.horse_id)
        .select_from(w1)
        .outerjoin(
            w1_entry, and_(w1_entry.race_id == w1.race_id, w1_entry.horse_id == w1.horse_id)
        )
        .where(w1.race_id == AttentionPick.race_id)
        .where(w1.finish_order == 1)
        .where(w1.result_status == ResultStatus.FINISHED)
        .where(
            ~exists().where(
                w1_pay.race_id == w1.race_id, w1_pay.horse_number == w1_entry.horse_number
            )
        )
        .exists()
    )
    p2 = aliased(OfficialWinPayout)
    w2 = aliased(RaceResult)
    w2_entry = aliased(RaceHorse)
    paid_non_winner = exists().where(
        p2.race_id == AttentionPick.race_id,
        ~select(w2.horse_id)
        .select_from(w2)
        .join(w2_entry, and_(w2_entry.race_id == w2.race_id, w2_entry.horse_id == w2.horse_id))
        .where(w2.race_id == p2.race_id)
        .where(w2.finish_order == 1)
        .where(w2.result_status == ResultStatus.FINISHED)
        .where(w2_entry.horse_number == p2.horse_number)
        .exists(),
    )
    payout_consistent = and_(~winner_unpaid, ~paid_non_winner)
    n_winners = (
        select(func.count())
        .select_from(winner)
        .where(winner.race_id == AttentionPick.race_id)
        .where(winner.finish_order == 1)
        .where(winner.result_status == ResultStatus.FINISHED)
        .scalar_subquery()
    )
    return session.execute(
        select(
            AttentionPick.pick_id, AttentionPick.race_id, AttentionPick.horse_id,
            AttentionPick.horse_number, AttentionPick.rule_id, AttentionPick.computed_at,
            AttentionPick.post_time, AttentionPick.odds_observed_at,
            AttentionPick.result_pending_at_compute, AttentionPick.odds_used,
            AttentionPick.field_digest,
            voided.label("voided"),
            has_result.label("has_race_result"),
            own.horse_id.is_not(None).label("horse_has_result"),
            own.finish_order.label("finish_order"),
            own.result_status.label("result_status"),
            n_winners.label("n_winners"),
            RaceHorse.odds.label("stored_odds"),
            own_pay.payout_yen.label("official_payout_yen"),
            payout_known.label("race_payout_known"),
            payout_consistent.label("race_payout_consistent"),
        )
        .select_from(AttentionPick)
        .outerjoin(
            own, and_(own.race_id == AttentionPick.race_id, own.horse_id == AttentionPick.horse_id)
        )
        .outerjoin(
            own_pay,
            and_(
                own_pay.race_id == AttentionPick.race_id,
                own_pay.horse_number == AttentionPick.horse_number,
            ),
        )
        .outerjoin(
            RaceHorse,
            and_(
                RaceHorse.race_id == AttentionPick.race_id,
                RaceHorse.horse_id == AttentionPick.horse_id,
            ),
        )
        .where(AttentionPick.kind == "pick")
        .where(AttentionPick.rule_set_version == attention_rules.RULE_SET_VERSION)
        .where(AttentionPick.rule_id.in_(rule_ids))
        .order_by(AttentionPick.rule_id, AttentionPick.pick_id)
    ).all()


def attention_started_by_race(session: Session, rule_ids: list[str]) -> dict[str, list[str]]:
    """{race_id -> currently STARTED horse_ids} for every race holding a pick of the rules (the
    material of the ``field_changed_after_pick`` audit flag)."""
    if not rule_ids:
        return {}
    rows = session.execute(
        select(RaceHorse.race_id, RaceHorse.horse_id)
        .where(RaceHorse.race_id.in_(_rule_pick_races(rule_ids)))
        .where(RaceHorse.entry_status == EntryStatus.STARTED)
    ).all()
    out: dict[str, list[str]] = {}
    for race_id, horse_id in rows:
        out.setdefault(race_id, []).append(horse_id)
    return out


def attention_checkpoint_rows(session: Session) -> list[AttentionCheckpoint]:
    """Recorded checkpoint decisions of the current rule set AND selection policy (read at call
    time). Under policy v2 (139) a record of another policy — v1 settled at the judged odds — is
    never listed nor used for a stage."""
    return list(
        session.scalars(
            select(AttentionCheckpoint)
            .where(
                AttentionCheckpoint.selection_policy_version
                == attention_rules.SELECTION_POLICY_VERSION
            )
            .where(AttentionCheckpoint.rule_set_version == attention_rules.RULE_SET_VERSION)
            .order_by(AttentionCheckpoint.rule_id, AttentionCheckpoint.checkpoint)
        )
    )


def attention_memo_key(session: Session) -> dict[str, tuple]:
    """Per-rule memo key of the read-time tally (plan D22) in ONE aggregate statement.

    (rule_id, pick+void rows, max pick computed_at, checkpoint records, max decided_at, result
    rows / max result timestamp of the races holding the rule's picks, entry rows / max entry
    timestamp of those races, official win payout rows / max payout timestamp of those races,
    SELECTION_POLICY_VERSION, PROSPECTIVE_START_DATE). Result, odds and payout re-ingests move the
    TimestampMixin timestamps (DB trigger), so any of them invalidates the memo; a payout row that
    disappears (a correction) moves the row count.
    """
    rsv = attention_rules.RULE_SET_VERSION
    picks = (
        select(
            AttentionPick.rule_id.label("rule_id"),
            func.count().label("n_rows"),
            func.max(AttentionPick.computed_at).label("max_computed_at"),
        )
        .where(AttentionPick.rule_set_version == rsv)
        .group_by(AttentionPick.rule_id)
        .subquery("p")
    )
    pick_races = (
        select(AttentionPick.rule_id.label("rule_id"), AttentionPick.race_id.label("race_id"))
        .where(AttentionPick.rule_set_version == rsv)
        .distinct()
        .subquery("pr")
    )
    results = (
        select(
            pick_races.c.rule_id,
            func.count().label("n_results"),
            func.max(RaceResult.updated_at).label("max_results_ts"),
        )
        .select_from(pick_races)
        .join(RaceResult, RaceResult.race_id == pick_races.c.race_id)
        .group_by(pick_races.c.rule_id)
        .subquery("rr")
    )
    entries = (
        select(
            pick_races.c.rule_id,
            func.count().label("n_entries"),
            func.max(RaceHorse.updated_at).label("max_entries_ts"),
        )
        .select_from(pick_races)
        .join(RaceHorse, RaceHorse.race_id == pick_races.c.race_id)
        .group_by(pick_races.c.rule_id)
        .subquery("rh")
    )
    payouts = (
        select(
            pick_races.c.rule_id,
            func.count().label("n_payouts"),
            func.max(OfficialWinPayout.updated_at).label("max_payouts_ts"),
        )
        .select_from(pick_races)
        .join(OfficialWinPayout, OfficialWinPayout.race_id == pick_races.c.race_id)
        .group_by(pick_races.c.rule_id)
        .subquery("wp")
    )
    records = (
        select(
            AttentionCheckpoint.rule_id.label("rule_id"),
            func.count().label("n_records"),
            func.max(AttentionCheckpoint.decided_at).label("max_decided_at"),
        )
        .where(
            AttentionCheckpoint.selection_policy_version
            == attention_rules.SELECTION_POLICY_VERSION
        )
        .where(AttentionCheckpoint.rule_set_version == rsv)
        .group_by(AttentionCheckpoint.rule_id)
        .subquery("cp")
    )
    # every rule that has picks OR records (a record never exists without picks in production,
    # but the key must not depend on that)
    rules = (
        select(picks.c.rule_id.label("rule_id"))
        .union(select(records.c.rule_id.label("rule_id")))
        .subquery("rules")
    )
    stmt = (
        select(
            rules.c.rule_id, picks.c.n_rows, picks.c.max_computed_at,
            records.c.n_records, records.c.max_decided_at,
            results.c.n_results, results.c.max_results_ts,
            entries.c.n_entries, entries.c.max_entries_ts,
            payouts.c.n_payouts, payouts.c.max_payouts_ts,
        )
        .select_from(rules)
        .outerjoin(picks, picks.c.rule_id == rules.c.rule_id)
        .outerjoin(records, records.c.rule_id == rules.c.rule_id)
        .outerjoin(results, results.c.rule_id == rules.c.rule_id)
        .outerjoin(entries, entries.c.rule_id == rules.c.rule_id)
        .outerjoin(payouts, payouts.c.rule_id == rules.c.rule_id)
    )
    policy = attention_rules.SELECTION_POLICY_VERSION
    start = attention_rules.PROSPECTIVE_START_DATE
    keys = {
        rule_id: (rule_id, 0, None, None, None, None, None, None, None, None, None, policy, start)
        for rule_id in attention_rules.RULE_IDS
    }
    for row in session.execute(stmt).all():
        keys[row.rule_id] = (*tuple(row), policy, start)
    return keys
