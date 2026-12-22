"""Later, read-only settlement of the originally saved shadow decisions."""

from __future__ import annotations

import datetime as dt

import pandas as pd
from sqlalchemy import select, text

from .ledger import economic_report, make_ledger
from .metrics import evaluate_predictions, paired_metrics
from .records import ContractError, canonical_frame_sha, identity_sha

KEYS = ["race_id", "horse_id"]
ARMS = ("v5", "b179", "candidate")


def load_settlement_rows(engine, race_ids):
    """No odds are read: selection is irrevocably the original quote's price."""
    from horseracing_db.models import OfficialWinPayout, RaceHorse, RaceResult

    ids = sorted(set(map(str, race_ids)))
    if not ids:
        return pd.DataFrame()
    stmt = (
        select(
            RaceHorse.race_id,
            RaceHorse.horse_id,
            RaceHorse.horse_number,
            RaceHorse.entry_status,
            RaceResult.finish_order,
            RaceResult.result_status,
            OfficialWinPayout.payout_yen.label("official_payout_yen"),
        )
        .outerjoin(
            RaceResult,
            (RaceResult.race_id == RaceHorse.race_id) & (RaceResult.horse_id == RaceHorse.horse_id),
        )
        .outerjoin(
            OfficialWinPayout,
            (OfficialWinPayout.race_id == RaceHorse.race_id)
            & (OfficialWinPayout.horse_number == RaceHorse.horse_number),
        )
        .where(RaceHorse.race_id.in_(ids))
    )
    with engine.connect() as connection:
        with connection.begin():
            if connection.dialect.name == "postgresql":
                connection.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                )
            elif connection.dialect.name == "sqlite":
                connection.exec_driver_sql("PRAGMA query_only=ON")
            else:
                raise ContractError("unsupported read-only source")
            return pd.DataFrame(connection.execute(stmt).mappings().all())


def _labels(results):
    if results.empty:
        return results.copy()
    result = results.copy()
    if result.duplicated(KEYS).any():
        raise ContractError("duplicate settlement horse keys")
    result = result[result.entry_status.astype(str).eq("started")].copy()
    if "won" not in result:
        status = result.result_status.astype(str)
        order = pd.to_numeric(result.finish_order, errors="coerce")
        known = status.isin(["stopped", "disqualified"]) | (status.eq("finished") & order.ge(1))
        result["won"] = (status.eq("finished") & order.eq(1)).astype(float).where(known)
        result["complete_results"] = known.groupby(result.race_id).transform("all")
    return result


def settle_records(candidate, records, results, *, store, now):
    from horseracing_live.jrdb_feature_shadow179 import horizon_report

    horizon = horizon_report(candidate, records, now=now)
    results = _labels(results)
    sources = {name: [] for name in ARMS}
    funnel = {
        "records": len(records),
        "refused_prediction": 0,
        "field_mismatch": 0,
        "missing_results": 0,
        "eligible_prediction_races": 0,
    }
    for record in records:
        if not record.get("eligible"):
            funnel["refused_prediction"] += 1
            continue
        match = (
            results.loc[results.race_id.eq(record["race_id"])].copy()
            if not results.empty
            else pd.DataFrame()
        )
        if match.empty:
            funnel["missing_results"] += 1
            continue
        match = match[match.entry_status.astype(str).eq("started")]
        first = pd.DataFrame(record["predictions"]["candidate"])
        full = {(str(h), int(n)) for h, n in zip(first.horse_id, first.horse_number, strict=True)}
        actual = {(str(h), int(n)) for h, n in zip(match.horse_id, match.horse_number, strict=True)}
        if full != actual or len(first) != len(match):
            funnel["field_mismatch"] += 1
            continue
        for name in ARMS:
            frame = pd.DataFrame(record["predictions"][name])
            if {
                (str(h), int(n)) for h, n in zip(frame.horse_id, frame.horse_number, strict=True)
            } != full:
                raise ContractError("shadow prediction arms have different fields")
            frame["race_id"] = str(record["race_id"])
            frame["race_date"] = record["race_date"]
            frame["post_time"] = record.get("post_time")
            frame["quote_id"] = record.get("decision_quote_id")
            frame["quote_sha"] = record.get("quote_sha")
            frame["morning_freeze_sha"] = record.get("morning_freeze_sha")
            label_cols = [
                c
                for c in (
                    "race_id",
                    "horse_id",
                    "horse_number",
                    "entry_status",
                    "won",
                    "complete_results",
                    "official_payout_yen",
                )
                if c in match
            ]
            merged = frame.merge(
                match[label_cols], on=KEYS + ["horse_number"], validate="one_to_one"
            )
            sources[name].append(merged)
        funnel["eligible_prediction_races"] += 1
    frames = {
        name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for name, parts in sources.items()
    }
    ledgers, economics, quality = {}, {}, {}
    snapshot_sha = identity_sha(
        {"candidate": candidate, "records": records, "results_sha": canonical_frame_sha(results)}
    )
    prefix = f"settlements/{candidate['candidate_id']}/{snapshot_sha}"
    for name, frame in frames.items():
        if frame.empty:
            ledgers[name] = frame
            economics[name] = economic_report(frame)
            quality[name] = {"n_races": 0, "n_nll_races": 0, "winner_nll": None}
        else:
            ledgers[name] = make_ledger(frame, settlement="official")
            economics[name] = economic_report(ledgers[name])
            quality[name] = evaluate_predictions(frame)
            store.write_parquet(f"{prefix}/{name}-ledger.parquet", ledgers[name])
    comparisons = {}
    if not frames["candidate"].empty:
        from .ledger import paired_economic_report

        for control in ("b179", "v5"):
            comparisons[f"candidate_minus_{control}"] = {
                "quality": paired_metrics(frames["candidate"], frames[control]),
                "economic": paired_economic_report(
                    ledgers["candidate"],
                    ledgers[control],
                    scheduled_days=candidate["horizon_dates"],
                ),
            }
    ended = horizon["status"] == "HORIZON_ENDED"
    ca = ledgers["candidate"]
    settled_days = sorted(ca.loc[ca.eligible, "race_date"].unique()) if not ca.empty else []
    missing_settlement_days = sorted(set(candidate["horizon_dates"]) - set(settled_days))
    sufficient = (
        ended
        and not missing_settlement_days
        and economics["candidate"]["n_bets"] >= 300
        and funnel["missing_results"] == 0
        and funnel["field_mismatch"] == 0
    )
    status = "COMPLETE" if sufficient else "INSUFFICIENT" if ended else "PENDING_HORIZON"
    report = {
        "status": status,
        "horizon": horizon,
        "funnel": funnel,
        "economics": economics,
        "quality": quality,
        "comparisons": comparisons,
        "snapshot_sha": snapshot_sha,
        "missing_settlement_days": missing_settlement_days,
        "ledger_prefix": prefix,
        "formal_display_eligibility": False,
    }
    store.write_json(f"{prefix}/report.json", report)
    return report


def settle_command(args, *, store, clock):
    from .cli import _engine, _load_candidate

    candidate = _load_candidate(args.candidate)
    lo, hi = dt.date.fromisoformat(args.date_from), dt.date.fromisoformat(args.date_to)
    if lo > hi or any(
        not lo <= dt.date.fromisoformat(day) <= hi for day in candidate["horizon_dates"]
    ):
        raise ContractError("settle window must cover the frozen twelve dates")
    paths = store.path(f"shadow/{candidate['candidate_id']}")
    records = [store.read_json(p) for p in sorted(paths.glob("*/*.json"))]
    if not args.database_url_env:
        raise ContractError("read-only settlement environment name required")
    results = load_settlement_rows(_engine(args.database_url_env), [r["race_id"] for r in records])
    return settle_records(candidate, records, results, store=store, now=clock())
