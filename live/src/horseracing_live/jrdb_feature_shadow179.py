"""Read-only companion to 174: frozen extra inputs and one existing quote.

No fetcher is imported and no business record is written here. All predictions,
refusals and later settlements belong to the research artifact namespace.
"""

from __future__ import annotations

import copy
import datetime as dt
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.features import validate_morning_freeze
from horseracing_training.jrdb_feature_cycle179.records import (
    ContractError,
    aware_utc,
    identity_sha,
)
from sqlalchemy import select, text

JST = ZoneInfo("Asia/Tokyo")
KEYS = ["race_id", "horse_id"]


def register_horizon(candidate, dates, *, registered_at):
    parsed = [dt.date.fromisoformat(day) for day in dates]
    now = aware_utc(registered_at)
    if (
        len(parsed) != 12
        or parsed != sorted(set(parsed))
        or min(parsed) < now.astimezone(JST).date()
    ):
        raise ContractError("exactly twelve future scheduled race dates required")
    if candidate.get("horizon_dates") and candidate["horizon_dates"] != dates:
        raise ContractError("horizon cannot be extended or replaced")
    if candidate.get("formal_display_eligibility") is True:
        raise ContractError("formal 175 compatibility is not established")
    result = copy.deepcopy(candidate)
    result.update(horizon_dates=dates, registered_at=now, formal_display_eligibility=False)
    result["candidate_sha"] = identity_sha(
        {k: v for k, v in result.items() if k != "candidate_sha"}
    )
    return result


def select_shadow_candidate(singles, union=None):
    order = {g: i for i, g in enumerate(("T1", "T2", "M1", "M2", "E1"))}
    passing = [(g, m) for g, m in singles.items() if m.get("support") is True]
    if passing:
        group, _ = min(passing, key=lambda item: (item[1]["delta_nll"], order[item[0]]))
        return {"recipe": group, "exploratory": False, "formal_display_eligibility": False}
    if union:
        values = [
            union.get(k) for k in ("delta_nll", "delta_logloss", "delta_ece", "delta_mean_sum_p")
        ]
        if all(v is not None and np.isfinite(v) for v in values):
            if values[0] < 0 and values[1] <= 0 and values[2] <= 0.001 and abs(values[3]) <= 0.01:
                return {"recipe": "union", "exploratory": True, "formal_display_eligibility": False}
    return {"recipe": None, "reason": "NO_SHADOW_CANDIDATE", "formal_display_eligibility": False}


def _prediction(fn, rows):
    value = np.asarray(fn(rows.copy()), dtype=float)
    if (
        value.shape != (len(rows),)
        or not np.isfinite(value).all()
        or ((value < 0) | (value > 1)).any()
        or value.sum() <= 0
    ):
        raise ContractError("INVALID_PREDICTION")
    return value


def evaluate_shadow_quote(
    *,
    quote,
    base_rows,
    addition,
    candidate,
    baseline_feature_contract_sha,
    predict_v5,
    predict_b179,
    predict_candidate,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    from horseracing_training.market_ev import market_structure

    from horseracing_live.near_post import frame_sha256

    race_id = str(quote["race_id"])
    result = {
        "candidate_id": candidate["candidate_id"],
        "race_id": race_id,
        "decision_quote_id": str(quote["decision_quote_id"]),
        "quote_sha": identity_sha(quote),
        "formal_display_eligibility": False,
        "eligible": False,
        "race_date": str(
            quote.get("race_date") or aware_utc(quote["captured_at"]).astimezone(JST).date()
        ),
        "status": "REFUSED",
        "reason": None,
    }

    def refuse(reason):
        result["reason"] = reason
        return result

    if candidate.get("formal_display_eligibility") is True:
        return refuse("INCOMPATIBLE_175")
    if candidate.get("baseline_feature_contract_sha") != baseline_feature_contract_sha:
        return refuse("INCOMPATIBLE_BASE_FEATURES")
    if addition is None or not addition.eligible or addition.mode != "point_in_time":
        return refuse("NO_MORNING_INPUT")
    try:
        validate_morning_freeze(addition)
    except ContractError:
        return refuse("NO_MORNING_INPUT")
    if candidate.get("schema_sha") != addition.schema_sha:
        return refuse("INCOMPATIBLE_BASE_FEATURES")
    if candidate.get("builder_sha") and candidate["builder_sha"] != addition.builder_sha:
        return refuse("INCOMPATIBLE_BASE_FEATURES")
    if frame_sha256(base_rows) != quote.get("features_sha256"):
        return refuse("REFUSED_REPLAY")
    rows = base_rows[base_rows.race_id.astype(str) == race_id].sort_values("horse_number").copy()
    field = pd.DataFrame(quote["field"])
    if rows.empty or len(field) != len(rows):
        return refuse("FIELD_MISMATCH")
    if field.duplicated("horse_number").any() or field.duplicated("horse_id").any():
        return refuse("FIELD_MISMATCH")
    field = field.sort_values("horse_number")
    field_keys = list(zip(field.horse_id.astype(str), field.horse_number.astype(int)))
    row_keys = list(zip(rows.horse_id.astype(str), rows.horse_number.astype(int)))
    if field_keys != row_keys:
        return refuse("FIELD_MISMATCH")
    captured, post = aware_utc(quote["captured_at"]), aware_utc(quote["post_time"])
    official = aware_utc(quote["official_at"]) if quote.get("official_at") else None
    now = aware_utc(clock())
    if captured >= post or official is not None and official > captured or now < captured:
        return refuse("INVALID_QUOTE")
    if captured.astimezone(JST).date() != addition.day:
        return refuse("NO_MORNING_INPUT")
    if now >= post or (now - captured).total_seconds() > 30:
        return refuse("LATE_PREDICTION")
    expected_version = candidate.get("baseline_version", "mev-ens15-jrdb-v5")
    if quote.get("ensemble_version") != expected_version:
        return refuse("BASELINE_VERSION_CHANGED")
    price = pd.to_numeric(field.win_odds, errors="coerce").to_numpy(float)
    if not np.isfinite(price).all() or (price < 1).any():
        return refuse("INVALID_QUOTE")
    rows["odds"] = price
    rows["popularity"] = pd.to_numeric(
        field.get("popularity", pd.Series(np.nan, index=field.index)), errors="coerce"
    ).to_numpy()
    rows = market_structure(rows).reset_index(drop=True)
    extra = addition.frame[addition.frame.race_id.astype(str) == race_id].copy()
    extra_columns = [c for c in extra if c.startswith("jrdb179_")]
    if extra.duplicated(KEYS).any() or len(extra) != len(rows):
        return refuse("FIELD_MISMATCH")
    number_check = rows[KEYS + ["horse_number"]].merge(
        extra[KEYS + ["horse_number"]], on=KEYS, validate="one_to_one", suffixes=("_base", "_extra")
    )
    if len(number_check) != len(rows) or not number_check.horse_number_base.equals(
        number_check.horse_number_extra
    ):
        return refuse("FIELD_MISMATCH")
    extra = rows[KEYS].merge(
        extra[KEYS + extra_columns], on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    if (extra._merge != "both").any():
        return refuse("FIELD_MISMATCH")
    full = rows.copy()
    for column in extra_columns:
        full[column] = extra[column].to_numpy()
    try:
        v5 = _prediction(predict_v5, rows)
        saved = {int(p["horse_number"]): float(p["p_ens"]) for p in quote["pred"]}
        if set(saved) != set(rows.horse_number.astype(int)):
            return refuse("REFUSED_REPLAY")
        difference = float(np.max(np.abs(v5 - [saved[int(n)] for n in rows.horse_number])))
        result["baseline_replay_max_abs_diff"] = difference
        if difference > 1e-12:
            return refuse("REFUSED_REPLAY")
        baseline = _prediction(predict_b179, rows)
        prediction = _prediction(predict_candidate, full)
    except FileNotFoundError:
        return refuse("NO_MODEL")
    except (ContractError, ValueError, KeyError):
        return refuse("INVALID_PREDICTION")
    completed = aware_utc(clock())
    if completed >= post or (completed - captured).total_seconds() > 30 or completed < now:
        return refuse("LATE_PREDICTION")
    result.update(
        status="PREDICTED",
        reason="ok",
        eligible=True,
        computed_at=completed,
        captured_at=captured,
        post_time=post,
        race_date=addition.day.isoformat(),
        morning_freeze_sha=addition.semantic_sha,
        baseline_feature_contract_sha=baseline_feature_contract_sha,
        features_sha256=quote["features_sha256"],
        schema_sha=addition.schema_sha,
        model_hashes=candidate.get("model_hashes", {}),
        predictions={},
    )
    for label, probabilities in (("v5", v5), ("b179", baseline), ("candidate", prediction)):
        result["predictions"][label] = [
            {
                "horse_id": str(h),
                "horse_number": int(n),
                "p_raw": float(p),
                "p_normalized": float(p / probabilities.sum()),
                "odds": float(o),
                "ev": float(p * o),
            }
            for h, n, p, o in zip(
                rows.horse_id, rows.horse_number, probabilities, price, strict=True
            )
        ]
    return result


def save_shadow_record(store, record):
    path = f"shadow/{record['candidate_id']}/{record.get('race_date', 'unknown')}/{record['race_id']}.json"
    return store.write_json(path, record)


def load_quote_snapshots(engine, day):
    """Load only one day's original quote, not mutable result/price reconstructions."""
    from horseracing_db.models import DecisionQuote, Race

    day = dt.date.fromisoformat(str(day))
    columns = [
        DecisionQuote.decision_quote_id,
        DecisionQuote.race_id,
        Race.race_date,
        DecisionQuote.captured_at,
        DecisionQuote.official_at,
        DecisionQuote.post_time,
        DecisionQuote.ensemble_version,
        DecisionQuote.features_sha256,
        DecisionQuote.ensemble_manifest_sha256,
        DecisionQuote.field,
        DecisionQuote.pred,
    ]
    with engine.connect() as connection:
        with connection.begin():
            if connection.dialect.name == "postgresql":
                connection.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                )
            elif connection.dialect.name == "sqlite":
                connection.exec_driver_sql("PRAGMA query_only=ON")
            else:
                raise ContractError("unsupported read-only database")
            rows = (
                connection.execute(
                    select(*columns)
                    .join(Race, Race.race_id == DecisionQuote.race_id)
                    .where(Race.race_date == day)
                    .order_by(DecisionQuote.race_id)
                )
                .mappings()
                .all()
            )
            result = []
            for row in rows:
                item = dict(row)
                item["decision_quote_id"] = str(item["decision_quote_id"])
                item["race_date"] = str(item["race_date"])
                result.append(item)
            return result


def shadow_watch(
    *,
    engine,
    day,
    candidate,
    store,
    evaluate,
    clock=lambda: dt.datetime.now(dt.UTC),
    poll_seconds=1.0,
    sleep=time.sleep,
):
    """Manually started observer; no requests to the provider and no retries of a quote."""
    day = dt.date.fromisoformat(str(day))
    if day.isoformat() not in candidate.get("horizon_dates", []):
        raise ContractError("day is outside frozen horizon")
    existing = store.path(f"shadow/{candidate['candidate_id']}/{day.isoformat()}")
    seen = {str(store.read_json(p)["decision_quote_id"]) for p in existing.glob("*.json")}
    records = []
    end = dt.datetime.combine(day, dt.time(19), JST).astimezone(dt.UTC)
    while aware_utc(clock()) < end:
        for quote in load_quote_snapshots(engine, day):
            key = str(quote["decision_quote_id"])
            if key in seen:
                continue
            seen.add(key)
            record = evaluate(quote)
            record.setdefault("race_date", day.isoformat())
            save_shadow_record(store, record)
            records.append(record)
        sleep(poll_seconds)
    return {
        "day": day.isoformat(),
        "observed_quotes": len(seen),
        "records": len(records),
        "formal_display_eligibility": False,
    }


def horizon_report(candidate, records, *, now):
    dates = candidate["horizon_dates"]
    by_day = {day: {"observed": 0, "eligible": 0} for day in dates}
    keys = set()
    for record in records:
        day = record.get("race_date")
        if day not in by_day:
            raise ContractError("record outside frozen horizon")
        key = (day, record.get("race_id"))
        if (
            key in keys
            or record.get("candidate_id", candidate["candidate_id"]) != candidate["candidate_id"]
        ):
            raise ContractError("duplicate or foreign candidate record")
        keys.add(key)
        by_day[day]["observed"] += 1
        by_day[day]["eligible"] += bool(record.get("eligible"))
    ended = aware_utc(now).astimezone(JST).date() > dt.date.fromisoformat(dates[-1])
    return {
        "status": "HORIZON_ENDED" if ended else "PENDING_HORIZON",
        "scheduled_dates": dates,
        "days": by_day,
        "formal_display_eligibility": False,
    }


def handoff_payload(candidate, records, *, settlement=None, now):
    horizon = horizon_report(candidate, records, now=now)
    return {
        "status": "PENDING_HORIZON"
        if horizon["status"] == "PENDING_HORIZON"
        else (settlement or {}).get("status", "INSUFFICIENT"),
        "schema_version": "179-handoff-v1",
        "candidate_id": candidate["candidate_id"],
        "candidate_sha": candidate.get("candidate_sha"),
        "horizon": horizon,
        "records_sha": identity_sha(records),
        "settlement": settlement,
        "formal_display_eligibility": False,
        "compatibility_gaps": [
            "175 accepts only the original feature input contract",
            "research sidecars do not establish the formal display update evidence",
        ],
    }
