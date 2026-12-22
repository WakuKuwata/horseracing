"""Pure guards for the new two-snapshot research decision; no DB, clock, or fitting."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import re

RECIPE = "highhit_forward_decision_v1"
JST = dt.timezone(dt.timedelta(hours=9))
MARGIN_SECONDS = 300
MAX_AGE_SECONDS = 1800
MAX_CLOCK_SKEW_SECONDS = 5
PRESTART_STATUSES = frozenset({"scheduled", "pending", "not_started", "pre_race", "upcoming"})
RACE_STATIC = ("race_date", "post_time", "venue_code", "distance", "track_type", "going",
               "weather", "race_class", "race_number", "prize_money")
HORSE_STATIC = ("horse_id", "horse_number", "age", "sex", "frame", "jockey_id", "trainer_id", "jockey_weight",
                "weight", "weight_diff")
HORSE_ATTRIBUTES = ("horse_id", "sire_name", "dam_name", "damsire_name", "sire_id", "dam_id", "damsire_id",
                    "owner_name", "breeder_name", "sire_line", "damsire_line")
WEIGHT_MASK = ("weight", "weight_diff", "carried_weight_ratio")


def encode(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, dt.datetime):
        return aware(value).isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return format(value.normalize(), "f")
    if isinstance(value, float):
        if math.isinf(value):
            raise ValueError("infinite_value")
        return None if math.isnan(value) else value
    if isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "item"):
        return encode(value.item())
    return str(value)


def digest(value):
    body = json.dumps(encode(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def aware(value):
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value)
    if not isinstance(value, dt.datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("aware_clock_required")
    return value.astimezone(dt.timezone.utc)


def day_is_today(day, now):
    if day != aware(now).astimezone(JST).date():
        raise ValueError("only_actual_jst_today_supported")


def field(entries):
    result = []
    for row in entries:
        if row.get("entry_status") != "started":
            continue
        hid, number = row.get("horse_id"), row.get("horse_number")
        if not isinstance(hid, str) or not hid or isinstance(number, bool):
            raise ValueError("invalid_started_identity")
        if number is None or not 1 <= int(number) <= 99 or int(number) != number:
            raise ValueError("invalid_horse_number")
        result.append((hid, int(number)))
    if len(result) < 5 or len({h for h, _ in result}) != len(result) or len({n for _, n in result}) != len(result):
        raise ValueError("invalid_started_field")
    return sorted(result)


def static_digest(race, entries, horse_attributes=()):
    selected = sorted((r for r in entries if r.get("entry_status") == "started"), key=lambda r: r["horse_id"])
    return digest({"race": {k: race.get(k) for k in RACE_STATIC},
                   "entries": [{k: r.get(k) for k in HORSE_STATIC} for r in selected],
                   "horse_attributes": [{k: r.get(k) for k in HORSE_ATTRIBUTES}
                                         for r in sorted(horse_attributes, key=lambda x: x["horse_id"])]})


def finite_number(value, minimum=0):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() and number >= minimum else None


def prior_dates(bundle, member_metadata, stage, day):
    dates = [bundle["train_through"], bundle["coefficient_train_through"], stage["fit_through"]]
    for meta in member_metadata.values():
        dates += [meta["train_through"], meta["coefficient_train_through"]]
        dates += list(metadata_cutoffs(meta).values())
    if any(dt.date.fromisoformat(x) >= day for x in dates):
        raise ValueError("model_or_coefficient_cutoff_not_prior")
    if int(stage["year"]) != day.year or stage["fallback"]:
        raise ValueError("stage_year_or_fallback_invalid")
    if {int(m["correction"]["valid_year"]) for m in bundle["members"]} != {day.year}:
        raise ValueError("coefficient_year_mismatch")


def metadata_cutoffs(value, prefix=""):
    keys = {"train_through", "model_fit_through", "coefficient_train_through", "fit_through",
            "oof_pred_through", "te_fit_through", "target_encode_fit_through", "calib_through"}
    result = {}
    if isinstance(value, dict):
        for k, v in value.items():
            name = f"{prefix}.{k}" if prefix else k
            if k in keys and isinstance(v, str):
                result[name] = v
            result.update(metadata_cutoffs(v, name))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            result.update(metadata_cutoffs(v, f"{prefix}[{i}]"))
    return result


def clock_reasons(host_before, host_after, db_wall, *, db_begin=None):
    before, after, db = aware(host_before), aware(host_after), aware(db_wall)
    result = []
    if after < before:
        result.append("host_clock_reversal")
    tolerance = dt.timedelta(seconds=MAX_CLOCK_SKEW_SECONDS)
    if db < before-tolerance or db > after+tolerance:
        result.append("database_host_clock_skew")
    if db_begin is not None and aware(db_begin) > db+tolerance:
        result.append("database_clock_reversal")
    return result


def status_reason(race):
    value = race.get("race_status")
    if value is None or str(value).strip().lower() in {"", "unknown"}:
        return None  # An exact, zero target-result presence count is separately mandatory.
    return None if str(value).strip().lower() in PRESTART_STATUSES else "race_not_confirmed_prestart"


def validate_heads(rows):
    if not rows:
        raise ValueError("empty_predictions")
    sums = [0., 0., 0.]
    for row in rows:
        values = [finite_number(row[k]) for k in ("p_win", "p_top2", "p_top3")]
        if any(v is None or v > 1 for v in values) or not values[0] <= values[1] <= values[2]:
            raise ValueError("invalid_prediction_heads")
        sums = [x + float(y) for x, y in zip(sums, values)]
        expected = values[1] if len(rows) <= 7 else values[2]
        if abs(float(expected)-float(row["p_place"])) > 1e-12:
            raise ValueError("wrong_place_head_for_field_size")
    if any(abs(x-k) > 1e-8 for x, k in zip(sums, (1, 2, 3))):
        raise ValueError("prediction_head_sums")


def decision_reasons(first_race, first_entries, race, entries, provenance, *, ready, decision, result_presence_count,
                     first_horse_attributes=(), horse_attributes=()):
    """Check clocks/identity/quotes with both pieces of information already known."""
    reasons = []
    now, p_ready = aware(decision), aware(ready)
    if not re.fullmatch(r"[0-9]{12}", race.get("race_id", "")):
        reasons.append("invalid_race_id")
    status = status_reason(race)
    if status:
        reasons.append(status)
    if type(result_presence_count) is not int or result_presence_count != 0:
        reasons.append("target_results_present_or_presence_unknown")
    if p_ready > now:
        reasons.append("forecast_not_ready_at_decision")
    try:
        post = aware(race["post_time"])
        if (post-now).total_seconds() <= MARGIN_SECONDS:
            reasons.append("post_not_more_than_five_minutes_ahead")
    except (KeyError, TypeError, ValueError):
        reasons.append("post_time_missing_or_invalid")
    try:
        if field(first_entries) != field(entries):
            reasons.append("started_field_changed")
    except (KeyError, TypeError, ValueError):
        reasons.append("invalid_started_field")
    if static_digest(first_race, first_entries, first_horse_attributes) != static_digest(race, entries, horse_attributes):
        reasons.append("model_static_inputs_changed")
    for kind in ("win", "place"):
        observed, official = race.get(kind+"_odds_observed_at"), race.get(kind+"_odds_official_at")
        try:
            obs, off = aware(observed), aware(official)
            if off > obs or not 0 <= (now-obs).total_seconds() <= MAX_AGE_SECONDS or not 0 <= (now-off).total_seconds() <= MAX_AGE_SECONDS:
                reasons.append(kind+"_price_not_fresh")
        except (TypeError, ValueError):
            reasons.append(kind+"_price_clock_missing")
        group = [p for p in provenance if p.get("field_group") == kind+"_odds"]
        if len(group) != 1 or encode(group[0].get("observed_at")) != encode(observed) or encode(group[0].get("official_at")) != encode(official):
            reasons.append(kind+"_price_provenance_mismatch")
    try:
        pool_gap = abs((aware(race["win_odds_observed_at"])-aware(race["place_odds_observed_at"])).total_seconds())
        if pool_gap > MAX_AGE_SECONDS:
            reasons.append("price_pool_observation_gap_too_large")
    except (KeyError, TypeError, ValueError):
        reasons.append("price_pool_observation_gap_unknown")
    started = [e for e in entries if e.get("entry_status") == "started"]
    for e in started:
        win = finite_number(e.get("odds"), 1)
        low, high = finite_number(e.get("place_odds_low"), 1), finite_number(e.get("place_odds_high"), 1)
        if win is None:
            reasons.append("win_price_incomplete")
        if low is None or high is None or high < low:
            reasons.append("place_price_incomplete")
    return sorted(set(reasons))


def completion_status(candidate, *, status_completed_at, post_time):
    """One later receipt witnesses the actual status-file publication; no recursive sealing."""
    reasons = list(candidate["reasons"])
    if post_time is None or aware(status_completed_at) >= aware(post_time):
        reasons.append("status_preserved_after_post")
    return {"eligible": not reasons, "reasons": sorted(set(reasons)),
            "status_completed_at": aware(status_completed_at),
            "completion_receipt_required": True,
            "receipt_is_later_evidence_of_status_publication_not_a_backdated_decision": True}


def guard_sql(statement, parameters, day):
    """The history result SELECT must visibly bind a strictly earlier date; no result probe."""
    text = " ".join(statement.lower().split())
    if ";" in text:
        raise ValueError("multiple_statements_forbidden")
    if re.search(r"\b(insert|update|delete|merge|create|drop|alter|truncate|copy|call|do)\b", text):
        raise ValueError("database_mutation_forbidden")
    if re.search(r"\b(official_win_payouts|exotic_odds)\b", text):
        raise ValueError("payout_select_forbidden")
    if re.search(r"\brace_results\b", text):
        if text == "select count(*) from race_results where race_id=%(rid)s":
            if (not isinstance(parameters, dict) or set(parameters) != {"rid"}
                    or re.fullmatch(r"[0-9]{12}", str(parameters["rid"])) is None):
                raise ValueError("invalid_target_result_presence_guard")
            return
        if re.search(r"\b(or|union|intersect|except|exists)\b", text) or text.count("select ") != 1:
            raise ValueError("complex_result_query_forbidden")
        match = re.search(r"races\.race_date\s*<=\s*%\(([a-z0-9_]+)\)s", text)
        if match is None or not isinstance(parameters, dict):
            raise ValueError("result_select_without_prior_date_bound")
        cutoff = parameters.get(match.group(1))
        if not isinstance(cutoff, dt.date) or isinstance(cutoff, dt.datetime) or cutoff >= day:
            raise ValueError("target_day_results_forbidden")
    allowed = text.startswith(("select ", "show ", "set transaction read only"))
    if not allowed:
        raise ValueError("non_readonly_statement_forbidden")
