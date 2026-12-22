"""Read purchase candidates from the saved forecasts and odds for each slot."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from horseracing_eval import source_exclusive180 as C
from horseracing_eval import market_mix, stable_slots
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import body_weight_forecast, queries
from .deps import get_session
from .market_ev import MARKET_EV_THRESHOLD
from .source_exclusive180 import (
    ROOT, ExclusiveSourceInfo, SourceMarketEvAvailable, SourceMarketEvResponse,
    SourceMarketEvUnavailable,
)


router = APIRouter()
JST = dt.timezone(dt.timedelta(hours=9))
OFFSETS = (("t90", 90), ("t60", 60), ("t30", 30), ("t15", 15), ("t5", 5))
SlotName = Literal["ten_am", "t90", "t60", "t30", "t15", "t5"]
SlotStatus = Literal["pending", "not_applicable", "unavailable", "available", "historical"]
_RACE_ID = re.compile(r"[0-9]{12}")
_HORSE_ID = re.compile(r"[0-9]{10}")
T90_PLACE_MINIMUM_PROBABILITY = 0.45
T90_PLACE_THRESHOLD = 1.05
T90_PLACE_ODDS_RANGE_WEIGHT = 0.25
WIN_RANK_OFFSET = 15
WIN_RANK_MIN_EXPECTED_RETURN = 1.20
WIN_RANK_MAX_MODEL_RANK = 3
WIN_RANK_MIN_POPULARITY_GAP = 3


class PurchaseCandidate(BaseModel):
    horse_id: str
    horse_number: int
    morning_rank: int | None
    win_probability: float
    official_win_odds: float
    estimated_payout_yen: float | None
    score: float
    threshold: float
    place_expected_return_low: float | None = None
    place_expected_return_high: float | None = None


class PlacePurchaseCandidate(BaseModel):
    horse_id: str
    horse_number: int
    place_probability: float
    official_place_low: float
    official_place_high: float
    score: float


class PlacePurchaseSelection(BaseModel):
    status: Literal["evaluated", "odds_unavailable", "unsupported_field", "outside_slot"]
    candidate: PlacePurchaseCandidate | None = None
    minimum_probability: float = T90_PLACE_MINIMUM_PROBABILITY
    threshold: float = T90_PLACE_THRESHOLD
    odds_range_weight: float = T90_PLACE_ODDS_RANGE_WEIGHT


class PurchaseCandidateSlot(BaseModel):
    slot: SlotName
    status: SlotStatus
    reason: str | None
    official_at: dt.datetime | None
    observed_at: dt.datetime | None
    decided_at: dt.datetime | None
    candidates: list[PurchaseCandidate]
    model_version: str | None = None
    forecast_as_of: dt.datetime | None = None
    decision_sha: str | None = None
    place_selection: PlacePurchaseSelection | None = None


class WinRankCandidate(BaseModel):
    horse_id: str
    horse_number: int
    win_probability: float
    official_win_odds: float
    expected_return: float
    model_rank: int
    market_rank: int


class WinRankSelection(BaseModel):
    status: Literal["pending", "unavailable", "evaluated", "expired"]
    reason: str | None = None
    expires_at: dt.datetime | None = None
    observed_at: dt.datetime | None = None
    decided_at: dt.datetime | None = None
    candidates: list[WinRankCandidate]


class WinRankDayItem(BaseModel):
    race_id: str
    expires_at: dt.datetime
    horse_numbers: list[int]


class WinRankDay(BaseModel):
    date: dt.date
    items: list[WinRankDayItem]


class RacePurchaseCandidates(BaseModel):
    race_id: str
    slots: list[PurchaseCandidateSlot]
    market_ev: SourceMarketEvResponse | None = None
    win_rank_selection: WinRankSelection | None = None


def _verify(condition):
    if not condition:
        raise ValueError("PURCHASE_CANDIDATE_EVIDENCE_INVALID")


def _sealed(path, key, expected_sha=None):
    _verify(not any(part.is_symlink() for part in (path, *path.parents)))
    raw = path.read_bytes()
    if expected_sha is not None:
        _verify(hashlib.sha256(raw).hexdigest() == expected_sha)
    obj = json.loads(raw)
    _verify(isinstance(obj, dict) and obj[key] == C.digest({k: v for k, v in obj.items() if k != key}))
    return obj


def _time(value):
    result = dt.datetime.fromisoformat(value)
    _verify(result.utcoffset() is not None)
    return result


def _number(value, low, high=math.inf):
    _verify(type(value) in (int, float) and math.isfinite(value) and low <= value <= high)
    return float(value)


def _field(rows):
    field = {}
    for row in rows:
        horse, number = row["horse_id"], row["horse_number"]
        _verify(isinstance(horse, str) and _HORSE_ID.fullmatch(horse) and type(number) is int
                and 1 <= number <= 18 and (horse, number) not in field)
        field[horse, number] = row
    _verify(len({horse for horse, _ in field}) == len({number for _, number in field}) == len(field))
    return field


def _official_quote_rows(quote, day, rid):
    _verify(quote["race_id"] == rid and quote["race_date"] == day.isoformat()
            and quote["source"] == "jra_official" and quote["kind"] == "win_place_odds"
            and quote["source_contract_version"] == C.VERSION and quote["source_contract_sha"] == C.CONTRACT_SHA)
    official, observed, post = (_time(quote[key]) for key in ("official_at", "observed_at", "scheduled_post_at"))
    _verify(official.astimezone(JST).date() == post.astimezone(JST).date() == day and official <= observed < post)
    active = {}
    for key, row in _field(quote["rows"]).items():
        values = row["values"]
        state = values["entry_status"]
        _verify(state in {"started", "cancelled", "excluded"})
        if state == "started":
            active[key] = values
    _verify(len(active) >= 2)
    return official, observed, post, active


def _official_quote(quote, day, rid):
    official, observed, post, rows = _official_quote_rows(quote, day, rid)
    return official, observed, post, {key: _number(values["win_odds"], 1) for key, values in rows.items()}


def _candidate(key, probability, odds, score, threshold, rank=None, payout=None):
    return PurchaseCandidate(horse_id=key[0], horse_number=key[1], morning_rank=rank,
                             win_probability=probability, official_win_odds=odds, score=score,
                             threshold=threshold, estimated_payout_yen=None if payout is None else 100 * payout)


def _morning(path, day, rid, now):
    saved = _sealed(path, "decision_sha")
    version = saved["schema_version"]
    _verify(saved["status"] == "PUBLISHED" and version in {"jrdb-10am-purchase-v2", "jrdb-10am-purchase-v3"}
            and saved["race_id"] == rid and saved["race_date"] == day.isoformat())
    quote = saved["official_quote"]
    official, observed, post, active = _official_quote(quote, day, rid)
    nominal = dt.datetime.combine(day, dt.time(10), JST)
    published = _time(saved["published_at"])
    if version == "jrdb-10am-purchase-v2":
        _verify(official == nominal and observed < nominal + dt.timedelta(minutes=4)
                and published < nominal + dt.timedelta(minutes=8))
    else:
        timing = saved["quote_timing"]
        _verify(_time(timing["nominal_time"]) == nominal and _time(timing["official_at"]) == official
                and _time(timing["observed_at"]) == observed
                and timing["status"] == ("EXACT_10AM" if official == nominal else "AROUND_10AM"))
    _verify(nominal == _time(saved["nominal_time"]) and _time(saved["scheduled_post_at"]) == post
            and dt.timedelta(minutes=90) <= post - nominal <= dt.timedelta(minutes=510)
            and nominal <= observed < nominal + dt.timedelta(minutes=8)
            and dt.timedelta(0) <= observed - official <= dt.timedelta(minutes=5)
            and observed == _time(saved["prediction_as_of"])
            and quote["win_odds_receipt_sha"] in saved["official_receipt_shas"]
            and observed <= _time(saved["computation_started_at"]) <= published <= now
            and published < min(post, nominal + dt.timedelta(minutes=30)))
    field = _field(saved["starters"])
    rule = saved["purchase_rule"]
    _verify(field.keys() == active.keys() and rule["comparison"] == "strictly_greater_than"
            and rule["popularity"] == "official_10am_win_odds_ascending_minimum_rank_on_ties")
    candidates = []
    for key, row in field.items():
        odds = active[key]
        rank = 1 + sum(price < odds for price in active.values())
        limit = _number(rule["longshot_threshold"] if rank >= rule["longshot_rank_inclusive"] else rule["default_threshold"], 1)
        p, payout = _number(row["p_win"], 0, 1), _number(row["predicted_payout_multiplier"], 1)
        score = _number(row["purchase_score"], 0)
        _verify(row["odds"] == odds and rank == row["morning_rank"] and limit == row["purchase_threshold"]
                and math.isclose(score, p * payout, abs_tol=1e-12, rel_tol=0) and row["selected"] is (score > limit))
        if row["selected"]:
            candidates.append(_candidate(key, p, odds, score, limit, rank, payout))
    return official, observed, published, post, active, candidates


def _standard(directory, day, rid, offset, now):
    receipt_path = directory / "compute-receipt.json"
    marker = _sealed(directory / "compute-receipt.committed.json", "commit_sha")
    receipt = _sealed(receipt_path, "receipt_sha", marker["receipt_file_sha"])
    qref = receipt["official_win_place_snapshot"]
    quote_path = directory / "official-win-place-odds.json"
    quote = _sealed(quote_path, "quote_sha", qref["file_sha"])
    _verify(marker["kind"] == "SOURCE_EXCLUSIVE180_COMMIT_V1" and marker["status"] == "COMMITTED"
            and receipt["kind"] == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1" and receipt["status"] == "PREPARED"
            and marker["race_id"] == receipt["race_id"] == rid and receipt["race_date"] == day.isoformat()
            and marker["receipt_path"] == str(receipt_path) and marker["receipt_sha"] == receipt["receipt_sha"]
            and marker["run_id"] == receipt["run_id"] and marker["model_version"] == receipt["model_version"]
            and receipt["model_version"] in C.MODEL_VERSIONS.values()
            and receipt["source_contract_version"] == marker["source_contract_version"] == C.VERSION
            and receipt["source_contract_sha"] == marker["source_contract_sha"] == C.CONTRACT_SHA
            and qref["status"] == "CAPTURED" and qref["path"] == str(quote_path) and qref["quote_sha"] == quote["quote_sha"]
            and quote["event_key"] == directory.name and quote["nominal_offset_minutes"] == offset
            and quote["win_odds_receipt_sha"] in receipt["official_receipt_shas"])
    official, observed, post, active = _official_quote(quote, day, rid)
    decided = _time(marker["committed_at"])
    _verify(post == _time(receipt["projection_audit"]["post_times"][rid])
            and observed <= _time(qref["available_at"]) <= _time(receipt["computed_at"]) <= decided <= now and decided < post)
    predictions, field = _field(receipt["predictions"]), _field(receipt["field"])
    _verify(predictions.keys() == field.keys() == active.keys() and marker["written"] == len(active))
    candidates = []
    for key, row in predictions.items():
        p, odds = _number(row["p_raw"], 0, 1), active[key]
        score = _number(row["expected_return"], 0)
        _verify(row["race_id"] == rid and row["race_date"] == day.isoformat() and row["odds"] == field[key]["odds_used"] == odds
                and math.isclose(score, p * odds, abs_tol=1e-12, rel_tol=0))
        if score > MARKET_EV_THRESHOLD:
            candidates.append(_candidate(key, p, odds, score, MARKET_EV_THRESHOLD))
    return official, observed, decided, post, active, candidates


def _empty(slot, status, reason=None):
    return PurchaseCandidateSlot(slot=slot, status=status, reason=reason, official_at=None, observed_at=None, decided_at=None, candidates=[])


def _record(slot, record, race, now, current, has_results, **proof):
    official, observed, decided, post, active, candidates = record
    if has_results or now >= (race.post_time or post):
        reason = "race_started"
    elif active.keys() != current.keys():
        reason = "field_changed"
    elif race.post_time and race.post_time != post:
        reason = "post_time_changed"
    elif race.win_odds_observed_at and race.win_odds_observed_at > observed and any(
        current[key] is not None and float(current[key]) != odds for key, odds in active.items()
    ):
        reason = "odds_changed"
    else:
        reason = None
    return PurchaseCandidateSlot(slot=slot, status="historical" if reason else "available", reason=reason,
                                 official_at=official, observed_at=observed, decided_at=decided, candidates=candidates,
                                 **proof)


def _morning_state(root, race, now):
    day, rid = race.race_date, race.race_id
    nominal = dt.datetime.combine(day, dt.time(10), JST)
    try:
        release = _sealed(ROOT / "artifacts/sk-10am-purchase-live/release.json", "release_sha")
        if release["status"] != "ACTIVE" or not release["first_day"] <= day.isoformat() <= release["last_day"]:
            return _empty("ten_am", "not_applicable", "morning_not_configured")
        report_path = root / "automatic1000/status.json"
        if report_path.is_file():
            report = _sealed(report_path, "status_sha")
            _verify(report["day"] == day.isoformat())
            item = report["race_results"].get(rid, {})
            state = item.get("status", "")
            if state in {"POST_OUTSIDE_TRAINING_WINDOW", "NON_FLAT_RACE"}:
                return _empty("ten_am", "not_applicable", "outside_morning_scope")
            if state.startswith(("ODDS_", "EXACT_QUOTE_UNAVAILABLE", "MORNING_QUOTE_UNAVAILABLE", "OFFICIAL_COLLECTION_REFUSED")):
                return _empty("ten_am", "unavailable", "official_odds_unavailable")
            if state in {"PREDICTION_UNAVAILABLE", "EXACT_QUOTE_CAPTURED", "MORNING_QUOTE_CAPTURED"}:
                return _empty("ten_am", "unavailable", "prediction_unavailable")
    except FileNotFoundError:
        return _empty("ten_am", "not_applicable", "morning_not_configured")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return _empty("ten_am", "unavailable", "evidence_invalid")
    if race.track_type == "障" or race.post_time and not dt.timedelta(minutes=90) <= race.post_time - nominal <= dt.timedelta(minutes=510):
        return _empty("ten_am", "not_applicable", "outside_morning_scope")
    if now < nominal + dt.timedelta(minutes=30):
        return _empty("ten_am", "pending")
    return _empty("ten_am", "unavailable", "no_saved_decision")


def _standard_state(slot, race, now, offset, events):
    if any((event / "official-win-place-odds.json").is_file() for event in events):
        return _empty(slot, "unavailable", "prediction_unavailable")
    if events:
        return _empty(slot, "unavailable", "official_odds_unavailable")
    if race.post_time and now < race.post_time - dt.timedelta(minutes=offset):
        return _empty(slot, "pending")
    return _empty(slot, "unavailable", "no_saved_decision")


def _events(root, rid, offset):
    pattern = re.compile(rf"prediction-{rid}-[0-9a-f]{{10}}-{offset}")
    return [
        path for path in (root / "automatic184").glob(f"prediction-{rid}-*-{offset}")
        if pattern.fullmatch(path.name)
    ]


def _stable_record(root, race, offset, now):
    day, rid = race.race_date, race.race_id
    events = [root / "automatic1000/races" / rid] if offset is None else _events(root, rid, offset)
    records, invalid = [], False
    for event in events:
        try:
            records.append(stable_slots.read_decision(ROOT, event / stable_slots.DECISION, day, rid, offset, now=now))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            invalid = True
    if records:
        return max(records, key=lambda item: _time(item["decided_at"])), None
    return None, "evidence_invalid" if invalid else "no_saved_decision"


def _win_rank_candidates(rows):
    candidates = []
    for row in rows:
        if row["win_expected_return"] <= WIN_RANK_MIN_EXPECTED_RETURN:
            continue
        probability, odds = row["win_probability"], row["official_win_odds"]
        model_rank = 1 + sum(other["win_probability"] > probability for other in rows)
        market_rank = 1 + sum(other["official_win_odds"] < odds for other in rows)
        if model_rank <= WIN_RANK_MAX_MODEL_RANK and market_rank - model_rank >= WIN_RANK_MIN_POPULARITY_GAP:
            candidates.append(WinRankCandidate(
                horse_id=row["horse_id"], horse_number=row["horse_number"], win_probability=probability,
                official_win_odds=odds, expected_return=row["win_expected_return"],
                model_rank=model_rank, market_rank=market_rank,
            ))
    return sorted(candidates, key=lambda horse: (horse.model_rank, horse.horse_number))


def _win_rank_window(race):
    post = race.post_time
    if post is None or race.track_type not in {"芝", "ダ", "ダート"}:
        return None
    return (
        post - dt.timedelta(minutes=WIN_RANK_OFFSET),
        post - dt.timedelta(minutes=stable_slots.NEXT_OFFSET[WIN_RANK_OFFSET]),
    )


def read_win_rank_selection(race, current, has_results, *, now):
    window = _win_rank_window(race)
    if window is None:
        return WinRankSelection(status="unavailable", reason="outside_scope", candidates=[])
    nominal, expires = window
    if has_results or now >= expires:
        return WinRankSelection(status="expired", candidates=[])
    if now < nominal:
        return WinRankSelection(status="pending", candidates=[])
    day_root = ROOT / "artifacts/source-exclusive180/service" / race.race_date.isoformat()
    receipt, reason = _stable_record(day_root, race, WIN_RANK_OFFSET, now)
    if receipt is None:
        return WinRankSelection(status="unavailable", reason=reason, candidates=[])
    observed, decided, post = map(_time, (receipt["observed_at"], receipt["decided_at"], receipt["post_at"]))
    prices = {(row["horse_id"], row["horse_number"]): row["official_win_odds"] for row in receipt["rows"]}
    if post != race.post_time or not nominal <= observed <= decided < expires:
        reason = "post_time_changed" if post != race.post_time else "outside_slot"
    elif prices.keys() != current.keys():
        reason = "field_changed"
    elif race.win_odds_observed_at and race.win_odds_observed_at > observed and any(
        current[key] is None or float(current[key]) != price for key, price in prices.items()
    ):
        reason = "odds_changed"
    else:
        return WinRankSelection(
            status="evaluated", expires_at=expires, observed_at=observed, decided_at=decided,
            candidates=_win_rank_candidates(receipt["rows"]),
        )
    return WinRankSelection(status="unavailable", reason=reason, candidates=[])


def active_market_slot(race, *, now):
    """Return the newest stable receipt after the first covered nominal time."""
    active = stable_slots.active_from(ROOT, now=now)
    day, rid = race.race_date, race.race_id
    root = ROOT / "artifacts/source-exclusive180/service" / day.isoformat()
    offsets = [
        offset for offset in (None, *stable_slots.OFFSETS)
        if stable_slots.enabled_for(day, race.post_time, offset, active)
        and stable_slots.nominal_time(day, race.post_time, offset) <= now
        and (offset is not None or _is_morning_race(race))
    ]
    records = [value for offset in offsets if (value := _stable_record(root, race, offset, now)[0]) is not None]
    return bool(offsets), max(records, key=lambda r: _time(r["observed_at"]), default=None)


def _market_view(race, current, *, now):
    applicable, receipt = active_market_slot(race, now=now)
    if not applicable:
        return None
    reason = None
    if receipt is None or _time(receipt["post_at"]) != race.post_time:
        reason = "not_computed"
    elif {(r["horse_id"], r["horse_number"]) for r in receipt["rows"]} != current.keys():
        reason = "field_changed"
    if reason is not None:
        return SourceMarketEvUnavailable(
            status="unavailable", race_id=race.race_id, reason=reason,
            threshold=MARKET_EV_THRESHOLD, source=ExclusiveSourceInfo(status="unavailable"),
        )
    receipt, weighed = body_weight_forecast.overlay(ROOT, race, receipt, now=now)
    observed = _time(receipt["observed_at"])
    changed = bool(race.win_odds_observed_at and race.win_odds_observed_at > observed and any(
        current[row["horse_id"], row["horse_number"]] is not None
        and float(current[row["horse_id"], row["horse_number"]]) != row["official_win_odds"]
        for row in receipt["rows"]
    ))
    version = receipt["model_version"]
    return SourceMarketEvAvailable(
        status="available", race_id=race.race_id, model_version=version,
        logic_version=f"jrdb-stable-slot-v1;{receipt['slot']};oddsobs=quote" + (f";bodyweight={weighed}" if weighed else ""),
        computed_at=_time(receipt["decided_at"]), odds_observed_at=observed,
        odds_changed_after_compute=changed, result_pending_at_compute=True, threshold=MARKET_EV_THRESHOLD,
        is_pseudo=True, mix={"status": "unavailable", "reason": "disabled", "threshold": market_mix.MIX_EV_THRESHOLD},
        independent_heads={"status": "available", "model_version": version, "reason": None},
        horses=[
            {"horse_id": r["horse_id"], "horse_number": r["horse_number"],
             "expected_return": r["win_expected_return"], "odds_used": r["official_win_odds"],
             "exceeds_threshold": r["win_expected_return"] > MARKET_EV_THRESHOLD,
             "expected_return_mix": None, "exceeds_mix_threshold": None,
             "top2_prob": r["top2_probability"], "top3_prob": r["top3_probability"]}
            for r in receipt["rows"]
        ],
        source=ExclusiveSourceInfo(status="exclusive", effective_model_version=version),
    )


def _is_morning_race(race):
    return (
        race.track_type in {"芝", "ダ", "ダート"}
        and race.post_time is not None
        and dt.timedelta(minutes=90) <= race.post_time - stable_slots.nominal_time(race.race_date, None, None)
        <= dt.timedelta(minutes=510)
    )


def _t90_place_selection(rows, *, decided, post):
    """Apply the fixed 90-minute display rule to verified, full-field place prices."""
    if decided >= post - dt.timedelta(minutes=stable_slots.NEXT_OFFSET[90]):
        return PlacePurchaseSelection(status="outside_slot")
    if not rows or any(row["place_probability"] is None for row in rows):
        return PlacePurchaseSelection(status="unsupported_field")
    if any(row["official_place_low"] is None or row["official_place_high"] is None for row in rows):
        return PlacePurchaseSelection(status="odds_unavailable")
    candidates = []
    for row in rows:
        p, low, high = row["place_probability"], row["official_place_low"], row["official_place_high"]
        if p < T90_PLACE_MINIMUM_PROBABILITY:
            continue
        price = low + T90_PLACE_ODDS_RANGE_WEIGHT * (high - low)
        # The offline ROI replay rounds the product before the strict comparison.
        score = round(p * price, 12)
        if score > T90_PLACE_THRESHOLD:
            candidates.append(PlacePurchaseCandidate(
                horse_id=row["horse_id"], horse_number=row["horse_number"],
                place_probability=p, official_place_low=low, official_place_high=high, score=score,
            ))
    selected = min(candidates, key=lambda row: (-row.score, -row.place_probability, row.horse_number), default=None)
    return PlacePurchaseSelection(status="evaluated", candidate=selected)


def _stable_slot(name, offset, root, race, current, has_results, now):
    if offset is None and not _is_morning_race(race):
        return _empty(name, "not_applicable", "outside_morning_scope")
    nominal = stable_slots.nominal_time(race.race_date, race.post_time, offset)
    if now < nominal:
        return _empty(name, "pending")
    value, reason = _stable_record(root, race, offset, now)
    if value is None:
        if reason != "evidence_invalid" and offset is None:
            prior_state = _morning_state(root, race, now)
            if prior_state.status in {"not_applicable", "pending"} or prior_state.reason != "no_saved_decision":
                return prior_state
        if reason != "evidence_invalid" and offset is not None:
            events = _events(root, race.race_id, offset)
            return _standard_state(name, race, now, offset, events)
        return _empty(name, "unavailable", reason)
    priced = {(r["horse_id"], r["horse_number"]): r["official_win_odds"] for r in value["rows"]}
    candidates = [
        PurchaseCandidate(
            horse_id=row["horse_id"], horse_number=row["horse_number"], morning_rank=row["morning_rank"],
            win_probability=row["win_probability"], official_win_odds=row["official_win_odds"],
            estimated_payout_yen=None, score=row["win_expected_return"], threshold=row["threshold"],
            place_expected_return_low=row["place_expected_return_low"],
            place_expected_return_high=row["place_expected_return_high"],
        )
        for row in value["rows"] if row["selected"]
    ]
    record = (*map(_time, (value["official_at"], value["observed_at"], value["decided_at"], value["post_at"])),
              priced, candidates)
    place = _t90_place_selection(value["rows"], decided=record[2], post=record[3]) if offset == 90 else None
    return _record(name, record, race, now, current, has_results, model_version=value["model_version"],
                   forecast_as_of=_time(value["forecast_as_of"]), decision_sha=value["decision_sha"],
                   place_selection=place)


def read_candidates(race, current, has_results, *, now):
    day, rid = race.race_date, race.race_id
    root = ROOT / "artifacts/source-exclusive180/service" / day.isoformat()
    morning_path = root / "automatic1000/races" / rid / "decision.json"
    try:
        active = stable_slots.active_from(ROOT, now=now)
    except (OSError, ValueError, KeyError, TypeError):
        return RacePurchaseCandidates(race_id=rid, slots=[
            _empty(name, "unavailable", "evidence_invalid") for name in ("ten_am", *(s for s, _ in OFFSETS))
        ])
    if stable_slots.enabled_for(day, race.post_time, None, active):
        slot = _stable_slot("ten_am", None, root, race, current, has_results, now)
    else:
        try:
            slot = _record("ten_am", _morning(morning_path, day, rid, now), race, now, current, has_results)
        except FileNotFoundError:
            slot = _morning_state(root, race, now)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            slot = _empty("ten_am", "unavailable", "evidence_invalid")
    slots = [slot]
    for name, offset in OFFSETS:
        if stable_slots.enabled_for(day, race.post_time, offset, active):
            slots.append(_stable_slot(name, offset, root, race, current, has_results, now))
            continue
        events = _events(root, rid, offset)
        records, invalid = [], False
        for event in events:
            try:
                records.append(_standard(event, day, rid, offset, now))
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
                invalid = True
        if records:
            slot = _record(name, max(records, key=lambda record: record[2]), race, now, current, has_results)
        elif invalid:
            slot = _empty(name, "unavailable", "evidence_invalid")
        else:
            slot = _standard_state(name, race, now, offset, events)
        slots.append(slot)
    return RacePurchaseCandidates(race_id=rid, slots=slots, market_ev=_market_view(race, current, now=now))


@router.get("/races/{race_id}/purchase-candidates", response_model=RacePurchaseCandidates, tags=["market-ev"])
def race_purchase_candidates(race_id: str, session: Session = Depends(get_session)):
    if not _RACE_ID.fullmatch(race_id):
        return JSONResponse(status_code=422, content={"status": 422, "code": "invalid_race_id", "detail": "race_id must be 12 digits"})
    race = queries.get_race(session, race_id)
    if race is None:
        return JSONResponse(status_code=404, content={"status": 404, "code": "race_not_found", "detail": "Race not found"})
    current = {(horse, number): odds for number, horse, odds, _ in queries.win_odds(session, race_id)}
    now = dt.datetime.now(dt.UTC)
    has_results = queries.race_has_results(session, race_id)
    response = read_candidates(race, current, has_results, now=now)
    response.win_rank_selection = read_win_rank_selection(race, current, has_results, now=now)
    return response


@router.get("/purchase-candidates/day", response_model=WinRankDay, tags=["market-ev"])
def win_rank_day(date: dt.date, session: Session = Depends(get_session)):
    now = dt.datetime.now(dt.UTC)
    if date != now.astimezone(JST).date():
        return WinRankDay(date=date, items=[])
    races = [race for race in queries.races_on_date(session, date)
             if (window := _win_rank_window(race)) and window[0] <= now < window[1]]
    finished = queries.race_ids_with_results(session, [race.race_id for race in races])
    items = []
    for race in races:
        if race.race_id in finished:
            continue
        current = {(horse, number): odds for number, horse, odds, _ in queries.win_odds(session, race.race_id)}
        selection = read_win_rank_selection(race, current, False, now=now)
        if selection.expires_at and selection.candidates:
            items.append(WinRankDayItem(
                race_id=race.race_id, expires_at=selection.expires_at,
                horse_numbers=[horse.horse_number for horse in selection.candidates],
            ))
    return WinRankDay(date=date, items=items)


# Read-only eight-o’clock snapshot routes share the existing registered router.
from .morning8_odds import router as morning8_router
router.include_router(morning8_router)
