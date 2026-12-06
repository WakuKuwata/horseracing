"""Sealed time-slot decisions using one saved stable forecast and its own JRA quote."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
import json
import math
from pathlib import Path

from . import source_exclusive180 as source, stable_forecast as stable

OFFSETS = (90, 60, 30, 15, 5)
NEXT_OFFSET = dict(zip(OFFSETS, (60, 30, 15, 5, 0), strict=True))
SCHEMA = "jrdb-stable-slot-v1"
DECISION = "stable-slot.json"
TEN_AM_POLICY = {"regular": 1.20, "longshot": 1.40, "longshot_rank": 10}


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def instant(value):
    time = dt.datetime.fromisoformat(value)
    _require(time.utcoffset() is not None, "STABLE_SLOT_TIME_INVALID")
    return time


def seal(value, key):
    return {**value, key: source.digest(value)}


def read_sealed(path, key):
    path = Path(path)
    _require(not any(p.is_symlink() for p in (path, *path.parents)), "STABLE_SLOT_PATH_INVALID")
    _require(path.stat().st_size <= 128_000, "STABLE_SLOT_FILE_TOO_LARGE")
    value = json.loads(path.read_bytes())
    _require(isinstance(value, dict) and value[key] == source.digest({k: v for k, v in value.items() if k != key}),
             "STABLE_SLOT_SEAL_INVALID")
    return value


def activation_path(root):
    return stable.artifact_root(root) / "slots-active.json"


def active_from(root, *, now):
    try:
        value = read_sealed(activation_path(root), "activation_sha")
    except FileNotFoundError:
        return None
    at = instant(value["activated_at"])
    _require(value["schema_version"] == SCHEMA, "STABLE_SLOT_ACTIVATION_INVALID")
    return at if at <= now else None


def nominal_time(day, post, offset):
    if offset is None:
        return dt.datetime.combine(day, dt.time(10), stable.JST)
    return post - dt.timedelta(minutes=offset) if post is not None else None


def enabled_for(day, post, offset, active):
    nominal = nominal_time(day, post, offset)
    return active is not None and nominal is not None and nominal >= active


def _price(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 1 else None


def _official(quote, day, rid, offset, decided):
    _require(
        quote["kind"] == "win_place_odds" and quote["source"] == "jra_official"
        and quote["source_contract_version"] == source.VERSION
        and quote["source_contract_sha"] == source.CONTRACT_SHA
        and quote["race_id"] == rid and quote["race_date"] == day.isoformat(),
        "STABLE_SLOT_QUOTE_IDENTITY_INVALID",
    )
    official, observed, post = map(instant, (quote["official_at"], quote["observed_at"], quote["scheduled_post_at"]))
    nominal = nominal_time(day, post, offset)
    _require(
        official <= observed <= decided < post and nominal <= observed
        and all(t.astimezone(stable.JST).date() == day for t in (official, observed, post)),
        "STABLE_SLOT_QUOTE_TIME_INVALID",
    )
    if offset is None:
        lead = (post - nominal).total_seconds() / 60
        _require(90 <= lead <= 510 and observed < nominal + dt.timedelta(minutes=8)
                 and observed - official <= dt.timedelta(minutes=5)
                 and decided < nominal + dt.timedelta(minutes=30), "STABLE_SLOT_10AM_QUOTE_TIME_INVALID")
    else:
        _require(
            quote["schema_version"] == "jra-official-win-place-snapshot-v1"
            and quote["nominal_offset_minutes"] == offset
            and observed < post - dt.timedelta(minutes=NEXT_OFFSET[offset]),
            "STABLE_SLOT_OFFSET_QUOTE_TIME_INVALID",
        )
    numbers, horses, rows = set(), set(), {}
    for row in quote["rows"]:
        number, horse, values = row["horse_number"], row["horse_id"], row["values"]
        status = values["entry_status"]
        _require(type(number) is int and 1 <= number <= 18 and stable.HORSE_ID.fullmatch(horse)
                 and number not in numbers and horse not in horses and status in {"started", "cancelled", "excluded"},
                 "STABLE_SLOT_QUOTE_FIELD_INVALID")
        numbers.add(number)
        horses.add(horse)
        if status != "started":
            continue
        win, low, high = map(_price, (values["win_odds"], values["place_low"], values["place_high"]))
        _require(win is not None, "STABLE_SLOT_WIN_ODDS_UNAVAILABLE")
        if low is None or high is None or low > high:
            low = high = None
        rows[horse, number] = (win, low, high)
    return official, observed, post, nominal, rows


def _bound_probability(root, day, rid, model, release_sha, *, now):
    path = stable.forecast_path(root, day, rid, model=model)
    forecast = stable.read_forecast(path, day, rid, now=now)
    inputs = read_sealed(path.parent / "inputs" / f"{forecast['input_sha']}.json", "input_sha")
    _require(
        forecast["model_version"] == model and forecast["release_sha"] == release_sha
        and inputs["release_sha"] == forecast["release_sha"] and inputs["input_sha"] == forecast["input_sha"]
        and inputs["as_of"] == forecast["input_as_of"] and inputs["target_market_prices_used"] is False
        and stable.SHA.fullmatch(inputs["previous_runs_sha"]),
        "STABLE_SLOT_PROBABILITY_PROOF_INVALID",
    )
    return forecast


def read_probability(root, day, rid, *, now, post=None):
    active = stable.release_for(root, day, now=now, post=post)
    _require(active is not None, "STABLE_SLOT_PROBABILITY_UNAVAILABLE")
    return _bound_probability(root, day, rid, active["model_version"], active["release_sha"], now=now)


def build(root, day, rid, offset, quote, *, decided, archived=None):
    official, observed, post, nominal, prices = _official(quote, day, rid, offset, decided)
    active = active_from(root, now=decided)
    _require(enabled_for(day, post, offset, active), "STABLE_SLOT_NOT_ACTIVE")
    if archived is None:
        forecast = read_probability(root, day, rid, now=decided, post=post)
        rule = TEN_AM_POLICY
    else:
        forecast = _bound_probability(root, day, rid, archived["model_version"],
                                      archived["release_sha"], now=decided)
        rule = archived["purchase_rule"]
    _require(set(rule) == set(TEN_AM_POLICY) and _price(rule["regular"]) is not None
             and _price(rule["longshot"]) is not None and rule["regular"] <= rule["longshot"]
             and type(rule["longshot_rank"]) is int and 1 <= rule["longshot_rank"] <= 18,
             "STABLE_SLOT_PURCHASE_RULE_INVALID")
    frozen = {(r["horse_id"], r["horse_number"]): r for r in forecast["horses"]}
    _require(frozen.keys() == prices.keys() and instant(forecast["computed_at"]) <= observed,
             "STABLE_SLOT_FORECAST_TIME_OR_FIELD_DIFFERS")
    depth = forecast["place_depth"]
    rows = []
    for key, probability in sorted(frozen.items(), key=lambda item: item[0][1]):
        win, low, high = prices[key]
        rank = 1 + sum(p[0] < win for p in prices.values()) if offset is None else None
        threshold = rule["longshot"] if rank is not None and rank >= rule["longshot_rank"] else rule["regular"]
        place = probability[stable.PROBABILITIES[depth-1]] if depth is not None else None
        score = float(Decimal(str(probability["win_probability"])) * Decimal(str(win)))
        rows.append({
            **probability, "official_win_odds": win, "official_place_low": low, "official_place_high": high,
            "place_probability": place, "place_expected_return_low": place * low if place is not None and low is not None else None,
            "place_expected_return_high": place * high if place is not None and high is not None else None,
            "morning_rank": rank, "win_expected_return": score, "threshold": threshold, "selected": score > threshold,
        })
    return seal({
        "schema_version": SCHEMA, "race_id": rid, "race_date": day.isoformat(),
        "slot": "ten_am" if offset is None else f"t{offset}",
        "model_version": forecast["model_version"], "release_sha": forecast["release_sha"],
        "forecast_sha": forecast["forecast_sha"], "forecast_as_of": forecast["input_as_of"],
        "nominal_at": nominal.isoformat(), "official_at": official.isoformat(),
        "observed_at": observed.isoformat(), "post_at": post.isoformat(), "decided_at": decided.isoformat(),
        "price_source": "jra_official", "official_quote_sha": source.digest(quote), "quote": quote,
        "purchase_rule": rule, "rows": rows,
    }, "decision_sha")


def read_decision(root, path, day, rid, offset, *, now):
    value = read_sealed(path, "decision_sha")
    decided = instant(value["decided_at"])
    _require(decided <= now and value == build(root, day, rid, offset, value["quote"], decided=decided, archived=value),
             "STABLE_SLOT_DECISION_PROOF_INVALID")
    if offset is not None:
        _require(value["quote"]["event_key"] == path.parent.name, "STABLE_SLOT_EVENT_DIFFERS")
    return value
