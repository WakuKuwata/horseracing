"""Select a saved official pre-race quote for the stable forecast's returns."""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass
from horseracing_eval import stable_slots

from .morning8_odds import read_snapshot
from .purchase_candidates import JST, _official_quote_rows, _sealed, _time


def _price(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 1 else None


@dataclass(frozen=True)
class Prices:
    win: float | None
    place_low: float | None
    place_high: float | None


@dataclass(frozen=True)
class Quote:
    official_at: dt.datetime
    observed_at: dt.datetime
    prices: dict[tuple[str, int], Prices]


def _prices(win, low, high):
    low, high = _price(low), _price(high)
    if low is None or high is None or low > high:
        low = high = None
    return Prices(_price(win), low, high)


def _candidate(race, field, now, official, observed, post, prices):
    day = race.race_date
    if prices.keys() != field or race.post_time is None:
        return None
    if not (
        all(t.utcoffset() is not None and t.astimezone(JST).date() == day
            for t in (official, observed, post, race.post_time))
        and official <= observed <= now and observed < min(post, race.post_time)
    ):
        return None
    if any(value.win is not None or value.place_low is not None for value in prices.values()):
        return Quote(official, observed, prices)
    return None


def _service_quote(raw, race, field, now):
    official, observed, post, active = _official_quote_rows(raw, race.race_date, race.race_id)
    prices = {key: _prices(row["win_odds"], row["place_low"], row["place_high"])
              for key, row in active.items()}
    return _candidate(race, field, now, official, observed, post, prices)


def latest_quote(root, race, field, *, now):
    """Use the latest matching official display time, even if only some prices were published."""
    day, rid = race.race_date, race.race_id
    path = root / "artifacts/source-exclusive180/service" / day.isoformat()
    candidates = []
    invalid = (OSError, KeyError, TypeError, ValueError)
    pattern = re.compile(rf"prediction-{re.escape(rid)}-[0-9a-f]{{10}}-(5|15|30|60|90)")
    for file in sorted((path / "automatic184").glob(f"prediction-{rid}-*/official-win-place-odds.json")):
        match = pattern.fullmatch(file.parent.name)
        if match is None:
            continue
        try:
            raw = _sealed(file, "quote_sha")
            if (raw["schema_version"] == "jra-official-win-place-snapshot-v1"
                    and raw["event_key"] == file.parent.name
                    and raw["nominal_offset_minutes"] == int(match[1])):
                candidates.append(_service_quote(raw, race, field, now))
        except invalid:
            continue

    ten_am = path / "automatic1000/races" / rid
    try:
        stable = stable_slots.read_decision(root, ten_am / stable_slots.DECISION, day, rid, None, now=now)
        candidates.append(_service_quote(stable["quote"], race, field, now))
    except invalid:
        pass

    try:
        capture = _sealed(ten_am / "annual-training-input.json", "training_receipt_sha")
        raw = capture["official_quote"]
        post = _time(capture["scheduled_post_at"])
        if (
            capture["status"] == "ANNUAL_INPUT_CAPTURED"
            and capture["race_id"] == rid and capture["race_date"] == day.isoformat()
            and _time(capture["nominal_time"]) == dt.datetime.combine(day, dt.time(10), JST)
            and post == _time(raw["scheduled_post_at"])
            and _time(raw["observed_at"]) <= _time(capture["recorded_at"]) <= now
            and _time(capture["recorded_at"]) < post
        ):
            candidates.append(_service_quote(raw, race, field, now))
    except invalid:
        pass

    try:
        decision = _sealed(ten_am / "decision.json", "decision_sha")
        raw = decision["official_quote"]
        if (
            decision["status"] == "PUBLISHED"
            and decision["schema_version"] in {"jrdb-10am-purchase-v2", "jrdb-10am-purchase-v3"}
            and decision["race_id"] == rid and decision["race_date"] == day.isoformat()
            and raw["win_odds_receipt_sha"] in decision["official_receipt_shas"]
            and _time(raw["observed_at"]) <= _time(decision["published_at"]) <= now
            and _time(decision["published_at"]) < _time(raw["scheduled_post_at"])
        ):
            candidates.append(_service_quote(raw, race, field, now))
    except invalid:
        pass

    morning = read_snapshot(race, now=now)
    if morning.status in {"available", "partial"}:
        prices = {(row.horse_id, row.horse_number): _prices(row.win_odds, row.place_low, row.place_high)
                  for row in morning.rows if row.entry_status == "started"}
        candidates.append(_candidate(
            race, field, now, morning.official_at, morning.observed_at,
            morning.scheduled_post_at, prices,
        ))
    return max((q for q in candidates if q is not None),
               key=lambda q: (q.official_at, q.observed_at), default=None)
