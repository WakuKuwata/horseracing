"""Collect a JRA win quote on the calendar day before a race."""

from __future__ import annotations

import datetime as dt
import math
import re

from horseracing_db.enums import EntryStatus
from horseracing_scrape.jra.models import KIND_ODDS_WIN
from horseracing_scrape.jra.parse._common import soup, text_of

from .official import CONTRACT_SHA, JST, VERSION, _canonical_rows, _field, _time, require


def collect_eve_odds(collector, *, entry_receipt, expected_entry_receipt_sha, day, race_id):
    """Read the published whole field without archiving the odds HTML."""
    now = _time(collector.clock()).astimezone(JST)
    require(
        type(day) is dt.date and day - now.date() == dt.timedelta(days=1),
        "OFFICIAL_EVE_DAY_REQUIRED",
    )
    require(
        isinstance(race_id, str) and re.fullmatch(r"[0-9]{12}", race_id),
        "CANONICAL_RACE_ID_REQUIRED",
    )
    field = _field(entry_receipt, expected_entry_receipt_sha, day, [race_id])[race_id]
    require(
        all(row.get("race_date") == day.isoformat() for row in field.values()),
        "OFFICIAL_EVE_RACE_SCOPE_INVALID",
    )

    before = collector.fetcher.requests_sent
    walker = collector.walker_factory(collector.fetcher, date=day)
    venue, number = race_id[4:6], int(race_id[-2:])
    matches = []
    for _, _, response in walker.odds_pages(venue=venue, want={(venue, number)}):
        require(response.kind == KIND_ODDS_WIN, "OFFICIAL_EVE_QUOTE_KIND_INVALID")
        response = collector._response(response, day)
        quote = collector._parse("odds", response, day)
        require(quote.race_id == race_id, "OFFICIAL_EVE_RACE_SCOPE_INVALID")
        matches.append((response, quote))
    require(matches, "OFFICIAL_EVE_QUOTE_NOT_PUBLISHED")
    require(len(matches) == 1, "OFFICIAL_EVE_QUOTE_NOT_UNIQUE")

    response, quote = matches[0]
    observed = _time(response.fetched_at).astimezone(JST)
    require(observed.date() == now.date(), "OFFICIAL_EVE_DAY_REQUIRED")
    stamp = text_of(soup(response.text).select_one(".refresh_line .cell.time"))
    if quote.kind == "prev_day_final":
        require(
            "前日最終" in stamp and quote.official_at is None,
            "OFFICIAL_EVE_QUOTE_KIND_INVALID",
        )
        quote_kind = "prev_day_final"
    else:
        require(
            quote.kind == "current"
            and quote.official_at is not None
            and re.fullmatch(r"\d{1,2}時\d{2}分\s*現在(?:の)?オッズ", stamp),
            "OFFICIAL_EVE_QUOTE_KIND_INVALID",
        )
        # The normal parser attaches the target race's date to this time-only label.
        # Check the displayed time against the observation and keep its original label.
        require(
            quote.official_at.astimezone(JST).time() <= observed.time(),
            "OFFICIAL_EVE_QUOTE_TIME_INVALID",
        )
        quote_kind = "advance"

    rows = []
    for number, row in sorted(_canonical_rows(quote.rows, field).items()):
        status, odds = row.entry_status, row.win_odds
        require(status in EntryStatus.ALL, "OFFICIAL_EVE_PRICE_INVALID")
        require(
            odds is None or (
                status == EntryStatus.STARTED
                and type(odds) in (int, float) and math.isfinite(odds) and odds >= 1
            ),
            "OFFICIAL_EVE_PRICE_INVALID",
        )
        rows.append({
            "horse_id": row.horse_id,
            "horse_number": number,
            "entry_status": status,
            "win_odds": odds,
        })
    active_prices = [row["win_odds"] for row in rows if row["entry_status"] == EntryStatus.STARTED]
    require(active_prices, "OFFICIAL_EVE_PRICE_INVALID")
    require(any(price is not None for price in active_prices), "OFFICIAL_EVE_QUOTE_NOT_PUBLISHED")
    require(all(price is not None for price in active_prices), "OFFICIAL_EVE_PRICE_INCOMPLETE")
    return {
        "kind": "eve_win_odds",
        "source": "jra_official",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "source_policy_sha256": collector.policy_sha,
        "source_url": response.url,
        "body_sha256": response.raw_sha256,
        "parser_source_sha256": collector._parser_pins("odds"),
        "entry_receipt_sha": expected_entry_receipt_sha,
        "quote_kind": quote_kind,
        "race_id": race_id,
        "race_date": day.isoformat(),
        "observed_at": response.fetched_at.isoformat(),
        "official_at": None,
        "official_time_label": stamp,
        "rows": rows,
        "requests_sent": collector.fetcher.requests_sent - before,
        "odds_raw_retained": False,
    }
