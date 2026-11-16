"""The official 開催情報 for one date: which venues race and which race numbers (Feature 180,
research D3・contracts/cli.md (5)). Read only — no DB write, no job row.

Walk (the 出馬表 route, the same pages ``jra-entries`` reads):

1. the 出馬表 index (``accessD`` / ``pw01dli00``): every day link (``pw01drl…``) names a venue and
   a date — the dates listed give the span the index covers (``covered_from`` / ``covered_to``);
   a date inside that span that the index does not list is a day without racing;
2. for a listed date, each venue's day list → its 全レース page (``pw01des…``) → the race numbers
   (``parse_entries_day``; a 取りやめ race keeps its number with state ``cancelled``).

Requests: 1 + 2 × venues, through the caller's fetcher (the shared limiter / interval of the JRA
route). A failure on any venue makes the answer incomplete: ``error`` is set and the caller
treats the date as unknown — never as a non-race day."""

from __future__ import annotations

import datetime

from .models import KIND_DAYLIST
from .navigate import INDEX, ROUTES, _parse_day, day_links, links
from .parse.entries import parse_entries_day


def listed_days(index_html: str) -> dict[datetime.date, set[str]]:
    """``{date: {venue_code}}`` for every 出馬表 day link on the index."""

    _kind, access, day_prefix, _page, _pk = ROUTES["entries"]
    out: dict[datetime.date, set[str]] = {}
    for _url, cname, label in links(index_html, path_suffix=access):
        if not cname.startswith(day_prefix):
            continue
        parsed = _parse_day(cname, label)
        if parsed is None:
            continue
        vv, _kai, _day, d = parsed
        out.setdefault(d, set()).add(vv)
    return out


def jra_calendar(fetcher, date: datetime.date) -> dict:
    kind, access, day_prefix, page_prefix, page_kind = ROUTES["entries"]
    sent0 = getattr(fetcher, "requests_sent", 0)
    ref = INDEX[kind]
    idx = fetcher.post(ref.url, ref.cname, kind=kind)
    days = listed_days(idx.text)
    out: dict = {
        "date": date.isoformat(),
        "listed": date in days,
        "covered_from": min(days).isoformat() if days else None,
        "covered_to": max(days).isoformat() if days else None,
        "listed_dates": sorted(d.isoformat() for d in days),
        "venues": {},
        "cancelled": {},
        "error": None,
    }
    if date in days:
        for d in day_links(idx.text, date, access=access, kind_prefix=day_prefix):
            try:
                first = fetcher.post(d.ref.url, d.ref.cname, kind=KIND_DAYLIST)
                inner = [
                    i
                    for i in day_links(first.text, date, access=access, kind_prefix=page_prefix)
                    if i.venue_code == d.venue_code
                ]
                if not inner:
                    raise ValueError(f"no {page_prefix} link for venue {d.venue_code}")
                page = fetcher.post(inner[0].ref.url, inner[0].ref.cname, kind=page_kind)
                parsed = parse_entries_day(page.text, expected_date=date)
            except Exception as exc:  # noqa: BLE001 — any failure makes the answer incomplete
                out["error"] = f"venue {d.venue_code}: {type(exc).__name__}"
                break
            out["venues"][d.venue_code] = sorted(r.race_no for r in parsed.races)
            cancelled = sorted(r.race_no for r in parsed.races if r.state == "cancelled")
            if cancelled:
                out["cancelled"][d.venue_code] = cancelled
        if out["error"] is None and set(out["venues"]) != days[date]:
            out["error"] = "venues on the index and the pages differ"
    out["requests_sent"] = getattr(fetcher, "requests_sent", 0) - sent0
    return out


__all__ = ["jra_calendar", "listed_days"]
