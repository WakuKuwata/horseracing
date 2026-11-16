"""180 T014 (research D3): the official 開催情報 — the span the 出馬表 index covers, whether a
date is listed, and each venue's race numbers from its 全レース page. Saved pages only."""

from __future__ import annotations

import datetime

from horseracing_scrape.jra.calendar import jra_calendar, listed_days
from horseracing_scrape.jra.cli import RunResult, cmd_calendar
from tests._jra_fake import FakeJraFetcher
from tests.jra_fixtures import jra_text

D = datetime.date(2026, 11, 1)
SAT = datetime.date(2026, 10, 31)


class TokyoOnly(FakeJraFetcher):
    """The saved index lists Tokyo and Kyoto; only Tokyo's pages were saved, so the index is
    served without the Kyoto day links."""

    def post(self, url, cname, *, kind=None):
        resp = super().post(url, cname, kind=kind)
        if cname.startswith("pw01dli00"):
            text = "\n".join(
                line for line in resp.text.splitlines() if "pw01drl00082026" not in line
                and "pw01drl10082026" not in line
            )
            return type(resp)(**{**resp.__dict__, "text": text})
        return resp


def test_index_lists_the_days_and_venues_it_covers():
    days = listed_days(jra_text("index_d_20261101.sjis.html"))
    assert days == {SAT: {"05", "08"}, D: {"05", "08"}}


def test_listed_date_gives_race_numbers_per_venue():
    out = jra_calendar(TokyoOnly(), D)
    assert out["listed"] is True and out["error"] is None
    assert out["covered_from"] == "2026-10-31" and out["covered_to"] == "2026-11-01"
    assert out["venues"] == {"05": list(range(1, 13))}
    assert out["requests_sent"] == 3  # index + day list + 全レース page


def test_unlisted_date_inside_the_span_is_not_listed():
    out = jra_calendar(TokyoOnly(), datetime.date(2026, 11, 2))
    assert out["listed"] is False and out["venues"] == {} and out["requests_sent"] == 1


def test_a_venue_that_cannot_be_read_makes_the_answer_incomplete():
    out = jra_calendar(FakeJraFetcher(), D)  # the Kyoto pages are not saved → that venue fails
    assert out["listed"] is True and out["error"] is not None


def test_cli_exit_codes():
    ok = cmd_calendar(None, fetcher=TokyoOnly(), session_factory=None, date=D)
    assert isinstance(ok, RunResult) and ok.exit_code == 0 and ok.calendar["listed"]
    bad = cmd_calendar(None, fetcher=FakeJraFetcher(), session_factory=None, date=D)
    assert bad.exit_code == 1
    assert "calendar" in ok.to_json()
