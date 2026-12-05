"""Spec 206 phase 2: the live quote is posted from the D day list's 単複 link (8 → 6 requests).

Real ``JraFetcher`` + real ``Walker`` + saved JRA pages behind an ``httpx.MockTransport`` that
routes by cname; fixed clock. No DB, no network. Before the patch is applied in the tree, run with
``-p phase2_pytest_plugin`` (see ``specs/206-native-refresh-throughput/phase2_pytest_plugin.py``)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from horseracing_scrape import robots_cache
from horseracing_scrape.fetch import FetchRefused
from horseracing_scrape.jra.errors import JraParameterError, ParseError
from horseracing_scrape.jra import navigate as N
from scripts.source_exclusive180 import official as O

if not hasattr(N, "odds_link_matches"):
    pytest.skip(
        "phase2.patch is not applied yet: run with -p phase2_pytest_plugin", allow_module_level=True
    )

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scrape/tests/fixtures/jra"
DAY = dt.date(2026, 11, 1)
NOW = dt.datetime(2026, 11, 1, 8, 22, 30, tzinfo=O.JST)
RID = "202605041111"
LINK = "pw151ouS305202604111120261101Z/"  # 11R's 単複 cname without its check value
INDEX_O = (
    "<html><body><a href=\"#\" onclick=\"return doAction('/JRADB/accessO.html', "
    "'pw15ols00052026041120261101/00');\">4回東京11日</a></body></html>"
)


def text(name):
    return (FIXTURES / name).read_bytes().decode("cp932")


class Policy:
    min_interval_s = 10

    def pre_request(self, url):
        pass

    def record_refusal(self, *args, **kwargs):
        pass


class Site:
    """The saved pages by cname. ``pages[cname]`` overrides a single cname's answer."""

    def __init__(self):
        self.daylist_d = text("daylist_d_tokyo_20261101.sjis.html")
        self.daylist_o = text("daylist_o_tokyo_20261101.sjis.html")
        self.odds = text("odds_tokyo11r_20261101_0822.sjis.html")
        self.overrides = {}
        self.posts = []

    def check_value(self, page):
        start = page.index(LINK) + len(LINK)
        return page[start : start + 2]

    def handler(self, request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        cname = parse_qs(request.content.decode())["cname"][0]
        self.posts.append((request.url.path, cname))
        if cname in self.overrides:
            return self.overrides[cname]()
        if request.url.path.endswith("accessJ.html"):
            body = json.dumps({"kaisai_info": [{"jyoname": "東京", "ba_s": "良", "ba_d": "良", "weather": "晴"}]})
            return self.page(body)
        for prefix, body in (
            ("pw01dli00/F3", text("index_d_20261101.sjis.html")),
            ("pw01drl0005", self.daylist_d),
            ("pw01des0105", text("entries_tokyo_20261101.sjis.html")),
            ("pw01ide01", text("changes_20261101.sjis.html")),
            ("pw15oli00/6D", INDEX_O),
            ("pw15ols0005", self.daylist_o),
            ("pw151ou", self.odds),
        ):
            if cname.startswith(prefix):
                return self.page(body)
        return httpx.Response(400)

    @staticmethod
    def page(body):
        return httpx.Response(200, content=body.encode("cp932"), headers={"content-type": "text/html"})

    def race_page(self, number):
        return self.odds.replace("race_num_11.png", f"race_num_{number}.png").replace(
            'alt="11レース"', f'alt="{number}レース"'
        )


@pytest.fixture
def site(tmp_path):
    value = json.loads((ROOT / "config/source-exclusive180.json").read_bytes())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(value))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    s = Site()
    clients = []

    def collector(walker_factory=N.Walker, guard=lambda: None, wait=None):
        client = httpx.Client(transport=httpx.MockTransport(s.handler), follow_redirects=False)
        clients.append(client)
        fetcher = O.make_official_fetcher(
            shared_policy=Policy(), source_policy_path=path, expected_policy_sha=digest, client=client,
            robots_cache_store=robots_cache.RobotsCache(tmp_path / "robots"), capture_guard=guard,
            wait_for_capture=wait, clock=lambda: NOW, archive_dir=tmp_path / "jra_archive",
        )
        return O.OfficialCollector(
            fetcher=fetcher, policy_path=path, expected_policy_sha=digest, clock=lambda: NOW,
            walker_factory=walker_factory,
        )

    page = O.parse_entries_day(text("entries_tokyo_20261101.sjis.html"), expected_date=DAY)
    rows = next(b.payload.horses for b in page.races if b.race_id == RID)
    entry = {
        "source_contract_version": O.VERSION, "source_contract_sha": O.CONTRACT_SHA,
        "legacy_mapping_dependency": False, "decode_profile": "jrdb_canonical", "day": DAY.isoformat(),
        "raw_sha256": {k: c * 64 for k, c in (("BAC", "a"), ("KYI", "b"), ("UKC", "c"))},
        "entries": len(rows), "races": 1,
        "native_rows": [
            {"race_id": RID, "horse_id": r.horse_id, "horse_number": r.horse_number, "race_date": DAY.isoformat()}
            for r in rows
        ],
    }
    s.collector, s.entry, s.tmp = collector, entry, tmp_path
    yield s
    for client in clients:
        client.close()


def live(site, collector):
    return collector.collect_live(
        entry_receipt=site.entry, expected_entry_receipt_sha=O.identity_sha(site.entry), day=DAY, race_ids=[RID]
    )


def odds_posts(site):
    return [c for p, c in site.posts if p.endswith("accessO.html")]


def detour(site):
    """Give the D day list's 11R link its own check value, so it differs from the O walk's link."""
    original = LINK + site.check_value(site.daylist_d)
    changed = LINK + ("00" if not original.endswith("00") else "01")
    site.daylist_d = site.daylist_d.replace(original, changed)
    return changed, original


def test_direct_link_takes_six_requests_and_makes_the_walks_receipts(site):
    direct = live(site, site.collector())
    assert len(site.posts) == 6 and odds_posts(site) == [LINK + site.check_value(site.daylist_d)]
    assert direct["odds_routes"][RID]["route"] == "direct"
    assert direct["requests_sent"] - 1 == 6  # + robots.txt once
    site.posts.clear()
    walked = live(site, site.collector(walker_factory=lambda f, *, date: N.Walker(f, date=date)))
    assert len(site.posts) == 8 and walked["odds_routes"][RID] == {"route": "walk"}
    for key in ("receipts", "receipt_shas", "win_place_quotes", "entry_receipt_sha"):
        assert direct[key] == walked[key]


def test_no_or_ambiguous_link_walks_as_before(site):
    site.daylist_d = site.daylist_d.replace(LINK, "pw151ouS305202604111020261101Z/")
    result = live(site, site.collector())
    assert len(site.posts) == 8 and result["odds_routes"][RID] == {"route": "walk", "reason": "no_link"}
    site.__init__()
    original = LINK + site.check_value(site.daylist_d)
    site.daylist_d = site.daylist_d.replace(
        original, original + "');\">x</a><a onclick=\"doAction('/JRADB/accessO.html', '" + LINK + "00", 1
    )
    result = live(site, site.collector())
    assert result["odds_routes"][RID] == {"route": "walk", "reason": "ambiguous_link"} and len(site.posts) == 8


@pytest.mark.parametrize(
    "answer, reason",
    [
        (lambda s: httpx.Response(400), "parameter_error"),
        (lambda s: Site.page(s.race_page(3)), "other_race"),
        (lambda s: Site.page(s.odds.replace("8時22分現在オッズ", "前日最終オッズ")), "not_current"),
    ],
)
def test_a_failed_direct_post_walks_once_without_its_own_rewalk(site, answer, reason):
    changed, original = detour(site)
    site.overrides[changed] = lambda: answer(site)
    result = live(site, site.collector())
    assert result["odds_routes"][RID] == {"route": "fallback", "reason": reason}
    assert len(site.posts) == 9 and odds_posts(site)[0] == changed and odds_posts(site)[-1] == original


def test_the_fallback_never_rewalks_and_never_reposts_the_failed_link(site):
    changed, original = detour(site)
    site.overrides[changed] = site.overrides[original] = lambda: httpx.Response(400)
    with pytest.raises(JraParameterError):
        live(site, site.collector())
    assert len(site.posts) == 9
    site.__init__()
    original = LINK + site.check_value(site.daylist_d)  # the O walk lists the same cname
    site.overrides[original] = lambda: httpx.Response(400)
    with pytest.raises(JraParameterError, match="refused odds link"):
        live(site, site.collector())
    assert odds_posts(site).count(original) == 1 and len(site.posts) == 8


@pytest.mark.parametrize(
    "answer, error",
    [
        (lambda: httpx.Response(302, headers={"Location": "https://www.jra.go.jp/elsewhere"}), JraParameterError),
        (lambda: httpx.Response(403), FetchRefused),
    ],
)
def test_refusals_and_unexpected_redirects_stop_at_once(site, answer, error):
    changed, _ = detour(site)
    site.overrides[changed] = answer
    with pytest.raises(error):
        live(site, site.collector())
    assert len(site.posts) == 6


def test_a_later_call_never_reuses_an_earlier_calls_links(site):
    collector = site.collector()
    live(site, collector)
    site.posts.clear()
    again = live(site, collector)  # the entries page is cached: no day list, so no link
    assert again["odds_routes"][RID] == {"route": "walk", "reason": "no_link"}
    assert [p for p, _ in site.posts].count("/JRADB/accessD.html") == 0 and len(odds_posts(site)) == 3


def test_the_route_log_has_no_cname_and_never_fails_a_run(site):
    log = site.tmp / "native-refresh206" / "odds-route.log"
    live(site, site.collector())  # its folder is missing: nothing written, nothing raised
    log.parent.mkdir()
    live(site, site.collector())
    (line,) = log.read_text().splitlines()
    record = json.loads(line)
    assert record["route"] == "direct" and record["race_id"] == RID and record["requests"] == 6
    assert record["link_age_seconds"] == 0 and record["official_age_seconds"] == 30
    assert "pw1" not in line


@pytest.mark.parametrize(
    "cname, ok",
    [
        ("pw151ouS305202604111120261101Z/F7", True),
        ("pw151ouS305202604111120261031Z/F7", False),  # other day
        ("pw151ouS308202604111120261101Z/F7", False),  # other venue
        ("pw151ouS305202603111120261101Z/F7", False),  # other kai
        ("pw151ouS305202604101120261101Z/F7", False),  # other day number
        ("pw151ouS305202604111020261101Z/F7", False),  # other race
        ("pw153ouS305202604111120261101Z/F7", False),  # other bet type
        ("pw151ouS305202604111120261101Z/F7x", False),
        ("pw151ouS305202604111120261101Z/F7\n", False),  # no trailing newline either
        ("pw151ouS305202504111120261101Z/F7", False),  # other year
    ],
)
def test_a_link_must_name_exactly_the_race_and_day(cname, ok):
    assert N.odds_link_matches(cname, race_id=RID, date=DAY) is ok


def test_walker_keeps_its_day_lists_and_can_skip_its_rewalk():
    class Fetcher:
        def __init__(self):
            self.posts = 0

        def post(self, url, cname, *, kind):
            self.posts += 1
            raise JraParameterError("x", url=url, status=400)

    fetcher = Fetcher()
    walker = N.Walker(fetcher, date=DAY, max_rewalk=0)
    with pytest.raises(JraParameterError):
        walker.day_pages("entries")
    assert fetcher.posts == 1 and walker.day_lists == []


def test_more_than_one_exact_link_on_the_o_day_page_stops_before_posting(site):
    changed, original = detour(site)
    site.overrides[changed] = lambda: httpx.Response(400)
    site.daylist_o = site.daylist_o.replace(
        original, original + "');\">x</a><a onclick=\"doAction('/JRADB/accessO.html', '" + LINK + "0F", 1
    )
    with pytest.raises(ParseError):
        live(site, site.collector())
    assert len(site.posts) == 8 and odds_posts(site) == [changed, "pw15oli00/6D", odds_posts(site)[2]]


def test_a_direct_page_that_does_not_parse_stops_without_another_request(site):
    changed, _ = detour(site)
    site.overrides[changed] = lambda: Site.page("<html><body>maintenance</body></html>")
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PAGE_PARSE_FAILED"):
        live(site, site.collector())
    assert len(site.posts) == 6


@pytest.mark.parametrize("stops", [False, True])
def test_a_capture_hold_after_the_day_list_waits_or_stops(site, stops):
    held = []

    def guard():
        return "hold" if len(site.posts) == 5 and not held else None

    def wait(refusal):
        held.append(refusal.detail)
        if stops:
            raise RuntimeError("deadline")

    if stops:
        with pytest.raises(RuntimeError):
            live(site, site.collector(guard=guard, wait=wait))
        assert len(site.posts) == 5
    else:
        result = live(site, site.collector(guard=guard, wait=wait))
        assert result["odds_routes"][RID]["route"] == "direct" and len(site.posts) == 6
    assert held == ["hold"]


def test_a_failed_quote_is_logged_too(site):
    (site.tmp / "native-refresh206").mkdir()
    changed, original = detour(site)
    site.overrides[changed] = site.overrides[original] = lambda: httpx.Response(400)
    with pytest.raises(JraParameterError):
        live(site, site.collector())
    (line,) = (site.tmp / "native-refresh206" / "odds-route.log").read_text().splitlines()
    record = json.loads(line)
    assert record["route"] == "failed" and record["error"] == "JraParameterError"
    assert record["requests"] == 10 and "pw1" not in line  # 9 POSTs + robots.txt
