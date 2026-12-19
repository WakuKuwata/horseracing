"""Actual official parsers through a MockTransport; no DB, network, or alias lookup."""

from __future__ import annotations

from dataclasses import replace
import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from horseracing_scrape import robots_cache
from scripts.source_exclusive180 import official as O
from scripts.source_exclusive180.eve_odds import collect_eve_odds

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scrape/tests/fixtures/jra"
DAY = dt.date(2026, 11, 1)
NOW = dt.datetime(2026, 11, 1, 8, 22, 30, tzinfo=O.JST)
RID = "202605041111"


class Policy:
    min_interval_s = 10

    def __init__(self):
        self.sent = []

    def pre_request(self, url):
        self.sent.append(url)

    def record_refusal(self, *args, **kwargs):
        pass


class FakeWalker:
    def __init__(self, fetcher, *, date):
        self.fetcher = fetcher
        self.date = date

    def day_pages(self, route, *, venue=None):
        access = {"entries": "D", "results": "S", "payouts": "H"}[route]
        yield (
            None,
            self.fetcher.post(
                f"https://www.jra.go.jp/JRADB/access{access}.html",
                "synthetic",
                kind=route,
            ),
        )

    def odds_pages(self, *, venue=None, want=None):
        assert venue == "05" and want == {("05", 11)}
        yield (
            None,
            "11R",
            self.fetcher.post(
                "https://www.jra.go.jp/JRADB/accessO.html", "synthetic", kind="odds_win"
            ),
        )


def raw(name):
    return (FIXTURES / name).read_bytes()


def entry_receipt(rows, *, day=DAY, rid=RID):
    result = {
        "source_contract_version": O.VERSION,
        "source_contract_sha": O.CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "decode_profile": "jrdb_canonical",
        "day": day.isoformat(),
        "raw_sha256": {
            k: c * 64 for k, c in (("BAC", "a"), ("KYI", "b"), ("UKC", "c"))
        },
        "entries": len(rows),
        "races": 1,
        "native_rows": [
            {
                "race_id": rid,
                "horse_id": r.horse_id,
                "horse_number": r.horse_number,
                "race_date": day.isoformat(),
            }
            for r in rows
        ],
    }
    return result


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    from horseracing_scrape.jra import alias, upsert_jra
    import psycopg

    def forbidden(*a, **k):
        pytest.fail("legacy identity, upsert or DB access")

    monkeypatch.setattr(alias, "resolve_horses", forbidden)
    monkeypatch.setattr(alias, "resolve_person", forbidden)
    monkeypatch.setattr(upsert_jra, "upsert_jra_results", forbidden)
    monkeypatch.setattr(upsert_jra, "upsert_jra_entries", forbidden)
    monkeypatch.setattr(psycopg, "connect", forbidden)
    value = json.loads((ROOT / "config/source-exclusive180.json").read_bytes())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(value))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    bodies = {
        "D": raw("entries_tokyo_20261101.sjis.html"),
        "O": raw("odds_tokyo11r_20261101_0822.sjis.html"),
        "I": raw("changes_20261101.sjis.html"),
        "S": raw("results_tokyo_20261031.sjis.html"),
        "H": raw("payouts_tokyo_20261031.sjis.html"),
        "J": json.dumps(
            {
                "kaisai_info": [
                    {"jyoname": "東京", "ba_s": "良", "ba_d": "良", "weather": "晴"}
                ]
            }
        ).encode(),
    }
    sent = []

    def handler(request):
        sent.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        key = request.url.path[-6]
        return httpx.Response(
            200, content=bodies[key], headers={"content-type": "text/html"}
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    policy = Policy()
    fetcher = O.make_official_fetcher(
        shared_policy=policy,
        source_policy_path=path,
        expected_policy_sha=digest,
        client=client,
        robots_cache_store=robots_cache.RobotsCache(tmp_path / "robots"),
        capture_guard=lambda: None,
        clock=lambda: NOW,
        archive_dir=tmp_path / "archive",
    )
    collector = O.OfficialCollector(
        fetcher=fetcher,
        policy_path=path,
        expected_policy_sha=digest,
        clock=lambda: NOW,
        walker_factory=FakeWalker,
    )
    page = O.parse_entries_day(bodies["D"].decode("cp932"), expected_date=DAY)
    rows = next(b.payload.horses for b in page.races if b.race_id == RID)
    entry = entry_receipt(rows)
    yield SimpleNamespace(
        path=path,
        digest=digest,
        value=value,
        bodies=bodies,
        sent=sent,
        client=client,
        policy=policy,
        fetcher=fetcher,
        collector=collector,
        entry=entry,
        tmp=tmp_path,
    )
    client.close()


def collect(fixture):
    return fixture.collector.collect_live(
        entry_receipt=fixture.entry,
        expected_entry_receipt_sha=O.identity_sha(fixture.entry),
        day=DAY,
        race_ids=[RID],
    )


@pytest.mark.parametrize("changed_race", [2, 11])
@pytest.mark.parametrize(
    "replacement_html",
    ["<span>☆</span>田山 旺佑（53.0kg）<span>に変更</span>", "<span>未定</span>"],
    ids=["confirmed", "pending"],
)
def test_weighted_jockey_change_only_stops_the_affected_race(
    fixture, changed_race, replacement_html
):
    fixture.bodies["I"] = (
        "<p>11月1日（日曜） 開催情報</p><div class='kaisai_list_unit'><table>"
        f"<caption>4回東京11日</caption><tbody><tr><th>{changed_race}</th><td>"
        "<dl><dt>騎手変更</dt><dd>15番 <span>▲</span>和田 陽希（51.0kg）"
        f"<span>から</span><br>{replacement_html}"
        "</dd></dl></td></tr></tbody></table></div>"
    ).encode("cp932")
    if changed_race == 11:
        with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
            collect(fixture)
    else:
        assert collect(fixture)["win_place_quotes"][RID]["source"] == "jra_official"


@pytest.mark.parametrize("race_number", [2, 11])
def test_unknown_change_format_blocks_only_the_affected_race(fixture, race_number):
    fixture.bodies["I"] = (
        "<p>11月1日（日曜） 開催情報</p><div class='kaisai_list_unit'><table>"
        f"<caption>4回東京11日</caption><tbody><tr><th>{race_number}</th><td>"
        "<dl><dt>騎手変更</dt><dd>15番 内容を確認中</dd></dl>"
        "</td></tr></tbody></table></div>"
    ).encode("cp932")
    if race_number == 11:
        with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PAGE_PARSE_FAILED"):
            collect(fixture)
    else:
        assert collect(fixture)["win_place_quotes"][RID]["source"] == "jra_official"


@pytest.mark.parametrize("birth_date_matches", [True, False])
def test_collect_matches_changed_jockey_using_pinned_sources(fixture, birth_date_matches):
    from scripts.tests.test_source_exclusive180_entries import record

    day = O.parse_entries_day(fixture.bodies["D"].decode("cp932"), expected_date=DAY)
    field = next(block.payload.horses for block in day.races if block.race_id == RID)
    horse = next(r for r in field if r.jockey_id and r.jockey_weight and r.jockey_name)
    original = next(r for r in fixture.entry["native_rows"] if r["horse_id"] == horse.horse_id)
    original["jockey_id"] = "jrdb:jockey:10598"

    kza_file = fixture.tmp / "KZA261031.txt"
    kza_file.write_bytes(
        record("KZA", {"code": "10598", "name": "斎藤新", "birth_date": dt.date(2001, 2, 9)})
        + record("KZA", {
            "code": "10620", "name": horse.jockey_name.replace(" ", ""),
            "birth_date": dt.date(2004, 3, 9),
        })
    )
    profiles = fixture.tmp / "jra-profiles.jsonl"
    profiles.write_text(json.dumps({
        "kind": "jockey",
        "canonical_id": horse.jockey_id,
        "name": horse.jockey_name,
        "birth_date": "2004-03-09" if birth_date_matches else "2004-03-10",
        "fetched_at": "2026-10-31T10:00:00+09:00",
    }))
    fixture.collector.jockey_sources = {
        "kza": {
            "path": str(kza_file),
            "sha256": hashlib.sha256(kza_file.read_bytes()).hexdigest(),
            "observed_at": "2026-10-31T10:00:00+09:00",
        },
        "jra_profiles": {
            "path": str(profiles),
            "sha256": hashlib.sha256(profiles.read_bytes()).hexdigest(),
        },
    }
    fixture.bodies["I"] = (
        "<p>11月1日（日曜） 開催情報</p><div class='kaisai_list_unit'><table>"
        "<caption>4回東京11日</caption><tbody><tr><th>11</th><td><dl><dt>騎手変更</dt>"
        f"<dd>{horse.horse_number}番 斎藤 新（56.0kg）から "
        f"{horse.jockey_name}（{horse.jockey_weight}kg）に変更</dd>"
        "</dl></td></tr></tbody></table></div>"
    ).encode("cp932")
    if not birth_date_matches:
        with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
            collect(fixture)
        return
    result = collect(fixture)
    rider = next(r for r in result["receipts"] if r.get("person_changes_state") == "verified")
    proof = rider["jockey_changes"][str(horse.horse_number)]
    assert proof["jra_jockey_id"] == horse.jockey_id
    assert proof["entry_body_sha256"] == hashlib.sha256(fixture.bodies["D"]).hexdigest()
    values = next(row["values"] for row in rider["rows"] if row["horse_id"] == horse.horse_id)
    assert values["jockey_id"] == "jrdb:jockey:10620"
    assert values["jockey_weight"] == horse.jockey_weight
    profiles.write_text("{}")
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
        collect(fixture)


def test_real_parsers_make_pinned_whole_field_receipts_and_never_archive_odds(fixture):
    result = collect(fixture)
    assert (
        result["status"] == "OFFICIAL_LIVE_RECEIPTS"
        and result["business_rows_written"] == 0
    )
    assert result["receipt_shas"] == [O.identity_sha(r) for r in result["receipts"]]
    assert {r["kind"] for r in result["receipts"]} == {"header", "changes", "odds"}
    for receipt in result["receipts"]:
        assert len(receipt["rows"]) == 17 and receipt["source"] == "jra_official"
        assert (
            receipt["source_policy_sha256"] == fixture.digest
            and receipt["parser_source_sha256"]
        )
        assert not receipt["raw_redecode_available"]
    quote = next(r for r in result["receipts"] if r["kind"] == "odds")
    assert quote["official_at"] == "2026-11-01T08:22:00+09:00"
    assert quote["raw_retention_policy"] == "NO_RAW_RETENTION"
    snapshot = result["win_place_quotes"][RID]
    assert snapshot["win_odds_receipt_sha"] == O.identity_sha(quote)
    assert snapshot["body_sha256"] == quote["body_sha256"]
    assert snapshot["official_at"] == quote["official_at"]
    assert snapshot["observed_at"] == quote["observed_at"]
    assert snapshot["raw_retention_policy"] == "NO_RAW_RETENTION"
    assert len(snapshot["rows"]) == len(quote["rows"])
    assert any(
        1 <= r["values"]["place_low"] <= r["values"]["place_high"]
        for r in snapshot["rows"]
        if r["values"]["place_low"] is not None
    )
    for parsed, used in zip(snapshot["rows"], quote["rows"], strict=True):
        assert parsed["horse_id"] == used["horse_id"]
        assert parsed["values"]["win_odds"] == used["values"]["odds"]
    archived = list((fixture.tmp / "archive").rglob("*.html"))
    assert archived and all(p.read_bytes() != fixture.bodies["O"] for p in archived)
    assert (
        fixture.fetcher.requests_sent == len(fixture.policy.sent) == len(fixture.sent)
    )


def test_entries_cache_is_same_day_only_but_quotes_always_refresh(fixture):
    collect(fixture)
    collect(fixture)
    assert sum(url.endswith("accessD.html") for url in fixture.sent) == 1
    assert sum(url.endswith("accessO.html") for url in fixture.sent) == 2
    assert sum(url.endswith("accessI.html") for url in fixture.sent) == 2


def test_policy_change_blocks_before_next_send(fixture):
    fixture.value["netkeiba_enabled"] = True
    fixture.path.write_text(json.dumps(fixture.value))
    with pytest.raises(O.OfficialNotReady, match="SOURCE_POLICY_CHANGED"):
        collect(fixture)
    assert fixture.sent == []


def test_every_request_including_robots_rejects_nonofficial_origin(fixture):
    with pytest.raises(O.OfficialNotReady, match="NON_OFFICIAL_REQUEST_REFUSED"):
        fixture.fetcher.post(
            "https://race.netkeiba.com/JRADB/accessD.html", "synthetic", kind="entries"
        )
    assert fixture.sent == []


def test_shared_slot_policy_mutation_during_reservation_blocks_send(
    fixture, monkeypatch
):
    def mutate(url):
        fixture.path.write_text("{}")

    monkeypatch.setattr(fixture.policy, "pre_request", mutate)
    with pytest.raises(O.OfficialNotReady, match="SOURCE_POLICY_CHANGED"):
        collect(fixture)
    assert fixture.sent == []


def test_future_day_never_gets_current_price(fixture):
    day = DAY + dt.timedelta(days=1)
    with pytest.raises(O.OfficialNotReady, match="LIVE_PRICE_REQUIRES_CURRENT_DAY"):
        fixture.collector.collect_live(
            entry_receipt=fixture.entry,
            expected_entry_receipt_sha=O.identity_sha(fixture.entry),
            day=day,
            race_ids=[RID],
        )
    assert fixture.sent == []


def _collect_eve(fixture, monkeypatch, *, advance=True):
    observed = NOW - dt.timedelta(days=1) if advance else NOW
    monkeypatch.setattr(fixture.collector, "clock", lambda: observed)
    monkeypatch.setattr(fixture.fetcher, "_clock", lambda: observed)
    return collect_eve_odds(
        fixture.collector,
        entry_receipt=fixture.entry,
        expected_entry_receipt_sha=O.identity_sha(fixture.entry),
        day=DAY,
        race_id=RID,
    )


@pytest.mark.parametrize("prev_day_final", [False, True])
def test_eve_quote_retains_clock_label_and_no_raw_page(fixture, monkeypatch, prev_day_final):
    label = "前日最終オッズ" if prev_day_final else "8時22分現在オッズ"
    fixture.bodies["O"] = fixture.bodies["O"].replace(
        "8時22分現在オッズ".encode("cp932"), label.encode("cp932")
    )
    quote = _collect_eve(fixture, monkeypatch)
    expected_field = {
        (row["horse_id"], row["horse_number"]) for row in fixture.entry["native_rows"]
    }
    assert {(row["horse_id"], row["horse_number"]) for row in quote["rows"]} == expected_field
    assert quote["quote_kind"] == ("prev_day_final" if prev_day_final else "advance")
    assert quote["observed_at"] == (NOW - dt.timedelta(days=1)).isoformat()
    assert quote["official_time_label"] == label
    assert quote["official_at"] is None
    assert quote["odds_raw_retained"] is False
    assert not (fixture.tmp / "archive").exists()


def test_eve_quote_cannot_be_captured_on_race_day(fixture, monkeypatch):
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_EVE_DAY_REQUIRED"):
        _collect_eve(fixture, monkeypatch, advance=False)
    assert fixture.sent == []


@pytest.mark.parametrize("all_blank", [False, True])
def test_eve_quote_distinguishes_missing_market_from_incomplete_prices(fixture, monkeypatch, all_blank):
    parse = fixture.collector.parsers["odds"]

    def missing_price(*args, **kwargs):
        price = parse(*args, **kwargs)
        return replace(price, rows=tuple(
            replace(row, win_odds=None) if all_blank or index == 0 else row
            for index, row in enumerate(price.rows)
        ))

    monkeypatch.setitem(fixture.collector.parsers, "odds", missing_price)
    expected = "OFFICIAL_EVE_QUOTE_NOT_PUBLISHED" if all_blank else "OFFICIAL_EVE_PRICE_INCOMPLETE"
    with pytest.raises(O.OfficialNotReady, match=expected):
        _collect_eve(fixture, monkeypatch)


def test_eve_quote_requires_the_same_canonical_field(fixture, monkeypatch):
    fixture.entry["native_rows"][0]["horse_id"] = "2022000000"
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_CANONICAL_FIELD_DIFFERS"):
        _collect_eve(fixture, monkeypatch)


def test_explicit_jockey_change_without_crosswalk_is_not_guessed(fixture):
    change = O.parse_changes(fixture.bodies["I"].decode("cp932"), expected_date=DAY)[0]
    fixture.collector.parsers["changes"] = lambda *a, **k: (
        replace(change, race_id=RID, kind="jockey"),
    )
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
        collect(fixture)
    assert not any(url.endswith("accessO.html") for url in fixture.sent)


def test_prev_day_final_price_refused_as_live(fixture):
    parser = fixture.collector.parsers["odds"]
    fixture.collector.parsers["odds"] = lambda *a, **k: replace(
        parser(*a, **k), kind="prev_day_final", official_at=None
    )
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_CURRENT_PRICE_REQUIRED"):
        collect(fixture)


def test_official_horse_pair_mismatch_is_not_mapped_or_matched_by_name(fixture):
    fixture.entry["native_rows"][0]["horse_id"] = "2022000000"
    with pytest.raises(O.OfficialNotReady, match="OFFICIAL_CANONICAL_FIELD_DIFFERS"):
        collect(fixture)


def test_unknown_track_state_never_uses_database_or_old_header(fixture):
    fixture.bodies["J"] = b'{"kaisai_info": []}'
    with pytest.raises(
        O.OfficialNotReady, match="OFFICIAL_CURRENT_TRACK_STATUS_MISSING"
    ):
        collect(fixture)


def test_cancellation_number_can_be_recovered_only_from_canonical_blood_id():
    field = {1: {"horse_id": "2022000001"}}
    row = SimpleNamespace(horse_id="2022000001", horse_number=None)
    assert O._canonical_rows([row], field) == {1: row}
    row.horse_id = None
    with pytest.raises(
        O.OfficialNotReady, match="CANONICAL_OFFICIAL_HORSE_ID_REQUIRED"
    ):
        O._canonical_rows([row], field)


def test_results_and_payouts_have_separate_raw_source_receipts_without_upsert(fixture):
    day = dt.date(2026, 10, 31)
    page = O.parse_results_day(fixture.bodies["S"].decode("cp932"), expected_date=day)
    block = next(b for b in page.races if b.state == "published")
    entry = entry_receipt(block.payload.rows, day=day, rid=block.race_id)
    result = fixture.collector.collect_settlement(
        entry_receipt=entry,
        expected_entry_receipt_sha=O.identity_sha(entry),
        day=day,
        race_ids=[block.race_id],
    )
    assert result["business_rows_written"] == 0
    assert [r["kind"] for r in result["receipts"]] == ["results", "payouts"]
    assert all(r["parser_source_sha256"] for r in result["receipts"])


def test_collected_real_parser_receipts_feed_native_projection_without_db(fixture):
    import pandas as pd
    from horseracing_live import source_exclusive180 as L
    from horseracing_training.source_exclusive180.dataset import (
        NativeDataset,
        native_frame_sha,
    )

    entry = fixture.entry
    entry.update(
        status="STAGED",
        horse_master_used_as_identity_only=True,
        observed_at="2026-10-31T20:00:00+09:00",
    )
    for row in entry["native_rows"]:
        for column in L.JRDB_COLUMNS:
            row.setdefault(column, None)
        row.update(
            post_time="2026-11-01T15:40:00+09:00",
            entry_status="started",
            jockey_id="jrdb:jockey:00123",
            trainer_id="jrdb:trainer:00456",
            venue_code="05",
            race_number=11,
            distance=2000,
            track_type="芝",
            race_class="オープン",
            age=DAY.year - int(row["horse_id"][:4]),
            sex="牡",
            sire_line="1104",
            damsire_line="1102",
        )
    history_row = {c: None for c in L.RAW_COLUMNS}
    history_row.update(
        race_id="202605041001",
        horse_id="2022105102",
        horse_number=1,
        race_date=pd.Timestamp("2026-10-31"),
        jockey_id="jrdb:jockey:00123",
        trainer_id="jrdb:trainer:00456",
    )
    raw_frame = pd.DataFrame([history_row])
    history = NativeDataset(
        raw_frame,
        pd.DataFrame(),
        pd.DataFrame(),
        {
            "source_contract_version": L.VERSION,
            "source_contract_sha": L.CONTRACT_SHA,
            "status": "DATA_READY",
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": native_frame_sha(raw_frame),
        },
    )
    result = collect(fixture)
    projection = L.build_native_live_projection(
        history,
        entry_receipt=entry,
        expected_entry_receipt_sha=O.identity_sha(entry),
        official_receipts=result["receipts"],
        expected_official_receipt_shas=result["receipt_shas"],
        expected_history_sha=history.audit["raw_rows_sha"],
        day=DAY,
        cutoff=NOW,
        policy=fixture.value,
        race_ids=[RID],
    )
    assert (
        projection.audit["status"] == "NATIVE_LIVE_READY"
        and len(projection.current_rows) == 17
    )
    assert set(projection.current_rows.going) == {"良"} and set(
        projection.current_rows.weather
    ) == {"晴"}
    proof = projection.field_evidence
    assert set(proof.loc[proof.column.eq("going"), "body_sha256"]) == {
        hashlib.sha256(fixture.bodies["J"]).hexdigest()
    }
