"""Official-only parsed receipts. No DB identities, upserts, or odds-page archive."""

from __future__ import annotations

from dataclasses import asdict
import datetime as dt
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from horseracing_scrape.jra.fetch import JraFetcher
from horseracing_scrape.jra.models import KIND_CHANGES, KIND_ACCESS_J, archivable
from horseracing_scrape.jra.navigate import (
    CHANGES_CNAME,
    CHANGES_URL,
    ACCESS_J_URL,
    ACCESS_J_CNAME,
    Walker,
)
from horseracing_scrape.jra.parse.baba import parse_kaisai_info
from horseracing_scrape.jra.parse.changes import parse_changes
from horseracing_scrape.jra.parse.entries import parse_entries_day
from horseracing_scrape.jra.parse.odds import parse_win_odds
from horseracing_scrape.jra.parse.payouts import parse_payouts_day
from horseracing_scrape.jra.parse.results import parse_results_day
from horseracing_scrape.jrdb.normalize import norm_name
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
)

from scripts.source_exclusive180.jockeys import JockeyCrosswalk, JockeyMatchRequired
from scripts.source_exclusive180.serving_policy import validate_serving_policy

JST = dt.timezone(dt.timedelta(hours=9))
SHA = re.compile(r"[a-f0-9]{64}")


class OfficialNotReady(ValueError):
    """Fixed code only; never includes a cname, raw member value, or credential."""


def require(value, reason):
    if not value:
        raise OfficialNotReady(reason)


def _origin(url):
    try:
        value = urlsplit(url)
        require(
            value.scheme == "https"
            and value.hostname in {"www.jra.go.jp", "jra.go.jp"}
            and not value.username
            and not value.password
            and value.port in (None, 443),
            "NON_OFFICIAL_REQUEST_REFUSED",
        )
    except (TypeError, ValueError):
        raise OfficialNotReady("NON_OFFICIAL_REQUEST_REFUSED") from None


def _time(value):
    require(
        isinstance(value, dt.datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None,
        "OFFICIAL_AWARE_CLOCK_REQUIRED",
    )
    return value


def _policy(path, expected):
    path = Path(path).absolute()
    require(
        SHA.fullmatch(str(expected)) is not None
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "PINNED_SOURCE_POLICY_REQUIRED",
    )
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "SOURCE_POLICY_CHANGED")
    try:
        value = json.loads(raw)
        validate_serving_policy(value)
    except (ValueError, TypeError, AttributeError):
        raise OfficialNotReady("SOURCE_POLICY_NOT_EXCLUSIVE") from None
    require(
        value.get("shared_limiter_enabled") is True
        and value.get("collection_paused") is not True,
        "OFFICIAL_COLLECTION_NOT_ALLOWED",
    )
    return value


class PinnedOfficialPoliteness:
    """JraFetcher invokes this for every robots/GET/POST send, including retries."""

    def __init__(self, delegate, path, expected):
        self.delegate, self.path, self.expected = delegate, Path(path), expected
        value = _policy(path, expected)
        require(
            getattr(delegate, "min_interval_s", 0)
            >= value["jra_official_interval_seconds"],
            "SHARED_OFFICIAL_INTERVAL_TOO_SHORT",
        )

    def __getattr__(self, key):
        return getattr(self.delegate, key)

    def pre_request(self, url):
        _origin(url)
        _policy(self.path, self.expected)
        self.delegate.pre_request(url)
        _policy(self.path, self.expected)


def make_official_fetcher(
    *,
    shared_policy,
    source_policy_path,
    expected_policy_sha,
    client,
    robots_cache_store,
    capture_guard,
    wait_for_capture=None,
    clock=lambda: dt.datetime.now(dt.UTC),
    archive_dir=None,
):
    """Caller supplies the explicitly connected shared limiter and owned HTTP client."""
    require(
        client is not None and getattr(client, "follow_redirects", True) is False,
        "EXPLICIT_NONREDIRECTING_CLIENT_REQUIRED",
    )
    require(
        robots_cache_store is not None and callable(capture_guard),
        "SHARED_ROBOTS_AND_CAPTURE_GUARD_REQUIRED",
    )
    policy = PinnedOfficialPoliteness(
        shared_policy, source_policy_path, expected_policy_sha
    )
    fetcher = JraFetcher(
        policy=policy,
        capture_guard=capture_guard,
        wait_for_capture=wait_for_capture,
        archive_dir=archive_dir,
        client=client,
        robots_cache_store=robots_cache_store,
        respect_robots=True,
        clock=clock,
    )
    fetcher.source_exclusive180_policy_sha = expected_policy_sha
    return fetcher


def _field(entry, pin, day, race_ids):
    require(identity_sha(entry) == pin, "PINNED_ENTRY_RECEIPT_CHANGED")
    require(
        entry.get("source_contract_version") == VERSION
        and entry.get("source_contract_sha") == CONTRACT_SHA
        and entry.get("legacy_mapping_dependency") is False
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("day") == day.isoformat(),
        "NATIVE_ENTRY_RECEIPT_REQUIRED",
    )
    raw_shas = entry.get("raw_sha256", {})
    require(
        set(raw_shas) == {"BAC", "KYI", "UKC"}
        and all(SHA.fullmatch(str(s)) for s in raw_shas.values()),
        "NATIVE_ENTRY_RAW_PINS_REQUIRED",
    )
    rows = entry.get("native_rows", [])
    require(rows and len(rows) == entry.get("entries"), "NATIVE_ENTRY_FIELD_INCOMPLETE")
    ids = {r["race_id"] for r in rows}
    require(
        len(ids) == entry.get("races")
        and isinstance(race_ids, (list, tuple))
        and race_ids
        and len(race_ids) == len(set(race_ids))
        and set(race_ids) <= ids,
        "EXPLICIT_RACE_SCOPE_REQUIRED",
    )
    result = {rid: {} for rid in race_ids}
    for row in rows:
        rid, hid, number = (
            row.get("race_id"),
            row.get("horse_id"),
            row.get("horse_number"),
        )
        require(
            isinstance(rid, str)
            and re.fullmatch(r"[0-9]{12}", rid)
            and isinstance(hid, str)
            and re.fullmatch(r"[0-9]{10}", hid)
            and type(number) is int
            and 1 <= number <= 18,
            "CANONICAL_ENTRY_KEYS_REQUIRED",
        )
        if rid in result:
            require(
                number not in result[rid]
                and hid not in {r["horse_id"] for r in result[rid].values()},
                "CANONICAL_ENTRY_FIELD_AMBIGUOUS",
            )
            result[rid][number] = row
    return result


def _canonical_rows(parsed, field):
    """A lost cancellation number may be recovered only from its canonical blood ID."""
    by_id = {row["horse_id"]: n for n, row in field.items()}
    result = {}
    for row in parsed:
        hid, n = row.horse_id, row.horse_number
        require(
            isinstance(hid, str) and re.fullmatch(r"[0-9]{10}", hid),
            "CANONICAL_OFFICIAL_HORSE_ID_REQUIRED",
        )
        if n is None:
            n = by_id.get(hid)
        require(
            type(n) is int
            and n in field
            and field[n]["horse_id"] == hid
            and n not in result,
            "OFFICIAL_CANONICAL_FIELD_DIFFERS",
        )
        result[n] = row
    require(set(result) == set(field), "OFFICIAL_WHOLE_FIELD_REQUIRED")
    return result


class OfficialCollector:
    """One run's cache contains entries only; odds/current cnames are never cached."""

    def __init__(
        self,
        *,
        fetcher,
        policy_path,
        expected_policy_sha,
        clock=lambda: dt.datetime.now(dt.UTC),
        walker_factory=Walker,
        entries_parser=parse_entries_day,
        changes_parser=parse_changes,
        odds_parser=parse_win_odds,
        results_parser=parse_results_day,
        payouts_parser=parse_payouts_day,
        baba_parser=parse_kaisai_info,
        jockey_sources=None,
    ):
        _policy(policy_path, expected_policy_sha)
        require(
            getattr(fetcher, "source_exclusive180_policy_sha", None)
            == expected_policy_sha,
            "PINNED_OFFICIAL_FETCHER_REQUIRED",
        )
        self.fetcher, self.policy_path, self.policy_sha = (
            fetcher,
            Path(policy_path),
            expected_policy_sha,
        )
        self.clock, self.walker_factory = clock, walker_factory
        self.jockey_sources = jockey_sources
        self.parsers = dict(
            entries=entries_parser,
            changes=changes_parser,
            odds=odds_parser,
            results=results_parser,
            payouts=payouts_parser,
            baba=baba_parser,
        )
        self.entries_cache = {}

    def _response(self, response, day):
        _policy(self.policy_path, self.policy_sha)
        _origin(response.url)
        now = _time(self.clock())
        observed = _time(response.fetched_at)
        require(
            response.status == 200
            and hashlib.sha256(response.raw).hexdigest() == response.raw_sha256,
            "OFFICIAL_RESPONSE_BYTES_NOT_VERIFIED",
        )
        require(
            observed <= now
            and observed.astimezone(JST).date() == now.astimezone(JST).date(),
            "OFFICIAL_RESPONSE_NOT_FROM_CURRENT_RUN_DAY",
        )
        return response

    def _pages(self, route, day, venue):
        _policy(self.policy_path, self.policy_sha)
        key = (day, venue, self.clock().astimezone(JST).date())
        if route == "entries" and key in self.entries_cache:
            return self.entries_cache[key]
        walker = self.walker_factory(self.fetcher, date=day)
        pages = [
            (
                self._response(resp, day),
                self._parse(route, resp, day),
            )
            for _link, resp in walker.day_pages(route, venue=venue)
        ]
        require(pages, "OFFICIAL_DATE_NOT_PUBLISHED")
        if route == "entries":
            self.entries_cache[key] = pages
        return pages

    def _parse(self, route, response, day, **options):
        try:
            if route == "baba":
                return self.parsers[route](
                    response.text, fetched_at=response.fetched_at
                )
            return self.parsers[route](response.text, expected_date=day, **options)
        except ValueError:
            raise OfficialNotReady("OFFICIAL_PAGE_PARSE_FAILED") from None

    def _block(self, route, day, rid):
        matches = [
            (response, block)
            for response, page in self._pages(route, day, rid[4:6])
            for block in page.races
            if block.race_id == rid
        ]
        require(matches, "OFFICIAL_RACE_NOT_PUBLISHED")
        require(len(matches) == 1, "OFFICIAL_RACE_BLOCK_NOT_UNIQUE")
        response, block = matches[0]
        require(
            block.state == "published" and block.payload is not None,
            "OFFICIAL_RACE_NOT_PUBLISHED",
        )
        return response, block.payload

    def _parser_pins(self, route):
        path = inspect.getsourcefile(self.parsers[route])
        require(
            path is not None and Path(path).is_file(),
            "OFFICIAL_PARSER_SOURCE_NOT_PINNABLE",
        )
        return {route: hashlib.sha256(Path(path).read_bytes()).hexdigest()}

    def _receipt(
        self, response, *, kind, day, rid, field, values, parser_route=None, **extra
    ):
        route = parser_route or ("entries" if kind == "header" else kind)
        return {
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "source": "jra_official",
            "kind": kind,
            "race_id": rid,
            "race_date": day.isoformat(),
            "source_url": response.url,
            "body_sha256": response.raw_sha256,
            "observed_at": response.fetched_at.isoformat(),
            "source_policy_sha256": self.policy_sha,
            "parser_source_sha256": self._parser_pins(route),
            "raw_redecode_available": False,
            "raw_retention_policy": "ARCHIVABLE_SOURCE_KIND"
            if archivable(response.kind)
            else "NO_RAW_RETENTION",
            "rows": [
                {
                    "horse_id": field[n]["horse_id"],
                    "horse_number": n,
                    "values": values[n],
                }
                for n in sorted(field)
            ],
            **extra,
        }

    def collect_headers(
        self, *, entry_receipt, expected_entry_receipt_sha, day, race_ids
    ):
        """Future entries are permitted; these receipts never assert a live quote."""
        field_by_race = _field(entry_receipt, expected_entry_receipt_sha, day, race_ids)
        receipts = []
        for rid, field in field_by_race.items():
            response, entry = self._block("entries", day, rid)
            _canonical_rows(entry.horses, field)
            header = entry.race
            require(
                header.race_id == rid
                and header.race_date == day
                and header.post_time is not None,
                "OFFICIAL_HEADER_NOT_COMPLETE",
            )
            provided = {"post_time": header.post_time.isoformat()}
            for column in (
                "going",
                "weather",
                "distance",
                "track_type",
                "race_class",
                "grade",
                "prize_money",
            ):
                if getattr(header, column) is not None:
                    provided[column] = getattr(header, column)
            values = {n: dict(provided) for n in field}
            receipts.append(
                self._receipt(
                    response,
                    kind="header",
                    day=day,
                    rid=rid,
                    field=field,
                    values=values,
                )
            )
        return receipts

    def collect_live(self, *, entry_receipt, expected_entry_receipt_sha, day, race_ids):
        """Header → changes → current quote. A previous-day/final price is rejected."""
        require(
            day == _time(self.clock()).astimezone(JST).date(),
            "LIVE_PRICE_REQUIRES_CURRENT_DAY",
        )
        fields = _field(entry_receipt, expected_entry_receipt_sha, day, race_ids)
        win_place_quotes = {}
        before = self.fetcher.requests_sent
        receipts = self.collect_headers(
            entry_receipt=entry_receipt,
            expected_entry_receipt_sha=expected_entry_receipt_sha,
            day=day,
            race_ids=race_ids,
        )
        _policy(self.policy_path, self.policy_sha)
        response = self._response(
            self.fetcher.post(CHANGES_URL, CHANGES_CNAME, kind=KIND_CHANGES), day
        )
        changes = self._parse("changes", response, day, race_ids=fields.keys())
        rider_changes = [
            change for change in changes if change.kind == "jockey" and change.race_id in fields
        ]
        crosswalk = None
        if rider_changes:
            try:
                crosswalk = JockeyCrosswalk(self.jockey_sources, observed_at=response.fetched_at)
            except JockeyMatchRequired:
                raise OfficialNotReady("OFFICIAL_PERSON_CROSSWALK_REQUIRED") from None
        _policy(self.policy_path, self.policy_sha)
        baba_response = self._response(
            self.fetcher.post(ACCESS_J_URL, ACCESS_J_CNAME, kind=KIND_ACCESS_J), day
        )
        readings = self._parse("baba", baba_response, day)
        baba = {}
        for reading in readings:
            key = (reading.venue_code, reading.item)
            require(key not in baba, "OFFICIAL_TRACK_STATUS_AMBIGUOUS")
            baba[key] = reading.value_text
        for rid, field in fields.items():
            entries_response, entry = self._block("entries", day, rid)
            entry_rows = _canonical_rows(entry.horses, field)
            race_changes = [change for change in rider_changes if change.race_id == rid]
            changed_numbers = {change.horse_number for change in race_changes}
            require(
                len(race_changes) == len(changed_numbers)
                and changed_numbers <= set(field)
                and all(change.new_jockey_name for change in race_changes),
                "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
            )
            if any(
                norm_name(change.new_jockey_name)
                != norm_name(entry_rows[change.horse_number].jockey_name)
                for change in race_changes
            ):
                # A shared entries page can predate the change notice.
                self.entries_cache.pop((day, rid[4:6], day), None)
                receipts = [receipt for receipt in receipts if receipt["race_id"] != rid]
                receipts.extend(
                    self.collect_headers(
                        entry_receipt=entry_receipt,
                        expected_entry_receipt_sha=expected_entry_receipt_sha,
                        day=day,
                        race_ids=[rid],
                    )
                )
                entries_response, entry = self._block("entries", day, rid)
                entry_rows = _canonical_rows(entry.horses, field)
            jockey_proofs = {}
            for change in race_changes:
                number = change.horse_number
                try:
                    jockey_proofs[str(number)] = crosswalk.resolve(
                        change,
                        original_id=field[number].get("jockey_id"),
                        official_entry=entry_rows[number],
                        entry_body_sha256=entries_response.raw_sha256,
                    )
                except JockeyMatchRequired:
                    raise OfficialNotReady("OFFICIAL_PERSON_CROSSWALK_REQUIRED") from None
                weight = entry_rows[number].jockey_weight
                require(
                    weight is not None and math.isfinite(weight) and weight > 0,
                    "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
                )
            track_item = {
                "芝": "going_turf",
                "ダ": "going_dirt",
                "ダート": "going_dirt",
            }.get(entry.race.track_type)
            require(
                track_item is not None
                and baba.get((rid[4:6], track_item))
                and baba.get((rid[4:6], "weather")),
                "OFFICIAL_CURRENT_TRACK_STATUS_MISSING",
            )
            receipts.append(
                self._receipt(
                    baba_response,
                    kind="header",
                    day=day,
                    rid=rid,
                    field=field,
                    values={
                        n: {
                            "going": baba[rid[4:6], track_item],
                            "weather": baba[rid[4:6], "weather"],
                        }
                        for n in field
                    },
                    parser_route="baba",
                )
            )
            statuses = {n: row.entry_status for n, row in entry_rows.items()}
            current_post = entry.race.post_time
            for change in (x for x in changes if x.race_id == rid):
                if change.kind in {"cancel", "exclude"}:
                    require(
                        change.horse_number in field, "OFFICIAL_CHANGE_FIELD_DIFFERS"
                    )
                    statuses[change.horse_number] = (
                        "cancelled" if change.kind == "cancel" else "excluded"
                    )
                elif change.kind == "post_time":
                    require(
                        change.new_post_time is not None,
                        "OFFICIAL_CHANGED_POST_TIME_MISSING",
                    )
                    receipts.append(
                        self._receipt(
                            response,
                            kind="header",
                            day=day,
                            rid=rid,
                            field=field,
                            values={
                                n: {"post_time": change.new_post_time.isoformat()}
                                for n in field
                            },
                            parser_route="changes",
                        )
                    )
                    current_post = change.new_post_time
            require(
                current_post is not None and _time(self.clock()) < _time(current_post),
                "OFFICIAL_LIVE_RACE_ALREADY_STARTED",
            )
            change_values = {n: {"entry_status": statuses[n]} for n in field}
            for number in changed_numbers:
                change_values[number].update(
                    jockey_id=jockey_proofs[str(number)]["jockey_id"],
                    jockey_weight=entry_rows[number].jockey_weight,
                )
            receipts.append(
                self._receipt(
                    response,
                    kind="changes",
                    day=day,
                    rid=rid,
                    field=field,
                    values=change_values,
                    person_changes_state="verified" if jockey_proofs else "none",
                    supporting_body_sha256=[entries_response.raw_sha256],
                    **({"jockey_changes": jockey_proofs} if jockey_proofs else {}),
                )
            )
            walker = self.walker_factory(self.fetcher, date=day)
            found = []
            for _day, _label, quote_response in walker.odds_pages(
                venue=rid[4:6], want={(rid[4:6], int(rid[-2:]))}
            ):
                quote_response = self._response(quote_response, day)
                quote = self._parse("odds", quote_response, day)
                if quote.race_id == rid:
                    found.append((quote_response, quote))
            require(len(found) == 1, "OFFICIAL_LIVE_QUOTE_NOT_UNIQUE")
            quote_response, quote = found[0]
            require(
                quote.kind == "current"
                and quote.official_at is not None
                and _time(quote.official_at) <= quote_response.fetched_at,
                "OFFICIAL_CURRENT_PRICE_REQUIRED",
            )
            quote_rows = _canonical_rows(quote.rows, field)
            win_receipt = self._receipt(
                quote_response,
                kind="odds",
                day=day,
                rid=rid,
                field=field,
                values={n: {"odds": r.win_odds} for n, r in quote_rows.items()},
                official_at=quote.official_at.isoformat(),
            )
            receipts.append(win_receipt)
            current = {}
            for n, row in quote_rows.items():
                require(
                    row.entry_status == statuses[n],
                    "OFFICIAL_CANCELLATION_SNAPSHOTS_DIFFER",
                )
                current[n] = {"entry_status": row.entry_status}
                if n in changed_numbers:
                    require(
                        row.jockey_weight is None
                        or row.jockey_weight == entry_rows[n].jockey_weight,
                        "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
                    )
                for column in ("weight", "weight_diff", "jockey_weight"):
                    value = getattr(row, column)
                    if value is not None:
                        current[n][column] = value
            receipts.append(
                self._receipt(
                    quote_response,
                    kind="changes",
                    day=day,
                    rid=rid,
                    field=field,
                    values=current,
                    person_changes_state="none",
                    supporting_body_sha256=[response.raw_sha256],
                    parser_route="odds",
                )
            )
            if quote_response.fetched_at < current_post:
                values = {}
                for number, row in quote_rows.items():
                    low, high = row.place_low, row.place_high
                    if low is None or high is None or not (1 <= low <= high < math.inf):
                        low = high = None
                    win = row.win_odds
                    values[number] = {
                        "win_odds": win if win is not None and 1 <= win < math.inf else None,
                        "place_low": low,
                        "place_high": high,
                        "entry_status": row.entry_status,
                    }
                win_place_quotes[rid] = self._receipt(
                    quote_response,
                    kind="win_place_odds",
                    day=day,
                    rid=rid,
                    field=field,
                    values=values,
                    parser_route="odds",
                    official_at=quote.official_at.isoformat(),
                    scheduled_post_at=current_post.isoformat(),
                    win_odds_receipt_sha=identity_sha(win_receipt),
                )
        return {
            "status": "OFFICIAL_LIVE_RECEIPTS",
            "receipts": receipts,
            "receipt_shas": [identity_sha(r) for r in receipts],
            "win_place_quotes": win_place_quotes,
            "entry_receipt_sha": expected_entry_receipt_sha,
            "requests_sent": self.fetcher.requests_sent - before,
            "business_rows_written": 0,
            "odds_raw_retained": False,
        }

    def collect_settlement(
        self, *, entry_receipt, expected_entry_receipt_sha, day, race_ids
    ):
        """Results and payouts remain separate receipt kinds, never live model inputs."""
        require(
            day <= _time(self.clock()).astimezone(JST).date(),
            "FUTURE_SETTLEMENT_REFUSED",
        )
        fields = _field(entry_receipt, expected_entry_receipt_sha, day, race_ids)
        result = []
        for rid, field in fields.items():
            response, race = self._block("results", day, rid)
            require(
                race.race.race_id == rid and race.race.race_date == day,
                "OFFICIAL_RESULT_SCOPE_DIFFERS",
            )
            require(
                race.race.post_time is not None
                and _time(race.race.post_time) < _time(self.clock()),
                "OFFICIAL_RESULT_PRECEDES_POST",
            )
            parsed = _canonical_rows(race.rows, field)
            payout_response, payouts = self._block("payouts", day, rid)
            values = {n: asdict(row) for n, row in parsed.items()}
            result.append(
                self._receipt(
                    response,
                    kind="results",
                    day=day,
                    rid=rid,
                    field=field,
                    values=values,
                    lap_times=list(race.lap_times),
                    pace_last_4f=race.pace_last_4f,
                    pace_last_3f=race.pace_last_3f,
                    race_header=asdict(race.race),
                    block_state="published",
                )
            )
            result.append(
                {
                    "source_contract_version": VERSION,
                    "source_contract_sha": CONTRACT_SHA,
                    "source": "jra_official",
                    "kind": "payouts",
                    "race_id": rid,
                    "race_date": day.isoformat(),
                    "source_url": payout_response.url,
                    "body_sha256": payout_response.raw_sha256,
                    "observed_at": payout_response.fetched_at.isoformat(),
                    "payouts": asdict(payouts),
                    "block_state": "published",
                }
            )
            result[-1].update(
                source_policy_sha256=self.policy_sha,
                parser_source_sha256=self._parser_pins("payouts"),
                raw_redecode_available=False,
                raw_retention_policy="ARCHIVABLE_SOURCE_KIND",
            )
        return {
            "status": "OFFICIAL_SETTLEMENT_RECEIPTS",
            "receipts": result,
            "receipt_shas": [identity_sha(r) for r in result],
            "business_rows_written": 0,
        }
