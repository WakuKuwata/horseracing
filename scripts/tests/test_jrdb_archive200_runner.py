"""Generated calendars/policies/ZIPs and isolated HTTP transport; no real requests."""

import datetime as dt
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
import zipfile

import httpx
import pytest

from horseracing_scrape.jrdb.errors import JrdbStartupRefused
from horseracing_scrape.jrdb.fetch import Credentials, url_tyokuzen
from scripts.jrdb_archive200 import catalog as C
from scripts.jrdb_archive200 import queue as Q
from scripts.jrdb_archive200 import runner as R
from scripts.jrdb_archive200.store import ArchiveStore

JST = dt.timezone(dt.timedelta(hours=9))
DAY = dt.date(2026, 11, 19)
MEMBER = "https://jrdb.com/member/"


def now(day=DAY, hour=12, minute=0):
    return dt.datetime.combine(day, dt.time(hour, minute), JST)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refused(*a, **kw):
        raise AssertionError("real network is forbidden in generated archive tests")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket.socket, "connect_ex", refused)


@pytest.fixture
def local(tmp_path, monkeypatch):
    owner = tmp_path.resolve()
    base = owner / "archive"
    base.mkdir(mode=0o700)
    policy = owner / "source-operations.json"
    document = {
        "collection_paused": False,
        "jrdb_enabled": True,
        "allowed_sources": ["jrdb", "jra_official"],
        "shared_limiter_enabled": True,
        "jrdb_interval_seconds": 5,
        "jrdb_archive_blackout": True,
        "capture_only_dates": ["2026-11-21", "2026-11-22"],
    }
    policy.write_text(json.dumps(document))
    policy.chmod(0o600)
    calendar = {
        "coverage_from": "2026-01-01",
        "coverage_through": "2026-12-31",
        "venues_by_day": {"2026-11-21": ["05", "08"], "2026-11-22": ["05", "08"]},
    }
    config = {"official_calendar": calendar}
    settings = {"policy_path": str(policy)}
    monkeypatch.setattr(R, "ROOT", owner)
    monkeypatch.setattr(R, "BASE", base)
    monkeypatch.setattr(R.common, "load_settings", lambda _: (settings, config, {}))
    with closing(Q.connect(owner / "queue.sqlite3")) as conn:
        yield SimpleNamespace(
            owner=owner,
            base=base,
            policy=policy,
            document=document,
            calendar=calendar,
            config=config,
            settings=settings,
            connection=conn,
        )


def add(conn, urls, reference=DAY):
    with conn:
        Q.add(conn, [C.classify(u, reference) for u in urls])


def stamp(conn, url, *, last_attempt=None, last_success=None):
    with conn:
        conn.execute(
            "UPDATE targets SET last_attempt=?,last_success=? WHERE url=?",
            (last_attempt, last_success, url),
        )


def test_weekday_history_plans_advertised_archive_but_meeting_has_no_history(local):
    archive = MEMBER + "datazip/Sed/SED_2025.zip"
    add(local.connection, [archive])
    selected = R.file_job(local.connection, local.calendar, now())
    assert selected[0].url == archive and selected[0].variant == "archive"
    meeting = dt.date(2026, 11, 21)
    assert R.file_job(local.connection, local.calendar, now(meeting, 12)) is None
    assert R.file_job(local.connection, local.calendar, now(meeting, 20)) is None
    # An exceptional weekday meeting is also excluded from historical work.
    exceptional = copy_calendar(local.calendar)
    exceptional["venues_by_day"][DAY.isoformat()] = ["05"]
    assert R.file_job(local.connection, exceptional, now()) is None


def test_tick_uses_active_morning_settings_without_changing_archive_window(local, monkeypatch):
    loaded = []

    def load_settings(path):
        loaded.append(path)
        return local.settings, local.config, {}

    monkeypatch.setattr(R.common, "load_settings", load_settings)
    meeting = dt.date(2026, 11, 21)
    result = R._tick(local.connection, send=False, now_clock=lambda: now(meeting, 8))
    assert loaded == [R.SETTINGS]
    assert loaded[0].name == "jrdb-morning184-20261128.json"
    assert result["status"] == "WAITING_FOR_NEXT_SLOT"


def test_extra_morning_refresh_uses_known_day_types_once_even_if_previously_captured(local, monkeypatch):
    day = dt.date(2026, 11, 21)
    t = now(day, 7, 45)
    urls = [MEMBER + "datazip/Kyi/2026/KYI261121.zip",
            MEMBER + "datazip/Kab/2026/KAB261121.zip",
            MEMBER + "datazip/Kab/2026/KAB261122.zip",
            MEMBER + "datazip/Sed/2026/SED261121.zip"]
    add(local.connection, urls, reference=day)
    stamp(local.connection, urls[1], last_success=(t - dt.timedelta(days=1)).isoformat())
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": now(day, 10)})
    target, slot, context = R.morning_job(local.connection, local.config, t)
    assert target.kind == "KAB" and target.day == day and slot == "morning8/2026-11-21/KAB"
    assert context["content_status"] == "UNCLASSIFIED_RAW" and context["prediction_input"] is False
    request = Q.begin(local.connection, target, t, slot=slot, context=context)
    Q.finish(local.connection, request, target, "CAPTURED", receipt_sha="a" * 64)
    following = R.morning_job(local.connection, local.config, t + dt.timedelta(minutes=1))
    assert following[0].kind == "SED" and following[2]["prediction_input"] is False
    report = R.morning_coverage(local.connection, day.isoformat())
    assert report["types"]["KAB"]["morning_outcome"] == "CAPTURED"
    assert report["types"]["KAB"]["content_status"] == "UNVERIFIED_RAW"
    assert report["types"]["KAB"]["state"] == "RECEIVED_UNVERIFIED"
    assert report["types"]["SED"]["morning_outcome"] is None
    assert report["types"]["SED"]["state"] == "NOT_ATTEMPTED"
    assert report["catalog_completeness_proven"] is False


def test_extra_morning_coverage_distinguishes_absence_from_prior_copy(local):
    day = dt.date(2026, 11, 21)
    urls = [MEMBER + "datazip/Kab/2026/KAB261121.zip", MEMBER + "datazip/Sed/2026/SED261121.zip"]
    add(local.connection, urls, reference=day)
    t = now(day, 7, 45)
    stamp(local.connection, urls[0], last_success=(t - dt.timedelta(days=1)).isoformat())
    target = C.classify(urls[1], day)
    request = Q.begin(local.connection, target, t, slot="morning8/2026-11-21/SED", context={})
    Q.finish(local.connection, request, target, "NOT_LISTED_AT_SOURCE")
    state = R.morning_coverage(local.connection, day.isoformat())["types"]
    assert state["KAB"]["state"] == "PRIOR_CAPTURE_NOT_REFRESHED"
    assert state["SED"]["state"] == "NOT_LISTED_AT_FETCH"


@pytest.mark.parametrize("offset", [90, 60, 30, 15, 5])
def test_extra_morning_refresh_respects_all_prediction_slots(local, monkeypatch, offset):
    day = dt.date(2026, 11, 21)
    t = now(day, 7, 45)
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": t + dt.timedelta(minutes=offset)})
    assert not R.morning_window(t, local.config)


def test_extra_morning_refresh_requires_required_originals_and_closes_at_eight(local, monkeypatch):
    day = dt.date(2026, 11, 21)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": now(day, 10)})
    monkeypatch.setattr(R, "morning_required_complete", lambda _: False)
    assert not R.morning_window(now(day, 7, 45), local.config)
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    assert R.morning_window(now(day, 7, 45), local.config)
    assert not R.morning_window(now(day, 8), local.config)


def test_extra_morning_refresh_requires_registered_posts(local, monkeypatch):
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {})
    assert not R.morning_window(now(dt.date(2026, 11, 21), 7, 45), local.config)


@pytest.mark.parametrize("resume", [False, True])
def test_morning_required_complete_uses_latest_pinned_collection(local, resume):
    day = dt.date(2026, 11, 21)
    root = local.owner / "artifacts/jrdb-morning184/runs" / day.isoformat() / "morning"
    initial = root / "collector/capture-result.json"
    initial_result = {"day": day.isoformat(), "status": "PARTIAL" if resume else "COMPLETE",
                      "missing_kinds": ["CHA"] if resume else [], "terminal_blocked": False,
                      "request_order": ["BAC", "KYI", "UKC", "CYB", "CHA"],
                      "completed_at": now(day, 7, 36).isoformat()}
    R.common.write(initial, R.common.seal(initial_result, "result_sha"))
    selected = initial
    if resume:
        selected = root / "collector-resume-0002/capture-result.json"
        completed = {**initial_result, "status": "COMPLETE", "missing_kinds": []}
        R.common.write(selected, R.common.seal(completed, "result_sha"))
    state = {"day": day.isoformat(), "collection_path": str(selected),
             "collection_file_sha": R.common.file_sha(selected)}
    R.common.write(root / "pipeline-state.json", R.common.seal(state, "state_sha"))
    assert R.morning_required_complete(now(day, 7, 45))
    # A modified or mismatched collection is never accepted.
    selected.write_text("{}")
    assert not R.morning_required_complete(now(day, 7, 45))


def test_extra_morning_gate_checks_window_again_at_send(local, monkeypatch):
    day = dt.date(2026, 11, 21)
    target = C.classify(MEMBER + "datazip/Kab/2026/KAB261121.zip", day)
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": now(day, 10)})
    monkeypatch.setattr(R, "validate_startup", lambda **kwargs: SimpleNamespace(interval_s=5))
    gate = R.ArchiveGate(policy_path=local.policy, target=target, calendar=local.calendar,
                         config=local.config, env={}, now_clock=lambda: now(day, 7, 45))
    assert gate._policy("GET", target.url, 5) == 5
    gate.clock = lambda: now(day, 8)
    with pytest.raises(RuntimeError, match="ARCHIVE_WINDOW_CLOSED"):
        gate._policy("GET", target.url, 5)


def test_extra_morning_dry_tick_preserves_tyb_priority_and_never_sends(local, monkeypatch):
    day = dt.date(2026, 11, 21)
    t = now(day, 7, 45)
    add(local.connection, [MEMBER + "datazip/Kab/2026/KAB261121.zip"], reference=day)
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": now(day, 10)})
    monkeypatch.setattr(R, "_collect", lambda *a, **kw: pytest.fail("dry mode sent"))
    result = R._tick(local.connection, send=False, now_clock=lambda: t)
    assert result["status"] == "PLAN_READY" and result["attempts_today"] == 0
    assert result["morning_extra"]["types"]["KAB"]["morning_outcome"] is None


def copy_calendar(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize(
    "hour,opened", [(9, False), (10, True), (18, True), (22, True), (23, False)]
)
def test_weekday_archive_hours_and_calendar_boundary(local, hour, opened):
    assert R.historical_window(now(hour=hour), local.calendar) is opened
    assert not R.historical_window(now(dt.date(2027, 1, 4), 12), local.calendar)


def test_priority_recent_catalog_then_indexes_fresh_daily_history(local):
    urls = [
        R.RECENT_INDEX,
        MEMBER + "datazip/Kyi/2026/KYI261121.zip",
        MEMBER + "datazip/Kyi/index.html",
        MEMBER + "datazip/Kyi/KYI_2025.zip",
        MEMBER + "datazip/Kyi/2026/KYI261001.zip",
    ]
    add(local.connection, urls)
    assert R.file_job(local.connection, local.calendar, now())[0].url == urls[0]
    stamp(local.connection, urls[0], last_attempt=now().isoformat())
    assert R.file_job(local.connection, local.calendar, now())[0].url == urls[2]
    stamp(local.connection, urls[2], last_attempt=now().isoformat())
    assert R.file_job(local.connection, local.calendar, now())[0].url == urls[1]
    stamp(local.connection, urls[1], last_attempt=now().isoformat())
    assert R.file_job(local.connection, local.calendar, now())[0].url == urls[3]
    stamp(local.connection, urls[3], last_attempt=now().isoformat())
    assert R.file_job(local.connection, local.calendar, now())[0].url == urls[4]


def test_recent_daily_files_allowed_meeting_evening_without_archive(local):
    meeting = dt.date(2026, 11, 21)
    dayfile = MEMBER + "datazip/Cyb/2026/CYB261121.zip"
    add(local.connection, [dayfile, MEMBER + "datazip/Cyb/CYB_2025.zip"])
    assert (
        R.file_job(local.connection, local.calendar, now(meeting, 20))[0].url == dayfile
    )


@pytest.mark.parametrize(
    "attempts,kind,variant",
    [(2, "SKB", "archive"), (3, "KYI", "daily"), (6, "SKB", "index")],
)
def test_weekday_reserves_backfill_and_catalog_slots(local, attempts, kind, variant):
    started = now()
    counter = C.classify(MEMBER + "datazip/Kyi/2026/KYI261001.zip", DAY)
    for _ in range(attempts):
        Q.begin(local.connection, counter, started, slot=None, context={})
    add(
        local.connection,
        [
            MEMBER + "datazip/Kyi/2026/KYI261121.zip",
            MEMBER + "datazip/Kyi/KYI_2025.zip",
            MEMBER + "datazip/Skb/SKB_2025.zip",
            MEMBER + "datazip/Skb/2025/",
        ],
    )
    target, _, _ = R.file_job(local.connection, local.calendar, started)
    assert (target.kind, target.variant) == (kind, variant)


def test_verified_pack_gap_has_a_weekday_slot_without_consuming_meeting_evening(local):
    gap = MEMBER + "datazip/Skb/2025/SKB251206.zip"
    fresh = MEMBER + "datazip/Kyi/2026/KYI261121.zip"
    add(local.connection, [gap, fresh])
    with local.connection:
        local.connection.execute(
            "INSERT INTO year_pack_gaps VALUES (?,?)", (gap, "a" * 64)
        )
    assert R.file_job(local.connection, local.calendar, now())[0].url == gap
    assert (
        R.file_job(local.connection, local.calendar, now(dt.date(2026, 11, 21), 20))[
            0
        ].url
        == fresh
    )


def test_formal_result_revisit_from_next_thursday17_then_stops(local):
    url = MEMBER + "datazip/Sed/2026/SED261114.zip"
    add(local.connection, [url])
    # The first post-race capture is reconsidered at the following Thu17.
    first = now(dt.date(2026, 11, 15), 20)
    stamp(
        local.connection,
        url,
        last_attempt=first.isoformat(),
        last_success=first.isoformat(),
    )
    assert R.file_job(local.connection, local.calendar, now(hour=16, minute=59)) is None
    assert R.file_job(local.connection, local.calendar, now(hour=17))[0].url == url
    formal = now(DAY, 17)
    stamp(
        local.connection,
        url,
        last_attempt=formal.isoformat(),
        last_success=formal.isoformat(),
    )
    assert (
        R.file_job(local.connection, local.calendar, now(dt.date(2026, 11, 20))) is None
    )


def test_fresh_TYB_wins_over_any_background_target_and_slot_is_not_reused(
    local, monkeypatch
):
    meeting = dt.date(2026, 11, 21)
    t = now(meeting, 12)
    post = t + dt.timedelta(minutes=10)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": post})
    add(local.connection, [R.RECENT_INDEX])
    selected = R.intraday_job(local.connection, local.config, t)
    assert (
        selected[0].url == url_tyokuzen(meeting) and selected[0].variant == "intraday"
    )
    assert selected[2]["registered_race_id"] == "202605050101"
    attempt = Q.begin(
        local.connection, selected[0], t, slot=selected[1], context=selected[2]
    )
    Q.finish(local.connection, attempt, selected[0], "CAPTURED", receipt_sha="a" * 64)
    assert R.intraday_job(local.connection, local.config, t) is None
    # Another registeredpost creates a genuinely new snapshot slot.
    monkeypatch.setattr(
        R, "latest_posts", lambda *_: {"202605050102": post + dt.timedelta(minutes=1)}
    )
    another = R.intraday_job(local.connection, local.config, t)
    assert another[1] != selected[1]


@pytest.mark.parametrize("other_minutes", [4, 5, 6, 14, 15, 16])
def test_TYB_does_not_take_any_venues_production_quote_slot(
    local, monkeypatch, other_minutes
):
    meeting = dt.date(2026, 11, 21)
    t = now(meeting, 12)
    monkeypatch.setattr(
        R,
        "latest_posts",
        lambda *_: {
            "202605050101": t + dt.timedelta(minutes=10),
            "202608050101": t + dt.timedelta(minutes=other_minutes),
        },
    )
    assert R.intraday_job(local.connection, local.config, t) is None


def test_named_venue_TYB_only_after_explicit_discovery_and_global_slot(
    local, monkeypatch
):
    meeting = dt.date(2026, 11, 21)
    t = now(meeting, 12)
    monkeypatch.setattr(
        R, "latest_posts", lambda *_: {"202605050101": t + dt.timedelta(minutes=10)}
    )
    first = R.intraday_job(local.connection, local.config, t)
    Q.begin(local.connection, first[0], t, slot=first[1], context=first[2])
    assert R.intraday_job(local.connection, local.config, t) is None
    advertised = MEMBER + "20261121/tyokuzen/TYB_E.zip"
    add(local.connection, [advertised], meeting)
    named = R.intraday_job(local.connection, local.config, t)
    assert named[0].url == advertised and named[0].variant == "venue_e"


def test_public_dry_tick_never_loads_credentials_or_sends(local, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("dry planner touched credentials or HTTP")

    monkeypatch.setattr(R, "_credentials", forbidden)
    monkeypatch.setattr(R, "_collect", forbidden)
    old = os.umask(0o077)
    try:
        result = R.tick(send=False, now_clock=now)
    finally:
        os.umask(old)
    assert result["status"] == "PLAN_READY" and result["attempts_today"] == 0
    assert result["catalog"]["index"]["listed"] == len(C.SEED_INDEXES)
    with closing(Q.connect(local.base / "catalog.sqlite3")) as conn:
        assert conn.execute("SELECT count(*) FROM attempts").fetchone()[0] == 0
    assert not (local.owner / "artifacts/jrdb/control").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"collection_paused": True},
        {"jrdb_enabled": False},
        {"allowed_sources": ["jra_official"]},
        {"shared_limiter_enabled": False},
    ],
)
def test_shared_live_policy_refuses_archive_even_dry(local, change):
    local.policy.write_text(json.dumps(local.document | change))
    with pytest.raises(RuntimeError, match="ARCHIVE_POLICY_PAUSED"):
        R._tick(local.connection, send=False, now_clock=now)
    assert Q.attempted_today(local.connection, now()) == 0


def gate(local, target, when=None, env=None):
    return R.ArchiveGate(
        policy_path=local.policy,
        target=target,
        calendar=local.calendar,
        config=local.config,
        env=env or {},
        now_clock=lambda: when or now(),
    )


@pytest.mark.parametrize(
    "method,url",
    [
        ("HEAD", MEMBER + "datazip/Kyi/2026/KYI261121.zip"),
        ("GET", MEMBER + "datazip/Kyi/2026/KYI261122.zip"),
        ("GET", "https://jrdb.com.evil.test/member/datazip/Kyi/2026/KYI261121.zip"),
        ("GET", MEMBER + "datazip/Kyi/2026/KYI261121.zip?x=1"),
    ],
)
def test_gate_validates_actual_request_not_only_catalog_plan(local, method, url):
    target = C.classify(MEMBER + "datazip/Kyi/2026/KYI261121.zip", DAY)
    g = gate(local, target)
    sent = []
    with pytest.raises(RuntimeError, match="ARCHIVE_UNREGISTERED_TARGET"):
        g.run(method, url, lambda: sent.append(1), min_interval_s=5.0)
    assert sent == [] and not (g.control_dir / "state.json").exists()
    assert g.control_dir == local.owner / "artifacts/jrdb/control"


def test_gate_rechecks_policy_after_planning_and_preserves_existing_interval(local):
    target = C.classify(MEMBER + "datazip/Kyi/2026/KYI261121.zip", DAY)
    g = gate(local, target, env={"HORSERACING_JRDB_MIN_INTERVAL_S": "11"})
    assert g._policy("GET", target.url, 5.0) == 11.0
    local.policy.write_text(json.dumps(local.document | {"collection_paused": True}))
    with pytest.raises(RuntimeError, match="ARCHIVE_POLICY_PAUSED"):
        g._policy("GET", target.url, 5.0)
    local.policy.write_text(json.dumps(local.document | {"jrdb_interval_seconds": 7}))
    g.env = {"HORSERACING_JRDB_MIN_INTERVAL_S": "5"}
    with pytest.raises(JrdbStartupRefused):
        g._policy("GET", target.url, 5.0)


def test_gate_rechecks_fresh_TYB_window_at_send_time(local, monkeypatch):
    meeting = dt.date(2026, 11, 21)
    t = now(meeting, 12)
    target = C.classify(url_tyokuzen(meeting), meeting)
    monkeypatch.setattr(
        R, "latest_posts", lambda *_: {"202605050101": t + dt.timedelta(minutes=5)}
    )
    with pytest.raises(
        RuntimeError,
        match="ARCHIVE_INTRADAY_WINDOW_CLOSED|ARCHIVE_PRODUCTION_SLOT_RESERVED",
    ):
        gate(local, target, when=t)._policy("GET", target.url, 5.0)


def zipped():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("CYB261121.txt", b"generated JRDB originals\r\n")
    return out.getvalue()


def fake_transport(local, monkeypatch, raw, status=200):
    hits = []
    client = httpx.Client

    def handler(request):
        hits.append((request.method, str(request.url)))
        assert request.method == "GET" and request.headers["authorization"].startswith(
            "Basic "
        )
        return httpx.Response(
            status,
            content=raw,
            headers={
                "Content-Length": str(len(raw)),
                "Last-Modified": "Thu, 19 Nov 2026 02:00:00 GMT",
            },
            request=request,
        )

    monkeypatch.setattr(
        R.httpx,
        "Client",
        lambda **kw: client(
            transport=httpx.MockTransport(handler), trust_env=False, **kw
        ),
    )
    fake = SimpleNamespace(
        credentials=Credentials("generated-user", "generated-password"), interval_s=5.0
    )
    monkeypatch.setattr(R, "_credentials", lambda *_: (fake, {}))
    return hits


def test_extra_morning_send_stores_unclassified_raw_once(local, monkeypatch):
    day = dt.date(2026, 11, 21)
    t = now(day, 7, 45)
    url = MEMBER + "datazip/Kab/2026/KAB261121.zip"
    add(local.connection, [url], reference=day)
    monkeypatch.setattr(R, "morning_required_complete", lambda _: True)
    monkeypatch.setattr(R, "latest_posts", lambda *_: {"202605050101": now(day, 10)})
    monkeypatch.setattr(R, "validate_startup", lambda **kwargs: SimpleNamespace(interval_s=5))
    hits = fake_transport(local, monkeypatch, zipped())
    result = R._tick(local.connection, send=True, now_clock=lambda: t)
    assert result["status"] == "CAPTURED" and hits == [("GET", url)]
    assert result["morning_extra"]["types"]["KAB"]["state"] == "RECEIVED_UNVERIFIED"
    record = ArchiveStore((local.base / "raw").absolute()).receipts()[0]
    assert record["edition"] == "UNCLASSIFIED_RAW" and record["business_applied"] is False
    row = local.connection.execute("SELECT context FROM attempts").fetchone()
    assert json.loads(row["context"])["prediction_input"] is False
    later = R._tick(local.connection, send=False, now_clock=lambda: t + dt.timedelta(minutes=2))
    assert later["status"] == "WAITING_FOR_NEXT_SLOT" and len(hits) == 1


def test_actual_fetcher_shared_gate_to_immutable_ZIP_store_with_mock_transport(
    local, monkeypatch
):
    raw = zipped()
    hits = fake_transport(local, monkeypatch, raw)
    target = C.classify(MEMBER + "datazip/Cyb/2026/CYB261121.zip", DAY)
    archive = ArchiveStore((local.base / "raw").absolute())
    result = R._collect(
        local.connection,
        archive,
        (target, None, {}),
        policy_path=local.policy,
        config=local.config,
        now_clock=now,
    )
    assert result == "CAPTURED" and hits == [("GET", target.url)]
    records = archive.receipts()
    assert len(records) == 1
    record = records[0]
    assert (
        Path(record["raw_path"]).read_bytes() == raw
        and record["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    )
    assert record["edition"] == "UNCLASSIFIED_RAW" and record["decoded"] is False
    assert (
        record["publication_time_proven"] is False
        and record["business_applied"] is False
    )
    assert (
        record["source_url_sha256"] == hashlib.sha256(target.url.encode()).hexdigest()
    )
    assert (
        local.connection.execute("SELECT outcome FROM attempts").fetchone()[0]
        == "CAPTURED"
    )
    assert Q.attempted_today(local.connection, now()) == 1
    state = json.loads((local.owner / "artifacts/jrdb/control/state.json").read_text())
    assert state["in_flight"] is False


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_supplier_refusal_stops_archive_without_retry_or_payload_write(
    local, monkeypatch, status
):
    hits = fake_transport(local, monkeypatch, b"generated refusal", status)
    target = C.classify(MEMBER + "datazip/Cyb/2026/CYB261121.zip", DAY)
    archive = ArchiveStore((local.base / "raw").absolute())
    result = R._collect(
        local.connection,
        archive,
        (target, None, {}),
        policy_path=local.policy,
        config=local.config,
        now_clock=now,
    )
    assert (
        result == f"SUPPLIER_REFUSED_{status}"
        and Q.stopped(local.connection) == result
        and len(hits) == 1
    )
    assert archive.receipts() == []
    again = R._tick(
        local.connection, send=True, now_clock=lambda: now() + dt.timedelta(minutes=2)
    )
    assert again["status"] == result and len(hits) == 1 and again["attempts_today"] == 1


def test_unconfirmed_body_is_preserved_without_counting_success(local, monkeypatch):
    raw = b"<html>generated login/format page</html>"
    fake_transport(local, monkeypatch, raw)
    target = C.classify(MEMBER + "datazip/Cyb/2026/CYB261121.zip", DAY)
    archive = ArchiveStore((local.base / "raw").absolute())
    result = R._collect(
        local.connection,
        archive,
        (target, None, {}),
        policy_path=local.policy,
        config=local.config,
        now_clock=now,
    )
    assert result == "BODY_FORMAT_UNCONFIRMED" and len(archive.receipts()) == 1
    row = local.connection.execute(
        "SELECT last_success,outcome FROM targets WHERE url=?", (target.url,)
    ).fetchone()
    assert row["last_success"] is None and row["outcome"] == "BODY_FORMAT_UNCONFIRMED"


def test_tick_chooses_fresh_TYB_before_background_even_when_both_windows_open(
    local, monkeypatch
):
    meeting = dt.date(2026, 11, 21)
    t = now(meeting, 20)
    monkeypatch.setattr(
        R, "latest_posts", lambda *_: {"202605050101": t + dt.timedelta(minutes=10)}
    )
    monkeypatch.setattr(
        R, "file_job", lambda *a: pytest.fail("background preempted a fresh TYB slot")
    )
    monkeypatch.setattr(R, "_collect", lambda *a, **kw: pytest.fail("dry mode sent"))
    result = R._tick(local.connection, send=False, now_clock=lambda: t)
    assert result["status"] == "PLAN_READY" and result["attempts_today"] == 0


@pytest.mark.parametrize("mode", ["daily_cap", "minimum_spacing"])
def test_tick_respects_72_daily_attempts_and_60second_spacing_without_transport(
    local, monkeypatch, mode
):
    t = now()
    target = C.classify(MEMBER + "datazip/Cyb/2026/CYB261121.zip", DAY)
    for i in range(72 if mode == "daily_cap" else 1):
        when = t - dt.timedelta(
            seconds=30 if mode == "minimum_spacing" else 7200 - i * 61
        )
        request = Q.begin(local.connection, target, when, slot=None, context={})
        Q.finish(local.connection, request, target, "GENERATED_COMPLETED_ATTEMPT")
    monkeypatch.setattr(
        R, "intraday_job", lambda *a: pytest.fail("planner ran beyond bound")
    )
    monkeypatch.setattr(
        R, "file_job", lambda *a: pytest.fail("planner ran beyond bound")
    )
    monkeypatch.setattr(
        R, "_collect", lambda *a, **kw: pytest.fail("bounded tick sent")
    )
    result = R._tick(local.connection, send=True, now_clock=lambda: t)
    assert result["status"] == "WAITING_FOR_NEXT_SLOT"
    assert result["attempts_today"] == (72 if mode == "daily_cap" else 1)

