"""Isolated JRDB-API integration: generated profiles, responses and MockTransport."""

import datetime as dt
import hashlib
import json
import os
import socket

import httpx
import pytest
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb_archive200 import api_catalog as K
from scripts.jrdb_archive200 import api_client as C
from scripts.jrdb_archive200 import api_queue as Q
from scripts.jrdb_archive200 import api_runner as R

NOW = dt.datetime(2026, 11, 19, 3, tzinfo=dt.UTC)
APP = "generated-application-key-200"
AUTH = "generated-private-user-key-200"
PROFILE = C.Profile(APP, AUTH, "generated-revision")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*a, **kw):
        raise AssertionError("real API/account network is forbidden")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)


@pytest.fixture
def local(tmp_path, monkeypatch):
    base = tmp_path / "private"
    base.mkdir(mode=0o700)
    monkeypatch.setattr(R, "BASE", base)
    monkeypatch.setattr(R, "PROFILE", tmp_path / ".env.generated-api")
    original = os.umask(0o077)
    with Q.connect(base / "api-jobs.sqlite3") as conn:
        yield base, conn
    os.umask(original)


def job(
    conn,
    *,
    endpoint="dky",
    scope="history",
    start=dt.date(2026, 11, 1),
    end=dt.date(2026, 11, 14),
    limit=50000,
):
    body = (
        K.history_body(endpoint, start, end)
        if scope == "history"
        else K.current_body(endpoint, start)
        if scope == "current"
        else {}
    )
    if scope == "history":
        body["limit"] = limit
    with conn:
        key = Q.add(
            conn,
            endpoint,
            scope,
            body,
            "generated-slot",
            start=start if scope != "master" else None,
            end=end if scope != "master" else None,
        )
    return conn.execute("SELECT * FROM jobs WHERE job_id=?", (key,)).fetchone()


def row(day="20261114"):
    return {
        "racedate": day,
        "racekey": "05264b11",
        "horse_number": "01",
        "horse_id": "2328aaa95a05",
        "adjust_idm": None,
    }


def success(endpoint="dky", rows=None, **change):
    rows = [row()] if rows is None else rows
    return {
        "request": {"parameters": {}},
        "result": {
            "status": 200,
            "result_count": len(rows),
            "data": rows,
            "endpoint_uri": "/v1/" + endpoint,
            "membershipLimit": "paid members",
            **change,
        },
    }


def transport(body, status=200, headers=None):
    hits = []
    raw = (
        body
        if isinstance(body, bytes)
        else json.dumps(body, ensure_ascii=False).encode()
    )

    def handler(request):
        hits.append(request)
        assert (
            request.method == "POST"
            and request.url.scheme == "https"
            and request.url.host == "api.bigtime.world"
        )
        assert dict(request.url.params) == {"api_key": APP}
        assert request.headers["x-user-key"] == AUTH
        assert request.headers["Content-Type"].startswith("application/json")
        return httpx.Response(
            status, content=raw, headers=headers or {}, request=request
        )

    return httpx.MockTransport(handler), hits, raw


def capture(j, base, body=None, *, status=200, headers=None):
    tx, hits, raw = transport(
        success(j["endpoint"]) if body is None else body, status, headers
    )
    receipt, rows, retry = C.capture(
        j, PROFILE, base / "raw", lambda: NOW, transport=tx
    )
    return receipt, rows, retry, hits, raw


def test_free_tier_moves_to_one_sample_per_remaining_endpoint(local):
    _, conn = local
    j = job(conn)
    tx, hits, _ = transport(success(membershipLimit="free members"))
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "UNCERTAIN"
    )
    assert len(hits) == 1
    assert Q.get_control(conn, "limited_profile_revision") == PROFILE.revision
    assert Q.get_control(conn, "limited_sampled_endpoints") == ["dky"]
    config = {
        "official_calendar": {
            "coverage_from": "2026-11-01",
            "coverage_through": "2026-11-30",
            "venues_by_day": {},
        }
    }
    next_job = R._next_limited_job(conn, config, NOW.astimezone(R.JST))
    assert next_job["endpoint"] != "dky"
    assert next_job["scope"] == "history" and next_job["start_day"] is None


def test_paid_only_refusal_leaves_history_available(local):
    _, conn = local
    j = job(conn, endpoint="tky", scope="current")
    tx, hits, _ = transport({"error": True}, status=403)
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "ACCESS_REFUSED"
    )
    assert len(hits) == 1
    assert Q.get_control(conn, "paid_only_profile_revision") == PROFILE.revision
    assert Q.get_control(conn, "blocked_profile_revision") is None


def test_invalid_application_key_reported_with_http_400_blocks_profile(local):
    _, conn = local
    j = job(conn, endpoint="mjk", scope="master")
    tx, hits, _ = transport(
        {"message": "Invalid parameter: API key not valid."}, status=400
    )
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "ACCESS_REFUSED"
    )
    assert len(hits) == 1
    assert Q.get_control(conn, "blocked_profile_revision") == PROFILE.revision
    assert C.interpret(400, b'{"message":"Invalid date range"}', j, {})[0] == "ERROR"


def test_real_POST_two_keys_exact_dates_count_and_private_raw_receipt(
    local, caplog, capsys
):
    base, conn = local
    j = job(conn)
    receipt, rows, retry, hits, raw = capture(j, base)
    assert len(hits) == 1 and hits[0].url.path == "/v1/dky"
    assert json.loads(hits[0].content) == {
        "start_racedate": "20261101",
        "end_racedate": "20261114",
        "limit": 50000,
    }
    assert (
        receipt["status"] == "COMPLETE"
        and receipt["membership_tier"] == "paid members"
        and receipt["row_count"] == 1
    )
    assert (
        receipt["request_body_sha"] == identity_sha(json.loads(j["body"]))
        and retry is None
    )
    assert rows[0]["horse_id"] == "2328aaa95a05" and rows[0]["racekey"] == "05264b11"
    assert rows[0]["horse_number"] == "01" and rows[0]["adjust_idm"] is None
    blob = base / "raw/blobs/sha256" / hashlib.sha256(raw).hexdigest()
    assert (
        blob.read_bytes() == raw
        and receipt["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    )
    assert receipt["historical_point_in_time_proven"] is False
    for path in (base / "raw").rglob("*"):
        if path.is_file():
            assert path.stat().st_mode & 0o777 == 0o600
    assert (base / "raw").stat().st_mode & 0o777 == 0o700
    serialized = (
        json.dumps(receipt) + caplog.text + capsys.readouterr().out + repr(PROFILE)
    )
    assert APP not in serialized and AUTH not in serialized
    stored = list((base / "raw/receipts").glob("*.json"))
    assert len(stored) == 1
    assert APP not in stored[0].read_text() and AUTH not in stored[0].read_text()


@pytest.mark.parametrize(
    "body,status,expected",
    [
        (success(membershipLimit="free members"), 200, "UNCERTAIN"),
        (success(rows=[row("20261031")]), 200, "UNCERTAIN"),
        (success(rows=[row("20261115")]), 200, "UNCERTAIN"),
        (success(rows=[{"racedate": None}]), 200, "UNCERTAIN"),
        (success(rows=[]), 200, "EMPTY_RESPONSE"),
        (
            {"error": True, "status": 404, "message": "No data or DB error"},
            404,
            "UNCERTAIN",
        ),
        ({"error": True, "status": 404}, 200, "UNCERTAIN"),
        ({"error": True, "status": 400, "message": "bad range"}, 200, "ERROR"),
        (success(status="success"), 200, "UNCERTAIN"),
        (success(status="200"), 200, "UNCERTAIN"),
        (success(status=True), 200, "UNCERTAIN"),
        (success(result_count=2), 200, "UNCERTAIN"),
        (success(result_count=True), 200, "UNCERTAIN"),
        (success(endpoint_uri="/v1/dse"), 200, "UNCERTAIN"),
        (b"<html>generated gateway page</html>", 200, "UNCERTAIN"),
        (b'{"result":{},"result":{}}', 200, "UNCERTAIN"),
        (b'{"result":{"status":200,"data":[NaN]}}', 200, "UNCERTAIN"),
    ],
)
def test_not_paid_wrong_date_empty_or_error_never_becomes_complete(
    local, body, status, expected
):
    base, conn = local
    receipt, rows, _, hits, raw = capture(job(conn), base, body, status=status)
    assert (
        receipt["status"] == expected
        and receipt["status"] != "COMPLETE"
        and not rows
        and len(hits) == 1
    )
    assert (base / "raw/blobs/sha256" / receipt["raw_sha256"]).read_bytes() == raw


@pytest.mark.parametrize("secret", [APP, AUTH])
def test_provider_echo_of_either_key_is_not_saved_or_retried(local, secret):
    base, conn = local
    j = job(conn)
    tx, hits, _ = transport({"error": True, "message": secret})
    state = R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
    assert state == "RESPONSE_CONTAINS_CREDENTIAL" and len(hits) == 1
    assert Q.get_control(conn, "blocked_profile_revision") == PROFILE.revision
    stored = list((base / "api/raw/receipts").glob("*.json"))
    assert len(stored) == 1
    r = json.loads(stored[0].read_text())
    assert r["raw_sha256"] is None and r["bytes"] is None
    assert not list((base / "api/raw/blobs").rglob("*"))
    assert secret not in stored[0].read_text()


@pytest.mark.parametrize("http_status", [401, 403])
def test_access_refusal_is_durable_and_same_profile_worker_sends_zero_more(
    local, monkeypatch, http_status
):
    base, conn = local
    j = job(conn)
    tx, hits, _ = transport({"error": True, "status": http_status}, http_status)
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "ACCESS_REFUSED"
    )
    monkeypatch.setattr(C, "load_profile", lambda _: PROFILE)
    monkeypatch.setattr(
        R.common,
        "load_settings",
        lambda *_: pytest.fail("blocked profile reached live settings"),
    )
    result = R._tick(
        conn, send=True, now_clock=lambda: NOW + dt.timedelta(minutes=2), transport=tx
    )
    assert (
        result["status"] == "API_ACCESS_BLOCKED"
        and len(hits) == 1
        and result["attempts_today"] == 1
    )
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "ACCESS_REFUSED"


def test_limit_hit_queues_disjoint_children_without_sending_them(local):
    base, conn = local
    j = job(conn, limit=2)
    tx, hits, _ = transport(success(rows=[row("20261101"), row("20261114")]))
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "NEEDS_SPLIT"
    )
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status='PENDING' ORDER BY start_day"
    ).fetchall()
    assert [(r["start_day"], r["end_day"]) for r in rows] == [
        ("2026-11-01", "2026-11-07"),
        ("2026-11-08", "2026-11-14"),
    ]
    assert all(json.loads(r["body"])["limit"] == 50000 for r in rows)
    assert (
        len(hits) == 1
        and conn.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1
    )
    receipts = [
        json.loads(p.read_text()) for p in (base / "api/raw/receipts").glob("*.json")
    ]
    assert receipts[0]["status"] == "PARTIAL" and receipts[0]["row_count"] == 2


def test_single_day_limit_stays_partial_not_success_or_endless_split(local):
    _, conn = local
    d = dt.date(2026, 11, 14)
    j = job(conn, start=d, end=d, limit=2)
    tx, hits, _ = transport(
        success(
            rows=[row(), {**row(), "horse_number": "02", "horse_id": "2328aaa95a06"}]
        )
    )
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "PARTIAL"
    )
    assert (
        len(hits) == 1 and conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    )
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "PARTIAL"


@pytest.mark.parametrize("failure", ["500", "504", "timeout"])
def test_size_or_transport_failure_is_recorded_once_then_new_smaller_jobs(
    local, failure
):
    _, conn = local
    j = job(conn)
    hits = []
    if failure == "timeout":

        def handler(request):
            hits.append(request)
            raise httpx.ReadTimeout("generated timeout", request=request)

        tx = httpx.MockTransport(handler)
    else:
        tx, hits, _ = transport({"error": True, "status": int(failure)}, int(failure))
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "NEEDS_SPLIT"
    )
    assert len(hits) == 1 and Q.attempts_today(conn, NOW)[0] == 1
    assert (
        conn.execute("SELECT count(*) FROM jobs WHERE status='PENDING'").fetchone()[0]
        == 2
    )


@pytest.mark.parametrize(
    "header,seconds",
    [
        ("120", 120),
        ("0", 60),
        ("Thu, 19 Nov 2026 03:05:00 GMT", 300),
        ("invalid", 1800),
    ],
)
def test_retry_after_is_bounded_and_cooldown_blocks_worker(
    local, monkeypatch, header, seconds
):
    _, conn = local
    j = job(conn)
    tx, hits, _ = transport(
        {"error": True, "status": 429}, 429, {"Retry-After": header}
    )
    assert (
        R._finish_job(conn, j, PROFILE, NOW, now_clock=lambda: NOW, transport=tx)
        == "RATE_LIMITED"
    )
    retry = dt.datetime.fromisoformat(Q.get_control(conn, "retry_after"))
    assert retry == NOW + dt.timedelta(seconds=seconds)
    monkeypatch.setattr(C, "load_profile", lambda _: PROFILE)
    monkeypatch.setattr(
        R.common,
        "load_settings",
        lambda *_: pytest.fail("cooldown reached live settings"),
    )
    result = R._tick(
        conn, send=True, now_clock=lambda: NOW + dt.timedelta(seconds=30), transport=tx
    )
    assert (
        result["status"] == "API_RATE_COOLDOWN"
        and len(hits) == 1
        and result["attempts_today"] == 1
    )
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "PENDING"


def test_redirect_does_not_forward_keys_or_mark_complete(local):
    base, conn = local
    j = job(conn)
    tx, hits, _ = transport(b"", 302, {"Location": "https://outside.invalid/steal"})
    receipt, rows, _ = C.capture(j, PROFILE, base / "raw", lambda: NOW, transport=tx)
    assert len(hits) == 1 and not rows and receipt["status"] == "ERROR"


def test_missing_keys_public_worker_uses_no_account_transport_or_settings(
    local, monkeypatch
):
    base, _ = local
    monkeypatch.setattr(
        R.common,
        "load_settings",
        lambda *_: pytest.fail("missing key worker touched live setup"),
    )
    tx = httpx.MockTransport(lambda _: pytest.fail("missing key worker sent"))
    result = R.tick(send=True, now_clock=lambda: NOW, transport=tx)
    assert result["status"] == "WAITING_FOR_API_KEYS" and result["attempts_today"] == 0
    assert (base / "api-jobs.sqlite3").stat().st_mode & 0o777 == 0o600
    assert not (base / "api/raw").exists()
    state = json.loads((base / "api-latest.json").read_text())
    assert state["status"] == "WAITING_FOR_API_KEYS"
    assert (base / "api-latest.json").stat().st_mode & 0o777 == 0o600


def test_profile_is_private_no_member_basic_auth_or_env_fallback(
    local, tmp_path, monkeypatch
):
    path = tmp_path / ".env.profile"
    monkeypatch.setenv("JRDB_API_KEY", APP)
    monkeypatch.setenv("JRDB_AUTH_KEY", AUTH)
    assert C.load_profile(path) is None
    path.write_text("JRDB_MEMBER_USER=generated\nJRDB_MEMBER_PASSWORD=generated\n")
    path.chmod(0o600)
    assert C.load_profile(path) is None
    path.write_text(f"JRDB_API_KEY={APP}\nJRDB_AUTH_KEY={AUTH}\n")
    path.chmod(0o644)
    with pytest.raises(ValueError, match="API_PROFILE_MUST_BE_PRIVATE"):
        C.load_profile(path)
    path.chmod(0o600)
    p = C.load_profile(path)
    assert (
        p.app_key == APP
        and p.auth_key == AUTH
        and APP not in repr(p)
        and AUTH not in repr(p)
    )
    alias = tmp_path / "profile-link"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="API_PROFILE_MUST_BE_PRIVATE"):
        C.load_profile(alias)


def test_interrupted_attempt_is_preserved_and_counted_before_recovery(local):
    _, conn = local
    j = job(conn)
    Q.reserve(conn, j, NOW - dt.timedelta(minutes=16))
    with conn:
        Q.recover(conn, NOW)
    assert conn.execute("SELECT status FROM attempts").fetchone()[0] == "INTERRUPTED"
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "PENDING"
    assert Q.attempts_today(conn, NOW)[0] == 1


def test_invalid_endpoint_never_sends_even_with_valid_profile(local):
    base, conn = local
    j = dict(job(conn))
    j["endpoint"] = "../unknown"
    tx = httpx.MockTransport(lambda _: pytest.fail("unlisted API endpoint sent"))
    with pytest.raises(ValueError, match="API_JOB_ENDPOINT_NOT_ALLOWED"):
        C.capture(j, PROFILE, base / "raw", lambda: NOW, transport=tx)
    assert not (base / "raw").exists()
