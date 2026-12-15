"""Actual JrdbFetcher + native decoders through MockTransport; zero external IO."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
from types import SimpleNamespace
import zipfile

import httpx
import pytest

from horseracing_scrape.jrdb.fetch import Credentials, JrdbFetcher
from scripts.source_exclusive180 import entries_collect as E
from scripts.tests.test_source_exclusive180_entries import DAY, NOW
from scripts.tests.test_source_exclusive180_entries import bundle as bundle


def archive(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, raw in files:
            z.writestr(name, raw)
    return out.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch, bundle):
    import socket
    import psycopg
    import sqlalchemy
    import lightgbm
    from horseracing_scrape.jrdb import upsert_jrdb, vocab
    from horseracing_scrape.jra import alias

    def forbidden(*a, **k):
        pytest.fail("DB/HTTP/fit/legacy dependency forbidden")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(sqlalchemy, "create_engine", forbidden)
    monkeypatch.setattr(lightgbm, "train", forbidden)
    monkeypatch.setattr(upsert_jrdb, "load_person_map", forbidden)
    monkeypatch.setattr(upsert_jrdb, "bloodline_for", forbidden)
    monkeypatch.setattr(vocab, "translator_or_none", forbidden)
    monkeypatch.setattr(alias, "resolve_horses", forbidden)
    monkeypatch.setattr(alias, "resolve_person", forbidden)
    policy = json.loads((E.M.ROOT / "config/source-exclusive180.json").read_bytes())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    pin = E.M.file_sha(path)
    state = SimpleNamespace(
        now=NOW,
        files=[(f.name, f.raw) for f in bundle.files],
        requests=[],
        status=200,
        before=[],
        gate=None,
        deliveries=None,
        co_delivered=False,
        status_by_kind={},
        monotonic=0.0,
        sleeps=[],
        dispatches=[],
    )

    class Gate:
        def run(self, method, url, send, **kwargs):
            assert method == "GET" and kwargs["min_interval_s"] >= 5
            if state.gate:
                state.gate()
            return send()

    def handler(request):
        state.requests.append(request)
        assert request.method == "GET"
        kind = request.url.path.rsplit("/", 1)[-1][:3]
        state.dispatches.append((kind, state.monotonic))
        if state.deliveries is not None:
            files = state.deliveries.get(kind, [])
        elif state.co_delivered:
            files = state.files
        else:
            files = [
                (n, r)
                for n, r in state.files
                if n[:3].upper() == kind
                or kind == "BAC"
                and n[:3].upper() not in E.KINDS
            ]
        return httpx.Response(
            state.status_by_kind.get(kind, state.status), content=archive(files)
        )

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.monotonic += seconds
        state.now += dt.timedelta(seconds=seconds)

    client = httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    fetcher = JrdbFetcher(
        credentials=Credentials("synthetic-user", "synthetic-password"),
        client=client,
        clock=lambda: state.now,
        monotonic=lambda: state.monotonic,
        sleep=sleep,
        request_gate=Gate(),
        before_send=lambda u: state.before.append(u),
    )
    state.policy, state.path, state.pin, state.fetcher, state.out = (
        policy,
        path,
        pin,
        fetcher,
        tmp_path / "capture",
    )
    yield state
    client.close()


def collect(env, **kwargs):
    args = dict(
        policy_path=env.path,
        expected_policy_sha=env.pin,
        fetcher=env.fetcher,
        artifact_root=env.out,
        clock=lambda: env.now,
    )
    args.update(kwargs)
    return E.collect_entry_bundle(DAY, **args)


def test_three_dedicated_daily_zips_save_canonical_manifest_consumable_by_service(env):
    manifest, path = collect(env)
    assert manifest["requests_sent"] == 3 and len(env.requests) == 3
    assert manifest["entries"] == 2 and manifest["races"] == 1
    assert manifest["decode_profile"] == "jrdb_canonical" and set(
        manifest["files"]
    ) == {"BAC", "KYI", "UKC"}
    assert manifest["manifest_sha"] == E.identity_sha(
        {k: v for k, v in manifest.items() if k != "manifest_sha"}
    )
    assert set(manifest["archives"]) == E.KINDS and manifest["maximum_gets"] == 3
    assert [str(r.url) for r in env.requests] == [
        E.url_single(k, DAY) for k in E.REQUEST_KINDS
    ]
    for kind, proof in manifest["archives"].items():
        assert E.M.file_sha(proof["path"]) == proof["sha256"]
        assert proof["source_url_sha256"] == E.source_url_sha256(
            E.url_single(kind, DAY)
        )
    for proof in manifest["files"].values():
        assert E.M.file_sha(proof["path"]) == proof["sha256"]
    serialized = path.read_text()
    assert (
        "synthetic-user" not in serialized
        and "synthetic-password" not in serialized
        and "https://" not in serialized
    )
    E.decode_native_entries(
        files={k: v["path"] for k, v in manifest["files"].items()},
        approved_shas={k: v["sha256"] for k, v in manifest["files"].items()},
        day=DAY,
    )
    assert len(env.before) == 3
    assert [when for _kind, when in env.dispatches] == [0.0, 5.0, 10.0]
    assert env.sleeps == [5.0, 5.0]


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "wrong_day", "profile", "wholefield"]
)
def test_bad_bundle_never_retries_or_completes_from_another_archive(env, mutation):
    if mutation == "missing":
        env.files = [x for x in env.files if not x[0].startswith("UKC")]
    elif mutation == "duplicate":
        env.files.append((env.files[0][0].lower(), env.files[0][1]))
    elif mutation == "wrong_day":
        env.files[0] = (env.files[0][0].replace("261121", "261122"), env.files[0][1])
    elif mutation == "profile":
        env.files[0] = (env.files[0][0], b"not a native record\r\n")
    else:
        name, raw = next(x for x in env.files if x[0].startswith("KYI"))
        env.files = [
            (n, r if n != name else raw.splitlines(keepends=True)[0])
            for n, r in env.files
        ]
    with pytest.raises(ValueError):
        collect(env)
    expected = 1 if mutation in {"duplicate", "wrong_day"} else 3
    assert (
        len(env.requests) == expected and not (env.out / "entry-manifest.json").exists()
    )
    partial = json.loads((env.out / "capture-incomplete.json").read_bytes())
    assert partial["status"] == "RAW_INCOMPLETE" and not partial["usable_for_entries"]
    assert partial["business_rows_written"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "past",
        "unapproved",
        "policy_sha",
        "paused",
        "blackout_disabled",
        "interval",
        "approval",
    ],
)
def test_pre_send_approval_and_policy_gates_refuse_zero_requests(env, mutation):
    if mutation == "past":
        env.now = dt.datetime.combine(DAY + dt.timedelta(days=1), dt.time(0), E.JST)
    elif mutation == "unapproved":
        env.policy["capture_only_dates"] = []
    elif mutation == "paused":
        env.policy["collection_paused"] = True
    elif mutation == "blackout_disabled":
        env.policy["jrdb_archive_blackout"] = False
    elif mutation == "interval":
        env.fetcher.min_interval_s = 4.9
    elif mutation == "approval":
        env.policy["capture_only_approved_by"] = " "
    if mutation not in {"past", "interval"}:
        env.path.write_text(json.dumps(env.policy))
        if mutation != "policy_sha":
            env.pin = E.M.file_sha(env.path)
    if mutation == "policy_sha":
        env.path.write_text("{}")
    with pytest.raises(ValueError):
        collect(env)
    assert len(env.requests) == 0


def test_policy_rechecked_after_shared_gate_wait_and_old_guard_restored(env):
    original = env.fetcher._before_send
    env.gate = lambda: env.path.write_text("{}")
    with pytest.raises(ValueError, match="ENTRY_SOURCE_POLICY"):
        collect(env)
    assert env.requests == [] and env.fetcher._before_send is original


def test_jst_midnight_rechecked_at_actual_send(env):
    env.now = dt.datetime.combine(DAY, dt.time(23, 59, 59), E.JST)
    env.gate = lambda: setattr(env, "now", env.now + dt.timedelta(seconds=2))
    with pytest.raises(ValueError, match="ENTRY_PAST_DAY_REFUSED"):
        collect(env)
    assert env.requests == []


def test_existing_before_send_cannot_mutate_policy_and_still_send(env):
    def original(url):
        env.path.write_text("{}")

    env.fetcher._before_send = original
    with pytest.raises(ValueError, match="ENTRY_SOURCE_POLICY"):
        collect(env)
    assert env.requests == [] and env.fetcher._before_send is original


def test_today_entry_allowed_during_archive_blackout_but_no_archive_url(env):
    env.now = dt.datetime.combine(DAY, dt.time(10), E.JST)
    manifest, _ = collect(env)
    assert manifest["day"] == DAY.isoformat() and len(env.requests) == 3
    assert [str(r.url) for r in env.requests] == [
        E.url_single(k, DAY) for k in E.REQUEST_KINDS
    ]


def test_extra_delivery_is_not_adopted_as_model_entry_input(env):
    env.files.append(("readme.txt", b"synthetic metadata"))
    manifest, _ = collect(env)
    assert (
        set(manifest["files"]) == E.KINDS and len(manifest["unselected_members"]) == 1
    )
    assert (
        manifest["unselected_members"][0]["sha256"]
        == hashlib.sha256(b"synthetic metadata").hexdigest()
    )


def test_http_not_found_has_no_fallback_or_retry(env):
    env.status = 404
    with pytest.raises(RuntimeError):
        collect(env)
    assert len(env.requests) == 1


def test_dedicated_capture_output_cannot_be_reused_for_another_get(env):
    collect(env)
    with pytest.raises(ValueError, match="ENTRY_CAPTURE_OUTPUT_NOT_EMPTY"):
        collect(env)
    assert len(env.requests) == 3


def test_interval_cannot_shrink_during_shared_gate_wait(env):
    env.gate = lambda: setattr(env.fetcher, "min_interval_s", 2)
    with pytest.raises(ValueError, match="ENTRY_INTERVAL_TOO_SHORT"):
        collect(env)
    assert env.requests == []


def test_redirecting_client_is_rejected_before_any_send(env):
    env.fetcher._client.follow_redirects = True
    with pytest.raises(ValueError, match="ENTRY_REDIRECTS_REFUSED"):
        collect(env)
    assert env.requests == []


def test_co_delivered_kinds_never_replace_their_three_dedicated_gets(env):
    env.co_delivered = True
    manifest, _ = collect(env)
    assert len(env.requests) == 3 and len(manifest["unselected_members"]) == 6
    for kind, proof in manifest["files"].items():
        assert proof["archive_kind"] == kind
        assert proof["archive_sha256"] == manifest["archives"][kind]["sha256"]
    plan = json.loads((env.out / "capture-plan.json").read_bytes())
    assert plan["maximum_gets"] == 3 and plan["request_order"] == ["BAC", "KYI", "UKC"]
    assert not plan["retry_allowed"] and not plan["fallback_allowed"]


def test_second_dedicated_get_failure_retains_only_partial_originals(env):
    env.status_by_kind["KYI"] = 404
    with pytest.raises(RuntimeError):
        collect(env)
    assert len(env.requests) == 2 and not (env.out / "entry-manifest.json").exists()
    partial = json.loads((env.out / "capture-incomplete.json").read_bytes())
    assert partial["status"] == "RAW_INCOMPLETE" and partial["failed_kind"] == "KYI"
    assert partial["business_rows_written"] == 0 and not partial["usable_for_entries"]
    assert set(partial["archives"]) == set(partial["files"]) == {"BAC"}
    original = partial["archives"]["BAC"]
    assert E.M.file_sha(original["path"]) == original["sha256"]


def test_third_target_missing_cannot_use_previously_co_delivered_ukc(env):
    env.deliveries = {
        "BAC": list(env.files),
        "KYI": list(env.files),
        "UKC": [("readme.txt", b"no target")],
    }
    with pytest.raises(ValueError, match="ENTRY_TARGET_MEMBER_MISSING"):
        collect(env)
    partial = json.loads((env.out / "capture-incomplete.json").read_bytes())
    assert len(env.requests) == 3 and set(partial["archives"]) == E.KINDS
    assert set(partial["files"]) == {"BAC", "KYI"}
    assert any(p.get("kind") == "UKC" for p in partial["unselected_members"])
    assert (
        not (env.out / "entry-manifest.json").exists()
        and partial["business_rows_written"] == 0
    )


def test_policy_replacement_after_first_get_stops_second_dispatch(env):
    def replace_policy():
        if len(env.requests) == 1:
            env.path.write_text("{}")

    env.gate = replace_policy
    original = env.fetcher._before_send
    with pytest.raises(ValueError, match="ENTRY_SOURCE_POLICY"):
        collect(env)
    assert len(env.requests) == 1 and env.fetcher._before_send is original
    partial = json.loads((env.out / "capture-incomplete.json").read_bytes())
    assert set(partial["archives"]) == {"BAC"} and partial["requests_sent"] == 1
    assert not (env.out / "entry-manifest.json").exists()


def test_same_kind_second_send_is_blocked_by_fixed_budget_before_http(env, monkeypatch):
    original_get = env.fetcher.get

    def twice(url):
        original_get(url)
        return original_get(url)

    monkeypatch.setattr(env.fetcher, "get", twice)
    with pytest.raises(ValueError, match="ENTRY_REQUEST_BUDGET_EXHAUSTED"):
        collect(env)
    assert len(env.requests) == 1 and not (env.out / "entry-manifest.json").exists()


def test_midnight_during_five_second_gap_keeps_first_original_unapproved(env):
    env.now = dt.datetime.combine(DAY, dt.time(23, 59, 57), E.JST)
    with pytest.raises(ValueError, match="ENTRY_PAST_DAY_REFUSED"):
        collect(env)
    assert len(env.requests) == 1 and env.sleeps == [5.0]
    partial = json.loads((env.out / "capture-incomplete.json").read_bytes())
    assert set(partial["archives"]) == {"BAC"} and not partial["usable_for_entries"]


def test_original_guard_cannot_reduce_interval_at_dispatch(env):
    def original(url):
        env.fetcher.min_interval_s = 1.0

    env.fetcher._before_send = original
    with pytest.raises(ValueError, match="ENTRY_INTERVAL_TOO_SHORT"):
        collect(env)
    assert env.requests == [] and env.fetcher._before_send is original


def test_service_consumes_three_archive_manifest_without_interface_change(
    env, monkeypatch
):
    from contextlib import contextmanager
    from horseracing_scrape.jrdb import fetch as F
    from scripts.source_exclusive180 import service as S

    @contextmanager
    def bound(profile, **kwargs):
        yield None

    monkeypatch.setattr(S, "bound_session", bound)
    client = env.fetcher._client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(
        F, "credentials_from_env", lambda: Credentials("synthetic", "unused")
    )
    monkeypatch.setattr(F, "JrdbFetcher", lambda **kwargs: env.fetcher)
    backend = S.RuntimeBackend(clock=lambda: env.now)
    manifest, path = backend.collect_entries(object(), env.path, env.pin, DAY, env.out)
    assert backend.requests_sent == 3 and set(manifest["archives"]) == E.KINDS
    assert path.is_file() and set(manifest["files"]) == E.KINDS

    def write(session, bundle, **kwargs):
        assert bundle.profile == "jrdb_canonical"
        assert {x.kind for x in bundle.files} == E.KINDS
        assert {x.kind: x.sha256 for x in bundle.files} == {
            k: v["sha256"] for k, v in manifest["files"].items()
        }
        return {"status": "STAGED", "entries": 2, "races": 1}

    monkeypatch.setattr(S, "write_native_entries", write)
    receipt = backend.entries(
        object(),
        manifest,
        DAY,
        env.policy,
        "current",
        policy_path=env.path,
        expected_policy_sha=env.pin,
    )
    assert receipt["status"] == "COMMITTED" and backend.requests_sent == 3
