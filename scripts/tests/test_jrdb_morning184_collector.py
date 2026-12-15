"""Actual fetcher, original synthetic ZIPs and native decoders; no external IO."""

import datetime as dt
import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from horseracing_scrape.jrdb.fetch import Credentials, JrdbFetcher

from scripts.jrdb_morning184 import collector as C
from scripts.tests import test_source_exclusive180_entries as nativefixtures
from scripts.tests.test_jrdb_production183_morning import record

bundle = nativefixtures.bundle

DAY = dt.date(2026, 11, 21)


def archive(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as packed:
        for name, raw in files:
            packed.writestr(name, raw)
    return out.getvalue()


@pytest.fixture
def environment(tmp_path, monkeypatch, bundle):
    import socket

    import lightgbm
    import psycopg
    import sqlalchemy

    def forbidden(*_args, **_kwargs):
        pytest.fail("Database, external socket or fitting forbidden")

    for obj, attr in (
        (socket, "create_connection"),
        (psycopg, "connect"),
        (sqlalchemy, "create_engine"),
        (lightgbm, "train"),
    ):
        monkeypatch.setattr(obj, attr, forbidden)
    root = Path(__file__).resolve().parents[2]
    policy = json.loads((root / "config/source-exclusive180.json").read_bytes())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    files = {f.kind: [(f.name, f.raw)] for f in bundle.files}
    files["CYB"] = [
        (
            "CYB261121.txt",
            b"".join(
                record(
                    "CYB",
                    n,
                    workout_index="025",
                    finish_index="030",
                    week_before_index="020",
                )
                for n in (1, 2)
            ),
        )
    ]
    files["CHA"] = [("CHA261121.txt", record("CHA", 1, workout_date="20261119", reps="2"))]
    state = SimpleNamespace(
        now=dt.datetime(2026, 11, 21, 7, 30, tzinfo=C.JST),
        policy=path,
        pin=C.file_sha(path),
        files=files,
        status={},
        requests=[],
        monotonic=0.0,
        sleeps=[],
        before=[],
        hook=None,
        out=tmp_path / "capture",
    )

    class Gate:
        def run(self, method, url, send, **kwargs):
            assert method == "GET" and kwargs["min_interval_s"] >= 5
            if state.hook:
                state.hook()
            return send()

    def handler(request):
        kind = request.url.path.rsplit("/", 1)[-1][:3]
        state.requests.append((kind, state.now))
        return httpx.Response(state.status.get(kind, 200), content=archive(state.files[kind]))

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.monotonic += seconds
        state.now += dt.timedelta(seconds=seconds)

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    state.fetcher = JrdbFetcher(
        credentials=Credentials("synthetic", "not-a-real-password"),
        client=client,
        clock=lambda: state.now,
        monotonic=lambda: state.monotonic,
        sleep=sleep,
        before_send=lambda url: state.before.append(url),
        request_gate=Gate(),
    )
    yield state
    client.close()


def collect(e, **overrides):
    args = dict(
        policy_path=e.policy,
        expected_policy_sha=e.pin,
        fetcher=e.fetcher,
        artifact_root=e.out,
        clock=lambda: e.now,
    )
    args.update(overrides)
    return C.collect_daily(DAY, **args)


def test_five_unique_daily_requests_share_exact_kyi_original_and_real_checkpoints(
    environment,
):
    e = environment
    before = e.fetcher._before_send
    result, path = collect(e)
    saved = json.loads(path.read_bytes())
    assert result["status"] == "COMPLETE" and result["requests_sent"] == 5
    assert [kind for kind, _ in e.requests] == list(C.REQUEST_KINDS)
    assert e.fetcher._before_send is before
    assert len(e.before) == 5 and e.sleeps == [5.0] * 4
    assert saved["result_sha"] == C.identity_sha(
        {k: v for k, v in saved.items() if k != "result_sha"}
    )
    assert "workout_proof_inputs" not in saved
    manifest = json.loads(Path(result["entry_manifest_path"]).read_bytes())
    capture = json.loads(Path(result["capture_path"]).read_bytes())
    proof = result["workout_proof_inputs"]
    kyi = next(m for m in capture["member_receipts"] if m["kind"] == "KYI")
    assert (
        manifest["files"]["KYI"]["sha256"]
        == kyi["member_sha256"]
        == proof["kyi_member"]["member_sha256"]
    )
    for receipt, (_, requested) in zip(result["archive_receipts"], e.requests, strict=True):
        assert dt.datetime.fromisoformat(receipt["requested_at"]) == requested
        assert receipt["requested_variant"] == "daily" and receipt["source_stage"] == "SINGLE_FILE"
        assert receipt["requested_year"] is None
        assert (
            dt.datetime.fromisoformat(receipt["requested_at"])
            <= dt.datetime.fromisoformat(receipt["fetched_at"])
            <= dt.datetime.fromisoformat(receipt["processing_completed_at"])
        )
    assert (
        result["database_connections"] == result["new_fits"] == result["legacy_mapping_reads"] == 0
    )


@pytest.mark.parametrize("which", ["yesterday", "tomorrow", "after09", "policy", "interval"])
def test_invalid_preflight_sends_nothing(environment, which):
    e = environment
    if which == "yesterday":
        e.now += dt.timedelta(days=1)
    elif which == "tomorrow":
        e.now -= dt.timedelta(days=1)
    elif which == "after09":
        e.now = e.now.replace(hour=9, minute=1)
    elif which == "policy":
        e.policy.write_text("{}")
    else:
        e.fetcher.min_interval_s = 4
    with pytest.raises(ValueError):
        collect(e)
    assert e.requests == []


def test_source_pause_at_shared_gate_stops_before_send(environment):
    e = environment

    def pause():
        value = json.loads(e.policy.read_bytes())
        value["collection_paused"] = True
        e.policy.write_text(json.dumps(value))

    e.hook = pause
    result, _ = collect(e)
    assert result["status"] == "PARTIAL" and result["terminal_blocked"]
    assert result["requests_sent"] == 0 and e.requests == []


def test_shared_gate_delay_crossing_09_refuses_the_next_request(environment):
    e = environment

    def delay():
        if len(e.requests) == 1:
            e.now = e.now.replace(hour=9, minute=1)

    e.hook = delay
    result, _ = collect(e)
    assert result["terminal_blocked"]
    assert result["reason"] == "MORNING_CAPTURE_AFTER_0900"
    assert [k for k, _ in e.requests] == ["BAC"]


def test_original_before_send_hook_cannot_push_a_dispatch_after_09(environment):
    e = environment

    def delay(_url):
        e.now = e.now.replace(hour=9, minute=1)

    e.fetcher._before_send = delay
    result, _ = collect(e)
    assert result["terminal_blocked"] and e.requests == []
    assert result["reason"] == "MORNING_CAPTURE_AFTER_0900"
    assert e.fetcher._before_send is delay


def test_malformed_prior_receipt_is_a_safe_refusal_without_dispatch(environment):
    e = environment
    prior = e.out.parent / "broken.json"
    prior.write_text("{ private contents should never appear in an exception")
    with pytest.raises(C.CollectionNotReady, match="^MORNING_PRIOR_INPUT_INVALID$"):
        collect(e, prior_result_path=prior)
    assert e.requests == []


@pytest.mark.parametrize("kind", ["BAC", "KYI", "UKC", "CYB", "CHA"])
def test_not_published_preserves_available_prefix_and_only_missing_resume(environment, kind):
    e = environment
    e.status[kind] = 404
    first, path = collect(e)
    assert first["status"] == "PARTIAL" and not first["terminal_blocked"]
    assert kind in first["retryable_missing"]
    if kind == "CYB":
        assert e.requests[-1][0] == "CHA" and first["workout_proof_path"]
        assert first["capture_path"] is None and first["entry_manifest_path"]
    if kind == "CHA":
        assert first["capture_path"] and first["entry_manifest_path"]
    preserved = {m["kind"]: m for m in first["member_receipts"]}
    seen = len(e.requests)
    e.status.clear()
    e.now = e.now.replace(hour=8, minute=0)
    # A published KYI changes remotely: it must never replace this cohort's original.
    if "KYI" in preserved:
        e.files["KYI"] = [("KYI261121.txt", b"remote changed bytes must not be requested")]
    second, _ = collect(e, artifact_root=e.out.parent / "resume", prior_result_path=path)
    assert second["status"] == "COMPLETE"
    assert not set(preserved).intersection(k for k, _ in e.requests[seen:])
    assert all(
        next(m for m in second["member_receipts"] if m["kind"] == k) == old
        for k, old in preserved.items()
    )
    for field in ("entry_manifest_path", "capture_path", "workout_proof_path"):
        if first[field] is not None:
            assert second[field] == first[field]


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_provider_refusal_is_terminal_and_cannot_resume(environment, status):
    e = environment
    e.status["CYB"] = status
    first, path = collect(e)
    assert first["terminal_blocked"] and first["reason"] == "SOURCE_REFUSED"
    assert e.requests[-1][0] == "CYB" and len(e.requests) == 4
    with pytest.raises(C.CollectionNotReady, match="PRIOR_COHORT_NOT_REUSABLE"):
        collect(e, artifact_root=e.out.parent / "resume", prior_result_path=path)
    assert len(e.requests) == 4


@pytest.mark.parametrize("mutation", ["duplicate", "wrongday", "otherkind", "garbage"])
def test_invalid_archive_is_preserved_but_never_promoted(environment, mutation):
    e = environment
    if mutation == "duplicate":
        e.files["CHA"] *= 2
    elif mutation == "wrongday":
        e.files["CHA"][0] = ("CHA261122.txt", e.files["CHA"][0][1])
    elif mutation == "otherkind":
        e.files["CHA"].append(("CYB261121.txt", b"not CHA"))
    else:
        e.files["CHA"][0] = ("CHA261121.txt", b"wrong record length")
    result, _ = collect(e)
    assert result["terminal_blocked"] and result["workout_proof_path"] is None
    assert result["entry_manifest_path"] and result["capture_path"]
    assert len(result["archive_receipts"]) == 5
    last = result["archive_receipts"][-1]
    raw = (e.out / "archives/CHA261121.zip").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == last["archive_sha256"]


def test_mutated_cached_source_refuses_without_another_get(environment):
    e = environment
    e.status["CHA"] = 404
    first, path = collect(e)
    receipt = first["archive_receipts"][0]
    (e.out / "blobs/sha256" / receipt["archive_sha256"]).write_bytes(b"mutated")
    with pytest.raises(C.CollectionNotReady, match="PRIOR_ARCHIVE_CHANGED"):
        collect(e, artifact_root=e.out.parent / "resume", prior_result_path=path)
    assert len(e.requests) == 5


def test_completed_cohort_resume_never_refetches(environment):
    e = environment
    first, path = collect(e)
    e.now += dt.timedelta(minutes=10)
    second, _ = collect(e, artifact_root=e.out.parent / "resume", prior_result_path=path)
    assert second["status"] == "COMPLETE" and second["requests_sent"] == 0
    assert len(e.requests) == 5
    assert second["entry_manifest_path"] == first["entry_manifest_path"]


def test_workout_proof_seals_with_existing183_original_adapter(environment):
    from scripts.jrdb_production183 import morning as M

    e = environment
    result, _ = collect(e)
    proof = result["workout_proof_inputs"]
    manifest = json.loads(Path(result["entry_manifest_path"]).read_bytes())
    entry = {
        "status": "STAGED",
        "source_contract_version": C.VERSION,
        "source_contract_sha": C.CONTRACT_SHA,
        "decode_profile": "jrdb_canonical",
        "legacy_mapping_dependency": False,
        "day": DAY.isoformat(),
        "observed_at": manifest["observed_at"],
        "raw_sha256": {k: v["sha256"] for k, v in manifest["files"].items()},
        "entries": 2,
        "races": 1,
        "native_rows": [
            {
                "race_id": "202605050101",
                "horse_id": f"202310000{n}",
                "horse_number": n,
                "race_date": DAY.isoformat(),
                "entry_status": "started",
            }
            for n in (1, 2)
        ],
    }
    activation = {
        "source_contract_version": C.VERSION,
        "source_contract_sha": C.CONTRACT_SHA,
        "workout_schema_sha": M.SCHEMA_SHA,
    }
    env, _ = M.create_workout(
        entry_receipt=entry,
        expected_entry_receipt_sha=C.identity_sha(entry),
        proof_inputs=proof,
        activation=activation,
        out=e.out.parent / "sealed",
        clock=lambda: e.now,
    )
    assert env["status"] == "SEALED_ORIGINAL_NATIVE_INPUT"
