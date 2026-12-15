"""Prospective capture tests: fake HTTP and an isolated temporary shared gate only."""

import contextlib
import datetime as dt
import io
import json
import logging
import zipfile

import httpx
import pytest

from horseracing_scrape.jrdb.fetch import JrdbFetcher
from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_training.jrdb_feature_cycle179.records import sha256_bytes
from scripts.jrdb179_forward import capture as C

DAY = dt.date(2026, 11, 21)
JST = dt.timezone(dt.timedelta(hours=9))


class Clock:
    def __init__(self, value=None):
        self.now = value or dt.datetime(2026, 11, 21, 8, tzinfo=JST)
        self.seconds = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.seconds += seconds
        self.now += dt.timedelta(seconds=seconds)

    def monotonic(self):
        return self.seconds


def raw(kind, filename_date="261121"):
    layout = research_layout(kind)
    data = bytearray(b" " * (layout.record_length - 2))
    values = {
        "race_key": "05265501",
        "horse_number": "01",
        "blood_reg_no": "23100001",
        "course_type": "1",
        "training_type": "99",
    }
    for field in layout.fields:
        if field.name in values:
            data[field.slice] = values[field.name].encode().ljust(field.length)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(f"{kind}{filename_date}.txt", bytes(data) + b"\r\n")
    return stream.getvalue()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C, "ART", tmp_path / "artifacts/jrdb-feature-cycle179")
    (tmp_path / "config").mkdir()
    policy = tmp_path / "config/source-operations.json"
    policy.write_text(
        json.dumps(
            {
                "jrdb_enabled": True,
                "jrdb_interval_seconds": 5,
                "jrdb_archive_blackout": True,
                "capture_only_dates": [DAY.isoformat()],
                "capture_only_approved_by": "synthetic-user",
                "capture_only_approved_at": "2026-11-15T00:00:00Z",
            }
        )
    )
    credentials = tmp_path / "config/.env.jrdb"
    credentials.write_text("JRDB_MEMBER_USER=invented\nJRDB_MEMBER_PASSWORD=invented\n")
    credentials.chmod(0o600)
    art = C.ART
    art.mkdir(parents=True)
    for name in ("request_gate.py", "fetch.py"):
        path = tmp_path / "scrape/src/horseracing_scrape/jrdb" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic source guard\n")
    op = art / "operations"
    op.mkdir()
    (op / "rollout.json").write_text(
        json.dumps(
            {
                "status": "VERIFIED",
                "owner_root": str(tmp_path),
                "old_ungated_processes": 0,
                "request_gate_sha": sha256_bytes(
                    (
                        tmp_path / "scrape/src/horseracing_scrape/jrdb/request_gate.py"
                    ).read_bytes()
                ),
                "fetch_sha": sha256_bytes(
                    (
                        tmp_path / "scrape/src/horseracing_scrape/jrdb/fetch.py"
                    ).read_bytes()
                ),
            }
        )
    )
    runtime = art / "runtime.json"
    runtime.write_text("{}")
    validations = []

    def validate(path):
        validations.append(str(path))
        return {
            "year": 2026,
            "groups": ["T2", "M1"],
            "recipe": "union-T2-M1",
            "operational_registration_sha": "a" * 64,
        }

    monkeypatch.setattr(C, "RUNTIME_VERIFIER", validate)
    clock = Clock()
    calls = []
    statuses = {}

    def handler(request):
        kind = "KYI" if request.url.path.rsplit("/", 1)[-1].startswith("KYI") else "CYB"
        calls.append(kind)
        status = statuses.get(kind, 200)
        return httpx.Response(status, content=raw(kind) if status == 200 else b"")

    @contextlib.contextmanager
    def fetcher(startup, gate, clock, before_send):
        gate.sleep = clock.sleep
        gate.monotonic = clock.monotonic
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            yield JrdbFetcher(
                credentials=startup.credentials,
                min_interval_s=5,
                client=client,
                clock=clock,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
                before_send=before_send,
                request_gate=gate,
            )

    monkeypatch.setattr(C, "_fetcher", fetcher)
    return art, policy, runtime, clock, calls, statuses, validations


def test_dry_run_is_zero_request_without_credentials_or_gate(tmp_path, setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    (tmp_path / "config/.env.jrdb").unlink()
    result = C.capture_day(DAY, output=art / "dry", clock=clock)
    assert result["status"] == "DRY_RUN" and result["requests_sent"] == 0
    assert calls == [] and validations == []
    plan = json.loads((art / "dry/plan.json").read_text())
    assert plan["listing_confirmed"] is False and plan["existing"] == []
    assert plan["max_requests"] == 2 and {x["variant"] for x in plan["targets"]} == {
        "daily"
    }
    assert not (tmp_path / "artifacts/jrdb/control").exists()
    assert json.loads((art / "dry/decode.json").read_text())["status"] == "NOT_RUN"


def test_fake_two_daily_files_use_shared_gate_and_original_receipts(setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    result = C.capture_day(
        DAY,
        output=art / "sent",
        send=True,
        clock=clock,
        runtime_registration_path=runtime,
    )
    assert calls == ["KYI", "CYB"] and clock.seconds >= 5
    assert result["status"] == "COMPLETE" and result["requests_sent"] == 2
    assert len(validations) >= 3
    decoded = json.loads((art / "sent/decode.json").read_text())
    assert decoded["rows"] == 2
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    rows = ArtifactStore(art).read_parquet(decoded["observations_path"])
    assert rows.evidence_class.eq("ORIGINAL_OBSERVED").all()
    assert rows.horse_id.eq("2023100001").all()
    assert rows.selected_kyi_member_sha.nunique() == 1
    cyb_values = rows.loc[rows.kind.eq("CYB"), "validated_values"].iloc[0]
    assert cyb_values["course_type"] == "1" and cyb_values["training_type"] is None
    assert json.loads((art / "sent/catalog.json").read_text())["codebooks"] == {
        "course_type": ["1", "2", "3"]
    }


def test_404_is_attempted_once_and_same_day_cannot_be_retried(setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    statuses["CYB"] = 404
    result = C.capture_day(
        DAY,
        output=art / "first",
        send=True,
        clock=clock,
        runtime_registration_path=runtime,
    )
    assert result["status"] == "PARTIAL" and calls == ["KYI", "CYB"]
    with pytest.raises(ValueError, match="DAY_REQUEST_ALREADY_RESERVED"):
        C.capture_day(
            DAY,
            output=art / "again",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert calls == ["KYI", "CYB"]


@pytest.mark.parametrize(
    "when",
    [
        dt.datetime(2026, 11, 20, 18, 59, tzinfo=JST),
        dt.datetime(2026, 11, 21, 9, 0, 1, tzinfo=JST),
    ],
)
def test_outside_window_is_zero_request(setup, when):
    art, policy, runtime, clock, calls, statuses, validations = setup
    clock.now = when
    with pytest.raises(ValueError, match="OUTSIDE_CAPTURE_WINDOW"):
        C.capture_day(
            DAY,
            output=art / "blocked",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert calls == []


def test_unapproved_day_missing_runtime_or_rollout_is_zero_request(setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    with pytest.raises(ValueError, match="RUNTIME_REGISTRATION_REQUIRED"):
        C.capture_day(DAY, output=art / "no-runtime", send=True, clock=clock)
    doc = json.loads(policy.read_text())
    doc["capture_only_dates"] = []
    policy.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="DAY_NOT_APPROVED"):
        C.capture_day(
            DAY,
            output=art / "unapproved",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert calls == []


def test_source_change_between_requests_prevents_second_get(setup, monkeypatch):
    art, policy, runtime, clock, calls, statuses, validations = setup

    def verify(path):
        if calls:
            raise ValueError("SYNTHETIC_RUNTIME_SOURCE_CHANGED")
        return {
            "year": 2026,
            "groups": ["T2", "M1"],
            "recipe": "union-T2-M1",
            "operational_registration_sha": "a" * 64,
        }

    monkeypatch.setattr(C, "RUNTIME_VERIFIER", verify)
    result = C.capture_day(
        DAY,
        output=art / "changed",
        send=True,
        clock=clock,
        runtime_registration_path=runtime,
    )
    assert result["status"] == "REFUSED" and calls == ["KYI"]


def test_clock_crossing_cutoff_during_gate_wait_sends_no_second_request(setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    clock.now = dt.datetime(2026, 11, 21, 8, 59, 58, tzinfo=JST)
    result = C.capture_day(
        DAY,
        output=art / "late",
        send=True,
        clock=clock,
        runtime_registration_path=runtime,
    )
    assert result["status"] == "REFUSED" and calls == ["KYI"]


def test_auth_refusal_does_not_try_second_kind_and_http_logging_is_quiet(setup, caplog):
    art, policy, runtime, clock, calls, statuses, validations = setup
    statuses["KYI"] = 403
    with caplog.at_level(logging.DEBUG):
        result = C.capture_day(
            DAY,
            output=art / "auth",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert result["status"] == "REFUSED" and calls == ["KYI"]
    assert not any(
        "jrdb.com/member" in r.getMessage() or "Authorization" in r.getMessage()
        for r in caplog.records
    )


def test_rollout_source_change_refuses_before_get(setup):
    art, policy, runtime, clock, calls, statuses, validations = setup
    rollout = json.loads((art / "operations/rollout.json").read_text())
    rollout["fetch_sha"] = "a" * 64
    (art / "operations/rollout.json").write_text(json.dumps(rollout))
    with pytest.raises(ValueError, match="ROLLOUT_NOT_VERIFIED"):
        C.capture_day(
            DAY,
            output=art / "rollout",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert calls == []


def test_bad_credentials_permissions_is_zero_request(setup, tmp_path):
    art, policy, runtime, clock, calls, statuses, validations = setup
    (tmp_path / "config/.env.jrdb").chmod(0o644)
    with pytest.raises(ValueError, match="PRIVATE_JRDB_CREDENTIAL_PROFILE_REQUIRED"):
        C.capture_day(
            DAY,
            output=art / "profile",
            send=True,
            clock=clock,
            runtime_registration_path=runtime,
        )
    assert calls == []


def test_wrong_day_members_cannot_be_promoted_to_original(setup, monkeypatch):
    art, policy, runtime, clock, calls, statuses, validations = setup
    original = raw
    monkeypatch.setitem(
        globals(), "raw", lambda kind: original(kind, filename_date="261114")
    )
    result = C.capture_day(
        DAY,
        output=art / "wrong-member",
        send=True,
        clock=clock,
        runtime_registration_path=runtime,
    )
    assert result["status"] == "PARTIAL" and calls == ["KYI", "CYB"]
    captured = json.loads((art / "wrong-member/capture.json").read_text())
    assert captured["members"] == 0
    assert all(x["reason"] == "TARGET_MISMATCH" for x in captured["errors"])
    assert not (art / "observations").exists()
