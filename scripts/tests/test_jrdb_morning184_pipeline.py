"""Fake backend orchestration checks: no supplier, credentials, database or fit."""

from __future__ import annotations

import datetime as dt
import fcntl
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.jrdb_morning184 import pipeline as P

DAY = dt.date(2026, 11, 21)
BEFORE = dt.datetime(2026, 11, 21, 7, 30, tzinfo=P.JST)


class Clock:
    value = BEFORE

    def __call__(self):
        return self.value


class FakeBackend:
    def __init__(self, *, missing=(), terminal=False, failures=None):
        self.calls = []
        self.missing = list(missing)
        self.terminal = terminal
        self.failures = failures or {}
        self.done = set()
        self.writes = []

    def ensure_history(self, settings, day, out, clock):
        self.calls.append("history")
        if "history" in self.failures:
            return {"status": "NOT_READY", "reason": self.failures["history"]}
        return {"status": "UNCHANGED"}

    def preflight(self, settings, day, clock):
        self.calls.append("preflight")
        if "preflight" in self.failures:
            raise ValueError(self.failures["preflight"])
        return {"policy_file_sha": "synthetic"}

    def collect(self, settings, day, out, prior_path, clock):
        self.calls.append(("collect", prior_path))
        if "collect" in self.failures:
            raise ValueError(self.failures["collect"])
        previous = P.read(prior_path) if prior_path else {}
        original = Path(previous.get("artifact_root", out))
        original.mkdir(parents=True, exist_ok=True)
        entry = previous.get("entry_manifest_path") or str(original / "entry-manifest.json")
        if not Path(entry).exists():
            P.atomic_json(entry, {"invented": "entry originals"})
        capture = previous.get("capture_path")
        if "CYB" not in self.missing and not capture:
            capture = str(Path(out) / "t2-capture.json")
            P.atomic_json(capture, {"invented": "KYI CYB"})
        workout = previous.get("workout_proof_path")
        if "CHA" not in self.missing and not workout:
            workout = str(Path(out) / "workout-proof.json")
            P.atomic_json(workout, {"invented": "KYI CHA"})
        result = {
            "day": str(day),
            "status": "PARTIAL" if self.missing else "COMPLETE",
            "artifact_root": str(out),
            "entry_manifest_path": entry,
            "entry_manifest_file_sha": P.file_sha(entry),
            "capture_path": capture,
            "capture_file_sha": P.file_sha(capture) if capture else None,
            "workout_proof_path": workout,
            "workout_proof_file_sha": P.file_sha(workout) if workout else None,
            "retryable_missing": self.missing if not self.terminal else [],
            "terminal_refusal": self.terminal,
            "reason": "SOURCE_REFUSED"
            if self.terminal
            else "NOT_PUBLISHED"
            if self.missing
            else None,
            "requests_sent": len(self.missing) if prior_path else 5,
        }
        path = Path(out) / "capture-result.json"
        P.atomic_json(path, result)
        return {
            **result,
            "workout_proof_inputs": {"secret_bytes": b"NEVER_SERIALIZE"},
        }, path

    def _stage(self, name):
        self.calls.append(name)
        if name in self.failures:
            raise ValueError(self.failures[name])
        reused = name in self.done
        if not reused:
            self.writes.append(name)
        self.done.add(name)
        return {"reused": reused}

    def entries(self, *args):
        return self._stage("entries")

    def t2(self, *args):
        return self._stage("t2")

    def t1(self, *args):
        return self._stage("t1")

    def verify(self, settings, day, clock):
        self.calls.append("verify")
        if "verify" in self.failures:
            raise ValueError(self.failures["verify"])
        P.require("entries" in self.done, "NO_REGISTERED_NATIVE_ENTRY")
        head = "112" if {"t2", "t1"} <= self.done else "100" if "t2" in self.done else "77"
        return {
            "status": "READY_" + head,
            "head": "win" + head,
            "actual_prediction": False,
        }


@pytest.fixture
def context(tmp_path, monkeypatch):
    import httpx
    import lightgbm
    import psycopg

    def forbidden(*_args, **_kwargs):
        pytest.fail("actual supplier / database / model fit / credential access")

    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(lightgbm, "train", forbidden)
    return {
        "artifact_root": str(tmp_path / "runs"),
        "request_cutoff": "08:55",
        "max_morning_attempts": 4,
    }, Clock()


def test_complete_cohort_registers112_in_order_and_never_claims_live_prediction(
    context,
):
    settings, clock = context
    backend = FakeBackend()
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_112" and result["actual_prediction"] is False
    assert backend.calls == [
        "history",
        "preflight",
        ("collect", None),
        "entries",
        "t2",
        "t1",
        "verify",
    ]
    assert backend.writes == ["entries", "t2", "t1"]
    assert result["requests_sent_this_attempt"] == 5
    state = P.read(result["state_path"])
    assert state["state_sha"] == P.identity({k: v for k, v in state.items() if k != "state_sha"})
    assert "NEVER_SERIALIZE" not in Path(result["state_path"]).read_text()


def test_repeated_complete_attempt_has_no_fetch_or_duplicate_native_writes(context):
    settings, clock = context
    backend = FakeBackend()
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_112" and result["requests_sent_this_attempt"] == 0
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 1
    assert backend.writes == ["entries", "t2", "t1"]


@pytest.mark.parametrize(
    "missing,initial",
    [(["CHA"], "READY_100"), (["CYB"], "READY_77"), (["CYB", "CHA"], "READY_77")],
)
def test_partial_cohort_resumes_only_missing_suppliers_without_rewriting_entries(
    context, missing, initial
):
    settings, clock = context
    backend = FakeBackend(missing=missing)
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert first["status"] == initial and first["retryable"]
    first_entry = P.read(first["state_path"])["entry_manifest_path"]
    backend.missing = []
    clock.value += dt.timedelta(minutes=30)
    second = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert second["status"] == "READY_112"
    assert P.read(second["state_path"])["entry_manifest_path"] == first_entry
    collects = [c for c in backend.calls if isinstance(c, tuple)]
    assert len(collects) == 2 and collects[1][1] == first["collection_path"]
    assert (
        backend.writes.count("entries")
        == backend.writes.count("t2")
        == backend.writes.count("t1")
        == 1
    )


def test_terminal_supplier_refusal_never_retries_and_preserves_qualified100(context):
    settings, clock = context
    backend = FakeBackend(missing=["CHA"], terminal=True)
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    second = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert first["status"] == second["status"] == "READY_100"
    assert not second["retryable"] and second["terminal_refusal"]
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 1


def test_no_source_or_stage_is_created_after_deadline(context):
    settings, clock = context
    clock.value = BEFORE.replace(hour=8, minute=56)
    backend = FakeBackend()
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "MORNING_PIPELINE_REQUEST_CUTOFF"
    ]
    assert not backend.writes and not any(isinstance(c, tuple) for c in backend.calls)


def test_after_request_cutoff_preserves_already_verified100_without_retry(context):
    settings, clock = context
    backend = FakeBackend(missing=["CHA"])
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    clock.value = BEFORE.replace(hour=8, minute=56)
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_100" and not result["retryable"]
    assert "MORNING_PIPELINE_REQUEST_CUTOFF" in result["reasons"]
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 1


def test_bounded_missing_only_attempts_keep_qualified100(context):
    settings, clock = context
    backend = FakeBackend(missing=["CHA"])
    for _ in range(5):
        result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_100" and not result["retryable"]
    assert "MORNING_PIPELINE_ATTEMPT_BUDGET_EXHAUSTED" in result["reasons"]
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 4


def test_after09_only_reverifies_existing_input_no_history_fetch_or_seal(context):
    settings, clock = context
    backend = FakeBackend()
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    backend.calls.clear()
    clock.value = BEFORE.replace(hour=10)
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_112" and result["requests_sent_this_attempt"] == 0
    assert backend.calls == ["preflight", "verify"]


def test_exactly09_is_verification_only(context):
    settings, clock = context
    backend = FakeBackend()
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    backend.calls.clear()
    clock.value = BEFORE.replace(hour=9, minute=0)
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_112"
    assert backend.calls == ["preflight", "verify"]
    assert result["requests_sent_this_attempt"] == 0


def test_transient_history_not_ready_can_use_next_bounded_slot(context):
    settings, clock = context
    backend = FakeBackend()
    replies = iter(
        [
            {
                "status": "NOT_READY",
                "reason": "HISTORY_OFFICIAL_RESULTS_NOT_READY",
                "retryable": True,
                "requests_sent": 2,
            },
            {"status": "UNCHANGED", "requests_sent": 0},
        ]
    )
    backend.ensure_history = lambda *args: next(replies)
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert first["status"] == "NOT_READY" and first["retryable"]
    assert first["requests_sent_this_attempt"] == first["history_requests_sent_this_attempt"] == 2
    assert not backend.writes
    second = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert second["status"] == "READY_112"


def test_terminal_history_refusal_is_not_repeated(context):
    settings, clock = context
    backend = FakeBackend()
    calls = []

    def refuse(*args):
        calls.append(True)
        return {
            "status": "NOT_READY",
            "reason": "HISTORY_OFFICIAL_SOURCE_REFUSED",
            "retryable": False,
        }

    backend.ensure_history = refuse
    for _ in range(2):
        result = P.run_morning(settings, DAY, clock=clock, backend=backend)
        assert result["status"] == "NOT_READY" and not result["retryable"]
        assert result["terminal_refusal"]
    assert calls == [True]


def test_history_transient_attempts_have_finite_budget(context):
    settings, clock = context
    backend = FakeBackend()
    calls = []

    def pending(*args):
        calls.append(True)
        return {
            "status": "NOT_READY",
            "reason": "HISTORY_OFFICIAL_RESULTS_NOT_READY",
            "retryable": True,
        }

    backend.ensure_history = pending
    for _ in range(5):
        result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert not result["retryable"] and len(calls) == 4
    assert result["reasons"] == ["MORNING_PIPELINE_HISTORY_ATTEMPT_BUDGET_EXHAUSTED"]


def test_crossing09_after_raw_capture_does_not_register_entry_or_backdate(context):
    settings, clock = context
    backend = FakeBackend()
    original = backend.collect

    def crossing(*args):
        value = original(*args)
        clock.value = BEFORE.replace(hour=9, minute=1)
        return value

    backend.collect = crossing
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "NOT_READY" and result["reasons"] == ["MORNING_PIPELINE_AFTER_0900"]
    assert not backend.writes


def test_uncertain_interrupted_collection_is_not_reissued(context):
    settings, clock = context
    backend = FakeBackend(failures={"collect": "REQUEST_PROCESS_INTERRUPTED"})
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    backend.failures = {}
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["reasons"] == ["MORNING_PIPELINE_COLLECTION_UNCONFIRMED"]
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 1


def test_exact_published_collection_is_recovered_after_checkpoint_interruption(context):
    settings, clock = context
    backend = FakeBackend()
    original = backend.collect

    def interrupted(*args):
        original(*args)
        raise ValueError("RESULT_CHECKPOINT_INTERRUPTED")

    backend.collect = interrupted
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    backend.collect = original
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_112"
    assert len([c for c in backend.calls if isinstance(c, tuple)]) == 1


def test_missing_history_or_invalid_deployment_never_fetches(context):
    settings, clock = context
    for failure in ("history", "preflight"):
        local = {
            **settings,
            "artifact_root": str(Path(settings["artifact_root"]) / failure),
        }
        backend = FakeBackend(failures={failure: "NATIVE_HISTORY_NOT_READY"})
        result = P.run_morning(local, DAY, clock=clock, backend=backend)
        assert result["status"] == "NOT_READY"
        assert not any(isinstance(c, tuple) for c in backend.calls)


def test_ineligible_t2_keeps_t1_and_native77_without_claiming112(context):
    settings, clock = context
    backend = FakeBackend(failures={"t2": "T2_COMPONENT_NOT_VERIFIED"})
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["status"] == "READY_77"
    assert result["reasons"] == ["T2_COMPONENT_NOT_VERIFIED"]
    assert backend.writes == ["entries", "t1"]


def test_per_day_lock_blocks_duplicate_fetch_and_state_mutation(context):
    settings, clock = context
    folder = Path(settings["artifact_root"]) / str(DAY) / "morning"
    folder.mkdir(parents=True)
    with (folder / "pipeline.lock").open("a") as lock:
        (folder / "pipeline.lock").chmod(0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = FakeBackend()
        result = P.run_morning(settings, DAY, clock=clock, backend=backend)
        assert result["reasons"] == ["MORNING_PIPELINE_BUSY"] and not backend.calls


def test_mutated_state_and_collection_are_rejected(context):
    settings, clock = context
    backend = FakeBackend()
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    state_path = Path(first["state_path"])
    saved = state_path.read_bytes()
    state = P.read(state_path)
    state["attempts"] = 0
    P.atomic_json(state_path, state)
    with pytest.raises(P.PipelineNotReady, match="MORNING_PIPELINE_STATE_CHANGED"):
        P.run_morning(settings, DAY, clock=clock, backend=backend)
    state_path.write_bytes(saved)
    Path(first["collection_path"]).write_text("{}")
    changed = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert changed["reasons"] == ["MORNING_PIPELINE_COLLECTION_CHANGED"]


def test_exception_details_cannot_escape_into_status(context):
    settings, clock = context
    backend = FakeBackend(failures={"collect": "password=private-secret https://private.example/"})
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert result["reasons"] == ["MORNING_PIPELINE_COLLECTION_FAILED"]
    assert "private-secret" not in Path(result["state_path"]).read_text()


def native_entries_fixture(tmp_path, monkeypatch, statuses):
    from scripts.source_exclusive180 import activate, service

    config = tmp_path / "config.json"
    P.atomic_json(config, {"entry_receipts": {}})
    manifest = tmp_path / "entry-manifest.json"
    P.atomic_json(manifest, {"files": {k: {"sha256": k * 3} for k in ("BAC", "KYI", "UKC")}})
    collection = {
        "entry_manifest_path": str(manifest),
        "entry_manifest_file_sha": P.file_sha(manifest),
    }
    calls, registered = [], []

    def run(*args, **kwargs):
        calls.append(kwargs["output"])
        status = statuses[min(len(calls) - 1, len(statuses) - 1)]
        P.atomic_json(Path(kwargs["output"]) / "result.json", status)
        if status["status"] == "NATIVE_ENTRIES_COMMITTED":
            P.atomic_json(
                Path(kwargs["output"]) / "entry-receipt.json",
                {
                    "day": str(DAY),
                    "raw_sha256": {k: k * 3 for k in ("BAC", "KYI", "UKC")},
                },
            )
        return status

    monkeypatch.setattr(service, "runtime_deadline", lambda **kwargs: nullcontext())
    monkeypatch.setattr(service, "run_service", run)
    monkeypatch.setattr(activate, "_register_entry_locked", lambda **kwargs: registered.append(kwargs))
    settings = {
        "model_config_path": str(config),
        "policy_path": "unused",
        "database_profile": "unused",
    }
    return settings, collection, calls, registered


def test_native_entry_commit_uncertainty_stops_without_duplicate_write(tmp_path, monkeypatch):
    statuses = [{"status": "NOT_READY", "business_write_state": "COMMIT_NOT_CONFIRMED"}]
    settings, collection, calls, registered = native_entries_fixture(
        tmp_path, monkeypatch, statuses
    )
    for _ in range(2):
        with pytest.raises(P.PipelineNotReady, match="MORNING_PIPELINE_ENTRY_COMMIT_UNCONFIRMED"):
            P.NativeBackend().entries(
                settings, DAY, collection, tmp_path / "entries", lambda: BEFORE
            )
    assert len(calls) == 1 and not registered


def test_native_safe_failure_gets_new_attempt_and_published_receipt_reused(tmp_path, monkeypatch):
    statuses = [
        {"status": "NOT_READY", "business_write_state": "NOT_STARTED"},
        {"status": "NATIVE_ENTRIES_COMMITTED", "business_write_state": "COMMITTED"},
    ]
    settings, collection, calls, registered = native_entries_fixture(
        tmp_path, monkeypatch, statuses
    )
    backend = P.NativeBackend()
    with pytest.raises(P.PipelineNotReady, match="MORNING_PIPELINE_ENTRY_SAFE_FAILURE"):
        backend.entries(settings, DAY, collection, tmp_path / "entries", lambda: BEFORE)
    result = backend.entries(settings, DAY, collection, tmp_path / "entries", lambda: BEFORE)
    backend.entries(settings, DAY, collection, tmp_path / "entries", lambda: BEFORE)
    assert len(calls) == 2 and len(registered) == 2 and Path(result["path"]).is_file()


@pytest.mark.parametrize("previous_day,manual_refresh,sealed", [
    (True, False, False), (True, False, True), (False, False, False),
    (False, True, False), (False, True, True),
])
def test_morning_entries_replace_only_unsealed_early_data(
    tmp_path, monkeypatch, previous_day, manual_refresh, sealed,
):
    statuses = [{"status": "NATIVE_ENTRIES_COMMITTED", "business_write_state": "COMMITTED"}]
    settings, collection, calls, registered = native_entries_fixture(tmp_path, monkeypatch, statuses)
    prior = tmp_path / "prior.json"
    receipt = {
        "day": str(DAY), "raw_sha256": {k: "prior" for k in ("BAC", "KYI", "UKC")},
        "observed_at": (BEFORE - dt.timedelta(days=int(previous_day))).isoformat(),
    }
    if manual_refresh:
        receipt["entry_import_origin"] = "day_refresh"
    P.atomic_json(prior, receipt)
    metadata = {"path": str(prior), "file_sha": P.file_sha(prior), "semantic_sha": P.identity(receipt)}
    P.atomic_json(Path(settings["model_config_path"]), {
        "entry_receipts": {str(DAY): metadata},
        "morning_inputs": {str(DAY): {}} if sealed else {},
    })
    backend = P.NativeBackend()
    if not (previous_day or manual_refresh) or sealed:
        with pytest.raises(P.PipelineNotReady, match="MORNING_PIPELINE_REGISTERED_ENTRY_CONFLICT"):
            backend.entries(settings, DAY, collection, tmp_path / "entries", lambda: BEFORE)
        assert not calls and not registered
    else:
        result = backend.entries(settings, DAY, collection, tmp_path / "entries", lambda: BEFORE)
        assert not result["reused"] and len(calls) == len(registered) == 1
        assert registered[0]["expected_entry"] == metadata


def test_only_declared_public_raw_is_copied_into_current_cohort_cas(tmp_path, monkeypatch):
    import hashlib

    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    from scripts.source_exclusive180 import morning

    current = ArtifactStore(tmp_path / "current")
    raw_keys = {
        current.put_blob(raw)
        for raw in (b"KYI archive", b"KYI member", b"CYB archive", b"CYB member")
    }
    raw_keys_list = sorted(raw_keys)
    members = [
        {
            "kind": k,
            "member_sha256": raw_keys_list[i],
            "archive_sha256": raw_keys_list[i + 2],
            "parent_archive_receipt_id": k,
        }
        for i, k in enumerate(("KYI", "CYB"))
    ]
    archives = [{"receipt_id": r["kind"], "archive_sha256": r["archive_sha256"]} for r in members]
    capture = current.root / "t2-capture.json"
    P.atomic_json(capture, {"member_receipts": members, "archive_receipts": archives})
    documents = {}
    for name in ("component", "revision", "review"):
        path = tmp_path / (name + ".json")
        P.atomic_json(path, {"kind": name})
        documents[name] = path
    trusted = P.file_sha(documents["review"])
    anchor = tmp_path / "anchor.json"
    P.atomic_json(
        anchor,
        {
            "trusted_review_sha": trusted,
            **{k + "_path": str(v) for k, v in documents.items()},
        },
    )
    config = tmp_path / "config.json"
    P.atomic_json(config, {"morning_inputs": {}, "trusted_t2_review_sha": trusted})
    public_root = tmp_path / "public"
    codebook = b"approved management codebook original"
    code_sha = hashlib.sha256(codebook).hexdigest()
    public_blob = public_root / "blobs/sha256" / code_sha
    public_blob.parent.mkdir(parents=True)
    public_blob.write_bytes(codebook)
    expected = {P.file_sha(p) for p in documents.values()} | {code_sha}
    monkeypatch.setattr(morning, "_needed", lambda *_: expected | raw_keys)
    checked = []

    def prepare(**kwargs):
        assert kwargs["cas_root"] == str(current.root)
        assert current.get_blob(code_sha) == codebook
        assert all(current.get_blob(sha) for sha in expected | raw_keys)
        path = Path(kwargs["out"]) / "proof-bundle.json"
        P.atomic_json(path, {"proof": "invented"})
        checked.append("public copied before original prepare")
        return {}, path

    def create(**kwargs):
        P.atomic_json(Path(kwargs["out"]) / "morning-input.json", {"day": str(DAY)})

    monkeypatch.setattr(morning, "prepare_proof_bundle", prepare)
    monkeypatch.setattr(morning, "create_from_config", create)
    monkeypatch.setattr(
        morning,
        "register_native_morning",
        lambda **kwargs: checked.append("registered"),
    )
    settings = {
        "model_config_path": str(config),
        "policy_path": "unused",
        "anchor_path": str(anchor),
        "anchor_file_sha": P.file_sha(anchor),
        "public_cas_root": str(public_root),
    }
    collection = {
        "capture_path": str(capture),
        "capture_file_sha": P.file_sha(capture),
        "artifact_root": str(current.root),
    }
    result = P.NativeBackend().t2(settings, DAY, collection, tmp_path / "t2", lambda: BEFORE)
    assert result["file_sha"] == P.file_sha(result["manifest_path"])
    assert checked == ["public copied before original prepare", "registered"]
    assert set(p.name for p in public_blob.parent.iterdir()) == {code_sha}


def test_supplier_request_cutoff_is_checked_after_shared_wait(tmp_path, monkeypatch):
    from horseracing_scrape.jrdb import request_gate

    from scripts.jrdb179_forward import capture
    from scripts.jrdb_morning184 import collector
    from scripts.source_exclusive180 import manual

    clock = Clock()
    clock.value = BEFORE.replace(hour=8, minute=54)
    monkeypatch.setattr(capture, "_credentials", lambda *_: (SimpleNamespace(), {}))
    monkeypatch.setattr(capture, "_quiet_http_logs", lambda: nullcontext())
    monkeypatch.setattr(request_gate, "RequestGate", lambda *args, **kwargs: object())
    monkeypatch.setattr(manual, "strict_policy", lambda _: ({}, "policy"))

    @contextmanager
    def fake_fetcher(startup, gate, clock, before_send):
        yield SimpleNamespace(before_send=before_send)

    def collect(*args, **kwargs):
        clock.value = clock.value.replace(minute=56)
        kwargs["fetcher"].before_send("invented supplier URL")
        pytest.fail("transport cannot be reached after the deadline")

    monkeypatch.setattr(capture, "_fetcher", fake_fetcher)
    monkeypatch.setattr(collector, "collect_daily", collect)
    with pytest.raises(P.PipelineNotReady, match="MORNING_PIPELINE_REQUEST_CUTOFF"):
        P.NativeBackend().collect(
            {"policy_path": str(tmp_path / "policy"), "request_cutoff": "08:55"},
            DAY,
            tmp_path / "out",
            None,
            clock,
        )


def test_history_results_callback_uses_the_bounded_native_service(tmp_path, monkeypatch):
    from scripts.jrdb_morning184 import history

    settings = {"model_config_path": "invented"}
    clock = Clock()
    seen = []
    marker = {"status": "NATIVE_RESULTS_COMMITTED"}

    def run(action, day, race_id, out, configured, *, clock):
        seen.append((action, day, race_id, out, configured, clock))
        return marker

    def ensure(configured, day, out, *, clock, results_runner):
        assert configured is settings
        assert results_runner(DAY - dt.timedelta(days=1), "202605050501", out, clock) is marker
        return {"status": "UNCHANGED"}

    monkeypatch.setattr(P, "run_service_native", run)
    monkeypatch.setattr(history, "ensure_history", ensure)
    assert P.NativeBackend().ensure_history(settings, DAY, tmp_path, clock)["status"] == "UNCHANGED"
    assert seen == [
        (
            "results",
            DAY - dt.timedelta(days=1),
            "202605050501",
            tmp_path,
            settings,
            clock,
        )
    ]
