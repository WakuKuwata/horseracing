"""Independent fail-closed integration checks; synthetic data and zero external IO."""

import datetime as dt
import json
from pathlib import Path

import pytest

from horseracing_training.jrdb_feature_cycle179.records import sha256_bytes
from scripts.jrdb179_forward import capture as C
from scripts.jrdb179_forward import forward as F
from scripts.jrdb179_forward import qualify as Q
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.tests.test_jrdb179_forward_qualification import (
    DAY,
    JST,
    prepared as shared_prepared,
    qualification,
    seal,
)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    yield from shared_prepared.__wrapped__(tmp_path, monkeypatch)


def test_capture_keeps_semantic_and_file_runtime_identities_distinct(tmp_path, monkeypatch):
    path = tmp_path / "runtime.json"
    path.write_text('{"invented":"private fixture"}')
    semantic = "a" * 64
    monkeypatch.setattr(
        C,
        "RUNTIME_VERIFIER",
        lambda path: {
            "year": 2026,
            "groups": ["T2", "M1"],
            "recipe": "union-T2-M1",
            "operational_registration_sha": semantic,
        },
    )
    body_sha, file_sha = C._runtime(path)
    assert body_sha == semantic
    assert file_sha == sha256_bytes(path.read_bytes())
    assert body_sha != file_sha


def test_capture_bound_to_different_runtime_bytes_cannot_seal(prepared):
    p = prepared
    capture = Q.read(p.capture_path)
    capture["runtime_file_sha"] = "f" * 64
    # Synthetic fixture mutation only, deliberately simulating a stale capture.
    p.capture_path.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="RUNTIME"):
        seal(p)


def test_manifest_write_crossing_cutoff_has_no_completion_witness(prepared, monkeypatch):
    p = prepared
    original_write = p.store.write_json

    def slow_manifest_write(path, value):
        output = original_write(path, value)
        if str(path).endswith("qualified-input.json"):
            p.clock.now = dt.datetime.combine(DAY, dt.time(9, 0, 1), JST)
        return output

    monkeypatch.setattr(p.store, "write_json", slow_manifest_write)
    with pytest.raises(ValueError, match="0900"):
        seal(p)
    prefix = p.store.path(
        f"forward-inputs/{p.runtime['operational_registration_sha']}/{DAY}"
    )
    assert (prefix / "qualified-input.json").is_file()
    assert not (prefix / "completion-witness.json").exists()
    with pytest.raises(FileNotFoundError):
        Q.load_qualified_input(prefix / "qualified-input.json", p.runtime, p.store)


def test_seal_without_completion_witness_never_becomes_eligible(prepared):
    p = prepared
    sealed = seal(p)
    witness = Path(sealed["input_manifest"]).parent / "completion-witness.json"
    witness.unlink()
    with pytest.raises(FileNotFoundError):
        qualification(p, sealed)


def test_finishing_after_quote_thirty_second_deadline_refuses(prepared):
    p = prepared
    sealed = seal(p)
    original = p.predictions["candidate"]

    def slow_candidate(rows):
        result = original(rows)
        p.clock.now += dt.timedelta(seconds=31)
        return result

    p.predictions["candidate"] = slow_candidate
    result = qualification(p, sealed)
    assert result["eligible_records"] == 0
    assert result["records"][0]["reason"] == "LATE_PREDICTION"
    assert result["horizon_started"] is False


def test_v5_quote_without_original_input_stays_waiting(prepared):
    p = prepared
    result = Q.qualify_day(
        DAY,
        runtime_path=p.runtime_path,
        engine=p.engine,
        store=p.store,
        clock=p.clock,
        quote_batch=[p.quote],
        predictors=p.predictions,
    )
    assert result["status"] == "WAITING_ORIGINAL_INPUT"
    assert result["reasons"] == ["NO_ORIGINAL_0900_INPUT_SEAL"]
    assert result["records"] == []
    assert result["horizon_started"] is False


def test_status_reports_cannot_enter_legacy_settlement_record_glob(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts/jrdb-feature-cycle179", owner_root=tmp_path)
    candidate = {
        "candidate_id": "invented-forward-candidate",
        "candidate_sha": "a" * 64,
        "horizon_dates": ["2026-11-22"],
    }
    monkeypatch.setattr(F, "verify_forward", lambda path, store: (candidate, {}))
    expected = store.write_json(
        f"shadow/{candidate['candidate_id']}/2026-11-22/202605050201.json",
        {
            "candidate_id": candidate["candidate_id"],
            "candidate_sha": candidate["candidate_sha"],
            "qualification_only": False,
            "race_date": "2026-11-22",
            "race_id": "202605050201",
            "eligible": True,
        },
    )
    for hour in (11, 12):
        report = F.forward_status(
            "unused-fixture-candidate",
            store=store,
            clock=lambda: dt.datetime(2026, 11, 22, hour, tzinfo=JST),
        )
        assert report["days"]["2026-11-22"] == {"observed": 1, "eligible": 1}
    # This is the existing settle/handoff loader pattern, deliberately unchanged.
    legacy_records = list(store.path(f"shadow/{candidate['candidate_id']}").glob("*/*.json"))
    assert legacy_records == [expected]
    assert list(store.path(f"forward-reports/{candidate['candidate_id']}").glob("*.json"))
