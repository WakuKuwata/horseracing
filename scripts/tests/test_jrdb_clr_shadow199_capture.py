"""Generated clocks/fields: no real model load, network, DB or training."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.dataset import native_frame_sha
from scripts.jrdb_clr_shadow199 import build as B
from scripts.jrdb_clr_shadow199 import capture as A


def write(path, value, seal=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if seal:
        value = {**value, seal: identity_sha(value)}
    path.write_text(json.dumps(value, ensure_ascii=False))
    return value


@pytest.fixture
def sample(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    day, rid = dt.date(2026, 11, 21), "202603050101"
    # Native race identity is independent of this generated source day fixture.
    post = dt.datetime(2026, 11, 21, 12, tzinfo=A.JST)
    now = post - dt.timedelta(minutes=4)
    root, service = tmp_path / "shadow", tmp_path / "service"
    output = (
        service / day.isoformat() / "automatic184" / f"prediction-{rid}-0123456789-5"
    )
    output.mkdir(parents=True)
    configpath = tmp_path / "config.json"
    proofpath = tmp_path / "compiled.json"
    write(proofpath, {"status": "COMPILED"})
    config = {
        "enabled": True,
        "effective_from": "2026-11-21",
        "effective_through": "2026-12-31",
        "service_artifact_root": str(service),
        "artifact_root": str(root),
        "feature_names": ["odds"],
        "production_model_version": "production",
        "production_model_shas": {"win112": ["b"], "winCLR": ["c"]},
        "model_registration": B.descriptor(proofpath),
        "models": [],
        "max_capture_seconds": 20,
        "config_sha": "fixture",
    }
    write(configpath, config)
    monkeypatch.setattr(B, "CONFIG", configpath)
    monkeypatch.setattr(B, "load_config", lambda: config)
    rows = pd.DataFrame(
        {
            "race_id": [rid, rid],
            "horse_id": ["jrdb:1", "jrdb:2"],
            "horse_number": [1, 2],
            "race_date": [day.isoformat()] * 2,
            "field_size": [2, 2],
            "odds": [2.0, 3.0],
            "going": ["稍", "稍"],
        }
    )
    p112, pclr = np.array([0.4, 0.5]), np.array([0.6, 0.4])
    frame = rows[A.KEYS + ["race_date", "odds"]].copy()
    frame["p_raw"] = 0.5 * p112 + 0.5 * pclr
    audit = {
        "head": "winCLR",
        "native_features_sha": native_frame_sha(rows),
        "projection_sha": "p",
        "prediction_rows_sha": native_frame_sha(frame),
        "model_shas": config["production_model_shas"],
        "started_at": (now - dt.timedelta(seconds=10)).isoformat(),
        "completed_at": (now - dt.timedelta(seconds=9)).isoformat(),
        "clr_blend": {
            "parent112_probability_sha": A.vector_sha(p112),
            "parentCLR_probability_sha": A.vector_sha(pclr),
        },
    }
    prediction = SimpleNamespace(
        frame=frame, audit=audit, clr_snapshot=(rows, p112, pclr)
    )
    snapshot = output / "model-config.snapshot.json"
    write(snapshot, {"activation": "pinned"})
    receiptpath = output / "compute-receipt.json"
    receipt = write(
        receiptpath,
        {
            "status": "PREPARED",
            "run_id": "run",
            "model_version": "production",
            "prediction_audit": audit,
            "model_config_snapshot_path": str(snapshot),
            "model_config_file_sha": B.sha(snapshot),
            "projection_audit": {
                "day": day.isoformat(),
                "race_ids": [rid],
                "cutoff": (post - dt.timedelta(minutes=5)).isoformat(),
                "post_times": {rid: post.isoformat()},
            },
        },
        "receipt_sha",
    )
    markerpath = output / "compute-receipt.committed.json"
    marker = {
        "status": "COMMITTED",
        "run_id": "run",
        "race_id": rid,
        "model_version": "production",
        "receipt_path": str(receiptpath),
        "receipt_file_sha": B.sha(receiptpath),
        "receipt_sha": receipt["receipt_sha"],
        "committed_at": (now - dt.timedelta(seconds=8)).isoformat(),
    }
    write(markerpath, marker, "commit_sha")
    monkeypatch.setattr(A, "_small", lambda *args: np.array([0.7, 0.3]))
    return SimpleNamespace(
        day=day,
        rid=rid,
        post=post,
        now=now,
        output=output,
        receipt=receipt,
        receiptpath=receiptpath,
        markerpath=markerpath,
        prediction=prediction,
        config=config,
        root=root,
    )


def record(s, clock=None):
    return A.record(
        s.day,
        s.rid,
        s.output,
        s.receipt,
        s.receiptpath,
        s.markerpath,
        s.prediction,
        clock or (lambda: s.now),
    )


def test_capture_same_frame_and_exact_formula(sample):
    result = record(sample)
    assert result["status"] == "CAPTURED"
    pair = B.read(result["pair_path"], seal="pair_sha")
    assert np.allclose(
        [r["p_raw"] for r in pair["predictions"]["shadow"]],
        [0.5125, 0.4375],
        atol=0,
        rtol=1e-15,
    )
    assert pair["post_blend_normalization"] is False
    assert sum(r["p_raw"] for r in pair["predictions"]["shadow"]) == pytest.approx(0.95)
    assert pair["feature_snapshot"]["native_features_sha"] == native_frame_sha(
        sample.prediction.clr_snapshot[0]
    )
    assert (
        B.read(result["publication_path"], seal="publication_sha")["status"]
        == "ON_TIME"
    )
    before = Path(result["pair_path"]).read_bytes()
    assert record(sample)["status"] == "ALREADY_CAPTURED"
    assert Path(result["pair_path"]).read_bytes() == before


@pytest.mark.parametrize(
    "event",
    [
        "prediction-{rid}-0123456789-15",
        "results-{rid}-0123456789-5",
        "prediction-{rid}-bad-5",
    ],
)
def test_t5_only(sample, event):
    assert not A.select(
        sample.day, sample.rid, sample.output.with_name(event.format(rid=sample.rid))
    )


def test_no_manual_output(sample):
    assert not A.select(
        sample.day, sample.rid, sample.output.parent.parent / sample.output.name
    )


@pytest.mark.parametrize(
    "day", [dt.date(2026, 11, 20), dt.date(2027, 1, 1), "2026-11-21"]
)
def test_window_only(sample, day):
    assert not A.select(day, sample.rid, sample.output)


def test_missing_snapshot_records_unavailable(sample):
    sample.prediction.clr_snapshot = None
    r = record(sample)
    assert (
        r["status"] == "SHADOW_UNAVAILABLE"
        and r["reason"] == "SHADOW_SNAPSHOT_UNAVAILABLE"
    )
    assert not (
        sample.root / sample.day.isoformat() / "pairs" / f"{sample.rid}.json"
    ).exists()


def test_parent_vector_mutation_refused(sample):
    sample.prediction.clr_snapshot[1][0] += 0.01
    assert record(sample)["reason"] == "SHADOW_PRODUCTION_PARENT_CHANGED"


def test_feature_mutation_refused(sample):
    sample.prediction.clr_snapshot[0].loc[0, "going"] = "不"
    assert record(sample)["reason"] == "SHADOW_FEATURE_FRAME_CHANGED"


def test_expired_before_inference(sample, monkeypatch):
    monkeypatch.setattr(A, "_small", lambda *a: pytest.fail("must not score"))
    assert (
        record(sample, lambda: sample.post)["reason"]
        == "SHADOW_CAPTURE_AFTER_POST_OR_CLOCK_INVALID"
    )


def test_expired_after_inference(sample):
    values = iter([sample.now, sample.post, sample.post])
    assert record(sample, lambda: next(values))["reason"] == "SHADOW_SCORING_EXPIRED"


def test_actual_publication_late_is_excluded(sample):
    values = iter([sample.now, sample.now, sample.now, sample.post])
    r = record(sample, lambda: next(values))
    assert r["status"] == "SHADOW_LATE_PUBLICATION"
    assert B.read(r["publication_path"], seal="publication_sha")["status"] == "LATE"


def test_commit_proof_changed_refused(sample):
    marker = B.read(sample.markerpath)
    marker["run_id"] = "other"
    marker.pop("commit_sha")
    write(sample.markerpath, marker, "commit_sha")
    assert record(sample)["reason"] == "SHADOW_COMMIT_PROOF_CHANGED"


def test_non_clr_does_not_shadow_fallback(sample):
    sample.prediction.audit["head"] = "winB50"
    # Source unchanged: reject the mismatch before considering a fallback frame.
    assert record(sample)["reason"] == "SHADOW_COMMIT_PROOF_CHANGED"
