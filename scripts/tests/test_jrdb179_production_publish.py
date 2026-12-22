"""Invented original CAS/seal → adopted rows and stdlib receipt; no external IO."""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest
from sqlalchemy.orm import Session

from horseracing_db.models import RaceHorse
from horseracing_eval import jrdb_adoption179 as C
from horseracing_training import jrdb_production179 as P
from scripts.jrdb179_forward import common, provision, runtime
from scripts.tests.test_jrdb179_forward_qualification import (
    JST,
    RID,
    prepared,  # noqa: F401 -- shared invented CAS/SQLite fixture
    seal,
)


class Writer:
    """Only the transaction boundary is faked; the read-side uses real SQLite."""

    def __init__(self, baseline, post):
        self.committed = {C.FALLBACK_VERSION: copy.deepcopy(baseline)}
        self.staged = copy.deepcopy(self.committed)
        self.post = post
        self.commits = 0
        self.rollbacks = 0

    def execute(self, query, parameters):
        assert "pg_advisory_xact_lock" in str(query)
        assert parameters == {"key": f"jrdb179:{RID}"}

    def scalar(self, query):
        assert "races.post_time" in str(query)
        return self.post

    def commit(self):
        self.committed = copy.deepcopy(self.staged)
        self.commits += 1

    def rollback(self):
        self.staged = copy.deepcopy(self.committed)
        self.rollbacks += 1


@pytest.fixture
def publishable(prepared, monkeypatch):  # noqa: F811 -- imported fixture
    p = prepared
    p.sealed = seal(p)
    p.clock.now = dt.datetime(2026, 11, 21, 10, tzinfo=JST)
    p.features = p.base.copy()
    p.features["horse_row_updated_at"] = p.clock.now - dt.timedelta(seconds=1)
    p.features["odds_observed_fallback"] = False
    p.run_id = uuid.uuid4()
    p.baseline_pred = p.features[
        ["race_id", "horse_id", "horse_number", "odds", "horse_row_updated_at"]
    ].rename(columns={"odds": "odds_used", "horse_row_updated_at": "odds_observed_at"})
    p.baseline_pred["win_prob"] = [0.6, 0.4]
    p.baseline_pred["expected_return"] = [1.2, 1.2]
    p.baseline_pred["booster"] = "ensemble_2026.json"
    p.baseline_pred["booster_sha256"] = "f" * 64
    p.baseline_pred["odds_observed_fallback"] = False
    baseline = [
        SimpleNamespace(
            **P.market_ev._row_values(
                row,
                model_version=C.FALLBACK_VERSION,
                pending=True,
                run_id=p.run_id,
                computed_at=p.clock.now,
            )
        )
        for row in p.baseline_pred.to_dict("records")
    ]
    p.original_baseline = copy.deepcopy(baseline)
    p.writer = Writer(baseline, p.quote["post_time"])
    p.runtime["model_dirs"] = {"union-T2-M1": []}
    p.runtime["training_registration_sha"] = "d" * 64
    monkeypatch.setattr(common, "ROOT", p.root)
    monkeypatch.setattr(common, "ART", p.store.root)
    monkeypatch.setattr(C, "ROOT", p.root)
    config = p.root / "config"
    config.mkdir(exist_ok=True)
    activation_path = config / "jrdb-production179.json"
    monkeypatch.setattr(C, "DEFAULT_ACTIVATION", activation_path)
    manifest = p.store.write_json(
        "synthetic/production-ensemble.json",
        {
            "year": 2026,
            "version": C.VERSION,
        },
    )
    activation = {
        "schema_version": 1,
        "enabled": True,
        "version": C.VERSION,
        "fallback_version": C.FALLBACK_VERSION,
        "authorization": {"basis": "USER_EXPLICIT_EXCEPTION"},
        "runtime_path": str(p.runtime_path),
        "runtime_registration_sha": p.runtime["operational_registration_sha"],
        "runtime_file_sha": common.sha(p.runtime_path),
        "model_manifest_path": str(manifest),
        "model_manifest_sha": common.sha(manifest),
    }
    activation["activation_sha"] = C.digest(activation)
    activation_path.write_text(json.dumps(activation))
    assert C.load_activation() == activation
    p.activation = activation
    monkeypatch.setattr(runtime, "verify_runtime", lambda path: p.runtime)
    monkeypatch.setattr(provision, "observer_engine", lambda: p.engine)
    # The publisher disposes owned engines. Keep this shared in-memory fixture alive.
    monkeypatch.setattr(p.engine, "dispose", lambda: None)
    p.native_inputs = []

    class Native:
        def __init__(self, paths, **kwargs):
            assert kwargs["recipe"] == "union-T2-M1" and kwargs["year"] == 2026

        def predict(self, frame):
            p.native_inputs.append(frame.copy())
            assert frame.jrdb179_workout_index.tolist() == [65, 70]
            assert frame.jrdb179_stable_days.tolist() == [20, 20]
            return np.array([0.61, 0.39])

    monkeypatch.setattr(P, "NativeEnsemble179", Native)
    monkeypatch.setattr(
        P,
        "_stored",
        lambda session, race_id, version: copy.deepcopy(
            session.staged.get(version, [])
        ),
    )
    monkeypatch.setattr(P.market_ev, "_races_with_results", lambda *args: set())

    def replace(
        session,
        prediction,
        *,
        model_version,
        logic_version,
        with_results,
        run_id,
        computed_at,
    ):
        assert model_version == C.VERSION
        assert not with_results
        assert "input=original-0900" in logic_version
        session.staged[model_version] = [
            SimpleNamespace(
                **P.market_ev._row_values(
                    row,
                    model_version=model_version,
                    pending=True,
                    run_id=run_id,
                    computed_at=computed_at,
                    logic_version=logic_version,
                )
            )
            for row in prediction.to_dict("records")
        ]

    monkeypatch.setattr(P.market_ev, "_replace_rows", replace)
    return p


def publish(p):
    return P.publish_for_computation(
        p.writer,
        p.features,
        p.baseline_pred,
        model_version=C.FALLBACK_VERSION,
        run_id=p.run_id,
        clock=p.clock,
    )


def assert_fallback(p, result, reason):
    assert result["status"] == "fallback"
    assert result["published_races"] == 0 and result["fallback_races"] == 1
    assert result["reasons"] == {reason: 1}
    assert not p.writer.committed.get(C.VERSION)
    assert vars(p.writer.committed[C.FALLBACK_VERSION][0]) == vars(
        p.original_baseline[0]
    )
    assert vars(p.writer.committed[C.FALLBACK_VERSION][1]) == vars(
        p.original_baseline[1]
    )


def test_true_cas_and_identity_seal_publish_new_rows_and_api_accepts_receipt(
    publishable,
):
    p = publishable
    result = publish(p)
    assert result["status"] == "adopted" and result["published_races"] == 1
    assert result["fallback_races"] == 0 and p.writer.commits == 1
    adopted = p.writer.committed[C.VERSION]
    baseline = p.writer.committed[C.FALLBACK_VERSION]
    assert [float(r.win_prob) for r in adopted] == [0.61, 0.39]
    assert [float(r.win_prob) for r in baseline] == [0.6, 0.4]
    assert [r.odds_used for r in adopted] == [r.odds_used for r in baseline]
    assert {str(r.run_id) for r in adopted} != {str(p.run_id)}
    assert C.validate_receipt(adopted, p.activation, baseline)
    receipt = json.loads(C.receipt_path(RID).read_text())
    assert receipt["baseline_binding"] == C.binding(baseline)
    assert receipt["binding"] == C.binding(adopted)
    assert receipt["field_keys"] == C.field_keys(adopted)
    assert receipt["input_seal_sha"]
    assert len(p.native_inputs) == 1


def test_missing_original_seal_leaves_v5_unchanged(publishable):
    p = publishable
    Path(p.sealed["input_manifest"]).unlink()
    assert_fallback(p, publish(p), "NO_ORIGINAL_0900_INPUT_SEAL")
    assert p.native_inputs == []


def test_non_current_day_leaves_v5_unchanged(publishable):
    p = publishable
    p.clock.now += dt.timedelta(days=1)
    assert_fallback(p, publish(p), "NOT_CURRENT_PRODUCTION_DAY")


def test_post_time_prediction_leaves_v5_unchanged(publishable):
    p = publishable
    p.clock.now = p.quote["post_time"]
    assert_fallback(p, publish(p), "PRODUCTION_PREDICTION_AFTER_POST")


def test_baseline_nonmarket_feature_change_leaves_v5_unchanged(publishable):
    p = publishable
    p.features.loc[0, "age"] += 1
    assert_fallback(p, publish(p), "BASELINE_NUMERIC_DIFFERS")
    assert p.native_inputs == []


def test_live_identity_change_leaves_v5_unchanged(publishable):
    p = publishable
    with Session(p.engine) as session:
        session.connection().exec_driver_sql("PRAGMA query_only=OFF")
        row = session.query(RaceHorse).filter_by(race_id=RID, horse_number=2).one()
        row.entry_status = "cancelled"
        session.commit()
    result = publish(p)
    assert result["status"] == "fallback" and not p.writer.committed.get(C.VERSION)
    assert result["reasons"]
    assert p.native_inputs == []


def test_proxy_price_leaves_v5_unchanged(publishable):
    p = publishable
    p.features["odds_observed_fallback"] = True
    assert_fallback(p, publish(p), "ORIGINAL_MARKET_QUOTE_REQUIRED")


def test_v5_run_replaced_since_computation_leaves_v5_unchanged(publishable):
    p = publishable
    p.run_id = uuid.uuid4()
    assert_fallback(p, publish(p), "V5_RUN_CHANGED")


def test_v5_price_change_leaves_v5_unchanged(publishable):
    p = publishable
    p.features.loc[0, "odds"] = 2.2
    p.features = P.market_ev.market_structure(p.features)
    assert_fallback(p, publish(p), "V5_PRICE_CHANGED")


def test_persistence_failure_rolls_back_only_new_version(publishable, monkeypatch):
    p = publishable

    def failed(session, *args, **kwargs):
        session.staged[C.VERSION] = ["uncommitted candidate"]
        raise ValueError("SYNTHETIC_PERSIST_FAILED")

    monkeypatch.setattr(P.market_ev, "_replace_rows", failed)
    assert_fallback(p, publish(p), "SYNTHETIC_PERSIST_FAILED")
    assert p.writer.rollbacks and p.writer.commits == 0


@pytest.mark.parametrize("case", ["base", "bridge", "witness"])
def test_tampered_sealed_source_cannot_be_published(publishable, case):
    p = publishable
    manifest = json.loads(Path(p.sealed["input_manifest"]).read_text())
    if case == "base":
        path = p.store.path(manifest["base_path"])
    elif case == "bridge":
        path = p.store.path(manifest["identity_bridges"][RID]["path"])
    else:
        path = Path(p.sealed["input_manifest"]).parent / "completion-witness.json"
    if case == "witness":
        witness = json.loads(path.read_text())
        witness["input_manifest_durable_at"] = "2026-11-21T00:00:01Z"
        path.write_text(json.dumps(witness))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    result = publish(p)
    assert result["status"] == "fallback" and not p.writer.committed.get(C.VERSION)
    assert p.native_inputs == []


def test_receipt_rejects_changed_candidate_or_baseline_lineage(publishable):
    p = publishable
    assert publish(p)["published_races"] == 1
    adopted = p.writer.committed[C.VERSION]
    baseline = p.writer.committed[C.FALLBACK_VERSION]
    assert C.validate_receipt(adopted, p.activation, baseline)
    modified = copy.deepcopy(baseline)
    modified[0].run_id = uuid.uuid4()
    assert not C.validate_receipt(adopted, p.activation, modified)
    copied = copy.deepcopy(baseline)
    for row in copied:
        row.model_version = C.VERSION
    assert not C.validate_receipt(copied, p.activation, baseline)


def test_receipt_publish_failure_cannot_expose_orphan_candidate_rows(
    publishable, monkeypatch
):
    p = publishable

    def failed(*args):
        raise OSError("synthetic receipt failure")

    monkeypatch.setattr(P.independent_heads, "atomic_write", failed)
    result = publish(p)
    assert result["status"] == "fallback" and p.writer.commits == 1
    assert p.writer.committed[C.VERSION]
    assert not C.validate_receipt(
        p.writer.committed[C.VERSION],
        p.activation,
        p.writer.committed[C.FALLBACK_VERSION],
    )
