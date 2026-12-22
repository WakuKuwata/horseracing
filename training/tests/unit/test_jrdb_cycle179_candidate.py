"""Candidate pinning tests use invented files and never load a real model."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pytest
from horseracing_live.jrdb_feature_shadow179 import register_horizon

from horseracing_training.jrdb_feature_cycle179 import cli
from horseracing_training.jrdb_feature_cycle179.records import (
    ContractError,
    canonical_json,
    sha256_bytes,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

NOW = dt.datetime(2026, 11, 11, 0, tzinfo=dt.UTC)
DAYS = [str(dt.date(2026, 11, 14) + dt.timedelta(days=day)) for day in range(12)]


def write_candidate(tmp_path):
    model = tmp_path / "model.txt"
    model.write_text("invented model bytes")
    candidate = register_horizon(
        {
            "candidate_id": "synthetic",
            "model_hashes": {str(model): sha256_bytes(model.read_bytes())},
        },
        DAYS,
        registered_at=NOW,
    )
    path = tmp_path / "candidate.json"
    path.write_bytes(canonical_json(candidate))
    return path, model


def test_candidate_identity_pins_horizon_and_every_model_reference(tmp_path):
    path, model = write_candidate(tmp_path)
    loaded = cli._load_candidate(path)
    assert loaded["horizon_dates"] == DAYS
    changed = json.loads(path.read_text())
    changed["horizon_dates"][-1] = "2026-12-31"
    path.write_text(json.dumps(changed))
    with pytest.raises(ContractError, match="candidate identity"):
        cli._load_candidate(path)
    path, model = write_candidate(tmp_path)
    changed = json.loads(path.read_text())
    changed["model_hashes"][str(model)] = "0" * 64
    path.write_text(json.dumps(changed))
    with pytest.raises(ContractError, match="candidate identity"):
        cli._load_candidate(path)


def test_registered_horizon_cannot_be_replaced_extended_or_shrunk(tmp_path):
    path, _ = write_candidate(tmp_path)
    frozen = cli._load_candidate(path)
    with pytest.raises(ContractError, match="horizon"):
        register_horizon(frozen, [*DAYS[:-1], "2026-12-31"], registered_at=NOW)
    for dates in (DAYS[:-1], [*DAYS, "2026-12-31"], [DAYS[0], *DAYS[:-1]]):
        with pytest.raises(ContractError):
            register_horizon({}, dates, registered_at=NOW)


def test_shadow_registration_requires_explicit_compatibility_audit_before_loading_models(
    tmp_path, monkeypatch
):
    store = ArtifactStore(tmp_path / "artifacts")
    definition = tmp_path / "definition.json"
    definition.write_text(
        json.dumps(
            {
                "horizon_dates": DAYS,
                "v5_dir": str(tmp_path),
                "morning_base_rows": "not-read",
                "observations_path": "not-read",
            }
        )
    )
    monkeypatch.setattr(cli, "_registered_data", lambda *_: ({}, {}, None, None))
    args = SimpleNamespace(definition=definition)
    with pytest.raises(ContractError, match="compatibility audit"):
        cli._register_shadow(args, store, tmp_path, lambda: NOW)


def test_frozen_model_bytes_cannot_change_even_if_candidate_json_is_intact(tmp_path):
    path, model = write_candidate(tmp_path)
    candidate = cli._load_candidate(path)
    cli._validate_candidate_models(candidate)
    model.write_text("replacement invented model")
    with pytest.raises(ContractError):
        cli._validate_candidate_models(candidate)
    model.unlink()
    with pytest.raises(ContractError):
        cli._validate_candidate_models(candidate)
    # Historical settlement/handoff still validates the pinned identity without
    # requiring model files to be present after their predictions were saved.
    assert cli._load_candidate(path)["candidate_id"] == "synthetic"


def compatibility_fixture(tmp_path):
    from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES

    source_dir = tmp_path / "training/src/horseracing_training"
    source_dir.mkdir(parents=True)
    market = source_dir / "market_ev.py"
    market.write_text("invented production baseline builder")
    research = source_dir / "jrdb_feature_cycle179/datasets.py"
    research.parent.mkdir()
    research.write_text("invented research baseline builder")
    evidence = {
        "input_sha": "a" * 64,
        "production_rows_sha": "b" * 64,
        "research_rows_sha": "b" * 64,
        "rows": 100,
        "category_equal": True,
        "missing_mask_equal": True,
        "numeric_max_abs_diff": 0.0,
    }
    evidence_path = tmp_path / "parity.json"
    evidence_path.write_bytes(canonical_json(evidence))
    audit = {
        "verified": True,
        "baseline_feature_contract_sha": "c" * 64,
        "market_ev_source_sha": sha256_bytes(market.read_bytes()),
        "dataset_source_sha": sha256_bytes(research.read_bytes()),
        "columns": list(BASELINE_FEATURES),
        "input_stage": "174_morning_77_before_market_replacement",
        "missing_rule": "unknown_is_na",
        "same_input_parity_evidence_path": str(evidence_path),
        "same_input_parity_evidence_sha": sha256_bytes(evidence_path.read_bytes()),
    }
    audit_path = tmp_path / "compatibility.json"
    audit_path.write_bytes(canonical_json(audit))
    candidate = {
        "baseline_feature_contract_sha": "c" * 64,
        "compatibility_audit": str(audit_path),
        "compatibility_audit_sha": sha256_bytes(audit_path.read_bytes()),
    }
    return candidate, audit, audit_path, evidence, evidence_path, market, research


def test_compatibility_contract_is_independent_of_model_self_claim(tmp_path):
    candidate, audit, audit_path, _, evidence_path, market, _ = compatibility_fixture(tmp_path)
    assert cli._compatibility_contract(candidate, tmp_path) == "c" * 64
    evidence_path.write_text("changed evidence bytes")
    with pytest.raises(ContractError):
        cli._compatibility_contract(candidate, tmp_path)
    # Recreate a valid evidence bundle, then change the actual production code.
    candidate, _, _, _, _, market, _ = compatibility_fixture(tmp_path / "second")
    market.write_text("different builder")
    with pytest.raises(ContractError):
        cli._compatibility_contract(candidate, tmp_path / "second")
    candidate, audit, audit_path, _, _, _, _ = compatibility_fixture(tmp_path / "third")
    audit["verified"] = False
    audit_path.write_bytes(canonical_json(audit))
    candidate["compatibility_audit_sha"] = sha256_bytes(audit_path.read_bytes())
    with pytest.raises(ContractError):
        cli._compatibility_contract(candidate, tmp_path / "third")


@pytest.mark.parametrize(
    "column,value",
    [
        ("category_equal", False),
        ("missing_mask_equal", False),
        ("rows", 0),
        ("research_rows_sha", "d" * 64),
        ("input_sha", "not-a-sha"),
        ("numeric_max_abs_diff", 1e-4),
        ("numeric_max_abs_diff", -1.0),
        ("numeric_max_abs_diff", False),
    ],
)
def test_compatibility_rejects_incomplete_or_failed_parity_even_with_fresh_audit_hash(
    tmp_path, column, value
):
    candidate, audit, audit_path, evidence, evidence_path, _, _ = compatibility_fixture(tmp_path)
    evidence[column] = value
    evidence_path.write_bytes(canonical_json(evidence))
    audit["same_input_parity_evidence_sha"] = sha256_bytes(evidence_path.read_bytes())
    audit_path.write_bytes(canonical_json(audit))
    candidate["compatibility_audit_sha"] = sha256_bytes(audit_path.read_bytes())
    with pytest.raises(ContractError):
        cli._compatibility_contract(candidate, tmp_path)


@pytest.mark.parametrize("model_contract_mismatch", [False, True])
def test_register_shadow_pins_exact_fifteen_seed_models_and_compatibility_evidence(
    tmp_path, monkeypatch, model_contract_mismatch
):
    from horseracing_training.jrdb_feature_cycle179 import model, runner

    candidate, _, _, _, _, _, _ = compatibility_fixture(tmp_path)
    store = ArtifactStore(tmp_path / "artifacts")
    reg = {
        "batch_id": "synthetic",
        "registration_sha": "d" * 64,
        "years": [2026],
        "ready_groups": ["T1"],
        "code_hashes": cli._code_hashes(tmp_path),
        "runtime": cli._runtime(),
    }
    dataset = {"baseline_feature_contract_sha": "c" * 64}
    monkeypatch.setattr(cli, "_registered_data", lambda *_: (reg, dataset, None, None))
    # Stage report integrity is exercised by its own tests. This fixture covers
    # candidate creation from an already-verified confirmation report.
    monkeypatch.setattr(
        cli,
        "_load_stage_report",
        lambda source_store, source_reg, stage: source_store.read_json(
            f"batches/{source_reg['batch_id']}/reports/{stage}.json"
        ),
        raising=False,
    )
    monkeypatch.setattr(cli, "_selected", lambda *_: ["T1"])
    monkeypatch.setattr(
        runner, "select_shadow", lambda *_args, **_kwargs: {"recipe": "T1", "kind": "single"}
    )
    jobs = [
        SimpleNamespace(recipe=recipe, year=2026, seed=seed)
        for recipe in ("B179", "T1")
        for seed in range(1, 16)
    ]
    monkeypatch.setattr(runner, "plan_jobs", lambda *_args, **_kwargs: jobs)

    def synthetic_job(_store, _reg, job):
        path = tmp_path / "models" / job.recipe / str(job.seed)
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.json").write_text(json.dumps({"seed": job.seed, "recipe": job.recipe}))
        (path / "model.txt").write_text(f"synthetic {job.recipe} seed {job.seed}")
        return None, path

    monkeypatch.setattr(cli, "_job_predictions", synthetic_job)
    monkeypatch.setattr(
        model,
        "load_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            manifest={
                "baseline_feature_contract_sha": ("e" if model_contract_mismatch else "c") * 64
            }
        ),
    )
    store.write_json(
        "batches/synthetic/reports/confirm.json", {"comparisons": {"T1": {"support": True}}}
    )
    v5 = tmp_path / "v5"
    v5.mkdir()
    (v5 / "ensemble_2026.json").write_text("invented manifest")
    (v5 / "model_2026.txt").write_text("invented V5 bytes")
    definition = {
        "horizon_dates": DAYS,
        "v5_dir": str(v5),
        "morning_base_rows": "not-read",
        "observations_path": "not-read",
        "compatibility_audit": candidate["compatibility_audit"],
    }
    path = tmp_path / "definition.json"
    path.write_text(json.dumps(definition))
    if model_contract_mismatch:
        with pytest.raises(ContractError, match="model baseline contract"):
            cli._register_shadow(
                SimpleNamespace(definition=path, out=None), store, tmp_path, lambda: NOW
            )
        assert not store.path("shadow/synthetic/candidate.json").exists()
        return
    registered = cli._register_shadow(
        SimpleNamespace(definition=path, out=None), store, tmp_path, lambda: NOW
    )
    assert len(registered["b179_model_dirs"]["2026"]) == 15
    assert len(registered["candidate_model_dirs"]["2026"]) == 15
    assert len(registered["model_hashes"]) == 62
    assert registered["compatibility_audit_sha"] == candidate["compatibility_audit_sha"]
    assert registered["formal_display_eligibility"] is False
    assert registered["runtime"] == reg["runtime"]
    assert registered["code_hashes"] == reg["code_hashes"]
    assert len(registered["builder_sha"]) == 64
    saved = cli._load_candidate(store.path("shadow/synthetic/candidate.json"))
    assert saved["candidate_sha"] == registered["candidate_sha"]
    canonical_bytes = store.path("shadow/synthetic/candidate.json").read_bytes()
    repeated = cli._register_shadow(
        SimpleNamespace(definition=path, out="shadow/alternate/candidate.json"),
        store,
        tmp_path,
        lambda: NOW + dt.timedelta(hours=1),
    )
    assert repeated == saved
    assert repeated["registered_at"] == saved["registered_at"]
    assert store.path("shadow/synthetic/candidate.json").read_bytes() == canonical_bytes
    assert not store.path("shadow/alternate/candidate.json").exists()
    definition["horizon_dates"] = [*DAYS[:-1], "2026-12-31"]
    path.write_text(json.dumps(definition))
    with pytest.raises(ContractError, match="horizon or inputs cannot be replaced"):
        cli._register_shadow(
            SimpleNamespace(definition=path, out="shadow/alternate/candidate.json"),
            store,
            tmp_path,
            lambda: NOW + dt.timedelta(hours=1),
        )
    assert store.path("shadow/synthetic/candidate.json").read_bytes() == canonical_bytes
    assert not store.path("shadow/alternate/candidate.json").exists()


def test_frozen_candidate_rejects_source_and_runtime_drift(tmp_path, monkeypatch):
    _, _, _, _, _, _, research = compatibility_fixture(tmp_path)
    runtime = {"python": "invented-version", "numpy": "invented-version"}
    monkeypatch.setattr(cli, "_runtime", lambda: dict(runtime))
    candidate = {"code_hashes": cli._code_hashes(tmp_path), "runtime": dict(runtime)}
    cli._validate_candidate_code(candidate, tmp_path)
    research.write_text("changed research feature definitions")
    with pytest.raises(ContractError, match="CANDIDATE_CODE_OR_RUNTIME_CHANGED"):
        cli._validate_candidate_code(candidate, tmp_path)
    candidate["code_hashes"] = cli._code_hashes(tmp_path)
    runtime["numpy"] = "changed-version"
    with pytest.raises(ContractError, match="CANDIDATE_CODE_OR_RUNTIME_CHANGED"):
        cli._validate_candidate_code(candidate, tmp_path)
