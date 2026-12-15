"""Synthetic promotions and fake boosters; no fitting, provider calls or database."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts/source-adoption183/staging/scripts/jrdb_production183/model.py"
)
if not MODULE_PATH.exists():
    MODULE_PATH = Path(__file__).resolve().parents[1] / "jrdb_production183/model.py"
SPEC = importlib.util.spec_from_file_location(
    "_jrdb_production183_model_test", MODULE_PATH
)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(json.dumps(data, sort_keys=True))
    return M.R.file_sha(path)


def seal(value, key):
    clean = {k: v for k, v in value.items() if k != key}
    return {**clean, key: M.R.identity_sha(clean)}


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    base = tmp_path / "artifacts/jrdb-feature-probe182"
    root = base / "training"
    data = tmp_path / "dataset.parquet"
    put(data, b"synthetic dataset bytes; never fitted")
    paths = M._canonical_paths()
    numeric, categorical = (
        list(M.R.BASELINE_NUM + M.R.T_NUM),
        list(M.R.BASELINE_CAT + M.R.T_CAT),
    )
    pins = {}
    for i in range(31):
        path = tmp_path / f"frozen/source{i}.py"
        pins[str(path)] = put(path, b"# synthetic frozen source\n")
    oldroot = tmp_path / "reference"
    oldreg = seal({"artifact_root": str(oldroot)}, "registration_sha")
    oldpath = oldroot / "registration.json"
    oldsha = put(oldpath, oldreg)
    baseline = {
        "registration_path": str(oldpath),
        "registration_file_sha": oldsha,
        "registration_sha": oldreg["registration_sha"],
        "receipts": {},
    }
    audit = []
    for year in range(2019, 2027):
        for seed in range(1, (15 if year == 2026 else 3) + 1):
            key = f"win100/year={year}/seed={seed}"
            digest = put(oldroot / f"completed/{key}.json", {"synthetic": key})
            baseline["receipts"][key] = digest
            audit.append(
                {
                    "reference": True,
                    "job": {"head": "win100", "year": year, "seed": seed},
                    "native_max_abs_diff": 0.0,
                    "receipt_file_sha": digest,
                }
            )
    for seed in range(1, 16):
        key = f"win77/year=2026/seed={seed}"
        digest = put(oldroot / f"completed/{key}.json", {"synthetic": key})
        baseline["receipts"][key] = digest
        audit.append(
            {
                "reference": True,
                "job": {"head": "win77", "year": 2026, "seed": seed},
                "native_max_abs_diff": 0.0,
                "receipt_file_sha": digest,
            }
        )
    reg = seal(
        {
            "artifact_root": str(root),
            "automatic_adoption": False,
            "source_contract_sha": M.CONTRACT_SHA,
            "source_contract_version": M.VERSION,
            "code_hashes": pins,
            "runtime": M.R.runtime(),
            "evaluation_gate": M.E.GATE,
            "baseline": baseline,
            "params": M.R.FIXED_PARAMS,
            "rounds": 300,
            "dataset": {
                "C112": {
                    "path": str(data),
                    "file_sha": M.R.file_sha(data),
                    "numeric": list(M.R.T_NUM),
                    "categorical": list(M.R.T_CAT),
                }
            },
        },
        "registration_sha",
    )
    monkeypatch.setattr(M, "EXPECTED_REGISTRATION_SHA", reg["registration_sha"])
    monkeypatch.setattr(M, "_research_registration", lambda _: reg)
    put(paths["registration_path"], reg)
    store = M.R.ArtifactStore(root)
    manifests, model_shas, receipt_file_shas = [], [], {}
    for job in M.R.stage_jobs(reg, "historical"):
        digest = put(root / f"completed/{M.R.job_id(job)}.json", {"synthetic": job})
        audit.append(
            {
                "reference": False,
                "job": job,
                "native_max_abs_diff": 0.0,
                "receipt_file_sha": digest,
            }
        )
    for seed in range(1, 16):
        job = {"arm": "C112", "year": 2026, "seed": seed}
        directory = root / f"attempts/{seed:06d}"
        output = directory / "fit"
        put(output / "model.txt", json.dumps(numeric + categorical).encode())
        put(
            output / "predictions.parquet",
            b"synthetic predictions; not replayed by a fake booster",
        )
        manifest = {
            "schema_version": "jrdb-feature-probe182-model-v1",
            "job": job,
            "arm": "C112",
            "year": 2026,
            "seed": seed,
            "registration_sha": reg["registration_sha"],
            "fit_identity": M.R._fit_identity(reg, job),
            "source_contract_sha": M.CONTRACT_SHA,
            "source_contract_version": M.VERSION,
            "production_activation_allowed": False,
            "legacy_mapping_dependency": False,
            "runtime": M.R.runtime(),
            "params": {**M.R.FIXED_PARAMS, "seed": seed},
            "rounds": 300,
            "actual_iterations": 300,
            "training_cutoff": "2025-12-31",
            "train_from": "2007-01-01",
            "training_rows": 50000,
            "target_rows": 2,
            "rows_file_sha": M.R.file_sha(data),
            "numeric": numeric,
            "categorical": categorical,
            "features": numeric + categorical,
            "cat_maps": {c: {"known": 0} for c in categorical},
            "observed_categories": {c: {"known": "known"} for c in categorical},
            "native_roundtrip_max_abs_diff": 0.0,
            "model_sha": M.R.file_sha(output / "model.txt"),
            "prediction_file_sha": M.R.file_sha(output / "predictions.parquet"),
        }
        spec_keys = (
            "features",
            "numeric",
            "categorical",
            "cat_maps",
            "observed_categories",
            "job",
            "train_from",
            "training_cutoff",
            "source_contract_sha",
            "registration_sha",
        )
        manifest["feature_spec_sha"] = put(
            output / "feature_spec.json", {k: manifest[k] for k in spec_keys}
        )
        manifest = seal(manifest, "manifest_sha")
        put(output / "manifest.json", manifest)
        start = seal(
            {
                "status": "STARTED",
                "job": job,
                "stage": "final",
                "registration_sha": reg["registration_sha"],
            },
            "start_sha",
        )
        start_sha = put(directory / "start.json", start)
        result_sha = put(
            directory / "result.json",
            seal(
                {
                    "status": "FIT_COMPLETED",
                    "job": job,
                    "registration_sha": reg["registration_sha"],
                    "manifest_sha": manifest["manifest_sha"],
                    "peak_rss_bytes": 1000000,
                },
                "result_sha",
            ),
        )
        end_sha = put(
            directory / "end.json",
            seal(
                {
                    "status": "COMPLETED",
                    "job": job,
                    "registration_sha": reg["registration_sha"],
                    "elapsed_seconds": 1.0,
                    "peak_rss_bytes": 1000000,
                    "start_file_sha": start_sha,
                },
                "end_sha",
            ),
        )
        done = seal(
            {
                "status": "COMPLETED",
                "job": job,
                "registration_sha": reg["registration_sha"],
                "output": str(output.relative_to(root)),
                "start_file_sha": start_sha,
                "end_file_sha": end_sha,
                "worker_result_file_sha": result_sha,
                "files": {
                    str((output / n).relative_to(root)): M.R.file_sha(output / n)
                    for n in M.R.FIT_FILES
                },
            },
            "receipt_sha",
        )
        digest = put(root / f"completed/{M.R.job_id(job)}.json", done)
        receipt_file_shas[str(seed)] = digest
        audit.append(
            {
                "reference": False,
                "job": job,
                "native_max_abs_diff": 0.0,
                "receipt_file_sha": digest,
            }
        )
        manifests.append(manifest["manifest_sha"])
        model_shas.append(manifest["model_sha"])

    def row():
        return {
            "confidence": 0.99,
            "bootstrap_replicates": 20000,
            "bootstrap_seed": 20261116,
            "bootstrap_unit": "paired_race_day",
            "coverage": 1.0,
            "sufficient_population": True,
            "raw_quality_pass": True,
            "noninferiority_pass": True,
            "improvement_supported": False,
            "delta_nll": -0.001,
            "ci_high": 0.001,
            "diagnostic_95": {"noninferiority_pass": True},
        }

    historical = {
        "stage": "historical",
        "registration_sha": reg["registration_sha"],
        "gate": M.E.GATE,
        "arms": {
            "C112": {
                "by_year": {str(y): row() for y in range(2019, 2026)},
                "pooled_2021_2025": row(),
            }
        },
    }
    historical = seal(historical, "report_sha")
    histsha = put(paths["historical_report_path"], historical)
    final = {
        "stage": "final",
        "registration_sha": reg["registration_sha"],
        "gate": M.E.GATE,
        "arms": {"C112": {"by_year": {"2026": row()}, "pooled": row()}},
        "historical_report_sha": historical["report_sha"],
        "historical_report_file_sha": histsha,
    }
    overall = M.E.overall_conclusion(historical, final)
    final["overall_conclusion"] = overall
    final = seal(final, "report_sha")
    put(paths["final_report_path"], final)
    reports = {"historical": historical, "final": final}
    monkeypatch.setattr(M, "_verified_report", lambda _reg, stage: reports[stage])
    budget = {
        "actual_starts": 36,
        "charged_starts": 42,
        "failed_starts": 0,
        "charged_worker_seconds": 1500.0,
    }
    complete = seal(
        {
            "registration_sha": reg["registration_sha"],
            "status": "RESEARCH_CYCLE_COMPLETE",
            "overall_conclusion": overall,
            "budget": budget,
            "phases": {
                stage: {"report_sha": report["report_sha"]}
                for stage, report in reports.items()
            },
        },
        "complete_sha",
    )
    complete_sha = put(root / "cycle-complete.json", complete)
    oracle_sha = put(
        base / "reviews/independent-oracle.py", b"# synthetic independent oracle\n"
    )
    terminal = seal(
        {
            "status": "PASS",
            "registration_sha": reg["registration_sha"],
            "overall_conclusion": overall,
            "new_model_count": 36,
            "reference_model_count": 51,
            "new_fits": 0,
            "source_edits": 0,
            "maximum_native_abs_diff": 0.0,
            "budget": budget,
            "oracle_source_sha": oracle_sha,
            "model_replay_audit": audit,
            "cycle_complete_file_sha": complete_sha,
        },
        "review_sha",
    )
    put(paths["terminal_path"], terminal)
    promotion = {
        "status": "PROMOTED",
        "model_version": M.MODEL_VERSION,
        "user_authorization": M.AUTHORIZATION,
        "automatic_adoption": False,
        "research_improvement_supported": False,
        "effective_from": "2026-11-16",
        "source_contract_sha": M.CONTRACT_SHA,
        "source_contract_version": M.VERSION,
        "registration_sha": reg["registration_sha"],
        "feature_numeric": numeric,
        "feature_categorical": categorical,
        "receipt_file_shas": receipt_file_shas,
        "model_manifest_shas": manifests,
        "model_shas": model_shas,
    }
    for key, path in paths.items():
        promotion[key] = str(path)
        promotion[key.removesuffix("_path") + "_file_sha"] = M.R.file_sha(path)
    promotion = seal(promotion, "promotion_sha")
    promotion_path = tmp_path / "artifacts/source-adoption183/promotion.json"
    descriptor = {
        "promotion_path": str(promotion_path),
        "promotion_file_sha": put(promotion_path, promotion),
    }
    return SimpleNamespace(
        promotion=promotion,
        descriptor=descriptor,
        root=root,
        paths=paths,
        reg=reg,
        reports=reports,
        terminal=terminal,
        store=store,
    )


def fake_booster(raw):
    features = json.loads(raw)
    return SimpleNamespace(
        feature_name=lambda: features,
        num_feature=lambda: len(features),
        current_iteration=lambda: 300,
    )


def test_explicit_promotion_loads_exact15_original_manifests_without_fitting(evidence):
    before = {str(p): M.R.file_sha(p) for p in evidence.root.rglob("*") if p.is_file()}
    assert M.validate_promotion(evidence.descriptor) == evidence.promotion
    seeds = M.load_head(evidence.descriptor, booster_factory=fake_booster)
    assert len(seeds) == 15 and all(isinstance(seed, M.NativeSeed) for seed in seeds)
    assert [s.manifest["seed"] for s in seeds] == list(range(1, 16))
    assert all(s.manifest["production_activation_allowed"] is False for s in seeds)
    assert [s.manifest["manifest_sha"] for s in seeds] == evidence.promotion[
        "model_manifest_shas"
    ]
    assert all(M.R.file_sha(p) == digest for p, digest in before.items())


@pytest.mark.parametrize(
    "change", ["model", "start", "prediction", "receipt", "feature_spec"]
)
def test_each_model_artifact_and_attempt_closure_is_required(evidence, change):
    if change == "receipt":
        path = evidence.root / "completed/C112/year=2026/seed=15.json"
    elif change == "start":
        path = evidence.root / "attempts/000015/start.json"
    else:
        name = {
            "model": "model.txt",
            "prediction": "predictions.parquet",
            "feature_spec": "feature_spec.json",
        }[change]
        path = evidence.root / "attempts/000015/fit" / name
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(M.NativeUnavailable):
        M.load_head(evidence.descriptor, booster_factory=fake_booster)


@pytest.mark.parametrize("change", ["count", "feature_order", "iterations"])
def test_native_booster_profile_cannot_differ(evidence, change):
    def bad(raw):
        result = fake_booster(raw)
        if change == "count":
            result.num_feature = lambda: 100
        elif change == "feature_order":
            result.feature_name = lambda: list(reversed(json.loads(raw)))
        else:
            result.current_iteration = lambda: 299
        return result

    with pytest.raises(
        M.NativeUnavailable, match="JRDB112_NATIVE_BOOSTER_PROFILE_CHANGED"
    ):
        M.load_head(evidence.descriptor, booster_factory=bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("user_authorization", "AUTOMATIC"),
        ("automatic_adoption", True),
        ("research_improvement_supported", True),
        ("effective_from", "2025-01-01"),
        ("registration_path", "/tmp/remapped-registration.json"),
        ("feature_numeric", []),
        ("model_manifest_shas", []),
        ("receipt_file_shas", {}),
    ],
)
def test_resealed_promotion_cannot_remove_explicit_contract(evidence, field, value):
    candidate = seal({**evidence.promotion, field: value}, "promotion_sha")
    descriptor = {
        **evidence.descriptor,
        "promotion_file_sha": put(
            Path(evidence.descriptor["promotion_path"]), candidate
        ),
    }
    with pytest.raises(M.NativeUnavailable):
        M.validate_promotion(descriptor)


def test_promotion_bytes_and_self_seal_are_independent(evidence):
    path = Path(evidence.descriptor["promotion_path"])
    path.write_text(path.read_text() + " ")
    with pytest.raises(M.NativeUnavailable, match="JRDB112_PINNED_FILE_CHANGED"):
        M.validate_promotion(evidence.descriptor)
    value = {**evidence.promotion, "effective_from": "2026-11-17"}
    descriptor = {**evidence.descriptor, "promotion_file_sha": put(path, value)}
    with pytest.raises(M.NativeUnavailable, match="JRDB112_SEMANTIC_SEAL_CHANGED"):
        M.validate_promotion(descriptor)


@pytest.mark.parametrize("kind", ["source", "dataset", "terminal"])
def test_research_evidence_physical_pins_are_required(evidence, kind):
    path = (
        next(iter(evidence.reg["code_hashes"]))
        if kind == "source"
        else (
            evidence.reg["dataset"]["C112"]["path"]
            if kind == "dataset"
            else evidence.paths["terminal_path"]
        )
    )
    Path(path).write_bytes(Path(path).read_bytes() + b"changed")
    with pytest.raises(M.NativeUnavailable):
        M.validate_promotion(evidence.descriptor)


def test_noninferiority_alone_cannot_override_worsening_point(evidence):
    reports = copy.deepcopy(evidence.reports)
    reports["historical"]["arms"]["C112"]["pooled_2021_2025"]["delta_nll"] = 0.0001
    reports["historical"] = seal(reports["historical"], "report_sha")
    put(evidence.paths["historical_report_path"], reports["historical"])
    # Alter the bound comparison and pin while keeping a valid self-seal.
    evidence.reports.update(reports)
    final = evidence.reports["final"]
    final["historical_report_sha"] = reports["historical"]["report_sha"]
    final["historical_report_file_sha"] = M.R.file_sha(
        evidence.paths["historical_report_path"]
    )
    evidence.reports["final"] = seal(final, "report_sha")
    put(evidence.paths["final_report_path"], evidence.reports["final"])
    promotion = dict(evidence.promotion)
    for key in ("historical_report_path", "final_report_path"):
        promotion[key.removesuffix("_path") + "_file_sha"] = M.R.file_sha(
            evidence.paths[key]
        )
    promotion = seal(promotion, "promotion_sha")
    path = Path(evidence.descriptor["promotion_path"])
    descriptor = {**evidence.descriptor, "promotion_file_sha": put(path, promotion)}
    with pytest.raises(
        M.NativeUnavailable,
        match="JRDB112_NEGATIVE_POINT_AND_99_NONINFERIORITY_REQUIRED",
    ):
        M.validate_promotion(descriptor)
