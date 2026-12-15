"""Synthetic187 promotion profiles and fake boosters; no fitting/provider/database calls."""

import copy
import json
from pathlib import Path

import pytest

from scripts.jrdb_production187 import model as M


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        value
        if isinstance(value, bytes)
        else json.dumps(value, sort_keys=True).encode()
    )
    path.write_bytes(raw)
    return M.R186.file_sha(path)


def seal(value, key):
    clean = {k: v for k, v in value.items() if k != key}
    return {**clean, key: M.R186.identity_sha(clean)}


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    parent_root = tmp_path / "artifacts/jrdb-feature-probe185/training"
    data = tmp_path / "data.parquet"
    put(data, b"synthetic dataset; never fitted")
    parent = {
        "registration_sha": "5" * 64,
        "artifact_root": str(parent_root),
        "dataset": {
            "P128": {
                "path": str(data),
                "file_sha": M.R186.file_sha(data),
                "numeric": list(M.R185.P_NUM),
                "categorical": [],
            }
        },
    }
    _, numeric, categorical = M.R185.input_schema(parent, "P128")
    done_by_seed = {}
    for seed in range(1, 16):
        job = {"arm": "P128", "year": 2026, "seed": seed}
        output = f"attempts/{seed:06d}/fit"
        folder = parent_root / output
        model_sha = put(
            folder / "model.txt",
            json.dumps({"features": numeric + categorical, "seed": seed}).encode(),
        )
        put(folder / "predictions.parquet", b"synthetic predictions")
        manifest = {
            "schema_version": "jrdb-feature-probe185-model-v1",
            "production_activation_allowed": False,
            "legacy_mapping_dependency": False,
            "job": job,
            "arm": "P128",
            "year": 2026,
            "seed": seed,
            "registration_sha": parent["registration_sha"],
            "source_contract_sha": M.CONTRACT_SHA,
            "source_contract_version": M.VERSION,
            "features": numeric + categorical,
            "numeric": numeric,
            "categorical": categorical,
            "training_cutoff": "2025-12-31",
            "train_from": "2007-01-01",
            "rounds": 300,
            "actual_iterations": 300,
            "params": {**M.R185.FIXED_PARAMS, "seed": seed},
            "runtime": M.R185.runtime(),
            "training_weights": {"definition": "uniform", "applied_to_dataset": False},
            "training_rows": 50000,
            "target_rows": 2,
            "native_roundtrip_max_abs_diff": 0.0,
            "cat_maps": {c: {"known": 0} for c in categorical},
            "observed_categories": {c: {"known": "known"} for c in categorical},
            "model_sha": model_sha,
        }
        manifest = seal(manifest, "manifest_sha")
        put(folder / "manifest.json", manifest)
        put(folder / "feature_spec.json", {"features": numeric + categorical})
        done = {"output": output, "receipt_sha": f"{seed:064x}", "job": job}
        path = parent_root / f"completed/P128/year=2026/seed={seed}.json"
        put(path, done)
        done_by_seed[seed] = done
    monkeypatch.setattr(
        M.R185, "completed_job", lambda reg, job, replay: done_by_seed.get(job["seed"])
    )
    docs = M.model_documents(parent)
    paths = M.canonical_paths()
    for name, path in paths.items():
        put(path, {"synthetic": name})
    old182 = tmp_path / "old182.json"
    put(old182, {"baseline": {"registration_sha": "a" * 64}})
    reg = {
        "registration_sha": "6" * 64,
        "baseline": {"registration_path": str(old182), "registration_sha": "2" * 64},
    }
    overall = {
        "status": "RETROSPECTIVE_NONINFERIOR",
        "noninferiority_pass": True,
        "improvement_supported": False,
    }
    reports = {"overall": overall}
    monkeypatch.setattr(
        M, "research_documents", lambda root=None: (reg, parent, paths, reports)
    )
    old112 = {
        "model_shas": [f"112-{s}" for s in range(15)],
        "registration_sha": "2" * 64,
        "baseline_registration_sha": "a" * 64,
    }
    monkeypatch.setattr(M.P183, "validate_promotion", lambda descriptor: old112)
    monkeypatch.setattr(M.R185, "validate_registration", lambda path: parent)
    promotion = {
        "schema_version": "jrdb-b50-promotion187-v1",
        "status": "PROMOTED",
        "model_version": M.MODEL_VERSION,
        "user_authorization": M.AUTHORIZATION,
        "weights": M.WEIGHTS,
        "source_contract_sha": M.CONTRACT_SHA,
        "source_contract_version": M.VERSION,
        "automatic_adoption": False,
        "research_improvement_supported": False,
        "noninferiority_pass": True,
        "research_artifacts_modified": False,
        "effective_from": "2026-11-17",
        "effective_through": "2026-12-31",
        "probability_renormalization": False,
        "calibration_fit": False,
        "new_fits": 0,
        "p16_unavailable_fallback": "win112",
        "registration_sha": reg["registration_sha"],
        "parent128_registration_sha": parent["registration_sha"],
        "baseline_registration_sha": "a" * 64,
        "overall_conclusion": overall,
        "parent112_adoption": {
            "promotion_path": str(tmp_path / "oldpromotion.json"),
            "promotion_file_sha": "1" * 64,
        },
        "parent112_model_shas": old112["model_shas"],
        "receipt_file_shas": {str(s): d[3] for s, d in enumerate(docs, start=1)},
        "model_manifest_shas": [d[0]["manifest_sha"] for d in docs],
        "model_shas": [d[0]["model_sha"] for d in docs],
        "feature_numeric": numeric,
        "feature_categorical": categorical,
        **{
            key: val
            for name, path in paths.items()
            for key, val in (
                (name + "_path", str(path)),
                (name + "_file_sha", M.R186.file_sha(path)),
            )
        },
    }
    path = tmp_path / "artifacts/source-adoption187/test/promotion.json"

    def persist(value=promotion):
        doc = seal(value, "promotion_sha")
        put(path, doc)
        return {
            "promotion_path": str(path),
            "promotion_file_sha": M.R186.file_sha(path),
        }

    return {
        "parent": parent,
        "promotion": promotion,
        "persist": persist,
        "path": path,
        "docs": docs,
        "numeric": numeric,
        "categorical": categorical,
        "done": done_by_seed,
    }


class Booster:
    def __init__(self, raw):
        self.spec = json.loads(raw)

    def feature_name(self):
        return self.spec["features"]

    def num_feature(self):
        return len(self.feature_name())

    def current_iteration(self):
        return 300


def test_explicit_promotion_loads_fifteen_immutable128_models(evidence):
    descriptor = evidence["persist"]()
    promoted = M.validate_promotion(descriptor)
    models = M.load_head(descriptor, booster_factory=Booster)
    assert promoted["weights"] == {"win112": 0.5, "win128": 0.5}
    assert len(models) == 15 and all(s.booster.num_feature() == 128 for s in models)
    assert all(s.manifest["production_activation_allowed"] is False for s in models)


@pytest.mark.parametrize(
    "mutation",
    [
        "weights",
        "authorization",
        "automatic",
        "superiority",
        "date",
        "baseline",
        "parent",
        "schema",
        "normalize",
        "calibrate",
        "fallback",
    ],
)
def test_promotion_cannot_change_the_adoption_or_original_evidence(evidence, mutation):
    p = copy.deepcopy(evidence["promotion"])
    if mutation == "weights":
        p["weights"] = {"win112": 0.75, "win128": 0.25}
    elif mutation == "authorization":
        p["user_authorization"] = "AUTOMATIC"
    elif mutation == "automatic":
        p["automatic_adoption"] = True
    elif mutation == "superiority":
        p["research_improvement_supported"] = True
    elif mutation == "date":
        p["effective_from"] = "2027-01-01"
    elif mutation == "baseline":
        p["baseline_registration_sha"] = "b" * 64
    elif mutation == "parent":
        p["parent112_model_shas"] = ["other"] * 15
    elif mutation == "schema":
        p["feature_numeric"] = p["feature_numeric"][:-1]
    elif mutation == "normalize":
        p["probability_renormalization"] = True
    elif mutation == "calibrate":
        p["calibration_fit"] = True
    else:
        p["p16_unavailable_fallback"] = "win77"
    with pytest.raises(M.NativeUnavailable):
        M.validate_promotion(evidence["persist"](p))


def test_changed_bytes_are_rejected_before_any_booster(evidence):
    descriptor = evidence["persist"]()
    evidence["path"].write_bytes(b"{}")
    with pytest.raises(M.NativeUnavailable, match="PINNED_FILE_CHANGED"):
        M.load_head(
            descriptor, booster_factory=lambda raw: pytest.fail("must not construct")
        )


@pytest.mark.parametrize(
    "mutation", ["research_flag", "cutoff", "weight", "rounds", "categories", "schema"]
)
def test_original_manifest_profile_remains_strict(evidence, mutation):
    root = Path(evidence["parent"]["artifact_root"])
    path = root / evidence["done"][1]["output"] / "manifest.json"
    m = json.loads(path.read_bytes())
    if mutation == "research_flag":
        m["production_activation_allowed"] = True
    elif mutation == "cutoff":
        m["training_cutoff"] = "2026-01-01"
    elif mutation == "weight":
        m["training_weights"]["applied_to_dataset"] = True
    elif mutation == "rounds":
        m["rounds"] = 301
    elif mutation == "categories":
        m["cat_maps"] = {}
    else:
        m["features"] = m["features"][:-1]
    put(path, seal(m, "manifest_sha"))
    with pytest.raises(M.NativeUnavailable):
        M.model_documents(evidence["parent"])


def test_model_bytes_are_rehashed_after_the_completed_closure(evidence):
    root = Path(evidence["parent"]["artifact_root"])
    path = root / evidence["done"][1]["output"] / "model.txt"
    path.write_bytes(b"changed")
    with pytest.raises(M.NativeUnavailable, match="MODEL_BYTES_CHANGED"):
        M.model_documents(evidence["parent"])


def test_incomplete_parent_set_is_not_filled_with_other_models(evidence):
    del evidence["done"][15]
    with pytest.raises(M.NativeUnavailable, match="COMPLETED_SEED_REQUIRED"):
        M.model_documents(evidence["parent"])


def test_wrong_booster_feature_shape_is_not_accepted(evidence):
    class Wrong(Booster):
        def num_feature(self):
            return 112

    with pytest.raises(M.NativeUnavailable, match="BOOSTER_PROFILE_CHANGED"):
        M.load_head(evidence["persist"](), booster_factory=Wrong)
