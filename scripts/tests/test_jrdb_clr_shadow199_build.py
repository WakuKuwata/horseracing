"""Generated model metadata only; no Booster, fit, network or business database."""

import json

import pytest
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb_clr_shadow199 import build as B


def write(path, value, seal=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if seal:
        value = {**value, seal: identity_sha(value)}
    path.write_text(json.dumps(value))
    return value


@pytest.fixture
def source(tmp_path):
    root = tmp_path.resolve()
    base = root / "artifacts/jrdb-clr-yearend198"
    inputs = {
        "training_cutoff": "2025-12-31",
        "training_rows": 857267,
        "rounds": 300,
        "features": [f"f{i}" for i in range(146)],
        "objective_profile": {"test": "conditional"},
        "runtime": {"test": "runtime"},
    }
    models, reused, fits, refs = [], [], [], {}
    for seed in range(1, 16):
        folder = base / f"fits/seed={seed}"
        folder.mkdir(parents=True)
        model = folder / "model.txt"
        model.write_text(f"generated_not_model_{seed}")
        manifest = folder / "manifest.json"
        value = {
            **inputs,
            "seed": seed,
            "actual_iterations": 300,
            "model_sha": B.sha(model),
            "params": {
                "seed": seed,
                "num_leaves": 31,
                "min_data_in_leaf": 2000,
                "lambda_l2": 50,
            },
        }
        write(manifest, value, "manifest_sha")
        models.append((manifest, model))
        if seed <= 3:
            reused.append(
                {
                    "seed": seed,
                    "manifest": B.descriptor(manifest),
                    "model": B.descriptor(model),
                }
            )
    regpath = base / "registration.json"
    write(regpath, {"inputs": inputs, "reused": reused})
    for seed, (manifest, model) in enumerate(models, 1):
        if seed >= 4:
            value = B.read(manifest)
            value.pop("manifest_sha")
            value["registration_file_sha"] = B.sha(regpath)
            write(manifest, value, "manifest_sha")
            fits.append(
                {
                    "seed": seed,
                    "manifest_file_sha": B.sha(manifest),
                    "model_sha": B.sha(model),
                }
            )
        refs[str(manifest)], refs[str(model)] = B.sha(manifest), B.sha(model)
    donepath = base / "training-complete.json"
    write(
        donepath,
        {"status": "COMPLETE", "registration_file_sha": B.sha(regpath), "fits": fits},
        "complete_sha",
    )
    write(
        base / "report.json",
        {
            "status": "SCORED",
            "training_registration_file_sha": B.sha(regpath),
            "training_complete_file_sha": B.sha(donepath),
            "total_compared_conditions": 15,
            "small_native_target_calls": 75,
            "automatic_adoption": False,
            "unseen_holdout": False,
            "physical_references": refs,
        },
        "report_sha",
    )
    promotions = {}
    for key in ("jrdb112_adoption", "jrdb_clr_adoption"):
        p = root / f"{key}.json"
        write(
            p,
            {
                "model_version": "mev-ens15-native191-clr-v1",
                "model_shas": [f"{key}{n}" for n in range(15)],
            },
            "promotion_sha",
        )
        promotions[key] = {"promotion_path": str(p), "promotion_file_sha": B.sha(p)}
    write(root / "config/source-exclusive-model180.json", promotions, "activation_sha")
    return root


def test_compile_and_load_generated_metadata(source):
    output = source / "config/jrdb-clr-shadow199.json"
    config = B.compile_config(root=source, output=output)
    assert B.load_config(output) == config
    assert len(config["models"]) == 15
    assert config["weights"] == {"win112": 0.5, "winCLR": 0.375, "yearend_small": 0.125}
    assert B.read(config["model_registration"]["path"])["native_model_loads"] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("effective_through", "2027-12-31"),
        ("event_offset_minutes", 15),
        ("rate_within_conditional_half", 0.5),
        ("automatic_adoption", True),
    ],
)
def test_resealed_config_scope_rejected(source, key, value):
    output = source / "config/jrdb-clr-shadow199.json"
    config = B.compile_config(root=source, output=output)
    config.pop("config_sha")
    config[key] = value
    write(output, config, "config_sha")
    with pytest.raises(ValueError, match="SHADOW_CONFIG_SCOPE_CHANGED"):
        B.load_config(output)


def test_model_bytes_change_is_not_compiled(source):
    (source / "artifacts/jrdb-clr-yearend198/fits/seed=2/model.txt").write_text(
        "changed"
    )
    with pytest.raises(ValueError, match="SHADOW_MODEL_CHANGED"):
        B.compile_config(root=source, output=source / "config/new.json")


def test_manifest_reseal_cannot_change_cutoff(source):
    p = source / "artifacts/jrdb-clr-yearend198/fits/seed=4/manifest.json"
    value = B.read(p)
    value.pop("manifest_sha")
    value["training_cutoff"] = "2026-06-30"
    write(p, value, "manifest_sha")
    with pytest.raises(ValueError, match="SHADOW_FILE_CHANGED"):
        B.compile_config(root=source, output=source / "config/new.json")
