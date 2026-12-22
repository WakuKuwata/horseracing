"""Forward native inference without training, network, or a database."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from horseracing_training import jrdb_native179 as N
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES
from horseracing_training.jrdb_feature_cycle179.registration import registration_identity


class Booster:
    def __init__(self, count):
        self.count = count

    def current_iteration(self):
        return 300

    def num_feature(self):
        return self.count

    def predict(self, values, *, num_threads):
        assert num_threads == 1
        return values[:, -1] / 100


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    identity = {"years": [2026], "purpose": "synthetic native inference only"}
    checksum = registration_identity(identity)
    identity["registration_sha"] = checksum
    identity["batch_id"] = checksum[:24]
    numeric = list(N.BASELINE_NUM)
    categorical = list(N.BASELINE_CAT)
    paths, files = [], {}
    for seed in N.SEEDS:
        path = tmp_path / f"seed-{seed:02}"
        path.mkdir()
        manifest = {
            "identity": identity,
            "recipe": "B179",
            "seed": seed,
            "year": 2026,
            "numeric": numeric,
            "categorical": categorical,
            "feature_order": numeric + categorical,
            "training_cutoff": "2025-12-31",
            "smoke": False,
            "actual_iterations": 300,
            "observed_categories": {column: {"token": "token"} for column in categorical},
            "cat_maps": {column: {"token": seed} for column in categorical},
        }
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "model.txt").write_text(f"synthetic booster {seed}")
        for name in ("manifest.json", "model.txt"):
            files[str(path / name)] = N._file_sha(path / name)
        paths.append(path)

    def load(path, *, year):
        manifest = json.loads((path / "manifest.json").read_text())
        assert year == 2026
        return SimpleNamespace(booster=Booster(len(manifest["feature_order"])), manifest=manifest)

    monkeypatch.setattr(N, "load_model", load)
    rows = pd.DataFrame({column: [1.0, 1.0] for column in BASELINE_FEATURES})
    for column in N.BASELINE_CAT:
        rows[column] = "token"
    rows["race_id"] = ["202605050501"] * 2
    rows["horse_id"] = ["2023100001", "nk:2023100002"]
    rows["horse_number"] = [1, 2]
    rows["field_size"] = 2
    rows["race_date"] = pd.Timestamp("2026-11-21")
    rows["year"] = 2026
    return SimpleNamespace(paths=paths, files=files, sha=checksum, rows=rows)


def create(fixture, **kwargs):
    options = {"year": 2026, "recipe": "B179", "training_registration_sha": fixture.sha}
    options.update(kwargs)
    return N.NativeEnsemble179(fixture.paths, **options)


def alter(fixture, name, value):
    file = fixture.paths[0] / "manifest.json"
    body = json.loads(file.read_text())
    body[name] = value
    file.write_text(json.dumps(body))


def test_forward_interval_uses_each_seeds_own_vocabulary(fixture):
    model = create(fixture, expected_files=fixture.files)
    np.testing.assert_allclose(model.predict(fixture.rows), [0.08, 0.08], atol=1e-8, rtol=0)


@pytest.mark.parametrize("day", ["2026-11-08", "2027-01-01", "2025-11-21"])
def test_default_scope_refuses_historical_or_other_year_rows(fixture, day):
    rows = fixture.rows.copy()
    rows["race_date"] = pd.Timestamp(day)
    with pytest.raises(ValueError, match="NATIVE_INPUT_OUTSIDE_REGISTERED_INTERVAL"):
        create(fixture).predict(rows)


def test_historical_parity_requires_explicit_scope(fixture):
    rows = fixture.rows.copy()
    rows["race_date"] = pd.Timestamp("2026-10-31")
    assert np.allclose(create(fixture, allow_historical=True).predict(rows), 0.08)


@pytest.mark.parametrize("case", ["partial", "duplicate", "year", "number", "no_size", "race_day"])
def test_invalid_or_incomplete_field_is_refused(fixture, case):
    rows = fixture.rows.copy()
    if case == "partial":
        rows = rows.iloc[:1].copy()
    elif case == "duplicate":
        rows.loc[1, "horse_id"] = rows.loc[0, "horse_id"]
    elif case == "year":
        rows["year"] = 2025
    elif case == "number":
        rows["horse_number"] = rows.horse_number.astype(float)
        rows.loc[1, "horse_number"] = 1.5
    elif case == "no_size":
        rows = rows.drop(columns="field_size")
    else:
        rows.loc[1, "race_date"] = pd.Timestamp("2026-11-22")
    with pytest.raises(ValueError, match="NATIVE_"):
        create(fixture).predict(rows)


@pytest.mark.parametrize("name", ["model.txt", "manifest.json"])
def test_loaded_bytes_cannot_be_changed_before_predict(fixture, name):
    model = create(fixture, expected_files=fixture.files)
    file = fixture.paths[0] / name
    file.write_text(file.read_text() + "\n")
    with pytest.raises(ValueError, match="NATIVE_MODEL_FILE_CHANGED"):
        model.predict(fixture.rows)


def test_initial_runtime_model_manifest_pin_is_required_when_supplied(fixture):
    alter(fixture, "training_cutoff", "2024-12-31")
    with pytest.raises(ValueError, match="NATIVE_PINNED_MODEL_FILE_CHANGED"):
        create(fixture, expected_files=fixture.files)


@pytest.mark.parametrize(
    "name,value,reason",
    [
        ("seed", 2, "NATIVE_EXACT_YEAR_RECIPE_OR_SEEDS_DIFFER"),
        ("recipe", "union-M1-T2", "NATIVE_EXACT_YEAR_RECIPE_OR_SEEDS_DIFFER"),
        ("training_cutoff", "2026-01-01", "NATIVE_FUTURE_TRAINING_CUTOFF"),
        ("numeric", [], "NATIVE_FEATURE_ORDER_DIFFERS"),
        ("smoke", True, "NATIVE_MODEL_PROFILE_DIFFERS"),
    ],
)
def test_changed_model_profile_is_refused(fixture, name, value, reason):
    alter(fixture, name, value)
    with pytest.raises(ValueError, match=reason):
        create(fixture)


def test_training_identity_cannot_be_claimed_by_a_modified_manifest(fixture):
    identity = copy.deepcopy(
        json.loads((fixture.paths[0] / "manifest.json").read_text())["identity"]
    )
    identity["purpose"] = "changed after training"
    alter(fixture, "identity", identity)
    with pytest.raises(ValueError, match="NATIVE_TRAINING_IDENTITY_DIFFERS"):
        create(fixture)


def test_missing_seed_or_future_year_is_refused(fixture):
    with pytest.raises(ValueError, match="NATIVE_EXACT_FIFTEEN_SEEDS_REQUIRED"):
        N.NativeEnsemble179(
            fixture.paths[:-1], year=2026, recipe="B179", training_registration_sha=fixture.sha
        )
    with pytest.raises(ValueError, match="NATIVE_FORWARD_YEAR_NOT_REGISTERED"):
        create(fixture, year=2027)


def test_invalid_native_probability_cannot_be_averaged(fixture, monkeypatch):
    model = create(fixture)
    monkeypatch.setattr(
        model.models[0].booster, "predict", lambda *a, **kw: np.array([np.nan, 0.1])
    )
    with pytest.raises(ValueError, match="NATIVE_INVALID_BINARY_PREDICTION"):
        model.predict(fixture.rows)


def test_model_path_symlink_is_refused(fixture, tmp_path):
    link = tmp_path / "alias"
    link.symlink_to(fixture.paths[0], target_is_directory=True)
    fixture.paths[0] = link
    with pytest.raises(ValueError, match="NATIVE_MODEL_SYMLINK_REFUSED"):
        create(fixture)


@pytest.mark.parametrize("recipe", ["B179", "union-T2-M1"])
def test_saved_native_models_keep_historical_parity_and_accept_future_synthetic_input(
    recipe, monkeypatch
):
    """Synthetic native smoke only: date shifting does not establish original/PIT inputs."""
    root = Path(__file__).resolve().parents[3]
    batch = root / "artifacts/jrdb-feature-cycle179/batches/36a14046f9f6045f65ab9278/fits"
    base = root / "artifacts/near_post/2026-10-31/features-c73472cafb06.parquet"
    if not (batch / f"completed/{recipe}/year=2026/seed=1.json").is_file() or not base.is_file():
        pytest.skip("local immutable research artifacts not installed")
    import lightgbm as lgb

    monkeypatch.setattr(lgb, "train", lambda *a, **kw: pytest.fail("new fits prohibited"))
    rows = pd.read_parquet(base)
    for group in N.RECIPES[recipe]:
        for column in N.GROUP_FEATURES[group]:
            rows[column] = np.nan
    paths, files = [], {}
    for seed in N.SEEDS:
        receipt = json.loads((batch / f"completed/{recipe}/year=2026/seed={seed}.json").read_text())
        path = batch / receipt["output"]
        paths.append(path)
        for name in ("manifest.json", "model.txt"):
            files[str(path.resolve() / name)] = N._file_sha(path / name)
    registration_sha = "36a14046f9f6045f65ab9278129811d946eb30804bb7128e09a95396f39ef31c"
    native = N.NativeEnsemble179(
        paths,
        year=2026,
        recipe=recipe,
        training_registration_sha=registration_sha,
        allow_historical=True,
        expected_files=files,
    )
    expected = np.mean(np.vstack([model.predict(rows) for model in native.models]), axis=0)
    assert np.array_equal(native.predict(rows), expected)
    future = rows.copy()
    future["race_date"] = pd.Timestamp("2026-11-21")
    with pytest.raises(ValueError, match="registered upper cutoff"):
        native.models[0].predict(future)
    forward = N.NativeEnsemble179(
        paths,
        year=2026,
        recipe=recipe,
        training_registration_sha=registration_sha,
        expected_files=files,
    )
    got = forward.predict(future)
    assert got.shape == (len(future),)
    assert np.isfinite(got).all() and ((got >= 0) & (got <= 1)).all()
