"""179 real boosters use synthetic data only; two fits total in this module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179 import model, runner


def synthetic():
    rng = np.random.default_rng(179)
    n = 2400
    train = pd.DataFrame({c: rng.normal(size=n) for c in model.BASELINE_NUM})
    for c in model.BASELINE_CAT:
        train[c] = "old"
    train["odds"] = 3.0
    train["field_size"] = 4
    train["race_date"] = "2018-10-01"
    train["year"] = 2018
    train["race_id"] = [f"20180501{i // 4:04d}" for i in range(n)]
    train["horse_id"] = [f"H{i}" for i in range(n)]
    train["horse_number"] = np.tile(np.arange(1, 5), n // 4)
    train["won"] = np.tile([1.0, 0.0, 0.0, 0.0], n // 4)
    target = train.iloc[:8].copy()
    target["race_date"] = "2019-01-05"
    target["year"] = 2019
    target["race_id"] = ["201905010101"] * 4 + ["201905010102"] * 4
    target["venue_code"] = "future_only"
    return train, target


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    train, target = synthetic()
    output = tmp_path_factory.mktemp("jrdb179-synthetic-booster") / "fit"
    fitted = model.fit_model(
        train,
        target,
        recipe="B179",
        year=2019,
        seed=1,
        output=output,
        identity={"schema": "a"},
        smoke=True,
    )
    return train, target, output, fitted


def test_train_only_dictionary_exact_year_roundtrip_and_cache_identity(fitted):
    train, target, output, fitted = fitted
    assert fitted.manifest["cat_maps"]["venue_code"] == {"old": 0}
    loaded = model.load_model(output, year=2019)
    np.testing.assert_allclose(loaded.predict(target), fitted.predictions.p_raw, atol=1e-12, rtol=0)
    assert np.isfinite(fitted.predictions.p_raw).all()
    repeated = model.fit_model(
        train,
        target,
        recipe="B179",
        year=2019,
        seed=1,
        output=output,
        identity={"schema": "a"},
        smoke=True,
    )
    assert repeated.reused
    with pytest.raises(ValueError, match="identity"):
        model.fit_model(
            train,
            target,
            recipe="B179",
            year=2019,
            seed=1,
            output=output,
            identity={"schema": "b"},
            smoke=True,
        )
    with pytest.raises(ValueError, match="year"):
        model.load_model(output, year=2020)


def test_spawn_worker_reuses_same_receipt_without_an_extra_fit(fitted):
    train, target, output, previous = fitted
    result = runner.run_isolated_fit(
        {
            "train": train,
            "target": target,
            "recipe": "B179",
            "year": 2019,
            "seed": 1,
            "output": output,
            "identity": {"schema": "a"},
            "smoke": True,
        },
        seconds_remaining=30,
        max_rss_bytes=16 * 1024**3,
    )
    assert result["manifest_sha"] == model.identity_sha(previous.manifest)
    assert (
        model.ArtifactStore(output).read_json("manifest.json")["elapsed_s"]
        == previous.manifest["elapsed_s"]
    )


def test_leaky_training_boundary_is_rejected_before_fit(tmp_path):
    train, target = synthetic()
    train.loc[0, "race_date"] = "2019-01-01"
    with pytest.raises(ValueError, match="training"):
        model.fit_model(
            train,
            target,
            recipe="B179",
            year=2019,
            seed=1,
            output=tmp_path / "bad",
            identity={},
            smoke=True,
        )
