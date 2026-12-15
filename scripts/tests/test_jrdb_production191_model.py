"""CLR promotion and native score transforms; no fit, DB or HTTP."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_production191 import model as M


def seeds(monkeypatch):
    monkeypatch.setattr(
        M, "design_matrix", lambda rows, manifest: rows[["x"]].to_numpy()
    )
    result = []
    for seed in range(1, 16):
        manifest = {
            "arm": "CLR",
            "seed": seed,
            "features": [f"f{i}" for i in range(146)],
            "objective_profile": M.O190.PROFILE,
        }
        manifest["manifest_sha"] = M.R190.identity_sha(manifest)

        class Booster:
            def __init__(self, seed):
                self.seed = seed

            def predict(self, x, *, raw_score, num_threads):
                assert raw_score is True and num_threads == 1
                return x[:, 0] * self.seed / 15

        result.append(SimpleNamespace(manifest=manifest, booster=Booster(seed)))
    return result


def rows():
    return pd.DataFrame(
        {
            "race_id": ["b", "a", "b", "a"],
            "horse_id": ["b1", "a1", "b2", "a2"],
            "field_size": [2] * 4,
            "x": [1.0, 2.0, 3.0, -1.0],
        }
    )


def test_conditional_once_per_seed_before_ensemble_restores_input_order(monkeypatch):
    data = rows()
    actual = M.mean_prediction(seeds(monkeypatch), data)
    expected = []
    for seed in range(1, 16):
        score = data.x.to_numpy() * seed / 15
        one = np.zeros(4)
        for race in ("a", "b"):
            mask = data.race_id.eq(race).to_numpy()
            z = np.exp(score[mask] - score[mask].max())
            one[mask] = z / z.sum()
        expected.append(one)
    assert np.allclose(actual, np.mean(expected, axis=0), atol=1e-15, rtol=0)
    assert np.allclose(pd.Series(actual).groupby(data.race_id).sum(), 1)
    assert not np.allclose(actual, 1 / (1 + np.exp(-data.x)))


@pytest.mark.parametrize(
    "change",
    [
        "missing_seed",
        "duplicate_seed",
        "wrong_profile",
        "partial_field",
        "duplicate_horse",
        "singleton",
        "nonfinite",
    ],
)
def test_invalid_seed_profile_or_probability_cohort_refused(monkeypatch, change):
    items = seeds(monkeypatch)
    data = rows()
    if change == "missing_seed":
        items.pop()
    elif change == "duplicate_seed":
        items[-1] = items[0]
    elif change == "wrong_profile":
        items[0].manifest["objective_profile"] = {"binary": True}
        items[0].manifest["manifest_sha"] = M.R190.identity_sha(
            {k: v for k, v in items[0].manifest.items() if k != "manifest_sha"}
        )
    elif change == "partial_field":
        data["field_size"] = 3
    elif change == "duplicate_horse":
        data.loc[2, "horse_id"] = "b1"
    elif change == "singleton":
        data = data.iloc[:3]
    else:
        data.loc[0, "x"] = np.nan
    with pytest.raises(M.NativeUnavailable):
        M.mean_prediction(items, data)


@pytest.mark.parametrize(
    "descriptor",
    [
        None,
        {},
        {"promotion_path": "relative.json", "promotion_file_sha": "x"},
        {"promotion_path": "/tmp/x", "promotion_file_sha": "a" * 64, "extra": 1},
    ],
)
def test_promotion_descriptor_rejects_before_evidence_loading(descriptor):
    with pytest.raises(M.NativeUnavailable):
        M.validate_promotion(descriptor)


def test_profile_constants_preserve_explicit_NI_user_adoption():
    assert M.MODEL_VERSION == "mev-ens15-native191-clr-v1"
    assert M.AUTHORIZATION == "ADOPT_CLR_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
    assert M.WEIGHTS == {"win112": 0.5, "winCLR": 0.5}
    assert (
        M.EXPECTED_EVIDENCE_SHAS["acceptance"]
        == "2342030e0bdb1b85025fd2a7bf91aac94c8e1492b815d6479844f6bc24319600"
    )
