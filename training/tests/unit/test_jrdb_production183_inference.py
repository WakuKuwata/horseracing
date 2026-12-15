"""Adoption routing and raw-place consistency, using fake boosters only."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from horseracing_training.jrdb_feature_cycle179.features import CATEGORICAL_FEATURES, GROUP_FEATURES
from horseracing_training.source_exclusive180 import production as P
from tests.unit import test_source_exclusive180_production as fixtures

frozen = fixtures.frozen
projection = fixtures.projection
no_external_or_fit = fixtures.no_external_or_fit
FakeBooster = fixtures.FakeBooster
load = fixtures.load
predict = fixtures.predict


@pytest.fixture
def adopted(frozen, monkeypatch):
    base = load(frozen)
    activation = {**base.activation, "jrdb112_adoption": {"test": "synthetic-only"}}
    quality = {**base.quality, "adopted_heads": {"win112": "PASS"}}
    seeds = []
    for seed in range(1, 16):
        m = copy.deepcopy(base.heads["win100"][seed-1].manifest)
        m["numeric"] += [c for c in GROUP_FEATURES["T1"] if c not in CATEGORICAL_FEATURES]
        extra_cat = [c for c in GROUP_FEATURES["T1"] if c in CATEGORICAL_FEATURES]
        m["categorical"] += extra_cat
        m["features"] = m["numeric"] + m["categorical"]
        m["cat_maps"].update({c: {} for c in extra_cat})
        m["observed_categories"].update({c: {} for c in extra_cat})
        m.pop("manifest_sha")
        m["manifest_sha"] = P.identity_sha(m)
        booster = FakeBooster(json.dumps({"features": m["features"], "iterations": 300, "probability": 0.7 + seed / 10000}).encode())
        seeds.append(P.NativeSeed(m, booster, f"{seed:064x}"))
    heads = {**base.heads, "win112": tuple(seeds)}
    binding = copy.deepcopy(base.binding)
    binding.update(activation_sha=P.identity_sha(activation), quality_semantic_sha=P.identity_sha(quality))
    binding["completed_receipt_shas"]["win112"] = [x.completed_receipt_sha for x in seeds]
    binding["model_manifest_shas"]["win112"] = [x.manifest["manifest_sha"] for x in seeds]
    binding["model_shas"]["win112"] = [x.manifest["model_sha"] for x in seeds]
    binding.pop("binding_sha")
    binding["binding_sha"] = P.identity_sha(binding)
    monkeypatch.setattr(P, "_code_pins", lambda _activation: None)
    return replace(base, activation=activation, quality=quality, heads=heads, binding=binding)


def t2_frame(projection):
    frame = projection.current_rows[P.KEYS].copy()
    for group in ("T2", "M1"):
        for name in GROUP_FEATURES[group]:
            frame[name] = np.nan
    return frame


def test_no_t2_m1_never_selects112(adopted, projection):
    result = predict(adopted, projection)
    assert result.audit["head"] == "win77"


def test_t2_m1_without_cha_keeps100(adopted, projection, monkeypatch):
    from scripts.jrdb_production183 import morning
    monkeypatch.setattr(P, "_additions", lambda *_: (t2_frame(projection), "VERIFIED_T2M1"))
    def refuse(*_args):
        raise morning.WorkoutNotReady("WORKOUT_MISSING")
    monkeypatch.setattr(morning, "validate_workout", refuse)
    result = predict(adopted, projection, additions={})
    assert result.audit["head"] == "win100"
    assert np.allclose(result.frame.p_raw, 0.3008)


def test_verified112_keeps_raw_probability_and_hides_inconsistent_places(adopted, projection, monkeypatch):
    from scripts.jrdb_production183 import morning
    monkeypatch.setattr(P, "_additions", lambda *_: (t2_frame(projection), "VERIFIED_T2M1"))
    frame = projection.current_rows[P.KEYS].copy()
    for c in GROUP_FEATURES["T1"]:
        frame[c] = np.nan
    monkeypatch.setattr(morning, "validate_workout", lambda *_: frame)
    result = predict(adopted, projection, additions={"workout": {}})
    assert result.audit["head"] == "win112"
    assert result.audit["additional_input"] == "VERIFIED_T2M1_T1"
    assert np.allclose(result.frame.p_raw, 0.7008)
    assert not result.audit["probabilities_normalized"]
    assert result.frame.p_top2_raw.isna().all() and result.frame.p_top3_raw.isna().all()
    assert len(result.frame) == len(projection.current_rows)


def test_incomplete_cha_field_keeps100(adopted, projection, monkeypatch):
    from scripts.jrdb_production183 import morning
    monkeypatch.setattr(P, "_additions", lambda *_: (t2_frame(projection), "VERIFIED_T2M1"))
    frame = projection.current_rows[P.KEYS].iloc[:0].copy()
    for c in GROUP_FEATURES["T1"]:
        frame[c] = np.nan
    monkeypatch.setattr(morning, "validate_workout", lambda *_: frame)
    result = predict(adopted, projection, additions={})
    assert result.audit["head"] == "win100"


def test_mutated_promoted_seed_fails_instead_of_silent_fallback(adopted, projection):
    adopted.heads["win112"][0].manifest["model_sha"] = "a" * 64
    with pytest.raises(P.NativeUnavailable, match="LOADED_NATIVE_SEEDS_CHANGED"):
        predict(adopted, projection)
