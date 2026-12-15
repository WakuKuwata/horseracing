"""Raw B50 routing with fake boosters, preserving the112 fallback and place guard."""

import copy
import datetime as dt
import json
from dataclasses import replace

import numpy as np
import pytest
from horseracing_training.jrdb_feature_cycle179.features import GROUP_FEATURES
from horseracing_training.source_exclusive180 import production as P

from tests.unit import test_jrdb_production183_inference as A
from tests.unit import test_source_exclusive180_production as F

frozen, projection, no_external_or_fit = A.frozen, A.projection, A.no_external_or_fit
adopted = A.adopted


def with_past_head(adopted, probability):
    from scripts.jrdb_production187.past import P_FEATURES

    activation = {**adopted.activation, "jrdb_b50_adoption": {"synthetic": "only"}}
    quality = {**adopted.quality, "blended_heads": {"winB50": "PASS"}}
    seeds = []
    for seed, item in enumerate(adopted.heads["win112"], 1):
        m = copy.deepcopy(item.manifest)
        m["numeric"] += list(P_FEATURES)
        m["features"] = m["numeric"] + m["categorical"]
        m.pop("manifest_sha")
        m["manifest_sha"] = P.identity_sha(m)
        booster = F.FakeBooster(
            json.dumps(
                {
                    "features": m["features"],
                    "iterations": 300,
                    "probability": probability + seed / 10000,
                }
            ).encode()
        )
        seeds.append(P.NativeSeed(m, booster, f"{seed + 100:064x}"))
    binding = copy.deepcopy(adopted.binding)
    binding.update(
        activation_sha=P.identity_sha(activation), quality_semantic_sha=P.identity_sha(quality)
    )
    for key, value in [
        ("completed_receipt_shas", [x.completed_receipt_sha for x in seeds]),
        ("model_manifest_shas", [x.manifest["manifest_sha"] for x in seeds]),
        ("model_shas", [x.manifest["model_sha"] for x in seeds]),
    ]:
        binding[key]["win128"] = value
    binding.pop("binding_sha")
    binding["binding_sha"] = P.identity_sha(binding)
    return replace(
        adopted,
        activation=activation,
        quality=quality,
        heads={**adopted.heads, "win128": tuple(seeds)},
        binding=binding,
    )


@pytest.fixture
def blend_context(adopted, projection, monkeypatch):
    from scripts.jrdb_production183 import morning
    from scripts.jrdb_production187 import past

    model = with_past_head(adopted, 0.2)
    monkeypatch.setattr(P, "_code_pins", lambda _: None)
    monkeypatch.setattr(P, "_additions", lambda *_: (A.t2_frame(projection), "VERIFIED_T2M1"))
    workout = projection.current_rows[P.KEYS].copy()
    for name in GROUP_FEATURES["T1"]:
        workout[name] = np.nan
    monkeypatch.setattr(morning, "validate_workout", lambda *_: workout)
    extra = projection.current_rows[P.KEYS].copy()
    for name in past.P_FEATURES:
        extra[name] = np.nan
    monkeypatch.setattr(past, "validate_past", lambda *_: extra)
    return model, projection, extra


def predict(model, projection, additions=None):
    return P.predict_native(
        model,
        projection,
        additions=additions or {"workout": {}, "past": {"audit": {}}},
        clock=lambda: F.CUTOFF + dt.timedelta(seconds=1),
    )


def test_verified_blend_is_half_raw_each_parent_without_race_normalization(blend_context):
    model, projection, _ = blend_context
    result = predict(model, projection)
    assert result.audit["head"] == "winB50"
    assert np.allclose(result.frame.p_raw, 0.4508)
    assert not np.isclose(result.frame.p_raw.sum(), 1)
    assert result.audit["blend"]["weights"] == {"win112": 0.5, "win128": 0.5}
    assert result.audit["probabilities_normalized"] is False
    assert len(result.frame) == len(projection.current_rows)


def test_missing_past_keeps_identical112_component(blend_context, monkeypatch):
    from scripts.jrdb_production187 import past

    model, projection, _ = blend_context

    def unavailable(*_):
        raise ValueError("PAST_NOT_READY")

    monkeypatch.setattr(past, "validate_past", unavailable)
    result = predict(model, projection)
    assert result.audit["head"] == "win112"
    assert np.allclose(result.frame.p_raw, 0.7008)
    assert result.audit["additional_input"] == "VERIFIED_T2M1_T1_NO_VERIFIED_PAST"


def test_incomplete_past_never_drops_a_horse(blend_context, monkeypatch):
    from scripts.jrdb_production187 import past

    model, projection, extra = blend_context
    monkeypatch.setattr(past, "validate_past", lambda *_: extra.iloc[:1])
    result = predict(model, projection)
    assert result.audit["head"] == "win112" and len(result.frame) == len(projection.current_rows)


def test_missing_t1_and_t2_preserve100_and77_paths(blend_context, monkeypatch):
    from scripts.jrdb_production183 import morning

    model, projection, _ = blend_context

    def unavailable(*_):
        raise ValueError("NO_T1")

    monkeypatch.setattr(morning, "validate_workout", unavailable)
    assert predict(model, projection).audit["head"] == "win100"
    monkeypatch.setattr(P, "_additions", lambda *_: (None, "NO_T2"))
    assert predict(model, projection).audit["head"] == "win77"


def test_place_order_is_checked_against_the_blended_win_probability(blend_context):
    model, projection, _ = blend_context
    model = with_past_head(model, 0.9)
    result = predict(model, projection)
    assert result.audit["head"] == "winB50"
    assert result.frame.p_top2_raw.isna().all() and result.frame.p_top3_raw.isna().all()


def test_corrupt_promoted_model_is_not_hidden_by112_fallback(blend_context):
    model, projection, _ = blend_context
    model.heads["win128"][0].manifest["model_sha"] = "f" * 64
    with pytest.raises(P.NativeUnavailable, match="LOADED_NATIVE_SEEDS_CHANGED"):
        predict(model, projection)


def test_invalid_parent_probability_is_a_refusal_not_input_fallback(blend_context, monkeypatch):
    model, projection, _ = blend_context
    monkeypatch.setattr(
        model.heads["win128"][0].booster,
        "predict",
        lambda *a, **k: np.full(len(projection.current_rows), np.nan),
    )
    with pytest.raises(P.NativeUnavailable, match="NATIVE_PROBABILITY_INVALID"):
        predict(model, projection)
