"""191 routing preserves saved112, B50 and lower heads; no real fitting."""
import copy
from dataclasses import replace

import numpy as np
import pytest

from horseracing_training.source_exclusive180 import production as P
from tests.unit import test_jrdb_production187_inference as B

frozen, projection, no_external_or_fit = B.frozen, B.projection, B.no_external_or_fit
adopted, blend_context = B.adopted, B.blend_context


@pytest.fixture
def clr_context(blend_context, monkeypatch):
    from scripts.jrdb_production191 import model as M
    from scripts.jrdb_production191 import relative as R

    previous, projection, _ = blend_context
    activation = {**previous.activation, "jrdb_clr_adoption": {"synthetic": "only"}}
    quality = {**previous.quality, "blended_heads": {"winB50": "PASS", "winCLR": "PASS"}}
    seeds = tuple(P.NativeSeed(copy.deepcopy(s.manifest), s.booster, s.completed_receipt_sha)
                  for s in previous.heads["win128"])
    binding = copy.deepcopy(previous.binding)
    binding.update(activation_sha=P.identity_sha(activation), quality_semantic_sha=P.identity_sha(quality))
    for key, values in (
        ("completed_receipt_shas", [s.completed_receipt_sha for s in seeds]),
        ("model_manifest_shas", [s.manifest["manifest_sha"] for s in seeds]),
        ("model_shas", [s.manifest["model_sha"] for s in seeds]),
    ):
        binding[key]["winCLR"] = values
    binding.pop("binding_sha")
    binding["binding_sha"] = P.identity_sha(binding)
    model = replace(previous, activation=activation, quality=quality,
                    heads={**previous.heads, "winCLR": seeds}, binding=binding)
    relative = projection.current_rows[P.KEYS].copy()
    for name in R.R_FEATURES:
        relative[name] = np.nan
    monkeypatch.setattr(R, "validate_relative", lambda *_: relative)
    monkeypatch.setattr(M, "mean_prediction", lambda *_: np.array([0.2, 0.8]))
    return model, projection, relative


def predict(model, projection):
    return B.predict(model, projection, additions={"workout": {}, "past": {"audit": {}},
                                                "relative": {"audit": {"full_roster": True}}})


def test_clr_combines_saved112_with_conditional_parent_not_b50(clr_context):
    model, projection, _ = clr_context
    result = predict(model, projection)
    assert result.audit["head"] == "winCLR"
    np.testing.assert_allclose(result.frame.p_raw, [0.4504, 0.7504])
    assert result.audit["clr_blend"]["weights"] == {"win112": 0.5, "winCLR": 0.5}
    assert result.audit["clr_blend"]["relative_input_audit"]["full_roster"]
    assert result.audit["probabilities_normalized"] is False
    assert not np.isclose(result.frame.p_raw.sum(), 1)


@pytest.mark.parametrize("mode", ["missing", "incomplete"])
def test_unavailable_full_roster_keeps_exact_b50_without_dropping_horses(clr_context, monkeypatch, mode):
    from scripts.jrdb_production191 import relative as R

    model, projection, relative = clr_context
    def missing(*_):
        raise ValueError("UNPROVEN_ROSTER")
    monkeypatch.setattr(R, "validate_relative", missing if mode == "missing" else lambda *_: relative.iloc[:1])
    result = predict(model, projection)
    assert result.audit["head"] == "winB50"
    np.testing.assert_allclose(result.frame.p_raw, 0.4508)
    assert len(result.frame) == len(projection.current_rows)


def test_missing_past_keeps_saved112_even_if_relative_bundle_exists(clr_context, monkeypatch):
    from scripts.jrdb_production187 import past

    def missing(*_):
        raise ValueError("NO_PAST")
    monkeypatch.setattr(past, "validate_past", missing)
    result = predict(*clr_context[:2])
    assert result.audit["head"] == "win112"
    np.testing.assert_allclose(result.frame.p_raw, 0.7008)


def test_clr_parent_failure_is_refused_and_not_hidden_by_b50(clr_context, monkeypatch):
    from scripts.jrdb_production191 import model as M

    def invalid(*_):
        raise P.NativeUnavailable("CLR_NATIVE_RAW_SCORES_INVALID")
    monkeypatch.setattr(M, "mean_prediction", invalid)
    with pytest.raises(P.NativeUnavailable, match="CLR_NATIVE_RAW_SCORES_INVALID"):
        predict(*clr_context[:2])


def test_place_order_is_checked_against_final_clr_mix(clr_context, monkeypatch):
    from scripts.jrdb_production191 import model as M

    monkeypatch.setattr(M, "mean_prediction", lambda *_: np.array([0.01, 0.99]))
    result = predict(*clr_context[:2])
    assert result.audit["head"] == "winCLR"
    assert result.frame.p_top2_raw.isna().all() and result.frame.p_top3_raw.isna().all()


def test_corrupt_unused_clr_seed_is_refused_even_without_relative_inputs(clr_context, monkeypatch):
    from scripts.jrdb_production191 import relative as R

    def missing(*_):
        raise ValueError("NO_RELATIVE")
    monkeypatch.setattr(R, "validate_relative", missing)
    model, projection, _ = clr_context
    model.heads["winCLR"][0].manifest["arm"] = "CORRUPT"
    with pytest.raises(P.NativeUnavailable, match="LOADED_NATIVE_MANIFEST_CHANGED"):
        predict(model, projection)
