import datetime as dt
from dataclasses import replace

import numpy as np
import pytest
from horseracing_eval import jrdb_production204 as R
from horseracing_eval.source_exclusive180 import SourceNotReady
from horseracing_training.source_exclusive180 import production as P
from scripts.jrdb_production201 import features, model
from scripts.jrdb_production204 import model as early
from tests.unit.test_jrdb_production191_inference import (  # noqa: F401
    adopted,
    blend_context,
    clr_context,
    frozen,
    no_external_or_fit,
    projection,
)


@pytest.mark.parametrize(
    ("seconds", "selected"),
    [
        (5400, R.HEAD),
        (3600.000001, R.HEAD),
        (3600, "winSK"),
        (3599.999999, "winSK"),
        (900, "winSK"),
        (300, "winSK"),
    ],
)
def test_calibration_uses_completed_time(seconds, selected, clr_context, monkeypatch):  # noqa: F811
    existing, target, _ = clr_context
    start = dt.datetime.fromisoformat(target.audit["cutoff"])
    end = start + dt.timedelta(seconds=3)
    rid = target.audit["race_ids"][0]
    post = end + dt.timedelta(seconds=seconds)
    audit = {**target.audit, "post_times": {rid: post.astimezone(dt.UTC).isoformat()}}
    audit.pop("projection_sha")
    audit["projection_sha"] = P.identity_sha(audit)
    target = replace(target, audit=audit)
    activation = {
        **existing.activation,
        "jrdb_sk_adoption": {"synthetic": "only"},
        R.ADOPTION_KEY: {"synthetic": "only"},
        R.CALIBRATION_KEY: {"exponent": R.CALIBRATION_EXPONENT},
        "sk_time_blend_policy": P.SK_TIME_BLEND_POLICY.copy(),
    }
    binding = {k: v for k, v in existing.binding.items() if k != "binding_sha"}
    binding["activation_sha"] = P.identity_sha(activation)
    heads = {
        **existing.heads,
        "winSK": existing.heads["winCLR"],
        R.HEAD: existing.heads["winCLR"],
        R.MARKET_HEAD: existing.heads["winCLR"][:3],
    }
    for key in ("completed_receipt_shas", "model_manifest_shas", "model_shas"):
        old = binding[key]["winCLR"]
        binding[key] = {**binding[key], "winSK": old, R.HEAD: old, R.MARKET_HEAD: old[:3]}
    binding["binding_sha"] = P.identity_sha(binding)
    production = replace(existing, activation=activation, binding=binding, heads=heads)
    monkeypatch.setattr(features, "build_features", lambda rows, **_: (rows, {}))
    old_prob = np.array([0.6, 0.4])
    early_prob = np.array([0.25, 0.75])
    monkeypatch.setattr(model, "mean_prediction", lambda *_: old_prob)
    early_calls = []

    def score_early(winner_seeds, market_seeds, rows, _projection):
        assert len(winner_seeds) == 15 and len(market_seeds) == 3
        early_calls.append(rows.race_id.unique().tolist())
        return early_prob, {rid: {"test": "recorded"}}

    monkeypatch.setattr(early, "predict_live", score_early)
    additions = {
        "workout": {}, "past": {"audit": {}}, "relative": {"audit": {}},
        "sk": {"kyi_rows": {}, "sed_rows": {}, "source_base": {}, "day": None, "proof": {}},
    }
    times = iter((start, end))
    result = P.predict_native(production, target, additions=additions, capture_clr=True,
                              clock=lambda: next(times))
    blend = result.audit["sk_blend"]
    assert result.audit["head"] == selected
    assert blend["conditional_heads_by_race"] == {rid: selected}
    assert blend["computed_at"] == end.isoformat()
    assert early_calls == ([[rid]] if seconds + 3 > 3600 else [])
    assert blend["by_race"][rid]["seconds_to_post"] == seconds
    weight, probability = (0.648, early_prob) if selected == R.HEAD else (0.5, old_prob)
    assert blend.get("market_adjustment_by_race") == (
        {rid: {"test": "recorded"}} if selected == R.HEAD else None
    )
    assert blend["weights"] == {"win112": 1 - weight, "winSK": weight}
    assert blend["parentSK_probabilities"] == probability.tolist()
    _, p112, clr = result.clr_snapshot
    raw = (1 - weight) * p112 + weight * probability
    if selected == R.HEAD:
        powered = raw ** R.CALIBRATION_EXPONENT
        np.testing.assert_allclose(result.frame.p_raw, powered / powered.sum() * raw.sum(), atol=1e-15)
        assert blend["win_calibration_by_race"] == {rid: {
            "policy_sha": R.digest(activation[R.CALIBRATION_KEY]),
            "exponent": R.CALIBRATION_EXPONENT,
            "pre_calibration_probabilities": raw.tolist(),
            "applied": True,
        }}
    else:
        np.testing.assert_array_equal(result.frame.p_raw, raw)
        assert "win_calibration_by_race" not in blend
    np.testing.assert_array_equal(clr, [0.2, 0.8])


def test_calibration_does_not_clip_a_single_horse():
    before = [0.999, 0.05, 0.05]
    assert R.calibrate_win(before, R.CALIBRATION_EXPONENT) == (before, False)


def test_calibration_receipt_cannot_substitute_old_final_probabilities(monkeypatch):
    rid = "202608051001"
    now = dt.datetime(2026, 11, 21, 0, tzinfo=dt.UTC)
    quote_at = now - dt.timedelta(seconds=1)
    quote = {
        "race_id": rid, "kind": "odds", "source": "jra_official",
        "official_at": quote_at.isoformat(), "observed_at": now.isoformat(),
    }
    monkeypatch.setattr(R, "validate_adoption", lambda *_args, **_kwargs: {"models": {}})
    market_only = {R.ADOPTION_KEY: {}}
    policy = {"exponent": R.CALIBRATION_EXPONENT}
    calibrated = {**market_only, R.CALIBRATION_KEY: policy}
    original = [0.19, 0.54]
    p, _ = R.calibrate_win(original, R.CALIBRATION_EXPONENT)
    blend = {
        "weights": {"win112": 0.352, "winSK": 0.648},
        "conditional_heads_by_race": {rid: R.HEAD},
        "computed_at": now.isoformat(),
        "market_adjustment_by_race": {rid: {
            "official_quote_at": quote_at.isoformat(), "quote_receipt_sha": R.digest(quote),
            "quote_lead_minutes": 60, "model_lead_minutes": 90,
            "correction_weight": R.CORRECTION_WEIGHT, "log_change_cap": R.MARKET_LOG_CHANGE_CAP,
        }},
    }
    receipt = {
        "race_date": now.date().isoformat(), "race_id": rid, "computed_at": now.isoformat(),
        "projection_audit": {"post_times": {rid: (now + dt.timedelta(seconds=3601)).isoformat()}},
        "official_receipts": [quote],
        "prediction_audit": {"head": R.HEAD, "sk_blend": blend},
        "predictions": [{"race_id": rid, "p_raw": value} for value in p],
    }
    R.validate_receipt(receipt, market_only)
    with pytest.raises(SourceNotReady, match="SOURCE_SK204_RECEIPT_NOT_QUALIFIED"):
        R.validate_receipt(receipt, calibrated)
    blend["win_calibration_by_race"] = {rid: {
        "policy_sha": R.digest(policy), "exponent": R.CALIBRATION_EXPONENT,
        "pre_calibration_probabilities": original, "applied": True,
    }}
    R.validate_receipt(receipt, calibrated)
    receipt["predictions"][0]["p_raw"] = original[0]
    with pytest.raises(SourceNotReady, match="SOURCE_SK204_RECEIPT_NOT_QUALIFIED"):
        R.validate_receipt(receipt, calibrated)
