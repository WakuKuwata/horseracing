import datetime as dt
from dataclasses import replace

import numpy as np
import pytest
from horseracing_training.source_exclusive180 import production as P
from scripts.jrdb_production201 import features, model
from scripts.jrdb_production203 import model as early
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
        (5400, "winSK10"),
        (3600.000001, "winSK10"),
        (3600, "winSK"),
        (3599.999999, "winSK"),
        (900, "winSK"),
        (300, "winSK"),
    ],
)
def test_selection_uses_completed_time(seconds, selected, clr_context, monkeypatch):  # noqa: F811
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
        "jrdb_sk10am_adoption": {"synthetic": "only"},
        "sk_time_blend_policy": P.SK_TIME_BLEND_POLICY.copy(),
    }
    binding = {k: v for k, v in existing.binding.items() if k != "binding_sha"}
    binding["activation_sha"] = P.identity_sha(activation)
    heads = {**existing.heads, "winSK": existing.heads["winCLR"], "winSK10": existing.heads["winCLR"]}
    for key in ("completed_receipt_shas", "model_manifest_shas", "model_shas"):
        old = binding[key]["winCLR"]
        binding[key] = {**binding[key], "winSK": old, "winSK10": old}
    binding["binding_sha"] = P.identity_sha(binding)
    production = replace(existing, activation=activation, binding=binding, heads=heads)
    monkeypatch.setattr(features, "build_features", lambda rows, **_: (rows, {}))
    old_prob = np.array([0.6, 0.4])
    early_prob = np.array([0.25, 0.75])
    monkeypatch.setattr(model, "mean_prediction", lambda *_: old_prob)
    early_calls = []

    def score_early(seeds, rows):
        early_calls.append(rows.race_id.unique().tolist())
        return early_prob

    monkeypatch.setattr(early, "mean_prediction", score_early)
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
    weight, probability = (0.648, early_prob) if selected == "winSK10" else (0.5, old_prob)
    assert blend["weights"] == {"win112": 1 - weight, "winSK": weight}
    assert blend["parentSK_probabilities"] == probability.tolist()
    _, p112, clr = result.clr_snapshot
    np.testing.assert_array_equal(result.frame.p_raw, (1 - weight) * p112 + weight * probability)
    np.testing.assert_array_equal(clr, [0.2, 0.8])
