import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import jrdb_production204 as R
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
        R.ADOPTION_KEY: {"synthetic": "only"},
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
    np.testing.assert_array_equal(result.frame.p_raw, (1 - weight) * p112 + weight * probability)
    np.testing.assert_array_equal(clr, [0.2, 0.8])


@pytest.mark.parametrize(("quote_lead", "model_lead"), [(98, 98), (75, 90)])
def test_market_lead_uses_official_published_price_time(quote_lead, model_lead, projection, monkeypatch):  # noqa: F811
    post = dt.datetime(2026, 11, 21, 3, tzinfo=dt.UTC)
    quote_at = post - dt.timedelta(minutes=quote_lead)
    rows = projection.current_rows[P.KEYS]
    rid = rows.race_id.iloc[0]
    evidence = rows.assign(
        column="odds", source="jra_official", provided=True,
        official_at=pd.Timestamp(quote_at), receipt_sha="f" * 64,
    )
    target = replace(projection, field_evidence=evidence, audit={
        **projection.audit,
        "post_times": {rid: post.isoformat()},
        "cutoff": (quote_at + dt.timedelta(minutes=2)).isoformat(),
    })

    def fake(winner, market, frame):
        assert frame.lead_minutes.eq(model_lead).all()
        return np.array([0.4, 0.6])

    monkeypatch.setattr(early, "predict", fake)
    probabilities, audit = early.predict_live((), (), rows, target)
    np.testing.assert_array_equal(probabilities, [0.4, 0.6])
    assert audit[rid]["official_quote_at"] == quote_at.isoformat()
    assert audit[rid]["quote_receipt_sha"] == "f" * 64
    assert audit[rid]["quote_lead_minutes"] == quote_lead
