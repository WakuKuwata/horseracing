"""Focused invariants for the offline v7 probability experiments."""

import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_v7_feature_residual as residual
from scripts.jrdb_archive200 import stable_v7_probability_probe as probe
from scripts.jrdb_archive200 import stable_v7_probability_reliability as reliability
from scripts.jrdb_archive200 import stable_v7_ordinal_seasons as ordinal


def _panel():
    fields = []
    for index, size in enumerate((3, 5, 8)):
        for number in range(1, size + 1):
            fields.append({
                "race_date": f"2023-01-{index + 5:02d}",
                "race_id": str(index),
                "horse_id": f"{index}-{number}",
                "horse_number": number,
                "win": number == 1,
                "top2": number <= 2,
                "top3": number <= 3,
                "place_training_eligible": size >= 5,
                "place": number <= (2 if size == 5 else 3),
                **dict(zip(probe.HEADS, np.arange(1, 4) / size, strict=True)),
            })
    return probe.Panel(pd.DataFrame(fields))


def test_all_transforms_preserve_nested_probability_and_field_mass():
    panel = _panel()
    fitted = probe._training(panel)
    for rule in probe._rules():
        out = panel.apply(rule, fitted)
        np.testing.assert_allclose(out[:3, 2], 1, atol=1e-10)
        np.testing.assert_allclose(
            np.add.reduceat(out, panel.starts, axis=0),
            np.tile([1.0, 2.0, 3.0], (3, 1)), atol=1e-10, rtol=0,
        )
        assert (np.diff(out, axis=1) >= -1e-12).all()


def test_residual_ignores_market_values_and_keeps_verified_two_slot_place():
    panel = _panel()
    raw = panel.rows[probe.KEYS].assign(
        **{name: panel.rows.horse_number.astype(float) for name in residual.GROUPS["all"]},
    )
    unpriced = residual._design(panel, raw)["draw_and_weight"]
    quoted = residual._design(panel, raw.assign(current_jra_win_odds=np.arange(len(raw))))[
        "draw_and_weight"
    ]
    np.testing.assert_array_equal(unpriced, quoted)
    fit = residual._fit(panel, quoted, 0.06)
    out = panel._balanced(quoted @ fit)
    panel.check(out)
    labels = panel.labels
    assert set(labels[-1][:5]) == {1}
    assert set(labels[-1][5:]) == {2}


def test_reliability_uses_v7_ties_and_jrdb_inputs_without_actual_odds():
    panel = _panel()
    inputs = panel.rows[probe.KEYS].assign(
        **{name: panel.rows.horse_number.astype(float) for name in reliability.FEATURES},
    )
    clean, weights = reliability._features(panel, inputs)
    quoted, altered = reliability._features(panel, inputs.assign(actual_current_win_odds=999.0))
    np.testing.assert_array_equal(clean["combined"], quoted["combined"])
    np.testing.assert_array_equal(weights["conflicting_heads"], altered["conflicting_heads"])
    assert set(reliability._positions(panel, panel.p[:, 0])[:3]) == {2}
    slopes = reliability._fit(panel, clean["combined"], weights["middle_ranks"], 0.12)
    balanced = panel._balanced(clean["combined"] @ slopes)
    panel.check(balanced)


def test_ordinal_gradient_agrees_with_the_race_balanced_loss():
    panel = _panel()
    transport = ordinal.Transport(panel)
    rng = np.random.default_rng(1202)
    shifts = rng.normal(0, 0.3, panel.mass.shape)
    direction = rng.normal(0, 1.0, panel.mass.shape)
    weights = 1 / (panel.sizes[panel.races] * len(panel.sizes))
    mass = transport.project(shifts)
    panel.check(np.cumsum(mass, axis=1)[:, :3])
    step = 1e-5
    for loss in ordinal.LOSSES:
        _, gradient = ordinal._proper_loss(loss, panel.outcomes, mass, weights)
        plus = ordinal._proper_loss(loss, panel.outcomes, transport.project(shifts + step * direction), weights)[0]
        minus = ordinal._proper_loss(loss, panel.outcomes, transport.project(shifts - step * direction), weights)[0]
        analytic = (transport.backprop(mass, gradient) * direction).sum()
        np.testing.assert_allclose(analytic, (plus - minus) / (2 * step), atol=1e-8)


def test_race_interaction_preserves_the_context_magnitude():
    panel = _panel()
    horse = panel.rows.horse_number.to_numpy(float)
    scale = np.array([0.25, 0.5, 2.0])
    unit = ordinal._interaction(panel, horse, np.ones_like(scale))
    actual = ordinal._interaction(panel, horse, scale)
    np.testing.assert_allclose(actual, unit * scale[panel.races])
    np.testing.assert_allclose(np.add.reduceat(actual, panel.starts), 0.0)
