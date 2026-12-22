"""Contracts that distinguish the canonical U from seed selection and head averaging."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/heterogeneous_mixture_20261105/prepare.py"
spec = importlib.util.spec_from_file_location("heterogeneous_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    frame = pd.DataFrame({"race_id": ["202601010101"]*3, "horse_id": ["a", "b", "c"],
                          "race_date": ["2026-01-01"]*3, "horse_number": [1, 2, 3]})
    fit = {"lambda2": 1., "lambda3": 1., "n_stage2": 0, "n_stage3": 0, "fallback": True}
    lambdas = {2026: fit}
    control = np.array([.2, .3, .5])
    heads = P.M.native_display(frame.horse_id.tolist(), control, fit)
    for j, head in enumerate(P.HEADS):
        frame[f"control_p_{head}"] = heads[:, j]
    for j in range(6):
        frame[f"control_member_{j}_win"] = control
    corr = frame[P.KEYS+["race_date"]].copy()
    for column in P.M.mc.INPUT_TERMS:
        corr[column] = 0.
    coefficients = {f"joint-{s}": {"2026": [0., 0., 0., 0., .2 if s == 42 else .9]} for s in P.SEEDS}
    raw_values = np.array([[[.4, .3, .3], [.3, .6, .1], [.1, .4, .5]],
                           [[.6, .2, .2], [.2, .5, .3], [.5, .2, .3]]])
    predictions = {}
    for b, branch in enumerate(P.BRANCHES):
        for s, seed in enumerate(P.SEEDS):
            row = P.M.native_display(frame.horse_id.tolist(), raw_values[b, s], fit)
            predictions[(branch, seed, 2026)] = {
                regime: {"202601010101": {h: tuple(v) for h, v in zip(frame.horse_id, row, strict=True)}}
                for regime in P.CONFIG["regimes"]}
    return frame, predictions, corr, coefficients, lambdas, raw_values


@pytest.mark.parametrize("regime", ["full", "preweight"])
def test_all_seed_probabilities_use_joint42_then_mix_before_display(regime):
    frame, predictions, corr, beta, lambdas, raw = materials()
    result, error = P.apply_candidates(frame, predictions, corr, beta, lambdas, regime)
    corrected = raw**1.2
    corrected /= corrected.sum(axis=2, keepdims=True)
    expected = .75*np.array([.2, .3, .5]) + .125*corrected[0].mean(axis=0) + .125*corrected[1].mean(axis=0)
    np.testing.assert_allclose(result.candidate_p_win, expected, atol=1e-15, rtol=0)
    display = P.M.native_display(frame.horse_id.tolist(), expected, lambdas[2026])
    np.testing.assert_allclose(result[[f"candidate_p_{h}" for h in P.HEADS]], display, atol=1e-15, rtol=0)
    for j in range(6):
        np.testing.assert_allclose(result[f"added_member_{j}_corrected_win"], corrected.reshape(6, 3)[j], atol=1e-15)
        np.testing.assert_array_equal(result[f"added_member_{j}_raw_win"], raw.reshape(6, 3)[j])
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
    assert error < 1e-15


def test_pooled_probability_is_not_average_of_seed_losses_or_equal12():
    control = np.array([.2, .3, .5])
    _, _, _, _, _, raw = materials()
    u = P.combine_win(control, raw)
    separate = .75*control + .125*raw[0] + .125*raw[1]
    assert -np.log(u[0]) != pytest.approx(-np.log(separate[:, 0]).mean(), abs=1e-8)
    assert not np.allclose(u, .5*control+.25*raw[0].mean(axis=0)+.25*raw[1].mean(axis=0))


def test_slot_and_seed_order_do_not_select_a_seed():
    _, _, _, _, _, raw = materials()
    control = np.array([.2, .3, .5])
    np.testing.assert_allclose(P.combine_win(control, raw), P.combine_win(control, raw[::-1, ::-1]), atol=1e-16)
    with pytest.raises(ValueError, match="complete3seed"):
        P.combine_win(control, raw[:, :2])


@pytest.mark.parametrize("change", ["missing_horse", "extra_race", "invalid_probability"])
def test_full_field_and_probability_validation_rejects_partial_inputs(change):
    frame, predictions, corr, beta, lambdas, _ = materials()
    target = predictions[(P.BRANCHES[0], 42, 2026)]["preweight"]
    if change == "missing_horse":
        del target["202601010101"]["a"]
    elif change == "extra_race":
        target["202601010102"] = target["202601010101"]
    else:
        target["202601010101"]["a"] = (.9, .5, .8)
    with pytest.raises(ValueError, match="field|population|probability"):
        P.apply_candidates(frame, predictions, corr, beta, lambdas, "preweight")


def test_original_control_corruption_and_date_mismatch_are_not_hidden():
    frame, predictions, corr, beta, lambdas, _ = materials()
    frame.loc[0, "control_p_win"] += .001
    with pytest.raises(ValueError, match="parity"):
        P.apply_candidates(frame, predictions, corr, beta, lambdas, "preweight")
    frame, predictions, corr, beta, lambdas, _ = materials()
    corr.loc[0, "race_date"] = "2026-01-02"
    with pytest.raises(ValueError, match="date"):
        P.apply_candidates(frame, predictions, corr, beta, lambdas, "preweight")


def test_explicit_regime_and_unique_correction_key_required():
    frame, predictions, corr, beta, lambdas, _ = materials()
    with pytest.raises(ValueError, match="regime"):
        P.apply_candidates(frame, predictions, corr, beta, lambdas, "infer-from-values")
    with pytest.raises(ValueError, match="Duplicate correction"):
        P.apply_candidates(frame, predictions, pd.concat([corr, corr.iloc[:1]]), beta, lambdas, "full")
