"""Changing the downstream model changes the estimand, not the purchase policy."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_stack_refit_20261105/score.py"
spec = importlib.util.spec_from_file_location("vstack_score_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def fields():
    frame = pd.DataFrame({"race_id": ["202206010101"]*3, "horse_id": ["a", "b", "c"],
        "race_date": ["2022-01-05"]*3, "horse_number": [1, 2, 3], "year": 2022,
        "eligible": True, "complete_results": True, "y_win": [1, 0, 0], "y_top2": [1, 1, 0],
        "y_top3": [1, 1, 1], "odds": [2.5, 4., 8.], "payout_yen": [250, 0, 0],
        "q": [.5, .3, .2], "p_mev": [.4, .35, .25]})
    for arm, p in (("control", [.5, .3, .2]), ("transfer", [.45, .35, .2]), ("variant", [.48, .32, .2])):
        frame[f"stack_{arm}_win"] = p
        frame[f"stack_{arm}_top2"] = [.8, .7, .5]
        frame[f"stack_{arm}_top3"] = 1.
    return frame


@pytest.mark.parametrize("contrast,reference", list(M.CONTRASTS.items()))
def test_each_contrast_uses_its_registered_reference_without_overwriting_inputs(contrast, reference):
    original = fields()
    old = original.copy()
    paired = M.pair_frame(original, contrast)
    np.testing.assert_array_equal(paired.control_p_win, original[f"stack_{reference}_win"])
    np.testing.assert_array_equal(paired.candidate_p_win, original.stack_variant_win)
    assert paired.reference_arm.eq(reference).all()
    pd.testing.assert_frame_equal(original, old, check_exact=True)


def test_unregistered_contrast_fails_closed():
    with pytest.raises(ValueError, match="Unregistered"):
        M.pair_frame(fields(), "choose_better")


def reports():
    accuracy = {"preweight": {}}
    roi = {"closing": {"preweight": {}}, "quote": {"preweight": {}}}
    for contrast in M.CONTRASTS:
        accuracy["preweight"][contrast] = {"primary": {"differences": {"winner_nll": -.001,
            "top2_logloss": -.0001, "top3_logloss": -.0001, "win_ece": 0.},
            "nll_bootstrap": {"ci_high": -.0001}}}
        for kind in roi:
            roi[kind]["preweight"][contrast] = {"ev1_flat100cap10": {"candidate_minus_control": {
                "roi": .01, "profit_yen": 100, "roi_ci9875": [.001, .02],
                "profit_per_common_race_ci9875": [.01, .1]}}}
    return accuracy, roi


def test_positive_point_estimates_do_not_replace_both_supported_contrasts():
    accuracy, roi = reports()
    roi["closing"]["preweight"]["refit_minus_transfer"]["ev1_flat100cap10"]["candidate_minus_control"]["roi_ci9875"] = [-.01, .02]
    result = M.evaluate(accuracy, roi)
    assert result["contrasts"]["refit_minus_transfer"]["historical_roi_point_improvement"]
    assert not result["joint_accuracy_roi_supported_before_independent_audit"]
    assert not result["can_adopt"] and result["extension_fits"] == 0


def test_finite_study_never_adopts_even_when_all_statistics_pass():
    result = M.evaluate(*reports())
    assert result["joint_accuracy_roi_supported_before_independent_audit"]
    assert result["finite_preregistered_main_coefficient_fits"] == 25
    assert not result["can_adopt"] and not result["eligible_for_verdict"]


def test_new_quote_endpoint_does_not_reuse_known_ability_only_gate():
    accuracy, roi = reports()
    d = roi["quote"]["preweight"]["refit_minus_transfer"]["ev1_flat100cap10"]["candidate_minus_control"]
    d.update(roi=-.01, profit_yen=-100, roi_ci9875=[-.02, .01], profit_per_common_race_ci9875=[-.1, .01])
    result = M.evaluate(accuracy, roi)
    assert not result["contrasts"]["refit_minus_transfer"]["quote_roi_point_improvement"]
    assert result["joint_accuracy_roi_supported_before_independent_audit"]


def test_future_coefficients_and_unspecified_regime_are_rejected():
    frame = fields()
    co = {"2022": {"plus_prediction": {"fit_through": "2022-01-01", "converged": True,
        "coefficients": {"q": 1., "p_mev": 0., "p_pred_preweight": 0.}}}}
    with pytest.raises(ValueError, match="future"):
        M.apply_coefficients(frame, frame.stack_variant_win, co, "preweight")
    with pytest.raises(ValueError, match="Explicit"):
        M.apply_coefficients(frame, frame.stack_variant_win, co, "guess")


def test_parity_reorders_by_full_identity_and_demands_exact_tickets():
    f = fields()
    f["control_roi_p"] = f.stack_control_win
    f["control_stake_yen"], f["control_return_yen"] = [100, 0, 100], [250., 0., 0.]
    old = f.rename(columns={c: c.replace("control_", "candidate_") for c in f if c.startswith("control_")}).iloc[::-1]
    assert M.assert_ledger_parity(f, old, "candidate", probability_atol=1e-12) == 0.
    changed = old.copy()
    changed.loc[0, "candidate_stake_yen"] = 0
    with pytest.raises(AssertionError):
        M.assert_ledger_parity(f, changed, "candidate", probability_atol=1e-12)
