import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_mixture_20261105/mixture.py"
spec = importlib.util.spec_from_file_location("track_variant_mixture_mix_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def materials():
    frame = pd.DataFrame({"race_id": ["202601010101"]*3, "horse_id": ["a", "b", "c"], "race_date": ["2026-01-01"]*3})
    frame["horse_number"] = [1, 2, 3]
    frame["eligible"] = True
    frame["complete_results"] = True
    frame["y_win"], frame["y_top2"], frame["y_top3"] = [1, 0, 0], [1, 1, 0], [1, 1, 1]
    p = np.array([.2, .3, .5])
    fits = {2026: {"lambda2": 1., "lambda3": 1., "n_stage2": 0, "n_stage3": 0, "fallback": True}}
    heads = M.M.native_display(frame.horse_id.tolist(), p, fits[2026])
    for j, h in enumerate(M.HEADS):
        frame[f"control_p_{h}"] = heads[:, j]
    for j in range(6):
        frame[f"control_member_{j}_win"] = p
    candidate = frame[M.KEYS+["race_date", "horse_number", "eligible", "complete_results", "y_win", "y_top2", "y_top3"]].copy()
    candidate["p_win"] = [.4, .3, .3]
    correction = frame[M.KEYS+["race_date"]].copy()
    for col in M.M.mc.INPUT_TERMS:
        correction[col] = 0.
    betas = {f"joint-{s}": {"2026": [0.]*5} for s in M.F.SEEDS}
    return frame, [candidate.copy() for _ in range(3)], correction, betas, fits


def test_only_three_joint_members_change_and_original_metadata_remains_exact():
    frame, candidates, correction, betas, fits = materials()
    result, error = M.apply_components(frame, candidates, correction, betas, fits, "preweight")
    np.testing.assert_allclose(result.candidate_p_win, [.3, .3, .4], atol=1e-15)
    for j in range(3, 6):
        np.testing.assert_array_equal(result[f"candidate_member_{j}_win"], result[f"control_member_{j}_win"])
    pd.testing.assert_frame_equal(result[frame.columns], frame)
    assert error <= 1e-15


def test_full_also_replaces_joint_models_and_preserves_anchor():
    frame, candidates, correction, betas, fits = materials()
    result, _ = M.apply_components(frame, candidates, correction, betas, fits, "full")
    np.testing.assert_allclose(result.candidate_p_win, [.3, .3, .4], atol=1e-15)
    assert not np.array_equal(result.control_p_win, result.candidate_p_win)
    for j in range(3, 6):
        np.testing.assert_array_equal(result[f"candidate_member_{j}_win"], frame[f"control_member_{j}_win"])
    with pytest.raises(ValueError, match="Explicit"):
        M.apply_components(frame, candidates, correction, betas, fits, "infer-from-values")


def test_partial_extra_and_duplicate_candidate_fields_rejected():
    frame, candidates, correction, betas, fits = materials()
    candidates[0] = candidates[0].iloc[:-1]
    with pytest.raises(ValueError, match="exact full"):
        M.apply_components(frame, candidates, correction, betas, fits, "preweight")


def test_invalid_original_components_cannot_be_hidden_by_candidate():
    frame, candidates, correction, betas, fits = materials()
    frame.loc[0, "control_p_win"] += .001
    with pytest.raises(ValueError, match="baseline"):
        M.apply_components(frame, candidates, correction, betas, fits, "preweight")


def test_candidate_results_cannot_change_baseline_population():
    frame, candidates, correction, betas, fits = materials()
    frame["y_win"] = [1, 0, 0]
    for c in candidates:
        c["y_win"] = [0, 1, 0]
    with pytest.raises(ValueError, match="label mismatch"):
        M.apply_components(frame, candidates, correction, betas, fits, "full")


def test_missing_population_metadata_is_rejected():
    frame, candidates, correction, betas, fits = materials()
    candidates[0] = candidates[0].drop(columns="complete_results")
    with pytest.raises(ValueError, match="metadata missing"):
        M.apply_components(frame, candidates, correction, betas, fits, "full")


def test_neutral_candidate_is_exact_original_mix_in_both_regimes():
    frame, candidates, correction, betas, fits = materials()
    for candidate in candidates:
        candidate["p_win"] = frame.control_p_win
    mean = frame[[f"control_member_{j}_win" for j in range(6)]].to_numpy().mean(axis=1)
    original = M.M.native_display(frame.horse_id.tolist(), mean, fits[2026])
    for j, head in enumerate(M.HEADS):
        frame[f"control_p_{head}"] = original[:, j]
    for regime in ("preweight", "full"):
        result, _ = M.apply_components(frame, candidates, correction, betas, fits, regime)
        for head in M.HEADS:
            np.testing.assert_array_equal(result[f"candidate_p_{head}"], frame[f"control_p_{head}"])


def test_original_temperature_coefficient_uses_candidate_own_logp():
    frame, candidates, correction, betas, fits = materials()
    for seed in M.F.SEEDS:
        betas[f"joint-{seed}"]["2026"][-1] = .5
    result, _ = M.apply_components(frame, candidates, correction, betas, fits, "preweight")
    native = candidates[0].p_win.to_numpy() ** 1.5
    native /= native.sum()
    expected = (frame.control_p_win.to_numpy() + native) / 2
    np.testing.assert_allclose(result.candidate_p_win, expected, atol=1e-15)
    for member in range(3):
        np.testing.assert_allclose(result[f"candidate_member_{member}_win"], native, atol=1e-15)


def test_duplicate_or_missing_correction_keys_rejected():
    frame, candidates, correction, betas, fits = materials()
    for bad in (pd.concat([correction, correction.iloc[:1]]), correction.iloc[:-1]):
        with pytest.raises(ValueError, match="Correction inputs"):
            M.apply_components(frame, candidates, bad, betas, fits, "preweight")
