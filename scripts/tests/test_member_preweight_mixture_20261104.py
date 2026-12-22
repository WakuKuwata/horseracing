import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/member_preweight_calibration_20261104/mixture.py"
spec = importlib.util.spec_from_file_location("member_calibration_mixture_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def materials():
    frame = pd.DataFrame({"race_id": ["202601010101"]*3, "horse_id": ["a", "b", "c"], "race_date": ["2026-01-01"]*3})
    p = np.array([.2, .3, .5])
    fits = {2026: {"lambda2": 1., "lambda3": 1., "n_stage2": 0, "n_stage3": 0, "fallback": True}}
    heads = M.M.native_display(frame.horse_id.tolist(), p, fits[2026])
    for j, h in enumerate(M.HEADS):
        frame[f"control_p_{h}"] = heads[:, j]
    for j in range(6):
        frame[f"control_member_{j}_win"] = p
    candidate = frame[M.KEYS].copy()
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


def test_full_routing_is_bit_exact_even_if_new_preweight_map_changes():
    frame, candidates, correction, betas, fits = materials()
    for c in candidates:
        c["p_win"] = [.1, .1, .8]
    result, _ = M.apply_components(frame, candidates, correction, betas, fits, "full")
    for h in M.HEADS:
        np.testing.assert_array_equal(result[f"control_p_{h}"], result[f"candidate_p_{h}"])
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
