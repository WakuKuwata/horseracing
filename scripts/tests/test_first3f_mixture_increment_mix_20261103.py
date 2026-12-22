"""Pure correction/display tests; no actual model prediction or learning."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/first3f_mixture_increment_20261103/mixture.py"
spec = importlib.util.spec_from_file_location("test_mixture136_increment", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def correction():
    return pd.DataFrame({"race_id": ["r"]*3, "horse_id": ["a", "b", "c"],
        "race_date": ["2026-01-01"]*3, "gap_log": [1., 2., np.nan],
        "prior_gap_log": [np.nan, 1., 3.], "female_sin": [.2, 0., .5], "female_cos": [-.1, 0., .3]})


@pytest.mark.parametrize("joint,beta", [(True, [.1, -.02, .04, -.05, .2]), (False, [.1])])
def test_fast_correct_win_matches_existing_original_whole_head_function(joint, beta):
    frame, p = correction(), [.2, .3, .5]
    terms = M.mc.JOINT_TERMS if joint else ["gap_log"]
    expected = M.mc.correct_member_predictions(["a", "b", "c"], p, frame, terms, beta)
    np.testing.assert_array_equal(M.correct_win(p, frame, beta, joint), [expected[k].win for k in ("a", "b", "c")])


def test_centered_logp_is_candidate_own_value():
    frame = correction()
    beta = [0., 0., 0., 0., .5]
    a = M.correct_win([.2, .3, .5], frame, beta, True)
    b = M.correct_win([.5, .3, .2], frame, beta, True)
    np.testing.assert_array_equal(a, b[::-1])
    assert not np.array_equal(a, b)


def test_native_display_retains_mixture_win_and_uses_same_lambda():
    ids, p = ["a", "b", "c"], np.array([.2, .3, .5])
    fits = {"lambda2": .8, "lambda3": .7, "n_stage2": 300, "n_stage3": 300, "fallback": False}
    expected = M.assemble_predictions(ids, p, eps=0., stage_discount=M.StageDiscount(.8, .7, 300, 300, False))
    actual = M.native_display(ids, p, fits)
    np.testing.assert_array_equal(actual[:, 0], p)
    np.testing.assert_array_equal(actual[:, 1:], [[expected[h].top2, expected[h].top3] for h in ids])


def test_fixed_six_order_and_only_joint_substitution():
    frame = correction()
    coefficients = {m: {"2026": [0.]*5 if m.startswith("joint") else [0.]} for m in M.MEMBERS}
    members = np.array([[.2, .3, .5]]*6)
    lambdas = {"lambda2": 1., "lambda3": 1., "n_stage2": 0, "n_stage3": 0, "fallback": True}
    baseline, c0 = M.mix_race(["a", "b", "c"], frame, members, coefficients, 2026, lambdas)
    candidate_members = members.copy()
    candidate_members[:3] = [.4, .3, .3]
    candidate, c1 = M.mix_race(["a", "b", "c"], frame, candidate_members, coefficients, 2026, lambdas)
    np.testing.assert_array_equal(c0[3:], c1[3:])
    np.testing.assert_allclose(candidate[:, 0]-baseline[:, 0], [.1, 0., -.1], atol=1e-16)
    assert M.MEMBERS == ("joint-42", "joint-43", "joint-44", "anchor-42", "anchor-43", "anchor-44")


def stage_rows():
    return [{"year": y, "lambda2": 1., "lambda3": 1., "fallback": y == 2020,
             "fit_through": None if y == 2020 else f"{y-1}-12-31"} for y in range(2020, 2027)]


def test_lambda_future_and_nonfallback_start_rejected():
    rows = stage_rows()
    assert len(M.stage_fits({"regimes": {"full": {"annual_stage_fits": rows}}}, "full")) == 7
    rows[-1]["fit_through"] = "2026-01-01"
    with pytest.raises(ValueError, match="strictly past"):
        M.stage_fits({"regimes": {"full": {"annual_stage_fits": rows}}}, "full")
    rows = stage_rows()
    rows[0]["fallback"] = False
    with pytest.raises(ValueError, match="2020"):
        M.stage_fits({"regimes": {"full": {"annual_stage_fits": rows}}}, "full")


def test_paths_cover_snapshot_coefficients_lambdas_and_anchor_caches():
    paths = M.input_paths()
    assert M.SNAPSHOT in paths and M.WALK / "run-freeze.json" in paths
    assert M.TOPK / "summary.json" in paths
    assert len([p for p in paths if p.name.startswith("anchor-") and p.suffix == ".pkl"]) == 21
    assert len([p for p in paths if p.name == "coefficients.json"]) == 6


def test_cache_extra_horse_or_race_cannot_be_silently_ignored():
    reference = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["a", "b"]})
    M.validate_cache_fields(reference, {"r": {"a": (), "b": ()}})
    with pytest.raises(ValueError, match="complete started field"):
        M.validate_cache_fields(reference, {"r": {"a": (), "b": (), "extra": ()}})
    with pytest.raises(ValueError, match="race coverage"):
        M.validate_cache_fields(reference, {"r": {"a": (), "b": ()}, "extra": {}})


def test_coefficient_source_values_and_past_cutoff():
    expected = {str(y): [.1] for y in M.F.YEARS}
    table = {"training_seed": 42, "gammas": {str(y): .1 for y in M.F.YEARS},
             "fit_diagnostics": [{"eval_year": y, "fit_last_day": f"{y-1}-12-31"} for y in M.F.YEARS]}
    M.validate_coefficient_table(table, "anchor-42", expected)
    table["fit_diagnostics"][-1]["fit_last_day"] = "2026-01-01"
    with pytest.raises(ValueError, match="strictly past"):
        M.validate_coefficient_table(table, "anchor-42", expected)
    table["fit_diagnostics"][-1]["fit_last_day"] = "2025-12-31"
    table["gammas"]["2026"] = .2
    with pytest.raises(ValueError, match="frozen source"):
        M.validate_coefficient_table(table, "anchor-42", expected)
