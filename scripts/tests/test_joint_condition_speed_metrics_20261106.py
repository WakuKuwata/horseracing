"""Fixed policy arithmetic, probability diagnostics, and bootstrap failure behavior."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1] / "roi_explore/joint_condition_speed_20261106/metrics.py"
)
spec = importlib.util.spec_from_file_location("test_joint_condition_speed_metrics", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frame():
    return pd.DataFrame(
        {
            "race_id": ["r1"] * 3 + ["r2"] * 3,
            "horse_id": ["a", "b", "c"] * 2,
            "horse_number": [1, 2, 3] * 2,
            "race_date": ["2020-01-01"] * 3 + ["2020-01-02"] * 3,
            "y_win": [1, 0, 0] * 2,
            "y_top2": [1, 1, 0] * 2,
            "y_top3": [1, 1, 1] * 2,
            "complete_results": [True] * 6,
            "control_p": [0.5, 0.3, 0.2] * 2,
            "variant_p": [0.6, 0.25, 0.15] * 2,
            "static_p": [0.55, 0.3, 0.15] * 2,
            "odds": [3.0, 2.0, 10.0] * 2,
            "payout_yen": [300.0, 0.0, 0.0] * 2,
        }
    )


def test_normalize_is_whole_field_and_preserves_input_order():
    np.testing.assert_allclose(
        M.normalize([0.2, 0.2, 0.8, 0.6], ["r1", "r2", "r1", "r2"]),
        [0.2, 0.25, 0.8, 0.75],
    )
    with pytest.raises(ValueError):
        M.normalize([np.nan], ["r"])


def test_strict_threshold_budget_floor_and_cash():
    d = frame().iloc[:3].reset_index(drop=True)
    p = np.array([0.6, 0.2, 0.2])
    d.loc[0, "odds"] = 2.0
    # Horse1 exactly 1.2 is excluded. Only horse3 -> full1000.
    np.testing.assert_array_equal(M.select_stakes(d, p, "budget1000"), [0, 0, 1000])
    d["odds"] = 10.0
    np.testing.assert_array_equal(M.select_stakes(d, p, "budget1000"), [300, 300, 300])
    np.testing.assert_array_equal(M.select_stakes(d, p, "flat100"), [100, 100, 100])


def test_budget_ties_choose_horse_number_then_id_and_cap10():
    d = pd.DataFrame(
        {
            "race_id": ["r"] * 12,
            "horse_id": [f"h{i:02}" for i in range(12)],
            "horse_number": list(reversed(range(1, 13))),
            "odds": [20.0] * 12,
        }
    )
    actual = M.select_stakes(d, np.full(12, 0.1), "budget1000")
    np.testing.assert_array_equal(actual, [0, 0] + [100] * 10)
    assert M.select_stakes(d, np.full(12, 0.1), "flat100").sum() == 1200


def test_quality_uses_official_teacher_not_placeholder_won():
    d = frame()
    d["won"] = False
    q = M.quality(d, d.control_p)
    assert q["winner_nll"] == pytest.approx(-np.log(0.5))
    assert q["win_brier"] == pytest.approx((0.5**2 + 0.3**2 + 0.2**2) / 3)
    assert q["win_binary_logloss"] == pytest.approx(
        -(np.log(0.5) + np.log(0.7) + np.log(0.8)) / 3
    )
    assert q["implied_top2_logloss"] is not None
    assert q["implied_top3_logloss"] < 1e-12
    q2 = M.quality(
        d.assign(complete_results=False, y_top2=np.nan, y_top3=np.nan), d.control_p
    )
    assert q2["implied_top2_logloss"] is None and q2["complete_result_rows"] == 0


def test_accounting_uses_official_per100_payout():
    d = frame().iloc[:3].reset_index(drop=True)
    d["won"] = False
    point, ledger, _, _ = M.account(d, d.control_p.to_numpy(), "flat100")
    assert point["n_bets"] == 2 and point["n_hits"] == 1
    assert (
        point["stake_yen"] == 200
        and point["return_yen"] == 300
        and point["profit_yen"] == 100
    )
    assert ledger.loc[1, "stake_yen"] == 0


def test_undefined_bootstrap_roi_never_drops_replicates():
    d = frame()
    d.loc[d.race_id.eq("r2"), "odds"] = 1.0
    report, _ = M.paired_policy(d, "flat100", 200)
    assert report["contrasts"]["variant_minus_control"]["undefined_roi_replicates"] > 0
    assert (
        report["contrasts"]["variant_minus_control"]["roi_difference_family95_ci"] is None
    )
    assert (
        report["contrasts"]["variant_minus_control"]["profit_difference_family95_ci_yen"]
        is not None
    )
    single, _ = M.paired_policy(
        d[d.race_id.eq("r1")].reset_index(drop=True), "flat100", 200
    )
    assert (
        single["contrasts"]["variant_minus_control"]["profit_difference_family95_ci_yen"]
        is None
    )


def test_zero_investment_roi_and_one_day_accuracy_ci_are_null():
    d = frame().iloc[:3].reset_index(drop=True)
    d["odds"] = 1.0
    report, _ = M.paired_policy(d, "budget1000", 200)
    assert report["arms"]["control"]["roi"] is None
    assert report["contrasts"]["variant_minus_control"]["roi_difference"] is None
    assert (
        M.accuracy_pair(d, 200)["contrasts"]["variant_minus_control"][
            "nll_difference_ci95"
        ]
        is None
    )


def test_validation_rejects_partial_head_mass_and_result_inconsistency():
    d = frame()
    M.validate(d)
    d.loc[0, "control_p"] += 1e-7
    with pytest.raises(ValueError, match="normalized"):
        M.validate(d)
    d = frame()
    d.loc[0, "y_win"] = 0
    with pytest.raises(ValueError, match="unique winner"):
        M.validate(d)


def test_two_contrasts_and_family_intervals_are_correct():
    d = frame()
    report = M.accuracy_pair(d, 200)
    assert set(report["contrasts"]) == {"variant_minus_static", "variant_minus_control"}
    for name, (baseline, candidate) in M.CONTRASTS.items():
        delta = (
            report["arms"][candidate]["winner_nll"]
            - report["arms"][baseline]["winner_nll"]
        )
        assert report["contrasts"][name]["differences"]["winner_nll"] == pytest.approx(
            delta
        )
        assert report["contrasts"][name]["nll_difference_ci975"] == pytest.approx(
            [delta, delta]
        )
    q = M.quality(d, d.control_p)
    assert q["implied_top3_brier"] == pytest.approx(0, abs=1e-25)
    assert q["implied_top2_brier"] > 0
    policy, _ = M.paired_policy(d, "flat100", 200)
    assert set(policy["contrasts"]) == set(M.CONTRASTS)
    assert set(policy["by_year"]["2020"]) == set(M.ARMS)
