"""Point eligibility, statistical support and adoption are distinct decisions."""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "roi_explore/joint_condition_speed_20261106/decide.py"
spec = importlib.util.spec_from_file_location("joint_condition_decide_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def reports():
    long = {"accuracy": {"contrasts": {}}, "policies": {"budget1000": {"contrasts": {}}}}
    recent = {"accuracy": {"contrasts": {}}, "policies": {"flat100": {"contrasts": {}, "arms": {"variant": {"n_bets": 5}}}}}
    for name in M.CONTRASTS:
        long["accuracy"]["contrasts"][name] = {"differences": {"winner_nll": -.001, "win_ece": .0001,
            "implied_top2_logloss": -.0001, "implied_top3_logloss": -.0001},
            "nll_difference_family95_ci": [-.002, -.0001]}
        long["policies"]["budget1000"]["contrasts"][name] = {"roi_difference": .1,
            "profit_difference_yen": 1000, "roi_difference_family95_ci": [-.05, .2],
            "profit_difference_per_race_family95_ci": [-1., 2.]}
        recent["accuracy"]["contrasts"][name] = {"differences": {"winner_nll": -.001}}
        recent["policies"]["flat100"]["contrasts"][name] = {"profit_difference_yen": 0,
            "roi_difference_family95_ci": [-.1, .1], "profit_difference_per_race_family95_ci": [-1., 1.]}
    return long, {"cohorts": {"judged389": recent, "nearpost21": {"too_small_for_decision": True}}}


def test_point_qualification_is_not_statistical_roi_support_or_adoption():
    result = M.evaluate(*reports(), True)
    assert result["followup_eligible"]
    assert not result["joint_accuracy_roi_supported"]
    assert not result["can_adopt"] and not result["eligible_for_verdict"]
    assert result["extension_fits_executed"] == 0
    assert result["total_new_booster_fits"] == 24+1+1


def test_large_profit_does_not_override_worse_nll_or_topk_guard():
    long, replay = reports()
    name = M.CONTRASTS[0]
    long["accuracy"]["contrasts"][name]["differences"]["winner_nll"] = .0001
    result = M.evaluate(long, replay, True)
    assert not result["followup_eligible"]
    assert not result["contrasts"][name]["accuracy_supported"]
    long, replay = reports()
    long["accuracy"]["contrasts"][name]["differences"]["implied_top3_logloss"] = .0006
    assert not M.evaluate(long, replay, True)["followup_eligible"]


def test_independent_pass_and_both_comparisons_required():
    long, replay = reports()
    assert not M.evaluate(long, replay, False)["followup_eligible"]
    for name in M.CONTRASTS:
        long["policies"]["budget1000"]["contrasts"][name].update(
            roi_difference_family95_ci=[.01, .2], profit_difference_per_race_family95_ci=[.1, 2.])
    assert M.evaluate(long, replay, True)["joint_accuracy_roi_supported"]
    assert not M.evaluate(long, replay, False)["joint_accuracy_roi_supported"]


def test_nearpost_small_sample_cannot_rescue_judgement_loss():
    long, replay = reports()
    replay["cohorts"]["judged389"]["policies"]["flat100"]["contrasts"][M.CONTRASTS[0]]["profit_difference_yen"] = -100
    replay["cohorts"]["nearpost21"] = {"profit_difference": 999999}
    assert not M.evaluate(long, replay, True)["followup_eligible"]
