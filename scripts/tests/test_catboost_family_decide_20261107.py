"""Alternative candidates have independent fixed gates, never a conjunction."""
import importlib.util
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "roi_explore/catboost_family_20261107/decide.py"
spec = importlib.util.spec_from_file_location("catboost_decide_test", P)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def reports():
    accuracy = {"contrasts": {n: {"differences": {"winner_nll": -.01, "win_ece": 0., "implied_top2_logloss": 0., "implied_top3_logloss": 0.},
        "nll_difference_family95_ci": [-.02, -.001]} for n in M.CONTRASTS}}
    contrasts = {n: {"roi_difference": .1, "profit_difference_yen": 100.,
        "roi_difference_family95_ci": [.01, .2], "profit_difference_per_race_family95_ci": [.001, .1]} for n in M.CONTRASTS}
    long = {"accuracy": accuracy, "policies": {"budget1000": {"contrasts": contrasts}}}
    replay = {"cohorts": {"judged389": {"accuracy": accuracy, "policies": {"flat100": {"contrasts": contrasts,
        "arms": {"catboost": {"n_bets": 2}, "hybrid": {"n_bets": 3}}}}}}}
    return long, replay


def test_one_alternative_can_pass_when_other_fails_and_neither_can_adopt():
    long, replay = reports()
    long["accuracy"]["contrasts"]["catboost_minus_baseline"]["differences"]["winner_nll"] = .1
    out = M.evaluate(long, replay, True)
    assert out["eligible_any"] and out["support_any"]
    assert not out["candidates"]["catboost_minus_baseline"]["followup_eligible"]
    assert out["candidates"]["hybrid_minus_baseline"]["followup_eligible"]
    assert out["total_new_booster_fits"] == 24 + 1 + 2
    assert not out["can_adopt"] and not out["eligible_for_verdict"]


def test_point_screen_does_not_claim_statistical_support():
    long, replay = reports()
    for n in M.CONTRASTS:
        long["accuracy"]["contrasts"][n]["nll_difference_family95_ci"] = [-.1, .1]
        long["policies"]["budget1000"]["contrasts"][n]["roi_difference_family95_ci"] = [-.1, .3]
    out = M.evaluate(long, replay, True)
    assert out["eligible_any"] and not out["support_any"]


def test_independent_failure_and_no_bets_block_followup():
    long, replay = reports()
    assert not M.evaluate(long, replay, False)["eligible_any"]
    replay["cohorts"]["judged389"]["policies"]["flat100"]["arms"]["catboost"]["n_bets"] = 0
    replay["cohorts"]["judged389"]["policies"]["flat100"]["arms"]["hybrid"]["n_bets"] = 0
    assert not M.evaluate(long, replay, True)["eligible_any"]
