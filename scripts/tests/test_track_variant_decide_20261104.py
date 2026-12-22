from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = spec_from_file_location("tested_speed_decide", ROOT / "scripts/roi_explore/track_variant_20261104/decide.py")
D = module_from_spec(spec)
spec.loader.exec_module(D)


def fixture():
    accuracy = {"contrasts": {n: {"differences": {"winner_nll": -.01, "win_ece": 0.},
                    "nll_difference_family95_ci": [-.02, -.001]} for n in D.CONTRASTS}}
    policy = {"contrasts": {n: {"roi_difference": .1, "profit_difference_yen": 1000,
                    "roi_difference_family95_ci": [.01, .2], "profit_difference_per_race_family95_ci": [1., 5.],
                    "profit_difference_family95_ci_yen": [100., 5000.]} for n in D.CONTRASTS},
                    "arms": {"variant": {"n_bets": 10}}}
    long = {"accuracy": deepcopy(accuracy), "policies": {"budget1000": deepcopy(policy)}}
    replay = {"cohorts": {"judged389": {"accuracy": accuracy, "policies": {"flat100": policy}}}}
    return long, replay


def test_both_contrasts_and_independent_audit_required():
    long, replay = fixture()
    assert D.evaluate(long, replay, True)["extension_allowed"]
    assert not D.evaluate(long, replay, False)["extension_allowed"]
    long["accuracy"]["contrasts"]["variant_minus_static"]["differences"]["winner_nll"] = .001
    result = D.evaluate(long, replay, True)
    assert not result["extension_allowed"]
    assert result["contrasts"]["variant_minus_control"]["extension_allowed"]


def test_profit_support_uses_per_race_not_total_profit_interval():
    long, replay = fixture()
    long["policies"]["budget1000"]["contrasts"]["variant_minus_control"]["profit_difference_per_race_family95_ci"] = [-1., 5.]
    result = D.evaluate(long, replay, True)
    assert not result["contrasts"]["variant_minus_control"]["historical_roi_supported"]
    assert result["extension_allowed"]  # Point continuation and statistical support are distinct.


def test_null_roi_and_recent_no_bets_are_not_success():
    long, replay = fixture()
    long["policies"]["budget1000"]["contrasts"]["variant_minus_control"]["roi_difference"] = None
    replay["cohorts"]["judged389"]["policies"]["flat100"]["arms"]["variant"]["n_bets"] = 0
    assert not D.evaluate(long, replay, True)["extension_allowed"]
