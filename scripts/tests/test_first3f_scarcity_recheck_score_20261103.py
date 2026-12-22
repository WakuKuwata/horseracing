from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FILE = Path(__file__).parents[1] / "roi_explore/first3f_scarcity_recheck_20261103/score.py"
spec = importlib.util.spec_from_file_location("scarcity_recheck_score", FILE)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def fixture():
    return pd.DataFrame({"race_id": ["202605010101"] * 3, "race_date": ["2026-01-04"] * 3,
                         "horse_id": ["a", "b", "c"], "horse_number": [1, 2, 3],
                         "complete_results": [True] * 3, "eligible": [True] * 3,
                         "y_win": [1, 0, 0], "y_top2": [1, 1, 0], "y_top3": [1, 1, 1],
                         "p_win": [.6, .3, .1], "p_top2": [.9, .8, .3], "p_top3": [1., 1., 1.]})


def test_metrics_binary_loss_and_winner_nll():
    frame = fixture()
    result, winners = score.metrics(frame)
    assert result["winner_nll"] == pytest.approx(-np.log(.6))
    assert result["heads"]["top2"]["logloss"] == pytest.approx((-np.log(.9)-np.log(.8)-np.log(.7))/3)
    assert result["heads"]["top3"]["logloss"] < 1e-14
    assert len(winners) == 1


def test_deadheat_only_excluded_from_winner_nll():
    f = fixture()
    tied = f.copy()
    tied["race_id"] = "202605010102"
    tied["eligible"] = False
    tied["y_win"] = [1, 1, 0]
    result, _ = score.metrics(pd.concat([f, tied], ignore_index=True))
    assert result["n_eligible_races"] == 1
    assert result["n_complete_rows"] == 6


def test_incomplete_race_excluded_from_all_labels():
    f = fixture()
    partial = f.copy()
    partial["race_id"] = "202605010102"
    partial["eligible"] = False
    partial["complete_results"] = False
    result, _ = score.metrics(pd.concat([f, partial], ignore_index=True))
    assert result["n_started_rows"] == 6
    assert result["n_complete_rows"] == 3
    assert result["n_eligible_races"] == 1


@pytest.mark.parametrize("kind", ["duplicate", "sum", "monotonic", "nonfinite", "false_eligible"])
def test_rejects_bad_predictions(kind):
    f = fixture()
    if kind == "duplicate":
        f.loc[1, "horse_id"] = "a"
    elif kind == "sum":
        f.loc[0, "p_win"] = .5
    elif kind == "monotonic":
        f.loc[0, "p_top2"] = .2
    elif kind == "nonfinite":
        f.loc[0, "p_win"] = np.nan
    else:
        f["eligible"] = False
    with pytest.raises(ValueError):
        score.validate(f)


def test_pair_rejects_different_labels():
    a, b = fixture(), fixture()
    b.loc[1, "y_top2"] = 0
    with pytest.raises(ValueError, match="population/labels"):
        score.paired(a, b)


def test_identity_pair_and_seed_loss_aggregation():
    p, d = score.paired(fixture(), fixture())
    assert p["winner_nll_difference"] == 0
    assert p["win_ece_difference"] == 0
    frames = {s: d.copy() for s in score.SEEDS}
    frames[43]["diff"] = .03
    out = score.mean_seed_diffs(frames)
    assert len(out) == 1 and out["diff"].iloc[0] == pytest.approx(.01)
    with pytest.raises(ValueError, match="grid"):
        score.mean_seed_diffs({42: d})


def test_any_failed_quality_guard_stops_continuation():
    good = {"nll": {"difference": -.003, "ci9875": [-.004, -.001]},
            "mean_seed_quality": {"top2_logloss_difference": .0004, "top3_logloss_difference": .0004, "win_ece_difference": .0009},
            "by_year": {str(y): {"nll": {"difference": -.001}} for y in score.YEARS}}
    data = {"scarce": good, "natural": {"nll": {"difference": .001}}}
    assert score.decision(data)["all_conditions_pass"]
    good["mean_seed_quality"]["win_ece_difference"] = .0011
    result = score.decision(data)
    assert result["research_continuation"] == "STOP" and result["can_adopt"] is False


def test_missing_deadheat_sample_is_not_hidden_by_identical_winners():
    f = fixture()
    tied = f.copy()
    tied["race_id"] = "202605010102"
    tied["eligible"] = False
    tied["y_win"] = [1, 1, 0]
    expected = score.validate(pd.concat([f, tied], ignore_index=True))
    changed = score.validate(f)
    assert len(score.metrics(expected)[1]) == len(score.metrics(changed)[1]) == 1
    with pytest.raises(ValueError, match="Full started population"):
        score.require_same_population(changed, expected[score.META])


def test_ece_pools_years_before_binning_and_keeps_ties_together():
    a = fixture().iloc[:2].copy()
    a["race_id"] = "202005010101"
    a["race_date"] = "2020-01-05"
    a["p_win"] = [.8, .2]
    a["p_top2"] = [1., 1.]
    a["p_top3"] = [1., 1.]
    a["y_top2"] = [1, 1]
    a["y_top3"] = [1, 1]
    b = a.copy()
    b["race_id"] = "202105010101"
    b["race_date"] = "2021-01-05"
    b["y_win"] = [0, 1]
    pooled = score.metrics(pd.concat([a, b], ignore_index=True))[0]["heads"]["win"]["ece"]
    yearly_average = np.mean([score.metrics(t)[0]["heads"]["win"]["ece"]["ece"] for t in [a, b]])
    assert pooled["ece"] == pytest.approx(.3)
    assert pooled["bin_counts"] == [2, 2]
    assert yearly_average == pytest.approx(.5)
