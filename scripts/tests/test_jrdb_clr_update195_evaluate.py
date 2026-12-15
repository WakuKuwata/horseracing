"""Decision-boundary and temporal evaluation tests; no native model fitting."""
import copy

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_update195 import evaluate as E


def report_fixture():
    def comparison(delta=0.0, raw=True):
        return {"candidate": {"winner_nll": 2.0 + delta}, "delta_nll": delta,
                "raw_quality_pass": raw, "raw_quality": {"primary_reference": {"pass": True}},
                "coverage": 1.0, "sufficient_population": True}
    parts = {f: {"comparisons": {c: comparison(0 if c == "FULL_STD" else -.001)
                                 for c in E.CONFIGS}}
             for f in E.SELECTION_POLICY["folds"]}
    return {"stage": "early", "selection_policy": E.SELECTION_POLICY,
            "by_fold": parts, "comparisons": {
                c: comparison(0 if c == "FULL_STD" else -.001) for c in E.CONFIGS}}


def test_selection_tie_is_conservative_and_deterministic():
    decision = E.selection_from_report(report_fixture())
    assert decision["selected_config"] == "Y7_STD"


@pytest.mark.parametrize("failure", ["one_fold_raw", "pooled_raw", "one_fold_nll", "pooled_nll"])
def test_candidate_must_pass_each_fold_and_pool(failure):
    report = report_fixture()
    for c in E.CONFIGS[1:]:
        if failure == "one_fold_raw":
            report["by_fold"]["h1_2026"]["comparisons"][c]["raw_quality_pass"] = False
        elif failure == "pooled_raw":
            report["comparisons"][c]["raw_quality_pass"] = False
        elif failure == "one_fold_nll":
            report["by_fold"]["h1_2026"]["comparisons"][c]["delta_nll"] = 0
        else:
            report["comparisons"][c]["delta_nll"] = 0
    decision = E.selection_from_report(report)
    assert decision["selected_config"] == "FULL_STD"
    assert decision["reason"] == "CONSERVATIVE_FULL_STD_FALLBACK"


def test_raw_failure_cannot_win_with_better_nll():
    report = report_fixture()
    report["comparisons"]["Y7_STD"]["candidate"]["winner_nll"] = 1.0
    report["by_fold"]["h1_2025"]["comparisons"]["Y7_STD"]["raw_quality_pass"] = False
    assert E.selection_from_report(report)["selected_config"] == "FULL_SMALL"


@pytest.mark.parametrize("stage", ["h2", "latest"])
def test_future_stage_cannot_be_used_for_selection(stage):
    report = report_fixture()
    report["stage"] = stage
    with pytest.raises(ValueError, match="EARLY_REPORT_REQUIRED"):
        E.selection_from_report(report)


def test_early_control_must_reproduce_standard():
    report = report_fixture()
    report["by_fold"]["h1_2025"]["comparisons"]["FULL_STD"]["delta_nll"] = -.001
    with pytest.raises(ValueError, match="NEGATIVE_CONTROL"):
        E.selection_from_report(report)


def test_missing_population_cannot_be_rescued_by_fallback():
    report = report_fixture()
    report["comparisons"]["FULL_STD"]["sufficient_population"] = False
    with pytest.raises(ValueError, match="POPULATION"):
        E.selection_from_report(report)


def test_report_not_mutated_by_selection():
    report = report_fixture()
    before = copy.deepcopy(report)
    E.selection_from_report(report)
    assert report == before


def prediction_frame(races=100, days=20):
    records = []
    base = pd.Timestamp("2026-11-14" if days == 2 else "2025-01-11")
    for race in range(races):
        for number in (1, 2):
            records.append({
                "race_id": f"202505{race//12+1:02d}01{race%12+1:02d}",
                "horse_id": str(2023000000 + race*10+number), "horse_number": number,
                "race_date": base + pd.Timedelta(days=min(days-1, race*days//races)),
                "won": number == 1, "finish_order": number, "result_status": "finished",
                "odds": 1.5 if number == 1 else 3.0, "field_size": 2,
                "p_raw": .65 if number == 1 else .35,
            })
    return pd.DataFrame(records)


def test_identity_is_noninferior_but_not_improvement():
    frame = prediction_frame()
    report = E._score({"FULL_STD": frame, "FROZEN_CLR": frame, "FROZEN_112": frame},
                      ["FULL_STD"], inferential=True)["FULL_STD"]
    assert report["noninferiority_pass"] is True
    assert report["improvement_supported"] is False
    assert report["ordinary_99_ci"]["confidence"] == .99
    assert report["familywise_improvement_ci"]["confidence"] == .9975
    assert report["familywise_improvement_ci"]["family_hypotheses"] == 4
    assert report["ordinary_99_ci"]["ci_low"] == report["ordinary_99_ci"]["ci_high"] == 0


def test_latest_small_sample_remains_unjudged_even_if_identical():
    frame = prediction_frame(69, 2)
    report = E._score({"FULL_STD": frame, "FROZEN_CLR": frame, "FROZEN_112": frame},
                      ["FULL_STD"], inferential=True)["FULL_STD"]
    assert report["status"] == "INSUFFICIENT_STATISTICAL_POPULATION"
    assert all(report[key] is None for key in (
        "ordinary_99_ci", "familywise_improvement_ci", "noninferiority_pass", "improvement_supported"))


def test_market_odds_or_field_loss_cannot_be_ignored():
    original = prediction_frame()
    incomplete = original.iloc[1:].copy()
    with pytest.raises(ValueError):
        E._score({"FULL_STD": incomplete, "FROZEN_CLR": original, "FROZEN_112": original},
                 ["FULL_STD"], inferential=False)


def test_parent_race_probability_mass_is_not_rewritten():
    frame = prediction_frame()
    other = frame.copy()
    other["p_raw"] = other.p_raw.to_numpy()*1.2
    mixed = E.scoring.mix(frame, other)
    assert np.allclose(mixed.groupby("race_id").p_raw.sum(), 1.1)
    assert E.scoring.summary(mixed)[0]["winner_nll"] == pytest.approx(-np.log(.65))
