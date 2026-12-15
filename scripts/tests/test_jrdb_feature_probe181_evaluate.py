"""Independent finite/full-field, calibration and preregistered selection checks."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_feature_probe181 import evaluate as E


def example(races=100, probabilities=(0.5, 0.2)):
    return pd.DataFrame([
        dict(race_id=f"2021{r:08}", horse_id=f"202000000{number}", horse_number=number,
             race_date=pd.Timestamp("2021-01-01") + pd.Timedelta(days=r // 4), won=int(number == 1),
             finish_order=number, result_status="finished", odds=3.0, field_size=2,
             p_raw=p)
        for r in range(races) for number, p in enumerate(probabilities, start=1)
    ])


def test_nll_normalizes_only_the_race_and_raw_quality_cannot_hide_behind_it():
    baseline = example(probabilities=(0.5, 0.5))
    scaled = example(probabilities=(0.9, 0.9))
    result = E.compare(scaled, baseline, bootstrap=True, replicates=51)
    assert result["delta_nll"] == pytest.approx(0, abs=1e-15)
    assert result["candidate"]["logloss"] > result["control"]["logloss"]
    assert result["candidate"]["mean_sum_p"] == pytest.approx(1.8)
    assert not result["raw_quality_pass"] and not result["improvement_supported"]


def test_improving_winner_probability_has_negative_delta_and_day_ci():
    result = E.compare(example(probabilities=(0.55, 0.2)), example(), bootstrap=True, replicates=51)
    expected = -np.log(0.55 / 0.75) + np.log(0.5 / 0.7)
    assert result["delta_nll"] == pytest.approx(expected)
    assert result["ci_low"] == pytest.approx(expected)
    assert result["ci_high"] == pytest.approx(expected)
    assert result["confidence"] == 0.99 and result["improvement_supported"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "label", "price", "nonfinite", "date"])
def test_no_intersection_or_field_trimming_can_create_a_pass(mutation):
    baseline = example()
    candidate = baseline.copy()
    if mutation == "missing":
        candidate = candidate.iloc[1:]
    elif mutation == "duplicate":
        candidate = pd.concat([candidate, candidate.iloc[:1]], ignore_index=True)
    elif mutation == "label":
        candidate.loc[:1, "won"] = [0, 1]
    elif mutation == "price":
        candidate.loc[0, "odds"] = 4
    elif mutation == "date":
        candidate.loc[:1, "race_date"] += pd.Timedelta(days=1)
    else:
        candidate.loc[0, "p_raw"] = np.nan
    with pytest.raises(ValueError):
        E.compare(candidate, baseline)


def test_seed_mean_requires_the_same_field_and_identity():
    a, b = example().assign(seed=1), example(probabilities=(0.6, 0.3)).assign(seed=2)
    got = E.ensemble([a, b], [1, 2])
    assert np.allclose(got.p_raw, (a.p_raw + b.p_raw) / 2)
    with pytest.raises(ValueError, match="SEED_IDENTITY"):
        E.ensemble([a, b], [2, 1])
    with pytest.raises(ValueError):
        E.ensemble([a, b.iloc[2:]], [1, 2])


def selection_fixture():
    def detail(delta):
        row = dict(raw_quality_pass=True, sufficient_population=True, delta_nll=delta)
        return {"by_year": {str(y): row.copy() for y in [2021, 2022, 2023]}, "pooled": row.copy()}
    return {"arms": {arm: detail(-0.001) for arm in ["P", "T", "PR"]}}, {
        "dataset": {"P": {"numeric": list(range(16)), "categorical": []},
                    "T": {"numeric": list(range(12)), "categorical": []}}}


def test_selection_ties_prefer_fewer_columns_then_long_history():
    report, reg = selection_fixture()
    assert E.select(report, reg) == "T"
    report["arms"]["T"]["pooled"]["delta_nll"] = -0.0009
    assert E.select(report, reg) == "P"


def test_failed_quality_and_one_good_year_cannot_be_rescued_by_pool():
    report, reg = selection_fixture()
    report["arms"]["T"]["pooled"]["raw_quality_pass"] = False
    for arm in ("P", "PR"):
        for year in ("2022", "2023"):
            report["arms"][arm]["by_year"][year]["delta_nll"] = 0.001
    assert E.select(report, reg) is None


def test_2026_never_participates_in_screen_selection():
    report, reg = selection_fixture()
    for arm in report["arms"].values():
        arm["by_year"]["2026"] = arm["by_year"].pop("2021")
    assert E.select(report, reg) is None


def test_proxy_is_explicitly_excluded_from_selection():
    got = E.closing_proxy(example(probabilities=(0.5, 0.2)))
    assert got["kind"] == "CLOSING_PRICE_PROXY_NOT_OFFICIAL_SETTLEMENT"
    assert got["selection_input"] is False
    assert got["bets"] == 100 and got["return_ratio"] == 3


def test_final_success_cannot_rescue_failed_confirmation():
    def phase(passed):
        return {"arms": {"P": {"pooled": {"improvement_supported": passed, "noninferiority_pass": passed},
                                "by_year": {"year": {"raw_quality_pass": True}}}}}
    result = E.overall_conclusion(phase(False), phase(True), "P")
    assert result["status"] == "NOT_SUPPORTED" and not result["improvement_supported"]
    assert result["final_diagnostic_improvement_pass"]
    assert E.overall_conclusion(phase(True), phase(True), "P")["improvement_supported"]


def test_unselected_or_one_year_raw_degradation_never_claims_overall_support():
    assert E.overall_conclusion({}, {}, None)["status"] == "NO_SELECTION"
    phase = {"arms": {"P": {"pooled": {"improvement_supported": True, "noninferiority_pass": True},
                               "by_year": {"year": {"raw_quality_pass": False}}}}}
    assert not E.overall_conclusion(phase, phase, "P")["improvement_supported"]


def test_equivalent_race_distribution_roundoff_never_claims_improvement():
    reference = example(probabilities=(0.31, 0.22))
    candidate = reference.copy()
    candidate["p_raw"] *= 1.00001
    report = E.compare(candidate, reference, bootstrap=True, replicates=51)
    assert abs(report["delta_nll"]) < 1e-12
    assert not report["improvement_supported"]
    selection_report, reg = selection_fixture()
    for arm in selection_report["arms"].values():
        arm["pooled"]["delta_nll"] = -1e-16
        for year in arm["by_year"].values():
            year["delta_nll"] = -1e-16
    assert E.select(selection_report, reg) is None
