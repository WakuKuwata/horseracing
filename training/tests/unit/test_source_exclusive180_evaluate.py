import pandas as pd
import pytest

from horseracing_training.source_exclusive180.evaluate import compare_saved


def rows(probability):
    values = []
    for i in range(100):
        for number in (1, 2):
            values.append(
                {
                    "race_id": str(202600000000 + i),
                    "horse_id": f"h{number}",
                    "horse_number": number,
                    "race_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 5),
                    "won": int(number == 1),
                    "odds": 3 + number,
                    "p_raw": probability if number == 1 else 1 - probability,
                }
            )
    return pd.DataFrame(values)


def test_fixed_saved_prediction_comparison_and_noninferiority():
    equal = compare_saved(rows(0.5), rows(0.5), bootstrap_replicates=200)
    assert equal["status"] == "PASS" and equal["delta_nll"] == 0
    better = compare_saved(rows(0.6), rows(0.5), bootstrap_replicates=200)
    assert better["delta_nll"] < 0
    assert better["ci_high"] < 0 and better["reference_is_evaluation_only"]
    # Improved winner likelihood alone cannot waive a failed calibration gate.
    assert better["status"] == "FAIL"
    worse = compare_saved(rows(0.4), rows(0.5), bootstrap_replicates=200)
    assert worse["status"] == "FAIL" and worse["ci_low"] > 0.002


def test_whole_race_exclusion_prevents_cherry_picking_horses_or_prices():
    candidate = rows(0.6)
    control = rows(0.5)
    control = control.drop(index=0)
    control.loc[control.race_id.eq(str(202600000001)), "odds"] = 9
    report = compare_saved(candidate, control, bootstrap_replicates=100)
    assert report["common_races"] == 98
    assert report["excluded"]["field_mismatch"] == 1
    assert report["excluded"]["labels_or_price_mismatch"] == 1
    assert report["status"] == "INSUFFICIENT"


def test_duplicate_or_invalid_probabilities_are_not_scored():
    frame = rows(0.5)
    with pytest.raises(ValueError, match="EVALUATION_KEYS_AMBIGUOUS"):
        compare_saved(pd.concat([frame, frame.iloc[:1]]), frame)
    frame.loc[0, "p_raw"] = 1.1
    with pytest.raises(ValueError, match="EVALUATION_VALUES_INVALID"):
        compare_saved(frame, rows(0.5))


def test_twenty_days_must_be_nll_eligible_not_only_dead_heat_days():
    base = rows(0.5)
    base["race_date"] = pd.Timestamp("2026-01-01")
    extra = []
    for i in range(19):
        race = base.iloc[:2].copy()
        race["race_id"] = str(202600000200 + i)
        race["race_date"] = pd.Timestamp("2026-01-02") + pd.Timedelta(days=i)
        race["won"] = 1
        extra.append(race)
    candidate = pd.concat([base, *extra], ignore_index=True)
    report = compare_saved(candidate, candidate.copy(), bootstrap_replicates=100)
    assert report["candidate"]["n_nll_races"] == 100
    assert report["nll_eligible_days"] == 1
    assert report["status"] == "INSUFFICIENT"


@pytest.mark.parametrize("larger", ["candidate", "reference"])
def test_small_favourable_overlap_cannot_satisfy_coverage(larger):
    base = rows(0.5)
    extra = base.iloc[:40].copy()
    extra["race_id"] = extra.race_id.astype(int).add(200).astype(str)
    wide = pd.concat([base, extra], ignore_index=True)
    a, b = (wide, base) if larger == "candidate" else (base, wide)
    report = compare_saved(a, b, bootstrap_replicates=100)
    assert report["common_races"] == 100
    assert report[larger + "_common_coverage"] == pytest.approx(100 / 120)
    assert report["status"] == "INSUFFICIENT"


def test_supplied_field_size_requires_complete_fields():
    candidate = rows(0.5)
    candidate["field_size"] = 2
    candidate.loc[0, "field_size"] = 3
    with pytest.raises(ValueError, match="EVALUATION_FIELD_INCOMPLETE"):
        compare_saved(candidate, rows(0.5), bootstrap_replicates=100)


@pytest.mark.parametrize("bad_arm", ["candidate", "reference"])
def test_unknown_outcome_evidence_is_excluded_from_both_arms(bad_arm):
    a, b = rows(0.5), rows(0.5)
    f = a if bad_arm == "candidate" else b
    f["complete_results"] = True
    f.loc[f.race_id.eq(f.race_id.iloc[0]), "complete_results"] = False
    report = compare_saved(a, b, bootstrap_replicates=100)
    assert report["status"] == "INSUFFICIENT"
    assert report["common_races"] == 99
    assert report["excluded"]["incomplete_results"] == 1


def test_noninferiority_interval_is_on_paired_candidate_minus_reference_nll():
    import numpy as np

    a, b = rows(0.5998), rows(0.6)
    report = compare_saved(a, b, bootstrap_replicates=200)
    expected = -np.log(0.5998) + np.log(0.6)
    assert report["delta_nll"] == pytest.approx(expected, abs=1e-12)
    assert report["ci_low"] == pytest.approx(expected, abs=1e-12)
    assert report["ci_high"] == pytest.approx(expected, abs=1e-12)
    assert report["status"] == "PASS"
    assert report["gate"]["confidence"] == 0.95
    assert report["gate"]["minimum_common_coverage"] == 0.95


def binary_rows(head, positive=0.6, negative=0.4):
    values = []
    k = 2 if head == "top2" else 3
    for i in range(100):
        for number in (1, 2, 3, 4):
            values.append(
                {
                    "race_id": str(202600000000 + i),
                    "horse_id": f"h{number}",
                    "horse_number": number,
                    "race_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 5),
                    "won": int(number == 1),
                    "finish_order": number,
                    "result_status": "finished",
                    "y_top2": int(number <= 2),
                    "y_top3": int(number <= 3),
                    "odds": 3 + number,
                    "field_size": 4,
                    "p_raw": positive if number <= k else negative,
                }
            )
    return pd.DataFrame(values)


@pytest.mark.parametrize("head", ["top2", "top3"])
def test_binary_head_own_saved_labels_use_raw_probabilities(head):
    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    a = binary_rows(head)
    b = a.drop(columns=["finish_order", "result_status", "won"])
    report = compare_binary_saved(a, b, head=head, bootstrap_replicates=100)
    assert report["status"] == "PASS" and report["delta_logloss"] == 0
    assert report["candidate"]["mean_sum_p"] == pytest.approx(2 if head == "top2" else 2.2)
    assert report["probabilities_normalized"] is False
    assert report["head"] == head and report["bootstrap_replicates_used"] == 100
    assert report["binary_head_gate"]["confidence"] == 0.95


@pytest.mark.parametrize("head", ["top2", "top3"])
def test_binary_head_paired_bce_interval_and_calibration_gate(head):
    import numpy as np

    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    a, b = binary_rows(head, 0.65, 0.35), binary_rows(head, 0.6, 0.4)
    report = compare_binary_saved(a, b, head=head, bootstrap_replicates=100)
    expected = -np.log(0.65) + np.log(0.6)
    assert report["delta_logloss"] == pytest.approx(expected, abs=1e-12)
    assert report["ci_low"] == pytest.approx(expected, abs=1e-12)
    assert report["ci_high"] == pytest.approx(expected, abs=1e-12)
    assert report["candidate"]["brier"] < report["control"]["brier"]
    assert report["status"] == "PASS"
    worse = compare_binary_saved(
        binary_rows(head, 0.55, 0.45), b, head=head, bootstrap_replicates=100
    )
    assert worse["status"] == "FAIL" and worse["ci_low"] > 0.002


def test_binary_head_unknown_finish_or_saved_label_conflict_refused():
    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    f = binary_rows("top2")
    f.loc[0, "finish_order"] = float("nan")
    with pytest.raises(ValueError, match="BINARY_OUTCOME_NOT_KNOWN"):
        compare_binary_saved(f, binary_rows("top2"), head="top2")
    f = binary_rows("top2")
    f.loc[0, "y_top2"] = 0
    with pytest.raises(ValueError, match="BINARY_SAVED_LABEL_DIFFERS"):
        compare_binary_saved(f, binary_rows("top2"), head="top2")


def test_binary_head_stopped_and_ties_are_events_not_fixed_k_sums():
    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    f = binary_rows("top2")
    f.loc[f.horse_number.eq(3), "finish_order"] = 2
    f["y_top2"] = f.finish_order.le(2).astype(int)
    f.loc[f.horse_number.eq(1), "result_status"] = "stopped"
    f.loc[f.horse_number.eq(1), "y_top2"] = 0
    report = compare_binary_saved(f, f.copy(), head="top2", bootstrap_replicates=100)
    assert report["candidate"]["mean_positive_count"] == 2
    assert report["probabilities_normalized"] is False


def test_binary_head_label_price_field_and_coverage_are_joint_gates():
    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    a, b = (
        binary_rows("top2"),
        binary_rows("top2").drop(columns=["finish_order", "result_status", "won"]),
    )
    b.loc[0, "y_top2"] = 0
    b.loc[b.race_id.eq(str(202600000001)), "odds"] = 99
    b = b.loc[b.race_id.ne(str(202600000002))]
    report = compare_binary_saved(a, b, head="top2", bootstrap_replicates=100)
    assert report["status"] == "INSUFFICIENT" and report["common_races"] == 97
    assert report["excluded"]["labels_or_price_mismatch"] == 2
    wide = pd.concat(
        [a, a.iloc[:40].assign(race_id=lambda f: f.race_id.astype(int).add(200).astype(str))],
        ignore_index=True,
    )
    report = compare_binary_saved(wide, a, head="top2", bootstrap_replicates=100)
    assert report["status"] == "INSUFFICIENT" and report["candidate_common_coverage"] < 0.95


def test_binary_head_does_not_score_outside_fixed_historical_window():
    from horseracing_training.source_exclusive180.evaluate import compare_binary_saved

    f = binary_rows("top3")
    f["race_date"] = pd.Timestamp("2026-11-09")
    report = compare_binary_saved(f, f.copy(), head="top3")
    assert report["status"] == "INSUFFICIENT" and report["common_races"] == 0
    assert report["binary_head_gate"]["evaluation_through"] == "2026-08-23"
    with pytest.raises(ValueError, match="BINARY_HEAD_NOT_REGISTERED"):
        compare_binary_saved(binary_rows("top3"), binary_rows("top3"), head="win77")
