"""Hand-computed causal W/OPP checks; no HTTP, database or fitting."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_probe192 import features as F


def frame(days=(0, 7, 14), *, invalid_days=(), winners=None, horses=(1, 2)):
    rows = []
    for race, day in enumerate(days):
        winner = winners[race] if winners else horses[0]
        for number, horse in enumerate(horses, 1):
            rank = 1 if horse == winner else number if number != 1 else 2
            bad = day in invalid_days and number == len(horses)
            rows.append({"race_id": f"2026050101{race+1:02d}", "horse_id": f"20200000{horse:02d}",
                         "horse_number": number, "race_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=day),
                         "trainer_id": "jrdb:trainer:10001", "jrdb179_course_type": "1",
                         "jrdb179_workout_index": float(10 + day), "jrdb179_finish_index": 0.,
                         "finish_order": np.nan if bad else float(rank), "won": int(rank == 1 and not bad),
                         "result_status": "stopped" if bad else "finished", "field_size": float(len(horses)),
                         "race_ok": True, "complete_results": day not in invalid_days,
                         "unrelated_original": f"row{race}:{horse}"})
    return pd.DataFrame(rows)


def one_horse(days, values):
    result = frame(days, horses=(1,))
    result["jrdb179_workout_index"] = values
    return result


def w(alias, suffix):
    return f"jrdb192_w_{alias}_{suffix}"


def test_w_selects_latest3_starts_before_missingness_without_older_fallback():
    b = one_horse((0, 7, 14, 21, 28), [10., np.nan, 30., 50., 70.])
    result = F.build_workout(b)
    assert result.loc[4, w("workout", "own3_delta")] == 30
    assert result.loc[4, w("workout", "own3_valid_count")] == 2
    assert result.loc[4, w("workout", "own3_valid_fraction")] == pytest.approx(2/3)


def test_w_lag7_inclusive_and_first_source_unknown():
    b = one_horse((0, 6, 7), [10., 200., 30.])
    result = F.build_workout(b)
    assert result.loc[0, w("workout", "own3_valid_count")] == 0
    assert pd.isna(result.loc[0, w("workout", "own3_valid_fraction")])
    assert pd.isna(result.loc[1, w("workout", "own3_delta")])
    assert result.loc[2, w("workout", "own3_delta")] == 20


def test_w_zero_is_measured_not_missing():
    b = one_horse((0, 7), [0., 3.])
    result = F.build_workout(b)
    assert result.loc[1, w("workout", "own3_delta")] == 3
    assert result.loc[1, w("workout", "own3_valid_count")] == 1
    assert result.loc[1, w("workout", "own3_valid_fraction")] == 1


def test_w_hierarchy_uses_source_trainer_identity_not_current_reassignment():
    b = one_horse((0, 7, 14), [10., 30., 50.])
    b.loc[1, "trainer_id"] = "jrdb:trainer:10002"
    result = F.build_workout(b)
    expected = 50 - (10 + 20*20)/21
    assert result.loc[2, w("workout", "trainer_course_delta")] == pytest.approx(expected)
    assert result.loc[2, w("workout", "trainer_course_log1p_count")] == pytest.approx(np.log(2))
    assert result.loc[2, w("workout", "own3_delta")] == 30


def test_w_window_is_exactly_730_calendar_dates():
    target = 1000
    b = one_horse((target-737, target-736, target-7, target-6, target), [100., 10., 30., 900., 50.])
    result = F.build_workout(b)
    assert result.loc[4, w("workout", "trainer_course_delta")] == 30
    assert result.loc[4, w("workout", "trainer_course_log1p_count")] == pytest.approx(np.log(3))


@pytest.mark.parametrize("column,value", [("trainer_id", None), ("trainer_id", "jrdb:trainer:00000"),
    ("trainer_id", "legacy:10001"), ("jrdb179_course_type", None), ("jrdb179_course_type", "9")])
def test_w_unknown_current_identity_keeps_four_hierarchical_fields_unknown(column, value):
    b = one_horse((0, 7), [10., 20.])
    b.loc[1, column] = value
    result = F.build_workout(b)
    assert result.loc[1, list(F.W_NUM)[3:7] + list(F.W_NUM)[10:14]].isna().all()
    assert result.loc[1, w("workout", "own3_delta")] == 10


def test_w_baseline_known_independent_of_current_measurement():
    b = one_horse((0, 7), [10., np.nan])
    result = F.build_workout(b)
    assert result.loc[1, w("workout", "trainer_course_baseline_known")] == 1
    assert pd.isna(result.loc[1, w("workout", "trainer_course_delta")])


def test_w_new_known_group_shrinks_to_coarse_prior_and_no_unknown_bucket():
    b = one_horse((0, 7), [10., 20.])
    b.loc[1, "trainer_id"] = "jrdb:trainer:99999"
    result = F.build_workout(b)
    assert result.loc[1, w("workout", "trainer_course_delta")] == 10
    assert result.loc[1, w("workout", "trainer_course_log1p_count")] == 0
    assert pd.isna(result.loc[1, w("workout", "trainer_course_coverage")])
    assert result.loc[1, w("workout", "trainer_course_baseline_known")] == 1


def test_w_population_hierarchy_and_coverage_with_missing_source_measurements():
    b = one_horse((0, 7, 14, 21), [10., 30., np.nan, 50.])
    b.loc[0, "trainer_id"] = None
    b.loc[1, "jrdb179_course_type"] = None
    result = F.build_workout(b)
    # global mean20, known course contains10 (trainerunknown) andNA, tc hasNA.
    course = (10 + 200*20)/201
    assert result.loc[3, w("workout", "trainer_course_delta")] == pytest.approx(50-course)
    assert result.loc[3, w("workout", "trainer_course_log1p_count")] == 0
    assert result.loc[3, w("workout", "trainer_course_coverage")] == 0


def test_w_does_not_use_labels_status_or_current_day_other_measurements():
    b = frame((0, 7))
    first = F.build_workout(b)
    changed = b.copy()
    changed.loc[changed.race_date.eq(pd.Timestamp("2020-01-08")), ["won", "finish_order"]] = [0, 18]
    changed["result_status"] = "stopped"
    changed["complete_results"] = False
    second = F.build_workout(changed)
    assert first.equals(second)
    changed = b.copy()
    changed.loc[3, "jrdb179_workout_index"] = 10000
    third = F.build_workout(changed)
    assert first.iloc[2].equals(third.iloc[2])


def test_opp_first_result_updates_exactly_day7_not_day6():
    b = frame((0, 6, 7), invalid_days=(6, 7))
    result, audit, events = F.build_opponent(b, return_events=True)
    assert result.iloc[:4][F.OPP_NUM[0]].isna().all()
    assert result.iloc[4][F.OPP_NUM[0]] == 16
    assert result.iloc[5][F.OPP_NUM[0]] == -16
    assert result.iloc[4][F.OPP_NUM[1]] == pytest.approx(np.log(2))
    assert events.loc[events.source_day.eq(events.source_day.min()), "delta"].tolist() == [16, -16]


def test_opp_source_snapshots_use_pre_source_ratings_with_exact_single_lag():
    b = frame((0, 7, 14))
    result, audit, events = F.build_opponent(b, return_events=True)
    source7 = events.loc[events.source_day.eq(events.source_day.min()+7)]
    assert source7.source_own_rating_internal.tolist() == [1516, 1484]
    assert source7.opponent_strength.tolist() == [-16, 16]
    expected = 1 - 1/(1+10**(-32/400))
    assert source7.iloc[0].residual == pytest.approx(expected)
    assert result.iloc[4][F.OPP_NUM[0]] == pytest.approx(16+32*expected)


def test_opp_unknown_internal_prior_is_not_published_as_measured_ability():
    result, audit, events = F.build_opponent(frame((0, 7)), return_events=True)
    assert result.iloc[:2][F.OPP_NUM[0]].isna().all()
    assert result.iloc[:2][F.OPP_NUM[1]].eq(0).all()
    first = events.loc[events.source_day.eq(events.source_day.min())]
    assert first.opponent_strength.isna().all()
    assert first.opponent_known_fraction.eq(0).all()
    assert result.iloc[2][list(F.OPP_NUM[2:3])].isna().all()
    assert result.iloc[2][F.OPP_NUM[4]] == 0


def test_opp_invalid_recent_sources_consume_slots_without_older_valid_fallback():
    b = frame((0, 7, 14, 21, 28, 35), invalid_days=(14, 21, 28, 35))
    result, audit, events = F.build_opponent(b, return_events=True)
    at28 = result.iloc[8]
    assert at28[F.OPP_NUM[2]] == -16
    assert at28[F.OPP_NUM[5]] == 1
    at35 = result.iloc[10]
    assert at35[list(F.OPP_NUM[2:5])].isna().all()
    assert at35[F.OPP_NUM[5]] == 0
    assert at35[F.OPP_NUM[1]] == pytest.approx(np.log(3))
    assert audit["excluded_counts"]["NONFINISHED_IN_FIELD"] == 4


@pytest.mark.parametrize("change", ["stopped", "disqualified", "rank_missing", "rank_zero", "rank_fraction", "rank_too_large", "field_count", "race_ok"])
def test_opp_bad_source_excludes_entire_race_but_preserves_targets(change):
    b = frame((0, 7))
    if change in {"stopped", "disqualified"}:
        b.loc[1, "result_status"] = change
    elif change == "field_count":
        b.loc[:1, "field_size"] = 3
    elif change == "race_ok":
        b.loc[:1, "race_ok"] = False
    else:
        b.loc[1, "finish_order"] = {"rank_missing": np.nan, "rank_zero": 0., "rank_fraction": 1.5, "rank_too_large": 3.}[change]
    result, audit, events = F.build_opponent(b, return_events=True)
    assert len(result) == len(b)
    assert result.iloc[2:][F.OPP_NUM[0]].isna().all()
    assert result.iloc[2:][F.OPP_NUM[1]].eq(0).all()
    assert not events.iloc[:2].valid.any()


def test_opp_nonwinner_deadheat_has_half_pairwise_score():
    b = frame((0, 7), horses=(1, 2, 3))
    b.loc[:2, "finish_order"] = [1., 2., 2.]
    result, audit, events = F.build_opponent(b, return_events=True)
    assert events.iloc[:3].delta.tolist() == [16, -8, -8]
    assert result.iloc[3:6][F.OPP_NUM[0]].tolist() == [16, -8, -8]


def test_opp_later_opponent_results_do_not_recompute_source_snapshot():
    b = frame((0, 7, 14, 21))
    first, _, a = F.build_opponent(b, return_events=True)
    changed = b.copy()
    changed.loc[changed.race_date.ge(pd.Timestamp("2020-01-15")), "finish_order"] = [2., 1., 2., 1.]
    changed["won"] = changed.finish_order.eq(1).astype(int)
    second, _, c = F.build_opponent(changed, return_events=True)
    cutoff = a.source_day.min()+7
    assert a.loc[a.source_day.le(cutoff)].equals(c.loc[c.source_day.le(cutoff)])
    assert first.iloc[:6].equals(second.iloc[:6])


def test_opp_same_day_and_input_row_order_independent():
    b = frame((0, 7, 14, 21))
    first, _, events1 = F.build_opponent(b, return_events=True)
    order = np.array([7, 1, 4, 0, 6, 2, 5, 3])
    shuffled = b.iloc[order].copy()
    second, _, events2 = F.build_opponent(shuffled, return_events=True)
    assert first.iloc[order].equals(second)
    assert events1.equals(events2)


def test_current_outcomes_do_not_change_features_until_available():
    b = frame((0, 6, 7), invalid_days=(6, 7))
    first, _, _ = F.build_opponent(b)
    changed = b.copy()
    changed.loc[:1, "finish_order"] = [2., 1.]
    changed.loc[:1, "won"] = [0, 1]
    second, _, _ = F.build_opponent(changed)
    assert first.iloc[:4].equals(second.iloc[:4])
    assert second.iloc[4][F.OPP_NUM[0]] == -16


def test_build_preserves_all_original_values_dtypes_index_and_order():
    b = frame((0, 7))
    b.index = [21, 17, 99, 45]
    rows, audit, events = F.build_rows(b, return_events=True)
    assert rows[list(b)].equals(b)
    assert len(rows.columns) == len(b.columns)+20
    assert len(events) == len(b)


def test_schema_fixed_size_and_no_automatic_adoption_or_pit_claim():
    assert len(F.W_NUM) == 14 and len(F.OPP_NUM) == 6 and len(F.R_NUM) == 18
    assert len(set(F.W_NUM+F.OPP_NUM)) == 20
    assert F.DEFINITION["automatic_adoption"] is False
    assert F.DEFINITION["historical_point_in_time_proven"] is False


def formal_frame(base):
    result = F.parent.native_keys(base)
    result["finish_order"] = base.finish_order.to_numpy()
    result["head_count"] = base.field_size.to_numpy()
    result["abnormal_code"] = 0
    return result


def test_formal_nominal_count_includes_cancelled_but_actual_participants_unchanged():
    b = frame((0, 7))
    formal = formal_frame(b)
    extra = formal.iloc[:1].copy()
    extra["horse_id"], extra["horse_number"] = "2020000003", 3
    extra["finish_order"], extra["abnormal_code"] = 0, 1
    formal = pd.concat([formal, extra], ignore_index=True)
    formal.loc[formal.race_id.eq(b.iloc[0].race_id), "head_count"] = 3
    labels, audit = F.bind_formal_labels(b, formal)
    assert len(labels) == len(b)
    assert audit["extra_nominal_records"] == 1
    assert audit["extra_nonstarter_abnormal_counts"] == {"1": 1}
    assert audit["nominal_headcount_differs_actual_N_rows"] == 2
    assert audit["valid_source_actual_participants_exact"] == 4


@pytest.mark.parametrize("bad", ["rank", "head_count", "missing", "unexplained_extra"])
def test_formal_integrity_failure_refuses_without_adjusting_source_policy(bad):
    b = frame((0, 7))
    formal = formal_frame(b)
    if bad == "rank":
        formal.loc[0, "finish_order"] = 2
    elif bad == "head_count":
        formal.loc[:1, "head_count"] = 3
    elif bad == "missing":
        formal = formal.iloc[1:]
    else:
        extra = formal.iloc[:1].copy()
        extra["horse_id"], extra["horse_number"], extra["finish_order"] = "2020000003", 3, 0
        formal = pd.concat([formal, extra], ignore_index=True)
        formal.loc[formal.race_id.eq(b.iloc[0].race_id), "head_count"] = 3
    with pytest.raises(F.FeatureNotReady):
        F.bind_formal_labels(b, formal)


def test_formal_decoder_preserves_nonstarter_raw_zero_and_abnormal_code():
    raw = bytearray(b" " * (F.past.SED_LAYOUT.record_length-2))
    raw[:8], raw[8:10], raw[10:18], raw[18:26] = b"05201101", b"03", b"18000003", b"20200101"
    raw[130:132], raw[140:142], raw[142:143] = b"03", b"00", b"1"
    decoded = F.decode_formal_labels(bytes(raw)+b"\r\n", pd.Timestamp("2020-01-01").date())
    assert decoded.iloc[0].finish_order == 0 and decoded.iloc[0].abnormal_code == 1
    assert decoded.iloc[0].horse_id == "2018000003"
