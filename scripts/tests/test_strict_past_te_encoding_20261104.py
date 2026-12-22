"""Temporal/category boundary fixtures; no real data, model fit or prediction."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/strict_past_te_20261104/encoding.py"
)
spec = importlib.util.spec_from_file_location("test_strict_day_te", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
ARGS = {"race_id_col": "race_id", "race_date_col": "race_date", "label_col": "won"}


def frame():
    return pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4"],
            "horse_id": list("abcdefgh"),
            "race_date": pd.to_datetime(
                ["2020-01-01"] * 2 + ["2020-01-02"] * 4 + ["2020-01-03"] * 2
            ),
            "jockey_id": pd.Categorical(
                ["A", "B", "A", "B", "A", None, "A", "C"], categories=["A", "B", "C"]
            ),
            "trainer_id": ["X", "Y", "X", "Y", "X", None, "X", "Z"],
            "won": [1, 0, 0, 1, 1, 0, 0, 1],
            "other": [np.nan] * 8,
        },
        index=pd.Index([9, 8, 7, 6, 5, 4, 3, 2], name="original"),
    )


def test_prefix_global_prior_counts_hand_calculated_and_same_day_all_races_excluded():
    d = frame()
    v, a = M.encode_with_audit(d, "jockey_id", **ARGS)
    np.testing.assert_allclose(v.iloc[:2], 1 / 16, rtol=0, atol=0)
    # Day2 knows day1 only: p0=1/2,A=(1+10*.5)/11,B=(0+10*.5)/11.
    np.testing.assert_allclose(
        v.iloc[2:6], [6 / 11, 5 / 11, 6 / 11, 0.5], rtol=0, atol=0
    )
    # Day3 knows all6 previous starters and3 wins; A has2/3, C unseen.
    np.testing.assert_allclose(v.iloc[6:], [7 / 13, 0.5], rtol=0, atol=0)
    assert a.global_starts_before.tolist() == [0, 0, 2, 2, 2, 2, 6, 6]
    assert a.global_wins_before.tolist() == [0, 0, 1, 1, 1, 1, 3, 3]
    assert a.category_starts_before.tolist() == [0, 0, 1, 1, 1, 0, 3, 0]
    assert a.iloc[6].category_last_source_day == pd.Timestamp("2020-01-02")
    assert (
        a.global_last_source_day.dropna()
        < a.loc[a.global_last_source_day.notna(), "day"]
    ).all()


def test_unweighted_binary_labels_keep_deadheat_and_dnf_rows():
    d = frame()
    d.loc[[9, 8], "won"] = [1, 1]  # dead heat: both winners.
    v, a = M.encode_with_audit(d, "trainer_id", **ARGS)
    assert a.iloc[2].global_prior_before == 1 and a.iloc[2].global_wins_before == 2
    assert a.iloc[6].global_starts_before == 6  # all STARTED including DNF=0 retained.
    assert v.iloc[2] == 1


def test_future_append_and_future_label_changes_do_not_change_existing_values():
    d = frame()
    v, a = M.encode_with_audit(d, "jockey_id", **ARGS, prior=0.999)
    future = pd.DataFrame(
        {
            "race_id": ["future"] * 2,
            "horse_id": ["i", "j"],
            "race_date": pd.to_datetime(["2021-01-01"] * 2),
            "jockey_id": ["A", "B"],
            "trainer_id": ["X", "Y"],
            "won": [0, 1],
            "other": [0, 0],
        },
        index=[1, 0],
    )
    combined = pd.concat([d, future])
    new, _ = M.encode_with_audit(combined, "jockey_id", **ARGS, prior=0.01)
    np.testing.assert_array_equal(v, new.iloc[: len(d)])
    changed = d.copy()
    changed.loc[[3, 2], "won"] = [1, 0]
    other, _ = M.encode_with_audit(changed, "jockey_id", **ARGS)
    np.testing.assert_array_equal(v.iloc[:6], other.iloc[:6])
    np.testing.assert_array_equal(
        v.iloc[6:], other.iloc[6:]
    )  # target-day own labels also excluded.


def test_same_day_cross_venue_labels_are_not_read():
    d = frame()
    before, _ = M.encode_with_audit(d, "jockey_id", **ARGS)
    d.loc[[7, 6, 5, 4], "won"] = [1, 1, 0, 1]
    after, _ = M.encode_with_audit(d, "jockey_id", **ARGS)
    np.testing.assert_array_equal(before.iloc[:6], after.iloc[:6])
    assert before.iloc[6] != after.iloc[6]


def test_missing_ids_fallback_to_prefix_prior_without_missing_category_history():
    d = frame()
    d["jockey_id"] = None
    v, a = M.encode_with_audit(d, "jockey_id", **ARGS)
    np.testing.assert_array_equal(v, [1 / 16, 1 / 16, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert a.category_starts_before.eq(0).all() and a.category_wins_before.eq(0).all()
    assert a.category_last_source_day.isna().all()


def test_unseen_category_and_duplicate_index_row_order_dtype_are_preserved():
    d = frame()
    d.index = pd.Index([0, 0, 2, 2, 1, 1, 8, 8], name="duplicate")
    original = d.copy(deep=True)
    v, a = M.encode_with_audit(d, "jockey_id", **ARGS)
    assert v.index.equals(d.index) and a.index.equals(d.index)
    pd.testing.assert_frame_equal(d, original, check_exact=True)
    assert (
        a.row_position.tolist() == list(range(len(d)))
        and a.iloc[-1].category_starts_before == 0
    )
    assert v.iloc[-1] == a.iloc[-1].global_prior_before


def test_row_shuffle_invariant_and_api_compatibility_ignores_fullfit_prior():
    d = frame()
    v, _ = M.encode_with_audit(d, "jockey_id", **ARGS)
    shuffled = d.iloc[[5, 2, 7, 0, 3, 6, 1, 4]]
    result, _ = M.encode_with_audit(shuffled, "jockey_id", **ARGS)
    pd.testing.assert_series_equal(v, result.loc[d.index], check_exact=True)
    pd.testing.assert_series_equal(
        v,
        M.oof_target_encode(d, "jockey_id", **ARGS, prior=1, n_splits=999),
        check_exact=True,
    )


def test_calendar_day_normalization_excludes_intraday_later_races():
    d = frame()
    d.loc[5, "race_date"] = pd.Timestamp("2020-01-02 23:59:00")
    v, a = M.encode_with_audit(d, "jockey_id", **ARGS)
    assert v.loc[5] == v.loc[7] and a.day.dt.hour.eq(0).all()


@pytest.mark.parametrize(
    "failure",
    [
        "label_missing",
        "label_nonbinary",
        "date_missing",
        "conflicting_race_date",
        "smoothing",
        "column",
    ],
)
def test_invalid_contracts_fail_closed(failure):
    d = frame()
    kwargs = dict(ARGS)
    column = "jockey_id"
    if failure == "label_missing":
        d.loc[9, "won"] = np.nan
    elif failure == "label_nonbinary":
        d.loc[9, "won"] = 2
    elif failure == "date_missing":
        d.loc[9, "race_date"] = pd.NaT
    elif failure == "conflicting_race_date":
        d.loc[9, "race_date"] = pd.Timestamp("2020-01-03")
    elif failure == "smoothing":
        kwargs["smoothing"] = 50
    else:
        column = "venue_code"
    with pytest.raises(ValueError):
        M.encode_with_audit(d, column, **kwargs)


def test_unseen_fallback_is_exact_prior_without_smoothing_roundtrip():
    d = pd.DataFrame(
        {
            "race_id": ["r1"] * 9 + ["r2"],
            "race_date": pd.to_datetime(["2020-01-01"] * 9 + ["2020-01-02"]),
            "jockey_id": ["A"] * 9 + ["new"],
            "won": [1] + [0] * 9,
        }
    )
    values, audit = M.encode_with_audit(d, "jockey_id", **ARGS)
    assert audit.iloc[-1].global_prior_before == 1 / 9
    assert values.iloc[-1] == 1 / 9
    assert values.iloc[-1] != (10 * (1 / 9)) / 10
