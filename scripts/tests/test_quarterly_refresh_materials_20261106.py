"""Calendar cutoffs, unchanged whole fields, fixed OOF and future isolation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/quarterly_refresh_20261106/materials.py"
spec = importlib.util.spec_from_file_location("quarterly_refresh_materials_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frame():
    result = []
    for index, day in enumerate(("2018-12-31", "2019-01-01", "2019-03-31", "2019-04-01", "2019-06-30", "2019-07-01", "2019-09-30", "2019-10-01", "2019-12-31", "2020-01-01", "2026-02-01")):
        for horse in range(2):
            record = {column: float(horse) for column in M.NUM}
            record.update({column: f"category_{index % 2}" for column in M.CAT})
            record.update(race_id=f"{index + 1:012}", horse_id=f"h{index}_{horse}", horse_number=horse + 1,
                race_date=day, year=int(day[:4]), won=horse == 0, odds=2. + horse,
                field_size=2, y_win=horse == 0, y_top2=True, y_top3=True, complete_results=True)
            result.append(record)
    return pd.DataFrame(result)


def oof(data):
    target = data.loc[data.year.between(2019, 2025), M.KEYS + ["year"]].copy()
    target["p_oof"] = np.resize([.25, .75], len(target))
    target["oof_train_through"] = target.pop("year") - 1
    return target


@pytest.mark.parametrize("value,start,end", [("2019-01-01", "2019-01-01", "2019-04-01"),
    ("2019-03-31", "2019-01-01", "2019-04-01"), ("2019-04-01", "2019-04-01", "2019-07-01"),
    ("2019-12-31", "2019-10-01", "2020-01-01"), ("2026-06-21", "2026-04-01", "2026-07-01")])
def test_calendar_quarters(value, start, end):
    assert M.quarter_start(value) == start
    assert M.next_quarter(value) == end


def test_registered_cutoff_before_any_numeric_or_date_access():
    class Unreadable:
        @property
        def race_date(self):
            raise AssertionError("date must not be read")
    for function in (M.train_slice, M.quarter_slice):
        with pytest.raises(ValueError, match="Unregistered"):
            function(Unreadable(), "2026-10-01")


def test_strict_calendar_boundary_retains_whole_field_order_and_true_winner():
    data = frame()
    train = M.train_slice(data, "2019-04-01")
    target = M.quarter_slice(data, "2019-04-01")
    pd.testing.assert_frame_equal(train, data.iloc[:6].reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(target, data.iloc[6:10].reset_index(drop=True), check_exact=True)
    M.base.validate_races(train)
    M.base.validate_races(target)
    assert target.won.sum() == target.race_id.nunique()
    assert len(target) == 2 * target.race_id.nunique()
    with pytest.raises(ValueError, match="field_size"):
        M.base.validate_races(target.iloc[1:])


def test_january_calendar_and_original_year_split_maps_matrix_weights_bytes():
    data, cutoff = frame(), "2020-01-01"
    train = M.train_slice(data, cutoff)
    original = data.loc[data.year.lt(2020)].reset_index(drop=True)
    M.assert_original_unchanged(original, train)
    assert M.base.category_maps(train) == M.base.category_maps(original)
    maps = M.base.category_maps(train)
    assert M.models143.design_matrix(train, maps, M.NUM).tobytes() == M.models143.design_matrix(original, maps, M.NUM).tobytes()
    weights, info = M.select_weights(train, oof(data))
    old_weights, old_info = M.models143.training_weights(original, oof(data))
    assert weights.tobytes() == old_weights.tobytes()
    assert info == old_info


def test_unrelated_future_labels_categories_and_invalid_extra_oof_do_not_change_inputs():
    data = frame()
    before = M.train_slice(data, "2019-04-01")
    future = data.iloc[-2:].copy()
    future["race_id"], future["horse_id"] = "999999999999", ["future1", "future2"]
    future["race_date"], future["year"], future["won"] = "2027-05-01", 2027, [False, True]
    for column in M.CAT:
        future[column] = "new_future_category"
    # Preserve the input schema while changing every future numeric feature.
    # In particular, inf would promote integer field_size for the entire concat.
    for column in M.NUM:
        future[column] = 999 if data[column].dtype.kind in "iu" else np.inf
    changed = pd.concat([data, future], ignore_index=True)
    after = M.train_slice(changed, "2019-04-01")
    M.assert_original_unchanged(before, after)
    maps = M.base.category_maps(before)
    assert maps == M.base.category_maps(after)
    assert M.models143.design_matrix(before, maps, M.NUM).tobytes() == M.models143.design_matrix(after, maps, M.NUM).tobytes()
    extra = pd.DataFrame({"race_id": ["999999999999"] * 2, "horse_id": ["future1"] * 2,
        "p_oof": [np.inf, np.nan], "oof_train_through": [9999, -999]})
    weights, info = M.select_weights(before, oof(data))
    altered, altered_info = M.select_weights(after, pd.concat([oof(data), extra], ignore_index=True))
    assert weights.tobytes() == altered.tobytes()
    assert info == altered_info


def test_fixed_known_oof_strict_year_minus_one_and_neutral_2026():
    data = frame()
    train = M.train_slice(data, "2026-04-01")
    weights, info = M.select_weights(train, oof(data))
    np.testing.assert_array_equal(weights[train.year.eq(2026)], [1., 1.])
    assert info["vector_sha256"] == M.hashlib.sha256(weights.tobytes()).hexdigest()
    bad = oof(data)
    bad.loc[bad.index[0], "oof_train_through"] = 2019
    with pytest.raises(ValueError, match="teachers"):
        M.select_weights(train, bad)
    bad.loc[bad.index[0], "oof_train_through"] = 2017
    with pytest.raises(ValueError, match="teachers"):
        M.select_weights(train, bad)


def test_partial_oof_whole_race_neutral_and_mean_normalizes_only_informative_rows():
    data = M.train_slice(frame(), "2019-04-01")
    values = oof(data)
    values = values.iloc[1:]
    vector, info = M.select_weights(data, values)
    first_race = data.race_id.eq(values.iloc[0].race_id)
    np.testing.assert_array_equal(vector[first_race], [1., 1.])
    assert info["informative_races"] == 1
    informative = data.race_id.eq(values.iloc[-1].race_id)
    assert vector[informative].mean() == pytest.approx(1.)


def test_old_float_bits_and_full_column_dtype_guard():
    data = pd.DataFrame({"x": np.array([-0., np.nan], dtype="float64"), "integer": pd.Series([1, 2], dtype="int32")})
    M.assert_original_unchanged(data, data.copy())
    changed = data.copy()
    changed.loc[0, "x"] = 0.
    with pytest.raises(ValueError, match="bits"):
        M.assert_original_unchanged(data, changed)
    with pytest.raises(AssertionError):
        M.assert_original_unchanged(data, data.assign(integer=data.integer.astype("int64")))


def test_source_vector_and_native_recipe_are_original_v84():
    assert len(M.FEATURES) == 84
    assert M.NUM == M.base.NUM + M.EXTRA
    assert M.CAT == M.base.CAT
    assert len(M.EXTRA) == 7
    assert len(M.MAIN_CUTOFFS) == 22 and len(M.CUTOFFS) == 23
    assert M.CONFIG["total_boosters"] == 71
    assert M.CONFIG["calibration_fits"] == 0
    assert all(M.os.environ[name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"))
