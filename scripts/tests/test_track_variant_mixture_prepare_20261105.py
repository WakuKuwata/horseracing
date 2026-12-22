"""Pure V-transfer and full-matrix substitution contracts; no real inputs."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_mixture_20261105/prepare.py"
spec = importlib.util.spec_from_file_location("test_track_variant_mixture_prepare", SOURCE)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def fixture():
    races = pd.DataFrame({"race_id": ["202501010101", "202501010102", "202501010103", P.BAD_OBSERVATION_RACE],
                          "race_date": pd.to_datetime(["2025-01-01"]*3 + ["2025-10-01"]),
                          "venue_code": ["05"]*4, "track_type": ["芝", "芝", "障", "芝"],
                          "going": ["良"]*4, "distance": [1000, 2000, 3000, 1000]})
    audit = races.iloc[:3].copy()
    audit["surface"] = ["turf", "turf", None]
    audit["variant_fast_sec_per_km"] = [.5, 0., 0.]
    observations = []
    for i, row in races.iterrows():
        for h in range(15 if i == 3 else 1):
            observations.append({"race_id": row.race_id, "horse_id": f"h{i}_{h}", "race_date": row.race_date,
                                 "spdfig_z": 1., "time_s": 9., "cell_mean_before": 10., "cell_std_before": 1.})
    return pd.DataFrame(observations), races, audit


def test_v_only_uses_original_cell_not_previous_absolute_z():
    obs, races, audit = fixture()
    obs.loc[0, ["cell_mean_before", "cell_std_before", "time_s", "spdfig_z"]] = [11., 2., 9., 1.]
    result = P.transfer_v(obs, races, audit)
    assert result.corrected_spdfig_z.iloc[0] == .75
    assert result.adjusted_time_s.iloc[0] == 9.5
    assert result.variant_fast_sec_per_km.iloc[0] == .5
    assert result.v_source_distance.iloc[0] == 1000
    assert result.v_source_race_id.iloc[0] == races.race_id.iloc[0]
    assert len(result) == len(obs)
    pd.testing.assert_frame_equal(result[obs.columns], obs, check_exact=True)


def test_zero_bad15_and_hurdle_bit_copy():
    obs, races, audit = fixture()
    # A clipped run need not be inverse-reconstructible from its raw clock.
    obs.loc[1, ["spdfig_z", "time_s"]] = [5., 1.]
    result = P.transfer_v(obs, races, audit)
    zero = result.variant_fast_sec_per_km.eq(0)
    P.float64_exact(result.loc[zero, "corrected_spdfig_z"], obs.loc[zero, "spdfig_z"])
    assert result.loc[result.known_bad_race_zero].shape[0] == 15
    assert result.loc[result.track_type.eq("障"), "variant_fast_sec_per_km"].eq(0).all()
    assert result.loc[~result.v_source_found, "v_source_race_id"].isna().all()


@pytest.mark.parametrize("column,value", [
    ("race_date", pd.Timestamp("2025-01-02")), ("venue_code", "06"), ("going", "重"),
    ("distance", 1200), ("surface", "dirt"),
])
def test_all_transfer_metadata_must_match(column, value):
    obs, races, audit = fixture()
    audit.loc[0, column] = value
    with pytest.raises(ValueError, match="metadata mismatch"):
        P.transfer_v(obs, races, audit)


def test_unregistered_missing_and_wrong_bad_key_count_fail():
    obs, races, audit = fixture()
    with pytest.raises(ValueError, match="unregistered"):
        P.transfer_v(obs, races, audit.iloc[1:])
    with pytest.raises(ValueError, match="exactly15"):
        P.transfer_v(obs.iloc[:-1], races, audit)


def test_hurdle_nonzero_and_v_outside_bounds_fail():
    obs, races, audit = fixture()
    with pytest.raises(ValueError, match="nonflat"):
        P.transfer_v(obs, races, audit.assign(variant_fast_sec_per_km=[.5, 0., .1]))
    with pytest.raises(ValueError, match="bounds"):
        P.transfer_v(obs, races, audit.assign(variant_fast_sec_per_km=[2.1, 0., 0.]))


def test_shift_clip_and_same_day_exclusion():
    obs, races, audit = fixture()
    obs.loc[0, ["spdfig_z", "time_s"]] = [-5., 20.]
    result = P.transfer_v(obs, races, audit)
    assert result.corrected_spdfig_z.iloc[0] == -5.
    target = obs.iloc[:1][P.KEYS + ["race_date"]].copy()
    same = P.replacement_features(obs, result, target)
    assert same.original_asof_spdfig_count.iloc[0] == 0.
    assert same.candidate_asof_spdfig_count.iloc[0] == 0.
    assert pd.isna(same.candidate_asof_spdfig_last.iloc[0])
    target["race_date"] += pd.Timedelta(days=1)
    later = P.replacement_features(obs, result, target)
    assert later.candidate_asof_spdfig_count.iloc[0] == 1.


@dataclass(frozen=True)
class Matrix:
    frame: pd.DataFrame
    feature_cols: list
    categorical_cols: list
    build_audit: dict


def matrix_fixture():
    frame = pd.DataFrame({"race_id": ["202501010101", "202501010101", "202501010102"],
                          "horse_id": ["h1", "h2", "new"],
                          "race_date": pd.to_datetime(["2025-01-01"]*2 + ["2025-01-02"]),
                          "race_class": pd.Categorical(["C1", "C1", "OP"], categories=["C1", "OP", "unused"]),
                          "prev_weight": [480., np.nan, 500.], "win": [1, 0, 0]})
    frame.index = pd.Index([11, 7, 29], name="frozen_index")
    for col in P.REPLACE_COLUMNS:
        frame[col] = [0., 1., np.nan] if col != "asof_spdfig_count" else [2., 3., 0.]
    replacement = frame[P.KEYS + ["race_date"]].reset_index(drop=True).copy()
    for col in P.REPLACE_COLUMNS:
        replacement[f"original_{col}"] = frame[col].to_numpy(float)
        replacement[f"candidate_{col}"] = frame[col].to_numpy(float)
        if col != "asof_spdfig_count":
            replacement.loc[0, f"candidate_{col}"] = -.5
    return Matrix(frame, ["race_class", "prev_weight"] + P.REPLACE_COLUMNS, ["race_class"], {"original": True}), replacement


def test_zero_same_assignment_preserves_entire_matrix_index_categories():
    matrix, replacement = matrix_fixture()
    original = matrix.frame.copy()
    zero = P.replace_matrix(matrix, replacement, zero=True)
    pd.testing.assert_frame_equal(zero.frame, original, check_exact=True)
    assert zero.frame.index.identical(matrix.frame.index)
    np.testing.assert_array_equal(zero.frame.race_class.cat.codes, matrix.frame.race_class.cat.codes)
    assert zero.feature_cols is matrix.feature_cols
    assert zero.categorical_cols is matrix.categorical_cols
    assert zero.build_audit is matrix.build_audit
    pd.testing.assert_frame_equal(matrix.frame, original, check_exact=True)


def test_candidate_only_five_values_and_count_missing_unchanged():
    matrix, replacement = matrix_fixture()
    candidate = P.replace_matrix(matrix, replacement)
    pd.testing.assert_frame_equal(candidate.frame.drop(columns=P.REPLACE_COLUMNS), matrix.frame.drop(columns=P.REPLACE_COLUMNS), check_exact=True)
    assert candidate.frame.asof_spdfig_last.iloc[0] == -.5
    P.float64_exact(candidate.frame.asof_spdfig_count, matrix.frame.asof_spdfig_count)
    assert candidate.frame.dtypes.equals(matrix.frame.dtypes)


def test_key_order_old_float64_and_nan_mismatch_fail():
    matrix, replacement = matrix_fixture()
    with pytest.raises(AssertionError):
        P.replace_matrix(matrix, replacement.iloc[::-1])
    with pytest.raises(AssertionError):
        P.replace_matrix(matrix, replacement.assign(original_asof_spdfig_last=100.))
    with pytest.raises(AssertionError):
        P.replace_matrix(matrix, replacement.assign(candidate_asof_spdfig_last=0.))
    with pytest.raises(ValueError, match="nativefloat64"):
        P.replace_matrix(Matrix(matrix.frame.assign(asof_spdfig_last=matrix.frame.asof_spdfig_last.astype(np.float32)), matrix.feature_cols, matrix.categorical_cols, {}), replacement)


def test_finite_bit_contract_does_not_hide_signed_zero():
    with pytest.raises(AssertionError):
        P.float64_exact([0.], [-0.])
    P.float64_exact([np.nan, 1.], [np.nan, 1.])


def test_serialized_date_resolution_only_is_normalized_without_mutation(tmp_path):
    observations, _, _ = fixture()
    observations["race_date"] = observations.race_date.astype("datetime64[s]")
    path = tmp_path / "original.parquet"
    observations.to_parquet(path, index=False)
    saved = pd.read_parquet(path)
    assert observations.race_date.dtype != saved.race_date.dtype
    before = observations.copy()
    evidence = P.compare_original_observations(observations, saved)
    assert evidence["all_ns_dates_exact"]
    assert evidence["float64_numeric_finite_bits_nan_exact"]
    pd.testing.assert_frame_equal(observations, before, check_exact=True)
    altered_date = saved.copy()
    altered_date.loc[0, "race_date"] += pd.Timedelta(days=1)
    with pytest.raises(AssertionError):
        P.compare_original_observations(observations, altered_date)
    with pytest.raises(AssertionError):
        P.compare_original_observations(observations, saved.assign(time_s=saved.time_s + 1e-12))
    with pytest.raises(AssertionError):
        P.compare_original_observations(observations, saved.assign(spdfig_z=saved.spdfig_z.astype(np.float32)))
