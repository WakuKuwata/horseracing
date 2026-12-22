import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/distance_response_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("distance_response_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    obs = pd.DataFrame({"race_id": ["past"], "horse_id": ["h"], "race_date": [pd.Timestamp("2020-01-01").date()],
        "spdfig_z": [1.], "time_s": [100.], "result_status": ["finished"]})
    meta = pd.DataFrame({"race_id": ["past"], "race_date": pd.to_datetime(["2020-01-01"]),
        "track_type": ["芝"], "distance": [1600.], "going": ["良"], "other": ["ignored"]})
    target = pd.DataFrame({"race_id": ["now"], "horse_id": ["h"], "race_date": ["2020-02-01"],
        "track_type": ["芝"], "distance": [1600.], "going": ["重"], "variant_spdfig_count": [1],
        "variant_spdfig_avg": [1.], "original_missing": [np.nan], "original_signed_zero": [-0.]})
    return obs, meta, target


def test_exact_metadata_join_and_all_original_float_bits_preserved():
    obs, meta, target = materials()
    enriched = P.F.enrich_observations(obs, meta)
    P.assert_original_unchanged(obs, enriched)
    result, audit = P.append_features(target, enriched)
    P.assert_original_unchanged(target, result)
    assert np.signbit(result.original_signed_zero.iloc[0])
    assert audit["used_observation_pairs"] == audit["rowwise_ridge_descriptor_solves"] == 1
    assert "going" not in enriched and "jointcond_going_code" not in enriched
    np.testing.assert_array_equal(result[P.EXTRA].to_numpy(float), [[0., 0., 0., 1.]])


@pytest.mark.parametrize("change", ["duplicate_metadata", "missing_race", "wrong_date", "invalid_distance", "duplicate_observation"])
def test_enrichment_refuses_ambiguous_or_mismatched_provenance(change):
    obs, meta, _ = materials()
    if change == "duplicate_metadata":
        meta = pd.concat([meta, meta])
    elif change == "missing_race":
        meta.loc[0, "race_id"] = "other"
    elif change == "wrong_date":
        meta.loc[0, "race_date"] = pd.Timestamp("2020-01-02")
    elif change == "invalid_distance":
        meta.loc[0, "distance"] = 0.
    else:
        obs = pd.concat([obs, obs])
    with pytest.raises(ValueError):
        P.F.enrich_observations(obs, meta)


def test_existing_extra_columns_cannot_be_silently_replaced():
    obs, meta, target = materials()
    target[P.EXTRA[0]] = 999.
    with pytest.raises(ValueError, match="overwrite"):
        P.append_features(target, P.F.enrich_observations(obs, meta))


def test_bit_check_detects_signed_zero_change_even_when_numeric_values_equal():
    original = pd.DataFrame({"x": [-0.]})
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(original, pd.DataFrame({"x": [0.]}))
