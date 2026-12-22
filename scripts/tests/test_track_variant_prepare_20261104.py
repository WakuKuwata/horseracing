"""Pure saved-material joins and append-only preparation contracts."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_20261104/prepare.py"
spec = importlib.util.spec_from_file_location("track_variant_test_prepare", SOURCE)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def metadata():
    races = pd.DataFrame({"race_id": ["202005010101", "202005010102"],
                          "race_date": pd.to_datetime(["2020-01-01", "2020-01-01"]).astype("datetime64[ms]"),
                          "venue_code": ["05", "05"], "track_type": ["turf", "jump"],
                          "distance": [1600, 3000], "going": ["良", "良"],
                          "race_class": ["オープン", "JG1"], "race_number": [1., 2.]})
    raw = races.iloc[:1][P.META + ["race_class"]].copy()
    raw["race_date"] = raw.race_date.astype("datetime64[ns]")
    raw["grade"] = "A"
    raw["odds"] = 10.
    return races, raw


def test_grade_metadata_value_join_and_nonflat_retained():
    races, raw = metadata()
    result = P.attach_class_metadata(races, raw)
    assert len(result) == len(races)
    assert result.grade.iloc[0] == "A"
    assert result.race_class.iloc[1] == "JG1"
    assert result.grade.iloc[1] is None
    assert "odds" not in result
    assert P.features.canonical_class(result.race_class.iloc[0], result.grade.iloc[0]) == "G1"
    pd.testing.assert_frame_equal(races, metadata()[0], check_exact=True)


@pytest.mark.parametrize("column,value", [("venue_code", "06"), ("distance", 1800), ("track_type", "dirt"), ("race_date", pd.Timestamp("2020-01-02"))])
def test_metadata_mismatch_fails(column, value):
    races, raw = metadata()
    raw.loc[0, column] = value
    with pytest.raises(ValueError, match="metadata mismatch"):
        P.attach_class_metadata(races, raw)


def test_metadata_duplicate_disagreement_and_missing_flat_fail():
    races, raw = metadata()
    conflict = pd.concat([raw, raw.assign(grade="B")], ignore_index=True)
    with pytest.raises(ValueError, match="Inconsistent"):
        P.attach_class_metadata(races, conflict)
    with pytest.raises(ValueError, match="missing"):
        P.attach_class_metadata(races, raw.iloc[:0])


def test_append_only_preserves_all_old_values_and_observation_age_count():
    observations = pd.DataFrame({"race_id": ["201905010101", "201905010102"], "horse_id": ["h", "h"],
                                 "race_date": pd.to_datetime(["2019-01-01", "2019-02-01"]), "spdfig_z": [0., 1.]})
    target = pd.DataFrame({"race_id": ["202005010101", "202005010101"], "horse_id": ["h", "new"],
                           "race_date": pd.to_datetime(["2020-01-01"]*2), "payout_yen": [100, 0],
                           "sample": pd.Categorical(["a", "b"])})
    extra = P.features.STATIC_BUILDER.history_features(observations, target)
    for col in P.features.STATIC_BUILDER.EXTRA + ["speed_last_observation_date"]:
        target[col] = extra[col].to_numpy()
    P.assert_original_static(observations, target)
    with pytest.raises(AssertionError):
        P.assert_original_static(observations, target.assign(asof_spdfig_last=100.))
    corrected = observations.copy()
    corrected.spdfig_z = [-.2, .6]
    result = P.append_features(target, corrected)
    pd.testing.assert_frame_equal(result[target.columns], target, check_exact=True)
    assert result.variant_spdfig_count.tolist() == [2., 0.]
    np.testing.assert_array_equal(result.variant_spdfig_age_days, target.asof_spdfig_age_days)
    assert result.variant_spdfig_last.iloc[0] == .6
    assert pd.isna(result.variant_spdfig_last.iloc[1])
    with pytest.raises(ValueError, match="already present"):
        P.append_features(result, corrected)


def test_original_clock_recomputation_matches_saved_exactly():
    races, results, entries = [], [], []
    for i in range(52):
        rid = f"{i+1:012d}"
        day = pd.Timestamp("2019-01-01") + pd.Timedelta(days=i)
        races.append({"race_id": rid, "race_date": day, "venue_code": "05", "track_type": "turf", "distance": 1000, "going": "良"})
        for j in range(2):
            entries.append({"race_id": rid, "horse_id": f"h{j}"})
            results.append({"race_id": rid, "horse_id": f"h{j}", "result_status": "finished", "finish_time": pd.Timedelta(seconds=60+i%3+j)})
    frames = P.original.original.Frames(races=pd.DataFrame(races), race_horses=pd.DataFrame(entries), race_results=pd.DataFrame(results))
    saved = P.original.build_observations(frames)
    enriched = P.enrich_original_observations(frames, saved)
    pd.testing.assert_frame_equal(enriched[saved.columns], saved, check_exact=True)
    assert enriched.result_status.eq("finished").all()
    with pytest.raises(AssertionError):
        P.enrich_original_observations(frames, saved.assign(spdfig_z=saved.spdfig_z+1e-5))
