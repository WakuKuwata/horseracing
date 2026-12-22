"""Boundary, focal exclusion and future-invariance tests for observed DOB inputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/birth_maturity_20261106/features.py"
spec = importlib.util.spec_from_file_location("birth_maturity_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def events():
    return pd.DataFrame({"horse_id": ["a", "b", "c", "d"],
        "birth_date": ["2020-01-01", "2020-03-01", "2019-02-01", "2020-02-01"],
        "first_observed_date": ["2022-01-01", "2022-02-01", "2021-01-01", "2023-01-01"]})


def targets(day="2023-01-01"):
    return pd.DataFrame({"race_id": ["r"] * 5, "horse_id": ["a", "b", "c", "d", "nk:a"], "race_date": [day] * 5})


def test_exact_age_and_focal_excluded_same_birth_year_mean():
    g = F.history_features(events(), targets())
    np.testing.assert_allclose(g[F.EXTRA[0]][:3], [1096/30.4375, 1036/30.4375, 1430/30.4375])
    np.testing.assert_allclose(g[F.EXTRA[1]][:2], [60/30.4375, -60/30.4375])
    assert g.birth_peer_count.tolist() == [1, 1, 0, 0, 0]
    assert g[F.EXTRA[1]][2:].isna().all()
    assert g[F.EXTRA[0]][3:].isna().all()


def test_same_day_birth_observation_unavailable_then_available_next_day():
    before, after = (F.history_features(events(), targets(d)) for d in ["2023-01-01", "2023-01-02"])
    assert pd.isna(before.loc[3, F.EXTRA[0]]) and pd.notna(after.loc[3, F.EXTRA[0]])
    assert before.loc[3, "birth_reason"] == "no_prior_valid_DOB"
    assert before.loc[3, "birth_first_observed_date"] is pd.NaT
    assert after.loc[0, "birth_peer_count"] == 2


def test_future_conflict_cannot_invalidate_earlier_or_same_day_features():
    data = events()
    future = pd.DataFrame({"horse_id": ["a"], "birth_date": ["2020-02-02"], "first_observed_date": ["2023-01-02"]})
    amended = pd.concat([data, future], ignore_index=True)
    for day in ["2023-01-01", "2023-01-02"]:
        pd.testing.assert_frame_equal(F.history_features(data, targets(day)), F.history_features(amended, targets(day)), check_exact=True)
    later = F.history_features(amended, targets("2023-01-03"))
    assert later.loc[0, F.EXTRA].isna().all()
    assert later.loc[0, "birth_reason"] == "conflicting_prior_DOB"
    assert later.loc[0, "birth_conflict_observed_date"] == pd.Timestamp("2023-01-02")
    assert later.loc[1, "birth_peer_count"] == 1


def test_missing_and_new_ids_are_not_inferred_and_all_missing_peers_stay_nan():
    g = F.history_features(events(), targets().assign(horse_id=["missing", "nk:a", "x", "y", "z"]))
    assert g[F.EXTRA].isna().all().all() and g[F.LAST].isna().all()
    assert g.birth_peer_count.eq(0).all()


def test_same_birth_year_only_and_largest_source_may_be_peer():
    g = F.history_features(events(), targets("2023-01-02"))
    assert g.loc[0, F.LAST] == pd.Timestamp("2023-01-01")
    assert g.loc[0, "birth_peer_last_source_date"] == pd.Timestamp("2023-01-01")
    assert g.loc[2, F.LAST] == pd.Timestamp("2021-01-01")
    assert g.loc[2, "birth_peer_count"] == 0


def test_target_order_kept_and_labels_prices_do_not_enter_new_features():
    t = targets().iloc[::-1].reset_index(drop=True)
    before = F.history_features(events(), t)
    after = F.history_features(events().sample(frac=1, random_state=5), t.assign(won=True, odds=np.inf, age=-99))
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert before.horse_id.tolist() == t.horse_id.tolist()


@pytest.mark.parametrize("day", ["2020-01-01", "2055-01-01"])
def test_nonpositive_or_excessively_old_age_is_not_used(day):
    e = pd.DataFrame({"horse_id": ["a"], "birth_date": ["1980-01-01"], "first_observed_date": ["1981-01-01"]})
    g = F.history_features(e, targets(day))
    assert g[F.EXTRA].isna().all().all()


@pytest.mark.parametrize("change", ["duplicate", "futurebirth", "missingday", "intraday"])
def test_invalid_events_rejected(change):
    e = events()
    if change == "duplicate":
        e = pd.concat([e, e.iloc[:1]], ignore_index=True)
    elif change == "futurebirth":
        e.loc[0, "birth_date"] = "2024-01-01"
    elif change == "missingday":
        e.loc[0, "first_observed_date"] = None
    else:
        e.loc[0, "first_observed_date"] = "2022-01-01 12:00:00"
    with pytest.raises(ValueError):
        F.history_features(e, targets())


def test_target_duplicates_dates_and_overwrites_fail_closed():
    t = targets()
    with pytest.raises(ValueError):
        F.history_features(events(), pd.concat([t, t.iloc[:1]]))
    with pytest.raises(ValueError):
        F.history_features(events(), t.assign(birth_exact_age_months=0.))
    t.loc[0, "race_date"] = "2023-01-02"
    with pytest.raises(ValueError):
        F.history_features(events(), t)
