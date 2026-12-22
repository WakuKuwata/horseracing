import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/joint_condition_speed_20261106/features.py"
spec = importlib.util.spec_from_file_location("jointcond_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def observations():
    return pd.DataFrame({"race_id": ["r1", "r2", "r3", "r4"], "horse_id": ["h"]*4,
        "race_date": ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"],
        "spdfig_z": [1., -1., 2., -.5], "distance": [1600., 2000., 1600., 1800.],
        "going": ["良", "重", None, "良"], "track_type": ["芝", "turf", "芝", "ダ"]})


def target(**values):
    return pd.DataFrame({"race_id": ["now"], "horse_id": ["h"], "race_date": ["2020-03-01"],
                         "distance": [1600.], "track_type": ["芝"], "going": ["良"]}).assign(**values)


def test_direct_known_weights_recency_reference_and_exact_day_exclusion():
    obs, t = observations(), target()
    out = F.history_features(obs, t)
    age = np.array([60., 29.])
    w0 = np.exp(-age/365)
    w = w0*np.exp(-.5*np.square(np.array([0., 400.])/400))*[1., .5]
    z = np.array([1., -1.])
    mean, base = w@z/w.sum(), w0@z/w0.sum()
    expected = [mean, mean-base, w.sum()**2/(w@w), w.sum()/w0.sum()]
    np.testing.assert_allclose(out[F.EXTRA].iloc[0], expected, atol=1e-14, rtol=0)
    assert out[F.LAST].iloc[0] == pd.Timestamp("2020-02-01")
    audit = out.attrs["feature_audit"]
    assert audit["used_observation_pairs"] == 2
    assert audit["known_equal_going_pairs"] == audit["known_different_going_pairs"] == 1


def test_future_same_day_prices_outcomes_and_other_surface_cannot_change_features():
    obs = observations()
    first = F.history_features(obs, target())
    obs.loc[obs.race_date.ge("2020-03-01"), "spdfig_z"] = 999.
    obs.loc[obs.track_type.eq("ダ"), "race_date"] = "2019-12-01"
    obs["won"], obs["odds"] = True, 999.
    t = target().assign(won=True, odds=1., finish_order=1)
    pd.testing.assert_frame_equal(first, F.history_features(obs, t), check_exact=True)


@pytest.mark.parametrize("surface,expected", [("芝", "turf"), ("ｔｕｒｆ", "turf"), (" ダート ", "dirt"),
    ("dirt", "dirt"), ("TURF", None), ("障", None), ("unknown", None)])
def test_surface_normalization_is_exact_after_nfkc_without_casefold(surface, expected):
    assert F.surface(surface) == expected


def test_going_normalization_unknown_neutral_and_not_counted_as_match():
    assert [F.going(x) for x in ["良", " 稍 ", "稍重", "重", "不", "不良", "?", None]] == [0, 1, 1, 2, 3, 3, None, None]
    obs = observations().iloc[:2].copy()
    unknown = F.history_features(obs, target(going="unknown"))
    all_same = F.history_features(obs.assign(going="良"), target())
    np.testing.assert_array_equal(unknown[F.EXTRA], all_same[F.EXTRA])
    assert unknown.attrs["feature_audit"]["unknown_neutral_going_pairs"] == 2
    assert unknown.attrs["feature_audit"]["known_equal_going_pairs"] == 0


def test_empty_past_and_unsupported_targets_have_distinct_missingness():
    obs = observations()
    t = pd.concat([target(horse_id="new"), target(track_type="障", race_id="other"),
                   target(distance=np.nan, race_id="bad"), target(distance=0., race_id="zero")], ignore_index=True)
    out = F.history_features(obs, t)
    assert out.iloc[0][F.EXTRA[:2]].isna().all()
    np.testing.assert_array_equal(out.iloc[0][F.EXTRA[2:]].to_numpy(float), [0., 0.])
    assert out.iloc[1:][F.EXTRA].isna().all().all() and out[F.LAST].isna().all()


def test_logweight_underflow_keeps_conditional_mean_and_effective_n_defined():
    obs = observations().iloc[:1]
    result = F.history_features(obs, target(distance=1_000_000.))
    np.testing.assert_array_equal(result[F.EXTRA].iloc[0], [1., 0., 1., 0.])
    mean, n, total = F._weighted(np.array([1., -1.]), np.array([-1e6, -1e6-1.]))
    assert mean == pytest.approx((1-np.exp(-1))/(1+np.exp(-1)), abs=1e-15)
    assert 1 < n < 2 and np.isfinite(total)


def test_mean_and_delta_snap_from_separate_raw_values():
    obs = observations().iloc[:1].copy()
    obs["spdfig_z"] = -1e-13
    out = F.history_features(obs, target())
    np.testing.assert_array_equal(out[F.EXTRA[:2]], [[0., 0.]])
    assert not np.signbit(out[F.EXTRA[:2]].to_numpy(float)).any()


def test_joint_condition_novelty_preserves_static_and_marginal_summaries():
    day = pd.Timestamp("2021-01-01")
    ages = np.array([30., 60., 90., 120.])
    w0 = np.exp(-ages/365.)
    z = np.array([1., 1., -1., -1.])/w0
    obs = pd.DataFrame({"race_id": ["a", "b", "c", "d"], "horse_id": ["h"]*4,
        "race_date": day-pd.to_timedelta(ages, unit="D"), "track_type": "芝", "distance": [1600., 2400., 1600., 2400.],
        "going": ["良", "重", "重", "良"], "spdfig_z": z})
    alternative = obs.assign(going=["重", "良", "良", "重"])
    # All static z summaries have identical inputs; all three marginal weighted numerators are0.
    np.testing.assert_array_equal(obs.spdfig_z, alternative.spdfig_z)
    distance = np.exp(-.5*np.square((obs.distance.to_numpy()-1600.)/400.))
    for frame in (obs, alternative):
        go = np.where(frame.going.eq("良"), 1., .5)
        for weights in (w0, w0*distance, w0*go):
            assert abs(weights@z/weights.sum()) < 1e-15
    t = target(race_date="2021-01-01")
    a, b = F.history_features(obs, t), F.history_features(alternative, t)
    assert a[F.EXTRA[0]].iloc[0] > 0 > b[F.EXTRA[0]].iloc[0]


def test_ambiguous_observation_day_and_noncalendar_target_fail_closed():
    obs = observations()
    obs.loc[1, "race_date"] = obs.loc[0, "race_date"]
    with pytest.raises(ValueError, match="same horse/day"):
        F.history_features(obs, target())
    with pytest.raises(ValueError, match="calendar"):
        F.history_features(observations(), target(race_date="2020-03-01 00:01:00"))
