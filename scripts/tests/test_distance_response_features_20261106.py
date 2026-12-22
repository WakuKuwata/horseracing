import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/distance_response_20261106/features.py"
spec = importlib.util.spec_from_file_location("distance_response_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def observations():
    return pd.DataFrame({"race_id": ["r1", "r2", "r3", "r4"], "horse_id": ["h"]*4,
        "race_date": ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"],
        "spdfig_z": [1., -1., 2., -.5], "distance": [1600., 2000., 1600., 1800.],
        "going": ["良", "重", None, "良"], "track_type": ["芝", "turf", "芝", "ダ"]})


def target(**values):
    return pd.DataFrame({"race_id": ["now"], "horse_id": ["h"], "race_date": ["2020-03-01"],
                         "distance": [1800.], "track_type": ["芝"], "going": ["良"]}).assign(**values)


def independent_matrix(z, distances, ages, distance):
    x = np.column_stack([np.asarray(distances)/400., -np.asarray(ages)/365.])
    weights = np.exp(-np.asarray(ages)/365.)
    center = np.average(x, weights=weights, axis=0)
    xc = x-center
    zc = z-np.average(z, weights=weights)
    matrix = xc.T@(weights[:, None]*xc)+np.diag([5., 5.])
    beta = np.linalg.solve(matrix, xc.T@(weights*zc))
    dx = distance/400.-center[0]
    return np.array([beta[0], beta[0]*dx, dx*dx*np.linalg.inv(matrix)[0, 0], weights.sum()**2/(weights@weights)])


def test_centered_joint_ridge_matches_matrix_solve_with_exact_day_exclusion():
    out = F.history_features(observations(), target())
    expected = independent_matrix(np.array([1., -1.]), np.array([1600., 2000.]), np.array([60., 29.]), 1800.)
    np.testing.assert_allclose(out[F.EXTRA].iloc[0], expected, atol=1e-14, rtol=0)
    assert out[F.LAST].iloc[0] == pd.Timestamp("2020-02-01")
    audit = out.attrs["feature_audit"]
    assert audit["used_observation_pairs"] == 2
    assert audit["rowwise_ridge_descriptor_solves"] == 1
    assert audit["constant_distance_rows"] == 0


def test_future_same_day_prices_results_going_and_other_surface_cannot_change_features():
    obs = observations()
    first = F.history_features(obs, target())
    obs.loc[obs.race_date.ge("2020-03-01"), "spdfig_z"] = 999.
    obs.loc[obs.track_type.eq("ダ"), "race_date"] = "2019-12-01"
    obs["going"], obs["won"], obs["odds"] = "unknown", True, 999.
    t = target(going="unknown").assign(won=True, odds=1., finish_order=1)
    pd.testing.assert_frame_equal(first, F.history_features(obs, t), check_exact=True)


@pytest.mark.parametrize("surface,expected", [("芝", "turf"), ("ｔｕｒｆ", "turf"), (" ダート ", "dirt"),
    ("dirt", "dirt"), ("TURF", None), ("障", None), ("unknown", None), (None, None)])
def test_surface_normalization_is_exact_after_nfkc_without_casefold(surface, expected):
    assert F.surface(surface) == expected


def test_no_history_unsupported_invalid_and_single_observation_have_distinct_support():
    t = pd.concat([target(horse_id="new"), target(track_type="障", race_id="other"),
                   target(distance=np.nan, race_id="bad"), target(distance=0., race_id="zero"),
                   target(race_id="one", race_date="2020-02-01")], ignore_index=True)
    out = F.history_features(observations(), t)
    assert out.iloc[0][F.EXTRA[:3]].isna().all() and out.iloc[0][F.EXTRA[3]] == 0.
    assert out.iloc[1:4][F.EXTRA].isna().all().all() and out[F.LAST].iloc[:4].isna().all()
    np.testing.assert_array_equal(out[F.EXTRA].iloc[4], [0., 0., .05, 1.])
    assert out.attrs["feature_audit"]["single_observation_rows"] == 1


def test_actual_weight_scale_affects_ridge_even_when_effective_n_does_not():
    z, distances, ages = np.array([1., -1.]), np.array([1600., 2400.]), np.array([30., 60.])
    fresh = F.response(z, distances, ages, 2200.)[0]
    old = F.response(z, distances, ages+3650., 2200.)[0]
    assert abs(old[0]) < abs(fresh[0])*1e-3
    assert old[3] == pytest.approx(fresh[3], abs=1e-14)
    assert old[2] > fresh[2]


def test_all_true_weights_underflow_retains_support_and_zero_ridge_moments():
    z, distances, ages = np.array([1., -1.]), np.array([1600., 2400.]), np.array([1e6, 1e6+1])
    out, underflow = F.response(z, distances, ages, 2800.)
    relative = np.exp(-(ages-ages.min())/365.)
    xbar = relative@(distances/400.)/relative.sum()
    assert underflow and out[0] == out[1] == 0.
    assert out[2] == pytest.approx((7.-xbar)**2/5., abs=1e-13)
    assert out[3] == pytest.approx(relative.sum()**2/(relative@relative), abs=1e-13)


def test_single_or_constant_distance_zero_slope_does_not_claim_zero_leverage():
    out, _ = F.response(np.array([1., -1.]), np.array([1600., 1600.]), np.array([30., 60.]), 2400.)
    assert out[0] == out[1] == 0.
    assert out[2] == pytest.approx(.8, abs=1e-14) and 1 < out[3] < 2


def test_centered_intercept_and_nuisance_origin_invariance():
    z, distances, ages = np.array([1., -1., .5]), np.array([1600., 2400., 2800.]), np.array([30., 60., 90.])
    a = F.response(z, distances, ages, 2000.)[0]
    b = F.response(z+100., distances, ages, 2000.)[0]
    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
    np.testing.assert_allclose(a, independent_matrix(z, distances, ages, 2000.), atol=1e-14, rtol=0)


def test_distance_response_novelty_with_same_joint_kernel_and_speed_inputs():
    day = pd.Timestamp("2021-01-01")
    ages, z = np.array([30., 60., 90., 120.]), np.array([1., -1., .5, 0.])
    a = pd.DataFrame({"race_id": ["a", "b", "c", "d"], "horse_id": ["h"]*4,
        "race_date": day-pd.to_timedelta(ages, unit="D"), "track_type": "芝", "distance": [1600., 2400., 2800., 2000.],
        "going": "良", "spdfig_z": z})
    b = a.assign(distance=[2400., 1600., 2800., 2000.])
    w = np.exp(-ages/365.)
    ka = np.exp(-.5*((a.distance.to_numpy()-2000.)/400.)**2)
    kb = np.exp(-.5*((b.distance.to_numpy()-2000.)/400.)**2)
    np.testing.assert_array_equal(ka, kb)
    assert (w*ka)@z/(w*ka).sum() == (w*kb)@z/(w*kb).sum()
    pd.testing.assert_series_equal(a.spdfig_z, b.spdfig_z)
    fa = F.history_features(a, target(race_date=day, distance=2000.))
    fb = F.history_features(b, target(race_date=day, distance=2000.))
    assert fa[F.EXTRA[0]].iloc[0] < 0 < fb[F.EXTRA[0]].iloc[0]
    assert fa[F.EXTRA[1]].iloc[0] > 0 > fb[F.EXTRA[1]].iloc[0]
    np.testing.assert_array_equal(fa[F.EXTRA[3]], fb[F.EXTRA[3]])


def test_target_and_observation_order_preserve_identity_and_numeric_result():
    obs = observations()
    targets = pd.concat([target(), target(race_id="later", race_date="2020-05-01")], ignore_index=True)
    a = F.history_features(obs, targets)
    b = F.history_features(obs.iloc[::-1], targets.iloc[::-1]).iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_ambiguous_day_noncalendar_and_nonfinite_history_fail_closed():
    obs = observations()
    obs.loc[1, "race_date"] = obs.loc[0, "race_date"]
    with pytest.raises(ValueError, match="same horse/day"):
        F.history_features(obs, target())
    with pytest.raises(ValueError, match="calendar"):
        F.history_features(observations(), target(race_date="2020-03-01 00:01:00"))
    with pytest.raises(ValueError, match="Nonfinite"):
        F.history_features(observations().assign(spdfig_z=np.nan), target())


def test_tiny_slope_and_delta_snap_independently_to_positive_zero():
    out, _ = F.response(np.array([1e-13, -1e-13]), np.array([1600., 2400.]), np.array([30., 60.]), 2000.)
    assert out[0] == out[1] == 0. and not np.signbit(out[:2]).any()
