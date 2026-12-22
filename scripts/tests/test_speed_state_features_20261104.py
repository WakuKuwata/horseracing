from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = spec_from_file_location("tested_speed_state", ROOT / "scripts/roi_explore/speed_state_20261104/features.py")
F = module_from_spec(spec)
spec.loader.exec_module(F)


def observations():
    return pd.DataFrame({"race_id": ["200701010101", "200801010101", "200901010101"],
                         "horse_id": ["a"]*3, "race_date": pd.to_datetime(["2007-01-01", "2008-01-01", "2009-01-01"]),
                         "spdfig_z": [2., -1., 4.]})


def targets(days, horses=None):
    return pd.DataFrame({"race_id": [f"20260101{i:04d}" for i in range(len(days))],
                         "horse_id": horses or ["a"]*len(days), "race_date": pd.to_datetime(days)})


def test_hand_computed_first_and_second_updates():
    days = np.array(["2007-01-01", "2008-01-01"], dtype="datetime64[ns]")
    path = F.filter_path([2., -1.], days)
    np.testing.assert_allclose(path[0], [1., .5, 1.])
    # 365 days: Pprior=.75, K=3/7, mean=1-6/7, P=3/7.
    np.testing.assert_allclose(path[1], [1/7, 3/7, -6/7])


def test_first_prior_does_not_accumulate_unobserved_lifetime():
    x = F.filter_path([2.], np.array(["2026-01-01"], dtype="datetime64[ns]"))
    np.testing.assert_allclose(x[0], [1., .5, 1.])


def test_strict_day_age_sd_and_sample_sd():
    o = observations()
    t = targets(["2007-01-01", "2007-01-02", "2008-01-01", "2008-01-02"])
    x = F.history_features(o, t)
    assert x.asof_spdfig_count.tolist() == [0., 1., 1., 2.]
    assert x.loc[0, F.STATE].isna().all()
    assert np.isnan(x.asof_spdfig_sample_sd.iloc[1])
    assert x.asof_spdfig_age_days.tolist()[1:] == [1., 365., 1.]
    np.testing.assert_allclose(x.asof_spdstate_mean.iloc[1:3], [1., 1.])
    np.testing.assert_allclose(x.asof_spdstate_sd.iloc[2], np.sqrt(.75))
    np.testing.assert_allclose(x.asof_spdfig_sample_sd.iloc[3], np.std([2., -1.], ddof=1))


def test_queries_do_not_update_state_and_future_is_irrelevant():
    o = observations()
    full = targets(["2007-06-01", "2007-07-01", "2008-02-01"])
    a = F.history_features(o, full)
    b = F.history_features(o.iloc[:2], full.iloc[[2]].reset_index(drop=True))
    np.testing.assert_array_equal(a.loc[2, F.EXTRA].to_numpy(float), b.loc[0, F.EXTRA].to_numpy(float))
    changed = o.copy()
    changed.loc[2, "spdfig_z"] = -5.
    pd.testing.assert_frame_equal(a, F.history_features(changed, full))


def test_no_observation_missing_run_does_not_change_state():
    o = observations().iloc[:1]
    a = F.history_features(o, targets(["2007-02-01", "2007-04-01"]))
    assert a.asof_spdfig_count.tolist() == [1., 1.]
    assert a.asof_spdstate_mean.tolist() == [1., 1.]
    assert a.asof_spdstate_sd.iloc[1] > a.asof_spdstate_sd.iloc[0]
    b = F.history_features(o, targets(["2007-04-01"], ["unknown"]))
    assert b.asof_spdfig_count.iloc[0] == 0
    assert b[F.EXTRA].drop(columns="asof_spdfig_count").isna().all().all()


def test_static_summaries_exact_pandas_prefix():
    o = observations()
    x = F.history_features(o, targets(["2010-01-01"]))
    z = o.spdfig_z
    np.testing.assert_allclose(x[F.STATIC[:6]].iloc[0], [z.mean(), z.max(), z.tail(3).mean(), z.iloc[-1], 3, z.std(ddof=1)])


def test_ambiguous_horse_day_and_noncalendar_rejected():
    o = observations()
    o.loc[1, "race_date"] = o.loc[0, "race_date"]
    with pytest.raises(ValueError, match="Ambiguous"):
        F.history_features(o, targets(["2010-01-01"]))
    with pytest.raises(ValueError, match="calendar"):
        F.history_features(observations(), targets(["2010-01-01 01:00:00"]))


def test_empty_observations():
    x = F.history_features(observations().iloc[:0], targets(["2010-01-01"]))
    assert x.asof_spdfig_count.iloc[0] == 0
    assert x[F.STATE].isna().all().all()
