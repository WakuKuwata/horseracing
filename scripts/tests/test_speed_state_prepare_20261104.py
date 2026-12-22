from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = spec_from_file_location("tested_speed_prepare", ROOT / "scripts/roi_explore/speed_state_20261104/prepare.py")
P = module_from_spec(spec)
spec.loader.exec_module(P)


def frames():
    # 51 independent race-days so only race51's cell has 50 prior samples.
    r = pd.DataFrame({"race_id": [f"20070101{i:04d}" for i in range(51)],
                      "race_date": pd.date_range("2007-01-01", periods=51),
                      "venue_code": "01", "track_type": "芝", "distance": 1600, "going": "良"})
    h = pd.DataFrame({"race_id": r.race_id, "horse_id": [f"h{i}" for i in range(51)], "horse_number": 1})
    rr = h[["race_id", "horse_id"]].copy()
    rr["finish_time"] = pd.to_timedelta(90+np.arange(51)%5, unit="s")
    rr["result_status"] = "finished"
    return P.original.Frames(races=r, race_horses=h, race_results=rr)


def test_original_z_parity_min50_and_same_day_exclusion():
    f = frames()
    x = P.build_observations(f)
    assert len(x) == 1
    assert x.race_id.iloc[0] == f.races.race_id.iloc[-1]
    expected = (np.mean(90+np.arange(50)%5)-90)/np.std(90+np.arange(50)%5)
    np.testing.assert_allclose(x.spdfig_z.iloc[0], expected)
    f.races.loc[50, "race_date"] = f.races.race_date.iloc[49]
    assert P.build_observations(f).empty


def test_nonfinishers_missing_time_no_update_and_global_surface():
    f = frames()
    f.race_results.loc[50, "result_status"] = "stopped"
    assert P.build_observations(f).empty
    f.race_results.loc[50, "result_status"] = "finished"
    f.race_results.loc[50, "finish_time"] = pd.NaT
    assert P.build_observations(f).empty


def test_same_horse_day_rejected_before_clock_eligibility():
    f = frames()
    f.races.loc[1, "race_date"] = f.races.race_date.iloc[0]
    f.race_horses.loc[1, "horse_id"] = f.race_horses.horse_id.iloc[0]
    f.race_results.loc[1, "horse_id"] = f.race_results.horse_id.iloc[0]
    f.race_results.loc[1, "result_status"] = "stopped"
    with pytest.raises(ValueError, match="horse/day"):
        P.validate_frames(f)


def test_original_input_preserved_labels_cannot_enter_features():
    f = frames()
    obs = P.build_observations(f)
    t = pd.DataFrame({"race_id": ["201001010101"], "horse_id": [f.race_horses.horse_id.iloc[-1]],
                      "race_date": pd.to_datetime(["2010-01-01"]), "won": [1], "payout_yen": [99999.]})
    a = P.add_features(obs, t)
    pd.testing.assert_frame_equal(a[t.columns], t)
    other = t.copy()
    other["won"], other["payout_yen"] = 0, 0.
    b = P.add_features(obs, other)
    pd.testing.assert_frame_equal(a[P.features.EXTRA], b[P.features.EXTRA])
