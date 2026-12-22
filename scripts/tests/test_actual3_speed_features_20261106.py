"""Actual-start selection, missingness, chronology, and old-window novelty."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "scripts/roi_explore/actual3_speed_20261106/features.py"
spec = importlib.util.spec_from_file_location("actual3_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
BASE = pd.Timestamp("2020-01-01")


def material(days, speeds, statuses=None, surfaces=None, horse="h"):
    ids = [f"R{d}" for d in days]
    dates = [BASE+pd.Timedelta(days=d) for d in days]
    races = pd.DataFrame({"race_id": ids, "race_date": dates, "track_type": surfaces or ["芝"]*len(days)})
    entries = pd.DataFrame({"race_id": ids, "horse_id": [horse]*len(days), "entry_status": statuses or ["started"]*len(days)})
    obs = pd.DataFrame([{"race_id": r, "horse_id": horse, "race_date": d, "spdfig_z": float(z)}
                        for r, d, z in zip(ids, dates, speeds) if z is not None], columns=F.KEYS+["race_date", "spdfig_z"])
    obs["race_date"] = pd.to_datetime(obs.race_date)
    obs["spdfig_z"] = obs.spdfig_z.astype(float)
    for frame in (races, entries, obs):
        for key in set(F.KEYS) & set(frame):
            frame[key] = frame[key].astype("str")
    return races, entries, obs


def targets(days=(100,), horse="h"):
    return pd.DataFrame({"race_id": [f"T{d}" for d in days], "horse_id": [horse]*len(days),
                         "race_date": [BASE+pd.Timedelta(days=d) for d in days]})


def result(days, speeds, day=100, **kwargs):
    return F.history_features(F.build_history(*material(days, speeds, **kwargs)), targets((day,)))


def test_selects_latest_actual_three_before_dropping_missing_speed():
    out = result([10, 20, 30, 40, 50], [-5, -4, 2, None, None])
    np.testing.assert_array_equal(out[F.EXTRA].iloc[0], [2., 1., 1/3, 1.])
    assert out[F.LAST].iloc[0] == BASE+pd.Timedelta(days=50)
    assert out.attrs["feature_audit"]["old_valid3_would_use_older_started_rows"] == 1


@pytest.mark.parametrize("days,speeds,expected", [
    ([10], [2], [2., 1., 1., 0.]),
    ([10, 20], [2, None], [2., 1., .5, 1.]),
    ([10, 20, 30], [2, None, -2], [0., 2., 2/3, 0.]),
    ([10, 20, 30, 40], [5, 1, 2, 3], [2., 3., 1., 0.]),
])
def test_actual_one_two_three_and_four_slots(days, speeds, expected):
    np.testing.assert_allclose(result(days, speeds)[F.EXTRA].iloc[0], expected, rtol=0, atol=0)


def test_zero_observation_and_all_missing_and_no_history_are_distinct():
    zero = result([10], [0.])
    np.testing.assert_array_equal(zero[F.EXTRA].iloc[0], [0., 1., 1., 0.])
    missing = result([10, 20], [None, None])
    assert np.isnan(missing[F.EXTRA[0]].iloc[0])
    np.testing.assert_array_equal(missing[F.EXTRA[1:]].iloc[0], [0., 0., 1.])
    assert missing[F.LAST].notna().all()
    no = result([10], [0.], day=10)
    np.testing.assert_array_equal(no[F.EXTRA].iloc[0], [np.nan, 0., np.nan, np.nan])
    assert no[F.LAST].isna().all()


def test_empty_history_and_empty_observations_are_valid():
    races, entries, obs = material([], [])
    history = F.build_history(races, entries, obs)
    out = F.history_features(history, targets())
    np.testing.assert_array_equal(out[F.EXTRA].iloc[0], [np.nan, 0., np.nan, np.nan])
    assert out[F.LAST].isna().all()


def test_cancelled_does_not_occupy_slot_but_all_surfaces_and_no_result_do():
    races, entries, obs = material([10, 20, 30, 40, 50], [5, 1, 2, None, None],
        statuses=["started", "started", "started", "started", "cancelled"], surfaces=["芝", "ダ", "障", "芝", "芝"])
    # Result status is deliberately irrelevant to actual-start selection.
    entries["result_status"] = ["finished", "finished", "finished", "stopped", None]
    history = F.build_history(races, entries, obs)
    out = F.history_features(history, targets())
    np.testing.assert_array_equal(out[F.EXTRA].iloc[0], [1.5, 2., 2/3, 1.])
    assert len(history) == 4 and history.track_type.eq("障").any()
    assert history.attrs["history_audit"]["started_rows_without_z"] == 1


def test_same_day_and_future_results_and_prices_cannot_change_past_features():
    r, e, o = material([10, 20, 30, 100, 110], [1., None, 3., 5., 4.])
    before = F.history_features(F.build_history(r, e, o), targets())
    changed = o.copy()
    changed.loc[changed.race_date.ge(BASE+pd.Timedelta(days=100)), "spdfig_z"] = -5.
    t = targets().assign(won=1, odds=999., payout_yen=999999)
    after = F.history_features(F.build_history(r, e.assign(odds=1.01), changed), t)
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_exact_ids_and_target_order_are_preserved():
    history = F.build_history(*material([10, 20, 30], [1., 2., 3.]))
    t = pd.concat([targets((15, 25, 35)), targets((45,), horse="nk:h")], ignore_index=True)
    out = F.history_features(history.sample(frac=1, random_state=1).set_axis([9, 8, 7]), t)
    shuffled = F.history_features(history, t.iloc[[3, 2, 0, 1]].reset_index(drop=True))
    pd.testing.assert_frame_equal(out.sort_values(F.KEYS).reset_index(drop=True), shuffled.sort_values(F.KEYS).reset_index(drop=True), check_exact=True)
    assert out.loc[out.horse_id.eq("nk:h"), F.EXTRA[1]].eq(0).all()


def test_build_history_does_not_mutate_the_original_pool_or_negative_zero():
    r, e, o = material([10, 20, 30], [-0., 2., None])
    copies = [f.copy(deep=True) for f in (r, e, o)]
    history = F.build_history(r, e, o)
    F.history_features(history, targets())
    for before, after in zip(copies, (r, e, o)):
        pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert o.spdfig_z.to_numpy().tobytes() == copies[2].spdfig_z.to_numpy().tobytes()
    assert np.signbit(history.loc[history.race_id.eq("R10"), "spdfig_z"].iloc[0])


def test_novelty_same_old_valid_series_and_seven_summaries_different_actual_slots():
    ra, ea, oa = material([10, 15, 20, 30, 90], [0., None, 1., 2., None])
    rb, eb, ob = material([10, 20, 30, 80, 90], [0., 1., 2., None, None])
    pd.testing.assert_frame_equal(oa, ob, check_exact=True)
    old_path = ROOT / "scripts/roi_explore/track_variant_20261104/features.py"
    old_spec = importlib.util.spec_from_file_location("actual3_oldV_fixture", old_path)
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    pd.testing.assert_frame_equal(old.history_features(oa, targets()), old.history_features(ob, targets()), check_exact=True)
    a, b = F.history_features(F.build_history(ra, ea, oa), targets()), F.history_features(F.build_history(rb, eb, ob), targets())
    np.testing.assert_array_equal(a[F.EXTRA].iloc[0], [1.5, 2., 2/3, 1.])
    np.testing.assert_array_equal(b[F.EXTRA].iloc[0], [2., 1., 1/3, 1.])
    assert a[F.LAST].equals(b[F.LAST]) and len(ea) == len(eb) == 5


@pytest.mark.parametrize("problem", ["race_duplicate", "entry_duplicate", "obs_duplicate", "horse_day", "date_mismatch", "unknown_race", "cancelled_observation", "inf_z", "out_of_range", "timezone", "intraday"])
def test_ambiguous_or_nonmatching_history_is_rejected(problem):
    r, e, o = material([10, 20], [1., 2.])
    if problem == "race_duplicate":
        r = pd.concat([r, r.iloc[[0]]], ignore_index=True)
    elif problem == "entry_duplicate":
        e = pd.concat([e, e.iloc[[0]]], ignore_index=True)
    elif problem == "obs_duplicate":
        o = pd.concat([o, o.iloc[[0]]], ignore_index=True)
    elif problem == "horse_day":
        r.loc[1, "race_date"] = r.race_date.iloc[0]
    elif problem == "date_mismatch":
        o.loc[0, "race_date"] += pd.Timedelta(days=1)
    elif problem == "unknown_race":
        e.loc[0, "race_id"] = "UNKNOWN"
    elif problem == "cancelled_observation":
        e.loc[0, "entry_status"] = "cancelled"
    elif problem == "inf_z":
        o.loc[0, "spdfig_z"] = np.inf
    elif problem == "out_of_range":
        o.loc[0, "spdfig_z"] = 5.1
    elif problem == "timezone":
        r["race_date"] = r.race_date.dt.tz_localize("UTC")
    else:
        r.loc[0, "race_date"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        F.build_history(r, e, o)


def test_invalid_observation_flag_is_rejected():
    h = F.build_history(*material([10], [1.]))
    h["has_spdfig"] = False
    with pytest.raises(ValueError, match="flags"):
        F.history_features(h, targets())
