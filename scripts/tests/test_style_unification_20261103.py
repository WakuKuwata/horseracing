import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/style_unification_20261103/run.py"
spec = importlib.util.spec_from_file_location("style_unification_test_run", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.mark.parametrize("corner,n,expected", [
    (None, 10, None), ([], 10, None), ([1], 1, None), (["2", "5"], 5, "先行"),
    (["51", "37"], 101, "中団"), (["51", "36"], 101, "差し"), (["5"], 10, "中団")])
def test_original_rule_boundaries_and_one_corner(corner, n, expected):
    assert m.style.RULE(corner, n) == expected


def test_previous_style_retains_missing_latest_and_excludes_same_day_future():
    h = pd.DataFrame(dict(race_id=["202601010101", "202601010102", "202601010104"], horse_id="H", race_date=["2026-01-01", "2026-01-02", "2026-01-04"],
                          running_style=["先行", None, "差し"]))
    ref = pd.DataFrame(dict(race_id=["202601010103", "202601010105"], horse_id="H", race_date=["2026-01-03", "2026-01-02"]))
    d = m.style.previous_style(h, ref)
    assert pd.isna(d.prev_running_style.iloc[0]) and d.prev_source_race_id.iloc[0] == "202601010102"
    assert d.prev_running_style.iloc[1] == "先行" and d.prev_source_race_id.iloc[1] == "202601010101"
    h.loc[2, "running_style"] = "中団"
    pd.testing.assert_frame_equal(d, m.style.previous_style(h, ref))


def test_started_count_excludes_cancellation_missing_corner_never_falls_back():
    rh = pd.DataFrame(dict(race_id="a", horse_id=list("ABCDE"), horse_number=range(1, 6),
                          entry_status=["started"] * 4 + ["cancelled"], running_style="先行"))
    rr = rh[["race_id", "horse_id"]].copy()
    rr["corner_orders"] = [["2", "2"], None, ["1"], ["4"], ["1"]]
    frames = m.style.Frames(pd.DataFrame(dict(race_id=["a"], race_date=[pd.Timestamp("2026-01-01")])), rh, rr)
    unified, classifications = m.style.classify_frames(frames)
    assert classifications.n_started.eq(4).all()
    assert unified.race_horses.running_style.iloc[0] == "中団"
    assert pd.isna(unified.race_horses.running_style.iloc[1])
    assert pd.isna(unified.race_horses.running_style.iloc[4])
    pd.testing.assert_frame_equal(rh, frames.race_horses)


def pace_fixture():
    races, rh, rr = [], [], []
    for k, day in enumerate(("2026-01-01", "2026-02-01", "2026-03-01"), 1):
        rid = f"20260101010{k}"
        races.append(dict(race_id=rid, race_date=pd.Timestamp(day)))
        for number, horse in enumerate("ABC", 1):
            rh.append(dict(race_id=rid, horse_id=horse, horse_number=number, entry_status="started", running_style="追込"))
            rr.append(dict(race_id=rid, horse_id=horse, finish_order=number, result_status="finished",
                           last_3f=34.+number, finish_time=pd.Timedelta(seconds=100+number),
                           finish_time_diff=pd.Timedelta(seconds=number-1), corner_orders=[str(number)]))
    frames = m.style.Frames(pd.DataFrame(races), pd.DataFrame(rh), pd.DataFrame(rr))
    ref = frames.race_horses.loc[frames.race_horses.race_id.eq("202601010103"), ["race_id", "horse_id", "horse_number"]].copy()
    ref["race_date"], ref["field_size"] = "2026-03-01", 3
    return frames, ref.reset_index(drop=True)


def test_pace_only_seven_columns_change_and_current_corner_is_not_own_input():
    frames, reference = pace_fixture()
    old = m.style.pace_features(frames, reference)
    new = m.style.pace_features(frames, reference, unify=True)
    unchanged = [c for c in m.style.PACE if c not in m.style.STYLE_PACE]
    np.testing.assert_array_equal(old[unchanged], new[unchanged])
    assert (old.front_runner_rate != new.front_runner_rate).any()
    rr = frames.race_results.copy(deep=True)
    mask = rr.race_id.eq("202601010103")
    rr.loc[mask, "corner_orders"] = pd.Series([["3"], ["1"], ["2"]], index=rr.index[mask])
    altered = m.style.Frames(frames.races, frames.race_horses, rr)
    pd.testing.assert_frame_equal(new, m.style.pace_features(altered, reference, unify=True))


def test_accuracy_tie_top1_multiclass_brier_and_ece_definitions():
    d = pd.DataFrame(dict(race_id=["a", "a", "b", "b"], horse_id=["2", "1", "4", "3"],
                          horse_number=[2, 1, 2, 1], race_date=["x", "x", "y", "y"],
                          won=[False, True, True, False], p=[.5, .5, .75, .25]))
    point, _, _ = m.accuracy(d)
    assert point["top1_accuracy"] == 1.
    assert point["multiclass_brier"] == .3125
    assert point["winner_nll"] == pytest.approx((-np.log(.5)-np.log(.75))/2)
    assert point["ece10_all_horses"] == .125


def test_native_arm_and_family_contract():
    m.assert_native()
    assert len(m.numeric("weighted77") + m.base.CAT) == 77
    assert len(m.numeric("pace91") + m.base.CAT) == 91
    assert m.CONFIG["bootstrap"]["roi_family"] == 4 and m.CONFIG["bootstrap"]["nll_family"] == 2
    assert m.CONFIG["new_fits"] == 48
