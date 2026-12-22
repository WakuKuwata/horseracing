import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/opponent_next_20261106/features.py"
spec = importlib.util.spec_from_file_location("opponent_next_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def frames(events, observations):
    races, entries = [], []
    for rid, day, kind, horses in events:
        races.append({"race_id": rid, "race_date": day, "track_type": kind})
        for horse in horses:
            h, status = horse if isinstance(horse, tuple) else (horse, "started")
            entries.append({"race_id": rid, "horse_id": h, "entry_status": status})
    days = {r["race_id"]: r["race_date"] for r in races}
    obs = pd.DataFrame([{"race_id": r, "horse_id": h, "race_date": days[r], "spdfig_z": z} for r, h, z in observations],
                       columns=["race_id", "horse_id", "race_date", "spdfig_z"])
    return pd.DataFrame(races), pd.DataFrame(entries), obs


def target(horse="h", day="2020-02-01", rid="target"):
    return pd.DataFrame({"race_id": [rid], "horse_id": [horse], "race_date": [day]})


def basic():
    return frames([("R", "2020-01-01", "芝", ["h", "a", "b"]),
                   ("Sa", "2020-01-20", "turf", ["a"]), ("Sb", "2020-01-25", "芝", ["b"])],
                  [("Sa", "a", 2.), ("Sb", "b", -1.)])


def test_direct_opponent_absolute_level_shrink_count_coverage_and_date():
    links = F.build_links(*basic())
    out = F.history_features(links, target())
    np.testing.assert_allclose(out[F.EXTRA].iloc[0], [1/7, 1/7, 2, 1], atol=1e-15, rtol=0)
    assert out[F.LAST].iloc[0] == pd.Timestamp("2020-01-25")
    assert len(links) == 5 and links.loc[links.race_id.eq("R"), "race_started_count"].eq(3).all()


def test_first_invalid_speed_blocks_later_valid_start():
    r, e, o = frames([("R", "2020-01-01", "芝", ["h", "a"]),
                      ("bad", "2020-01-10", "芝", ["a"]), ("later", "2020-01-20", "芝", ["a"])],
                     [("later", "a", 3.)])
    links = F.build_links(r, e, o)
    row = links.loc[links.race_id.eq("R") & links.horse_id.eq("a")].iloc[0]
    assert row.next_race_id == "bad" and row.eligibility_reason == "missing_next_speed"
    out = F.history_features(links, target())
    assert out[F.EXTRA[:2]].isna().all().all()
    np.testing.assert_array_equal(out[F.EXTRA[2:]], [[0., 0.]])


@pytest.mark.parametrize("kind", ["ダ", "障", "unknown"])
def test_first_different_or_unsupported_surface_blocks_later_matching_start(kind):
    x = frames([("R", "2020-01-01", "芝", ["h", "a"]), ("bad", "2020-01-10", kind, ["a"]),
                ("later", "2020-01-20", "芝", ["a"])], [("bad", "a", 1.), ("later", "a", 3.)])
    links = F.build_links(*x)
    row = links.loc[links.race_id.eq("R") & links.horse_id.eq("a")].iloc[0]
    assert row.next_race_id == "bad" and not row.eligible_before_target_cutoff
    assert F.history_features(links, target())[F.EXTRA[2]].iloc[0] == 0


def test_cancelled_entry_does_not_block_first_actual_start():
    x = frames([("R", "2020-01-01", "芝", ["h", "a"]),
                ("cancel", "2020-01-10", "芝", [("a", "cancelled")]), ("S", "2020-01-20", "芝", ["a"])], [("S", "a", 3.)])
    links = F.build_links(*x)
    row = links.loc[links.race_id.eq("R") & links.horse_id.eq("a")].iloc[0]
    assert row.next_race_id == "S" and row.eligible_before_target_cutoff
    assert F.history_features(links, target())[F.EXTRA[0]].iloc[0] == .5


@pytest.mark.parametrize("sday,tday,count", [("2020-03-01", "2020-03-02", 1),
    ("2020-03-02", "2020-03-03", 0), ("2020-01-20", "2020-01-20", 0), ("2020-01-20", "2020-01-19", 0)])
def test_window_sixty_inclusive_and_target_day_strict(sday, tday, count):
    x = frames([("R", "2020-01-01", "芝", ["h", "a"]), ("S", sday, "芝", ["a"])], [("S", "a", 2.)])
    out = F.history_features(F.build_links(*x), target(day=tday))
    assert out[F.EXTRA[2]].iloc[0] == count
    if count:
        assert out[F.LAST].iloc[0] == pd.Timestamp(sday)
    else:
        assert out[F.LAST].isna().all()


def test_self_exclusion_and_latest_r_missing_is_not_replaced_by_old_r():
    x = frames([("R", "2020-01-01", "芝", ["h", "a", "b"]),
                ("own", "2020-01-15", "芝", ["h"]),
                ("Sa", "2020-01-20", "芝", ["a"]), ("Sb", "2020-01-25", "芝", ["b"])],
               [("own", "h", 5.), ("Sa", "a", 2.), ("Sb", "b", -1.)])
    a = F.history_features(F.build_links(*x), target())
    assert a[F.EXTRA[0]].iloc[0] == pytest.approx(1/7)
    assert pd.isna(a[F.EXTRA[1]].iloc[0])
    np.testing.assert_allclose(a[F.EXTRA[2:]].iloc[0], [2., 1.])
    assert a.attrs["feature_audit"]["self_links_excluded_after_cutoff"] == 1
    x[2].loc[x[2].horse_id.eq("h"), "spdfig_z"] = -5.
    pd.testing.assert_frame_equal(a, F.history_features(F.build_links(*x), target()), check_exact=True)


def test_mean_recency_and_last_three_started_r_not_z_subset():
    events, obs = [], []
    rdays = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"]
    for i, day in enumerate(rdays):
        events += [(f"R{i}", day, "芝", ["h", f"a{i}"]),
                   (f"S{i}", str(pd.Timestamp(day).date()+pd.Timedelta(days=1)), "芝", [f"a{i}"])]
        obs += [(f"S{i}", f"a{i}", float(i))]
    out = F.history_features(F.build_links(*frames(events, obs)), target(day="2020-05-01"))
    age = (pd.Timestamp("2020-05-01")-pd.to_datetime(rdays[1:])).days.to_numpy(float)
    w = np.exp(-age/365)
    np.testing.assert_allclose(out[F.EXTRA].iloc[0], [(w@np.array([1., 2., 3.])/w.sum())/6, .5, 3, 1], atol=1e-15)
    assert out.attrs["feature_audit"]["selected_target_R_links"] == 3


def test_nohistory_zero_coverage_and_single_entry_denominator_are_distinct():
    x = frames([("R", "2020-01-01", "芝", ["h", "a"]), ("alone", "2020-01-01", "ダ", ["solo"])], [])
    t = pd.concat([target(), target("new", rid="new"), target("solo", rid="solo")], ignore_index=True)
    out = F.history_features(F.build_links(*x), t)
    assert out[F.EXTRA[:2]].isna().all().all() and out[F.LAST].isna().all()
    np.testing.assert_array_equal(out[F.EXTRA[2]], [0., 0., 0.])
    assert out[F.EXTRA[3]].iloc[0] == 0 and out[F.EXTRA[3]].iloc[1:].isna().all()


def test_future_same_day_outcomes_and_prices_do_not_enter_current_features():
    x = frames([("R", "2020-01-01", "芝", ["h", "a", "b"]),
                ("Sa", "2020-02-01", "芝", ["a"]), ("Sb", "2020-02-02", "芝", ["b"])],
               [("Sa", "a", 1.), ("Sb", "b", 2.)])
    t = target()
    first = F.history_features(F.build_links(*x), t)
    x[2]["spdfig_z"] = [-4., 4.]
    x[1]["odds"], x[1]["won"] = 99., True
    t = t.assign(won=True, odds=1., finish_order=1., track_type="障")
    pd.testing.assert_frame_equal(first, F.history_features(F.build_links(*x), t), check_exact=True)


def test_exact_ids_input_permutation_and_original_pool_are_untouched():
    r, e, o = basic()
    expected_o = o.copy(deep=True)
    links = F.build_links(r, e, o)
    t = pd.concat([target(), target("nk:h", rid="other")], ignore_index=True)
    first = F.history_features(links, t)
    shuffled = F.history_features(links.sample(frac=1., random_state=42), t)
    pd.testing.assert_frame_equal(first, shuffled, check_exact=True)
    pd.testing.assert_frame_equal(o, expected_o, check_exact=True)
    assert first[F.EXTRA[2]].iloc[1] == 0 and first[F.EXTRA[3]].isna().iloc[1]


@pytest.mark.parametrize("what", ["duplicate_race", "duplicate_entry", "duplicate_observation", "wrong_date", "not_started", "ambiguous_day"])
def test_ambiguous_or_unmatched_history_is_rejected(what):
    r, e, o = basic()
    if what == "duplicate_race":
        r = pd.concat([r, r.iloc[:1]])
    elif what == "duplicate_entry":
        e = pd.concat([e, e.iloc[:1]])
    elif what == "duplicate_observation":
        o = pd.concat([o, o.iloc[:1]])
    elif what == "wrong_date":
        o.loc[0, "race_date"] = "2020-01-19"
    elif what == "not_started":
        e.loc[e.race_id.eq("Sa"), "entry_status"] = "cancelled"
    else:
        r.loc[r.race_id.eq("Sa"), "race_date"] = "2020-01-01"
    with pytest.raises(ValueError):
        F.build_links(r, e, o)


@pytest.mark.parametrize("value,expected", [("芝", "turf"), ("ｔｕｒｆ", "turf"), (" ダート ", "dirt"), ("dirt", "dirt"), ("TURF", None), ("障", None)])
def test_exact_nfkc_surface_aliases(value, expected):
    assert F.surface(value) == expected
