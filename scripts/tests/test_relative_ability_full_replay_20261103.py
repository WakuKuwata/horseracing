import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/relative_ability_full_replay_20261103/run.py"
spec = importlib.util.spec_from_file_location("full13_replay_tested", PATH)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def fixture():
    ids = ["202605010101", "202608010101", "202608020101", "202608020201"]
    dates = ["2026-06-20", "2026-08-01", "2026-08-15", "2026-08-16"]
    races = pd.DataFrame({"race_id": ids, "race_date": pd.to_datetime(dates),
                          "distance": [1600] * 4, "track_type": ["芝"] * 4,
                          "venue_code": ["05"] * 4, "race_class": ["未勝利"] * 4})
    entries, results = [], []
    for rid in ids:
        for number, hid in enumerate(["a", "b"], 1):
            entries.append(dict(race_id=rid, horse_id=hid, horse_number=number,
                                jockey_id=f"{number:05}", trainer_id=f"{number:05}",
                                jockey_weight=55., entry_status="started", running_style="差し"))
            results.append(dict(race_id=rid, horse_id=hid, finish_order=number,
                                result_status="finished", last_3f=34. + number,
                                finish_time=pd.Timedelta(seconds=95 + number),
                                finish_time_diff=pd.Timedelta(seconds=number - 1),
                                corner_orders=[str(number), str(number)]))
    history = replay.features.Frames(races=races, race_horses=pd.DataFrame(entries), race_results=pd.DataFrame(results))
    reference = pd.DataFrame([dict(race_id=ids[2], horse_id=hid, horse_number=n, field_size=2,
                                  race_date="2026-08-15", distance=1600, track_type="芝", venue_code="05",
                                  race_class="未勝利", jockey_id=f"{n:05}", trainer_id=f"{n:05}",
                                  odds=float(n + 2), won=False, current_ens15=.1, payout_yen=430 if n == 1 else 0,
                                  post_time="2026-08-15T12:00:00+09:00") for n, hid in enumerate(["a", "b"], 1)])
    return replay.normalize_frames(history), reference


def test_delta_queries_are_date_bounded_and_do_not_read_prices_or_horse_profile():
    for query in replay.exporter.QUERIES.values():
        assert "race_date BETWEEN :start AND :end" in query
        assert "odds" not in query and "popularity" not in query
        assert "FROM horses" not in query and "JOIN horses" not in query


def test_day_history_retains_past_targets_but_replaces_only_same_day():
    history, target = fixture()
    frame, rejected = replay.day_frames(history, target)
    assert not rejected
    assert set(frame.races.race_id) == {"202605010101", "202608010101", "202608020101"}
    assert frame.race_results.loc[frame.race_results.race_id.eq("202608020101"), "finish_order"].isna().all()
    tomorrow = target.copy()
    tomorrow["race_id"], tomorrow["race_date"] = "202608020201", "2026-08-16"
    later, _ = replay.day_frames(history, tomorrow)
    past_target = later.race_results.loc[later.race_results.race_id.eq("202608020101")]
    assert past_target.finish_order.tolist() == [1, 2]
    assert past_target.finish_time.notna().all()


def test_same_day_and_future_results_cannot_change_new_features():
    history, target = fixture()
    prepared, axes, _ = replay.add_features(history, target)
    changed_rr = history.race_results.copy()
    mask = changed_rr.race_id.isin(["202608020101", "202608020201"])
    changed_rr.loc[mask, ["finish_order", "last_3f"]] = [99., 999.]
    changed_rr.loc[mask, "finish_time"] = pd.Timedelta(seconds=9999)
    changed = replay.features.Frames(races=history.races, race_horses=history.race_horses, race_results=changed_rr)
    second, second_axes, _ = replay.add_features(changed, target)
    pd.testing.assert_frame_equal(axes, second_axes, check_exact=True)
    pd.testing.assert_frame_equal(prepared[replay.features.EXTRA], second[replay.features.EXTRA], check_exact=True)
    pd.testing.assert_frame_equal(prepared[target.columns], target, check_exact=True)


def test_current_placeholder_labels_and_prices_do_not_enter_new_axes():
    history, target = fixture()
    one, axes, _ = replay.add_features(history, target)
    altered = target.copy()
    altered["odds"], altered["won"], altered["payout_yen"] = 999., True, 99999
    two, other_axes, _ = replay.add_features(history, altered)
    pd.testing.assert_frame_equal(axes, other_axes, check_exact=True)
    pd.testing.assert_frame_equal(one[replay.features.EXTRA], two[replay.features.EXTRA], check_exact=True)


def test_incomplete_or_missing_target_metadata_excludes_whole_race():
    _, target = fixture()
    selected, ledger = replay.target_coverage(target.iloc[:1])
    assert selected.empty and ledger[0]["reason"] == "incomplete_started_field"
    target.loc[0, "distance"] = np.nan
    selected, ledger = replay.target_coverage(target)
    assert selected.empty and ledger[0]["reason"] == "missing_target_key_or_race_metadata"


def test_official_payout_is_winner_not_placeholder_and_one_day_ci_is_null():
    _, frame = fixture()
    for arm in replay.ARMS:
        frame[arm + "_p"] = [.6, .4]
        frame[arm + "_ev"] = [1.3, 1.4]
    out = replay.summary(frame, "flat100")
    assert len(out["candidate_minus_controls"]) == 2
    for stats in out["arms"].values():
        assert stats["n_hits"] == 1 and stats["profit_yen"] == 230
        assert stats["winner_nll"] == pytest.approx(-np.log(.6))
    for contrast in out["candidate_minus_controls"].values():
        assert contrast["roi_ci95"] is None and contrast["roi_family95_ci"] is None


def test_future_history_upper_bound_does_not_change_earlier_axes():
    history, target = fixture()
    before, _ = replay.day_frames(history, target)
    fewer = replay.features.Frames(races=history.races.iloc[:3],
                                   race_horses=history.race_horses.iloc[:6],
                                   race_results=history.race_results.iloc[:6])
    after, _ = replay.day_frames(fewer, target)
    for first, second in zip([before.races, before.race_horses, before.race_results],
                             [after.races, after.race_horses, after.race_results], strict=True):
        pd.testing.assert_frame_equal(first, second, check_exact=True)


def test_ambiguous_same_day_history_quarantines_all_related_races():
    history, target = fixture()
    changed = history.races.copy()
    changed.loc[changed.race_id.eq("202608010101"), "race_date"] = pd.Timestamp("2026-06-20")
    source = replay.features.Frames(races=changed, race_horses=history.race_horses, race_results=history.race_results)
    frame, excluded = replay.day_frames(source, target)
    assert excluded == ["202605010101", "202608010101"]
    assert not set(excluded).intersection(frame.races.race_id)
