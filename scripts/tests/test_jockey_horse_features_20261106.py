import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/jockey_horse_20261106/features.py"
spec = importlib.util.spec_from_file_location("jockey_horse_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
BASE = pd.Timestamp("2020-01-01")


def material(rides):
    """rides=(horse,day,rider[,entry_status]); empty ID schema is explicit."""
    records = [{"race_id": f"R{i}", "horse_id": h, "race_date": BASE+pd.Timedelta(days=d),
                "jockey_id": j, "entry_status": rest[0] if rest else "started"}
               for i, (h, d, j, *rest) in enumerate(rides)]
    data = pd.DataFrame(records, columns=[*F.KEYS, "race_date", "jockey_id", "entry_status"])
    for c in F.KEYS:
        data[c] = data[c].astype("string")
    data["race_date"] = pd.to_datetime(data.race_date)
    return data[["race_id", "race_date"]], data[[*F.KEYS, "jockey_id", "entry_status"]]


def targets(rider="A", days=(100,), horse="h"):
    return pd.DataFrame({"race_id": pd.Series([f"T{i}" for i in range(len(days))], dtype="string"),
        "horse_id": pd.Series([horse]*len(days), dtype="string"),
        "race_date": [BASE+pd.Timedelta(days=d) for d in days], "jockey_id": [rider]*len(days)})


def calc(rides, rider="A", days=(100,), horse="h"):
    return F.calculate(F.build_history(*material(rides)), targets(rider, days, horse))


def test_count_share_gap_return_and_contextual_latest_date():
    result, change = calc([("h", 10, "A"), ("h", 20, "C"), ("h", 30, "B")])
    np.testing.assert_allclose(result[F.EXTRA].iloc[0], [np.log(2), 1/3, 90., 1.])
    assert result[F.LAST].iloc[0] == BASE+pd.Timedelta(days=30)
    assert change.strict_jockey_change.iloc[0] == 1


@pytest.mark.parametrize("rider,expected", [
    ("A", [np.log(3), 2/3, 70., 0.]),
    ("B", [np.log(2), 1/3, 80., 1.]),
    ("C", [0., 0., np.nan, 0.]),
])
def test_known_continuation_return_and_first_observed_switch(rider, expected):
    result, _ = calc([("h", 10, "A"), ("h", 20, "B"), ("h", 30, "A")], rider)
    np.testing.assert_allclose(result[F.EXTRA].iloc[0], expected, equal_nan=True)


@pytest.mark.parametrize("unknown", [None, np.nan, pd.NA, ""])
def test_unknown_current_rider_all_features_missing_but_context_day_preserved(unknown):
    result, change = calc([("h", 10, "A")], unknown)
    assert result[F.EXTRA].isna().all().all()
    assert result[F.LAST].iloc[0] == BASE+pd.Timedelta(days=10)
    assert change.strict_jockey_change.isna().all()


@pytest.mark.parametrize("unknown", [None, np.nan, pd.NA, ""])
def test_latest_unknown_rider_not_skipped_and_kept_in_share_denominator(unknown):
    result, change = calc([("h", 10, "A"), ("h", 20, unknown)], "A")
    np.testing.assert_allclose(result[F.EXTRA].iloc[0], [np.log(2), .5, 90., np.nan], equal_nan=True)
    assert change.strict_jockey_change.isna().all()
    assert result[F.LAST].iloc[0] == BASE+pd.Timedelta(days=20)


def test_no_history_known_current_and_completely_empty_material():
    for rides in ([], [("f", 10, "A")], [("h", 110, "A")]):
        result, _ = calc(rides)
        np.testing.assert_allclose(result[F.EXTRA].iloc[0], [0., np.nan, np.nan, np.nan], equal_nan=True)
        assert pd.isna(result[F.LAST].iloc[0])


def test_same_day_and_future_rides_do_not_change_earlier_prediction():
    rides = [("h", 10, "A"), ("h", 90, "B")]
    a, _ = calc(rides)
    b, _ = calc([*rides, ("h", 100, "A"), ("h", 101, "A")])
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    c, _ = calc([*rides, ("h", 100, "C"), ("h", 101, "C")])
    pd.testing.assert_frame_equal(a, c, check_exact=True)


def test_cancelled_entry_excluded_but_dnf_or_no_result_needs_no_results_table():
    result, _ = calc([("h", 10, "A"), ("h", 20, "A", "cancelled"), ("h", 30, "B")])
    np.testing.assert_allclose(result[F.EXTRA].iloc[0], [np.log(2), .5, 90., 1.])
    assert result.attrs["feature_audit"]["started_history_rows"] == 2
    assert not result.attrs["feature_audit"]["results_clocks_or_prices_used"]


def test_exact_ids_prefix_leading_zero_and_whitespace_are_not_normalized():
    rides = [("h", 10, "00001"), ("h", 20, "nk:00001"), ("h", 30, " 00001 ")]
    for rider, gap in [("00001", 90.), ("nk:00001", 80.), (" 00001 ", 70.)]:
        result, _ = calc(rides, rider)
        assert result.jh_prior_starts_log1p.iloc[0] == pytest.approx(np.log(2))
        assert result.jh_days_since_pair_ride.iloc[0] == gap
    absent, _ = calc(rides, "1")
    assert absent.jh_prior_starts_log1p.iloc[0] == 0


def test_target_and_history_permutation_preserve_keyed_results_and_inputs():
    races, entries = material([("h", 30, "B"), ("f", 20, "A"), ("h", 10, "A")])
    rcopy, ecopy = races.copy(deep=True), entries.copy(deep=True)
    history = F.build_history(races, entries)
    t = pd.concat([targets("A", (100,)), targets("A", (100,), "f").assign(race_id="Tf")], ignore_index=True)
    a = F.history_features(history, t).sort_values(F.KEYS).reset_index(drop=True)
    b = F.history_features(history.iloc[::-1].reset_index(drop=True), t.iloc[::-1].reset_index(drop=True)).sort_values(F.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    pd.testing.assert_frame_equal(races, rcopy, check_exact=True)
    pd.testing.assert_frame_equal(entries, ecopy, check_exact=True)


def test_novelty_returning_switch_with_same_old_change_and_global_rider_counts():
    a = [("h", 10, "A"), ("h", 20, "C"), ("h", 30, "B"), ("f", 10, "C")]
    b = [("h", 10, "C"), ("h", 20, "C"), ("h", 30, "B"), ("f", 10, "A")]
    ha, hb = (F.build_history(*material(rides)) for rides in (a, b))
    pd.testing.assert_series_equal(ha.groupby(["race_date", "jockey_id"]).size(), hb.groupby(["race_date", "jockey_id"]).size())
    # Matching same-day results=0,trainer,market-q and own clock sequences can be held fixed;
    # this fixture does not claim to reproduce every old77 pipeline column.
    ra, ca = F.calculate(ha, targets())
    rb, cb = F.calculate(hb, targets())
    assert ca.strict_jockey_change.iloc[0] == cb.strict_jockey_change.iloc[0] == 1
    assert ra.jh_returning_switch.iloc[0] == 1 and rb.jh_returning_switch.iloc[0] == 0
    assert ra[F.LAST].iloc[0] == rb[F.LAST].iloc[0]
    assert ra.attrs["feature_audit"]["prior_horse_start_uses"] == rb.attrs["feature_audit"]["prior_horse_start_uses"] == 3


@pytest.mark.parametrize("where", ["historical", "target"])
def test_nonstring_nonmissing_rider_is_rejected(where):
    if where == "historical":
        with pytest.raises(ValueError, match="Rider IDs"):
            F.build_history(*material([("h", 10, 1)]))
    else:
        with pytest.raises(ValueError, match="Rider IDs"):
            calc([("h", 10, "A")], 1)


@pytest.mark.parametrize("problem", ["duplicate_key", "same_horse_day", "unmatched_race", "date_with_time", "missing_date"])
def test_invalid_history_metadata_rejected(problem):
    r, e = material([("h", 10, "A"), ("h", 20, "B")])
    if problem == "duplicate_key":
        e = pd.concat([e, e.iloc[:1]], ignore_index=True)
    elif problem == "same_horse_day":
        r.loc[1, "race_date"] = r.race_date.iloc[0]
    elif problem == "unmatched_race":
        e.loc[0, "race_id"] = "other"
    elif problem == "date_with_time":
        r.loc[0, "race_date"] += pd.Timedelta(hours=1)
    else:
        r.loc[0, "race_date"] = pd.NaT
    with pytest.raises(ValueError):
        F.build_history(r, e)
