"""Mechanism and temporal contracts for opponent-prior clock revaluation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1]/"roi_explore/opposition_clock_20261106/features.py"
spec = importlib.util.spec_from_file_location("test_opposition_clock_features", SOURCE)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def materials(rows):
    frame = pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date", "spdfig_z", "track_type"])
    frame["race_date"] = pd.to_datetime(frame.race_date)
    frame["spdfig_z"] = frame.spdfig_z.astype(float)
    metadata = frame[["race_id", "race_date", "track_type"]].drop_duplicates("race_id").assign(distance=1600.)
    return frame.drop(columns="track_type"), metadata


def fixture(level=0., peers=3, focal_prior=None, focal_z=.2, peer_z=None):
    rows = []
    for i in range(peers):
        for k in range(3):
            rows.append((f"p{i}_{k}", f"peer{i}", f"2025-01-0{k+1}", level, "芝"))
    if focal_prior is not None:
        for k in range(3):
            rows.append((f"h{k}", "h", f"2025-01-0{k+1}", focal_prior, "芝"))
    rows.append(("R", "h", "2025-01-10", focal_z, "芝"))
    peer_z = np.arange(1, peers+1)/10 if peer_z is None else peer_z
    rows += [("R", f"peer{i}", "2025-01-10", value, "芝") for i, value in enumerate(peer_z)]
    return materials(rows)


def focal(frame):
    return frame.loc[frame.race_id.eq("R") & frame.horse_id.eq("h")].iloc[0]


def target(day="2025-02-01", horse="h"):
    return pd.DataFrame({"race_id": ["T"], "horse_id": [horse], "race_date": pd.to_datetime([day])})


def test_fixed_four_no_fit_recipe_and_exact_prior_parent_slots():
    raw, meta = fixture()
    out = F.enrich_observations(raw, meta)
    assert F.EXTRA == ["oc_spdfig_recent3", "oc_spdfig_last", "oc_adjusted_share3", "oc_donor_count_mean3"]
    assert F.LAST == "oc_last_observation_date" and F.CONFIG["global_target_trained_parameter_fits"] == 0
    row = out.loc[out.race_id.eq("R") & out.horse_id.eq("peer0")].iloc[0]
    assert row.oc_prior_count == 3 and row.oc_prior3_mean == 0.
    assert [row[f"oc_prior{k}_race_id"] for k in (1, 2, 3)] == ["p0_2", "p0_1", "p0_0"]
    assert row.oc_prior_last_date == pd.Timestamp("2025-01-03")
    partial = out.loc[out.race_id.eq("p0_1")].iloc[0]
    assert partial.oc_prior_count == 1 and pd.isna(partial.oc_prior3_mean)
    assert partial.oc_prior1_race_id == "p0_0" and pd.isna(partial.oc_prior2_race_id)
    assert pd.isna(partial.oc_prior3_date)
    pd.testing.assert_frame_equal(out[raw.columns], raw, check_exact=True)
    assert all(out[f"oc_prior{k}_race_id"].dtype == pd.StringDtype() for k in (1, 2, 3))


def test_novelty_same_focal_and_race_clocks_different_opponent_prior_ability():
    a, ma = fixture(level=0.)
    b, mb = fixture(level=1.)
    first, second = (F.enrich_observations(x, m) for x, m in ((a, ma), (b, mb)))
    pd.testing.assert_frame_equal(a[a.race_id.eq("R")], b[b.race_id.eq("R")], check_exact=True)
    assert focal(first).oc_correction == pytest.approx(.1)
    assert focal(first).oc_revalued_z == pytest.approx(.1)
    assert focal(second).oc_correction == pytest.approx(-.4)
    assert focal(second).oc_revalued_z == pytest.approx(.6)
    assert focal(first).oc_peer_count == focal(second).oc_peer_count == 3


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_focal_excluded_odd_even_medians_and_minimum_support(n):
    raw, meta = fixture(peers=n)
    row = focal(F.enrich_observations(raw, meta))
    assert row.oc_peer_count == n
    assert row.oc_eligible == (n >= 3)
    if n:
        expected_median = float(np.median(np.arange(1, n+1)/10))
        assert row.oc_peer_residual_median == pytest.approx(expected_median)
        assert row.oc_peer_prior_last_date == pd.Timestamp("2025-01-03")
    else:
        expected_median = np.nan
        assert pd.isna(row.oc_peer_residual_median) and pd.isna(row.oc_peer_prior_last_date)
    correction = n/(n+3)*expected_median if n >= 3 else 0.
    assert row.oc_correction == pytest.approx(correction)
    assert row.oc_revalued_z == pytest.approx(.2-correction)


def test_focal_prior_does_not_enter_own_correction_but_can_affect_other_horses():
    raw, meta = fixture(focal_prior=0., focal_z=.8)
    changed = raw.copy()
    changed.loc[changed.horse_id.eq("h") & ~changed.race_id.eq("R"), "spdfig_z"] = 2.
    first, second = F.enrich_observations(raw, meta), F.enrich_observations(changed, meta)
    assert focal(first).oc_peer_count == focal(second).oc_peer_count == 3
    assert focal(first).oc_correction == focal(second).oc_correction
    def get_a(x):
        return x.loc[x.race_id.eq("R") & x.horse_id.eq("peer0"), "oc_correction"].iloc[0]
    assert get_a(first) != get_a(second)


def test_focal_race_clock_cannot_enter_its_own_peer_median():
    raw, meta = fixture(focal_prior=0.)
    changed = raw.copy()
    changed.loc[changed.horse_id.eq("h") & changed.race_id.eq("R"), "spdfig_z"] = 4.
    first, second = (focal(F.enrich_observations(x, meta)) for x in (raw, changed))
    assert first.oc_correction == second.oc_correction
    assert second.oc_revalued_z-first.oc_revalued_z == pytest.approx(3.8)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_clipped_residual_without_clipping_final_revalued_z(sign):
    raw, meta = fixture(level=-5*sign, peer_z=[5*sign]*3, focal_z=-5*sign)
    row = focal(F.enrich_observations(raw, meta))
    assert row.oc_peer_residual_median == 10*sign
    assert row.oc_correction == sign
    assert row.oc_revalued_z == -6*sign
    assert abs(row.oc_revalued_z) > 5


def test_exact_zero_correction_bit_copies_signed_zero_source_and_remains_eligible():
    raw, meta = fixture(level=0., peer_z=[0.]*3, focal_z=-0.)
    out = F.enrich_observations(raw, meta)
    row = focal(out)
    assert row.oc_eligible and row.oc_correction == 0.
    assert np.float64(row.oc_revalued_z).tobytes() == np.float64(-0.).tobytes()
    result = F.history_features(out, target())
    assert result[F.EXTRA[2]].iloc[0] == 1. and result[F.EXTRA[3]].iloc[0] == 3.


def test_nonflat_history_is_unchanged_and_selected_across_all_surfaces():
    raw, meta = materials([("r1", "h", "2025-01-01", 1., "芝"), ("r2", "h", "2025-01-02", 2., "ダ"),
        ("r3", "h", "2025-01-03", 3., "障"), ("r4", "h", "2025-01-04", 4., "芝")])
    out = F.enrich_observations(raw, meta)
    obstacle = out[out.race_id.eq("r3")].iloc[0]
    assert obstacle.oc_peer_count == obstacle.oc_prior_count == 0 and obstacle.oc_correction == 0
    assert obstacle.oc_revalued_z == 3. and pd.isna(obstacle.oc_prior3_mean)
    result = F.history_features(out, target())
    np.testing.assert_array_equal(result[F.EXTRA].iloc[0].to_numpy(float), [3., 4., 0., 0.])
    assert result[F.LAST].iloc[0] == pd.Timestamp("2025-01-04")


def test_prior_requires_three_and_same_canonical_surface_with_exact_aliases():
    raw, meta = fixture()
    aliases = meta.copy()
    aliases.loc[~aliases.race_id.eq("R"), "track_type"] = "　芝　"
    aliases.loc[aliases.race_id.eq("R"), "track_type"] = "turf"
    assert focal(F.enrich_observations(raw, aliases)).oc_peer_count == 3
    different = aliases.copy()
    different.loc[~different.race_id.eq("R"), "track_type"] = "dirt"
    assert focal(F.enrich_observations(raw, different)).oc_peer_count == 0
    shortened = raw.loc[~raw.race_id.str.endswith("_0")].copy()
    shortmeta = meta[meta.race_id.isin(shortened.race_id)]
    assert focal(F.enrich_observations(shortened, shortmeta)).oc_peer_count == 0


def test_pre_race_ability_is_not_revised_by_opponents_later_runs():
    raw, meta = fixture()
    future, futuremeta = materials([("future", "peer0", "2025-01-11", 5., "芝")])
    before = F.enrich_observations(raw, meta)
    after = F.enrich_observations(pd.concat([raw, future], ignore_index=True), pd.concat([meta, futuremeta], ignore_index=True))
    pd.testing.assert_series_equal(focal(before), focal(after), check_exact=True)


def test_target_whole_calendar_day_exclusion_and_future_invariance():
    raw, meta = fixture()
    out = F.enrich_observations(raw, meta)
    same_day = F.history_features(out, target("2025-01-10"))
    assert same_day[F.EXTRA[:2]].isna().all().all()
    assert same_day[F.EXTRA[2:]].eq(0).all().all() and same_day[F.LAST].isna().all()
    future, fm = materials([("onT", "h", "2025-01-15", 5., "芝"), ("afterT", "h", "2025-01-16", -5., "芝")])
    extended = F.enrich_observations(pd.concat([raw, future], ignore_index=True), pd.concat([meta, fm], ignore_index=True))
    pd.testing.assert_frame_equal(F.history_features(out, target("2025-01-15")), F.history_features(extended, target("2025-01-15")), check_exact=True)


def test_partial_history_and_no_history_unknown_is_not_asserted_zero_speed():
    raw, meta = fixture(peers=2)
    out = F.enrich_observations(raw, meta)
    known = F.history_features(out, target())
    np.testing.assert_array_equal(known[F.EXTRA].iloc[0].to_numpy(float), [.2, .2, 0., 2.])
    missing = F.history_features(out, target(horse="nk:h"))
    assert missing[F.EXTRA[:2]].isna().all().all() and missing[F.EXTRA[2:]].eq(0).all().all()
    assert missing[F.LAST].isna().all()


def test_target_surface_distance_results_prices_and_prior_result_metadata_are_unused():
    raw, meta = fixture()
    enriched = F.enrich_observations(raw, meta)
    t = target()
    enriched2 = F.enrich_observations(raw.assign(odds=999., finish_order=99, y_win=True), meta)
    t2 = t.assign(track_type="障", distance=np.nan, y_win=0, y_top2=1, odds=1.1, payout_yen=99999)
    pd.testing.assert_frame_equal(F.history_features(enriched, t), F.history_features(enriched2, t2), check_exact=True)


def test_order_invariance_output_target_order_and_source_inputs_not_mutated():
    raw, meta = fixture(focal_prior=.5)
    original, metadata = raw.copy(deep=True), meta.copy(deep=True)
    first = F.enrich_observations(raw, meta)
    second = F.enrich_observations(raw.sample(frac=1, random_state=3), meta.sample(frac=1, random_state=4))
    graphcols = list(dict.fromkeys(F.PRIOR_GRAPH_COLUMNS+F.CLOCK_GRAPH_COLUMNS))
    pd.testing.assert_frame_equal(first[graphcols].sort_values(F.KEYS).reset_index(drop=True), second[graphcols].sort_values(F.KEYS).reset_index(drop=True), check_exact=True)
    targets = pd.concat([target(horse="h"), target(horse="peer0").assign(race_id="T2")], ignore_index=True)
    expected = F.history_features(first, targets)
    actual = F.history_features(second, targets.iloc[::-1])
    pd.testing.assert_frame_equal(expected.sort_values(F.KEYS).reset_index(drop=True), actual.sort_values(F.KEYS).reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(raw, original, check_exact=True)
    pd.testing.assert_frame_equal(meta, metadata, check_exact=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 5.01, -5.01])
def test_invalid_original_speed_rejected(bad):
    raw, meta = fixture()
    raw.loc[0, "spdfig_z"] = bad
    with pytest.raises(ValueError, match="Original V z"):
        F.enrich_observations(raw, meta)


def test_metadata_and_identity_ambiguities_rejected():
    raw, meta = fixture()
    with pytest.raises(ValueError, match="unique"):
        F.enrich_observations(raw, pd.concat([meta, meta.iloc[:1]]))
    with pytest.raises(ValueError, match="lacks exact"):
        F.enrich_observations(raw, meta.iloc[1:])
    changed = meta.copy()
    changed.loc[0, "race_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="date mismatch"):
        F.enrich_observations(raw, changed)
    with pytest.raises(ValueError, match="duplicate observation"):
        F.enrich_observations(pd.concat([raw, raw.iloc[:1]]), meta)
    same_day = raw.iloc[:1].copy().assign(race_id="duplicate-day")
    extra_meta = meta.iloc[:1].copy().assign(race_id="duplicate-day")
    with pytest.raises(ValueError, match="same horse/calendar"):
        F.enrich_observations(pd.concat([raw, same_day]), pd.concat([meta, extra_meta]))


@pytest.mark.parametrize("day", [None, "2025-01-01 12:00", "2025-01-01T00:00:00+09:00"])
def test_unknown_noncalendar_or_timezone_date_rejected(day):
    raw, meta = fixture()
    with pytest.raises(ValueError):
        F.history_features(F.enrich_observations(raw, meta), target().assign(race_date=day))


def test_same_target_horse_day_ambiguity_rejected():
    raw, meta = fixture()
    targets = pd.concat([target(), target().assign(race_id="T2")], ignore_index=True)
    with pytest.raises(ValueError, match="same target"):
        F.history_features(F.enrich_observations(raw, meta), targets)
