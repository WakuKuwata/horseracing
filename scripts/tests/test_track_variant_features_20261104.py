"""Synthetic contracts for the one preregistered clock-variant candidate."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_20261104/features.py"
spec = importlib.util.spec_from_file_location("track_variant_test_features", SOURCE)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def fixture(final_z=.5, *, std=1., n_days=29, final_class="1勝"):
    races, observations, entries = [], [], []
    for day in range(n_days):
        for k in range(4):
            rid = f"{day * 4 + k + 1:012d}"
            date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=day)
            races.append({"race_id": rid, "race_date": date, "venue_code": "05", "track_type": "turf",
                          "distance": 1000, "going": "良", "race_class": final_class if day == n_days-1 else "1勝", "grade": None})
            for h in range(3):
                hid = f"horse{k}_{h}"
                z = final_z if day == n_days - 1 else 0.
                observations.append({"race_id": rid, "horse_id": hid, "race_date": date,
                                     "spdfig_z": z, "time_s": 20.-z*std,
                                     "cell_mean_before": 20., "cell_std_before": std})
                entries.append({"race_id": rid, "horse_id": hid, "horse_number": h+1})
    return pd.DataFrame(observations), pd.DataFrame(races), pd.DataFrame(entries)


@pytest.mark.parametrize("raw,grade,expected", [
    ("新馬", None, "debut"), ("未勝利", None, "maiden"), ("１勝クラス", None, "C1"),
    ("５００万下", None, "C1"), ("１０００万", None, "C2"), ("1600万下", None, "C3"),
    ("ｵｰﾌﾟﾝ", None, "OP"), ("OP(L)", None, "L"), ("オープン", "A", "G1"),
    ("オープン", "Ｇ２", "G2"), ("重賞", None, None), ("JG1", None, None),
])
def test_class_aliases_and_unknown(raw, grade, expected):
    assert F.canonical_class(raw, grade) == expected


def test_known_shift_direction_shrink_and_original_pool():
    obs, races, entries = fixture()
    corrected, runs, audit, coefficients = F.build_variant(obs, races, entries)
    final = audit.loc[audit.race_date.eq(races.race_date.max())]
    assert final.n_global_before.eq(100).all()
    assert final.n_class_before.eq(100).all()
    assert final.donor_eligible.all()
    np.testing.assert_array_equal(final.x, 0.)
    np.testing.assert_array_equal(final.yhat, 0.)
    np.testing.assert_array_equal(final.other_races, 3)
    np.testing.assert_array_equal(final.variant_fast_sec_per_km, .25)
    np.testing.assert_array_equal(corrected.spdfig_z.iloc[-12:], .25)
    pd.testing.assert_frame_equal(corrected.drop(columns="spdfig_z"), obs.drop(columns="spdfig_z"), check_exact=True)
    zero = runs.variant_fast_sec_per_km.eq(0)
    np.testing.assert_array_equal(runs.loc[zero, "spdfig_z"], runs.loc[zero, "original_spdfig_z"])
    assert (coefficients.max_train_day.isna() | coefficients.max_train_day.lt(coefficients.race_date)).all()
    valid = runs.max_prior_day.notna()
    assert runs.loc[valid, "max_prior_day"].lt(runs.loc[valid, "race_date"]).all()


def test_own_race_exclusion_and_donor_dependence():
    obs, races, entries = fixture()
    _, _, original, _ = F.build_variant(obs, races, entries)
    own = races.race_id.iloc[-1]
    edited = obs.copy()
    edited.loc[edited.race_id.eq(own), "spdfig_z"] = -1.
    edited.loc[edited.race_id.eq(own), "time_s"] = 21.
    _, _, changed, _ = F.build_variant(edited, races, entries)
    a = original.set_index("race_id")
    b = changed.set_index("race_id")
    assert a.loc[own, "variant_fast_sec_per_km"] == b.loc[own, "variant_fast_sec_per_km"]
    # With three other donors, changing one donor need not change their median.
    donor_ids = races.race_id.iloc[-4:-1]
    edited.loc[edited.race_id.isin(donor_ids), "spdfig_z"] = 1.
    edited.loc[edited.race_id.isin(donor_ids), "time_s"] = 19.
    _, _, more, _ = F.build_variant(edited, races, entries)
    assert more.set_index("race_id").loc[own, "variant_fast_sec_per_km"] == .5


def test_day_batch_training_and_stable_row_order():
    obs, races, entries = fixture()
    _, _, a, ca = F.build_variant(obs, races, entries)
    corrected, _, b, cb = F.build_variant(obs.sample(frac=1, random_state=6), races.sample(frac=1, random_state=7), entries)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    pd.testing.assert_frame_equal(ca, cb, check_exact=True)
    assert all(group.n_global_before.nunique() == 1 for _, group in a.groupby(["race_date", "surface"]))
    assert len(corrected) == len(obs)


def test_future_append_and_target_day_excluded():
    obs, races, entries = fixture()
    corrected, _, _, _ = F.build_variant(obs, races, entries)
    target = obs.iloc[-12:][F.KEYS + ["race_date"]].copy()
    features = F.history_features(corrected, target)
    # A target on the shifted day may only see earlier, zero-valued observations.
    np.testing.assert_array_equal(features.variant_spdfig_last, 0.)
    full_obs, full_races, full_entries = fixture(n_days=31)
    full_obs.loc[:len(obs)-1, obs.columns] = obs.to_numpy()
    later, _, _, _ = F.build_variant(full_obs, full_races, full_entries)
    pd.testing.assert_frame_equal(corrected, later.iloc[:len(obs)].reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(features, F.history_features(later, target), check_exact=True)


def test_same_surface_prior_only():
    obs, races, entries = fixture(n_days=7)
    races.loc[races.index < 12, "track_type"] = "dirt"
    _, runs, audit, _ = F.build_variant(obs, races, entries)
    first_turf = runs.loc[runs.race_date.eq(pd.Timestamp("2020-01-04"))]
    assert first_turf.prior_count.eq(0).all()
    assert first_turf.prior3_mean.isna().all()
    assert not audit.donor_eligible.any()


def test_unknown_receives_but_never_donates_nonflat_zero():
    obs, races, entries = fixture()
    own = races.race_id.iloc[-1]
    races.loc[races.race_id.eq(own), "race_class"] = "重賞"
    _, _, audit, _ = F.build_variant(obs, races, entries)
    final = audit.loc[audit.race_date.eq(races.race_date.max())].set_index("race_id")
    assert not final.loc[own, "donor_eligible"]
    assert final.loc[own, "variant_fast_sec_per_km"] == .25
    assert final.drop(index=own).variant_fast_sec_per_km.eq(0).all()
    races.loc[races.race_id.eq(own), "track_type"] = "jump"
    corrected, _, audit, _ = F.build_variant(obs, races, entries)
    assert audit.set_index("race_id").loc[own, "variant_fast_sec_per_km"] == 0.
    np.testing.assert_array_equal(corrected.loc[corrected.race_id.eq(own), "spdfig_z"], obs.loc[obs.race_id.eq(own), "spdfig_z"])


def test_clip_and_warmup_fallback():
    obs, races, entries = fixture(final_z=5., std=2.)
    corrected, _, audit, _ = F.build_variant(obs, races, entries)
    np.testing.assert_array_equal(audit.variant_fast_sec_per_km.iloc[-4:], 2.)
    np.testing.assert_array_equal(corrected.spdfig_z.iloc[-12:], 4.)
    obs, races, entries = fixture(n_days=5)
    corrected, _, audit, _ = F.build_variant(obs, races, entries)
    assert audit.variant_fast_sec_per_km.eq(0).all()
    pd.testing.assert_frame_equal(corrected, obs, check_exact=True)


def test_static_missing_count_age_and_empty_pool():
    obs, races, entries = fixture(n_days=2)
    corrected, _, _, _ = F.build_variant(obs, races, entries)
    target = obs.iloc[-12:][F.KEYS + ["race_date"]]
    old = F.STATIC_BUILDER.history_features(obs, target)
    new = F.history_features(corrected, target)
    for source, candidate in zip(F.STATIC_BUILDER.STATIC, F.EXTRA, strict=True):
        np.testing.assert_array_equal(old[source], new[candidate])
    assert new.variant_spdfig_sample_sd.isna().all()
    unseen = target.assign(horse_id=[f"new{i}" for i in range(len(target))])
    empty = F.history_features(obs.iloc[:0], unseen)
    assert empty.variant_spdfig_count.eq(0).all()
    assert empty[F.EXTRA[:4] + F.EXTRA[5:]].isna().all().all()


def test_duplicate_entries_before_observation_exclusion_fail():
    obs, races, entries = fixture(n_days=1)
    duplicate = pd.concat([entries, entries.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="entry identity"):
        F.build_variant(obs, races, duplicate)
    altered = entries.copy()
    altered.loc[altered.index[-1], "horse_id"] = altered.horse_id.iloc[0]
    with pytest.raises(ValueError, match="Same horse/day"):
        F.build_variant(obs, races, altered)


def test_ridge_uses_no_current_day_and_retains_prior_when_y_equals_x():
    _, races, _ = fixture(n_days=2)
    races["surface"] = "turf"
    races["canonical_class"] = "C1"
    races["x"] = races["y"] = np.array([-.3, .2, .7, 1.2, -.4, .6, 1., -.1])
    races["n_xy"] = 3
    races["cell_std"] = 1.
    result, coefficients = F._fit_races(races)
    np.testing.assert_allclose(result.yhat, result.x, atol=1e-15, rtol=0)
    first = result.loc[result.race_date.eq(result.race_date.min())]
    assert first.n_global_before.eq(0).all()
    assert first.max_train_day.isna().all()
    second = result.loc[result.race_date.eq(result.race_date.max())]
    assert second.n_global_before.eq(4).all()
    assert len(coefficients) == 4


def test_known_class_count_audit_exists_even_when_race_lacks_prior_ability():
    _, races, _ = fixture(n_days=2)
    races["surface"] = "turf"
    races["canonical_class"] = "C1"
    races["x"] = races["y"] = 0.
    races["cell_std"] = 1.
    races.loc[races.index[-1], ["x", "y"]] = np.nan
    result, _ = F._fit_races(races)
    row = result.iloc[-1]
    assert row.n_global_before == row.n_class_before == 4
    assert not row.donor_eligible
    assert pd.isna(row.yhat)


def test_nonfinished_input_rejected_and_invalid_distance_rejected():
    obs, races, entries = fixture(n_days=1)
    with pytest.raises(ValueError, match="FINISHED"):
        F.build_variant(obs.assign(result_status="stopped"), races, entries)
    races.loc[0, "distance"] = np.nan
    with pytest.raises(ValueError, match="distance"):
        F.build_variant(obs, races, entries)
