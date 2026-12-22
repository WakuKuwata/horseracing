"""Dirt exact-place ensemble. The v32 win marginal is immutable."""

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit, softmax
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts.jrdb_morning184.common import require

RECIPE = "direct_fixed_10"
WEIGHT = [0.30, 0.30, 0.10]
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
EXTRA = """age field_size distance idm_vs_field form_last_second form_near_misses
form_all_win_given_2 form_all_win_given_3 form_all_top2_support
form_early_pos_frac_mean3 form_finish_gain_frac_mean3 form_time_gap_km_mean3
form_last3f_frac_mean3 previous_days_ago previous_finish_order""".split()
FEATURES = EXTRA + ["v32_win", "v32_top2", "v32_place", "offset", "shift"]
NUMERIC = [
    "distance",
    "frame",
    "carried_weight",
    "field_size",
    "idm",
    "age",
    "previous_finish_order",
    "previous_days_ago",
    "previous_top3_rate_last3_observed",
    "past_final_win_last",
    "past_final_win_mean3",
    "past_final_place_last",
    "past_final_place_mean3",
    "past_morning_win_last",
    "past_morning_win_mean3",
    "past_morning_place_last",
    "past_morning_place_mean3",
    "past_win_move_last",
    "past_win_move_mean3",
    "past_place_move_last",
    "past_place_move_mean3",
    "ref_win",
    "ref_place",
    "form_time_gap_km_last",
    "form_time_gap_km_mean3",
    "form_last3f_frac_last",
    "form_last3f_frac_mean3",
    "form_first3f_frac_last",
    "form_first3f_frac_mean3",
    "form_finish_frac_last",
    "form_finish_frac_mean3",
    "form_early_pos_frac_last",
    "form_early_pos_frac_mean3",
    "form_finish_gain_frac_last",
    "form_finish_gain_frac_mean3",
    "idm_vs_field",
    "late_speed_vs_field",
    "early_position_vs_field",
    "finish_gain_vs_field",
    "form_last_distance_gap",
    "form_last_same_surface",
    "form_surface_top3_mean3",
    "form_surface_starts",
    "cha_workout_days_ago",
    "cyb_workout_index",
    "cyb_finish_index",
    "early_observed_share",
    "early_pressure",
    "early_fast_share",
    "late_advantage_under_pressure",
    "early_late_balance",
    "workout_relative_index",
    "workout_relative_finish",
    "workout_rank",
    "workout_fresh_index",
    "workout_rest_strength",
    "workout_available_share",
    "relative_idm_rank",
    "relative_idm_gap",
    "relative_late_rank",
    "relative_last_clock_rank",
    "relative_idm_spread",
    "past_relative_clock_rank_300d",
    "past_field_clock_spread_300d",
    "dirt_age_vs_other_runners",
    "dirt_rival_young_share",
    "dirt_rival_younger_share",
    "dirt_rival_female_share",
    "dirt_rival_gelding_share",
    "dirt_female_against_other_sex_share",
    "dirt_male_against_female_share",
    "dirt_rider_pre_cutoff_reference_residual_365d",
    "dirt_trainer_pre_cutoff_reference_residual_365d",
    "ukc_actual_age_days",
    "ukc_same_age_peer_advantage_days",
]
CATEGORICAL = [
    "venue_code",
    "track_code",
    "joken_code",
    "grade_code",
    "sex_code",
    "sire_line",
    "damsire_line",
]
INPUTS = list(dict.fromkeys(NUMERIC + CATEGORICAL + EXTRA))


def _allocate(logits, capacity, first, group):
    """Shift within each field so one probability unit fills this finishing slot."""
    lo = np.full(len(first), -60.0)
    hi = -lo
    for _ in range(60):
        mid = (lo + hi) / 2
        mass = capacity * expit(logits + mid[group])
        below = np.add.reduceat(mass, first) < 1
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return mass


def _corrected(card, v30, v32, params, first, group):
    win, two, place = v32.T
    q = card[EXTRA].to_numpy(float, na_value=np.nan)

    def score(j, p):
        model = params[str(j + 1)]
        require(
            model["features"] == FEATURES and min(model["scale"]) > 0, "DIRT_EXACT_HEAD"
        )
        offset = logit(p.clip(1e-10, 1 - 1e-10))
        x = np.column_stack([q, v32, offset, v32[:, j] - v30[:, j]])
        x = np.nan_to_num((x - model["mean"]) / model["scale"], nan=0.0).clip(-4, 4)
        return offset + model["weights"][0] + (x * model["weights"][1:]).sum(axis=1)

    second = _allocate(score(1, (two - win) / (place - win)), place - win, first, group)
    new_two = two + WEIGHT[0] * (win + second - two)
    third = _allocate(score(2, (place - two) / (1 - two)), 1 - new_two, first, group)
    return np.column_stack([new_two, place + WEIGHT[1] * (new_two + third - place)])


def _stages(card, root):
    """Use the root's training-only vocabularies and the static JRDB reference."""
    ref = card.ref_win.astype(float)
    offset = (
        0.65 * (ref - ref.groupby(card.race_id).transform("mean")).fillna(0).to_numpy()
    )
    scores = []
    for idx in (1, 2):
        head = root[str(idx + 1)]
        spec = head["spec"]
        booster = lgb.Booster(model_str=head["trees"])
        require(
            spec["numeric"] == NUMERIC
            and spec["categorical"] == CATEGORICAL
            and booster.feature_name() == NUMERIC + CATEGORICAL,
            "DIRT_EXACT_LAYOUT",
        )
        x = design_matrix(card, spec)
        y = booster.predict(x, raw_score=True, num_threads=1)
        scores.append((y + offset) / spec["temperatures"][idx])
    return np.column_stack(scores)


def _marginal(win, logits):
    """Integrate each possible winner and distinct ordered pair of first two."""
    b, d = softmax(logits, axis=0).T
    pair = win[:, None] * b[None, :] / (1 - b[:, None])
    np.fill_diagonal(pair, 0.0)
    den = 1 - d[:, None] - d[None, :]
    np.fill_diagonal(den, 1.0)
    exposure = pair / den
    second = pair.sum(axis=0)
    third = d * (exposure.sum() - exposure.sum(axis=0) - exposure.sum(axis=1))
    two = win + second
    return np.column_stack([two, two + third])


def correct(rows, v30, v32, fit):
    """Preserve all ineligible races, including fields with fewer than eight."""
    result = np.array(v32, dtype=float, copy=True)
    v30 = np.asarray(v30, dtype=float)
    require(
        fit["recipe"] == RECIPE
        and fit["weight"] == WEIGHT
        and result.shape == v30.shape == (len(rows), 3)
        and rows.race_id.notna().all()
        and rows.track_code.notna().all(),
        "DIRT_EXACT_INPUT",
    )
    by = rows.groupby("race_id", sort=False)
    sizes = by.race_id.transform("size")
    require(
        by.track_code.nunique().eq(1).all()
        and rows.field_size.eq(sizes).fillna(False).all(),
        "DIRT_EXACT_FIELD",
    )
    select = (rows.track_code.eq(2) & sizes.ge(8)).to_numpy(bool)
    if not select.any():
        return result
    card = rows.loc[select].reset_index(drop=True)
    require(
        not card.duplicated(["race_id", "horse_id"]).any()
        and not card.duplicated(["race_id", "horse_number"]).any(),
        "DIRT_EXACT_ROSTER",
    )
    base = result[select]
    n = card.groupby("race_id", sort=False).size().to_numpy()
    first = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    ids = card.race_id.to_numpy()
    require(
        np.array_equal(ids, ids[first][group])
        and np.diff(base, axis=1).min() > 0
        and base.min() > 0
        and base.max() < 1,
        "DIRT_EXACT_PARENT",
    )
    old = _corrected(card, v30[select], base, fit["model"], first, group)
    logits = _stages(card, fit["root"])
    for j, size in zip(first, n, strict=True):
        part = slice(j, j + size)
        raw = _marginal(base[part, 0], logits[part])
        old[part] += WEIGHT[2] * (raw - old[part])
    result[select, 1:] = old
    out = result[select]
    require(
        np.isfinite(out).all()
        and out.max() < 1
        and np.diff(out, axis=1).min() >= 0
        and np.allclose(
            np.add.reduceat(out, first, axis=0), [1.0, 2.0, 3.0], rtol=0, atol=1e-9
        ),
        "DIRT_EXACT_OUTPUT",
    )
    return result
