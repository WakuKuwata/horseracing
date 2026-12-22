"""Fixed training, feature and calibration hypotheses for the v8 hurdle model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    name: str
    reason: str
    mode: str
    transform: Callable


def _by_race(rows, name, reducer="mean"):
    return (
        rows.groupby("race_id", sort=False)[name]
        .transform(reducer)
        .to_numpy(float, na_value=np.nan)
    )


def _date_recency(rows, anchor):
    elapsed = (pd.Timestamp(anchor) - pd.to_datetime(rows.race_date)).dt.days.to_numpy(
        float
    )
    return 0.45 + 0.85 * np.exp2(-elapsed / 900)


def _year_balance(rows, _anchor):
    fields = rows[["race_id", "race_date"]].drop_duplicates("race_id")
    count = fields.race_date.str[:4].value_counts()
    age_weights = np.sqrt(
        float(count.median()) / rows.race_date.str[:4].map(count).to_numpy(float)
    )
    return np.clip(age_weights, 0.55, 1.55)


def _date_clusters(rows, _anchor):
    fields = rows[["race_id", "race_date"]].drop_duplicates("race_id")
    counted = fields.groupby("race_date").size()
    return np.power(rows.race_date.map(counted).to_numpy(float), -0.45)


def _target_season(rows, anchor):
    historical = pd.to_datetime(rows.race_date).dt.dayofyear.to_numpy(float)
    midpoint = (anchor - date(anchor.year, 1, 1)).days + 92
    return 1 + 0.28 * np.cos(2 * np.pi * (historical - midpoint) / 365.25)


def _venue_balance(rows, _anchor):
    fields = rows[["race_id", "venue"]].drop_duplicates("race_id")
    count = fields.venue.value_counts()
    projected = rows.venue.map(count).to_numpy(float, na_value=float(count.median()))
    return np.power((projected + 50) / (count.median() + 50), -0.55)


def _horse_repeat(rows, _anchor):
    times = rows.groupby("horse_id", sort=False).race_id.transform("size")
    balanced = rows.assign(_weights=np.power(times, -0.4))
    weight = _by_race(balanced, "_weights")
    return np.clip(weight / np.mean(weight), 0.55, 1.55)


def _meeting_density(rows, _anchor):
    fields = rows[["race_id", "race_date", "venue"]].drop_duplicates("race_id")
    count = fields.value_counts(["race_date", "venue"])
    same = count.reindex(
        pd.MultiIndex.from_frame(rows[["race_date", "venue"]]), fill_value=1
    )
    return np.power(same.to_numpy(float), -0.65)


def _missing_clock_training(rows, _anchor):
    evidence = rows.sed_clock_support.fillna(0).clip(0, 5) / 5
    missing = rows.assign(_weights=1 - evidence)
    return 0.8 + 0.55 * _by_race(missing, "_weights")


def _settlement_support(rows, _anchor):
    eligible = rows.place_training_eligible.fillna(False)
    paid = rows.place.fillna(False) & eligible
    depth = _by_race(rows.assign(_weights=paid), "_weights", "sum")
    return np.where(depth == 2, 1.20, np.where(depth >= 3, 1.00, 0.70))


def _debutant_flat_learning(rows, _anchor):
    known = rows.jump_starts.eq(0).fillna(False) & rows.flat_starts.ge(3).fillna(False)
    return 0.9 + 1.2 * _by_race(rows.assign(_weights=known), "_weights")


def _stage_split(tilt, first=1, second=1, third=1):
    c = np.asarray(tilt, dtype=float)
    return 1 + c[:, None] * (np.asarray([first, second, third], dtype=float) - 1)


def _emphasize_missing_history(rows, _anchor):
    missing = rows.jump_rank_score3.isna().astype(float)
    return _stage_split(
        _by_race(rows.assign(_weights=missing), "_weights"), 0.85, 1.25, 1.35
    )


def _short_field_paid_stage(rows, _anchor):
    size = rows.field_size.to_numpy(float, na_value=10)
    return _stage_split(size <= 7, 1.0, 1.35, 0.40)


def _supported_paid_stage(rows, _anchor):
    pay = rows.place_training_eligible.fillna(False).astype(float)
    valid = _by_race(rows.assign(_weights=pay), "_weights")
    return _stage_split(valid * rows.field_size.ge(8).fillna(False), 0.9, 1.05, 1.35)


def _debutant_first_stage(rows, _anchor):
    debut = rows.jump_starts.eq(0).fillna(False)
    return _stage_split(
        _by_race(rows.assign(_weights=debut), "_weights"), 1.55, 1, 0.80
    )


def _veteran_third_stage(rows, _anchor):
    established = rows.jump_starts.ge(4).fillna(False)
    return _stage_split(
        _by_race(rows.assign(_weights=established), "_weights"), 0.8, 1.05, 1.65
    )


def _small_group_open_class(rows, _anchor):
    focus = rows.open_race.eq(1).fillna(False) & rows.field_size.le(9).fillna(False)
    return _stage_split(focus, 1.40, 1.10, 0.65)


def _completion_noise_stage(rows, _anchor):
    failure = rows.finish_order.isna() | rows.finish_order.le(0).fillna(False)
    risk = _by_race(rows.assign(_weights=failure), "_weights")
    return _stage_split(np.minimum(1, 3 * risk), 1.10, 1.02, 0.45)


def _graded_winner_stage(rows, _anchor):
    is_graded = rows.grade_code.isin((1, 2, 3))
    return _stage_split(is_graded, 1.75, 1, 0.80)


def _cohort_weight_stages(rows, _anchor):
    size = rows.field_size.to_numpy(float, na_value=10)
    return _stage_split(np.clip((size - 9) / 7, 0, 1), 0.75, 1.25, 1.25)


def _replace_grade(rows):
    return rows.assign(
        grade_code=rows.grade_code.where(rows.grade_code.isin((1, 2, 3)), 0).clip(
            upper=1
        )
    )


def _drop_stable_assessments(rows):
    return rows.assign(kyusha_index=np.nan, chokyo_index=np.nan)


def _stale_clock_training(rows, *, fitting):
    if not fitting:
        return rows
    elapsed = pd.to_datetime(rows.race_date).dt.dayofyear
    mask = elapsed.mod(11).eq(0)
    columns = (
        "sed_clock_quality",
        "sed_course_clock",
        "sed_passing_gain",
        "sed_early_position",
        "sed_late_position",
    )
    return rows.assign(**{name: rows[name].mask(mask) for name in columns})


def _stable_assessment_training(rows, *, fitting):
    if not fitting:
        return rows
    elapsed = pd.to_datetime(rows.race_date).dt.dayofyear
    missing = elapsed.mod(7).eq(1)
    return rows.assign(
        kyusha_index=rows.kyusha_index.mask(missing),
        chokyo_index=rows.chokyo_index.mask(missing),
    )


def _age_bands(rows):
    age = rows.age
    return rows.assign(age=age.clip(3, 10).floordiv(2).mul(2))


def _bucket_exposure(rows):
    def bucket(v):
        return v.where(v.le(2), np.ceil(np.log2(v.clip(lower=1))) + 2)

    names = (
        "flat_starts",
        "jump_starts",
        "trainer_jump_starts",
        "jockey_jump_starts",
        "horse_venue_jump_starts",
    )
    return rows.assign(**{name: bucket(rows[name]) for name in names})


def _jockey_local_shrink(rows):
    support = rows.jockey_venue_jump_starts
    m = support / (support + 12)
    return rows.assign(
        jockey_venue_jump_rank_score20=(1 - m) * rows.jockey_jump_rank_score50
        + m * rows.jockey_venue_jump_rank_score20,
        jockey_venue_jump_top3_rate20=(1 - m) * rows.jockey_jump_top3_rate50
        + m * rows.jockey_venue_jump_top3_rate20,
    )


def _trainer_local_shrink(rows):
    support = rows.trainer_venue_jump_starts
    m = support / (support + 12)
    return rows.assign(
        trainer_venue_jump_rank_score20=(1 - m) * rows.trainer_jump_rank_score50
        + m * rows.trainer_venue_jump_rank_score20,
        trainer_venue_jump_top3_rate20=(1 - m) * rows.trainer_jump_top3_rate50
        + m * rows.trainer_venue_jump_top3_rate20,
    )


def _drop_clock_unmatched(rows):
    missing = rows.sed_course_support.fillna(0).eq(0) | rows.sed_clock_support.fillna(
        0
    ).le(1)
    return rows.assign(
        sed_course_clock=rows.sed_course_clock.mask(missing),
        sed_clock_quality=rows.sed_clock_quality.mask(missing),
    )


def _idm_flat_fields(rows):
    spread = rows.groupby("race_id", sort=False).idm.transform("std")
    mask = spread.lt(3).fillna(True)
    return rows.assign(
        idm=rows.idm.mask(mask),
        idm_field_delta=rows.idm_field_delta.mask(mask),
        idm_field_percentile=rows.idm_field_percentile.mask(mask),
    )


def _rare_stable_workout_outliers(rows):
    def shrink(series):
        mid = series.groupby(rows.race_id, sort=False).transform("median")
        spread = (
            (series - mid).abs().groupby(rows.race_id, sort=False).transform("median")
        )
        radius = (3 * spread).clip(lower=2)
        return series.clip(lower=mid - radius, upper=mid + radius)

    return rows.assign(
        kyusha_index=shrink(rows.kyusha_index), chokyo_index=shrink(rows.chokyo_index)
    )


def _supplemental_flat_for_novices(rows):
    exposure = rows.jump_starts.clip(0, 8).fillna(8)
    return rows.assign(
        flat_rank_score3=rows.flat_rank_score3.where(exposure.le(4)),
        flat_top2_rate3=rows.flat_top2_rate3.where(exposure.le(4)),
        flat_top3_rate3=rows.flat_top3_rate3.where(exposure.le(4)),
    )


def _recent_calibration(rows, _anchor):
    newest = pd.Timestamp(rows.race_date.max())
    return rows.race_date.ge((newest - pd.Timedelta(days=181)).date().isoformat())


def _last_season_calibration(rows, anchor):
    month = pd.to_datetime(rows.race_date).dt.month
    return month.le(6) if anchor.month == 1 else month.ge(7)


CATALOG = (
    Rule(
        "soft_recency_floor",
        "Gradually emphasize more recent obstacle races while retaining a fixed weight floor for all early years.",
        "weight",
        _date_recency,
    ),
    Rule(
        "annual_volume_shrink",
        "Reduce accidental dominance of racing years with unusually many obstacle fields.",
        "weight",
        _year_balance,
    ),
    Rule(
        "day_cluster_shrink",
        "Downweight days with several correlated JRDB obstacle races.",
        "weight",
        _date_clusters,
    ),
    Rule(
        "anchor_season_similarity",
        "Reweight historical races by the expected January–June or July–December season of this model.",
        "weight",
        _target_season,
    ),
    Rule(
        "venue_sample_balance",
        "Reduce large-venue dominance while preserving the majority of observed race-level information.",
        "weight",
        _venue_balance,
    ),
    Rule(
        "repeated_horse_balance",
        "Normalize the training influence of repeatedly observed obstacle horses using their prior sample counts.",
        "weight",
        _horse_repeat,
    ),
    Rule(
        "same_meeting_density_shrink",
        "Reduce shared-course weather and field effects from multiple hurdle races on a meeting date.",
        "weight",
        _meeting_density,
    ),
    Rule(
        "weak_clock_evidence_weight",
        "Give slightly more training weight to fields where many runners have weak clock evidence.",
        "weight",
        _missing_clock_training,
    ),
    Rule(
        "verified_payout_depth_learning_weight",
        "Increase the full-race training weight of fields that officially paid two places and reduce it for fields without verified paid depth.",
        "weight",
        _settlement_support,
    ),
    Rule(
        "supported_debut_field_weight",
        "Improve learning signal for obstacle debutants who have documented flat form.",
        "weight",
        _debutant_flat_learning,
    ),
    Rule(
        "missing_history_stage_emphasis",
        "Prioritize second and third stages when a field contains a high share of entrants without hurdle rank history.",
        "stages",
        _emphasize_missing_history,
    ),
    Rule(
        "two_paid_slot_objective",
        "Reduce third-stage training emphasis in small fields and give greater weight to the second stage.",
        "stages",
        _short_field_paid_stage,
    ),
    Rule(
        "official_paid_depth_objective",
        "Give the third stage more weight when a large field has verified paid-place labels.",
        "stages",
        _supported_paid_stage,
    ),
    Rule(
        "debutant_density_first_stage",
        "Prioritize identifying the winner in fields with many obstacle debutants.",
        "stages",
        _debutant_first_stage,
    ),
    Rule(
        "established_density_third_stage",
        "Prioritize the third stage when established hurdlers dominate the field.",
        "stages",
        _veteran_third_stage,
    ),
    Rule(
        "small_open_field_winner_objective",
        "Reduce third-stage emphasis and strengthen first-stage learning in small open hurdle fields.",
        "stages",
        _small_group_open_class,
    ),
    Rule(
        "noncompletion_stage_uncertainty",
        "Reduce third-stage target influence in training fields containing several missing or non-positive final orders.",
        "stages",
        _completion_noise_stage,
    ),
    Rule(
        "graded_winner_likelihood",
        "Give the first-stage likelihood extra weight in graded fields where individual top ability may be distinct.",
        "stages",
        _graded_winner_stage,
    ),
    Rule(
        "large_field_lower_rank_likelihood",
        "Give the second and third likelihood stages more weight as field size grows.",
        "stages",
        _cohort_weight_stages,
    ),
    Rule(
        "grade_granularity_replacement",
        "Replace sparse grade categories with a single graded-race indicator.",
        "replace",
        _replace_grade,
    ),
    Rule(
        "remove_stable_workout_indices",
        "Test whether the foundation improves when driven by documented form without subjective stable and workout indices.",
        "replace",
        _drop_stable_assessments,
    ),
    Rule(
        "clock_block_training_dropout",
        "Mask the obstacle clock block on a fixed subset of historical days to improve robustness to missing clocks.",
        "train_only",
        _stale_clock_training,
    ),
    Rule(
        "stable_workout_training_dropout",
        "Mask both stable and workout indices on a different fixed subset of training days to reduce reliance on the group.",
        "train_only",
        _stable_assessment_training,
    ),
    Rule(
        "age_band_replacement",
        "Use multi-year age bands to pool physical maturity information across sparse age groups.",
        "replace",
        _age_bands,
    ),
    Rule(
        "experience_count_buckets",
        "Coarsen history counts above two starts to reduce reliance on exact high-exposure differences.",
        "replace",
        _bucket_exposure,
    ),
    Rule(
        "jockey_venue_estimate_shrink",
        "Shrink venue-specific rider rankings and podium rates toward overall jumping statistics.",
        "replace",
        _jockey_local_shrink,
    ),
    Rule(
        "trainer_venue_estimate_shrink",
        "Shrink venue-specific trainer rankings and podium rates toward overall jumping statistics.",
        "replace",
        _trainer_local_shrink,
    ),
    Rule(
        "drop_single_observation_clock",
        "Mask local and general clock quality when the JRDB sample cannot establish both measures.",
        "replace",
        _drop_clock_unmatched,
    ),
    Rule(
        "idm_insufficient_field_spread",
        "Mask JRDB ability indices when signed values barely distinguish entrants in the same field.",
        "replace",
        _idm_flat_fields,
    ),
    Rule(
        "stable_workout_field_winsor",
        "Bound extreme stable and workout indices using each field's median absolute deviation.",
        "replace",
        _rare_stable_workout_outliers,
    ),
    Rule(
        "flat_form_short_hurdle_careers",
        "Keep flat finishing evidence for limited hurdle experience and mask it for already established jumpers.",
        "replace",
        _supplemental_flat_for_novices,
    ),
    Rule(
        "most_recent_half_calibration",
        "Estimate the shared Plackett–Luce temperature using the last 182 days of the official calibration window.",
        "calibrate",
        _recent_calibration,
    ),
    Rule(
        "same_season_temperature",
        "Estimate temperature from the most recent preceding races having the trial half-year's calendar season.",
        "calibrate",
        _last_season_calibration,
    ),
)
