"""Race-time and strictly lagged JRDB projections for stable-model experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import ability_ablation as ability, morning_model as rank

FIELD = {
    "relative": ["relative_idm_rank", "relative_idm_gap", "relative_late_rank",
                 "relative_last_clock_rank", "relative_idm_spread"],
    "pace_context": ["early_observed_share", "early_pressure", "early_fast_share",
                     "late_advantage_under_pressure", "early_late_balance"],
    "workout_context": ["workout_relative_index", "workout_relative_finish",
                        "workout_rank", "workout_fresh_index", "workout_rest_strength",
                        "workout_available_share"],
    "rest_context": ["rest_log", "rest_clock", "rest_idm", "distance_clock",
                     "surface_late", "rest_missing"],
    "reference_context": ["reference_rank", "reference_front_gap", "reference_entropy",
                          "reference_win_place_gap", "reference_idm_rank_gap"],
    "past_market_context": ["past_win_mean_gap", "past_win_vs_place", "past_vs_reference",
                            "past_move_consistency", "past_status_share"],
}
TRAIL = {
    "history_consistency": ["last5_finish_sd", "last5_clock_sd", "last5_best_clock",
                            "last5_win_rate", "last5_runs"],
    "history_trend": ["last5_finish_trend", "last5_clock_trend", "last5_finish_span",
                     "last5_weighted_finish", "last5_late_mean"],
    "course_fit": ["course_surface_count", "course_surface_finish", "course_surface_top3",
                   "band_surface_count", "band_surface_finish", "band_surface_top3"],
}
RATE_SPECS = {
    "pedigree_context": (("sire_surface_distance", "sire_line", "track_code", "distance_band"),
                         ("damsire_surface_distance", "damsire_line", "track_code", "distance_band")),
    "people_context": (("jockey_venue_surface", "jockey_id", "venue_code", "track_code"),
                       ("trainer_age_surface", "trainer_id", "age_band", "track_code")),
}
RATE_COLUMNS = {k: [f"{name}_{metric}" for name, *_ in specs
                    for metric in ("support", "win_advantage", "top3_advantage")]
                for k, specs in RATE_SPECS.items()}
BLOCKS = FIELD | TRAIL | RATE_COLUMNS


def _field_context(rows):
    groups = rows.groupby("race_id", sort=False)
    field = rows.field_size.astype(float)
    idm = rows.idm.astype(float)
    early = rows.form_first3f_frac_last.astype(float)
    late = rows.form_last3f_frac_last.astype(float)
    clock = rows.form_time_gap_km_last.astype(float)
    workout = rows.cyb_workout_index.astype(float)
    finish = rows.cyb_finish_index.astype(float)
    rest = np.log1p(rows.previous_days_ago.astype(float).where(rows.previous_days_ago.ge(0)))
    workout_days = rows.cha_workout_days_ago.astype(float)
    observed_early = groups.form_first3f_frac_last.transform("count").astype(float)
    early_fast = early.lt(0.25).groupby(rows.race_id).transform("sum").div(observed_early.where(observed_early.ge(3)))
    relative_idm = groups.idm.rank(pct=True)
    relative_ref = groups.ref_win.rank(pct=True)
    ref = rows.ref_win.astype(float)
    past_win = rows.past_final_win_last.astype(float)
    return rows.assign(
        relative_idm_rank=relative_idm,
        relative_idm_gap=idm - groups.idm.transform("max"),
        relative_late_rank=groups.form_last3f_frac_last.rank(pct=True, ascending=False),
        relative_last_clock_rank=groups.form_time_gap_km_last.rank(pct=True, ascending=False),
        relative_idm_spread=groups.idm.transform("std"),
        early_observed_share=observed_early / field,
        early_pressure=groups.form_first3f_frac_last.transform("mean").where(observed_early.ge(3)),
        early_fast_share=early_fast,
        late_advantage_under_pressure=(0.5 - late) * early_fast,
        early_late_balance=early - late,
        workout_relative_index=workout - groups.cyb_workout_index.transform("median"),
        workout_relative_finish=finish - groups.cyb_finish_index.transform("median"),
        workout_rank=groups.cyb_workout_index.rank(pct=True),
        workout_fresh_index=workout * np.exp(-workout_days / 10),
        workout_rest_strength=finish * rest,
        workout_available_share=groups.cyb_workout_index.transform("count").div(field),
        rest_log=rest,
        rest_clock=rest * clock,
        rest_idm=rest * idm,
        distance_clock=rows.form_last_distance_gap.astype(float) * clock,
        surface_late=rows.form_last_same_surface.astype(float) * late,
        rest_missing=rest.isna().astype(float),
        reference_rank=relative_ref,
        reference_front_gap=ref - groups.ref_win.transform("max"),
        reference_entropy=(-ref * np.exp(ref)).groupby(rows.race_id).transform("sum").where(ref.notna()),
        reference_win_place_gap=ref - rows.ref_place.astype(float),
        reference_idm_rank_gap=relative_ref - relative_idm,
        past_win_mean_gap=past_win - rows.past_final_win_mean3.astype(float),
        past_win_vs_place=past_win - rows.past_final_place_last.astype(float),
        past_vs_reference=past_win - ref,
        past_move_consistency=rows.past_win_move_last - rows.past_win_move_mean3,
        past_status_share=groups.past_final_win_last.transform("count").div(field),
    )


def _band(distance):
    return pd.cut(distance.astype(float), bins=[0, 1300, 1750, 2050, 2450, np.inf],
                  labels=["sprint", "mile", "middle", "long", "extended"]).astype("string")


def _rolling(frame, keys, cols, expression):
    by = frame.groupby(keys, sort=False, observed=True)[cols]
    return expression(by.rolling(5, min_periods=1)).droplevel(list(range(len(keys)))).reindex(frame.index)


def _horse_history(rows, form):
    form = form.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    rank.require(not form.duplicated(["race_date", "horse_id"]).any(), "DUPLICATE_HISTORY_HORSE_DAY")
    grouped = form.groupby("race_id", sort=False)
    size = grouped.horse_id.transform("size")
    finish = (form.finish_order - 1) / (size - 1).where(size.ge(2))
    time = form.finish_time.where(form.finish_order.notna() & form.finish_time.gt(0))
    gap = (time - time.groupby(form.race_id).transform("min")) / (form.distance / 1000).where(form.distance.gt(0))
    late = form.last_3f.where(form.last_3f.gt(0) & form.finish_order.notna())
    late_rank = (late.groupby(form.race_id).rank() - 1) / (size - 1).where(size.ge(2))
    form = form.assign(
        finish_quality=finish, clock_gap=gap, late_rank=late_rank,
        venue_code=form.race_id.str[4:6], distance_band=_band(form.distance),
        effective_on=pd.to_datetime(form.race_date) + pd.Timedelta(days=ability.LAG),
    )
    ordered = form.groupby("horse_id", sort=False)
    means = _rolling(form, ["horse_id"], ["finish_quality", "clock_gap", "win", "late_rank"],
                     lambda window: window.mean())
    dispersions = _rolling(form, ["horse_id"], ["finish_quality", "clock_gap"],
                           lambda window: window.std(ddof=0))
    best_clock = _rolling(form, ["horse_id"], ["clock_gap"], lambda window: window.min())
    older = ordered.finish_quality.shift(2)
    weighted = (3 * form.finish_quality + 2 * ordered.finish_quality.shift(1) + older) / 6
    overall = form[["horse_id", "effective_on"]].assign(
        last5_finish_sd=dispersions.finish_quality,
        last5_clock_sd=dispersions.clock_gap,
        last5_best_clock=best_clock.clock_gap,
        last5_win_rate=means.win,
        last5_runs=np.minimum(ordered.cumcount() + 1, 5),
        last5_finish_trend=form.finish_quality - means.finish_quality,
        last5_clock_trend=form.clock_gap - means.clock_gap,
        last5_finish_span=form.finish_quality - older,
        last5_weighted_finish=weighted,
        last5_late_mean=means.late_rank,
    )
    when = pd.to_datetime(rows.race_date)
    attached = [ability._asof(rows, overall, ["horse_id"], when)]
    for label, key in (("course", "venue_code"), ("band", "distance_band")):
        keys = ["horse_id", "track_code", key]
        observed = form.dropna(subset=keys)
        means = _rolling(observed, keys, ["finish_quality", "top3"], lambda window: window.mean())
        facts = observed[keys + ["effective_on"]].assign(**{
            f"{label}_surface_count": observed.groupby(keys, sort=False, observed=True).cumcount() + 1,
            f"{label}_surface_finish": means.finish_quality,
            f"{label}_surface_top3": means.top3,
        })
        attached.append(ability._asof(rows, facts, keys, when))
    return pd.concat([rows, *attached], axis=1)


def _context_rate(rows, name, keys):
    # The neutral reference is the chance afforded by field size alone. Outcomes a
    # race day can contribute to later days only, after the same 7-day lag as form.
    size = rows.field_size.astype(float)
    keys = list(keys)
    days = pd.to_datetime(rows.race_date)
    measured = rows[keys + ["race_date"]].assign(
        support=1,
        win_advantage=rows.win.astype(float) - 1 / size,
        top3_advantage=rows.top3.astype(float) - 3 / size,
    )
    cols = ["support", "win_advantage", "top3_advantage"]
    counts = measured.groupby(keys + ["race_date"], sort=True, observed=True)[cols].sum().reset_index()
    counts[cols] = counts.groupby(keys, sort=False, observed=True)[cols].cumsum()
    counts["effective_on"] = pd.to_datetime(counts.pop("race_date")) + pd.Timedelta(days=ability.LAG)
    counts[["win_advantage", "top3_advantage"]] = (
        counts[["win_advantage", "top3_advantage"]].div(counts.support + 40, axis=0)
    )
    facts = counts.rename(columns={col: f"{name}_{col}" for col in cols})
    return ability._asof(rows, facts, keys, days)


def prepare(rows, form):
    rows = _field_context(rows)
    rows = rows.assign(distance_band=_band(rows.distance), age_band=rows.age.clip(upper=6).astype("string"))
    rows = _horse_history(rows, form)
    rates = [_context_rate(rows, name, keys)
             for apps in RATE_SPECS.values() for name, *keys in apps]
    return pd.concat([rows.drop(columns=["distance_band", "age_band"]), *rates], axis=1)
