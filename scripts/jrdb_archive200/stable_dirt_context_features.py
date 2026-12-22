"""Pre-race dirt context from a complete card and strictly earlier JRDB starts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stable_dirt_three_year_inputs as source

flat, c, KEYS = source.flat, source.c, source.KEYS
LAG = 7
LOOKBACK = 540
GROUPS = {
    "local_gate_contention": (
        "neighbor_pace",
        "expected_crossings",
        "gate_edge",
        "local_advantage",
    ),
    "front_cluster_and_closer": (
        "pace_leader_gap",
        "fast_gate_density",
        "front_advantage",
        "late_pace_fit",
    ),
    "same_venue_distance": (
        "visit_support",
        "visit_quality",
        "venue_clock",
        "venue_repeatability",
    ),
    "trip_coverage_and_transfer": (
        "shorter_experience",
        "longer_experience",
        "surface_transfer",
        "prior_distance_reliability",
    ),
    "conditioning_and_form_stability": (
        "form_volatility",
        "recent_improvement",
        "fitness_from_gaps",
        "clock_stability",
    ),
    "pace_specific_history": (
        "pressure_response_slope",
        "pressure_support",
        "pace_fit_quality",
        "lone_lead_quality",
    ),
    "quality_of_previous_opposition": (
        "prior_field_clock",
        "strong_field_response",
        "class_adjusted_form",
        "previous_class_change",
    ),
    "jockey_trainer_continuity": (
        "same_rider_quality",
        "same_trainer_quality",
        "rider_course",
        "trainer_course",
    ),
    "rider_and_trainer_pair_fit": (
        "rider_sprint",
        "trainer_sprint",
        "connection_pair",
        "transfer_to_rider",
    ),
    "finish_quality_under_load": (
        "stance_recovery",
        "late_after_push",
        "workout_tactical",
        "weight_pressure",
    ),
}


def _numeric(values):
    return pd.to_numeric(values, errors="coerce").to_numpy(float, na_value=np.nan)


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _rank_fraction(value, size):
    return ((value - 1) / np.maximum(size - 1, 1)).clip(0, 1)


def _facts(form):
    c.require(not form.duplicated(KEYS).any(), "DIRT_CONTEXT_DUPLICATE_START")
    form = form.loc[form.track_code.isin((1, 2))].reset_index(drop=True)
    races = form.race_id
    size = form.horse_number.groupby(races).transform("size")
    finish = _numeric(form.finish_order)
    valid = (finish >= 1) & (finish <= size) & ~form.abnormal_code.isin((3, 4))
    merit = pd.Series(1 - 2 * _rank_fraction(finish, size)).where(valid)
    speed = (1000 * form.finish_time / form.distance).where(valid).astype(float)
    speed = speed.where(speed.between(45, 95))
    # Relative to other races at this venue, distance band and historical meeting day.
    race_clock = speed.groupby(races).transform("median")
    race_clock_summary = form.assign(
        venue=form.race_id.str[4:6], band=(form.distance + 100) // 200, clock=race_clock
    ).drop_duplicates("race_id")
    course = race_clock_summary.groupby(["race_date", "venue", "band", "track_code"])[
        "clock"
    ].transform("median")
    course_clock = races.map(
        dict(zip(race_clock_summary.race_id, course, strict=True))
    ).astype(float)
    field_quality = (course_clock - race_clock).clip(-3, 3)
    clock = (race_clock - speed).clip(-4, 3)
    corner = form.corner_1.where(form.corner_1.gt(0), form.corner_2)
    early = pd.Series(1 - _rank_fraction(_numeric(corner), size)).where(corner.gt(0))
    first = (_numeric(form.first_3f) / 6).clip(4.5, 8.0)
    first = pd.Series(first).where(form.first_3f.between(26, 50))
    first = first.groupby(races).transform("median") - first
    final = (_numeric(form.last_3f) / 6).clip(4.5, 8.5)
    final = pd.Series(final).where(form.last_3f.between(26, 53))
    final = final.groupby(races).transform("median") - final
    identities = pd.factorize(form.horse_id, sort=True)[0]
    days = _days(form.race_date)
    keys = identities * 100_000 + days
    order = np.argsort(keys, kind="stable")
    before = np.searchsorted(keys[order], keys - LAG, side="right") - 1
    past = order[before.clip(0)]
    observed = (
        (before >= 0)
        & (identities[past] == identities)
        & (days - days[past] <= LOOKBACK)
    )
    c.require(
        (days[observed] - days[past[observed]] >= LAG).all(),
        "DIRT_CONTEXT_PAST_RACE_PACE_LEAK",
    )
    early_reference = np.where(observed, _numeric(first)[past], np.nan)
    supported = np.isfinite(early_reference)
    front = supported & (early_reference > 0.08)
    eligible = pd.Series(supported).groupby(races).transform("sum") - supported
    number = pd.Series(front).groupby(races).transform("sum") - front
    pressure = ((number + 1) / (eligible + 4)).where(eligible >= 4)
    recovery = 1 - _rank_fraction(finish, size) - early
    return form.assign(
        merit=merit,
        clock=clock,
        field_quality=field_quality,
        pressure=pressure.astype(float),
        early=early,
        early_clock=first,
        late=final,
        recovery=recovery.where(valid),
        venue=form.race_id.str[4:6],
        band=np.where(form.distance.le(1400), "short", "long"),
    )


def _past(cards, facts):
    ids = pd.concat((facts.horse_id, cards.horse_id), ignore_index=True)
    historic, target = np.split(pd.factorize(ids, sort=True)[0], [len(facts)])
    days, cutoff = _days(facts.race_date), _days(cards.race_date)
    raw_key = historic * 100_000 + days
    order = np.argsort(raw_key, kind="stable")
    ends = np.searchsorted(
        raw_key[order], target * 100_000 + cutoff - LAG, side="right"
    )
    location = ends[:, None] - np.arange(1, 17)
    index = order[location.clip(0)]
    age = cutoff[:, None] - days[index]
    allowed = (location >= 0) & (historic[index] == target[:, None]) & (age <= LOOKBACK)
    c.require((age[allowed] >= LAG).all(), "DIRT_CONTEXT_FUTURE_START")
    return index, allowed, np.exp2(-age.clip(0) / 155), age


def _mean(values, weights, mask):
    use = mask & np.isfinite(values)
    w = np.where(use, weights, 0)
    sw = w.sum(axis=1)
    return np.divide(
        np.sum(w * np.where(use, values, 0), axis=1),
        sw,
        out=np.full(len(sw), np.nan),
        where=sw > 0,
    )


def _connection(cards, facts, columns):
    left, right = columns
    history_id = (
        facts[left].fillna("missing").str.cat(facts[right].fillna("missing"), sep="|")
    )
    card_id = (
        cards[left].fillna("unknown").str.cat(cards[right].fillna("unknown"), sep="|")
    )
    ranks = pd.factorize(
        pd.concat((history_id, card_id), ignore_index=True), sort=True
    )[0]
    historical, target = np.split(ranks, [len(facts)])
    date = _days(facts.race_date)
    cutoff = _days(cards.race_date)
    keys = historical * 100_000 + date
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    at = target * 100_000 + cutoff
    through = np.searchsorted(keys, at - LAG, side="right")
    start = np.searchsorted(keys, at - 365, side="left")
    ranks = _numeric(facts.merit)[order]
    result = np.r_[0, np.cumsum(np.nan_to_num(ranks))]
    count = np.r_[0, np.isfinite(ranks).cumsum()]
    total = count[through] - count[start]
    return (result[through] - result[start]) / (total + 18)


def _competition(cards):
    n = len(cards)
    base = np.full((n, 8), np.nan)
    sizes = flat.refinement.odds.sizes_from_ids(cards.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    early = 1 - _numeric(cards.form_early_pos_frac_last)
    raw_first = cards.form_first3f_frac_mean3.groupby(cards.race_id).rank(
        pct=True, ascending=False
    )
    fallback = _numeric(raw_first)
    early = np.where(np.isfinite(early), early, 0.45 + 0.30 * (fallback - 0.5))
    late = -_numeric(cards.form_last3f_frac_mean3)
    pressure = _numeric(cards.early_fast_share)
    for field_size in np.unique(sizes):
        idx = starts[sizes == field_size, None] + np.arange(field_size)
        e = early[idx]
        known = np.isfinite(e)
        gate = _numeric(cards.horse_number)[idx]
        gaps = gate[:, None, :] - gate[:, :, None]
        near = (abs(gaps) <= 2) & (gaps != 0) & known[:, None, :]
        e_near = np.where(near, e[:, None, :], 0)
        count = near.sum(axis=-1)
        neighbor = (e_near.sum(axis=-1) + 0.5) / (count + 1)
        inner = near & (gaps < 0)
        outer = near & (gaps > 0)
        approaching = np.maximum(0, e[:, None, :] - e[:, :, None])
        likely_to_cross = np.where(outer, approaching, 0).sum(axis=-1) - np.where(
            inner, approaching, 0
        ).sum(axis=-1)
        edge = (gate - gate.min(axis=1, keepdims=True)) / np.maximum(
            gate.max(axis=1, keepdims=True) - gate.min(axis=1, keepdims=True), 1
        )
        clean = np.where(known, e, -1)
        leading = np.sort(clean, axis=1)[:, -2:]
        have_two = known.sum(axis=1) >= 2
        leader_gap = np.where(
            have_two, (leading[:, 1] - leading[:, 0]).clip(0, 1), np.nan
        )
        top = known & (e >= 0.72)
        density = (near & top[:, None, :]).sum(axis=-1) / (count + 1)
        base[idx] = np.stack(
            (
                neighbor,
                likely_to_cross,
                edge,
                e - neighbor,
                np.broadcast_to(leader_gap[:, None], e.shape),
                density,
                np.where(have_two[:, None], e - leading[:, 1, None], np.nan),
                late[idx] * pressure[idx],
            ),
            axis=-1,
        )
    return dict(
        zip(
            (*GROUPS["local_gate_contention"], *GROUPS["front_cluster_and_closer"]),
            base.T,
            strict=True,
        )
    )


def project(cards, form):
    """Apply the same date/runner logic to retrospective cards or a live field."""
    cards = flat._order(cards)
    facts = _facts(form)
    cards = cards.assign(
        venue=cards.race_id.str[4:6],
        band=np.where(cards.distance.le(1400), "short", "long"),
    )
    index, valid, decay, age = _past(cards, facts)
    venue = facts.venue.to_numpy()[index] == cards.venue.to_numpy()[:, None]
    diff = _numeric(facts.distance)[index] - _numeric(cards.distance)[:, None]
    near = abs(diff) <= 200
    dirt = facts.track_code.to_numpy()[index] == 2
    merit, clock, history_pressure, past_class, recovery, late, early = (
        _numeric(facts[name])[index]
        for name in (
            "merit",
            "clock",
            "pressure",
            "field_quality",
            "recovery",
            "late",
            "early",
        )
    )

    def mean(values, rule):
        return _mean(values, decay, valid & rule)

    quality = mean(merit, dirt)
    prior_clock = np.where(
        valid[:, 0], _numeric(facts.early_clock)[index[:, 0]], np.nan
    )
    known = np.isfinite(prior_clock)
    early_front = known & (prior_clock > 0.08)
    observed = pd.Series(known).groupby(cards.race_id).transform("sum") - known
    front_count = (
        pd.Series(early_front).groupby(cards.race_id).transform("sum") - early_front
    )
    pace = _numeric(((front_count + 1) / (observed + 4)).where(observed >= 4))
    pressured = history_pressure >= 0.28
    similar_pace = abs(history_pressure - pace[:, None]) <= 0.12
    fast_lead = history_pressure < 0.20
    response_support = dirt & np.isfinite(history_pressure) & np.isfinite(merit)
    centered_pace = history_pressure - mean(history_pressure, response_support)[:, None]
    centered_result = merit - mean(merit, response_support)[:, None]
    pressure_slope = mean(centered_pace * centered_result, response_support) / (
        mean(centered_pace**2, response_support) + 0.025
    )
    current_rider = cards.jockey_id.fillna("current_?").to_numpy()
    current_trainer = cards.trainer_id.fillna("current_?").to_numpy()
    same_rider = (
        facts.jockey_id.fillna("history_?").to_numpy()[index] == current_rider[:, None]
    )
    same_trainer = (
        facts.trainer_id.fillna("history_?").to_numpy()[index]
        == current_trainer[:, None]
    )
    signed = np.where(valid[:, :1], merit[:, :1], np.nan)[:, 0]
    same_course = dirt & venue & near
    local = _competition(cards)
    features = {
        **local,
        "visit_support": (decay * (valid & same_course)).sum(axis=1),
        "visit_quality": mean(merit, same_course) - quality,
        "venue_clock": mean(clock, same_course),
        "venue_repeatability": mean(merit * merit, same_course)
        - mean(merit, same_course) ** 2,
        "shorter_experience": mean(merit, dirt & (diff <= -200)) - quality,
        "longer_experience": mean(merit, dirt & (diff >= 200)) - quality,
        "surface_transfer": mean(merit, dirt) - mean(merit, ~dirt),
        "prior_distance_reliability": (decay * (valid & near & dirt)).sum(axis=1),
        "form_volatility": mean(merit**2, dirt) - quality**2,
        "recent_improvement": signed - quality,
        "fitness_from_gaps": mean(merit, dirt & (age <= 85))
        - mean(merit, dirt & (age > 85)),
        "clock_stability": mean(clock**2, dirt) - mean(clock, dirt) ** 2,
        "pressure_response_slope": pressure_slope * (pace - 0.40),
        "pressure_support": (decay * (valid & dirt & pressured)).sum(axis=1),
        "pace_fit_quality": mean(merit, dirt & similar_pace) - quality,
        "lone_lead_quality": mean(merit, dirt & fast_lead & (early >= 0.72)),
        "prior_field_clock": mean(past_class, dirt),
        "strong_field_response": mean(merit, dirt & (past_class >= 0.2)) - quality,
        "class_adjusted_form": mean(merit + 0.3 * past_class, dirt),
        "previous_class_change": mean(past_class, dirt & (age <= 85))
        - mean(past_class, dirt & (age > 85)),
        "same_rider_quality": mean(merit, dirt & same_rider) - quality,
        "same_trainer_quality": mean(merit, dirt & same_trainer) - quality,
        "stance_recovery": mean(recovery, dirt & (early > 0.68)),
        "late_after_push": mean(late, dirt & pressured & (early > 0.55)),
        "workout_tactical": _numeric(cards.workout_relative_finish)
        * local["local_advantage"],
        "weight_pressure": _numeric(cards.carried_weight)
        * (mean(recovery, dirt & pressured) - mean(recovery, dirt & fast_lead)),
        "transfer_to_rider": mean(merit, dirt & ~same_rider)
        - mean(merit, dirt & same_rider),
    }
    connections = facts.loc[facts.track_code.eq(2)]
    for name, cols in {
        "rider_course": ["jockey_id", "venue"],
        "trainer_course": ["trainer_id", "venue"],
        "rider_sprint": ["jockey_id", "band"],
        "trainer_sprint": ["trainer_id", "band"],
        "connection_pair": ["jockey_id", "trainer_id"],
    }.items():
        features[name] = _connection(cards, connections, cols)
    return cards[KEYS].assign(**features)
