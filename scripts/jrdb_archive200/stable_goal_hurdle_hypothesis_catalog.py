"""Pre-registered hurdle feature hypotheses using the signed v8 input columns."""

from __future__ import annotations

import numpy as np
import pandas as pd


class InputField:
    def __init__(self, rows):
        self.rows = rows
        self.race = rows.race_id

    def __getitem__(self, column):
        return self.rows[column].astype(float)

    def mean(self, values):
        return values.groupby(self.race, sort=False).transform("mean")

    def spread(self, values):
        return values.groupby(self.race, sort=False).transform("std")

    def center(self, values):
        return values - self.mean(values)

    def percentile(self, values):
        return values.groupby(self.race, sort=False).rank(pct=True)

    def share(self, predicate):
        return self.mean(predicate.astype(float))

    def confidence(self, column, prior):
        values = self[column].clip(lower=0)
        return values / (values + prior)

    @property
    def recent_jump(self):
        return np.exp2(-self["jump_days"] / 100)

    @property
    def recent_flat(self):
        return np.exp2(-self["flat_days"] / 100)

    @property
    def novice(self):
        return 1 / (1 + self["jump_starts"])

    @property
    def state(self):
        experience = self["jump_starts"]
        return pd.Series(
            np.select(
                [experience.eq(0), experience.le(2), experience.gt(2)],
                [0, 1, 2],
                default=np.nan,
            ),
            index=experience.index,
        )


def _clock_route(a):
    reliable = a.confidence("sed_clock_support", 3) * a.confidence(
        "sed_course_support", 3
    )
    return (a["sed_course_clock"] - a["sed_clock_quality"]) * reliable


def _context_robustness(a):
    evidence = a.confidence("recent_route_support", 3)
    return (a["recent_route_quality"] - a["recent_hurdle_quality"]) * evidence


def _dominant_clock(a):
    source = a["sed_clock_quality"]
    return (
        a.percentile(source) * a.spread(source) * a.confidence("sed_clock_support", 3)
    )


def _track_condition_surprise(a):
    source = a["sed_course_clock"]
    rank = a.percentile(source)
    return (rank - a.percentile(a["sed_clock_quality"])) * a.confidence(
        "sed_course_support", 4
    )


def _field_crowding(a):
    head = a["field_size"]
    usable = a.confidence("sed_passing_support", 4)
    return (a["sed_late_position"] - a["sed_early_position"]) * usable * (head - 10)


def _field_escape_control(a):
    early = a.percentile(a["sed_early_position"])
    prominent = early.ge(0.7).where(early.notna())
    return early * a.mean(prominent.astype(float))


def _occupation(a):
    size = a["field_size"]
    return (a["post_fraction"] - 0.5) * a["sed_early_position"] * (size / 12)


def _completion_stress(a):
    risk = 1 - a["jump_finish_rate3"]
    return risk * a.mean(risk) * a.confidence("jump_starts", 2)


def _jump_form_conflict(a):
    return (a["jump_top3_rate3"] - a["jump_rank_score3"]) * a.confidence(
        "jump_starts", 2
    )


def _layoff_and_completion(a):
    return (1 - a.recent_jump) * a["jump_finish_rate3"]


def _form_decay_competition(a):
    estimate = a["jump_rank_score3"] * a.recent_jump
    return a.center(estimate)


def _recent_route_form_conflict(a):
    return (a["recent_route_top3"] - a["recent_route_quality"]) * a.confidence(
        "recent_route_support", 3
    )


def _experience_trend(a):
    return (a["recent_hurdle_experience"] - a["jump_starts"]) / (1 + a["jump_starts"])


def _mixed_experience(a):
    experience = a.state
    share = a.share(experience.eq(0))
    return a.novice * a.center(a["flat_rank_score3"]) * share


def _experienced_opponent_depth(a):
    quality = a["jump_rank_score3"].where(a.state.eq(2))
    return a["jump_rank_score3"] - a.mean(quality)


def _veteran_spread(a):
    known = a.confidence("jump_starts", 3)
    return known * a.spread(a["recent_hurdle_quality"].where(a.state.eq(2)))


def _debut_flat_rehearsal(a):
    usable = a["flat_finish_rate3"] * a.recent_flat
    return a.novice * (a.percentile(usable) - a.percentile(a["flat_rank_score3"]))


def _flat_distance_ecology(a):
    return a.novice * a["flat_rank_score3"] * ((a["flat_last_distance"] - 1800) / 800)


def _recent_flat_evidence_curve(a):
    relative = a.center(a["rival_flat_form_level"])
    return relative * a.novice * a.recent_flat


def _transition_performance_conflict(a):
    relative_flat = a.percentile(a["flat_rank_score3"])
    relative_jump = a.percentile(a["jump_rank_score3"])
    return a.novice * (relative_flat - relative_jump)


def _class_specialization(a):
    return a["open_race"] * a["jump_rank_score3"] * a.confidence("jump_starts", 3)


def _first_transition_class_stress(a):
    return a.novice * a["open_race"] * a["flat_top2_rate3"]


def _course_distance_move(a):
    return a["jump_last_distance_delta"] * a["jump_rank_score3"] * a.recent_jump / 500


def _repeat_course_completion(a):
    return (a["horse_venue_jump_finish_rate5"] - a["jump_finish_rate3"]) * a.confidence(
        "horse_venue_jump_starts", 2
    )


def _training_signal_gap(a):
    work = a.percentile(a["chokyo_index"])
    stable = a.percentile(a["kyusha_index"])
    return (work - stable) * a.novice


def _independent_workout_confirm(a):
    work = a.percentile(a["chokyo_index"])
    field_index = a.percentile(a["idm"])
    return (work - 0.5) * (field_index - 0.5)


def _rider_transfer(a):
    diff = a["jockey_venue_jump_rank_score20"] - a["jockey_jump_rank_score50"]
    return diff * a.confidence("jockey_venue_jump_starts", 8)


def _trainer_novice_support(a):
    diff = a["trainer_venue_jump_top3_rate20"] - a["trainer_jump_top3_rate50"]
    return diff * a.confidence("trainer_venue_jump_starts", 8) * a.novice


def _connections_agreement(a):
    jockey = a.percentile(a["jockey_jump_rank_score50"]) - 0.5
    trainer = a.percentile(a["trainer_jump_rank_score50"]) - 0.5
    return jockey * trainer


def _declared_load_experience(a):
    return a["relative_weight"] * a.confidence("jump_starts", 3)


def _declared_load_clock(a):
    return (
        a["relative_weight"]
        * a["sed_clock_quality"]
        * a.confidence("sed_clock_support", 3)
    )


def _declared_load_course(a):
    return (
        a["relative_weight"] * ((a["distance"] - 3000) / 500) * a["jump_finish_rate3"]
    )


def _maturity_and_clock(a):
    return (
        a["relative_age"]
        * a["sed_passing_gain"]
        * a.confidence("sed_passing_support", 3)
    )


HYPOTHESES = (
    (
        "course_clock_transfer",
        "Course-specific clock quality can differ systematically from overall clock quality after requiring support for both measures.",
        _clock_route,
    ),
    (
        "recent_route_specialization",
        "Recent same-route performance may reveal a specialization over general recent hurdle quality.",
        _context_robustness,
    ),
    (
        "clock_dispersion",
        "A high clock rank carries different value in a field with widely separated clock quality.",
        _dominant_clock,
    ),
    (
        "course_clock_rank_disagreement",
        "A horse ranked substantially differently on local versus general hurdle clocks may transfer imperfectly to this course.",
        _track_condition_surprise,
    ),
    (
        "traffic_passing_by_field_size",
        "Change in passing position can matter more when more runners compete for room.",
        _field_crowding,
    ),
    (
        "prominent_runner_density",
        "Early-position history may confer less advantage when several rivals are usually prominent.",
        _field_escape_control,
    ),
    (
        "early_position_and_gate",
        "A runner's usual early position may interact with outside placement in a crowded field.",
        _occupation,
    ),
    (
        "completion_risk_competition",
        "Individual non-completion history should be interpreted relative to a field's aggregate non-completion evidence.",
        _completion_stress,
    ),
    (
        "top3_vs_finish_rank",
        "Horses that often finish in the first three may differ from runners with equally good average rank but fewer podiums.",
        _jump_form_conflict,
    ),
    (
        "layoff_and_completion",
        "A hurdle layoff may affect a consistently finishing horse differently from a horse with prior non-completion.",
        _layoff_and_completion,
    ),
    (
        "decay_form_field_position",
        "Relative obstacle rank history should decay with the horse's own time since its last hurdle run.",
        _form_decay_competition,
    ),
    (
        "route_podium_conflict",
        "Recent local podium rate can disagree with local average quality even with enough route evidence.",
        _recent_route_form_conflict,
    ),
    (
        "recent_to_lifetime_exposure",
        "The recent share of lifetime hurdle exposure may distinguish active jumping campaigns from old hurdle experience.",
        _experience_trend,
    ),
    (
        "debutant_field_density",
        "The value of flat form for a likely newcomer depends on the proportion of known debutants in this field.",
        _mixed_experience,
    ),
    (
        "veteran_opposition_strength",
        "Experienced opponents may provide a more informative benchmark than the field-wide average.",
        _experienced_opponent_depth,
    ),
    (
        "established_opposition_spread",
        "Current dispersion among established jumpers can modify the value of a horse's own jumping experience.",
        _veteran_spread,
    ),
    (
        "flat_completion_vs_quality",
        "Recent flat completion may reveal a distinct transferable ability compared with flat finishing quality for a newcomer.",
        _debut_flat_rehearsal,
    ),
    (
        "flat_endurance_transition",
        "A prior flat performance at a longer distance may offer extra evidence when hurdle experience is limited.",
        _flat_distance_ecology,
    ),
    (
        "strength_adjusted_flat_recency",
        "Strength-adjusted evidence from flat rivals may matter most when both recent and relevant to a newcomer.",
        _recent_flat_evidence_curve,
    ),
    (
        "cross_surface_relative_form_gap",
        "Early hurdle runners whose flat rank differs from their hurdle rank may need a different evidence balance.",
        _transition_performance_conflict,
    ),
    (
        "open_class_confirmed_experience",
        "Established jumping form may carry different reliability in open obstacle races.",
        _class_specialization,
    ),
    (
        "first_transition_open_class",
        "Flat placing evidence may transfer differently when an inexperienced jumper enters an open hurdle field.",
        _first_transition_class_stress,
    ),
    (
        "distance_move_recent_quality",
        "Good recent jumping form may be less portable across a material distance change.",
        _course_distance_move,
    ),
    (
        "horse_local_completion_change",
        "A horse's jump completion rate at today's venue may differ from its overall completion rate.",
        _repeat_course_completion,
    ),
    (
        "workout_stable_signal_disagreement",
        "Differences between declared JRDB training and stable indices may carry information for inexperienced jumpers.",
        _training_signal_gap,
    ),
    (
        "workout_idm_confirmation",
        "Agreement between field-relative training and pre-race JRDB ability indices can qualify each signal.",
        _independent_workout_confirm,
    ),
    (
        "rider_venue_specialization",
        "A jockey's local obstacle quality may systematically differ from the same jockey's general obstacle results.",
        _rider_transfer,
    ),
    (
        "trainer_venue_novice",
        "Trainer venue specialization may matter more early in a horse's obstacle career.",
        _trainer_novice_support,
    ),
    (
        "rider_trainer_form_agreement",
        "The pair of relative rider and trainer strengths may reveal agreement or disagreement hidden in individual scores.",
        _connections_agreement,
    ),
    (
        "declared_load_experience",
        "Carried weight relative to the field may have different effects at different obstacle experience levels.",
        _declared_load_experience,
    ),
    (
        "declared_load_clock_strength",
        "Prior verified jump clocks may alter how carried weight compares among today's obstacle entrants.",
        _declared_load_clock,
    ),
    (
        "declared_load_route_distance",
        "The relationship between declared load and previous obstacle completion may vary with today's distance.",
        _declared_load_course,
    ),
    (
        "age_and_passing_gain",
        "Field-relative age may change the interpretation of past late passing gains over obstacles.",
        _maturity_and_clock,
    ),
)
