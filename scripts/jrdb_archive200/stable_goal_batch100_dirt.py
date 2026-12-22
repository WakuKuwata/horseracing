"""Run the preregistered dirt rounds of the 100-round semiannual campaign."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_clock_position_rest as previous


engine = previous.engine
c, flat, latest, ability, replay, peer = (
    previous.c, previous.flat, previous.latest, previous.ability, previous.replay, previous.peer,
)
KEYS = engine.KEYS
OUT = previous.OUT.parent.with_name("stable-goal-batch100-20261205-v1") / "dirt"
FORM = {
    "early_section_stability": ("early_width", "Early-section consistency qualifies the average early speed."),
    "closing_section_stability": ("late_width", "A stable late sectional position differs from intermittent late speed."),
    "early_to_late_repeatability": ("flow_width", "Variation in early-to-late profile can separate versatile from erratic horses."),
    "sustained_sectional_strength": ("sustained_rate", "Frequency of strong early and late sections in the same past race captures sustained speed."),
    "middle_position_movement": ("middle_movement", "Movement from first to second corner supplies a distinct acceleration phase."),
    "turn_position_movement": ("turn_movement", "Movement from second to fourth corner captures the turn phase before the late straight."),
    "surface_switch_cadence": ("switch_rate", "Repeated turf/dirt changes in recent starts may affect dirt readiness differently from one transfer."),
    "time_since_same_surface": ("dirt_history_gap", "Time since the latest dirt start relative to the most recent overall run measures dirt-specific layoff."),
    "in_race_phase_recovery": ("phase_recovery", "Late gains following earlier position loss distinguish recovery from a simple closing average."),
    "sectional_imbalance_lower_tail": ("imbalance_floor", "The weakest phase in past runs may matter more than mean sectional rank."),
}
CARD = {
    "gate_distance_weighted_pace": (("inside_pace", "outside_pace"), "Relative pace of all inside and outside rivals, downweighted by gate separation, may affect access to the preferred early position."),
    "crowded_side_fast_rival_share": (("near_faster_count",), "The density of faster rivals within four stalls may matter regardless of average field pressure."),
    "fast_tail_versus_style": (("fast_tail_style",), "Very fast rivals can change the relative prospects of early and late styles even at the same average pace."),
    "split_corner_agreement": (("split_corner_disagree", "split_corner_pressure"), "Disagreement between historical first-section rank and corner position may identify good breaks that do not translate to a lead."),
    "late_workout_race_agreement": (("workout_closing_agree", "workout_closing_disagree"), "Fast workout finishes that agree with past late race speed may carry a different signal from workout-only acceleration."),
    "workout_split_shape": (("workout_finish_shape",), "An above-peer workout finish with modest overall index may signal a different preparation style."),
    "workout_late_relative_same_style": (("workout_same_style",), "Preparation is more comparable between horses that run with similar early styles."),
    "racing_workout_recency_gap": (("race_workout_recency_gap", "recency_only_one"), "Disagreement between recent racing and recent workout availability helps distinguish a stale record from fresh preparation."),
    "fresh_workout_after_layoff": (("freshness_combination",), "A recent workout after a long race break can distinguish actively prepared returning horses."),
    "workout_fast_tail_depth": (("workout_tail_advantage",), "The advantage implied by one horse's fast workout can depend on whether the field has several strong workouts."),
    "idm_workout_convergence": (("idm_workout_agree", "idm_workout_disagree"), "Agreement between JRDB IDM and workout index may be more reliable than either alone."),
    "clock_idm_disagreement": (("clock_idm_gap",), "Past physical speed relative to JRDB IDM identifies lower- or higher-rated horses with conflicting clock evidence."),
    "clock_idm_joint_opponents": (("dual_strong_rivals", "dual_own_gap"), "Strong rivals corroborated by both IDM and clock evidence raise the effective competition more than single-source leaders."),
    "field_evidence_concordance": (("field_concordance_gap",), "When rivals' speed and IDM ranks disagree widely, a horse's own disagreement may be less informative."),
    "trainer_rider_form_concordance": (("connections_strength", "connections_disagree_recent"), "Trainer and rider residuals that agree can matter differently when a horse also has strong recent form."),
    "outer_draw_signed_style": (("draw_by_style",), "An outer draw may matter differently for horses with early speed and horses with a stronger finish."),
    "weight_among_similar_pace": (("matched_style_weight",), "Compare assigned weight against rivals of similar early style rather than the entire field."),
    "weight_advantage_in_fast_field": (("load_pace_interaction",), "A weight advantage under concentrated early competition may be worth more than under modest pace pressure."),
    "workout_among_demographic_peers": (("workout_demographic_rank",), "A workout should be interpreted against runners at a similar age and of the same sex."),
    "leader_closing_threat": (("rival_leader_close",), "A likely fast rival that can also finish well changes the space for a late-runner recovery."),
    "target_distance_shift_with_closing": (("distance_shift_late",), "Closing capability may alter the impact of a large distance change from the horse's latest run."),
    "older_prepared_beneath_age_peer": (("age_prep_relative",), "An older horse's comparative workout evidence may offset a field with younger age peers."),
    "clock_workout_evidence_gap": (("clock_workout_gap", "clock_workout_one"), "Disagreement in old physical-clock and current workout evidence distinguishes conflicting data from sparse data."),
    "smaller_weight_groups": (("near_weight_clock",), "Clock form against opponents receiving nearly the same weight can clarify whether a favorable overall weight hides weaker form."),
}
HYPOTHESES = {
    name: {"features": [f"d100_{field}"], "hypothesis": text}
    for name, (field, text) in FORM.items()
} | {
    name: {"features": [f"d100_{field}" for field in fields], "hypothesis": text}
    for name, (fields, text) in CARD.items()
}
FEATURES = tuple(feature for arm in HYPOTHESES.values() for feature in arm["features"])
CARD_COLUMNS = (
    "age", "sex_code", "carried_weight", "previous_days_ago", "cha_workout_days_ago",
    "cyb_workout_index", "cyb_finish_index", "idm", "form_first3f_frac_mean3",
    "form_last3f_frac_mean3", "form_early_pos_frac_mean3", "form_time_gap_km_mean3",
    "form_finish_frac_mean3", "form_last_distance_gap", "distance",
    "dirt_rider_pre_cutoff_reference_residual_365d", "dirt_trainer_pre_cutoff_reference_residual_365d",
)


def _numeric(rows, name):
    return pd.to_numeric(rows[name], errors="coerce").to_numpy(float)


def _card(rows):
    ranks = rows[list(CARD_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    signed = {
        "early": -ranks.form_first3f_frac_mean3, "late": -ranks.form_last3f_frac_mean3,
        "corner": -ranks.form_early_pos_frac_mean3, "clock": -ranks.form_time_gap_km_mean3,
        "recent": -ranks.form_finish_frac_mean3, "idm": ranks.idm,
        "work": ranks.cyb_workout_index.where(ranks.cyb_workout_index.gt(0)),
        "finish_work": ranks.cyb_finish_index.where(ranks.cyb_finish_index.gt(0)),
        "fresh_work": -ranks.cha_workout_days_ago.where(ranks.cha_workout_days_ago.ge(0)),
        "fresh_race": -ranks.previous_days_ago.where(ranks.previous_days_ago.gt(0)),
    }
    rank = {k: v.groupby(rows.race_id).rank(pct=True).to_numpy(float) for k, v in signed.items()}
    early, late, clock, work = (rank[key] for key in ("early", "late", "clock", "work"))
    fin, recent, idm = (rank[key] for key in ("finish_work", "recent", "idm"))
    n = len(rows)
    result = {field.removeprefix("d100_"): np.full(n, np.nan) for field in FEATURES if field not in
              {f"d100_{name}" for name, _ in FORM.values()}}
    result.update({
        "split_corner_disagree": early - rank["corner"],
        "workout_closing_agree": np.minimum(fin, late),
        "workout_closing_disagree": fin - late,
        "workout_finish_shape": fin - work,
        "race_workout_recency_gap": rank["fresh_work"] - rank["fresh_race"],
        "recency_only_one": (np.isfinite(rank["fresh_work"]) ^ np.isfinite(rank["fresh_race"])).astype(float),
        "freshness_combination": rank["fresh_work"] * (1 - rank["fresh_race"]),
        "idm_workout_agree": np.minimum(idm, work),
        "idm_workout_disagree": idm - work,
        "clock_idm_gap": clock - idm,
        "clock_workout_gap": clock - work,
        "clock_workout_one": (np.isfinite(clock) ^ np.isfinite(work)).astype(float),
    })
    rider = _numeric(rows, "dirt_rider_pre_cutoff_reference_residual_365d")
    trainer = _numeric(rows, "dirt_trainer_pre_cutoff_reference_residual_365d")
    result["connections_strength"] = np.minimum(rider, trainer)
    result["connections_disagree_recent"] = (np.abs(rider - trainer) * recent)
    weight, age, sex = (_numeric(rows, name) for name in ("carried_weight", "age", "sex_code"))
    distance_gap, distance = (_numeric(rows, name) for name in ("form_last_distance_gap", "distance"))
    result["distance_shift_late"] = (distance_gap / np.where(distance > 0, distance, np.nan)) * late
    gate = _numeric(rows, "horse_number")
    pace = -_numeric(rows, "form_first3f_frac_mean3")
    for idx in rows.groupby(KEYS[:2], sort=False).indices.values():
        count = len(idx)
        if count < 4:
            continue
        E, L, C, W, F, I, A, S, K = (v[idx] for v in (early, late, clock, work, fin, idm, age, sex, weight))
        delta = gate[idx][None, :] - gate[idx][:, None]
        rivals = delta != 0
        close = np.abs(delta) <= 4
        known_early = rivals & np.isfinite(E)
        faster = E[None, :] > E[:, None]
        for name, side in (("inside_pace", delta < 0), ("outside_pace", delta > 0)):
            use = known_early & side
            mass = np.where(use, 1 / (1 + np.abs(delta)), 0)
            denom = mass.sum(axis=1)
            result[name][idx] = np.divide(mass @ np.nan_to_num(E), denom,
                                         out=np.full(count, np.nan), where=denom > 0)
        result["near_faster_count"][idx] = np.where(
            np.isfinite(E) & (known_early & close).any(axis=1), (known_early & close & faster).sum(axis=1), np.nan
        )
        result["draw_by_style"][idx] = ((gate[idx] - 1) / (count - 1) - .5) * (E - L)
        raw_pace = pace[idx]
        active_early = raw_pace[np.isfinite(raw_pace)]
        if len(active_early) >= 4:
            upper, center = np.quantile(active_early, [.75, .5])
            result["fast_tail_style"][idx] = (upper - center) * (E - L)
            pressure = np.mean(active_early >= -.35)
            result["split_corner_pressure"][idx] = (E - rank["corner"][idx]) * pressure
            if np.isfinite(K).any():
                result["load_pace_interaction"][idx] = (np.nanmedian(K) - K) * pressure
        same_style = rivals & (np.abs(E[None, :] - E[:, None]) <= .2)
        matched_weight = np.where(same_style, K, np.nan)
        matched_work = np.where(same_style, F, np.nan)
        demo_work = np.where(rivals & (np.abs(A[None, :] - A[:, None]) <= 1) & (S[None, :] == S[:, None]), F, np.nan)
        matched_clock = np.where(rivals & (np.abs(K[None, :] - K[:, None]) <= 1), C, np.nan)
        for name, matrix, own in (
            ("matched_style_weight", matched_weight, K), ("workout_same_style", matched_work, F),
            ("workout_demographic_rank", demo_work, F), ("near_weight_clock", matched_clock, C),
        ):
            ok = np.sum(np.isfinite(matrix), axis=1) >= 2
            result[name][idx[ok]] = own[ok] - np.nanmedian(matrix[ok], axis=1)
        if np.isfinite(W).sum() >= 4:
            med = np.nanmedian(W)
            strong_work = rivals & (W[None, :] >= .8)
            result["workout_tail_advantage"][idx] = (W - med) * strong_work.sum(axis=1) / (count - 1)
        dual = np.minimum(I, C)
        if np.isfinite(dual).sum() >= 4:
            shared = rivals & np.isfinite(dual)
            result["dual_strong_rivals"][idx] = (shared & (dual >= .75)).sum(axis=1) / shared.sum(axis=1)
            result["dual_own_gap"][idx] = dual - np.nanmedian(dual)
            result["field_concordance_gap"][idx] = (I - C) * np.nanmean(np.abs(I - C))
        candidates = np.isfinite(E) & np.isfinite(L)
        if candidates.sum() >= 3:
            order = np.flatnonzero(candidates)
            top = order[np.lexsort((gate[idx][order], -E[order]))][:2]
            result["rival_leader_close"][idx] = np.where(
                np.arange(count) == top[0], L[top[1]], L[top[0]]
            )
        if np.isfinite(A).sum() >= 4:
            result["age_prep_relative"][idx] = (A - np.nanmedian(A)) * F
    return rows[KEYS].assign(**{f"d100_{name}": values for name, values in result.items()})


def _form_book(form):
    rows = flat._order(form)
    field = rows.groupby("race_id").horse_id.transform("size")
    finish = rows.finish_order
    run = rows.track_code.eq(2) & finish.notna()
    letters = {}
    for key, name in (("early", "first_3f"), ("late", "last_3f")):
        valid = run & rows[name].gt(0)
        valid &= valid.groupby(rows.race_id).transform("all")
        letters[key] = ((rows[name].where(valid).groupby(rows.race_id).rank() - 1)
                        / (field - 1).where(field > 1))
    corner = rows[["corner_1", "corner_2", "corner_4"]].astype(float)
    corner = corner.where(corner.ge(1) & corner.le(field, axis=0))
    depth = (field - 1).where(run & field.gt(1))
    flow = letters["late"] - letters["early"]
    data = rows[["horse_id"]].assign(
        past_day=pd.to_datetime(rows.race_date).astype("datetime64[us]"),
        dirt_day=pd.to_datetime(rows.race_date.where(rows.track_code.eq(2))).astype("datetime64[us]"),
        surface=rows.track_code,
        early=letters["early"], late=letters["late"], flow=flow,
        sustained=(letters["early"].le(.35) & letters["late"].le(.35)).astype(float).where(flow.notna()),
        middle=(corner.corner_1 - corner.corner_2) / depth,
        turn=(corner.corner_2 - corner.corner_4) / depth,
        recovery=((corner.corner_4 - finish).clip(lower=0) / depth).where(corner.corner_4.gt(corner.corner_2)),
        slowest=pd.concat(letters, axis=1).max(axis=1, skipna=False),
    )
    data["dirt_day"] = data.dirt_day.groupby(data.horse_id, sort=False).ffill()
    data["effective_on"] = data.past_day + pd.Timedelta(days=ability.LAG)
    fields = ["past_day", "surface", "early", "late", "flow", "sustained", "middle", "turn", "recovery", "slowest"]
    group = data.groupby("horse_id", sort=False)[fields]
    return pd.concat([data, group.shift(1).add_suffix("_1"), group.shift(2).add_suffix("_2")], axis=1)


def _form_project(rows, book):
    today = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    source = ability._asof(rows, book, ["horse_id"], today)
    suffix = ("", "_1", "_2")
    masks = []
    for field in suffix:
        age = (today - source["past_day" + field]).dt.days
        c.require(age.dropna().ge(ability.LAG).all(), "DIRT_BATCH100_HISTORY_LOOKAHEAD")
        masks.append(age.le(ability.LAG + 450))

    def known(name):
        return pd.concat(
            [source[name + s].where(mask) for s, mask in zip(suffix, masks, strict=True)], axis=1
        )

    surface = known("surface")
    prev, second, third = [surface.iloc[:, i] for i in range(3)]
    first_change = prev.ne(second).astype(float).where(prev.isin([1, 2]) & second.isin([1, 2]))
    second_change = second.ne(third).astype(float).where(second.isin([1, 2]) & third.isin([1, 2]))
    age_of_dirt = (source.past_day - source.dirt_day).dt.days
    values = {
        "early_width": known("early").std(axis=1),
        "late_width": known("late").std(axis=1),
        "flow_width": known("flow").std(axis=1),
        "sustained_rate": known("sustained").mean(axis=1),
        "middle_movement": known("middle").mean(axis=1),
        "turn_movement": known("turn").mean(axis=1),
        "switch_rate": pd.concat([first_change, second_change], axis=1).mean(axis=1),
        "dirt_history_gap": np.log1p(age_of_dirt.where(masks[0] & age_of_dirt.ge(0))),
        "phase_recovery": known("recovery").mean(axis=1),
        "imbalance_floor": known("slowest").max(axis=1),
    }
    return rows[KEYS].assign(**{f"d100_{name}": values for name, values in values.items()})


def _register(store):
    with TemporaryDirectory(prefix="batch100-dirt-") as scratch:
        reference, registered = replay.prior._register(ArtifactStore(Path(scratch)))
    windows, context, *_ = registered
    contract, pins = context[4], context[-1]
    c.require(len(HYPOTHESES) == 34 and len(set(FEATURES)) == len(FEATURES)
              and set(FEATURES).isdisjoint(contract["numeric"] + contract["categorical"]),
              "DIRT_BATCH100_DISTINCT_NEW_PREDICTORS")
    for path in (__file__, engine.__file__, replay.__file__):
        pins[str(Path(path).resolve())] = c.file_sha(path)
    campaign = c.sealed(c.read(OUT.parent / "registration.json"), "campaign_sha")
    plan = c.seal({
        "campaign_sha": campaign["campaign_sha"],
        "reference": reference["unchanged_v24_release"],
        "archive_reference": reference["exact_v24_paired_reference"],
        "score_scope": reference["fixed_period_inclusive_exclusive"],
        "chronological_windows": windows["chronological_windows"],
        "ordered_arms": list(HYPOTHESES), "hypotheses": HYPOTHESES,
        "same_day_jra_odds_in_predictors": False,
        "fixed_experts_and_correction": [reference[k] for k in
            ("unchanged_direction_expert", "unchanged_exposure_expert", "fixed_correction_coefficients")],
        "distinct_confirmation": "Select with the already used latest 1,517-race archive only. A candidate positive on all three heads at both stages qualifies for fixed testing on an earlier complete annual cohort (2021 dated v24 reconstruction if available) and authentic source parity. The older cohort may have screened other hypotheses.",
        "decision": engine.ASSESSMENT,
        "source_pins": dict(pins),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, registered


def _inputs(store, plan, registered):
    _, ctx, *_ = registered
    before, eligible, schedule, foundation, _, _, pins = ctx
    base, through, dated, target, inherited = latest._inputs(before, eligible, schedule, foundation, pins)
    cols = [*KEYS, *CARD_COLUMNS]
    fields = pd.concat([dated.loc[dated.track_code.eq(2), cols], target[cols]], ignore_index=True)
    c.require(fields.groupby(KEYS, sort=False)[list(CARD_COLUMNS)].nunique(dropna=False).le(1).all().all(),
              "DIRT_BATCH100_FIXED_SOURCE_FIELDS")
    combined = flat._order(fields.drop_duplicates(KEYS))
    folder = flat.refinement.RELEASE
    release = flat.production._doc(folder / "manifest.json", "release_sha", pins)
    path = flat._checked_file(folder / "form.parquet", release["files"]["form.parquet"], pins)
    cap = (date.fromisoformat(target.race_date.max()) - timedelta(days=ability.LAG)).isoformat()
    formal = pd.read_parquet(path, columns=[*KEYS, "track_code", "finish_order", "first_3f", "last_3f",
                                           "corner_1", "corner_2", "corner_4"], filters=[("race_date", "<=", cap)])
    c.require(not formal.duplicated(["race_date", "horse_id"]).any() and formal.race_date.le(cap).all(),
              "DIRT_BATCH100_SIGNED_FORM_KEYS")
    book = _form_book(formal)
    form = _form_project(combined, book)
    card = _card(combined)
    card_fields = [field for field in card if field not in KEYS]
    added = flat._join(form, card, card_fields)
    first_day = target.race_date.min()
    check = target.loc[target.race_date.eq(first_day)]
    probe = check.assign(**peer.parent.ODDS_PROBES, win=False, top2=False, place=False, finish_order=1000)
    pd.testing.assert_frame_equal(_card(check), _card(probe), check_exact=True)
    pd.testing.assert_frame_equal(flat._order(_card(check)), flat._order(_card(check.iloc[::-1])), check_exact=False, atol=1e-15)
    pd.testing.assert_frame_equal(_form_project(check, book), _form_project(
        probe, book.loc[book.effective_on.le(pd.Timestamp(first_day))]
    ), check_exact=True)
    learning = flat._order(dated.merge(added, on=KEYS, validate="one_to_one", how="left"))
    hold = flat._join(target, added, FEATURES)
    support = {name: hold[list(h["features"])].notna().any(axis=1) for name, h in HYPOTHESES.items()}
    c.require(all(mask.any() for mask in support.values()), "DIRT_BATCH100_EMPTY_HYPOTHESIS_SUPPORT")
    proof = c.seal({
        "registration_sha": plan["registration_sha"], "signed_form_release": release["release_sha"],
        "form_date_cap": cap, "raw_form_rows": len(formal), "source_pins": dict(pins),
        "whole_fields_with_support": {name: sorted(hold.loc[mask, "race_id"].unique()) for name, mask in support.items()},
        "known_held_runners": {name: int(hold[name].count()) for name in FEATURES},
        "exact_expert_gate": inherited["target_gate"],
        "future_rows_label_and_odds_mutations_pass": True,
    }, "projection_sha")
    store.write_json("source-projection.json", proof)
    return base, through, learning, hold, proof


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    plan, registered = _register(store)
    if register_only:
        return store.root / "registration.json"
    inputs = _inputs(store, plan, registered)
    arms = {}
    with patch.object(engine, "HYPOTHESES", HYPOTHESES):
        for number, arm in enumerate(plan["ordered_arms"], 1):
            existing = store.root / arm / "report.json"
            if existing.exists():
                result = c.sealed(c.read(existing), "report_sha")
                c.require(result["registration_sha"] == plan["registration_sha"] and result["projection_sha"] ==
                          inputs[-1]["projection_sha"] and result["actual_new_fits"] == 6,
                          "DIRT_BATCH100_BAD_RESUME")
            else:
                result = engine._round(store, plan, registered, arm, inputs)
            arms[arm] = result
            print(f"dirt {number}/34 sealed: {arm}, screen pass={result['all_three_improve_before_and_after']}", flush=True)
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": inputs[-1]["projection_sha"],
        "rounds": {arm: item["report_sha"] for arm, item in arms.items()}, "rounds_complete": len(arms),
        "actual_new_fits": sum(item["actual_new_fits"] for item in arms.values()),
        "screen_pass": [arm for arm, item in arms.items() if item["all_three_improve_before_and_after"]],
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--register-only", action="store_true")
    args = cli.parse_args()
    print(run(args.output, args.register_only), flush=True)
