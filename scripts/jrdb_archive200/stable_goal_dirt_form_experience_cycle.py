"""Run fixed v24 experiments on recent form and today's field composition."""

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

from . import stable_goal_annual_dirt_v24_trip_inputs as replay


c, flat, v24, peer = replay.c, replay.flat, replay.v24, replay.peer
latest, fitting, ability = replay.latest, replay.fitting, replay.past.ability
KEYS, LABELS, HEADS, CONTROL = replay.KEYS, replay.LABELS, replay.HEADS, replay.CONTROL
SWINGS = ("dirt_clock_upper_gap_5", "dirt_clock_lower_gap_5")
EXPERIENCE = ("dirt_starts_gap_to_rival_median", "dirt_share_of_more_experienced_rivals")
IDM_GAPS = ("dirt_idm_gap_to_second_rival", "dirt_idm_gap_to_third_rival")
FEATURES = (*SWINGS, *EXPERIENCE, *IDM_GAPS)
HYPOTHESES = {
    "past_clock_variability": {
        "features": SWINGS,
        "hypothesis": "The same mean past clock can hide different ceilings or downside, affecting probability of first and paid placing differently.",
        "formula": "The 75th minus the 50th percentile and the 50th minus the 25th percentile of the field-relative seconds per kilometer behind the winner. Use the most recent five dirt starts, require three valid observations, and only count dates in the 450-day interval ending D-7.",
    },
    "opponent_dirt_experience": {
        "features": EXPERIENCE,
        "hypothesis": "The meaning of having few dirt starts depends on whether today's opponents are equally inexperienced.",
        "formula": "Own log(1 + past dirt starts) minus the median across known rivals, and fraction of known rivals with strictly more starts. Exclude the focal horse from both. Require a known focal history and at least two known rivals.",
    },
    "idm_at_placing_cutoffs": {
        "features": IDM_GAPS,
        "hypothesis": "A gap to the strongest horse can obscure whether realistic placing rivals have similar pre-race ability.",
        "formula": "Own pre-race JRDB IDM minus the second and third highest other known IDM values. Exclude the focal horse and preserve ties. Require three known rival IDM values.",
    },
}
OUT = replay.OUT.with_name("stable-goal-dirt-form-experience-cycle-20261205-v1")
ASSESSMENT = "The latest year served as a screen for different hypotheses. Each candidate is scored on the exact same complete fields as v24. Require all three point losses lower both before and after correction to qualify for independent confirmation."


def _clock_ledger(pins, cap):
    directory = flat.refinement.RELEASE
    release = flat.production._doc(directory / "manifest.json", "release_sha", pins)
    path = flat._checked_file(directory / "form.parquet", release["files"]["form.parquet"], pins)
    historic = pd.read_parquet(path, columns=[*KEYS, "track_code", "distance", "finish_order", "finish_time"],
                              filters=[("race_date", "<=", cap), ("track_code", "=", 2)])
    c.require(not historic.duplicated(["race_date", "horse_id"]).any()
              and historic.race_date.le(cap).all(), "DIRT_FORM_CYCLE_SIGNED_CHRONOLOGY")
    historic = flat._order(historic)
    clock = historic.finish_time.where(historic.finish_order.notna() & historic.finish_time.gt(0))
    historic["gap"] = (clock - clock.groupby(historic.race_id).transform("min")) / (
        historic.distance.where(historic.distance.gt(0)) / 1000
    )
    historic["past_day"] = pd.to_datetime(historic.race_date).astype("datetime64[us]")
    historic["effective_on"] = historic.past_day + pd.Timedelta(days=ability.LAG)
    group = historic.groupby("horse_id", sort=False)[["past_day", "gap"]]
    ledger = pd.concat([
        historic[["horse_id", "effective_on", "past_day", "gap"]],
        *(group.shift(lag).add_suffix(f"_{lag}") for lag in range(1, 5)),
    ], axis=1)
    return ledger, {"signed_form_release": release["release_sha"], "last_eligible_day": cap,
                    "form_rows": len(historic), "valid_clock_rows": int(historic.gap.notna().sum())}


def _swings(rows, ledger):
    days = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    ahead = ability._asof(rows, ledger, ["horse_id"], days)
    observations = []
    for suffix in ("", "_1", "_2", "_3", "_4"):
        age = (days - ahead["past_day" + suffix]).dt.days
        c.require(age.dropna().ge(ability.LAG).all(), "DIRT_FORM_CYCLE_D_MINUS_SEVEN")
        observations.append(ahead["gap" + suffix].where(age.le(ability.LAG + 450)).to_numpy(float))
    values = np.column_stack(observations)
    known = np.isfinite(values).sum(axis=1) >= 3
    lower = np.full(len(rows), np.nan)
    upper = lower.copy()
    quartiles = np.nanquantile(values[known], [0.25, 0.5, 0.75], axis=1)
    lower[known], upper[known] = np.diff(quartiles, axis=0)
    return rows[KEYS].assign(**dict(zip(SWINGS, (upper, lower), strict=True)))


def _experience(rows):
    gaps, shares = np.full((2, len(rows)), np.nan)
    for indexes in rows.groupby(KEYS[:2], sort=False).indices.values():
        starts = rows.form_surface_starts.iloc[indexes].to_numpy(float)
        eligible = np.isfinite(starts)
        if eligible.sum() < 3:
            continue
        recorded = starts[eligible]
        scope = indexes[eligible]
        peers = np.broadcast_to(recorded, (len(recorded), len(recorded)))[
            ~np.eye(len(recorded), dtype=bool)
        ].reshape(len(recorded), len(recorded) - 1)
        gaps[scope] = np.log1p(recorded) - np.median(np.log1p(peers), axis=1)
        shares[scope] = (peers > recorded[:, None]).mean(axis=1)
    return rows[KEYS].assign(**dict(zip(EXPERIENCE, (gaps, shares), strict=True)))


def _idm_gaps(rows):
    second, third = np.full((2, len(rows)), np.nan)
    for indexes in rows.groupby(KEYS[:2], sort=False).indices.values():
        idm = rows.idm.iloc[indexes].to_numpy(float)
        finite = np.flatnonzero(np.isfinite(idm))
        if len(finite) < 4:
            continue
        order = finite[np.argsort(-idm[finite], kind="stable")]
        rival2 = np.where(np.arange(len(order)) < 2, idm[order[2]], idm[order[1]])
        rival3 = np.where(np.arange(len(order)) < 3, idm[order[3]], idm[order[2]])
        second[indexes[order]], third[indexes[order]] = idm[order] - rival2, idm[order] - rival3
    return rows[KEYS].assign(**dict(zip(IDM_GAPS, (second, third), strict=True)))


def _inputs(store, plan, context):
    before, eligible, schedule, foundation, _, _, pins = context
    base, through, learn, target, inherited = latest._inputs(before, eligible, schedule, foundation, pins)
    columns = [*KEYS, "form_surface_starts", "idm"]
    training_dirt = learn.loc[learn.track_code.eq(2), columns]
    combined = pd.concat([training_dirt, target[columns]], ignore_index=True)
    c.require(combined.groupby(KEYS)[columns[len(KEYS):]].nunique(dropna=False).le(1).all().all(),
              "DIRT_FORM_CYCLE_MATCHING_SIGNED_HISTORY")
    combined = flat._order(combined.drop_duplicates(KEYS))
    cap = (date.fromisoformat(target.race_date.max()) - timedelta(days=ability.LAG)).isoformat()
    clock, source = _clock_ledger(pins, cap)
    joined = flat._join(_swings(combined, clock), _experience(combined), EXPERIENCE)
    joined = flat._join(joined, _idm_gaps(combined), IDM_GAPS)
    first = target.race_date.min()
    probe = target.loc[target.race_date.eq(first)]
    pd.testing.assert_frame_equal(
        _swings(probe, clock), _swings(probe, clock.loc[clock.effective_on.le(pd.Timestamp(first))]),
        check_exact=True,
    )
    poison = probe.assign(**peer.parent.ODDS_PROBES, win=False, top2=False, top3=False, place=False, finish_order=1000)
    for project in (_experience, _idm_gaps):
        pd.testing.assert_frame_equal(project(probe), project(poison), check_exact=True)
        pd.testing.assert_frame_equal(
            flat._order(project(probe)), flat._order(project(probe.iloc[::-1])), check_exact=True
        )
    learning = flat._order(learn.merge(joined, on=KEYS, how="left", validate="one_to_one"))
    held = flat._join(target, joined, FEATURES)
    receipt = c.seal({
        "registration_sha": plan["registration_sha"], "clock_source": source,
        "experience_source": "Already dated exact v24 form_surface_starts from signed JRDB runs",
        "idm_source": "Existing pre-race JRDB card IDM in the signed v24 native projection",
        "prior_count_and_clock_period_guards": True,
        "whole_fields_with_support": {
            arm: sorted(held.loc[held[list(hyp["features"])].notna().all(axis=1), "race_id"].unique())
            for arm, hyp in HYPOTHESES.items()
        },
        "known_held_runners": {name: int(held[name].count()) for name in FEATURES},
        "source_pins": dict(pins), "unchanged_gate": inherited["target_gate"],
    }, "projection_sha")
    store.write_json("source-projection.json", receipt)
    return base, through, learning, held, receipt


def _register(store):
    with TemporaryDirectory(prefix="v24-form-cycle-") as scratch:
        reference, registered = replay.prior._register(ArtifactStore(Path(scratch)))
    old, context, *_ = registered
    contract, pins = context[4], context[-1]
    c.require(set(FEATURES).isdisjoint(contract["numeric"] + contract["categorical"]),
              "DIRT_FORM_CYCLE_ONLY_APPEND_NEW_FIELDS")
    plan = c.seal({
        "code_sha": c.file_sha(__file__), "exact_comparator": reference["exact_v24_paired_reference"],
        "live_control": reference["unchanged_v24_release"], "official_roster": reference["official_roster_sha"],
        "interval": reference["fixed_period_inclusive_exclusive"],
        "half_year_fits": old["chronological_windows"], "ordered_hypotheses": list(HYPOTHESES),
        "hypotheses": HYPOTHESES, "decision": ASSESSMENT, "fixed_graph": reference["fixed_correction_coefficients"],
        "same_day_jra_win_and_place_predictors": False,
        "scope": "Dirt v24 only in this batch. Three independent first-pass rounds; exact current specialist route stays fixed.",
        "source_pins": dict(pins),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, registered


def _round(store, plan, registered, arm, inputs):
    old, context, _, witness, active, turn, exposure = registered
    _, eligible, schedule, _, contract, baseline, pins = context
    base, through, learning, held, source = inputs
    new = HYPOTHESES[arm]["features"]
    joined = [*peer.FEATURES, *v24.retained.v20.NEW, *v24.retained.paired.july.AGE, *new]
    spec = {**contract, "numeric": [*contract["numeric"], *new]}
    reference = witness["raw"].rename(columns={
        f"{v24.exposure.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS
    })
    reference_cols = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    batches, receipts = [], {}
    for period in old["chronological_windows"]:
        stamp = period["anchor"]
        prior, paths = baseline[stamp]
        train, tune = (
            flat._join(split, learning, joined)
            for split in v24.retained.train._split(base, "flat", period, schedule, through)
        )
        c.require(len(train) == prior["train_rows"] and len(tune) == prior["calibration_rows"]
                  and train.race_date.max() == prior["train_last"] and tune.race_date.max() == prior["calibration_last"],
                  "DIRT_FORM_CYCLE_EXACT_TRAINING_AND_CALIBRATION_SAMPLE")
        model = peer._fit_components(train, tune, spec, date.fromisoformat(stamp), pins)
        current = latest._models(paths)
        specialists = [latest._models(group[stamp]) for group in (turn, exposure)]
        gains = {}
        for role, (tree, metadata) in model.items():
            old_tree, old_specs = current[role]
            c.require(
                tree.current_iteration() == old_tree.current_iteration()
                and metadata["numeric"] == [*old_specs["numeric"], *new]
                and all(metadata[k] == old_specs[k] for k in ("categorical", "cat_maps", "reference_offset")),
                "DIRT_FORM_CYCLE_EXACT_OLD_FIT_RECIPE",
            )
            gain = dict(zip(tree.feature_name(), tree.feature_importance("gain"), strict=True))
            gains[role] = {name: float(gain[name]) for name in new}
        field = fitting._rows_for_fold(held, period)
        pd.testing.assert_frame_equal(
            field.loc[v24.gate.applies(field), KEYS].reset_index(drop=True),
            fitting._rows_for_fold(active, period)[KEYS], check_dtype=False, check_exact=True,
        )
        both = {CONTROL: current, arm: model}
        scores = replay._score(field, both, specialists)
        pd.testing.assert_frame_equal(
            scores, replay._score(field.assign(**peer.parent.ODDS_PROBES), both, specialists), check_exact=True
        )
        pd.testing.assert_frame_equal(
            scores[reference_cols], fitting._rows_for_fold(reference, period)[reference_cols],
            check_dtype=False, check_exact=True,
        )
        saved = v24.retained.parent._weights_files(
            store, stamp, arm, {role: ([tree], metadata) for role, (tree, metadata) in model.items()}
        )
        proof = c.seal({
            "registration_sha": plan["registration_sha"], "arm": arm, "period": period,
            "original_fit": prior["fit_sha"], "train_rows": len(train), "calibration_rows": len(tune),
            "actual_new_fits": len(model), "models": saved, "split_gains": gains,
            "exact_raw_control_and_quote_invariant": True,
        }, "fit_sha")
        store.write_json(f"fits/{stamp}/{arm}/receipt.json", proof)
        batches.append(scores)
        receipts[stamp] = proof["fit_sha"]
        print(f"{arm} {stamp}: refitted both component models", flush=True)
    raw = flat._order(pd.concat(batches, ignore_index=True))
    with patch.multiple(v24.retained.paired, CONTROL=CONTROL, ARMS=(CONTROL, arm)):
        corrected = v24.retained.paired._correct(raw, pins)
    np.testing.assert_array_equal(
        corrected[[f"{CONTROL}_{head}" for head in HEADS]],
        witness["corrected"][[f"{v24.exposure.CANDIDATE}_{head}" for head in HEADS]],
    )
    results, files = {}, {}
    for stage, frame in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(frame[KEYS], eligible, check_dtype=False, check_exact=True)
        keep = frame.race_id.isin(source["whole_fields_with_support"][arm])
        results[stage] = {
            "all_races": fitting.measure(frame, reference=CONTROL, arms=(CONTROL, arm)),
            "supported": fitting.measure(frame.loc[keep], reference=CONTROL, arms=(CONTROL, arm)),
            "by_vintage": {
                period["anchor"]: fitting.measure(fitting._rows_for_fold(frame, period), reference=CONTROL, arms=(CONTROL, arm))
                for period in old["chronological_windows"]
            },
        }
        path = store.write_parquet(f"{arm}/{stage}.parquet", frame)
        files[stage] = c.file_sha(path)
    passed = all(max(part["all_races"]["arms"][arm]["delta"].values()) < 0 for part in results.values())
    result = c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": source["projection_sha"],
        "arm": arm, "actual_new_fits": 2 * len(receipts), "receipts": receipts, "files": files,
        "scores": results, "all_three_improve_before_and_after": passed,
        "raw_and_corrected_reference_exact": True, "same_day_jra_odds_mutation_exact_all_stages": True,
        "production_changed": False,
    }, "report_sha")
    store.write_json(f"{arm}/report.json", result)
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    plan, registered = _register(store)
    inputs = _inputs(store, plan, registered[1])
    rounds = {}
    for arm in plan["ordered_hypotheses"]:
        rounds[arm] = _round(store, plan, registered, arm, inputs)
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"],
        "rounds": {arm: item["report_sha"] for arm, item in rounds.items()},
        "actual_new_fits": sum(item["actual_new_fits"] for item in rounds.values()),
        "qualifying_for_confirmation": [arm for arm, item in rounds.items() if item["all_three_improve_before_and_after"]],
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output), flush=True)
