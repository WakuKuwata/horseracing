"""Three frozen dirt hypotheses for the five-round model research campaign."""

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

from . import stable_goal_dirt_form_experience_cycle as engine


c, flat, ability, latest = engine.c, engine.flat, engine.ability, engine.latest
replay, peer = engine.replay, engine.peer
KEYS = engine.KEYS
CLOCK = ("dirt_session_clock_relative_last", "dirt_session_clock_relative_mean3")
POSITION = ("dirt_late_places_gained_share_mean3", "dirt_late_places_lost_share_mean3")
REST = ("dirt_log_rest_gap_to_rivals", "dirt_recent_rival_share_21d")
FEATURES = (*CLOCK, *POSITION, *REST)
HYPOTHESES = {
    "cross_race_session_clock": {
        "features": CLOCK,
        "hypothesis": "The gap to the winner hides whether the race was fast relative to other races on the same course and date.",
        "transform": "A horse's seconds/km minus the median winning clock per km in the other same-day, same-venue, same-distance dirt races. Require at least two other valid race clocks. Add the value at the latest eligible dirt start and mean over up to three chronological dirt starts within 450 days of D-7.",
    },
    "overtaking_with_headroom": {
        "features": POSITION,
        "hypothesis": "The same late place gain means something different from second than from the back of a large field. Losing available positions supplies a separate signal.",
        "transform": "For each past dirt start, places gained divided by the positions ahead at the fourth corner, or places lost divided by the positions behind. A classified run without gain (loss) contributes zero to that numerator. Average valid quantities over three chronological dirt starts within 450 days of D-7.",
    },
    "rest_relative_to_today": {
        "features": REST,
        "hypothesis": "The meaning of a layoff can depend on whether this field mostly contains race-fit rivals.",
        "transform": "Log of own days since last run minus median log of known rivals' rest; count share of known rivals racing within 21 days. Exclude the focal horse. Missing without valid own rest and at least two known rivals.",
    },
}
OUT = engine.OUT.with_name("stable-goal-prompt-five-rounds-20261205-v1") / "dirt"


def _session_and_position(history):
    form = flat._order(history)
    clock = form.finish_time.where(form.finish_order.notna() & form.finish_time.gt(0))
    form["clock_km"] = clock / (form.distance.where(form.distance.gt(0)) / 1000)
    form["venue"] = form.race_id.str[4:6]
    anchors = (
        form.loc[form.finish_order.eq(1) & form.clock_km.notna()]
        .groupby(["race_date", "venue", "distance", "race_id"], as_index=False)
        .clock_km.min()
    )
    others = {}
    for _, races in anchors.groupby(["race_date", "venue", "distance"], sort=False):
        values = races.clock_km.to_numpy(float)
        if len(values) >= 3:
            for i, race in enumerate(races.race_id):
                others[race] = float(np.median(np.delete(values, i)))
    form["session_relative"] = form.clock_km - form.race_id.map(others)
    field_size = form.groupby("race_id").horse_id.transform("size")
    corner = form.corner_4
    finish = form.finish_order
    good = corner.between(1, field_size) & finish.between(1, field_size) & field_size.gt(1)
    moved = (corner - finish).where(good)
    form["gained"] = (moved.clip(lower=0) / (corner - 1).clip(lower=1)).where(good)
    form["lost"] = ((-moved).clip(lower=0) / (field_size - corner).clip(lower=1)).where(good)
    return form[["race_date", "horse_id", "session_relative", "gained", "lost"]]


def _ledger(form):
    form = form.copy()
    form["past_day"] = pd.to_datetime(form.race_date).astype("datetime64[us]")
    form["effective_on"] = form.past_day + pd.Timedelta(days=ability.LAG)
    names = ["past_day", "session_relative", "gained", "lost"]
    grouped = form.groupby("horse_id", sort=False)[names]
    return pd.concat(
        [form[["horse_id", "effective_on", *names]],
         *(grouped.shift(lag).add_suffix(f"_{lag}") for lag in (1, 2))],
        axis=1,
    )


def _history_features(rows, ledger):
    days = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    facts = ability._asof(rows, ledger, ["horse_id"], days)
    suffixes = ("", "_1", "_2")
    masks = []
    for suffix in suffixes:
        age = (days - facts["past_day" + suffix]).dt.days
        c.require(age.dropna().ge(ability.LAG).all(), "DIRT_SESSION_NO_RACE_WITHIN_D_MINUS_SEVEN")
        masks.append(age.le(ability.LAG + 450))
    histories = {}
    for name in ("session_relative", "gained", "lost"):
        histories[name] = pd.concat(
            [facts[name + suffix].where(mask) for suffix, mask in zip(suffixes, masks, strict=True)], axis=1
        )
    return rows[KEYS].assign(**{
        CLOCK[0]: histories["session_relative"].iloc[:, 0],
        CLOCK[1]: histories["session_relative"].mean(axis=1),
        POSITION[0]: histories["gained"].mean(axis=1),
        POSITION[1]: histories["lost"].mean(axis=1),
    })


def _rest_features(rows):
    gaps, shares = np.full((2, len(rows)), np.nan)
    for indexes in rows.groupby(KEYS[:2], sort=False).indices.values():
        days = rows.previous_days_ago.iloc[indexes].to_numpy(float)
        good = np.isfinite(days) & (days > 0)
        if good.sum() < 3:
            continue
        valid = days[good]
        keep = indexes[good]
        others = np.broadcast_to(valid, (len(valid), len(valid)))[
            ~np.eye(len(valid), dtype=bool)
        ].reshape(len(valid), len(valid) - 1)
        gaps[keep] = np.log1p(valid) - np.median(np.log1p(others), axis=1)
        shares[keep] = (others <= 21).mean(axis=1)
    return rows[KEYS].assign(**dict(zip(REST, (gaps, shares), strict=True)))


def _register(store):
    with TemporaryDirectory(prefix="dirt-clock-position-rest-") as scratch:
        reference, registered = replay.prior._register(ArtifactStore(Path(scratch)))
    old, context, *_ = registered
    contract, pins = context[4], context[-1]
    c.require(set(FEATURES).isdisjoint(contract["numeric"] + contract["categorical"]),
              "DIRT_FIVE_ROUNDS_FEATURES_ABSENT_FROM_INCUMBENT")
    for path in (__file__, engine.__file__, replay.__file__):
        pins[str(Path(path).resolve())] = c.file_sha(path)
    plan = c.seal({
        "reference": reference["unchanged_v24_release"],
        "archive_reference": reference["exact_v24_paired_reference"],
        "fixed_predeclared_official_roster": reference["official_roster_sha"],
        "score_scope": reference["fixed_period_inclusive_exclusive"],
        "chronological_windows": old["chronological_windows"],
        "ordered_arms": list(HYPOTHESES), "hypotheses": HYPOTHESES,
        "fixed_experts_and_correction": [reference[k] for k in
            ("unchanged_direction_expert", "unchanged_exposure_expert", "fixed_correction_coefficients")],
        "source_pins": dict(pins), "same_day_jra_market_predictors": False,
        "decision": engine.ASSESSMENT,
        "reuse_and_limits": "This whole year was used for research on other candidates. All new arms are fixed together before any result is consumed, and form sources are historical D-7 reconstructions rather than archived point-in-time editions. Candidate results can screen, while deployment requires a new selection-independent chronology.",
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, registered


def _inputs(store, plan, registered):
    _, ctx, *_ = registered
    before, eligible, schedule, foundation, _, _, pins = ctx
    base, through, dated, target, inherited = latest._inputs(before, eligible, schedule, foundation, pins)
    cols = [*KEYS, "previous_days_ago"]
    combined = pd.concat([dated.loc[dated.track_code.eq(2), cols], target[cols]], ignore_index=True)
    c.require(combined.groupby(KEYS).previous_days_ago.nunique(dropna=False).le(1).all(),
              "DIRT_FIVE_ROUNDS_FIXED_REST_INPUT")
    combined = flat._order(combined.drop_duplicates(KEYS))
    folder = flat.refinement.RELEASE
    release = flat.production._doc(folder / "manifest.json", "release_sha", pins)
    path = flat._checked_file(folder / "form.parquet", release["files"]["form.parquet"], pins)
    cap = (date.fromisoformat(target.race_date.max()) - timedelta(days=ability.LAG)).isoformat()
    formal = pd.read_parquet(path, columns=[*KEYS, "distance", "finish_order", "finish_time", "corner_4"],
                             filters=[("race_date", "<=", cap), ("track_code", "=", 2)])
    c.require(formal.race_date.le(cap).all() and not formal.duplicated(["race_date", "horse_id"]).any(),
              "DIRT_FIVE_ROUNDS_FORM_IDENTITY")
    ledger = _ledger(_session_and_position(formal))
    available = flat._join(_history_features(combined, ledger), _rest_features(combined), REST)
    first = target.race_date.min()
    probe = target.loc[target.race_date.eq(first)]
    pd.testing.assert_frame_equal(
        _history_features(probe, ledger),
        _history_features(probe.assign(**peer.parent.ODDS_PROBES), ledger.loc[ledger.effective_on.le(pd.Timestamp(first))]),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(_rest_features(probe), _rest_features(probe.assign(**peer.parent.ODDS_PROBES)), check_exact=True)
    pd.testing.assert_frame_equal(flat._order(_rest_features(probe)), flat._order(_rest_features(probe.iloc[::-1])), check_exact=True)
    learning = flat._order(dated.merge(available, on=KEYS, validate="one_to_one", how="left"))
    hold = flat._join(target, available, FEATURES)
    c.require(learning.loc[learning.track_code.ne(2), list(FEATURES)].isna().all().all(),
              "DIRT_FIVE_ROUNDS_TURF_UNCHANGED")
    masks = {name: hold[list(h["features"])].notna().any(axis=1) for name, h in HYPOTHESES.items()}
    c.require(all(mask.any() for mask in masks.values()), "DIRT_FIVE_ROUNDS_NONEMPTY_SUPPORT")
    projection = c.seal({
        "registration_sha": plan["registration_sha"], "dated_form_release": release["release_sha"],
        "asof_maximum_form_date": cap, "signed_dirt_rows": len(formal), "signed_inputs": dict(pins),
        "whole_fields_with_support": {name: sorted(hold.loc[mask, "race_id"].unique()) for name, mask in masks.items()},
        "known_held_runners": {name: int(hold[name].count()) for name in FEATURES},
        "exact_expert_gate": inherited["target_gate"],
        "quotes_and_future_rows_independent": True,
    }, "projection_sha")
    store.write_json("source-projection.json", projection)
    return base, through, learning, hold, projection


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, registered = _register(store)
    if register_only:
        return store.root / "registration.json"
    inputs = _inputs(store, plan, registered)
    arms = {}
    # The common harness takes its frozen feature set from this research configuration.
    with patch.object(engine, "HYPOTHESES", HYPOTHESES):
        for arm in plan["ordered_arms"]:
            arms[arm] = engine._round(store, plan, registered, arm, inputs)
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": inputs[-1]["projection_sha"],
        "rounds": {arm: item["report_sha"] for arm, item in arms.items()},
        "actual_new_fits": sum(item["actual_new_fits"] for item in arms.values()),
        "screen_pass": [arm for arm, item in arms.items() if item["all_three_improve_before_and_after"]],
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--register-only", action="store_true")
    args = cli.parse_args()
    print(run(args.output, register_only=args.register_only), flush=True)
