"""Test a formal SED distance-transition feature under the unchanged dirt v23 gate."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_omit_turn_2022 as baseline


latest, frozen, c, flat = baseline.latest, baseline.frozen, baseline.c, baseline.flat
peer, fitting, graph = baseline.peer, baseline.fitting, baseline.graph
KEYS, LABELS, HEADS = baseline.KEYS, baseline.LABELS, baseline.HEADS
CONTROL = baseline.V23
CHALLENGER = "v23_core_plus_own_sed_distance_transition"
ARMS = (CONTROL, CHALLENGER)
OUT = baseline.OUT.with_name(
    "stable-goal-annual-dirt-v23-distance-transition-2022-20261205-v1"
)
WITNESS_SHA = "943588770c4586f4595be8358ace032dc4b3ea6341584f1b6361a1e405e0b3db"
FIELD = "dirt_signed_prior_formal_sed_distance_response"
LAG, WINDOW, MIN_CHANGE, SCALE = 7, 730, 200, 400
GAP_MIN, GAP_MAX, PRIOR = 7, 180, 4


def _form(first, last, pins):
    file = flat.refinement.RELEASE / "form.parquet"
    signed = flat.production._doc(file.with_name("manifest.json"), "release_sha", pins)
    authority = flat._checked_file(file, signed["files"][file.name], pins)
    return pd.read_parquet(
        authority,
        columns=[
            *KEYS,
            "track_code",
            "distance",
            "finish_order",
            "finish_time",
            "abnormal_code",
        ],
        filters=[
            ("race_date", ">=", first.isoformat()),
            ("race_date", "<=", last.isoformat()),
            ("track_code", "=", 2),
        ],
    )


def _history(form):
    c.require(
        not form.duplicated(["horse_id", "race_date"]).any(),
        "DIRT_DISTANCE_TRANSITION_SINGLE_FORMAL_START_PER_HORSE_DAY",
    )
    rate = form.finish_time / (form.distance / 1000)
    valid = (
        form.finish_order.gt(0)
        & ~form.abnormal_code.isin(range(1, 7))
        & rate.between(44, 96)
    )
    rate = rate.where(valid)
    field = rate.groupby(form.race_id, sort=False)
    clock = (field.transform("median") - rate).where(field.transform("count").ge(3))
    data = (
        form[[*KEYS, "distance"]]
        .assign(clock=clock, day=frozen.turn._days(form.race_date))
        .sort_values(["horse_id", "day"])
        .reset_index(drop=True)
    )
    before = data.groupby("horse_id", sort=False, observed=True)[
        ["day", "distance", "clock"]
    ].shift(1)
    gap, shift, delta = (
        data.day - before.day,
        data.distance - before.distance,
        data.clock - before.clock,
    )
    accepted = (
        gap.between(GAP_MIN, GAP_MAX) & shift.abs().ge(MIN_CHANGE) & delta.notna()
    )
    return data.assign(
        transition=np.sign(shift).where(accepted, 0).astype(int), clock_delta=delta
    )


def project(rows, history, *, diagnosis=False):
    dirt = rows.loc[rows.track_code.eq(2), [*KEYS, "distance"]].reset_index(drop=True)
    target_day = frozen.turn._days(dirt.race_date)
    d = dirt.distance.to_numpy(float)
    histories = {
        horse: races
        for horse, races in history.groupby("horse_id", sort=False, observed=True)
    }
    latest_distance = np.full(len(dirt), np.nan)
    added, lengthened, shortened = (
        np.zeros(len(dirt)),
        np.zeros(len(dirt), dtype=int),
        np.zeros(len(dirt), dtype=int),
    )
    for horse, positions in dirt.groupby(
        "horse_id", sort=False, observed=True
    ).indices.items():
        past = histories.get(horse)
        if past is None:
            continue
        days = past.day.to_numpy(int)
        distance = past.distance.to_numpy(float)
        transition = past.transition.to_numpy(int)
        performance = past.clock_delta.fillna(0).to_numpy(float)
        end = np.searchsorted(days, target_day[positions] - LAG, side="right")
        has_past = end > 0
        latest_distance[positions[has_past]] = distance[end[has_past] - 1]
        lag = target_day[positions, None] - days[None, :]
        seen = (lag >= LAG) & (lag < LAG + WINDOW)
        rises, falls = seen & (transition == 1), seen & (transition == -1)
        a, b = rises.sum(axis=1), falls.sum(axis=1)
        lengthened[positions], shortened[positions] = a, b
        both = (a > 0) & (b > 0)
        ix = positions[both]
        support = 2 * a[both] * b[both] / (a[both] + b[both])
        response = (rises[both] @ performance) / a[both] - (
            falls[both] @ performance
        ) / b[both]
        shift = d[ix] - latest_distance[ix]
        intensity = 0.5 * np.sign(shift) * np.minimum(np.abs(shift) / SCALE, 1)
        added[ix] = np.where(
            np.abs(shift) >= MIN_CHANGE,
            intensity * response * support / (support + PRIOR),
            0,
        )
    values = {FIELD: added}
    if diagnosis:
        values.update(
            past_increases=lengthened,
            past_decreases=shortened,
            own_latest_distance=latest_distance,
        )
    return flat._order(
        rows.merge(
            dirt[KEYS].assign(**values), on=KEYS, how="left", validate="one_to_one"
        )
    )


def _guard(rows, history):
    proof = {}
    for day in (rows.race_date.min(), rows.race_date.max()):
        cutoff = (date.fromisoformat(day) - timedelta(days=LAG)).isoformat()
        present = flat._order(rows.loc[rows.race_date.eq(day)])
        known = history.loc[history.race_date.le(cutoff)]
        future = history.loc[history.race_date.gt(cutoff)].assign(
            transition=1, clock_delta=917.0, distance=5200
        )
        inverse_odds = present.assign(**frozen.parent.ODDS_PROBES, finish_order=917)
        expected = project(present, known)[[*KEYS, FIELD]]
        actual = project(
            inverse_odds, pd.concat([known, future]).sort_values(["horse_id", "day"])
        )[[*KEYS, FIELD]]
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        if len(future):
            dummy = future.iloc[[0]].assign(
                **{name: present.iloc[0][name] for name in KEYS if name != "race_date"}
            )
            presumed = project(
                inverse_odds,
                pd.concat([known, future, dummy]).sort_values(["horse_id", "day"]),
            )[[*KEYS, FIELD]]
            pd.testing.assert_frame_equal(expected, presumed, check_exact=True)
        proof[day] = {"cutoff": cutoff, "formal_history_rows_corrupted": len(future)}
    return proof


def _evaluation_support(pins):
    read = flat.production._doc
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    path = fitting.OUT / "dirt_archive_full.parquet"
    cards = flat._order(
        pd.read_parquet(
            flat._checked_file(path, source["files"][path.name], pins),
            columns=[*KEYS, "distance", "track_code"],
            filters=[
                ("race_date", ">=", "2024-01-01"),
                ("race_date", "<", "2025-01-01"),
            ],
        )
    )
    form = _form(date(2021, 11, 1), date(2024, 12, 21), pins)
    facts = _history(form)
    rows = project(cards, facts, diagnosis=True)
    seen = rows[FIELD].ne(0)
    shifts = rows.distance - rows.own_latest_distance
    support = {
        "rows": len(rows),
        "races": rows.race_id.nunique(),
        "historical_valid_clock_rows": int(facts.clock.notna().sum()),
        "today_distance_shortened_supported": int((seen & shifts.lt(0)).sum()),
        "today_distance_lengthened_supported": int((seen & shifts.gt(0)).sum()),
        "supported_races": rows.loc[seen, "race_id"].nunique(),
        "supported_runners": int(seen.sum()),
        "column_q25_q50_q75": rows.loc[seen, FIELD]
        .quantile([0.25, 0.5, 0.75])
        .tolist(),
        "outcomes_or_models_scored": False,
    }
    c.require(
        (support["races"], support["supported_runners"], support["supported_races"])
        == (1678, 2389, 960),
        "DIRT_DISTANCE_TRANSITION_REPRODUCE_SOURCE_ONLY_DESIGN_COVERAGE",
    )
    return support


def _witness(original, spec, pins):
    read, table = flat.production._doc, flat.production._table
    fixed = read(baseline.OUT / "report.json", "report_sha", pins)
    c.require(
        fixed["report_sha"] == WITNESS_SHA
        and fixed["registration_sha"] == original["registration_sha"]
        and fixed["signed_v21_witness_bitwise_raw_and_corrected"]
        and fixed["same_day_quote_mutation_bitwise_all"]
        and not fixed["saved_morning_scores_used"],
        "DIRT_DISTANCE_TRANSITION_EXACT_V23_EXISTING_CHECKPOINT",
    )
    records = {}
    for window in original["actual_halfyear_refits"]:
        stamp = window["anchor"]
        fit = read(baseline.OUT / stamp / "fit-receipt.json", "fit_sha", pins)
        c.require(
            fixed["fit_receipts"][stamp] == fit["fit_sha"]
            and fit["period"] == window
            and fit["gated_learning_through"]
            < fit["gated_calibration_through"]
            <= window["results_through"],
            "DIRT_DISTANCE_TRANSITION_TRUE_V23_PAST_SPECIALIST",
        )
        roles = {}
        files = fit["files"][CONTROL]
        for role in frozen.parent.adopted.COMPONENTS:
            scope = {
                Path(name).name: flat._checked_file(baseline.OUT / name, sha, pins)
                for name, sha in files.items()
                if Path(name).parent.name == role
            }
            metadata = c.read(scope["model-inputs.json"])
            c.require(
                metadata["numeric"] == [*spec["numeric"], *frozen.turn.FEATURES]
                and metadata["categorical"] == spec["categorical"],
                "DIRT_DISTANCE_TRANSITION_EXACT_V23_SPECIALIST_AXIS",
            )
            roles[role] = scope["stage-1.txt"], metadata
        records[stamp] = roles
    data = {
        name: table(baseline.OUT / name, fixed["files"][name], pins)
        for name in ("raw.parquet", "corrected.parquet")
    }
    return records, data


def _register(store):
    with TemporaryDirectory(prefix="v23-sed-trip-2022-") as scratch:
        (
            original,
            train,
            hold,
            roles,
            clock,
            venues,
            schedule,
            spec,
            correction,
            pooled,
            _,
            pins,
        ) = baseline._register(ArtifactStore(Path(scratch)))
    for mod in (baseline, frozen, frozen.turn):
        pins[str(Path(mod.__file__).resolve())] = c.file_sha(mod.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    experts, tapes = _witness(original, spec, pins)
    for tape in tapes.values():
        pd.testing.assert_frame_equal(
            tape[[*KEYS, *LABELS]],
            hold[[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
    minimum = date.fromisoformat(train.race_date.min()) - timedelta(
        days=LAG + WINDOW + GAP_MAX
    )
    max_available = date.fromisoformat(hold.race_date.max()) - timedelta(days=LAG)
    history = _history(_form(minimum, max_available, pins))
    feature = project(hold, history)
    coverage = _evaluation_support(pins)
    c.require(
        FIELD not in spec["numeric"] + spec["categorical"]
        and set(frozen.parent.ODDS_PROBES).isdisjoint(
            [*spec["numeric"], *spec["categorical"], FIELD]
        ),
        "DIRT_DISTANCE_TRANSITION_ONE_ADDITIVE_FEATURE_RECEIPT",
    )
    recipe = c.seal(
        {
            "control": CONTROL,
            "candidate": CHALLENGER,
            "only_change": "Add one formal SED own-horse distance transition response to both flat core v21 LightGBM branches, inside v23. Retain exact dated v23 directional specialists, gate inputs, 25% blend, base weights, and stock correction context. The experiment is dirt-only for outputs; the feature is missing on all non-dirt training rows.",
            "feature": FIELD,
            "formal_history": "Race-relative speed is ordinary field median seconds per kilometre minus runner seconds per kilometre. At least 3 ordinary valid clocks at 44–96 sec/km. On consecutive observed dirt starts from formal SED, require 7–180 day gap, two valid clocks and at least 200m signed distance change, then measure the difference in race-relative speeds.",
            "derivation": "Previous 730 days as of D−7; both distance directions required. Contrast mean relative speed changes after lengthening minus shortening. Shrink by harmonic count / (harmonic count+4). Multiply by 0.5×sign(today distance minus latest formally visible dirt trip)×min(|difference|/400,1) only for shifts >=200m. Zero if unsupported.",
            "fixed_2024_source_only": coverage,
            "closest_prior_art": "v9 progression formal same-course/band rolling regular speed, absolute prior distance closeness and clock stability. v7 combined raw past clock with distance suitability; older dirt distance fit used signed extension with raw average early/late speed. v23 compares historical course turning direction at comparable distance. None estimates the same horse's observed change in clock merit for both shorten and lengthen.",
            "confirmation_period": original["adoption_comparison_period"],
            "prior_reuse": "2022 ran previous trials including v23 structural omission; this feature was designed only with 2024 evidence for source/coverage. The 2022 witness is used as a dated provenance control, never to estimate or select this feature.",
            "official_fields": original["frozen_whole_field_keys"],
            "official_counts": original["full_calendar_roster_census"],
            "frozen_nonzero_feature_fields": sorted(
                feature.loc[feature[FIELD].ne(0), "race_id"].unique()
            ),
            "frozen_nonzero_runners": int(feature[FIELD].ne(0).sum()),
            "windows": original["actual_halfyear_refits"],
            "v23_dated_checkpoint": WITNESS_SHA,
            "v7_to_v13_certificate": original[
                "frozen_annual_graph_sha_and_vintage_parity"
            ],
            "guard_odds_target_outcomes_future_history": _guard(hold, history),
            "metrics": "Winner NLL, Top2 and settleable Place Brier. All lower both raw and common v13 corrections, on the full 2022 closed official cohort. Gate splitting and supported-field diagnostics are descriptive.",
            "same_day_jra_odds_as_predictors": False,
            "saved_morning_scores_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", recipe)
    return (
        recipe,
        train,
        hold,
        roles,
        clock,
        venues,
        schedule,
        spec,
        correction,
        pooled,
        experts,
        tapes,
        history,
        pins,
    )


def _predict(rows, core, retained):
    scored = peer._predict(rows, core)
    gate = frozen._gate(rows)
    chosen = flat._order(rows.loc[gate])
    fixed_name = "shared_v23_direction_specialist"
    peer_scores = peer._predict(chosen, {fixed_name: retained})
    pd.testing.assert_frame_equal(
        chosen[KEYS], peer_scores[KEYS], check_dtype=False, check_exact=True
    )
    for name in ARMS:
        columns = [f"{name}_{head}" for head in HEADS]
        base = scored.loc[gate, columns].to_numpy(float)
        local = peer_scores[[f"{fixed_name}_{head}" for head in HEADS]].to_numpy(float)
        scored.loc[gate, columns] = (1 - frozen.SHARE) * base + frozen.SHARE * local
    return scored


def _parity(result, witness):
    keys = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    pd.testing.assert_frame_equal(
        result[keys], witness[keys], check_exact=True, check_dtype=False
    )


def _correct(raw, source):
    panel, cards, global_root, opponent, form, weights = source
    result = raw[[*KEYS, *LABELS]].copy()
    pd.testing.assert_frame_equal(
        result, panel.rows[[*KEYS, *LABELS]], check_dtype=False, check_exact=True
    )
    for arm in ARMS:
        estimates = graph.sources.align(panel, raw, [f"{arm}_{head}" for head in HEADS])
        initial = graph.replace_global(panel, cards, global_root, estimates)
        stages = graph.apply(initial, cards, opponent, form, weights)
        noise = graph.apply(
            initial, cards.assign(**frozen.parent.ODDS_PROBES), opponent, form, weights
        )
        for stage in graph.STAGES:
            np.testing.assert_array_equal(stages[stage], noise[stage])
        result[[f"{arm}_{head}" for head in HEADS]] = stages["v13"]
    return result


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    (
        recipe,
        learning,
        hold,
        roles,
        clock,
        venues,
        schedule,
        spec,
        correction,
        pooled,
        experts,
        tapes,
        history,
        pins,
    ) = _register(store)
    if register_only:
        return store.root / "registration.json"
    training, target = (
        project(frozen._project(rows, roles, clock, venues), history)
        for rows in (learning, hold)
    )
    candidate = {**spec, "numeric": [*spec["numeric"], FIELD]}
    rows, receipts = [], {}
    for window in recipe["windows"]:
        stamp = window["anchor"]
        learn, tune = frozen.parent.train._split(
            training, "flat", window, schedule, training.race_date.max()
        )
        c.require(
            learn.race_date.max() < tune.race_date.max() <= window["results_through"],
            "DIRT_DISTANCE_TRANSITION_JAN_JUL_ACTUAL_PRE_ANCHOR_LABELS",
        )
        fixed = latest._models(experts[stamp])
        core = {
            CONTROL: latest._models(pooled[stamp]),
            CHALLENGER: peer._fit_components(
                learn, tune, candidate, date.fromisoformat(stamp), pins
            ),
        }
        for name, (model, new) in core[CHALLENGER].items():
            stock_tree, before = core[CONTROL][name]
            c.require(
                model.num_trees() == stock_tree.num_trees()
                and new["numeric"] == [*before["numeric"], FIELD]
                and all(
                    new[key] == before[key]
                    for key in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_DISTANCE_TRANSITION_ONE_FEATURE_IN_ACTUAL_TREE",
            )
        probe = fitting._rows_for_fold(target, window)
        values = _predict(probe, core, fixed)
        _parity(values, fitting._rows_for_fold(tapes["raw.parquet"], window))
        muted = probe.assign(**frozen.parent.ODDS_PROBES)
        pd.testing.assert_frame_equal(
            values, _predict(muted, core, fixed), check_exact=True
        )
        rows.append(values)
        files = frozen.parent._weights_files(
            store,
            stamp,
            CHALLENGER,
            {
                name: ([model], metadata)
                for name, (model, metadata) in core[CHALLENGER].items()
            },
        )
        details = c.seal(
            {
                "registration_sha": recipe["registration_sha"],
                "fold": window,
                "train_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "held_races": probe.race_id.nunique(),
                "held_supported_rows": int(probe[FIELD].ne(0).sum()),
                "direction_v23_specialist_frozen": True,
                "forecast_v23_exact_witness_raw": True,
                "new_tree_fits": len(core[CHALLENGER]),
                "feature_splits": {
                    name: int(
                        dict(
                            zip(
                                model.feature_name(),
                                model.feature_importance(),
                                strict=True,
                            )
                        )[FIELD]
                    )
                    for name, (model, _) in core[CHALLENGER].items()
                },
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", details)
        receipts[stamp] = details["fit_sha"]
        print(
            stamp,
            "two core refits complete; unchanged v23 specialist and stock parity",
            flush=True,
        )
    raw = flat._order(pd.concat(rows, ignore_index=True))
    raw_after = _correct(raw, correction)
    _parity(raw_after, tapes["corrected.parquet"])
    supported = set(recipe["frozen_nonzero_feature_fields"])
    stats, files = {}, {}
    for tier, frame in (("raw", raw), ("corrected", raw_after)):
        stats[tier] = {
            "all_2022": fitting.measure(frame, reference=CONTROL, arms=ARMS),
            "supported_whole_fields": fitting.measure(
                frame.loc[frame.race_id.isin(supported)], reference=CONTROL, arms=ARMS
            ),
            "by_semester": {
                fold["anchor"]: fitting.measure(
                    fitting._rows_for_fold(frame, fold), reference=CONTROL, arms=ARMS
                )
                for fold in recipe["windows"]
            },
        }
        name = f"{tier}.parquet"
        files[name] = c.file_sha(store.write_parquet(name, frame))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": recipe["registration_sha"],
                "all_three_proper_losses_improve_raw_and_corrected": all(
                    max(level["all_2022"]["arms"][CHALLENGER]["delta"].values()) < 0
                    for level in stats.values()
                ),
                "raw_and_corrected_v23_reference_bitwise_exact": True,
                "same_day_odds_mutation_bitwise_exact_each_stage": True,
                "using_full_calendar_year_and_hjc_fields": True,
                "saved_morning_used": False,
                "actual_new_fits": 2 * len(receipts),
                "scores": stats,
                "fit_shas": receipts,
                "files": files,
                "source_pins": pins,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, args.action == "register"), flush=True)
