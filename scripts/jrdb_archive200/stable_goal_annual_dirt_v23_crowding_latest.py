"""Test a strict-class SED field-size response on the frozen recent dirt cohort."""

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

from . import stable_goal_annual_dirt_v23_distance_gate_latest as common


latest, c, flat, frozen = common.latest, common.c, common.flat, common.frozen
peer, fit, distance = common.peer, common.fit, common.distance
KEYS, LABELS, HEADS = common.KEYS, common.LABELS, common.HEADS
CONTROL, CANDIDATE = ARMS = (
    common.CONTROL,
    "v23_quarter_core_strict_sed_field_size_response",
)
OUT = common.OUT.with_name("stable-goal-annual-dirt-v23-crowding-latest-20261205-v1")
FIELD = "dirt_prior_large_small_strict_class_clock_response"
LAG, WINDOW, SMALL, LARGE, TRIP, PRIOR = 7, 730, 10, 14, 200, 4
SHARE = 0.25


def _program(first, last, pins):
    read = flat.production._doc
    manifest = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    parts = []
    for year in range(first.year, last.year + 1):
        source = peer._file(
            peer.LONG, manifest["years"][str(year)]["files"], "features", pins
        )
        part = pd.read_parquet(
            source,
            columns=[
                *KEYS,
                "distance",
                "track_code",
                "entry_status",
                "field_size",
                "joken_code",
                "grade_code",
            ],
            filters=[
                ("track_code", "=", 2),
                ("entry_status", "=", "started"),
                ("race_date", ">=", first.isoformat()),
                ("race_date", "<=", last.isoformat()),
            ],
        )
        parts.append(part)
    data = flat._order(pd.concat(parts, ignore_index=True))
    grouped = data.groupby("race_id", sort=False)
    c.require(
        not data.duplicated(KEYS).any()
        and grouped.horse_id.transform("size").eq(data.field_size).all()
        and grouped.distance.transform("nunique").eq(1).all()
        and data.field_size.between(2, 18).all(),
        "DIRT_CROWDING_SIGNED_BAC_KYI_COMPLETE_DECLARATIONS",
    )
    condition = data.joken_code.astype("string").replace("", pd.NA)
    grade = data.grade_code.astype("string").replace("", pd.NA).fillna("ungraded")
    data = data.assign(class_code=condition + ":" + grade)
    n_classes = data.groupby("race_id").class_code.transform("nunique")
    c.require(n_classes.le(1).all(), "DIRT_CROWDING_UNAMBIGUOUS_DECLARED_CLASS")
    return data


def _settled_history(program, formal):
    started = formal.loc[~formal.abnormal_code.isin((1, 2))].copy()
    c.require(
        not started.duplicated(KEYS).any(),
        "DIRT_CROWDING_SIGNED_FORMAL_SED_STARTER_KEYS",
    )
    room = program.loc[
        program.race_date.between(formal.race_date.min(), formal.race_date.max())
    ]
    keys = [*KEYS, "distance", "field_size", "class_code"]
    joined = room[keys].merge(
        started, on=KEYS, how="inner", validate="one_to_one", suffixes=("", "_sed")
    )
    match = joined.groupby("race_id", sort=False).size()
    declared = room.groupby("race_id", sort=False).size()
    completed = started.groupby("race_id", sort=False).size()
    same_distance = (
        joined.distance.eq(joined.distance_sed).groupby(joined.race_id).all()
    )
    exact = match.index[
        match.eq(declared.reindex(match.index))
        & match.eq(completed.reindex(match.index))
        & same_distance.reindex(match.index)
    ]
    present = joined.loc[joined.race_id.isin(exact)].copy()
    speed = present.finish_time / (present.distance / 1000)
    good_clock = (
        present.finish_order.gt(0)
        & ~present.abnormal_code.isin(range(1, 7))
        & speed.between(44, 96)
    )
    ordinary = speed.where(good_clock).groupby(present.race_id)
    advantage = (ordinary.transform("median") - speed.where(good_clock)).where(
        ordinary.transform("count").ge(3)
    )
    facts = present.assign(clock=advantage).dropna(subset=["clock", "class_code"])
    c.require(
        not facts.duplicated(["horse_id", "race_date"]).any(),
        "DIRT_CROWDING_ONE_DATED_START_PER_HORSE",
    )
    return flat._order(facts[[*keys, "clock"]]), {
        "formal_SED_fields": len(completed),
        "signed_program_fields": len(declared),
        "exact_joined_whole_start_fields": len(exact),
        "ordinary_valid_clocks": len(facts),
        "clock_exclusions_preserve_actual_starter_count": True,
    }


def _declared_feature_context(rows, program):
    dirt = rows.loc[
        rows.track_code.eq(2), [*KEYS, "distance", "field_size"]
    ].reset_index(drop=True)
    declared = program[[*KEYS, "distance", "field_size", "class_code"]].rename(
        columns={
            "distance": "bac_distance",
            "field_size": "declared_size",
        }
    )
    check = dirt.merge(declared, on=KEYS, how="left", validate="one_to_one")
    identity = (
        check.bac_distance.eq(check.distance)
        & check.declared_size.eq(check.field_size)
        & check.class_code.notna()
    )
    complete = identity.groupby(check.race_id, sort=False).transform("all")
    size = check.groupby("race_id", sort=False).horse_id.transform("size")
    same = complete & check.declared_size.eq(size)
    c.require(
        same.groupby(check.race_id).nunique().eq(1).all(),
        "DIRT_CROWDING_WHOLE_PRE_RACE_COVERAGE",
    )
    return check.assign(declared_ready=same)


def project(rows, program, history, *, strict=True, census=False):
    card = _declared_feature_context(rows, program)
    info = card.loc[card.declared_ready].reset_index(drop=True)
    days = frozen.turn._days(info.race_date)
    distances, size = info.distance.to_numpy(float), info.declared_size.to_numpy(int)
    classes = info.class_code.to_numpy(str)
    value = np.zeros(len(info), dtype=float)
    support = np.zeros(len(info), dtype=bool)
    by_horse = {
        horse: subset
        for horse, subset in history.groupby("horse_id", sort=False, observed=True)
    }
    target_band = np.select([size >= LARGE, size <= SMALL], [0.5, -0.5], default=0)
    for horse, positions in info.groupby(
        "horse_id", sort=False, observed=True
    ).indices.items():
        before = by_horse.get(horse)
        if before is None:
            continue
        lag = days[positions, None] - frozen.turn._days(before.race_date)[None, :]
        trip = np.abs(
            distances[positions, None] - before.distance.to_numpy(float)[None, :]
        )
        use = (LAG <= lag) & (lag < LAG + WINDOW) & (trip <= TRIP)
        if strict:
            use &= classes[positions, None] == before.class_code.to_numpy(str)[None, :]
        counts = before.field_size.to_numpy(int)[None, :]
        larger = use & (counts >= LARGE)
        smaller = use & (counts <= SMALL)
        n, m = larger.sum(axis=1), smaller.sum(axis=1)
        both = (n > 0) & (m > 0)
        ix = positions[both]
        n, m = n[both], m[both]
        local = 2 * n * m / (n + m)
        merit = before.clock.to_numpy(float)
        contrast = (larger[both] @ merit) / n - (smaller[both] @ merit) / m
        value[ix] = target_band[ix] * contrast * local / (local + PRIOR)
        support[ix] = target_band[ix] != 0
    values = {FIELD: value}
    if census:
        values.update(
            prior_comparable_response_support=support, actual_declared_field_size=size
        )
    joined = card[[*KEYS, "declared_ready"]].merge(
        info[KEYS].assign(**values), on=KEYS, how="left", validate="one_to_one"
    )
    joined[FIELD] = joined[FIELD].fillna(0.0)
    if not census:
        joined = joined.drop(columns="declared_ready")
    return flat._order(rows.merge(joined, on=KEYS, how="left", validate="one_to_one"))


def _support(rows):
    available = rows[FIELD].notna() & rows[FIELD].ne(0)
    return available.groupby(rows.race_id, sort=False).transform("any")


def _cutoff(rows, program, history):
    check = {}
    for day in (rows.race_date.min(), rows.race_date.max()):
        stamp = (date.fromisoformat(day) - timedelta(days=LAG)).isoformat()
        card = rows.loc[rows.race_date.eq(day)]
        known = history.loc[history.race_date.le(stamp)]
        future = history.loc[history.race_date.gt(stamp)].assign(
            clock=900.0, field_size=LARGE
        )
        altered = card.assign(
            **frozen.parent.ODDS_PROBES, finish_order=987, final_starter_count=18
        )
        a = project(card, program, known)[[*KEYS, FIELD]]
        b = project(
            altered, program, flat._order(pd.concat([known, future], ignore_index=True))
        )[[*KEYS, FIELD]]
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        check[day] = {"latest_formal_day": stamp, "mutated_later_rows": len(future)}
    return check


def _observe(projected):
    gated = _support(projected)
    accepted = projected.declared_ready.fillna(False)
    histories = projected.prior_comparable_response_support.astype("boolean").fillna(
        False
    )
    return {
        "fields": projected.race_id.nunique(),
        "runners": len(projected),
        "size_and_class_exact_declared_fields": projected.loc[
            accepted, "race_id"
        ].nunique(),
        "support_large_today_runners": int(
            (
                projected[FIELD].ne(0) & projected.actual_declared_field_size.ge(LARGE)
            ).sum()
        ),
        "support_small_today_runners": int(
            (
                projected[FIELD].ne(0) & projected.actual_declared_field_size.le(SMALL)
            ).sum()
        ),
        "supported_fields": projected.loc[gated, "race_id"].nunique(),
        "target_runners_with_both_prior_bands": int(histories.sum()),
        "target_runners_with_both_bands_but_zero_contrast": int(
            (histories & projected[FIELD].eq(0)).sum()
        ),
    }


def _development(pins):
    read = flat.production._doc
    preparation = read(fit.OUT / "inputs.json", "inputs_sha", pins)
    full = fit.OUT / "dirt_archive_full.parquet"
    cards = flat._order(
        pd.read_parquet(
            flat._checked_file(full, preparation["files"][full.name], pins),
            columns=[*KEYS, "distance", "track_code", "field_size"],
            filters=[
                ("race_date", ">=", "2024-01-01"),
                ("race_date", "<", "2025-01-01"),
            ],
        )
    )
    first, last = date(2021, 12, 23), date(2024, 12, 31)
    declarations = _program(first, last, pins)
    past = distance._form(first, date(2024, 12, 21), pins)
    history, coverage = _settled_history(declarations, past)
    strict = _observe(project(cards, declarations, history, census=True))
    c.require(
        strict["fields"] == 1678
        and strict["size_and_class_exact_declared_fields"] == 1585
        and strict["supported_fields"] == 490
        and strict["target_runners_with_both_prior_bands"] == 1069
        and strict["target_runners_with_both_bands_but_zero_contrast"] == 3,
        "DIRT_CROWDING_FIELD_SUPPORT_2024_SOURCE_ONLY_REPLICATION",
    )
    return {
        "verified_historical_facts": coverage,
        "strict_class": strict,
        "unrestricted_class_source_comparison_only": _observe(
            project(cards, declarations, history, strict=False, census=True)
        ),
        "candidate_or_control_performance_not_computed": True,
    }


def _register(store):
    with TemporaryDirectory(prefix="v23-crowding-latest-exact-control-") as scratch:
        old, eligible, config, base, spec, core, pins = latest._register(
            ArtifactStore(Path(scratch))
        )
    for mod in (latest, common, common.previous, distance, frozen):
        pins[str(Path(mod.__file__).resolve())] = c.file_sha(mod.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    signed = read(latest.OUT / "report.json", "report_sha", pins)
    c.require(
        signed["report_sha"] == common.MODERN_SHA
        and signed["registration_sha"] == old["registration_sha"]
        and signed["stock_v12_v13_bitwise"]
        and not signed["saved_morning_scores_used"],
        "DIRT_CROWDING_EXACT_V23_ARCHIVED_WITNESS",
    )
    experts = common._experts(old, signed, pins)
    fixed = {
        phase: table(
            latest.OUT / f"{phase}.parquet", signed["files"][f"{phase}.parquet"], pins
        )
        for phase in ("raw", "corrected")
    }
    scope, population, _, _ = latest.reservoir.official_scope(pins)
    for data in (scope, *fixed.values()):
        pd.testing.assert_frame_equal(
            data[KEYS], eligible, check_exact=True, check_dtype=False
        )
    first = date.fromisoformat(scope.race_date.min()) - timedelta(days=LAG + WINDOW)
    last = date.fromisoformat(scope.race_date.max())
    declarations = _program(first, last, pins)
    program_through = last - timedelta(days=LAG)
    history, history_proof = _settled_history(
        declarations, distance._form(first, program_through, pins)
    )
    sample = project(scope, declarations, history, census=True)
    support = _support(sample)
    coverage = _observe(sample)
    c.require(
        coverage["size_and_class_exact_declared_fields"] == 1517
        and population.race_id.nunique() == 1646,
        "DIRT_CROWDING_SAME_COMPLETE_PRE_RACE_PROGRAM_ALL_PRIMARY_FIELDS",
    )
    recipe = c.seal(
        {
            "primary_arms": ARMS,
            "single_feature": FIELD,
            "frozen_class_and_trip_rule": "Exact signed raw BAC race condition (joken code plus grade, recorded no grade is ungraded) and absolute prior-to-current distance <=200m; exclude lost or ambiguous class, no numerical class hierarchy.",
            "frozen_size_bands": {
                "small_max_entrants": SMALL,
                "large_min_entrants": LARGE,
            },
            "frozen_formula": "Measure formal SED advantage in seconds/km against the median valid clock of the original race (>=3 ordinary clocks, allowed 44–96 sec/km). Among same-horse starts in the complete preceding 730 days as of D−7, difference mean large-minus-small, harmonic count shrink H/(H+4), multiplied by +0.5 in current large or -0.5 in current small; middle and no prior examples in both bands return zero.",
            "full_past_actual_starter_condition": "Use exact whole official/formal SED non-scratch identity/date/distance matched to the dated BAC/KYI program. Preserve nonfinishers as starters for counts while they supply no ordinary clock.",
            "current_size_and_class": "Only the exact whole pre-race signed BAC/KYI declared runner identities, field size, distance, and class on the dated reconstructed data. No current formal SED/HJC, outcomes, later scratch correction, or final size is an input. Signed archival input timestamps are reconstructed, not authentic morning captures.",
            "frozen_blend_rule": "Add only the scalar to both main-root trees. Mix 25% of the new core on complete declared fields when at least one runner has a nonzero strictly supported contrast. Other fields exact incumbent. Keep v23 direction-gated specialist and its 25% ratio unchanged. Shared dated correction graph applies after both arms.",
            "evaluation_calendar": old["untuned_latest_range"],
            "historical_prior_use": "The fixed newer period supplied distinct candidate comparisons including v23 and prior distance/weight. No crowding candidate or predictive scores informed the definition. Only 2024 source coverage and the fixed knowledge of signed eligibility inputs were examined before fit.",
            "nearest_prior_art": "v10 large_field_speed gates today's >=14 with aggregate unconditioned dirt clock; v16 crowding is today's competitor affinity; neither measures a horse's within-class historical timing response to field sizes. Basic current headcount is already in all arms.",
            "input_only_2024": _development(pins),
            "recent_frozen_cohort": old["field_counts"],
            "certified_JRDB_key_sha": old["frozen_cohort_sha"],
            "recent_frozen_gate": sorted(sample.loc[support, "race_id"].unique()),
            "recent_support": coverage,
            "recent_prior_formal_clock_proof": history_proof,
            "future_SED_target_quote_and_final_count_probe": _cutoff(
                scope, declarations, history
            ),
            "expected_latest_v23_control_sha": signed["report_sha"],
            "trained_folds": old["windows"],
            "correction_certificates": old[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "selection_rule": "All three full-cohort proper losses improve raw and after underlying v13 on the pre-locked exact archived 1517 fields. Record 95% day-clustered intervals, no alternative threshold or cohort qualification.",
            "same_day_quote_use": False,
            "saved_morning_use": False,
            "sources": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", recipe)
    return recipe, old, eligible, config, base, spec, core, experts, fixed, pins


def _predict(rows, models, expert):
    scores = peer._predict(rows, models)
    main = scores[[f"{CONTROL}_{name}" for name in HEADS]].to_numpy(float, copy=True)
    response = scores[[f"{CANDIDATE}_{name}" for name in HEADS]].to_numpy(float)
    gate, v23_gate = _support(rows).to_numpy(), frozen._gate(rows).to_numpy()
    other = main.copy()
    other[gate] = (1 - SHARE) * main[gate] + SHARE * response[gate]
    section, label = flat._order(rows.loc[v23_gate]), "retained_v23_direction"
    remaining = peer._predict(section, {label: expert})
    pd.testing.assert_frame_equal(
        rows.loc[v23_gate, KEYS].reset_index(drop=True),
        remaining[KEYS],
        check_exact=True,
        check_dtype=False,
    )
    local = remaining[[f"{label}_{name}" for name in HEADS]].to_numpy(float)
    for values in (main, other):
        values[v23_gate] = (1 - frozen.SHARE) * values[v23_gate] + frozen.SHARE * local
    np.testing.assert_array_equal(main[~gate], other[~gate])
    return scores[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": values[:, i]
            for arm, values in ((CONTROL, main), (CANDIDATE, other))
            for i, head in enumerate(HEADS)
        }
    )


def _measure(raw, corrected, plan, eligible):
    available = plan["recent_frozen_gate"]
    tape, diagnostics, july_changed = {}, {}, {}
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(
            rows[KEYS], eligible, check_exact=True, check_dtype=False
        )
        active = rows.loc[rows.race_id.isin(available)]
        values = fit._rows_for_fold(active, plan["trained_folds"][-1])
        movement = np.abs(
            values[[f"{CANDIDATE}_{h}" for h in HEADS]].to_numpy()
            - values[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy()
        )
        changed = np.any(movement != 0, axis=1)
        july_changed[stage] = {
            "races": values.loc[changed, "race_id"].nunique(),
            "runners": int(changed.sum()),
            "maximum_probability_delta": float(np.max(movement, initial=0.0)),
        }
        diagnostics[stage] = {
            "full_decision": fit.measure(rows, reference=CONTROL, arms=ARMS),
            "gated_secondary": fit.measure(active, reference=CONTROL, arms=ARMS),
            "semesters": {
                window["anchor"]: fit.measure(
                    fit._rows_for_fold(rows, window), reference=CONTROL, arms=ARMS
                )
                for window in plan["trained_folds"]
            },
        }
        tape[stage] = rows
    return diagnostics, july_changed, tape


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    plan, latest_plan, eligible, config, base, spec, cores, experts, fixed, pins = (
        _register(store)
    )
    if register_only:
        return store.root / "registration.json"
    train_base, through, train, target, _ = latest._inputs(
        latest_plan, eligible, config, base, pins
    )
    first = date.fromisoformat(train.race_date.min()) - timedelta(days=LAG + WINDOW)
    last = date.fromisoformat(target.race_date.max())
    program = _program(first, last, pins)
    history, receipt = _settled_history(
        program, distance._form(first, last - timedelta(days=LAG), pins)
    )
    training, held = (project(rows, program, history) for rows in (train, target))
    support = sorted(held.loc[_support(held), "race_id"].unique())
    c.require(
        support == plan["recent_frozen_gate"],
        "DIRT_CROWDING_FROZEN_PREDICTOR_AVAILABILITY",
    )
    proposal = {**spec, "numeric": [*spec["numeric"], FIELD]}
    parts, batches = [], {}
    for fold in plan["trained_folds"]:
        stamp = fold["anchor"]
        before, control = cores[stamp]
        incumbent = latest._models(control)
        native = latest._models(experts[stamp])
        learn, tune = (
            flat._join(
                block,
                training,
                [*peer.FEATURES, *latest.v20.NEW, *latest.july.AGE, FIELD],
            )
            for block in latest.train._split(train_base, "flat", fold, config, through)
        )
        c.require(
            len(learn) == before["train_rows"]
            and len(tune) == before["calibration_rows"]
            and learn.race_date.max() == before["train_last"]
            and tune.race_date.max() == before["calibration_last"]
            and before["train_last"]
            < before["calibration_last"]
            <= fold["results_through"],
            "DIRT_CROWDING_TRUE_HALF_YEAR_CORE_RELEARNING",
        )
        new = peer._fit_components(
            learn, tune, proposal, date.fromisoformat(stamp), pins
        )
        for role, (tree, spec_new) in new.items():
            tree_old, spec_old = incumbent[role]
            c.require(
                tree.num_trees() == tree_old.num_trees()
                and spec_new["numeric"] == [*spec_old["numeric"], FIELD]
                and all(
                    spec_new[k] == spec_old[k]
                    for k in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_CROWDING_SINGLE_FEATURE_IN_SAME_MODEL_COMPONENTS",
            )
        cards = fit._rows_for_fold(held, fold)
        joined = {CONTROL: incumbent, CANDIDATE: new}
        values = _predict(cards, joined, native)
        distance._parity(values, fit._rows_for_fold(fixed["raw"], fold))
        pd.testing.assert_frame_equal(
            values,
            _predict(cards.assign(**frozen.parent.ODDS_PROBES), joined, native),
            check_exact=True,
        )
        parts.append(values)
        files = frozen.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([tree], metadata) for role, (tree, metadata) in new.items()},
        )
        archived = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": fold,
                "unchanged_stock_core_witness": before["fit_sha"],
                "gated_fields": int(cards.loc[_support(cards), "race_id"].nunique()),
                "actual_distance_independent_crowding_models": len(new),
                "real_feature_splits": {
                    role: int(
                        dict(
                            zip(
                                tree.feature_name(),
                                tree.feature_importance(),
                                strict=True,
                            )
                        )[FIELD]
                    )
                    for role, (tree, _) in new.items()
                },
                "weight_file_hashes": files,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", archived)
        batches[stamp] = archived["fit_sha"]
        print(
            stamp,
            "two actual single-feature v23 roots refit, signed v23 raw witness exact",
            flush=True,
        )
    raw = flat._order(pd.concat(parts, ignore_index=True))
    with patch.object(common, "ARMS", ARMS):
        corrected, audit = common._correct(
            raw, set(raw.race_id.unique()) - set(support), pins
        )
    distance._parity(corrected, fixed["corrected"])
    scores, july, tapes = _measure(raw, corrected, plan, eligible)
    files = {
        f"{stage}.parquet": c.file_sha(store.write_parquet(f"{stage}.parquet", rows))
        for stage, rows in tapes.items()
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "full_cohort_1517_all_three_improved_raw_and_corrected": all(
                    max(stage["full_decision"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for stage in scores.values()
                ),
                "exact_dated_v23_raw_and_corrected": True,
                "odds_mutation_exact_each_stage": True,
                "outside_gate_raw_exact": True,
                "outside_gate_archival_numerical_audit": audit,
                "strict_declared_size_census": plan["recent_support"],
                "formal_training_history_provenance": receipt,
                "current_July_archive_delta": july,
                "actual_new_fits": 2 * len(batches),
                "fit_receipts": batches,
                "scores": scores,
                "files": files,
                "source_pins": pins,
                "production_changed": False,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    arguments = cli.parse_args()
    print(run(arguments.output, arguments.action == "register"), flush=True)
