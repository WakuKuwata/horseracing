"""Add D−7 formal clock states to both approved turf v4 tree streams."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_dynamic_ability as dynamic
from . import stable_goal_turf_long_rival_factorial as basis

c, flat, long = basis.c, basis.flat, basis.long
KEYS, HEADS, LABELS = basis.KEYS, basis.HEADS, basis.LABELS
OUT = basis.OUT.with_name("stable-goal-turf-dynamic-v4-20261205-v2")
BASE, CANDIDATE, JOINT = ARMS = ("adopted_v4", "v4_d7_clock_state", "frozen_joint")
CLOCK = tuple(name for name in dynamic.FEATURES if name != "filtered_ability_sd")


def _components(pins):
    read, table = flat.production._doc, flat.production._table
    plan = read(long.OUT / "registration.json", "registration_sha", pins)
    model_inputs = read(long.OUT / "inputs.json", "input_sha", pins)
    parity = read(long.OUT / "control-parity.json", "parity_sha", pins)
    benchmark = read(basis.OUT / "report.json", "report_sha", pins)
    previous = read(dynamic.OUT / "report.json", "report_sha", pins)
    c.require(
        model_inputs["registration_sha"] == plan["registration_sha"]
        and model_inputs["full_rival_feature_parity"]["matched_bitwise"]
        and plan["control_training_start"] == "2016-01-01"
        and all(
            entry["model_identical"]
            and entry["same_categories"]
            and entry["temperature_max_absolute_difference"] <= 1e-12
            for entry in parity["model_checks"].values()
        )
        and previous["same_day_odds_mutation_bitwise"]
        and benchmark["dirt_forecasts_unchanged_bitwise"],
        "GOAL_V4_DYNAMIC_SIGNED_COMPARATORS",
    )
    coefficients = c.read(
        flat._checked_file(
            long.OUT / "registered-vintages.json",
            model_inputs["files"]["registered-vintages.json"],
            pins,
        )
    )
    for per_anchor in coefficients["models"].values():
        for record in per_anchor.values():
            for raw_path in record.values():
                flat._checked_file(
                    Path(raw_path), plan["fixed_source_files"][raw_path], pins
                )
    train, archived = [
        table(long.OUT / name, model_inputs["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    ]
    historical, actual = [
        table(basis.OUT / name, benchmark["files"][name], pins)
        for name in ("strict-archive-raw.parquet", "saved-raw-alternatives.parquet")
    ]
    return plan, coefficients, train, archived, historical, actual, benchmark, previous


def _targets(rows, signed, known, candidate, third, fourth):
    pd.testing.assert_frame_equal(rows[KEYS], signed[KEYS], check_dtype=False)
    existing = long._graph(rows, known, third, fourth)
    revised = long._graph(rows, candidate, third, fourth)
    odds_probe = long._graph(
        rows.assign(**long.PRICE_MUTATION), candidate, third, fourth
    )
    baseline = basis._forecast(signed, basis.CURRENT)
    np.testing.assert_allclose(existing["v4"], baseline, atol=2e-12, rtol=0)
    for stage in ("v2", "v3", "v4"):
        np.testing.assert_array_equal(odds_probe[stage], revised[stage])
    table = signed[[*KEYS, *LABELS]].copy()
    for variant, values in (
        (BASE, baseline),
        (CANDIDATE, revised["v4"]),
        (JOINT, basis._forecast(signed, basis.BOTH)),
    ):
        table = table.assign(
            **{
                f"{variant}_{name}": values[:, index]
                for index, name in enumerate(HEADS)
            }
        )
    for stage in ("v2", "v3"):
        table = table.assign(
            **{
                f"{stage}_{variant}_{head}": predictions[stage][:, idx]
                for variant, predictions in ((BASE, existing), (CANDIDATE, revised))
                for idx, head in enumerate(HEADS)
            }
        )
    return table


def _in_dates(rows, boundaries):
    return flat._order(
        rows.loc[
            rows.race_date.ge(boundaries["anchor"])
            & rows.race_date.lt(boundaries["next_anchor"])
        ]
    )


def _quality(rows):
    study = long.study.Scores(rows)
    events = {arm: study.events(basis._forecast(rows, arm)) for arm in ARMS}
    output = {
        f"v4_candidate_vs_{previous}": study.compare(
            events[previous], events[CANDIDATE], intervals=True
        )
        for previous in (BASE, JOINT)
    }
    for stage in ("v2", "v3"):
        output[f"{stage}_candidate_vs_{BASE}"] = study.compare(
            study.events(basis._forecast(rows, BASE, f"{stage}_")),
            study.events(basis._forecast(rows, CANDIDATE, f"{stage}_")),
            intervals=True,
        )
    return output


def _prepare_morning(actual, source, pins):
    raw = actual.loc[actual.track_code.eq(1)].reset_index(drop=True)
    proof_dir = basis.rival.fitting.projection.LEDGER
    read, table = flat.production._doc, flat.production._table
    proof = read(proof_dir / "report.json", "report_sha", pins)
    truth = table(
        proof_dir / "runners.parquet", proof["files"]["runners.parquet"], pins
    )
    card, _, card_sources = basis.rival._original(truth, pins)
    pd.testing.assert_frame_equal(card[KEYS], raw[KEYS], check_dtype=False)
    enriched, clock_sources = dynamic._original(card, source)
    c.require(
        {
            stamp: {
                "cutoff": refs["as_of"],
                "history": refs["history"],
                "cards": refs["original_cards"],
            }
            for stamp, refs in card_sources.items()
        }
        == clock_sources,
        "GOAL_V4_DYNAMIC_ORIGINAL_SOURCE_DRIFT",
    )
    return enriched, raw, card_sources


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    table = flat.production._table
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            dynamic.__file__,
            dynamic.projection.ability.__file__,
            dynamic.projection.backfill.__file__,
            long.__file__,
            long.v4.train.__file__,
            basis.rival.__file__,
            basis.replay.__file__,
        )
    }
    plan, versions, train, cards, archival, actual, benchmark, previous = _components(
        pins
    )
    source = dynamic.projection.backfill.Archive(pins)
    initial = flat._order(train.loc[train.race_date.ge("2016-01-01")])
    cards = flat._order(cards.loc[cards.race_id.isin(archival.race_id)])
    pd.testing.assert_frame_equal(cards[KEYS], archival[KEYS], check_dtype=False)
    counts = (
        archival.race_id.nunique(),
        actual.loc[actual.track_code.eq(1), "race_id"].nunique(),
    )
    c.require(counts == (4921, 57), "GOAL_V4_DYNAMIC_MATCHED_SCOPE")
    c.require(
        dynamic.projection.ability.LAG == 7
        and len(CLOCK) == 4
        and set(initial.track_code.unique()) == {1, 2}
        and len(initial) == 476392
        and not set(CLOCK).intersection(initial.columns)
        and not set(CLOCK).intersection(cards.columns),
        "GOAL_V4_DYNAMIC_FEATURE_SCOPE",
    )
    recipes = {
        stream: {**prior, "numeric": [*prior["numeric"], *CLOCK]}
        for stream, prior in plan["architecture"].items()
    }
    signed = c.seal(
        {
            "hypothesis": "Four D−7 formal clock state features can improve both actual turf v4 v2 tree streams even with the existing rival/history predictors.",
            "variants": ARMS,
            "candidate_changes": "Add shared mean, surface mean, last clock surprise and ability versus field to the two original v2 fits. Keep both training surfaces, horizon, schedule, composition, v3 and v4 layers fixed. Evaluate the replacement only on turf.",
            "added_features": CLOCK,
            "features_fit_contract": recipes,
            "half_life_days": dynamic.HALF_LIFE_DAYS.tolist(),
            "process_prior_variance": dynamic.PRIOR_VARIANCE.tolist(),
            "observation_noise_variance": dynamic.CLOCK_NOISE_VARIANCE,
            "formal_clock_availability_days": 7,
            "dated_control": plan["registration_sha"],
            "historical_control_parity": benchmark["registration_sha"],
            "motivation_previous_base_model_only": previous["report_sha"],
            "paired_archive_fields": sorted(archival.race_id.unique()),
            "paired_actual_fields": sorted(actual.race_id.unique()),
            "windows": plan["folds"],
            "public_serving_changes": False,
            "same_day_jra_win_place_in_features": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", signed)

    formal = source.official_history(date.fromisoformat(cards.race_date.max()))[0][0]
    dynamic._assert_clock_cutoff(formal)
    ledger = dynamic._ledger(formal)
    train, cards = (dynamic._attach(rows, ledger) for rows in (initial, cards))
    morning, morning_truth, source_receipts = _prepare_morning(actual, source, pins)
    c.require(
        all(
            all(rows[name].notna().any() for name in CLOCK)
            for rows in (train, cards, morning)
        ),
        "GOAL_V4_DYNAMIC_CLOCK_COVERAGE",
    )
    receipt = c.seal(
        {
            "registration_sha": signed["registration_sha"],
            "source_pins": dict(pins),
            "original_sourced_history": source_receipts,
            "D_minus_6_vs_D_minus_7_mutation_checked": True,
            "clock_ledger_rows": len(ledger),
            "model_features_populated": {
                view: {feature: int(rows[feature].notna().sum()) for feature in CLOCK}
                for view, rows in (
                    ("training", train),
                    ("archive", cards),
                    ("actual", morning),
                )
            },
        },
        "projection_sha",
    )
    store.write_json("projection.json", receipt)

    config = long.v4.train.policy()
    horizon = train.race_date.max()
    outcomes, latest, folds = [], None, {}
    for rules in (plan["folds"][-1], *plan["folds"][:-1]):
        stamp = rules["anchor"]
        old = long._current(versions["models"], stamp, plan["fixed_source_files"])
        learn, tune = long.v4.train._split(train, "flat", rules, config, horizon)
        for _, base_spec in old.values():
            maps, observed = long.v4.train.category_maps(
                learn, base_spec["categorical"]
            )
            c.require(
                maps == base_spec["cat_maps"]
                and observed == base_spec["observed_categories"],
                f"GOAL_V4_DYNAMIC_EXACT_VINTAGE_TRAINING_MAPS {stamp}",
            )
        fitted, artifacts = {}, {}
        for stream, contract in recipes.items():
            model, spec = long.v4.train._fit_flat(
                learn, tune, contract, date.fromisoformat(stamp)
            )
            base_model, base_spec = old[stream]
            c.require(
                spec["cat_maps"] == base_spec["cat_maps"]
                and spec["observed_categories"] == base_spec["observed_categories"]
                and model.num_trees() == base_model.num_trees()
                and spec["numeric"] == [*base_spec["numeric"], *CLOCK],
                f"GOAL_V4_DYNAMIC_MATCHED_TREES {stamp} {stream}",
            )
            paths = (
                store.write_bytes(
                    f"fits/{stamp}/{stream}/model.txt", model.model_to_string().encode()
                ),
                store.write_json(f"fits/{stamp}/{stream}/model-inputs.json", spec),
            )
            artifacts[stream] = {
                str(path.relative_to(store.root)): c.file_sha(path) for path in paths
            }
            fitted[stream] = model, spec
        third, fourth = versions["v3"][stamp], versions["v4"][stamp]
        outcomes.append(
            _targets(
                _in_dates(cards, rules),
                _in_dates(archival, rules),
                old,
                fitted,
                third,
                fourth,
            )
        )
        if rules == plan["folds"][-1]:
            latest = _targets(morning, morning_truth, old, fitted, third, fourth)
        folds[stamp] = c.seal(
            {
                "registration_sha": signed["registration_sha"],
                "date_rules": rules,
                "learn_races": learn.race_id.nunique(),
                "learn_races_by_surface": {
                    str(track): int(count)
                    for track, count in learn.groupby("track_code")
                    .race_id.nunique()
                    .items()
                },
                "learn_through": learn.race_date.max(),
                "calibrate_races": tune.race_id.nunique(),
                "calibrate_through": tune.race_date.max(),
                "tree_files": artifacts,
            },
            "fold_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", folds[stamp])
        print(stamp, "actual v4 two-stream clock refit", flush=True)

    scored = flat._order(pd.concat(outcomes, ignore_index=True))
    pd.testing.assert_frame_equal(scored[KEYS], archival[KEYS], check_dtype=False)
    output_paths = (
        store.write_parquet("archive-predictions.parquet", scored),
        store.write_parquet("saved-raw.parquet", latest),
    )
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": signed["registration_sha"],
                "projection_sha": receipt["projection_sha"],
                "actual_v2_tree_fits": len(folds) * len(recipes),
                "folds": {stamp: r["fold_sha"] for stamp, r in folds.items()},
                "scores": {"archive": _quality(scored), "saved_raw": _quality(latest)},
                "files": {p.name: c.file_sha(p) for p in output_paths},
                "pre_race_jra_odds_mutation_bitwise": True,
                "new_independent_dates": [],
            },
            "report_sha",
        ),
    )
    dirt = actual.loc[actual.track_code.eq(2)].reset_index(drop=True)
    raw_dirt = basis._forecast(dirt, basis.CURRENT)
    dirt = dirt[[*KEYS, *LABELS, "track_code"]].assign(
        **{
            f"{variant}_{head}": raw_dirt[:, idx]
            for variant in ARMS
            for idx, head in enumerate(HEADS)
        }
    )
    targets = flat._order(
        pd.concat([latest.assign(track_code=1), dirt], ignore_index=True)
    )
    native, record = basis.replay.run(targets, ARMS, (BASE, JOINT), pins)
    prior_tape = table(
        basis.OUT / "native-predictions.parquet",
        benchmark["files"]["native-predictions.parquet"],
        pins,
    )
    pd.testing.assert_frame_equal(native[KEYS], prior_tape[KEYS], check_dtype=False)
    for stage in ("raw_", "corrected_"):
        for control, frozen in ((BASE, basis.CURRENT), (JOINT, basis.BOTH)):
            np.testing.assert_allclose(
                basis._forecast(native, control, stage),
                basis._forecast(prior_tape, frozen, stage),
                atol=2e-12,
                rtol=0,
            )
        actual_dirt = native.loc[native.track_code.eq(2)]
        expected = basis._forecast(actual_dirt, basis.replay.replay.PUBLIC, stage)
        for arm in ARMS:
            np.testing.assert_array_equal(
                basis._forecast(actual_dirt, arm, stage), expected
            )
    tape = store.write_parquet("native-predictions.parquet", native)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": signed["registration_sha"],
                "raw_report_file_sha": c.file_sha(raw),
                "native": record,
                "native_predictions_sha": c.file_sha(tape),
                "dirt_identity_and_existing_v4_control_verified": True,
                "independent_final_dates": [],
                "serving_or_registry_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
