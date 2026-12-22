"""Fit a single registered physical turn-history extension to the v20 dirt model."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v20_bac_turn_2023 as turn

v20 = turn.v20
c, flat, parent, peer, fitting = v20.c, v20.flat, v20.parent, v20.peer, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
CONTROL, CANDIDATE = v20.CHALLENGER, "v20_dirt_physical_turn_clock"
ARMS = (CONTROL, CANDIDATE)
START, STOP = "2023-01-01", "2024-01-01"
OUT = turn.OUT.with_name("stable-goal-annual-dirt-v20-bac-turn-fit-2023-20261205-v1")
REFERENCE = "354258a578ab5b1a6d3052113cd3fae52ea4306bd4616d3fb0ff5041d9f5a1fb"
PROTOCOL = v20.signed_v19.protocol


def _prove_time_guard(rows, past, directions):
    tested = {}
    for stamp in (rows.race_date.min(), rows.race_date.max()):
        here = flat._order(rows.loc[rows.race_date.eq(stamp)])
        last = (date.fromisoformat(stamp) - timedelta(days=turn.LAG)).isoformat()
        earlier = past.loc[past.race_date.le(last)]
        future = past.loc[past.race_date.gt(last)].assign(clock_merit=987.65)
        expected = turn.project(here, earlier, directions)[[*KEYS, *turn.FEATURES]]
        actual = turn.project(
            here.assign(**parent.ODDS_PROBES, finish_order=999),
            pd.concat([earlier, future], ignore_index=True),
            directions,
        )[[*KEYS, *turn.FEATURES]]
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        tested[stamp] = last
    return tested


def _models(previous, windows, base, pins):
    result = {}
    for period in windows:
        stamp = period["anchor"]
        known = previous["fits"][stamp]
        files = {
            Path(name): PROTOCOL._file(v20.OUT, name, digest, pins)
            for name, digest in known["files"][CONTROL].items()
        }
        pairs = {}
        for role in parent.adopted.COMPONENTS:
            located = {
                name.name: path
                for name, path in files.items()
                if name.parent.name == role
            }
            metadata = c.read(located["model-inputs.json"])
            c.require(
                all(
                    metadata[field] == base[field]
                    for field in ("numeric", "categorical")
                )
                and metadata["reference_offset"] == 0.65,
                "DIRT_BAC_TURN_V20_EXACT_CONTROL_SCHEMA",
            )
            pairs[role] = (located["stage-1.txt"], metadata)
        result[stamp] = (known, pairs)
    return result


def _inputs(store):
    # Verify the original v20 experiment's archived input contract independently.
    with TemporaryDirectory(prefix="jrdb-turn-v20-source-") as tmp:
        old = v20._context(ArtifactStore(Path(tmp)))
    (
        original_plan,
        training,
        held,
        _,
        people,
        _,
        signed,
        graph_plan,
        weights,
        _,
        base,
        config,
        pins,
    ) = old
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(Path(turn.__file__).resolve())] = c.file_sha(turn.__file__)
    read, table = flat.production._doc, flat.production._table
    old_report = read(v20.OUT / "report.json", "report_sha", pins)
    audit = read(turn.OUT / "coverage-audit.json", "audit_sha", pins)
    c.require(
        old_report["report_sha"] == REFERENCE
        and old_report["registration_sha"] == original_plan["registration_sha"]
        and not old_report["saved_morning_evidence_used"]
        and audit["source_pins"][str(Path(turn.__file__).resolve())]
        == pins[str(Path(turn.__file__).resolve())]
        and audit["tree_fits"] == 0
        and audit["eligible_features"] == list(turn.FEATURES)
        and all(
            row["valid_both_turn_history_runners"] > 0
            for row in audit["2024_25_support"].values()
        ),
        "DIRT_BAC_TURN_SOURCE_AND_AUDITED_SUPPORT",
    )
    directions = audit["fixed_pre_training_venue_turn"]
    raw_and_corrected = {}
    for name in ("holdout-raw.parquet", "holdout-corrected.parquet"):
        raw_and_corrected[name] = table(v20.OUT / name, old_report["files"][name], pins)
        pd.testing.assert_frame_equal(
            held[[*KEYS, *LABELS]],
            raw_and_corrected[name][[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
    training = flat._order(training.loc[training.race_date.lt(STOP)])
    people = flat._order(people.loc[people.race_date.lt(STOP)])
    formal = turn._formal_clock(directions, date(2013, 12, 1), date(2023, 12, 31), pins)
    clock_guard = _prove_time_guard(held, formal, directions)
    windows = [
        period
        for period in original_plan["chronological_folds"]
        if period["anchor"].startswith("2023-")
    ]
    known = _models(old_report, windows, base, pins)
    plan = c.seal(
        {
            "fixed_hypothesis": "A horse's performance at the same turning direction may transfer between venues on dirt when distance and whole-field pace are comparable. Add the D−7 within-horse race-relative finish-clock difference between comparable same and opposite turns, weighted by harmonic support.",
            "one_candidate": {
                "window_days": turn.WINDOW,
                "lag_days": turn.LAG,
                "comparable_distance_metres": turn.DISTANCE_BAND,
                "different_target_venue_required": True,
                "dirt_only": True,
                "count_shrinkage": turn.SHRINK,
                "exact_added_features": list(turn.FEATURES),
            },
            "modern_coverage_audit_sha": audit["audit_sha"],
            "target_program_source": "Pre-2016 physical venue/turn mapping with 2024/25 and true 09 JST parity. Target venue is already known, no retrospective race-result or BAC record used on the target day.",
            "target_reuse": "2023 was used in v20 qualification and other studies. Its prediction results were never used to choose these turn features or constants. Modern 2024/25 served only as source availability and episode support audit for this mechanism.",
            "fixed_period": [START, STOP],
            "exact_official_races": sorted(held.race_id.unique()),
            "fixed_control_report_sha": old_report["report_sha"],
            "fixed_correction_graph": original_plan["signed_correction_graph_sha"],
            "past_S_E_D_availability_probe": clock_guard,
            "folds": windows,
            "same_day_jra_odds_in_predictions": False,
            "saved_morning_scores_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        training,
        held,
        people,
        formal,
        directions,
        signed,
        graph_plan,
        weights,
        base,
        config,
        known,
        raw_and_corrected,
        pins,
    )


def _fit(
    store,
    plan,
    training,
    held,
    people,
    formal,
    directions,
    config,
    base,
    known,
    old_raw,
    pins,
):
    def features(rows):
        return turn.project(
            v20.project(peer._project_verified(rows), people), formal, directions
        )

    train, target = features(training), features(held)
    spec = {**base, "numeric": [*base["numeric"], *turn.FEATURES]}
    frozen_columns = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    parts, receipts = [], {}
    for bounds in plan["folds"]:
        stamp = bounds["anchor"]
        learn, tune = parent.train._split(
            train, "flat", bounds, config, train.race_date.max()
        )
        reference, links = known[stamp]
        fixed = {
            role: (lgb.Booster(model_file=str(path)), meta)
            for role, (path, meta) in links.items()
        }
        candidate = peer._fit_components(
            learn, tune, spec, date.fromisoformat(stamp), pins
        )
        c.require(
            learn.race_date.max() == reference["training_last"]
            and tune.race_date.max() == reference["calibration_last"]
            and all(
                item.num_trees() == fixed[role][0].num_trees()
                and meta["cat_maps"] == fixed[role][1]["cat_maps"]
                and meta["reference_offset"]
                == fixed[role][1]["reference_offset"]
                == 0.65
                for role, (item, meta) in candidate.items()
            ),
            "DIRT_BAC_TURN_PAIRED_TRAINING",
        )
        rows = fitting._rows_for_fold(target, bounds)
        models = {CONTROL: fixed, CANDIDATE: candidate}
        forecast = peer._predict(rows, models)
        pd.testing.assert_frame_equal(
            forecast[frozen_columns],
            fitting._rows_for_fold(old_raw, bounds)[frozen_columns],
            check_exact=True,
            check_dtype=False,
        )
        changed = rows.assign(
            **parent.ODDS_PROBES, **dict.fromkeys(v20.ROLES, "synthetic-unused-ID")
        )
        pd.testing.assert_frame_equal(
            forecast, peer._predict(changed, models), check_exact=True
        )
        weights = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([model], meta) for role, (model, meta) in candidate.items()},
        )
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": bounds,
                "training_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "actual_refits": len(candidate),
                "paired_races": rows.race_id.nunique(),
                "turn_history_runners_with_both_directions": int(
                    rows[turn.FEATURES[0]].notna().sum()
                ),
                "files": weights,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(forecast)
        print(stamp, "two BAC turn trees refit", flush=True)
    return flat._order(pd.concat(parts, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        train,
        held,
        people,
        formal,
        directions,
        signed,
        graph_plan,
        weights,
        base,
        config,
        known,
        old,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(
        store,
        plan,
        train,
        held,
        people,
        formal,
        directions,
        config,
        base,
        known,
        old["holdout-raw.parquet"],
        pins,
    )
    with patch.object(v20.signed_v19, "ARMS", ARMS):
        corrected, parity = v20.signed_v19._correct(
            raw, signed, graph_plan, weights, pins
        )
    expected = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    pd.testing.assert_frame_equal(
        corrected[expected],
        old["holdout-corrected.parquet"][expected],
        check_dtype=False,
        check_exact=True,
    )
    tapes = {
        label: store.write_parquet(f"{label}.parquet", frame)
        for label, frame in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: fitting.measure(frame, reference=CONTROL, arms=ARMS)
        for label, frame in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "exact_v20_reference_sha": REFERENCE,
                "all_three_before_after_improve": all(
                    max(result["arms"][CANDIDATE]["delta"].values()) < 0
                    for result in scores.values()
                ),
                "scores": scores,
                "actual_refits": sum(
                    result["actual_refits"] for result in fits.values()
                ),
                "all_stage_graph_reference_gap": parity,
                "frozen_v20_raw_and_corrected_bitwise": True,
                "same_day_jra_quote_mutation_bitwise_before_after": True,
                "fit_receipts": {
                    stamp: value["fit_sha"] for stamp, value in fits.items()
                },
                "turn_history_runners_with_both_directions": sum(
                    result["turn_history_runners_with_both_directions"]
                    for result in fits.values()
                ),
                "saved_morning_scores_used": False,
                "live_writes": False,
                "files": {p.name: c.file_sha(p) for p in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
