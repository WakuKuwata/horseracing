"""Replay signed latest-archive directional forecasts through the fixed corrections."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_turn_specialist_latest as latest
from . import stable_goal_dirt_new_turn_specialist_july as released


paired, frozen = latest.paired, latest.frozen
c, flat, reservoir, stock = latest.c, latest.flat, latest.reservoir, latest.stock
KEYS, LABELS, HEADS, ARMS = latest.KEYS, latest.LABELS, latest.HEADS, latest.ARMS
CONTROL, GATE_ONLY, CANDIDATE = ARMS


def _july_models(plan, splits, released_sha, pins):
    read = flat.production._doc
    package = released.OUT
    locked = read(package / "registration.json", "registration_sha", pins)
    outcome = read(package / "report.json", "report_sha", pins)
    before = read(package / "fit-source.json", "training_source_sha", pins)
    geometry = read(package / released.GEOMETRY_FILE, "geometry_sha", pins)
    c.require(
        package.resolve() == Path(plan["external_july_package_fixed_path"])
        and outcome["report_sha"] == released_sha
        and outcome["registration_sha"]
        == locked["registration_sha"]
        == before["registration_sha"]
        and locked["fixed_specialist_share"] == plan["fixed_mixture_share"]
        and locked["gate_denominator"]
        == plan["fixed_dirt_runners_per_supported_runner"]
        and locked["extra_features"] == plan["fixed_direction_features"]
        and locked["parent_v21_july_report_sha"] == plan["released_v21_july"]
        and locked["frozen_2021_report_sha"] == plan["prior_2021_result_sha"]
        and locked["frozen_2021_registration_sha"] == plan["frozen_prior_recipe_sha"]
        and locked["period"] == plan["windows"][-1]
        and locked["geometry_sha"] == geometry["geometry_sha"]
        and geometry["venue_dirt_turn"] == plan["fixed_direction_map"]
        and not any(
            (
                locked["same_day_jra_odds_used"],
                locked["saved_morning_scores_used"],
                outcome["serving_activation"],
            )
        )
        and outcome["actual_new_July_specialist_fits"] == 4
        and before["before_specialist_fits"],
        "DIRT_TURN_LATEST_INDEPENDENT_JULY_FIT_CONTRACT",
    )
    c.require(
        c.file_sha(package / "fit-source.json")
        == outcome["support_files"]["fit-source.json"]
        and before["gated_key_receipts"]
        == outcome["gated_training_and_calibration_key_receipts"]
        and before["gated_key_receipts"] == splits
        and before["exact_parent_v21_files"]
        == {
            f"{released.BASE}/{k}": v
            for k, v in outcome["exact_reference_component_bytes"].items()
        },
        "DIRT_TURN_LATEST_INDEPENDENT_JULY_GATED_LEARNING_AND_CALIBRATION_KEYS",
    )
    for name, digest in {**outcome["files"], **outcome["diagnostic_files"]}.items():
        flat._checked_file(package / name, digest, pins)
    real, _, _ = released.load(package)
    control = real[released.BASE]
    challenger = real[released.CANDIDATE]
    check = released._load_weights(
        package, (released.DIAGNOSTIC,), locked, outcome["diagnostic_files"]
    )
    return {
        CONTROL: control,
        GATE_ONLY: check[released.DIAGNOSTIC],
        CANDIDATE: challenger,
    }, outcome


def _gate_key_receipts(learn, tune):
    columns = ["race_date", "race_id", "horse_number", "horse_id"]
    return {
        name: {
            "first_date": rows.race_date.min(),
            "last_date": rows.race_date.max(),
            "runners": len(rows),
            "races": rows.race_id.nunique(),
            "sorted_runner_key_sha": c.digest(
                rows[columns].sort_values(columns, kind="stable").to_dict("records")
            ),
        }
        for name, rows in (("training", learn), ("calibration", tune))
    }


def _report_slices(data, windows, supported, scope):
    measure, byfold = paired.fitting.measure, paired.fitting._rows_for_fold
    selected = data.loc[data.race_id.isin(supported)]
    return {
        "pooled": measure(data, reference=CONTROL, arms=ARMS),
        "by_semester": {
            period["anchor"]: measure(
                byfold(data, period), reference=CONTROL, arms=ARMS
            )
            for period in windows
        },
        "by_calendar_year": {
            str(year): measure(rows, reference=CONTROL, arms=ARMS)
            for year, rows in data.groupby(data.race_date.str[:4])
        },
        "gated_only_vs_v21": measure(selected, reference=CONTROL, arms=ARMS),
        "gated_only_direction_vs_omit_direction": measure(
            selected, reference=GATE_ONLY, arms=(GATE_ONLY, CANDIDATE)
        ),
        "field_counts": scope,
    }


@threadpool_limits.wrap(limits=1)
def replay(output, released_sha):
    store = ArtifactStore(output.resolve())
    plan, eligible, policy, contract, spec, comparisons, pins = latest._register(store)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(Path(released.__file__).resolve())] = c.file_sha(released.__file__)
    read, table = flat.production._doc, flat.production._table
    earlier, receipts = [], {}
    for fold in plan["windows"][:-1]:
        stamp = fold["anchor"]
        receipt = read(store.root / stamp / "fit-receipt.json", "fit_sha", pins)
        c.require(
            receipt["period"] == fold
            and receipt["retained_v21_control_fit"] == comparisons[stamp][0]["fit_sha"]
            and receipt["registration_sha"] == plan["registration_sha"]
            and receipt["actual_specialist_booster_fits"] == 4
            and receipt["same_day_quote_mutation_bitwise_equal"],
            "DIRT_TURN_LATEST_SIGNED_EARLIER_SPECIALISTS",
        )
        earlier.append(
            table(
                store.root / stamp / "paired-forecasts.parquet",
                receipt["frozen_raw_tape_file_sha"],
                pins,
            )
        )
        receipts[stamp] = receipt
        for group in receipt["specialist_weights"].values():
            for key, sha in group.items():
                flat._checked_file(store.root / key, sha, pins)
    base, through, learning, target, source = latest._inputs(
        plan, eligible, policy, contract, pins
    )
    last = plan["windows"][-1]
    stamp = last["anchor"]
    control, _ = comparisons[stamp]
    learn, tune, census = latest._bands(base, through, learning, policy, last, control)
    local = read(store.root / stamp / "split-proof.json", "split_sha", pins)
    c.require(
        local["registration_sha"] == plan["registration_sha"]
        and local["period"] == last
        and local["gated_input"] == census,
        "DIRT_TURN_LATEST_LOCAL_JULY_SCOPE_REPRODUCED",
    )
    models, package = _july_models(
        plan, _gate_key_receipts(learn, tune), released_sha, pins
    )
    splits = latest._schema_and_splits(models, spec)
    c.require(
        splits == package["direction_feature_split_counts"],
        "DIRT_TURN_LATEST_JULY_FEATURE_USAGE",
    )
    cards = paired.fitting._rows_for_fold(target, last)
    july_scope = frozen._audit_race_counts(cards, frozen._gate(cards))
    c.require(july_scope == local["target_scope"], "DIRT_TURN_LATEST_JULY_TARGET_SCOPE")
    protocol = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "july_fit_sha": package["report_sha"],
            "independent_july_split_sha": local["split_sha"],
            "earlier_fit_shas": {
                fold: receipt["fit_sha"] for fold, receipt in receipts.items()
            },
            "annual_stock_certificates": plan[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "metrics": ["winner_nll", "top2_brier", "place_brier"],
            "sealed_before_combined_replay_or_candidate_scoring": True,
            "sources": dict(pins),
        },
        "protocol_sha",
    )
    store.write_json("replay-protocol.json", protocol)
    raw = flat._order(
        pd.concat([*earlier, latest._predict(cards, models)], ignore_index=True)
    )
    with patch.object(paired, "ARMS", ARMS), patch.object(paired, "CONTROL", CONTROL):
        corrected = paired._correct(raw, pins)
    supported = set(target.loc[frozen._gate(target), "race_id"])
    counts = {**source["target_gate"], "july": july_scope}
    metric_groups = {"raw": raw, "corrected": corrected}
    effects, scores, artifacts = {}, {}, {}
    for name, values in metric_groups.items():
        pd.testing.assert_frame_equal(
            values[KEYS], eligible, check_exact=True, check_dtype=False
        )
        nongated = values.loc[~values.race_id.isin(supported)]
        for comparator in (GATE_ONLY, CANDIDATE):
            np.testing.assert_array_equal(
                nongated[[f"{CONTROL}_{head}" for head in HEADS]],
                nongated[[f"{comparator}_{head}" for head in HEADS]],
            )
        newest = paired.fitting._rows_for_fold(values, last)
        change = (
            newest[[f"{CANDIDATE}_{head}" for head in HEADS]].to_numpy()
            - newest[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy()
        )
        affected = np.any(change != 0, axis=1)
        effects[name] = {
            "changed_fields": newest.loc[affected, "race_id"].nunique(),
            "changed_runners": int(affected.sum()),
            "maximum_probability_delta": float(np.max(np.abs(change))),
        }
        path = store.write_parquet(f"{name}.parquet", values)
        artifacts[path.name] = c.file_sha(path)
        scores[name] = _report_slices(values, plan["windows"], supported, counts)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "replay_protocol_sha": protocol["protocol_sha"],
                "evaluation_inputs": "signed_dated_JRDB_archive_reconstruction",
                "saved_morning_scores_used": False,
                "same_day_quote_mutation_bitwise_raw_and_corrected": True,
                "outside_gated_fields_bitwise_raw_and_corrected": True,
                "annual_stock_graph_v12_v13_bitwise": True,
                "frozen_asof_history_proof": source["causal_shift_probe"],
                "official_archive_coverage": plan["field_counts"],
                "earlier_real_fits": {
                    fold: receipt["fit_sha"] for fold, receipt in receipts.items()
                },
                "current_july_dated_release_fit_sha": package["report_sha"],
                "current_july_independent_key_equivalence": local["split_sha"],
                "current_july_directional_splits": splits,
                "current_july_historical_operational_effect": effects,
                "passes_both_pooled_3_head_point_gates": all(
                    max(value["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for value in scores.values()
                ),
                "scores": scores,
                "files": artifacts,
                "source_pins": pins,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=latest.OUT)
    cli.add_argument("--july-report-sha", required=True)
    args = cli.parse_args()
    print(replay(args.output, args.july_report_sha), flush=True)
