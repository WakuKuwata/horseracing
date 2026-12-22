"""Confirm the deployed v24 exposure recipe on the frozen entire 2021 dirt cohort."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_turn_specialist_2021 as frozen
from . import stable_goal_annual_dirt_v23_documented_exposure as gate
from . import stable_goal_annual_dirt_v23_documented_exposure_2022 as latest_check
from . import stable_goal_annual_dirt_v23_preparation_latest as shared


c, flat, peer, fitting = frozen.c, frozen.flat, frozen.peer, frozen.fitting
KEYS, LABELS, HEADS = frozen.KEYS, frozen.LABELS, frozen.HEADS
CONTROL, CANDIDATE = ARMS = ("dated_frozen_v23", "dated_v24_confirmed_exposure")
OUT = frozen.OUT.with_name("stable-goal-annual-dirt-v24-exposure-2021-20261205-v1")
DIR_2021 = "0078d0821cf4922804e60315901c03e611f04c49699fc3b5a96de46835362219"
V24_RELEASE = "0305cfbf6be65c063a868ecdc8e2f06313301256e23cf95158efe7dd05ed0ba4"


def _weights(receipt, stamp, pins):
    files = {}
    for arm in (frozen.CONTROL, frozen.CANDIDATE):
        roles = {}
        for group in peer.parent.adopted.COMPONENTS:
            prefix = f"fits/{stamp}/{arm}/{group}"
            model, spec = (
                flat._checked_file(frozen.OUT / key, receipt["files"][arm][key], pins)
                for key in (f"{prefix}/stage-1.txt", f"{prefix}/model-inputs.json")
            )
            roles[group] = model, c.read(spec)
        files[arm] = roles
    return files


def _register(store):
    with TemporaryDirectory(prefix="jrdb-2021-deployed-v24-") as scratch:
        context = frozen._inputs(ArtifactStore(Path(scratch)))
    previous, _, hold, *_, spec, pins = context
    for module in (
        __file__,
        frozen.__file__,
        gate.__file__,
        latest_check.__file__,
        shared.__file__,
    ):
        code = Path(module).resolve()
        pins[str(code)] = c.file_sha(code)
    read, table = flat.production._doc, flat.production._table
    official = read(frozen.OUT / "report.json", "report_sha", pins)
    frozen_plan = read(frozen.OUT / "registration.json", "registration_sha", pins)
    deployed_recipe = read(gate.OUT / "registration.json", "registration_sha", pins)
    recent = read(gate.OUT / "report.json", "report_sha", pins)
    earlier = read(latest_check.OUT / "report.json", "report_sha", pins)
    release = read(
        c.ROOT
        / "artifacts/source-exclusive180/stable-forecast/releases/jrdb-stable-pl-flat-annual-exposure-specialist-v24/manifest.json",
        "release_sha",
        pins,
    )
    c.require(
        release["release_sha"] == V24_RELEASE
        and release["dirt_foundation"]["archive_report_sha"]
        == recent["report_sha"]
        == latest_check.LATEST_SHA
        and release["dirt_foundation"]["independent_annual_recheck_sha"]
        == earlier["report_sha"]
        and release["target_market_prices_used"] is False
        and recent["registration_sha"] == deployed_recipe["registration_sha"]
        and deployed_recipe["source_pins"][str(Path(gate.__file__).resolve())]
        == c.file_sha(gate.__file__)
        and recent["v23_direction_expert_preserved"]
        and not deployed_recipe["new_predictor_columns"]
        and deployed_recipe["share"] == gate.MIX == frozen.SHARE == 0.25
        and official["report_sha"] == DIR_2021
        and official["registration_sha"]
        == frozen_plan["registration_sha"]
        == previous["registration_sha"]
        and previous["fixed_2021_full_year"] == ["2021-01-01", "2022-01-01"]
        and hold.race_id.nunique() == 1626
        and len(hold) == 23021,
        "DIRT_V24_2021_EXPOSURE_FIXED_EXACT_PREDECESSORS",
    )
    exact = {
        side: table(
            frozen.OUT / f"{side}.parquet", official["files"][f"{side}.parquet"], pins
        )
        for side in ("raw", "corrected")
    }
    for frame in exact.values():
        pd.testing.assert_frame_equal(
            hold[[*KEYS, *LABELS]],
            frame[[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
    experts = {}
    for window in previous["chronological_windows"]:
        stamp = window["anchor"]
        receipt = read(frozen.OUT / "fits" / stamp / "receipt.json", "fit_sha", pins)
        c.require(
            receipt["fit_sha"] == official["fit_receipts"][stamp]
            and receipt["registration_sha"] == previous["registration_sha"]
            and receipt["period"] == window
            and receipt["actual_tree_fits"] == 6,
            "DIRT_V24_2021_EXPOSURE_EXACT_EXISTING_FITS",
        )
        experts[stamp] = _weights(receipt, stamp, pins)
        for arm, fitted in experts[stamp].items():
            expected = [
                *spec["numeric"],
                *(frozen.turn.FEATURES if arm == frozen.CANDIDATE else ()),
            ]
            c.require(
                all(
                    layout["numeric"] == expected
                    and layout["categorical"] == spec["categorical"]
                    and layout["reference_offset"] == 0.65
                    for _, layout in fitted.values()
                ),
                "DIRT_V24_2021_EXPOSURE_SAME_MODEL_CONTRACT",
            )
    gate.assert_structural()
    maiden = (hold.age.eq(2) & hold.joken_code.eq("A3")).fillna(False)
    all_two_maiden = maiden.groupby(hold.race_id, sort=False).transform("all")
    july = hold.race_date.ge("2021-07-01")
    plan = c.seal(
        {
            "fixed_primary": list(ARMS),
            "frozen_official_roster": previous["fixed_2021_fields"],
            "whole_2021_inclusive_exclusive": list(previous["fixed_2021_full_year"]),
            "v24_public_release_recipe_only": release["release_sha"],
            "exact_existing_2021_v23_control": official["report_sha"],
            "fixed_existing_v21_directional_receipts": official["fit_receipts"],
            "exact_existing_2021_graph": previous["fixed_2021_graph_sha"],
            "frozen_exposure_rule": deployed_recipe["scoring_rule"],
            "frozen_local_training": deployed_recipe["training_rule"],
            "frozen_share": gate.MIX,
            "true_new_learner_fits_planned": 4,
            "windows": previous["chronological_windows"],
            "prior_use": "2021 assessed other hypotheses, including fixed direction specialist. The deployed confirmed-exposure rule had never been scored or selected on this annual panel. The two other annual reports are independent sources for identifying the diagnostic subgroup, not for altering the rule.",
            "prespecified_July_vintage_and_July_vintage_all_2yo_maiden": {
                "definition": "July–December 2021 as the second chronological model; subcohort all declared starter inputs have registered age 2 and archived JRDB joken_code A3 (maiden) on the same exact official whole fields.",
                "specific_maiden_fields": sorted(
                    hold.loc[july & all_two_maiden, "race_id"].unique()
                ),
                "diagnostic_only": True,
            },
            "target_day_jra_odds_in_predictors": False,
            "saved_morning_scores_used": False,
            "source_pins_before_candidate_fitting": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, context, exact, experts


def _mix(cards, exact, direction, novice):
    current = shared._proba(cards, exact).copy()
    established, new = (
        func(cards).to_numpy(bool) for func in (frozen._gate, gate.applies)
    )
    c.require(not (established & new).any(), "DIRT_V24_2021_EXPOSURE_DISJOINT_GATES")
    if established.any():
        specialist = shared._proba(flat._order(cards.loc[established]), direction)
        current[established] = (1 - gate.MIX) * current[
            established
        ] + gate.MIX * specialist
    mixed = current.copy()
    if new.any():
        mixed[new] = (1 - gate.MIX) * current[new] + gate.MIX * shared._proba(
            flat._order(cards.loc[new]), novice
        )
    np.testing.assert_array_equal(current[~new], mixed[~new])
    return cards[[*KEYS, *LABELS]].assign(
        **{
            f"{side}_{head}": matrix[:, i]
            for side, matrix in zip(ARMS, (current, mixed), strict=True)
            for i, head in enumerate(HEADS)
        }
    )


def _fit(store, plan, context, exact, experts):
    _, train, hold, people, clocks, directions, _, config, spec, pins = context
    train, hold = (
        frozen._project(frame, people, clocks, directions) for frame in (train, hold)
    )
    all_rows, receipt, active = [], {}, []
    for period in plan["windows"]:
        stamp = period["anchor"]
        learn, tune = frozen.parent.train._split(
            train, "flat", period, config, train.race_date.max()
        )
        local_learn, local_tune = (
            flat._order(rows.loc[gate.novice_fields(rows)]) for rows in (learn, tune)
        )
        c.require(
            not local_learn.empty
            and not local_tune.empty
            and local_learn.race_date.max() < local_tune.race_date.min()
            and local_tune.race_date.max() <= period["results_through"],
            "DIRT_V24_2021_EXPOSURE_REAL_SAME_CALIBRATION_CHRONOLOGY",
        )
        dated = peer._fit_components(
            local_learn, local_tune, spec, date.fromisoformat(stamp), pins
        )
        models = [
            latest_check.latest._models(experts[stamp][arm])
            for arm in (frozen.CONTROL, frozen.CANDIDATE)
        ]
        for role, (tree, layout) in dated.items():
            old, contract = models[0][role]
            c.require(
                tree.current_iteration() == old.current_iteration()
                and all(
                    layout[k] == contract[k]
                    for k in ("numeric", "categorical", "reference_offset")
                ),
                "DIRT_V24_2021_EXPOSURE_ONLY_SAME_GATE_TRAINING_ROWS",
            )
        cards = fitting._rows_for_fold(hold, period)
        flags = gate.applies(cards)
        forecast = _mix(cards, *models, dated)
        poison = cards.assign(**frozen.parent.ODDS_PROBES)
        pd.testing.assert_series_equal(flags, gate.applies(poison), check_exact=True)
        pd.testing.assert_frame_equal(
            forecast, _mix(poison, *models, dated), check_exact=True
        )
        _parity(forecast, fitting._rows_for_fold(exact["raw"], period))
        files = frozen.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {name: ([tree], contract) for name, (tree, contract) in dated.items()},
        )
        state = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "chronological_period": period,
                "actual_exposure_fits": len(dated),
                "frozen_control_raw_bitwise": True,
                "train_races": local_learn.race_id.nunique(),
                "tune_races": local_tune.race_id.nunique(),
                "evaluation_gated_races": cards.loc[flags, "race_id"].nunique(),
                "train_last_date": local_learn.race_date.max(),
                "tune_last_date": local_tune.race_date.max(),
                "weights": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", state)
        all_rows.append(forecast)
        active.extend(cards.loc[flags, "race_id"].unique())
        receipt[stamp] = state["fit_sha"]
        print(
            stamp,
            "two frozen-rule-only 2021 novice expert fits with exact signed v23 control",
            flush=True,
        )
    return (
        flat._order(pd.concat(all_rows, ignore_index=True)),
        sorted(set(active)),
        receipt,
    )


def _parity(frame, original):
    columns = [*KEYS, *LABELS]
    renamed = {f"{frozen.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS}
    compare = [*columns, *renamed.values()]
    pd.testing.assert_frame_equal(
        frame[compare],
        original.rename(columns=renamed)[compare],
        check_exact=True,
        check_dtype=False,
    )


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, context, exact, specialists = _register(store)
    if register_only:
        return store.root / "registration.json"
    raw, active, receipts = _fit(store, plan, context, exact, specialists)
    with patch.multiple(frozen, ARMS=ARMS, CONTROL=CONTROL):
        corrected = frozen._correct(
            raw, {"fixed_2021_gated_fields": active}, context[6]
        )
    _parity(corrected, exact["corrected"])
    result, files = {}, {}
    maiden = plan["prespecified_July_vintage_and_July_vintage_all_2yo_maiden"][
        "specific_maiden_fields"
    ]
    for stage, panel in (("raw", raw), ("corrected", corrected)):
        chosen = panel.race_id.isin(active)
        masks = {
            "whole_official": np.ones(len(panel), dtype=bool),
            "active_exposure": chosen,
            "July_vintage_all": panel.race_date.ge("2021-07-01"),
            "July_vintage_all_2yo_maiden": panel.race_id.isin(maiden),
            "July_vintage_active_2yo_maiden": panel.race_id.isin(maiden) & chosen,
        }
        result[stage] = {
            name: fitting.measure(panel.loc[mask], reference=CONTROL, arms=ARMS)
            if mask.any()
            else {"races": 0, "runners": 0, "scores": None}
            for name, mask in masks.items()
        }
        file = store.write_parquet(f"{stage}.parquet", panel)
        files[file.name] = c.file_sha(file)
    primary = all(
        max(details["whole_official"]["arms"][CANDIDATE]["delta"].values()) < 0
        for details in result.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "frozen_v24_recipe_and_mixture_share_unchanged": True,
                "actual_new_exposure_expert_fits": 2 * len(receipts),
                "old_v21_cores_and_directional_models_refit": 0,
                "primary_2021_both_stages_all_losses_improved": primary,
                "scores": result,
                "fit_receipts": receipts,
                "files": files,
                "v23_incumbent_raw_corrected_bitwise": True,
                "all_correction_and_raw_odds_mutations_bitwise": True,
                "active_race_ids": active,
                "source_pins": dict(context[-1]),
                "saved_morning_scored": False,
                "public_changed": False,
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
