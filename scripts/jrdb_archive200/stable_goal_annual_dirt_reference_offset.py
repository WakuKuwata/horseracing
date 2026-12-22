"""Remove learned JRDB reference quotes while preserving their fixed rank offset."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_paid_set as protocol

c, flat, parent, fitting = protocol.c, protocol.flat, protocol.parent, protocol.fitting
KEYS, HEADS, LABELS = protocol.KEYS, protocol.HEADS, protocol.LABELS
OUT = protocol.OUT.with_name("stable-goal-annual-dirt-reference-offset-20261205-v1")
START, STOP = protocol.START, protocol.STOP
CURRENT, CANDIDATE, STOCK = (
    protocol.CURRENT,
    "jrdb_reference_offset_only",
    protocol.STOCK,
)
ARMS = (CURRENT, CANDIDATE)
REMOVED = ("ref_win", "ref_place")


def _gains(pins):
    modern = parent.earlier._models(pins)
    audit = {}
    for anchor in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"):
        parts = {}
        for name, (booster, spec) in modern[anchor].items():
            x = booster.feature_importance(importance_type="gain")
            names = booster.feature_name()
            ranks = {names[pos]: index for index, pos in enumerate(np.argsort(-x), 1)}
            c.require(
                all(col in names for col in REMOVED)
                and spec["reference_offset"] == 0.65
                and x.sum() > 0,
                "DIRT_OFFSET_MODERN_DUAL_REFERENCE_WITNESS",
            )
            parts[name] = {
                col: {
                    "share_of_total_gain": float(x[names.index(col)] / x.sum()),
                    "split_gain_rank": ranks[col],
                }
                for col in REMOVED
            }
        audit[anchor] = parts
    return audit


def _inputs(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            protocol,
            parent.train,
            parent.margin,
            parent.adopted,
            fitting,
            protocol.correction,
            protocol.correction_source,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    modern_gains = _gains(pins)
    schedule = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=schedule["flat_recipe"])[
        "flat"
    ]
    c.require(
        set(REMOVED) <= set(contract["numeric"])
        and set(REMOVED).isdisjoint(contract["categorical"])
        and not set(parent.ODDS_PROBES).intersection(
            contract["numeric"] + contract["categorical"]
        ),
        "DIRT_OFFSET_EXPECTED_FULL_CONTRACT",
    )
    reduced = {
        **contract,
        "numeric": [field for field in contract["numeric"] if field not in REMOVED],
    }
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "training_full.parquet"
    baseline_rows = table(fitting.OUT / name, source["files"][name], pins)
    rows = flat._order(baseline_rows.loc[baseline_rows.race_date.lt(STOP)])
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    protocol._file(teacher.parent, teacher.name, manifest["files"][teacher.name], pins)
    windows = [parent.train.period(date(2023, m, 1), schedule) for m in (1, 7)]
    references = protocol._reference_2023(windows, pins)
    prior, graph_plan, signed, weights = protocol._graph_sources(pins)
    targets = flat._join(
        signed[[*KEYS, *LABELS]],
        rows.loc[rows.track_code.eq(2)],
        [col for col in rows if col not in {*KEYS, *LABELS}],
    )
    registration = c.seal(
        {
            "hypothesis": "Learning separate splits from the two JRDB reference-odds columns may duplicate the fixed JRDB win-reference prior. Remove those learned predictors to test generalization under the same transparent prior.",
            "fixed_change": list(REMOVED),
            "unchanged_training_and_serving_offset": "Exactly .65 times race-mean-centered KYI ref_win, with existing missing-value handling. Same at dataset init, calibration, and inference.",
            "comparison": "Both control and ablation refit the existing pooled small-leaves and decisive result margin components per half-year, 50:50 blend, identical splits, trees, categories and calibration method.",
            "signed_development_feature_gain_diagnostics_only": modern_gains,
            "fixed_full_calendar_candidate_selection_blind": [START, STOP],
            "historical_reuse": "2023 was used previously for other hypotheses and the reference margin50 vintage; never used to select this fixed two-column dirt ablation.",
            "nearest_prior_comparison": "Compact turf specialist reference_offset_only tried an analogous feature split earlier. Flat foundation prior study altered offset strength without removing the features. Here both actual dirt margin50 components are refit.",
            "exact_holdout_keys": sorted(signed.race_id.unique()),
            "windows": windows,
            "fixed_graph_sha": prior["report_sha"],
            "stage_training_through": prior["chronology"]["2023"]["learn_last"],
            "same_day_jra_odds_prediction_input": False,
            "saved_morning_scored": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    shared_context = (
        schedule,
        contract,
        rows,
        targets,
        references,
        signed,
        graph_plan,
        weights,
    )
    return registration, shared_context, reduced, pins


def _refit(learn, tune, contract, anchor):
    return {
        parent.adopted.CONTROL: parent.train._fit_flat(learn, tune, contract, anchor),
        parent.adopted.MARGIN: parent.train._fit_flat(
            learn,
            tune,
            contract,
            anchor,
            objective=parent.margin._objective(
                learn, parent.margin.ARMS[parent.adopted.MARGIN]
            ),
        ),
    }


def _verify_offset_only(rows, models, base):
    place = rows.assign(ref_place=987.65)
    np.testing.assert_array_equal(protocol._predict(place, models), base)
    complete = rows.ref_win.notna().groupby(rows.race_id).transform("all")
    c.require(complete.any(), "DIRT_OFFSET_REFERENCE_COUNTERFACTUAL_CENSUS")
    change = np.where(complete, rows.horse_number.to_numpy(float) / 15.0, 0.0)
    win = rows.assign(ref_win=rows.ref_win.astype(float) + change)
    raw_offset = flat.refinement._offset(rows)
    modified_offset = flat.refinement._offset(win)
    centered = (
        change
        - pd.Series(change, index=rows.index)
        .groupby(rows.race_id)
        .transform("mean")
        .to_numpy()
    )
    np.testing.assert_allclose(
        modified_offset - raw_offset, 0.65 * centered, atol=5e-15, rtol=0
    )
    delta = base - protocol._predict(win, models)
    c.require(np.any(delta), "DIRT_OFFSET_REFERENCE_NOT_PRESENT")
    for model, spec in models.values():
        np.testing.assert_array_equal(
            model.predict(design_matrix(rows, spec), raw_score=True, num_threads=1),
            model.predict(design_matrix(win, spec), raw_score=True, num_threads=1),
        )
    return float(np.abs(delta).max())


def _part(store, plan, state, reduced, pins):
    schedule, contract, train, targets, previous, signed, _, _ = state
    tapes, receipts = [], {}
    for window in plan["windows"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            train, "flat", window, schedule, train.race_date.max()
        )
        learn = parent.margin._join_teacher(flat._order(learn), pins)
        tune = flat._order(tune)
        target = fitting._rows_for_fold(targets, window)
        original = {
            name: protocol._booster(paths) for name, paths in previous[stamp].items()
        }
        controls = _refit(learn, tune, contract, anchor)
        ablated = _refit(learn, tune, reduced, anchor)
        actual = protocol._predict(target, controls)
        candidate = protocol._predict(target, ablated)
        reference = protocol._predict(target, original)
        expected_names = [f"raw_{protocol.correction.CANDIDATE}_{h}" for h in HEADS]
        expected = flat._join(target[KEYS], signed, expected_names)[
            expected_names
        ].to_numpy(float)
        np.testing.assert_array_equal(reference, expected)
        np.testing.assert_array_equal(actual, reference)
        changed = _verify_offset_only(target, ablated, candidate)
        for parts, values in ((controls, actual), (ablated, candidate)):
            np.testing.assert_array_equal(
                protocol._predict(target.assign(**parent.ODDS_PROBES), parts), values
            )
            c.require(
                all(
                    model.num_trees() == original[n][0].num_trees()
                    and child["cat_maps"] == original[n][1]["cat_maps"]
                    and child["reference_offset"]
                    == original[n][1]["reference_offset"]
                    == 0.65
                    for n, (model, child) in parts.items()
                ),
                "DIRT_OFFSET_PAIRED_CONTROL_SETTINGS",
            )
        value = target[[*KEYS, *LABELS]].assign(
            **{
                f"{name}_{h}": numbers[:, i]
                for name, numbers in ((CURRENT, actual), (CANDIDATE, candidate))
                for i, h in enumerate(HEADS)
            }
        )
        tapes.append(value)
        files = {
            name: parent._weights_files(
                store,
                stamp,
                name,
                {role: ([model], spec) for role, (model, spec) in models.items()},
            )
            for name, models in ((CURRENT, controls), (CANDIDATE, ablated))
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": window,
                "learn_through": learn.race_date.max(),
                "tune_through": tune.race_date.max(),
                "matched_signed_refit_probability_bitwise": True,
                "ref_win_changes_only_the_offset": True,
                "ref_win_offset_probe_max_forecast_movement": changed,
                "ref_place_counterfactual_bitwise": True,
                "same_day_JRA_quotes_mutation_bitwise": True,
                "frozen_artifacts": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        print(stamp, "matched and offset-only foundations both refit", flush=True)
    result = flat._order(pd.concat(tapes, ignore_index=True))
    pd.testing.assert_frame_equal(
        result[[*KEYS, *LABELS]],
        signed[[*KEYS, *LABELS]],
        check_dtype=False,
        check_exact=True,
    )
    return result, receipts


def _replay(raw, state, pins):
    # Reuse the exact closure from the signed official-place experiment. Only
    # candidate column names are adapted; the same portfolio is never refit here.
    aliases = {f"{CANDIDATE}_{h}": f"{protocol.CANDIDATE}_{h}" for h in HEADS}
    result, gaps = protocol._correct(raw.rename(columns=aliases), state, pins)
    return result.rename(columns={value: key for key, value in aliases.items()}), gaps


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, state, reduced, pins = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _part(store, plan, state, reduced, pins)
    corrected, parity = _replay(raw, state, pins)
    scores = {
        "raw_vs_margin50": fitting.measure(raw, reference=CURRENT, arms=ARMS),
        "corrected_vs_margin50": fitting.measure(
            corrected, reference=CURRENT, arms=ARMS
        ),
        "corrected_vs_legacy_v16": fitting.measure(
            corrected, reference=STOCK, arms=ARMS
        ),
    }
    passes = all(
        all(delta < 0 for delta in scores[stage]["arms"][CANDIDATE]["delta"].values())
        for stage in ("raw_vs_margin50", "corrected_vs_margin50")
    )
    tapes = (
        store.write_parquet("2023-raw-predictions.parquet", raw),
        store.write_parquet("2023-corrected-predictions.parquet", corrected),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "official_hjc_candidate_blind_calendar": [START, STOP],
                "before_and_after_all_three_improved": passes,
                "scores": scores,
                "actual_refits": sum(
                    len(record["frozen_artifacts"]) * len(parent.adopted.COMPONENTS)
                    for record in fits.values()
                ),
                "first_candidate_only_fits": len(fits) * len(parent.adopted.COMPONENTS),
                "matched_correction_max_gaps": parity,
                "same_day_jra_quote_mutation_bitwise_raw_and_all_corrected": True,
                "ref_win_offset_counterfactual_verified": True,
                "ref_place_no_longer_changes_foundation_forecasts": True,
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in fits.items()
                },
                "saved_morning_evaluated_races": 0,
                "production_changed": False,
                "files": {path.name: c.file_sha(path) for path in tapes},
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
