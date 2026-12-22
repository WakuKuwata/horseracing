"""Restore the complete 2023 paired field scope using frozen annual coefficients."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_finish_margin_2023_replay as raw_2023
from . import stable_goal_annual_dirt_graph as prior

sources, p, c, audit = prior.sources, prior.p, prior.c, prior.audit
YEAR = "2023"
OUT = prior.OUT.with_name("stable-goal-annual-dirt-graph-full-20261205-v2")
ARMS = {prior.CONTROL: "control.parquet", prior.CANDIDATE: "decisive_result_weight_half.parquet"}


def _raw_source(pins):
    signed = audit._sealed(raw_2023.OUT / "report.json", "report_sha", pins)
    registration = audit._sealed(raw_2023.OUT / "registration.json", "registration_sha", pins)
    c.require(
        signed["registration_sha"] == registration["registration_sha"]
        and registration["recipes"]["decisive_result_weight_half"] == {"control": 0.5, "decisive_result_weight": 0.5}
        and registration["same_day_jra_odds"] is False
        and all(item["results_through"] < item["anchor"] for item in registration["anchors"]),
        "ANNUAL_DIRT_FULL_2023_FROZEN_SOURCE",
    )
    return {
        arm: sources._archive(raw_2023.OUT / file, signed["predictions_sha"][file], pins)
        for arm, file in ARMS.items()
    }, signed, registration


def _project_2023(panel, cards, global_, tapes, old, weights, opponent, formal, reference):
    partial = p.Panel(old.assign(**{h: old[f"v7_stock_{h}"] for h in p.HEADS}))
    other = panel.rows[[*p.KEYS, *p.forecast.LABELS]].copy()
    models = {name: sources.align(panel, tape, p.HEADS) for name, tape in tapes.items()}
    c.require(
        all(len(tape) == len(panel.rows) for tape in tapes.values())
        and panel.rows.race_id.nunique() == 1561,
        "ANNUAL_DIRT_FULL_2023_OFFICIAL_ROSTER",
    )
    for name, tape in tapes.items():
        from_prior_source = sources.align(partial, tape, p.HEADS)
        np.testing.assert_array_equal(from_prior_source, partial.rows[[f"raw_{name}_{h}" for h in p.HEADS]].to_numpy(float))
    incident = prior.incident.EXPECTED_RULE
    term = tuple(incident[k] for k in ("family", "penalty", "mode"))
    coefficients = prior.Correction(
        np.asarray(weights["draw"]), np.asarray(weights["pace"]),
        np.asarray(weights["opponent"]), {term: np.asarray(weights["incident"])},
    )
    stock = prior.apply(panel, cards, opponent, formal, coefficients)
    stock_parity = prior._check_parity(panel, stock, reference)
    prior._append(other, "raw_stock_global", global_)
    prior._append(other, "v7_stock", panel.p)
    prior._append(other, "corrected_stock", stock["v13"])
    for name, inputs in models.items():
        arm = prior.replace_global(panel, cards, global_, inputs)
        stages = prior.apply(arm, cards, opponent, formal, coefficients)
        poisoned = cards.assign(**prior.modern.parent.ODDS_PROBES)
        altered = prior.apply(arm, poisoned, opponent, formal, coefficients)
        for stage, matrix in stages.items():
            np.testing.assert_array_equal(altered[stage], matrix)
        prior._append(other, f"raw_{name}", inputs)
        prior._append(other, f"v7_{name}", arm.p)
        for stage, vector in stages.items():
            prior._append(other, f"{stage}_{name}", vector)
    overlap = old.merge(other, on=p.KEYS, validate="one_to_one", suffixes=("_old", "_filled"))
    c.require(len(overlap) == len(old), "ANNUAL_DIRT_FULL_2023_MISSING_ORIGINAL_KEYS")
    differences = {}
    for name in old.columns.difference(p.KEYS):
        left, right = (overlap[f"{name}_{suffix}"].to_numpy() for suffix in ("old", "filled"))
        stage = name.split("_", 1)[0]
        if stage in prior.STAGES:
            # Balanced rank transport stops by whole batch of the same field
            # size. The larger cohort can continue an extra iteration.
            np.testing.assert_allclose(left, right, atol=1e-12, rtol=0)
            differences[name] = float(np.max(np.abs(left - right)))
        else:
            np.testing.assert_array_equal(left, right)
    return other, stock_parity, differences


def _compare_all(whole):
    routes = {
        "raw_margin_vs_small": (f"raw_{prior.CONTROL}", f"raw_{prior.CANDIDATE}"),
        "corrected_margin_vs_small": (f"v13_{prior.CONTROL}", f"v13_{prior.CANDIDATE}"),
        "corrected_margin_vs_stock": ("corrected_stock", f"v13_{prior.CANDIDATE}"),
        "corrected_small_vs_stock": ("corrected_stock", f"v13_{prior.CONTROL}"),
    }
    tables = {name: [] for name in routes}
    for year, rows in whole.groupby(whole.race_date.str[:4], sort=True):
        panel = p.Panel(rows.assign(**{h: rows[f"v7_stock_{h}"] for h in p.HEADS}))
        for name, (left, right) in routes.items():
            control = panel.rows[[f"{left}_{h}" for h in p.HEADS]].to_numpy(float)
            candidate = panel.rows[[f"{right}_{h}" for h in p.HEADS]].to_numpy(float)
            tables[name].append(prior._compare(panel, control, candidate, year))
    return prior._scores({name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()})


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = sources.code_pins(Path(prior.__file__))
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    old = audit._sealed(prior.OUT / "report.json", "report_sha", pins)
    old_plan = audit._sealed(prior.OUT / "registration.json", "registration_sha", pins)
    c.require(old["registration_sha"] == old_plan["registration_sha"], "ANNUAL_DIRT_FULL_2023_PARENT")
    coefficients = prior.OUT / "coefficients.json"
    c.require(c.file_sha(coefficients) == old["files"][coefficients.name], "ANNUAL_DIRT_FULL_2023_COEFFICIENTS")
    pins[str(coefficients)] = old["files"][coefficients.name]
    raw, raw_doc, raw_plan = _raw_source(pins)
    before = sources._archive(prior.OUT / "predictions.parquet", old["files"]["predictions.parquet"], pins)
    panels, cards, _ = sources.anchors(pins, prior.YEARS, prior.CUTOFF)
    global_tape = sources.globals_(panels, pins, (YEAR,))[YEAR]
    ref, _ = sources.references(pins, prior.CUTOFF)
    opponent, formal, proof = sources.corrections(pins)
    c.require(proof == old_plan["correction_sources"], "ANNUAL_DIRT_FULL_2023_CORRECTION_INPUTS_CHANGED")
    store = ArtifactStore(output.resolve())
    registration = c.seal(
        {
            "source_report_sha": old["report_sha"], "full_2023_raw_report_sha": raw_doc["report_sha"],
            "raw_2023_plan_sha": raw_plan["registration_sha"], "coefficient_source_sha": c.file_sha(coefficients),
            "coverage_extension_only": True, "not_refit": True, "same_day_market_predictor": False,
            "common_rows_correction_absolute_tolerance": 1e-12,
            "saved_morning_used": False, "stop_inclusive": prior.CUTOFF, "pins": pins,
        }, "registration_sha",
    )
    store.write_json("registration.json", registration)
    panel = panels[YEAR]
    previous_rows = before.loc[before.race_date.str.startswith(YEAR)]
    global_ = sources.align(panel, global_tape, p.HEADS)
    complete, parity, differences = _project_2023(panel, cards, global_, raw, previous_rows, c.read(coefficients)[YEAR], opponent, formal, ref)
    combined = pd.concat([before.loc[~before.race_date.str.startswith(YEAR)], complete], ignore_index=True)
    combined = combined.sort_values([*p.KEYS[:2], "horse_number"], kind="stable").reset_index(drop=True)
    output = store.write_parquet("predictions.parquet", combined)
    stats = _compare_all(combined)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"], "compared_races": combined.race_id.nunique(),
            "additional_races": len(panel.sizes) - previous_rows.race_id.nunique(),
            "raw_and_stock_overlap_bitwise": True, "full_2023_stock_v12_v13": parity,
            "corrected_candidate_overlap_max_abs": differences,
            "quote_mutation_additional_races_bitwise": True, "chronology": old["chronology"],
            "scores": stats, "saved_morning_used": False, "public_release_changed": False,
            "historical_native_emission": False, "predictions_sha": c.file_sha(output),
        }, "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
