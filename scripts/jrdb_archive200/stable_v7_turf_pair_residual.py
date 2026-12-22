"""Validate pair-relative JRDB turf features on the frozen v7 residual candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_feature_residual as previous

probe = previous.probe
common, KEYS = probe.common, probe.KEYS
SOURCE = probe.ROOT / "stable-v7-feature-residual-20261202-v1"
ANCHOR = "bb5f4716790db9f69f0db317b5d30e0e39b08e189b3fb0586fba746c8950c901"
PENALTIES = (0.015, 0.06, 0.24, 0.96, 3.84)
SHARES = (0.15, 0.3, 0.5, 0.75)
SPLITS = ("2024", "2025", "2026", "morning")
METRICS = probe.METRICS
INPUTS = (
    "distance", "venue_code", "frame", "age", "carried_weight", "previous_days_ago",
    "last5_runs", "form_surface_starts", "form_time_gap_km_mean3", "last5_best_clock",
    "form_last3f_frac_mean3", "form_finish_frac_mean3", "workout_relative_index",
    "form_early_pos_frac_mean3", "form_last_distance_gap", "course_surface_count",
    "form_finish_gain_frac_mean3",
)
PAIRS = ("adjacent_draw", "similar_pace", "similar_experience", "similar_speed")
CONTEXTS = (
    "pace_pressure", "distance_suitability", "career_maturity", "rest_workout",
    "venue_run_style", "field_size_pressure", "draw_weight",
)
FAMILIES = PAIRS + CONTEXTS + ("combined_pair", "combined_context", "all")


def _pin(path, sha, pins):
    common.require(common.file_sha(path) == sha, f"TURF_PAIR_SOURCE_CHANGED: {path}")
    pins[str(path)] = sha
    return path


def _source():
    pins = {}
    report = probe.roi._sealed(SOURCE / "report.json", "report_sha")
    pins[str(SOURCE / "report.json")] = common.file_sha(SOURCE / "report.json")

    def read(name):
        path = _pin(SOURCE / name, report["outputs"][name], pins)
        return json.loads(path.read_bytes())

    protocol, selection = read("protocol.json"), read("selection.json")
    common.require(
        common.sealed(protocol, "protocol_sha")["protocol_sha"] == report["protocol_sha"]
        and common.sealed(selection, "selection_sha")["selection_sha"] == report["selection_sha"]
        and selection["selected"]["turf"]["all"] == ANCHOR
        and protocol["target_odds_as_model_input"] is False,
        "TURF_PAIR_BASELINE_CHANGED",
    )
    rule = next(row for row in read("rules.json") if row["id"] == ANCHOR)
    coefficients = next(
        row for row in read("turf/coefficients.json")
        if all(row[k] == rule[k] for k in ("family", "penalty"))
    )
    dev = next(row for row in read("turf/2024-board.json") if row["id"] == ANCHOR)
    expected = {"2024": dev["prediction_sha"]}
    for split, result in report["surfaces"]["turf"]["periods"].items():
        expected[split] = next(row["prediction_sha"] for row in result["finalists"] if row["id"] == ANCHOR)
    return report, rule, np.asarray(coefficients["coefficients"]), expected, pins


def _files(pins):
    parents, parent_pins = previous._feature_inputs()
    pins.update(parent_pins)
    proof = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    pins[str(probe.INPUT / "report.json")] = common.file_sha(probe.INPUT / "report.json")
    hist = previous.forecast.dirt.t.HISTORY
    morning = previous.forecast.c.REPLAY.with_name("morning-features.parquet")
    cards = {source: pd.read_parquet(_pin(path, pins[str(path)], pins), columns=KEYS + list(INPUTS))
             for source, path in (("historical", hist), ("morning", morning))}
    for period in SPLITS:
        name = f"{period}/forecasts.parquet"
        _pin(probe.INPUT / name, proof["outputs"][name], pins)
    return parents, cards, proof["release_sha"]


def _relative(panel, values):
    observed = np.isfinite(values)
    total = np.add.reduceat(np.where(observed, values, 0), panel.starts, axis=0)
    known = np.maximum(np.add.reduceat(observed, panel.starts, axis=0), 1)
    centered = np.where(observed, values - (total / known)[panel.races], 0)
    var = np.add.reduceat(centered ** 2, panel.starts, axis=0) / known
    return np.clip(centered / np.maximum(np.sqrt(var[panel.races]), 1e-8), -3, 3)


def _pair_differences(panel, draw, early, career, clock, signals):
    """Contrast each horse with rivals weighted by proximity on the chosen dimension."""
    differences = {name: np.full_like(signals, np.nan) for name in PAIRS}
    for size, keys in panel.rows_by_size.items():
        keep = ~np.eye(size, dtype=bool)[None]
        draw_gap = np.abs(draw[keys][:, :, None] - draw[keys][:, None, :])

        def local(axis, width):
            values = axis[keys]
            gap = (values[:, :, None] - values[:, None, :]) / width
            return np.where(np.isfinite(gap), np.exp(-0.5 * gap ** 2), 0)

        weights = {
            "adjacent_draw": np.where(draw_gap <= 2, 1.0 / (1 + draw_gap), 0),
            "similar_pace": local(early, 0.20),
            "similar_experience": local(career, 1.50),
            "similar_speed": local(clock, 0.75),
        }
        sample = signals[keys]
        known = np.isfinite(sample)
        clean = np.where(known, sample, 0)
        for name, weight in weights.items():
            weight *= keep
            available = weight @ known
            local_mean = np.divide(weight @ clean, available, out=np.full_like(sample, np.nan), where=available >= 0.25)
            differences[name][keys] = sample - local_mean
    return {k: _relative(panel, values) for k, values in differences.items()}


def _design(panel, data):
    rows = panel.rows[KEYS].merge(data.assign(present=True), on=KEYS, how="left", validate="one_to_one")
    common.require(rows.present.notna().all(), "TURF_PAIR_CARD_MISSING")
    raw = {name: rows[name].to_numpy(float, na_value=np.nan) for name in INPUTS}
    runners = panel.sizes[panel.races]
    draw = rows.horse_number.to_numpy(float)
    distance, venue = raw["distance"], raw["venue_code"]
    age, career = raw["age"], raw["last5_runs"]
    early = raw["form_early_pos_frac_mean3"]
    clock = raw["form_time_gap_km_mean3"]
    common.require(np.isfinite(distance).all() and np.isfinite(venue).all(), "TURF_PAIR_COURSE_MISSING")

    def z(*values):
        return _relative(panel, np.column_stack(values))

    signals = np.column_stack([
        -clock, -raw["last5_best_clock"], -raw["form_last3f_frac_mean3"],
        -raw["form_finish_frac_mean3"], raw["workout_relative_index"], raw["form_finish_gain_frac_mean3"],
    ])
    ability = _relative(panel, signals)
    form = ability[:, [0, 2, 3]]
    designs = _pair_differences(panel, draw, early, career, clock, signals)
    pace, weight, frame = z(-early, raw["carried_weight"], raw["frame"]).T
    fit = z(-raw["form_last_distance_gap"], raw["course_surface_count"], raw["form_surface_starts"])
    novice = np.where(np.isfinite(career), (career <= 2).astype(float), 0.5)
    long_rest = np.clip(np.nan_to_num(raw["previous_days_ago"], nan=42.0) / 90, 0, 2)
    front = np.isfinite(early) & (early < 0.3)
    pace_support = np.add.reduceat(np.isfinite(early), panel.starts)
    pressure = (np.add.reduceat(front, panel.starts) / np.maximum(pace_support, 1))[panel.races]
    known_pace = pace_support[panel.races] >= 4
    near_pressure = np.where(known_pace, pressure - 0.33, 0)
    sizes = (runners - 13) / 5
    route = np.clip((distance - 1800) / 700, -1, 1)
    designs.update({
        "pace_pressure": np.column_stack([form * near_pressure[:, None], pace * near_pressure, frame * pace * near_pressure]),
        "distance_suitability": np.column_stack([fit * route[:, None], form * route[:, None], fit * form]),
        "career_maturity": np.column_stack([form * (novice - 0.5)[:, None], (age <= 3) * pace, z(career, age)]),
        "rest_workout": np.column_stack([ability[:, 4] * long_rest, form * (long_rest - 0.5)[:, None], ability[:, 4] * novice]),
        "venue_run_style": np.column_stack([np.column_stack([frame, pace, ability[:, 2]]) * (venue == v)[:, None] for v in np.unique(range(1, 11))]),
        "field_size_pressure": np.column_stack([form * sizes[:, None], pace * sizes, frame * sizes, near_pressure * sizes * pace]),
        "draw_weight": np.column_stack([frame * pace, frame * weight, weight * pace, weight * route, weight * (novice - 0.5), frame * (1 - novice)]),
    })
    designs["combined_pair"] = np.column_stack([designs[name] for name in PAIRS])
    designs["combined_context"] = np.column_stack([designs[name] for name in CONTEXTS])
    designs["all"] = np.column_stack([designs["combined_pair"], designs["combined_context"]])
    common.require(all(np.isfinite(x).all() for x in designs.values()), "TURF_PAIR_DESIGN_INVALID")
    return designs


def _score(panel, v7, values, detail):
    events = probe.accuracy._events(panel.rows, values, panel.labels)
    metrics = probe.accuracy._summarize(events)

    def delta(reference):
        base = probe.accuracy._summarize(reference.base)
        return {k: metrics[k] - base[k] for k in METRICS}

    result = {
        "delta_anchor": delta(panel), "delta_v7": delta(v7),
        "losses": {k: metrics[k] for k in METRICS},
        "prediction_sha": hashlib.sha256(values.round(12).tobytes()).hexdigest(),
    }
    if detail:
        result["paired_day95_anchor"] = probe.accuracy._day_bounds(events, panel.base, panel.days)
        result["paired_day95_v7"] = probe.accuracy._day_bounds(events, v7.base, panel.days)
        result["leave_one_day_out_improves_three_vs_anchor"] = sum(
            all((events[k][0] - panel.base[k][0])[panel.days != day].sum() < 0 for k in METRICS)
            for day in np.unique(panel.days)
        )
    return result


def _evaluate(panel, v7, design, fitted, trials, detail=False):
    cache, results = {}, {}
    for trial in trials:
        id_ = trial["id"]
        key = trial["family"], trial["penalty"]
        if key not in cache:
            cache[key] = panel._balanced(design[key[0]] @ fitted[key])
        values = panel.p + trial["share"] * (cache[key] - panel.p)
        panel.check(values)
        results[id_] = _score(panel, v7, values, detail)
    return results


def run(output):
    store = ArtifactStore(output.resolve())
    parent, anchor_rule, anchor_coefficients, expected, pins = _source()
    parents, cards, release_sha = _files(pins)
    for file in (Path(__file__), Path(previous.__file__), Path(probe.__file__)):
        pins[str(file)] = common.file_sha(file)
    book = []
    for family, penalty, share in product(FAMILIES, PENALTIES, SHARES):
        rule = {"family": family, "penalty": penalty, "share": share}
        book.append({**rule, "id": common.digest(rule)})
    protocol = common.seal({
        "v7_release_sha": release_sha, "frozen_anchor": ANCHOR, "parent_report_sha": parent["report_sha"],
        "source_pins": pins, "predictor_allowlist": list(INPUTS), "target_odds_as_model_input": False,
        "fit": "2024 only. Ridge multinomial likelihood relative to the frozen 2023-trained candidate.",
        "selection": "2025 minimax relative loss change against the frozen candidate; one per family and one overall.",
        "replay": "2026 December study archives and pre-race morning feature replay from November. Both are existing assessment sets.",
        "projection": "Rank-category normalization maintains one winner, second, and third per race.",
        "candidates": book,
    }, "protocol_sha")
    store.write_json("protocol.json", protocol)
    originals = {period: panel for (surface, period), panel in probe._prepared() if surface == "turf"}

    def prepare(period):
        v7 = originals[period]
        src = "morning" if period == "morning" else "historical"
        columns = previous._design(v7, parents[src])[anchor_rule["family"]]
        p = v7.p + anchor_rule["share"] * (v7._balanced(columns @ anchor_coefficients) - v7.p)
        common.require(hashlib.sha256(p.round(12).tobytes()).hexdigest() == expected[period],
                       f"TURF_PAIR_PARENT_REPRODUCTION_FAILED: {period}")
        frozen = probe.Panel(v7.rows.assign(**dict(zip(probe.HEADS, p.T, strict=True))))
        return frozen, v7, _design(frozen, cards[src])

    development, _, fit_design = prepare("2024")
    combinations = tuple(product(FAMILIES, PENALTIES))
    fitted = {(family, penalty): previous._fit(development, fit_design[family], penalty)
              for family, penalty in combinations}
    store.write_json("coefficients.json", [dict(family=family, penalty=penalty, coefficients=c.tolist())
                                           for (family, penalty), c in fitted.items()])
    print(f"2024: {len(combinations)} fitted residuals, {len(development.sizes)} races", flush=True)
    selection_panel, v7, selection_design = prepare("2025")
    screening = _evaluate(selection_panel, v7, selection_design, fitted, book)
    baseline = probe.accuracy._summarize(selection_panel.base)
    unique = len({trial["prediction_sha"] for trial in screening.values()})
    store.write_json("screening.json", {"races": len(selection_panel.sizes), "anchor": baseline,
                                        "distinct_forecasts": unique, "trials": screening})

    def order(rule):
        scores = screening[rule["id"]]["delta_anchor"]
        scaled = [scores[k] / baseline[k] for k in METRICS]
        return max(scaled), sum(scaled), rule["id"]

    nominees = {family: min((r for r in book if r["family"] == family), key=order) for family in FAMILIES}
    chosen = min(nominees.values(), key=order)
    selection = common.seal({"protocol_sha": protocol["protocol_sha"], "by_family": nominees, "overall": chosen}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"2025: {unique} distinct trials, fixed {chosen['id'][:12]}", flush=True)
    results = {}
    for period in SPLITS[2:]:
        panel, v7, design = prepare(period)
        metrics = _evaluate(panel, v7, design, fitted, nominees.values(), detail=True)
        results[period] = {"races": len(panel.sizes), "days": len(np.unique(panel.days)), "finalists": metrics}
        print(f"{period}: {len(panel.sizes)} races, {len(metrics)} frozen trials", flush=True)
    return store.write_json("report.json", common.seal({
        "protocol_sha": protocol["protocol_sha"], "selection_sha": selection["selection_sha"],
        "v7_release_sha": release_sha, "frozen_anchor": ANCHOR, "true_future_holdout": False,
        "trials": len(book), "actual_fits": len(fitted), "distinct_forecasts": unique,
        "primary": chosen, "results": results,
        "all_replays_improve_three_vs_anchor_and_v7": [r["id"] for r in nominees.values() if all(
            max(period["finalists"][r["id"]][key].values()) < 0 for period in results.values()
            for key in ("delta_anchor", "delta_v7")
        )],
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
