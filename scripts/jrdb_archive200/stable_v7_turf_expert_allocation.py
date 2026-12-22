"""Allocate frozen odds-free turf forecasters by pre-race field context."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_probability_reliability as reliability

probe, common, roi, KEYS = reliability.probe, reliability.common, reliability.roi, reliability.KEYS
prior, residual = reliability.previous, reliability.residual
SOURCE = probe.ROOT / "stable-v7-probability-reliability-20261202-v1"
EARLY = probe.ROOT / "stable-v7-reliability-2022-20261202-v1"
ANCHOR = "641687d23b1634b9980397d669901221b9186785fc27fb07de0b5688e6e8a947"
METRICS = probe.METRICS
POOLS = ("parents", "branches", "all")
PENALTIES = (0.002, 0.01, 0.04)
SHARES = (0.25, 0.50, 1.0)
GATES = ("global", "distance", "size", "venue", "disagreement", "form_coverage",
         "distance_size", "distance_disagreement", "distance_form", "venue_distance")
MIN_FIELDS = 48
MIN_DAYS = 12


def _hash(values):
    return hashlib.sha256(values.round(12).tobytes()).hexdigest()


def _source(pins):
    report = roi._sealed(SOURCE / "report.json", "report_sha")
    early = roi._sealed(EARLY / "report.json", "report_sha")
    pins.update({str(p): common.file_sha(p) for p in (SOURCE / "report.json", EARLY / "report.json")})

    def read(folder, record, name):
        path = roi._pinned(folder, record, name)
        pins[str(path)] = common.file_sha(path)
        return path

    selection = roi._sealed(read(SOURCE, report, "selection.json"), "selection_sha")
    reg = roi._sealed(read(SOURCE, report, "registration.json"), "registration_sha")
    rules = selection["rules"]["turf"]
    common.require(
        selection["registration_sha"] == reg["registration_sha"] == report["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"] == early["candidate_selection_sha"]
        and reg["current_actual_odds_used_in_features_or_selection"] is False
        and len(rules) == len({rule["family"] for rule in rules}) == 7
        and sum(rule["id"] == ANCHOR for rule in rules) == 1,
        "TURF_ALLOCATION_SOURCE_CHANGED",
    )
    coefficients = {
        (r["family"], r["focus"], r["penalty"]): np.asarray(r["coefficients"])
        for r in json.loads(read(SOURCE, report, "turf/coefficients.json").read_bytes())
    }
    boards = {p: r["finalists"] for p, r in report["surfaces"]["turf"]["periods"].items()}
    boards["2024"] = json.loads(read(SOURCE, report, "turf/2024-board.json").read_bytes())
    boards["2022"] = early["results"]["turf"]["finalists"]
    expected = {period: {r["id"]: r["prediction_sha"] for r in rows} for period, rows in boards.items()}
    replay = read(EARLY, early, "turf/forecasts.parquet")
    return rules, coefficients, expected, replay, reg["source_forecast_sha"]


def _experts(panel, design, parents, prior_rule, prior_fit, rules, fits, expected):
    before = prior._probabilities(panel, parents[prior_rule["family"]], prior_rule, prior_fit)
    previous = reliability._anchor(panel, before)
    output = {"v7": panel.p, "bb5": previous.p}
    for rule in rules:
        fit = fits[rule["family"], rule["focus"], rule["penalty"]]
        base = panel if rule["anchor"] == "v7" else previous
        values = base.p + rule["share"] * (base._balanced(design[rule["family"]] @ fit) - base.p)
        panel.check(values)
        common.require(_hash(values) == expected[rule["id"]], "TURF_ALLOCATION_EXPERT_REPLAY_DIFFERS")
        output["anchor" if rule["id"] == ANCHOR else rule["family"]] = values
    return output


def _contexts(panel, features, experts, cuts=None):
    joined = panel.rows[KEYS].merge(features, on=KEYS, how="left", validate="one_to_one")
    distance = joined.distance.to_numpy(float)
    venue = joined.venue_code.to_numpy(float)
    common.require(
        np.isfinite(distance).all() and np.isfinite(venue).all()
        and np.array_equal(distance, distance[panel.starts][panel.races])
        and np.array_equal(venue, venue[panel.starts][panel.races]),
        "TURF_ALLOCATION_INVALID_FIELD_CONTEXT",
    )
    distance = np.digitize(distance[panel.starts], (1401, 2001))
    venue = venue[panel.starts].astype(int)
    size = np.digitize(panel.sizes, (12, 15))
    alternatives = np.stack([v for name, v in experts.items() if name not in ("v7", "bb5")], axis=2)
    spread = alternatives.std(axis=2).mean(axis=1)
    disagreement = np.add.reduceat(spread, panel.starts) / panel.sizes
    form = joined[list(reliability.FEATURES[:4])].notna().to_numpy().mean(axis=1)
    coverage = np.add.reduceat(form, panel.starts) / panel.sizes
    if cuts is None:
        cuts = {"disagreement": np.quantile(disagreement, [1 / 3, 2 / 3]).tolist(),
                "coverage": np.quantile(coverage, [1 / 3, 2 / 3]).tolist()}
    conflict = np.digitize(disagreement, cuts["disagreement"])
    support = np.digitize(coverage, cuts["coverage"])
    return {
        "global": np.zeros(len(size), dtype=int), "distance": distance, "size": size,
        "venue": venue, "disagreement": conflict, "form_coverage": support,
        "distance_size": 3 * distance + size, "distance_disagreement": 3 * distance + conflict,
        "distance_form": 3 * distance + support, "venue_distance": 3 * venue + distance,
    }, cuts


def _pool(experts, name):
    values = {k: experts[k] for k in ("anchor", "bb5", "v7")}
    if name == "parents":
        return values
    branches = {k: v for k, v in experts.items() if k not in values}
    return ({"anchor": experts["anchor"]} if name == "branches" else values) | branches


def _polynomial(prediction, actual):
    if len(prediction) == 0:
        return np.zeros((prediction.shape[1], prediction.shape[1])), np.zeros(prediction.shape[1])
    return prediction.T @ prediction / len(prediction), -2 * prediction.T @ actual / len(prediction)


def _fit_weights(panel, experts, mask, penalty, center):
    size, win, top2, place, place_index, slots = panel.labels
    all_p = np.stack(list(experts.values()), axis=2)
    row_mask = mask[panel.races]
    a = all_p[row_mask & win, 0]
    b = all_p[row_mask, 1]
    paid = row_mask[place_index]
    c = all_p[place_index[paid], slots[paid]]
    reference = [float(panel.base[k][0][mask].sum() / panel.base[k][1][mask].sum()) for k in METRICS]
    q2, m2 = _polynomial(b, top2[row_mask])
    qp, mp = _polynomial(c, place[paid])
    q = q2 / reference[1] + qp / reference[2]
    m = m2 / reference[1] + mp / reference[2]

    def objective(weights):
        p = np.maximum(a @ weights, 1e-14)
        adjustment = weights - center
        loss = (-np.log(p).mean() / reference[0] + weights @ q @ weights + m @ weights) / 3
        grad = (-(a.T @ (1 / p)) / len(a) / reference[0] + 2 * q @ weights + m) / 3
        return float(loss + penalty * (adjustment @ adjustment)), grad + 2 * penalty * adjustment

    solved = minimize(
        objective, center, jac=True, method="SLSQP", bounds=[(0, 1)] * len(center),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(len(w))}],
        options={"ftol": 1e-12, "maxiter": 150},
    )
    common.require(solved.success and np.isfinite(solved.x).all(), "TURF_ALLOCATION_FIT_FAILED")
    weights = solved.x.clip(0, 1)
    return weights / weights.sum()


def _fit(panel, experts, labels, pool, penalty, gate, global_weights=None):
    predictors = _pool(experts, pool)
    all_races = np.ones(len(panel.sizes), dtype=bool)
    if global_weights is None:
        anchor = np.eye(len(predictors))[0]
        global_weights = _fit_weights(panel, predictors, all_races, penalty, anchor)
    weights = {}
    if gate != "global":
        for cell in np.unique(labels[gate]):
            mask = labels[gate] == cell
            if mask.sum() >= MIN_FIELDS and len(np.unique(panel.days[mask])) >= MIN_DAYS:
                weights[int(cell)] = _fit_weights(panel, predictors, mask, penalty, global_weights)
    return {"global": global_weights, "cells": weights, "experts": list(predictors)}


def _apply(panel, experts, labels, test, fit):
    weights = np.stack([fit["cells"].get(int(cell), fit["global"]) for cell in labels[test["gate"]]])
    values = np.einsum("nse,ne->ns", np.stack([experts[k] for k in fit["experts"]], axis=2), weights[panel.races])
    result = experts["anchor"] + test["share"] * (values - experts["anchor"])
    panel.check(result)
    return result


def _panel(panel, experts):
    return probe.Panel(panel.rows.assign(**dict(zip(probe.HEADS, experts["anchor"].T, strict=True))))


def _evaluate(panel, experts, labels, trials, fitted, detail=False):
    anchor = _panel(panel, experts)
    bases = {name: probe.accuracy._summarize(item.base) for name, item in (("v7", panel), ("anchor", anchor))}
    results = {}
    for trial in trials:
        key = tuple(trial[k] for k in ("pool", "penalty", "gate"))
        values = _apply(panel, experts, labels, trial, fitted[key])
        events = probe.accuracy._events(panel.rows, values, panel.labels)
        metrics = probe.accuracy._summarize(events)
        item = {f"delta_{name}": {k: metrics[k] - base[k] for k in METRICS} for name, base in bases.items()}
        item["prediction_sha"] = _hash(values)
        if detail:
            item["day95_vs_anchor"] = {k: v for k, v in probe.accuracy._day_bounds(events, anchor.base, anchor.days).items() if k in METRICS}
            item["leave_one_day_out_all_three"] = sum(
                all((events[k][0] - anchor.base[k][0])[anchor.days != day].sum() < 0 for k in METRICS)
                for day in np.unique(anchor.days)
            )
        results[trial["id"]] = item
    return {"races": len(panel.sizes), "days": len(np.unique(panel.days)), "baseline": bases, "results": results}


def _old_fit(train, matrix, previous_features, rule, experts):
    design, weighting = reliability._features(train, matrix)
    previous = residual._design(train, previous_features)[rule["family"]]
    coefficients = residual._fit(train, previous, rule["penalty"])
    fits = {(f, w, p): reliability._fit(train, design[f], weighting[w], p)
            for f, w, p in {(r["family"], r["focus"], r["penalty"]) for r in experts}}
    return coefficients, fits


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    rules, fits, expected, former_path, source_sha = _source(pins)
    data, input_pins, forecast_report = reliability._source()
    common.require(forecast_report["report_sha"] == source_sha, "TURF_ALLOCATION_V7_BASE_CHANGED")
    pins.update(input_pins)
    feature_data, residual_pins = residual._feature_inputs()
    pins.update(residual_pins)
    prior_rules, prior_fits, prior_report = prior._frozen_rules()
    history = residual.forecast.dirt.t.HISTORY
    morning = residual.forecast.c.REPLAY.with_name("morning-features.parquet")
    metadata = {period: pd.read_parquet(path, columns=[*KEYS, "venue_code"])
                for period, path in (('historical', history), ('morning', morning))}
    contexts = {period: dataset.merge(metadata[period], on=KEYS, how="left", validate="one_to_one")
                for period, dataset in zip(("historical", "morning"), data, strict=True)}
    for module in (reliability, probe, residual, prior):
        pins[module.__file__] = common.file_sha(Path(module.__file__))
    protocol = common.seal({
        "anchor": ANCHOR, "source_pins": pins, "v7_release_sha": forecast_report["release_sha"],
        "previous_residual_sha": prior_report["report_sha"], "same_day_odds_used": False,
        "fit_selection": "2024 fixes field allocation weights. 2025 nominates one rule per context by worst relative loss vs 641. 2026 and saved morning retain the fixed weights.",
        "older_diagnostic": "Frozen family, pool and penalty. Recreate expert and gate chronology 2020 experts for 2021 gate training, 2021 experts for 2022 scoring.",
        "context": "Declared distance, venue, field size, available past form, or dispersion among the odds-free expert probabilities.",
    }, "protocol_sha")
    store.write_json("protocol.json", protocol)
    book = []
    for pool, penalty, gate, share in product(POOLS, PENALTIES, GATES, SHARES):
        trial = dict(pool=pool, penalty=penalty, gate=gate, share=share)
        book.append({**trial, "id": common.digest(trial)})
    store.write_json("rules.json", book)
    layout = {period: panel for (surface, period), panel in probe._prepared() if surface == "turf"}

    def experts(panel, period, previous_coefficients, coefficients):
        kind = "morning" if period == "morning" else "historical"
        design, _ = reliability._features(panel, contexts[kind])
        previous_design = residual._design(panel, feature_data[kind])
        expert = _experts(panel, design, previous_design, prior_rules["turf"], previous_coefficients, rules, coefficients, expected[period])
        return expert, contexts[kind]

    train = layout["2024"]
    train_experts, train_source = experts(train, "2024", prior_fits["turf"], fits)
    labels, cuts = _contexts(train, train_source, train_experts)
    target = _panel(train, train_experts)
    weights = {}
    for pool, penalty in product(POOLS, PENALTIES):
        global_fit = _fit(target, train_experts, labels, pool, penalty, "global")
        for gate in GATES:
            weights[pool, penalty, gate] = global_fit if gate == "global" else _fit(
                target, train_experts, labels, pool, penalty, gate, global_fit["global"],
            )
    select_panel = layout["2025"]
    select_experts, select_source = experts(select_panel, "2025", prior_fits["turf"], fits)
    gate_labels, _ = _contexts(select_panel, select_source, select_experts, cuts)
    scores = _evaluate(select_panel, select_experts, gate_labels, book, weights)
    distinct = len({m["prediction_sha"] for m in scores["results"].values()})
    store.write_json("screening.json", scores)

    def order(rule):
        relative = [scores["results"][rule["id"]]["delta_anchor"][k] / scores["baseline"]["anchor"][k] for k in METRICS]
        return max(relative), sum(relative), rule["id"]

    chosen = {gate: min((t for t in book if t["gate"] == gate), key=order) for gate in GATES}
    best = min(chosen.values(), key=order)
    selection = common.seal({"by_gate": chosen, "overall": best, "cutpoints": cuts, "protocol_sha": protocol["protocol_sha"]}, "selection_sha")
    store.write_json("selection.json", selection)
    store.write_json("coefficients.json", [dict(pool=pool, penalty=penalty, gate=gate,
                                              experts=fit["experts"], global_weights=fit["global"].tolist(),
                                              cell_weights={str(i): w.tolist() for i, w in fit["cells"].items()})
                                           for (pool, penalty, gate), fit in weights.items()])
    print(f"2025: {len(book)} proposals, {distinct} forecast vectors, frozen {best['id'][:12]}", flush=True)
    periods = {}
    for period in ("2026", "morning"):
        test = layout[period]
        alternatives, source = experts(test, period, prior_fits["turf"], fits)
        test_gates, _ = _contexts(test, source, alternatives, cuts)
        periods[period] = _evaluate(test, alternatives, test_gates, chosen.values(), weights, detail=True)
        print(period, periods[period]["races"], "races", flush=True)

    historical_panels, _, _ = reliability.older._older_panels()
    old20, old21 = (historical_panels["turf", period] for period in ("2020", "2021"))
    old22 = probe.Panel(pd.read_parquet(former_path))
    hist = contexts["historical"]
    old_features = feature_data["historical"]
    prior20, expert20 = _old_fit(old20, hist, old_features, prior_rules["turf"], rules)
    branches21, _ = experts(old21, "2021", prior20, expert20)
    year21, cuts21 = _contexts(old21, hist, branches21)
    target21 = _panel(old21, branches21)
    weights21 = {(r["pool"], r["penalty"], r["gate"]): _fit(target21, branches21, year21, r["pool"], r["penalty"], r["gate"])
                 for r in chosen.values()}
    prior21, expert21 = _old_fit(old21, hist, old_features, prior_rules["turf"], rules)
    branches22, _ = experts(old22, "2022", prior21, expert21)
    year22, _ = _contexts(old22, hist, branches22, cuts21)
    periods["2022"] = _evaluate(old22, branches22, year22, chosen.values(), weights21, detail=True)
    print("2022", periods["2022"]["races"], "races", flush=True)
    return store.write_json("report.json", common.seal({
        "protocol_sha": protocol["protocol_sha"], "selection_sha": selection["selection_sha"],
        "trials": len(book), "weight_rules_fitted": len(weights), "distinct_forecasts": distinct,
        "candidate": best, "periods": periods, "true_future_holdout": False,
        "all_later_sets_win_all_three": [r["id"] for r in chosen.values() if all(
            max(periods[period]["results"][r["id"]]["delta_anchor"].values()) < 0 for period in ("2026", "morning")
        )],
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
