"""Reconstruct the 2022 vintage of v7 and score preselected reliability candidates."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_archived_adoption as dirt
from . import stable_v7_probability_reliability as experiment

probe, roi, residual, older = experiment.probe, experiment.roi, experiment.residual, experiment.older
common, forecast = experiment.common, residual.forecast
YEAR = 2022


def _vintage(store, pins):
    w, q, turf = forecast.w, forecast.q, forecast.turf
    axes, native, base_path, _, turf_pins, _, choices, _ = q._load_history()
    pins.update(turf_pins)
    research = dirt.c.PRIOR
    report = roi._sealed(research / "report.json", "report_sha")
    registration = roi._sealed(research / "registration.json", "registration_sha")
    base_model = roi._sealed(base_path, "release_sha")
    chosen = report["selected"]["winner_nll"]
    common.require(
        report["registration_sha"] == registration["registration_sha"]
        and base_model["recipe"] == chosen["id"] and base_model["search_report_sha"] == report["report_sha"],
        "V7_RELIABILITY_VINTAGE_BASE_CHANGED",
    )
    trial = {name: chosen[name] for name in ("id", "config")}
    global_, global_fit = dirt._base(YEAR, registration, trial, store.root / "global")
    by_year = axes.race_date.str[:4].astype(int)
    rows = axes.loc[by_year.eq(YEAR)].reset_index(drop=True)
    base = dirt.mix._aligned(rows, global_)
    sizes = w.refine.prev._fast_layout(rows)[0]
    snapshot = date.fromisoformat(rows.race_date.min())
    days = axes.loc[by_year.between(2016, YEAR - 2)].reset_index(drop=True)
    original = next(t for t in choices["candidates"] if t["id"] == w.ANCHOR)
    w.lite._prepare(days, rows, native, YEAR)
    try:
        base_raw, _ = w.lite._fit(w.lite._key(original), {original["trees"]}, store.root / "turf-incumbent")
    finally:
        w.lite.CACHE.clear()
    specialist = w.lite.s._compose("joint", base_raw[original["trees"]], (), sizes)
    incumbent = w.lite.s._mix(base, specialist, w.lite._masks(rows, sizes)["all_turf"], sizes, original["weight"])
    turf_rows, control = w._slice(rows, {"production": base, w.ANCHOR: incumbent})
    eligible = axes.loc[by_year.between(2016, YEAR - 1)].reset_index(drop=True)
    fitted, turf_fit = turf._fit(eligible, turf_rows, native, snapshot, YEAR, {"identity_card": {70}}, store.root / "turf")
    new_mix = 0.6 * control["production"] + 0.4 * fitted["identity_card"][70]
    turf_p = control[w.ANCHOR] + 0.5 * (new_mix - control[w.ANCHOR])

    old_pub = roi._sealed(dirt.mix.release.EVIDENCE / "report.json", "report_sha")
    spec_file = "2026/models/all_dirt/existing/joint/inputs.json"
    spec_path = roi._pinned(dirt.mix.release.EVIDENCE, {"outputs": old_pub["output_pins"]}, spec_file)
    spec = common.read(spec_path)
    pins[str(spec_path)] = common.file_sha(spec_path)
    v5 = roi._sealed(dirt.c.serving.distance_release_path(dirt.mix.release.ROOT), "release_sha")
    dirt_history, *_ = dirt.t._data(pins, spec, v5)
    dirt_rows = dirt_history.loc[dirt_history.race_date.str.startswith(str(YEAR))].reset_index(drop=True)
    old_model, old_spec, old_fit = dirt._specialist(dirt_history, dirt_rows, YEAR, spec, store.root / "dirt-incumbent")
    last = min(date(YEAR - 1, 12, 31), snapshot - timedelta(days=8)).isoformat()
    formal, formal_spec, formal_fit = dirt.previous._fit(
        dirt_history.loc[dirt_history.race_date.le(last)], YEAR, snapshot.isoformat(), spec,
        ArtifactStore(store.root / "dirt"),
    )
    common.require(
        turf_fit["identity_card"]["date_last"] <= last and formal_fit["last_training_day"] <= last,
        "V7_RELIABILITY_VINTAGE_TRAINING_CUTOFF",
    )
    dirt_size = dirt.refine.prev._fast_layout(dirt_rows)[0]
    old_raw = dirt.residual._raw(old_model, dirt_rows, old_spec) + dirt.refine._offset(dirt_rows)
    old = dirt.residual.s._compose("joint", old_raw, (), dirt_size)
    refit = dirt.t._marginals(formal[dirt.previous.SCHEME], dirt_rows, formal_spec, dirt_size)
    weight = np.where(dirt.d._fields(dirt_rows, dirt_size)["short"], 0.25, 0.5)
    dirt_base = dirt.mix._aligned(dirt_rows, global_.loc[global_.race_id.isin(dirt_rows.race_id)].reset_index(drop=True))
    dirt_p = dirt_base + np.repeat(weight, dirt_size)[:, None] * (old + 0.125 * (refit - old) - dirt_base)
    frames = {"turf": (turf_rows, turf_p), "dirt": (dirt_rows, dirt_p)}
    return {
        side: probe.Panel(rows.assign(**dict(zip(probe.HEADS, p.T, strict=True))))
        for side, (rows, p) in frames.items()
    }, {"global": global_fit, "turf": turf_fit, "dirt_prior": old_fit, "dirt_newer": formal_fit}


def run(output, study):
    store = ArtifactStore(output.resolve())
    report = roi._sealed(study / "report.json", "report_sha")
    choice = roi._sealed(roi._pinned(study, report, "selection.json"), "selection_sha")
    common.require(report["selection_sha"] == choice["selection_sha"], "V7_RELIABILITY_VINTAGE_SELECTION_CHANGED")
    matrices, pins, _ = experiment._source()
    priors, _, previous_report = experiment.previous._frozen_rules()
    prev_features, _ = residual._feature_inputs()
    old_panel, former, _ = older._older_panels()
    vintage, receipts = _vintage(store, pins)
    results = {}
    for surface, rules in choice["rules"].items():
        test = vintage[surface]
        train = old_panel[surface, "2021"]
        features, weight = experiment._features(train, matrices[0])
        x, _ = experiment._features(test, matrices[0])
        fits = {
            (r["family"], r["focus"], r["penalty"]):
                experiment._fit(train, features[r["family"]], weight[r["focus"]], r["penalty"])
            for r in rules
        }
        prior = priors[surface]
        old_design = residual._design(train, prev_features["historical"])[prior["family"]]
        new_design = residual._design(test, prev_features["historical"])[prior["family"]]
        coefficients = residual._fit(train, old_design, prior["penalty"])
        before = experiment.previous._probabilities(test, new_design, prior, coefficients)
        alternatives = {"v7": test, "previous_candidate": experiment._anchor(test, before)}
        path = f"{surface}/forecasts.parquet"
        store.write_parquet(path, test.rows[probe.KEYS + residual.forecast.LABELS + probe.HEADS])
        results[surface] = {
            "races": len(test.sizes), "days": len(set(test.days)),
            "baseline": probe.accuracy._summarize(test.base),
            "finalists": experiment._evaluate(test, x, alternatives, fits, rules, detail=True),
        }
    store.write_json("fits.json", receipts)
    return store.write_json("report.json", common.seal({
        "candidate_selection_sha": choice["selection_sha"], "previous_candidates_sha": previous_report["report_sha"],
        "source_pins": pins, "older_source_reports": former,
        "method": "2022 vintage base recreated from pre-season fits. Candidate specification already selected; coefficients fit on 2021 only. Archived feature availability is reconstructed.",
        "fresh_future_holdout": False, "results": results,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*") if p.is_file()},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output, args.study))
