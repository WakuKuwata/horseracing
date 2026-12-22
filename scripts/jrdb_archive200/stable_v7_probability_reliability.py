"""Fit odds-free reliability interactions on top of the v7 probability ranks."""

from __future__ import annotations

import argparse
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import stable_v7_feature_residual as residual
from . import stable_v7_probability_candidates_older as older
from . import stable_v7_probability_probe as probe
from . import stable_v7_residual_adoption_review as previous

common, roi, KEYS = probe.common, probe.roi, probe.KEYS
METRICS = probe.METRICS
FAMILIES = (
    "race_shape", "probability_disagreement", "middle_rank",
    "form_support", "ability_agreement", "course_and_experience", "combined",
)
FOCUS = ("equal", "middle_ranks", "conflicting_heads")
PENALTIES = (0.03, 0.12, 0.48)
SHARES = (0.15, 0.35, 0.65)
ANCHORS = ("v7", "previous_candidate")
FEATURES = (
    "idm", "form_finish_frac_mean3", "form_time_gap_km_mean3", "form_last3f_frac_mean3",
    "form_surface_starts", "last5_runs", "form_last_same_surface", "last5_finish_sd",
    "last5_clock_sd", "previous_days_ago", "distance", "age",
)


def _source():
    report = roi._sealed(probe.INPUT / "report.json", "report_sha")
    historical = residual.forecast.dirt.t.HISTORY
    registration = residual.forecast.c.REPLAY
    for path in (historical, registration):
        common.require(common.file_sha(path) == report["sources"][str(path)], "V7_RELIABILITY_INPUT_CHANGED")
    manifest = roi._sealed(registration, "morning_sha")
    morning = registration.with_name("morning-features.parquet")
    pins = {str(p): common.file_sha(p) for p in (historical, registration, morning)}
    common.require(
        pins[str(morning)] == manifest["files"][morning.name]["sha256"]
        and manifest["odd_prices_at_target_used"] is False,
        "V7_RELIABILITY_MORNING_CHANGED",
    )
    data = tuple(
        pd.read_parquet(p, columns=[*KEYS, *FEATURES]) for p in (historical, morning)
    )
    return data, pins, report


def _scale(values, panel):
    available = np.isfinite(values)
    filled = np.where(available, values, 0.0)
    count = np.maximum(np.add.reduceat(available, panel.starts, axis=0), 1)
    means = np.add.reduceat(filled, panel.starts, axis=0) / count
    diff = np.where(available, filled - means[panel.races], 0.0)
    scales = np.sqrt(np.add.reduceat(diff ** 2, panel.starts, axis=0) / count)
    return np.clip(diff / np.maximum(scales[panel.races], 1e-8), -3, 3)


def _positions(panel, scores):
    # Ties share the same rank and therefore do not create a horse-number effect.
    return pd.Series(scores).groupby(panel.races, sort=False).rank(
        ascending=False, method="average", na_option="keep"
    ).to_numpy()


def _features(panel, source):
    joined = panel.rows[KEYS].merge(
        source.assign(_found=True), on=KEYS, how="left", validate="one_to_one",
    )
    common.require(joined._found.notna().all(), "V7_RELIABILITY_FEATURE_KEY_MISSED")
    cols = {k: joined[k].to_numpy(float, na_value=np.nan) for k in FEATURES}
    size = panel.sizes[panel.races]
    win, top2, top3 = panel.p.T
    place_depth = np.maximum(top3, 1e-10)
    rank = _positions(panel, win)
    win_rank = (rank - 1) / (size - 1)
    place_rank = (_positions(panel, top3) - 1) / (size - 1)
    middle = ((rank >= 2) & (rank <= 5)).astype(float)
    leading = (rank <= 2).astype(float)
    long_tail = (rank >= 8).astype(float)
    strength = 1 - 2 * win_rank
    probability = np.log(np.maximum(win * size, 1e-8)).clip(-3, 3)
    conflict = 2 * (place_rank - win_rank)
    promoted = (win / place_depth).clip(0, 1)
    second_share = ((top2 - win) / place_depth).clip(0, 1)
    normalized_entropy = -np.add.reduceat(win * np.log(np.maximum(win, 1e-12)), panel.starts) / np.log(panel.sizes)
    entropy = (normalized_entropy[panel.races] - 0.82) * 4
    field_size = (size - 13) / 5
    pace = _scale(-np.column_stack([cols[k] for k in (
        "form_finish_frac_mean3", "form_time_gap_km_mean3", "form_last3f_frac_mean3",
        "last5_finish_sd", "last5_clock_sd",
    )]), panel)
    known_idm = np.isfinite(cols["idm"])
    idm_rank = (_positions(panel, cols["idm"]) - 1) / (size - 1)
    idm_gap = np.where(known_idm, 2 * (idm_rank - win_rank), 0)
    idm_z = _scale(cols["idm"][:, None], panel)[:, 0]
    course_distance = ((cols["distance"] - 1600) / 700).clip(-1.5, 1.5)
    course_distance = np.nan_to_num(course_distance)
    surface_runs = np.minimum(np.nan_to_num(cols["form_surface_starts"]), 5) / 5
    all_runs = np.minimum(np.nan_to_num(cols["last5_runs"]), 5) / 5
    experience = (all_runs + surface_runs) / 2
    switch = (cols["form_last_same_surface"] == 0).astype(float)
    break_days = np.clip(np.log1p(np.maximum(np.nan_to_num(cols["previous_days_ago"]), 0)) / 6, 0, 1)
    groups = {
        "race_shape": np.column_stack([
            strength, probability, middle, long_tail, strength * entropy, middle * entropy,
            probability * field_size, middle * field_size,
        ]),
        "probability_disagreement": np.column_stack([
            conflict, promoted - 1 / 3, second_share - 1 / 3, conflict * middle,
            (promoted - 1 / 3) * middle, conflict * entropy, conflict * leading,
        ]),
        "middle_rank": np.column_stack([
            middle, middle * probability, middle * strength, middle * entropy,
            middle * (promoted - 1 / 3), middle * conflict, middle * (1 - experience),
        ]),
        "form_support": np.column_stack([
            pace, pace[:, :3] * middle[:, None], pace[:, :3] * (1 - experience)[:, None],
            (1 - experience) * strength, break_days * strength,
        ]),
        "ability_agreement": np.column_stack([
            idm_z, idm_gap, idm_gap * middle, idm_gap * experience, idm_gap * leading,
            (~known_idm) * strength, np.maximum(idm_gap, 0) * entropy,
        ]),
        "course_and_experience": np.column_stack([
            surface_runs, all_runs, switch, break_days, strength * course_distance,
            probability * course_distance, middle * switch, middle * break_days,
            (1 - experience) * strength, _scale(cols["age"][:, None], panel)[:, 0] * course_distance,
        ]),
    }
    groups["combined"] = np.column_stack(list(groups.values()))
    # Bound each block and remove common per-race terms, which carry no information in the deployed transport.
    groups = {name: _scale(cols, panel) for name, cols in groups.items()}
    weights = {
        "equal": np.ones(len(win)),
        "middle_ranks": 1 + 1.5 * middle,
        "conflicting_heads": 1 + np.minimum(1.5, 3 * np.abs(conflict)),
    }
    common.require(all(np.isfinite(x).all() for x in groups.values()), "V7_RELIABILITY_FEATURE_NONFINITE")
    return groups, weights


def _fit(panel, matrix, weight, penalty):
    logits0 = np.log(np.maximum(panel.mass, 1e-14))
    outcome = panel.outcomes
    measure = weight / weight.sum()

    def loss(flat):
        slopes = flat.reshape(-1, 4)
        logits = logits0 + matrix @ slopes
        normalizer = logsumexp(logits, axis=1)
        errors = np.exp(logits - normalizer[:, None]) - outcome
        value = (normalizer - (logits * outcome).sum(axis=1)) @ measure
        gradient = matrix.T @ (errors * measure[:, None]) + penalty * slopes
        return float(value + 0.5 * penalty * (flat @ flat)), gradient.ravel()

    result = minimize(loss, np.zeros(matrix.shape[1] * 4), jac=True, method="L-BFGS-B")
    common.require(result.success and np.isfinite(result.x).all(), "V7_RELIABILITY_FIT_FAILED")
    return result.x.reshape(-1, 4)


def _anchor(panel, p):
    other = copy(panel)
    other.p = p
    other.mass = np.diff(
        np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1
    )
    panel.check(p)
    return other


def _evaluate(panel, predictors, anchor, fitted, rules, *, detail=False):
    cached, results = {}, []
    for rule in rules:
        fit_key = rule["family"], rule["focus"], rule["penalty"]
        key = fit_key, rule["anchor"]
        source = anchor[rule["anchor"]]
        if key not in cached:
            cached[key] = source._balanced(predictors[rule["family"]] @ fitted[fit_key])
        values = source.p + rule["share"] * (cached[key] - source.p)
        panel.check(values)
        row = probe._score_values(panel, rule, values, detail=detail)
        if detail:
            alternative = probe.accuracy._summarize(
                probe.accuracy._events(panel.rows, anchor["previous_candidate"].p, panel.labels)
            )
            row["delta_vs_previous"] = {k: row["metrics"][k] - alternative[k] for k in METRICS}
        results.append(row)
    return results


def _grid():
    rules = [
        dict(family=f, focus=w, penalty=p, share=s, anchor=a)
        for f, w, p, s, a in product(FAMILIES, FOCUS, PENALTIES, SHARES, ANCHORS)
    ]
    return [{**r, "id": common.digest(r)} for r in rules]


def run(output):
    store = ArtifactStore(output.resolve())
    matrices, pins, source = _source()
    prev_rules, prev_coeff, prev_report = previous._frozen_rules()
    prev_features, _ = residual._feature_inputs()
    rules = _grid()
    registered = common.seal({
        "source_forecast_sha": source["report_sha"], "prior_candidate_sha": prev_report["report_sha"],
        "source_pins": pins, "current_actual_odds_used_in_features_or_selection": False,
        "fit": "2023 strictly vintage forecasts; keep only pre-race JRDB covariates and v7 probabilities.",
        "selection": "2024 best two per family and 2025 choose one; minimize worst relative movement among three proper losses before scoring 2026 and saved mornings.",
        "primary": list(METRICS), "odds_use": "Frozen evaluation ticket IDs only, after selection.",
        "earlier_replay": "Hyperparameters unchanged, train method with 2020 only and evaluate 2021.",
        "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in
                     (__file__, probe.__file__, residual.__file__, previous.__file__, older.__file__)},
    }, "registration_sha")
    store.write_json("registration.json", registered)
    store.write_json("rules.json", rules)
    panels = dict(probe._prepared())
    prep, frozen, reports = {}, {}, {}
    for surface, prior_rule in prev_rules.items():
        layout = {period: panels[surface, period] for period in probe.SPLITS}
        design = {
            period: _features(panel, matrices[1 if period == "morning" else 0])
            for period, panel in layout.items()
        }
        anchor = {}
        for period, panel in layout.items():
            if period == "2023":
                continue
            x = residual._design(panel, prev_features["morning" if period == "morning" else "historical"])
            p = previous._probabilities(panel, x[prior_rule["family"]], prior_rule, prev_coeff[surface])
            anchor[period] = {"v7": panel, "previous_candidate": _anchor(panel, p)}
        train, (features, weights) = layout["2023"], design["2023"]
        keys = list(product(FAMILIES, FOCUS, PENALTIES))
        fitted = {k: _fit(train, features[k[0]], weights[k[1]], k[2]) for k in keys}
        scores = _evaluate(layout["2024"], design["2024"][0], anchor["2024"], fitted, rules)
        store.write_json(f"{surface}/2024-board.json", scores)
        registry = {r["id"]: r for r in rules}
        shortlist = []
        for family in FAMILIES:
            eligible = sorted((r for r in scores if r["family"] == family), key=probe._order)
            distinct = {}
            for trial in eligible:
                distinct.setdefault(trial["prediction_sha"], trial)
            shortlist.extend(list(distinct.values())[:2])
        valid = _evaluate(
            layout["2025"], design["2025"][0], anchor["2025"], fitted,
            [registry[entry["id"]] for entry in shortlist],
        )
        frozen[surface] = [
            registry[min((item for item in valid if item["family"] == name), key=probe._order)["id"]]
            for name in FAMILIES
        ]
        reports[surface] = {"unique_2024": len({row["prediction_sha"] for row in scores}), "validation": valid}
        prep[surface] = layout, design, anchor, fitted
        print(surface, "development proposals", len(rules), flush=True)
    selection = common.seal({
        "registration_sha": registered["registration_sha"], "rules": frozen,
    }, "selection_sha")
    store.write_json("selection.json", selection)
    diagnostic = probe._attach_tickets(panels)
    old_panels, old_reports, old_sha = older._older_panels()
    for surface, (layout, design, anchor, fitted) in prep.items():
        seasons = reports[surface]["periods"] = {}
        for period in ("2025", "2026", "morning"):
            panel = layout[period]
            seasons[period] = {
                "races": len(panel.sizes), "days": len(set(panel.days)),
                "baseline": probe.accuracy._summarize(panel.base),
                "fixed_ticket_v7": panel.readouts(panel.p),
                "fixed_ticket_prior": panel.readouts(anchor[period]["previous_candidate"].p),
                "finalists": _evaluate(
                    panel, design[period][0], anchor[period], fitted, frozen[surface], detail=True,
                ),
            }
        train, test = (old_panels[surface, year] for year in ("2020", "2021"))
        x, weighting = _features(train, matrices[0])
        val, _ = _features(test, matrices[0])
        old_fits = {
            key: _fit(train, x[key[0]], weighting[key[1]], key[2])
            for key in {(r["family"], r["focus"], r["penalty"]) for r in frozen[surface]}
        }
        prior = prev_rules[surface]
        model = residual._fit(
            train, residual._design(train, prev_features["historical"])[prior["family"]], prior["penalty"],
        )
        old_prior = previous._probabilities(
            test, residual._design(test, prev_features["historical"])[prior["family"]], prior, model,
        )
        seasons["2021"] = {
            "races": len(test.sizes), "days": len(set(test.days)),
            "baseline": probe.accuracy._summarize(test.base),
            "finalists": _evaluate(
                test, val, {"v7": test, "previous_candidate": _anchor(test, old_prior)},
                old_fits, frozen[surface], detail=True,
            ),
        }
        store.write_json(f"{surface}/coefficients.json", [
            {"family": f, "focus": w, "penalty": p, "coefficients": matrix.tolist()}
            for (f, w, p), matrix in fitted.items()
            if any((z["family"], z["focus"], z["penalty"]) == (f, w, p) for z in frozen[surface])
        ])
        print(surface, "held-out and historical replay complete", flush=True)
    return store.write_json("report.json", common.seal({
        "registration_sha": registered["registration_sha"], "selection_sha": selection["selection_sha"],
        "vintage_source_pins": old_reports, "vintage_feature_sha": old_sha,
        "ticket_source_pins": diagnostic, "n_per_surface": len(rules),
        "true_future_holdout": False, "surfaces": reports,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
