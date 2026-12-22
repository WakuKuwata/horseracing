"""Fit shallow odds-free JRDB residuals on chronological v7 forecasts."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import stable_v7_probability_probe as probe

common, KEYS, forecast = probe.common, probe.KEYS, probe.forecast
GROUPS = {
    "speed": (
        "form_time_gap_km_last", "form_time_gap_km_mean3", "form_last3f_frac_mean3",
        "form_first3f_frac_mean3", "last5_best_clock",
    ),
    "form": (
        "form_finish_frac_last", "form_finish_frac_mean3", "last5_finish_trend",
        "last5_finish_sd", "last5_weighted_finish", "last5_runs", "previous_days_ago",
    ),
    "pace": (
        "form_early_pos_frac_mean3", "form_finish_gain_frac_mean3", "early_late_balance",
        "late_advantage_under_pressure",
    ),
    "match": (
        "form_last_distance_gap", "form_last_same_surface", "form_surface_starts",
        "course_surface_count", "course_surface_finish", "band_surface_finish", "band_surface_top3",
    ),
    "workout": (
        "workout_relative_index", "workout_relative_finish", "workout_fresh_index",
        "workout_rest_strength", "cha_workout_days_ago",
    ),
    "pedigree": (
        "sire_surface_distance_support", "sire_surface_distance_win_advantage",
        "sire_surface_distance_top3_advantage", "damsire_surface_distance_support",
        "damsire_surface_distance_win_advantage", "damsire_surface_distance_top3_advantage",
    ),
    "people": (
        "jockey_venue_surface_support", "jockey_venue_surface_win_advantage",
        "jockey_venue_surface_top3_advantage", "trainer_age_surface_support",
        "trainer_age_surface_win_advantage", "trainer_age_surface_top3_advantage",
    ),
    "draw_and_weight": ("frame", "carried_weight", "age"),
}
GROUPS["speed_and_form"] = GROUPS["speed"] + GROUPS["form"] + GROUPS["match"]
GROUPS["all"] = tuple(dict.fromkeys(col for columns in GROUPS.values() for col in columns))
PENALTIES = (0.015, 0.06, 0.24, 0.96)
SHARES = (0.2, 0.4, 0.75)


def _feature_inputs():
    proof = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    history = forecast.dirt.t.HISTORY
    morning_reg = forecast.c.REPLAY
    common.require(
        common.file_sha(history) == proof["sources"][str(history)]
        and common.file_sha(morning_reg) == proof["sources"][str(morning_reg)],
        "V7_RESIDUAL_LINEAGE_CHANGED",
    )
    registered = probe.roi._sealed(morning_reg, "morning_sha")
    morning = morning_reg.with_name("morning-features.parquet")
    common.require(
        common.file_sha(morning) == registered["files"][morning.name]["sha256"]
        and registered["odd_prices_at_target_used"] is False,
        "V7_RESIDUAL_MORNING_INPUT_CHANGED",
    )
    columns = [*KEYS, *GROUPS["all"]]
    matrices = {
        "historical": pd.read_parquet(history, columns=columns),
        "morning": pd.read_parquet(morning, columns=columns),
    }
    return matrices, {str(p): common.file_sha(p) for p in (history, morning_reg, morning)}


def _design(panel, features):
    matched = panel.rows[KEYS].merge(
        features.assign(_present=True), on=KEYS, how="left", validate="one_to_one"
    )
    common.require(matched._present.notna().all(), "V7_RESIDUAL_MISSING_FEATURE_ROW")
    values = matched[list(GROUPS["all"])].to_numpy(dtype=float, na_value=np.nan)
    observed = np.isfinite(values)
    clean = np.where(observed, values, 0.0)
    known = np.maximum(np.add.reduceat(observed, panel.starts, axis=0), 1)
    means = np.add.reduceat(clean, panel.starts, axis=0) / known
    centered = np.where(observed, clean - means[panel.races], 0.0)
    scales = np.sqrt(np.add.reduceat(centered ** 2, panel.starts, axis=0) / known)
    norm = np.clip(centered / np.maximum(scales[panel.races], 1e-8), -3, 3)
    return {
        name: norm[:, [GROUPS["all"].index(col) for col in cols]]
        for name, cols in GROUPS.items()
    }


def _fit(panel, features, penalty):
    reference = np.log(np.maximum(panel.mass, 1e-14))
    observed = panel.outcomes
    count = len(features)

    def loss(coefficients):
        slopes = coefficients.reshape(-1, 4)
        logits = reference + features @ slopes
        normalizer = logsumexp(logits, axis=1, keepdims=True)
        likelihood = (normalizer.sum() - (logits * observed).sum()) / count
        derivative = features.T @ (np.exp(logits - normalizer) - observed) / count
        return (
            float(likelihood + 0.5 * penalty * np.square(coefficients).sum()),
            (derivative + penalty * slopes).ravel(),
        )

    result = minimize(loss, np.zeros(features.shape[1] * 4), method="L-BFGS-B", jac=True)
    common.require(result.success and np.isfinite(result.x).all(), "V7_RESIDUAL_FIT_FAILED")
    return result.x.reshape(-1, 4)


def _evaluate(panel, design, lookup, fitted, ids, detail=False):
    predicted, result = {}, []
    for id_ in ids:
        rule = lookup[id_]
        key = rule["family"], rule["penalty"]
        if key not in predicted:
            slopes = fitted[key]
            predicted[key] = panel._balanced(design[key[0]] @ slopes)
        values = panel.p + rule["share"] * (predicted[key] - panel.p)
        panel.check(values)
        result.append(probe._score_values(panel, rule, values, detail=detail))
    return result


def run(output):
    store = ArtifactStore(output.resolve())
    inputs, pins = _feature_inputs()
    panels = dict(probe._prepared())
    source = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    rules = [
        {"family": family, "penalty": penalty, "share": share}
        for family, penalty, share in product(GROUPS, PENALTIES, SHARES)
    ]
    lookup = {common.digest(rule): {**rule, "id": common.digest(rule)} for rule in rules}
    reg = common.seal({
        "source_sha": source["report_sha"], "input_pins": pins, "columns": GROUPS,
        "fit": "2023 only, pre-race JRDB covariates relative to the same field, labels from verified results",
        "selection": "2024 top two per feature group, 2025 best of the two by worst relative change of the three losses",
        "evaluation": ["2026 archive replay", "saved November morning"],
        "code_sha": {Path(path).name: common.file_sha(Path(path)) for path in (__file__, probe.__file__)},
        "target_odds_as_model_input": False,
    }, "protocol_sha")
    store.write_json("protocol.json", reg)
    store.write_json("rules.json", list(lookup.values()))
    selected, fits, designs, report = {}, {}, {}, {}
    for surface in probe.SURFACES:
        print(surface, "fit", len(GROUPS) * len(PENALTIES), flush=True)
        designs[surface] = {
            split: _design(panels[surface, split], inputs["morning" if split == "morning" else "historical"])
            for split in probe.SPLITS
        }
        fits[surface] = {
            (family, penalty): _fit(panels[surface, "2023"], designs[surface]["2023"][family], penalty)
            for family, penalty in product(GROUPS, PENALTIES)
        }
        screen = _evaluate(panels[surface, "2024"], designs[surface]["2024"], lookup, fits[surface], lookup)
        store.write_json(f"{surface}/2024-board.json", screen)
        shortlist = {family: sorted((x for x in screen if x["family"] == family), key=probe._order)[:2]
                     for family in GROUPS}
        validation = _evaluate(
            panels[surface, "2025"], designs[surface]["2025"], lookup, fits[surface],
            (row["id"] for rows in shortlist.values() for row in rows),
        )
        selected[surface] = {
            family: min((x for x in validation if x["family"] == family), key=probe._order)["id"]
            for family in GROUPS
        }
        report[surface] = {
            "unique_2024_predictions": len({x["prediction_sha"] for x in screen}),
            "validation": validation,
        }
        store.write_json(f"{surface}/coefficients.json", [
            {"family": family, "penalty": penalty, "coefficients": slopes.tolist()}
            for (family, penalty), slopes in fits[surface].items()
        ])
    frozen = common.seal({"protocol_sha": reg["protocol_sha"], "selected": selected}, "selection_sha")
    store.write_json("selection.json", frozen)
    ticket_pins = probe._attach_tickets(panels)
    for surface, board in report.items():
        board["periods"] = {}
        for split in ("2025", "2026", "morning"):
            panel = panels[surface, split]
            board["periods"][split] = {
                "races": len(panel.sizes), "days": len(set(panel.days)),
                "baseline": probe.accuracy._summarize(panel.base),
                "fixed_ticket_baseline": panel.readouts(panel.p),
                "finalists": _evaluate(
                    panel, designs[surface][split], lookup, fits[surface],
                    selected[surface].values(), detail=True,
                ),
            }
        print(surface, "complete", flush=True)
    return store.write_json("report.json", common.seal({
        "selection_sha": frozen["selection_sha"], "protocol_sha": reg["protocol_sha"],
        "n_candidates_per_surface": len(rules), "source_pins": ticket_pins,
        "true_future_holdout": False, "surfaces": report,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
