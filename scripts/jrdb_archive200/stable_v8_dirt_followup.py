"""Screen strictly pre-race dirt interactions against the deployed v8 adjustment."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_draw_release as adopted
from . import stable_dirt_probability_search as bands
from . import stable_v7_dirt_feature_combinations as previous

transfer, residual, probe, common = previous.transfer, previous.residual, previous.probe, previous.common
KEYS, METRICS = probe.KEYS, probe.METRICS
TRAIN, SELECT, CHECK = "2023", "2024", ("2025", "2026", "morning")
PARITY = probe.ROOT / "stable-v7-dirt-draw-production-parity-20261202-v1"
PENALTIES, SHARES = (0.04, 0.16), (0.20, 0.45)
SCOPES = ("all_dirt", "short", "middle", "long", "sparse_dirt_field", "turf_switch_field")
FAMILIES = (
    "draw_weight_recheck", "dirt_history_recheck", "course_fit_recheck", "workout_recheck",
    "dirt_clock_trip_rest", "surface_switch_workout", "late_progression", "draw_field_pressure",
    "rest_workout_quality", "connections_course_experience", "field_size_style", "observation_coverage",
)


def active_coefficients():
    root = common.ROOT
    path = serving.dirt_draw_activation_path(root)
    receipt = probe.roi._sealed(path, "active_sha")
    now = datetime.now(UTC)
    effective = date.fromisoformat(receipt["effective_date"])
    active = serving.release_for(root, effective, now=now)
    parent = serving.turf_identity_activation(root, now=now)
    common.require(active == receipt and parent is not None, "DIRT_FOLLOWUP_V8_NOT_ACTIVE")
    coeff = adopted.load(root, active, parent)
    parity = {k: probe.roi._sealed(PARITY / k, "report_sha") for k in ("report.json", "historical-report.json")}
    common.require(
        all(r["v7_release_sha"] == parent["release_sha"] and r["research_rule"] == adopted.RULE
            and r["production_code_sha"] == common.file_sha(Path(adopted.__file__)) for r in parity.values()),
        "DIRT_FOLLOWUP_PRODUCTION_PARITY_SOURCE_CHANGED",
    )
    relpath = adopted.release_path(root)
    manifest = probe.roi._sealed(relpath, "release_sha")
    pins = {str(p): common.file_sha(p) for p in (
        path, relpath, serving.turf_identity_activation_path(root), *[relpath.parent / k for k in manifest["files"]],
        *[PARITY / k for k in parity],
    )}
    return active, coeff, parity, pins


def features(panel, source, cards, past):
    original = residual._design(panel, source)
    historical, gates, coverage = transfer._design(panel, cards, past)
    fields = panel.rows[KEYS].merge(cards[KEYS + ["distance"]], on=KEYS, how="left", validate="one_to_one")
    fields = fields.merge(source[KEYS + list(adopted.FEATURES)], on=KEYS, how="left", validate="one_to_one")
    common.require(
        len(fields) == len(panel.rows)
        and np.array_equal(fields[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object)),
        "DIRT_FOLLOWUP_NATIVE_CARD_KEYS_CHANGED",
    )
    fields = fields.assign(track_code=adopted.TRACK_CODE)
    gates = bands._fields(fields, panel.sizes) | {k: gates[k] for k in SCOPES[-2:]}
    form, fit, worked, draw, pace = (original[k] for k in ("form", "match", "workout", "draw_and_weight", "pace"))
    dirt, turf, trip, experience = (historical[k] for k in (
        "dirt_only_form", "turf_support_when_dirt_sparse", "distance_and_recency", "observed_experience",
    ))
    people, pedigree = original["people"], original["pedigree"]
    size = np.clip((panel.sizes[panel.races] - 12) / 4, -2, 2)
    raw = panel.rows[KEYS].merge(source, on=KEYS, how="left", validate="one_to_one")
    early = raw.form_early_pos_frac_mean3.to_numpy(float, na_value=np.nan)
    known = np.isfinite(early)
    count = np.add.reduceat(known, panel.starts)
    leaders = np.add.reduceat(known & (early <= 0.25), panel.starts)
    pressure = np.where(count >= 3, np.clip(leaders / np.maximum(count, 1) - 0.30, -0.30, 0.70), 0)
    pressing = pressure[panel.races]

    def block(terms):
        return transfer._standardize(pd.DataFrame(np.column_stack(terms)), panel)

    design = dict(zip(FAMILIES, (
        draw,
        dirt,
        fit,
        worked,
        block((dirt[:, :2], trip[:, [0, 2, 4]], dirt[:, 1] * trip[:, 2], dirt[:, 1] * trip[:, 0])),
        block((turf, trip[:, 5], worked[:, :2], turf[:, 1] * worked[:, 2], experience[:, 3] * worked[:, 2])),
        block((dirt[:, [1, 3, 4]], form[:, [2, 3]], dirt[:, 3] * form[:, 2], dirt[:, 4] * form[:, 3])),
        block((draw, pace, draw[:, 0] * pressing, draw[:, 0] * pace[:, 0], draw[:, 0] * pace[:, 3])),
        block((worked, trip[:, 0], worked[:, 1] * trip[:, 0], worked[:, 2] * trip[:, 0], worked[:, 3] * form[:, 6])),
        block((people[:, [1, 2, 4, 5]], pedigree[:, [1, 2, 4, 5]],
               people[:, 2] * fit[:, 3], pedigree[:, 2] * experience[:, 0], people[:, 5] * fit[:, 3])),
        block((dirt[:, [2, 3, 4]], pace, pace[:, 0] * size, pace[:, 3] * size, dirt[:, 3] * pressing)),
        block((experience, form[:, [3, 5]], worked[:, 2] * experience[:, 2],
               turf[:, 1] * experience[:, 0], dirt[:, 1] * experience[:, 0])),
    ), strict=True))
    return fields, design, gates, coverage


def adopted_panel(period, panel, fields, coeff, gates, parity):
    fallback = {}
    values = adopted.apply(fields, panel.sizes, panel.p, coeff, on_fallback=fallback.update)
    gate = gates["middle"]
    changed = np.logical_or.reduceat(np.any(values != panel.p, axis=1), panel.starts)
    common.require(not fallback and not (changed & ~gate).any(), "DIRT_FOLLOWUP_BASE_SCOPE_DRIFT")
    base_events = previous._events(panel, panel.p)
    fitted_events = previous._events(panel, values)
    deltas = previous._details(panel, {"middle": gate}, fitted_events, base_events)["middle"]
    if period in CHECK:
        if period == "morning":
            r = parity["report.json"]
            expected = r["reconstructed_original_morning_delta"]
        else:
            r = parity["historical-report.json"]["months"][period + "-dirt"]
            expected = r["middle_loss_delta"]
        common.require(r["races"] == len(gate) and r["adjusted_races"] == int(changed.sum())
                       and all(abs(deltas[m]["delta"] - expected[m]) < 1e-12 for m in METRICS),
                       "DIRT_FOLLOWUP_DEPLOYED_BASELINE_NOT_REPRODUCED")
    fixed = probe.Panel(panel.rows.assign(**dict(zip(probe.HEADS, values.T, strict=True))))
    return fixed, {"middle_adjustment_races": int(changed.sum()), "forecast_sha": transfer.core._hash(values),
                   "eligible_races": len(gate), "deltas_in_middle_vs_v7": deltas}


def candidates():
    variants = [dict(family=f, penalty=p, share=a, scope=s)
                for f, p, a, s in product(FAMILIES, PENALTIES, SHARES, SCOPES)]
    return {common.digest(r): r for r in variants}


def evaluate(panel, design, gates, fitted, rules, *, detailed=False):
    alternate = {}
    base = previous._events(panel, panel.p)
    rows = {}
    for key, rule in rules.items():
        fit = rule["family"], rule["penalty"]
        gate = gates[rule["scope"]]
        if fit not in alternate:
            alternate[fit] = panel._balanced(design[fit[0]] @ fitted[fit])
        p = np.where(gate[panel.races, None], panel.p + rule["share"] * (alternate[fit] - panel.p), panel.p)
        panel.check(p)
        events = previous._events(panel, p)
        appointed = {rule["scope"]: gate}
        if detailed:
            detail = previous._details(panel, gates, events, base)
            day_checks = {str(day): all((events[m][0] - base[m][0])[gate & (panel.days != day)].sum() < 0
                                        for m in METRICS) for day in np.unique(panel.days[gate])}
        else:
            scores = previous._summaries(events, appointed)[rule["scope"]]
            old = previous._summaries(base, appointed)[rule["scope"]]
            detail = {rule["scope"]: {m: {"delta": scores[m] - old[m] if scores[m] is not None else None}
                                      for m in METRICS}}
            day_checks = None
        rows[key] = {"rule": rule, "races_adjusted": int(gate.sum()), "days_adjusted": len(set(panel.days[gate])),
                     "results": detail, "leave_one_eligible_day_out": day_checks}
    return rows


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    release, coeff, parity, pins = active_coefficients()
    inputs, input_pins = residual._feature_inputs()
    panels = {period: pan for (surface, period), pan in probe._prepared() if surface == "dirt"}
    archived, archive, native, saved, card_pins = transfer._raw_features()
    past, observed, proof = transfer._prepare_form(archived, archive, panels)
    design, gates, baselines, coverage = {}, {}, {}, {}
    for period, panel in panels.items():
        is_morning = period == "morning"
        fields, design[period], gates[period], view = features(
            panel, inputs["morning" if is_morning else "historical"], saved if is_morning else native,
            observed if is_morning else past,
        )
        panels[period], baselines[period] = adopted_panel(period, panel, fields, coeff, gates[period], parity)
        coverage[period] = {"history_coverage": view, "scopes": {
            k: {"races": int(g.sum()), "days": len(set(panel.days[g])), "runners": int(panel.sizes[g].sum())}
            for k, g in gates[period].items()
        }}
    rules = candidates()
    reg = common.seal({
        "release": release["release_sha"], "activation": release["active_sha"], "code_sha": common.file_sha(Path(__file__)),
        "rules": rules, "inputs": pins | input_pins | card_pins, "original_morning_availability": proof,
        "baseline_parity": baselines, "fit": "2023 on the fixed v8 definition", "select": "2024",
        "fixed_evaluations": list(CHECK), "current_jra_win_place_odds_used": False,
        "scope": "Archived sources and original morning panels reused from prior studies. No future outcomes.",
        "labels": "Official paid place depth and winner/top-two; no odds features or expected returns.",
    }, "registration_sha")
    store.write_json("registration.json", reg)
    print(f"Dirt v8 parity verified; fitting {len(FAMILIES) * len(PENALTIES)} designs", flush=True)
    coeffs = {(f, p): residual._fit(panels[TRAIN], design[TRAIN][f], p) for f, p in product(FAMILIES, PENALTIES)}
    fit_path = store.write_json("coefficients.json", {f"{f}/{p}": matrix.tolist() for (f, p), matrix in coeffs.items()})
    screen = evaluate(panels[SELECT], design[SELECT], gates[SELECT], coeffs, rules)
    base = previous._summaries(previous._events(panels[SELECT], panels[SELECT].p), gates[SELECT])

    def loss_order(key):
        row = screen[key]
        scope = row["rule"]["scope"]
        costs = [row["results"][scope][m]["delta"] / base[scope][m] for m in METRICS]
        return max(costs), sum(costs), key

    best_scope = {s: min((k for k, r in rules.items() if r["scope"] == s), key=loss_order) for s in SCOPES}
    best_family = {f: min((k for k, r in rules.items() if r["family"] == f), key=loss_order) for f in FAMILIES}
    frozen = {k: rules[k] for k in sorted(set(best_scope.values()) | set(best_family.values()))}
    selected = common.seal({"registration_sha": reg["registration_sha"], "coefficients_sha": common.file_sha(fit_path),
                            "by_scope": best_scope, "by_family": best_family, "retained": frozen,
                            "selection_scope": "Lowest maximum, then total, relative loss change vs v8 in 2024."
                            }, "selection_sha")
    store.write_json("selection.json", selected)
    store.write_json("screen.json", screen)
    print(f"Dirt: {len(rules)} rules screened, {len(frozen)} fixed before scoring 2025/2026/morning", flush=True)
    checks = {p: evaluate(panels[p], design[p], gates[p], coeffs, frozen, detailed=True) for p in CHECK}
    pass_keys = [k for k, rule in frozen.items() if all(
        all(x["delta"] is not None and x["delta"] < 0 for x in row[k]["results"][rule["scope"]].values())
        for row in checks.values()
    )]
    return store.write_json("report.json", common.seal({
        "selection_sha": selected["selection_sha"], "rules_screened": len(rules), "candidate_rules": frozen,
        "cohort_coverage": coverage, "baseline_parity": baselines, "frozen_checks": checks,
        "all_three_improved_in_every_fixed_evaluation": pass_keys,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
