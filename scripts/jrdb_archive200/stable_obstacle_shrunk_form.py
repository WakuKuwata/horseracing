"""Research odds-free hurdle experts using partial pooling of official past form."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as locked

reference = locked.frozen
v1 = locked.baseline
common = v1.common
FIT_YEARS = (2018, 2019, 2020, 2021, 2022)
DEV_YEAR = 2023
HOLDOUT = (2024, 2025, 2026)
FAMILIES = ("flat_transfer", "jump_shrinkage", "connections", "surface_and_class")
METRICS = v1.METRICS


def _float(rows, column, fill=0.0):
    return rows[column].fillna(fill).to_numpy(float)


def _design(rows, family, prior_n, half_life, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    jump_count, flat_count = (_float(rows, f"{surface}_starts") for surface in ("jump", "flat"))
    jump_days, flat_days = (_float(rows, f"{surface}_days", 10000.0) for surface in ("jump", "flat"))
    recent_jump = np.exp2(-jump_days / half_life)
    recent_flat = np.exp2(-flat_days / (2 * half_life))
    weight_jump = np.minimum(jump_count, 3) * recent_jump
    weight_flat = np.minimum(flat_count / 3, 1) * recent_flat
    blend = weight_jump / (weight_jump + prior_n)
    pooled = []
    for summary, center in (("rank_score3", .5), ("top2_rate3", .17), ("top3_rate3", .25)):
        hurdle = _float(rows, f"jump_{summary}", center) - center
        flat = (_float(rows, f"flat_{summary}", center) - center) * weight_flat
        pooled.append((hurdle * blend, flat * (1 - blend), hurdle * blend + flat * (1 - blend)))
    pooled = np.asarray(pooled)
    finish = (_float(rows, "jump_finish_rate3", .85) - .85) * blend
    if family == "flat_transfer":
        columns = [*pooled[:, 1], (jump_count == 0) * pooled[0, 1], weight_flat]
    elif family == "jump_shrinkage":
        columns = [*pooled[:, 2], pooled[0, 0], finish, blend]
    elif family == "connections":
        columns = [pooled[0, 2], pooled[1, 2], finish]
        for connection, cap in (("jockey_jump", 50), ("trainer_jump", 50),
                                ("jockey_venue_jump", 20), ("trainer_venue_jump", 20)):
            samples = np.minimum(_float(rows, f"{connection}_starts"), cap)
            dilution = samples / (samples + 5 * prior_n)
            rate = _float(rows, f"{connection}_rank_score{cap}", .5) - .5
            form = rate * dilution
            columns.extend((form, form * (1 - blend)))
    else:
        trip_shift = np.clip(np.abs(_float(rows, "jump_last_distance_delta")) / 800, 0, 2)
        trip = np.clip((_float(rows, "distance", 3000) - 3000) / 700, -1.5, 1.5)
        effort = _float(rows, "relative_weight") / 4
        columns = [*pooled[:, 2], finish, pooled[0, 1] * trip, pooled[0, 0] * trip_shift,
                   pooled[0, 2] * _float(rows, "open_race"), pooled[0, 2] * effort]
    design = np.column_stack(columns)
    means = np.add.reduceat(design, starts, axis=0) / sizes[:, None]
    return design - np.repeat(means, sizes, axis=0)


def _specs():
    return [(family, prior_n, half_life, offset, penalty)
            for family, prior_n, half_life, offset, penalty in product(
                FAMILIES, (1.0, 3.0), (90.0, 365.0), (False, True), (0.002, 0.02, 0.2))]


def _fit(design, anchor, stage, penalty):
    _, counts, starts, outcomes = stage

    def loss(coef):
        scores = anchor + design @ coef
        grad = np.zeros(len(design))
        risk_score = 0.0
        for at_risk, observed in outcomes:
            chances = v1.ranking._stage_prob(scores, at_risk, counts, starts)
            risk_score -= np.log(np.maximum(chances[observed], 1e-15)).sum()
            grad += chances - observed
        norm = len(outcomes) * len(starts)
        return (risk_score / norm + .5 * penalty * (coef @ coef),
                (design.T @ grad) / norm + penalty * coef)

    fit = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-13, "gtol": 1e-7})
    common.require(fit.success and np.isfinite(fit.x).all(), "OBSTACLE_FORM_OPTIMIZER_FAILED")
    return fit.x


def _geometry(rows):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    verified = _float(rows, "jump_starts")
    novice_count = np.add.reduceat(verified <= 1, starts)
    return sizes, starts, {"all": np.ones(len(sizes), dtype=bool), "sparse_field": novice_count * 2 >= sizes}


def _fit_models(rows, p):
    sizes, _, _ = _geometry(rows)
    stage = v1.ranking._stage_layout(rows)
    design = {spec[:3]: _design(rows, *spec[:3], sizes) for spec in _specs()}
    return {spec: _fit(design[spec[:3]], np.log(np.maximum(p[:, 0], 1e-15)) if spec[3] else 0.0, stage, spec[4])
            for spec in _specs()}


def _variants():
    variants = [dict(spec=list(spec), share=share, gate=gate)
                for spec, share, gate in product(_specs(), (.125, .25, .5, .75), ("all", "sparse_field"))]
    return [{**rule, "id": common.digest(rule)} for rule in variants]


def _predict(rows, p, anchor, parameters, variants):
    sizes, starts, masks = _geometry(rows)
    designs, experts, result = {}, {}, {}
    for rule in variants:
        spec = tuple(rule["spec"])
        if spec[:3] not in designs:
            designs[spec[:3]] = _design(rows, *spec[:3], sizes)
        if spec not in experts:
            signal = designs[spec[:3]] @ parameters[spec]
            score = signal + (np.log(np.maximum(p[:, 0], 1e-15)) if spec[3] else 0.0)
            experts[spec] = v1.v7._marginals(score, sizes, [1.0, 1.0, 1.0])
        gate = np.repeat(masks[rule["gate"]], sizes)
        pm = anchor + rule["share"] * np.where(gate[:, None], experts[spec] - p, 0.0)
        # Offset trials add only the probability increment to c7 rather than reverting to v1.
        # Direct trials blend the alternate expert with the current source of the probability mass.
        if not spec[3]:
            pm = anchor + rule["share"] * np.where(gate[:, None], experts[spec] - anchor, 0.0)
        elif anchor is not p:
            valid = (pm >= 0).all(axis=1) & (pm <= 1).all(axis=1) & (np.diff(pm, axis=1) >= 0).all(axis=1)
            field_valid = np.logical_and.reduceat(valid, starts)
            pm = np.where(np.repeat(field_valid, sizes)[:, None], pm, anchor)
        common.require(
            np.isfinite(pm).all() and pm.min() >= -1e-12 and pm.max() <= 1 + 1e-12
            and (np.diff(pm, axis=1) >= -1e-12).all()
            and np.allclose(np.add.reduceat(pm, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0),
            "OBSTACLE_FORM_FIELD_INVALID",
        )
        result[rule["id"]] = pm
    return result


def _loss(p, layout):
    _, win, top2, place, indices, depth = layout
    return {
        "winner_nll": float(-np.log(np.maximum(p[win, 0], 1e-15)).mean()),
        "top2_brier": float(np.square(p[:, 1] - top2).mean()),
        "place_brier": float(np.square(p[indices, depth] - place).mean()),
    }


def _report(rows, p, anchor, candidates):
    output = {}
    for key, values in candidates.items():
        record = v1._quality(rows, values, {"v1": p, "c7": anchor})
        scores = record["metrics"]
        record["delta"] = {base: {m: scores["candidate"][m] - scores[base][m] for m in METRICS}
                           for base in ("v1", "c7")}
        output[key] = record
    return output


def _morning_inputs(folder, release, evidence, sources):
    name = "morning-features.parquet"
    features = pd.read_parquet(v1._manifest_file(reference.DATA, sources, name)).sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    model = v1.lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    p = v1._probabilities(model, features, spec)
    common.require(hashlib.sha256(p.tobytes()).hexdigest() ==
                   evidence["morning"]["original_morning"]["output_sha256"], "OBSTACLE_FORM_MORNING_DRIFT")
    return features, p


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, sources = reference._paths(pins)
    v1._verified_release(v1.ROOT, release)
    variants = _variants()
    registration = common.seal({
        "model": release["release_sha"], "source_pins": pins, "coefficient_years": FIT_YEARS,
        "selection_year": DEV_YEAR, "checks": [*HOLDOUT, "observed_morning"], "rules": variants,
        "current_odds_used": False, "day_lag": v1.inputs.LAG_DAYS,
        "selection": "Freeze one rule per family by largest relative loss then average vs chronological v1 in 2023. Subsequently evaluate against exact v1 and frozen c7 on years unseen by this search. Those shared historical checks were used in previous studies.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    rows, _ = v1._dataset_rows(reference.DATA, sources)
    oof = [reference._historical(rows, release, evidence, year)[:2] for year in FIT_YEARS]
    fit = pd.concat([z[0] for z in oof], ignore_index=True)
    fit_p = np.concatenate([z[1] for z in oof])
    parameters = _fit_models(fit, fit_p)
    print("fit", len(parameters), "experts on", fit.race_id.nunique(), "races", flush=True)
    dev, pdev, _ = reference._historical(rows, release, evidence, DEV_YEAR)
    layout = v1.labels._fast_layout(dev)
    baseline = _loss(pdev, layout)
    trial = {k: _loss(p, layout) for k, p in _predict(dev, pdev, pdev, parameters, variants).items()}
    store.write_json("development.json", {"v1": baseline, "races": dev.race_id.nunique(), "scores": trial})

    def order(rule):
        score = trial[rule["id"]]
        delta = [(score[key] - baseline[key]) / baseline[key] for key in METRICS]
        return max(delta), sum(delta), rule["id"]

    chosen = [min((rule for rule in variants if rule["spec"][0] == family), key=order) for family in FAMILIES]
    freeze = common.seal({
        "registration_sha": registration["registration_sha"], "choices": chosen,
        "coefficients": {rule["id"]: parameters[tuple(rule["spec"])].tolist() for rule in chosen},
    }, "selection_sha")
    store.write_json("selection.json", freeze)
    print("froze", len(chosen), "of", len(variants), "rules", flush=True)
    legacy, rule, coef = locked._recipe(pins)
    proof = reference.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1/report.json"
    proof = v1._read(proof, "replay_sha")
    report, fields = {}, []

    def predict(frame, p):
        anchor = locked.apply_frozen_overlay(frame, p, coef, rule["share"], rule["family"])
        candidates = _predict(frame, p, anchor, parameters, chosen)
        return anchor, candidates

    for year in HOLDOUT:
        frame, p, _ = reference._historical(rows, release, evidence, year)
        anchor, candidates = predict(frame, p)
        fields.append((frame, p, anchor, candidates))
        report[str(year)] = _report(frame, p, anchor, candidates)
        print(year, frame.race_id.nunique(), "races", flush=True)
    report["pooled"] = _report(pd.concat([x[0] for x in fields], ignore_index=True),
                               np.concatenate([x[1] for x in fields]), np.concatenate([x[2] for x in fields]),
                               {rule["id"]: np.concatenate([x[3][rule["id"]] for x in fields]) for rule in chosen})
    frame, p = _morning_inputs(folder, release, evidence, sources)
    anchor, candidates = predict(frame, p)
    settlement, receipt = locked._outcomes(sources, pins)
    frame = frame.merge(settlement, on=v1.KEYS, how="left", validate="one_to_one")
    common.require(frame.training_eligible.all() and frame.race_id.nunique() == 6, "OBSTACLE_FORM_MORNING_INCOMPLETE")
    report["morning"] = _report(frame, p, anchor, candidates)
    common.require(all(abs(report["morning"][chosen[0]["id"]]["metrics"]["c7"][m] -
                           report["morning"][chosen[0]["id"]]["metrics"]["v1"][m] -
                           proof["all_six_fields"]["delta"][m]) < 1e-12 for m in METRICS),
                   "OBSTACLE_FORM_C7_REPLAY_CHANGED")
    passes = {base: [key for key in report["pooled"] if all(
        max(cohort[key]["delta"][base].values()) < 0 for cohort in report.values())] for base in ("v1", "c7")}
    path = store.write_json("report.json", common.seal({
        "selection_sha": freeze["selection_sha"], "previous_research_sha": legacy["report_sha"],
        "final_replay_sha": proof["replay_sha"], "morning_settlement_sha": receipt["manifest_sha"],
        "n_models": len(parameters), "n_variants": len(variants), "n_advanced": len(chosen),
        "scored": report, "every_cohort_improves": passes,
    }, "report_sha"))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        print(run(parser.parse_args().output))
