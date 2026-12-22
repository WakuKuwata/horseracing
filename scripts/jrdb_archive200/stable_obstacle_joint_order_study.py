"""Evaluate conditional rank orders and latent race scenarios against obstacle v1 and c7."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from . import stable_obstacle_reliability_morning_replay as replay

frozen, v1, common = replay.frozen, replay.baseline, replay.common
HISTORY = (2018, 2019, 2020, 2021, 2022)
SELECTION = 2023
HOLDOUT = (2024, 2025, 2026)
PLANS = {
    "position_scale": ((), None),
    "field_competitiveness": (("entropy", "size"), None),
    "experience_mix": (("novice", "limited"), None),
    "race_conditions": (("distance", "open"), None),
    "prior_finish_strength": ((), "strength"),
    "prior_finish_experience": ((), "experience"),
    "prior_finish_frame": ((), "frame"),
    "combined_strength": (("entropy", "novice", "distance"), "strength"),
    "combined_experience": (("entropy", "novice", "size"), "experience"),
}
SCENARIOS = ("all_races", "uncertain_fields", "thin_experience", "short_fields")
RIDGES = (.025, .10, .40)
MIXES = (.125, .25, .5, 1.)


@dataclass
class FieldBatch:
    index: np.ndarray
    score: np.ndarray
    contexts: dict
    signals: dict
    observed: np.ndarray | None


def batches(rows, p, *, fit=False):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    common.require(np.array_equal(rows.field_size.to_numpy(dtype=int), np.repeat(sizes, sizes)),
                   "OBSTACLE_JOINT_FIELD_SIZE")
    output = []
    for size in np.unique(sizes):
        index = starts[sizes == size, None] + np.arange(size)
        win = p[index, 0]
        score = np.log(np.maximum(win, 1e-14))
        score -= score.mean(axis=1, keepdims=True)
        jump = rows.jump_starts.fillna(0).to_numpy(float)[index]
        frame = rows.post_fraction.fillna(.5).to_numpy(float)[index] - .5
        distance = rows.distance.to_numpy(float)[index[:, 0]]
        open_race = rows.open_race.fillna(.5).to_numpy(float)[index[:, 0]]
        entropy = -(win * np.log(np.maximum(win, 1e-14))).sum(axis=1) / np.log(size)
        novice = (jump == 0).mean(axis=1)
        contexts = {
            "entropy": (entropy - .85) * 4, "size": np.full(len(index), (size - 12) / 5),
            "novice": (novice - .20) * 2, "limited": (((jump >= 1) & (jump <= 2)).mean(axis=1) - .25) * 2,
            "distance": ((distance - 3000) / 700).clip(-1.5, 1.5), "open": open_race - .5,
        }
        signals = {"strength": np.tanh(score / 2), "experience": np.minimum(np.log1p(jump) / 2, 1), "frame": frame}
        signals = {name: values - values.mean(axis=1, keepdims=True) for name, values in signals.items()}
        observed = None
        if fit:
            order = rows.finish_order.to_numpy(dtype=float, na_value=np.nan)[index]
            matches = order[:, :, None] == np.arange(1, 4)
            common.require((matches.sum(axis=1) == 1).all(), "OBSTACLE_JOINT_UNIQUE_TOP_THREE")
            observed = matches.argmax(axis=1)
        output.append(FieldBatch(index, score, contexts, signals, observed))
    return output


def scale_terms(batch, names):
    return np.column_stack([np.ones(len(batch.index)), *(batch.contexts[k] for k in names)])


def fit_stage(groups, names, previous, stage, ridge):
    count = sum(len(g.index) for g in groups)
    strength = stage > 0 and previous == "strength"
    paired = stage > 0 and previous in ("experience", "frame")
    data = []
    for group in groups:
        take = group.observed[:, :stage]
        row = np.arange(len(group.index))[:, None]
        design = scale_terms(group, names)
        if strength:
            design = np.column_stack((design, group.signals[previous][row, take].mean(axis=1)))
        pair = (group.signals[previous][row, take].mean(axis=1)[:, None] * group.signals[previous]
                if paired else np.zeros_like(group.score))
        at_risk = np.ones_like(group.score, dtype=bool)
        at_risk[row, take] = False
        outcome = np.zeros_like(group.score)
        outcome[row.ravel(), group.observed[:, stage]] = 1
        data.append((group.score, design, pair, at_risk, outcome))
    width = data[0][1].shape[1] + int(paired)

    def loss(theta):
        total, grad = 0., np.zeros_like(theta)
        for score, design, pair, risk, outcome in data:
            pre = design @ theta[:design.shape[1]]
            scaled = score * np.exp(pre.clip(-1, 1))[:, None]
            logits = scaled + (theta[-1] * pair if paired else 0)
            masked = np.where(risk, logits, -np.inf)
            total += (logsumexp(masked, axis=1) - (logits * outcome).sum(axis=1)).sum()
            difference = softmax(masked, axis=1) - outcome
            grad[:design.shape[1]] += design.T @ ((difference * scaled).sum(axis=1) * (np.abs(pre) < 1))
            if paired:
                grad[-1] += (difference * pair).sum()
        return total / count + ridge * (theta @ theta) / 2, grad / count + ridge * theta

    result = minimize(loss, np.zeros(width), jac=True, method="L-BFGS-B", bounds=[(-.65, .65)] * width)
    common.require(result.success and np.isfinite(result.x).all(), "OBSTACLE_JOINT_FIT_FAILED")
    return result.x


def stage_logits(batch, names, previous, coefficients, stage):
    # Axes after race are the previously selected runners, followed by the next runner.
    size = batch.index.shape[1]
    design = scale_terms(batch, names)
    base = design @ coefficients[:design.shape[1]]
    if stage == 0:
        return batch.score * np.exp(base.clip(-1, 1))[:, None]
    winner = np.arange(size)
    removal = np.equal.outer(winner, winner)
    if stage == 2:
        removal = removal[:, None, :] | removal[None, :, :]
    pre = base.reshape((-1,) + (1,) * stage)
    if previous == "strength":
        signal = batch.signals[previous]
        prior = signal if stage == 1 else (signal[:, :, None] + signal[:, None, :]) / 2
        pre = pre + coefficients[-1] * prior
    expand_score = (-1,) + (1,) * stage + (size,)
    logits = np.exp(pre.clip(-1, 1))[..., None] * batch.score.reshape(expand_score)
    if previous in ("experience", "frame"):
        signal = batch.signals[previous]
        prior = signal if stage == 1 else (signal[:, :, None] + signal[:, None, :]) / 2
        logits = logits + coefficients[-1] * prior[..., None] * signal.reshape(expand_score)
    return np.where(removal, -np.inf, logits)


def order_probs(groups, count, names, previous, coefficients, shift=0.):
    p = np.empty((count, 3))
    for group in groups:
        if shift:
            params = [v + np.r_[shift, np.zeros(len(v) - 1)] for v in coefficients]
        else:
            params = coefficients
        first, second, third = [softmax(stage_logits(group, names, previous, params[k], k), axis=-1) for k in range(3)]
        pair = first[:, :, None] * second
        top2 = first + pair.sum(axis=1)
        top3 = top2 + np.einsum("rij,rijk->rk", pair, third)
        p[group.index] = np.stack((first, top2, top3), axis=-1).clip(0, 1)
    return p


def scenario_weights(groups, count, family):
    out = np.empty(count)
    for group in groups:
        ctx = group.contexts
        if family == "all_races":
            weights = np.full(len(group.index), .5)
        elif family == "uncertain_fields":
            weights = (.42 + ctx["entropy"] * .65).clip(.15, .85)
        elif family == "thin_experience":
            weights = (.46 + ctx["novice"] * .55).clip(.15, .85)
        else:
            weights = (.50 - ctx["size"] * .35).clip(.15, .85)
        out[group.index] = weights[:, None]
    return out[:, None]


def options():
    rules = [dict(family=name, ridge=reg, share=mix) for name, reg, mix in product(PLANS, RIDGES, MIXES)]
    rules += [dict(family=name, ridge=.10, spread=spread, share=mix) for name, spread, mix in
              product(SCENARIOS, (.10, .22, .35), MIXES)]
    return {common.digest(rule): rule for rule in rules}


def predictions(rows, base, incumbent, rules, fitted):
    groups = batches(rows, base)
    panel = frozen._panel(rows, incumbent)
    memo = {}
    for code, rule in rules.items():
        family, ridge, share = (rule[k] for k in ("family", "ridge", "share"))
        spread = rule.get("spread", 0.)
        key = (family, ridge, spread)
        if key not in memo:
            if family in PLANS:
                names, previous = PLANS[family]
                memo[key] = order_probs(groups, len(rows), names, previous, fitted[family, ridge])
            else:
                w = scenario_weights(groups, len(rows), family)
                coeff = fitted["position_scale", ridge]
                lower = order_probs(groups, len(rows), (), None, coeff, -spread)
                upper = order_probs(groups, len(rows), (), None, coeff, spread)
                memo[key] = lower * w + upper * (1 - w)
        values = incumbent + share * (memo[key] - incumbent)
        replay.probe.Panel.check(panel, values)
        yield code, values


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = frozen._paths(pins)
    previous, old_rule, slopes = replay._recipe(pins)
    archive, _ = v1._dataset_rows(frozen.DATA, dataset)
    rules = options()
    registration = common.seal({
        "candidate_odds_inputs": [], "release_sha": release["release_sha"], "incumbent_id": old_rule["id"],
        "fit_years": list(HISTORY), "selection_year": SELECTION, "historical_checks": list(HOLDOUT),
        "settings": rules, "scales_and_previous_finishers": PLANS, "source_sha": pins,
        "selection": "Within each family, minimize largest relative 2023 loss change vs frozen c7, then the sum. Freeze before checking 2024–26 and saved morning.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    training = []
    for year in HISTORY:
        rows, base, _ = frozen._historical(archive, release, evidence, year)
        training.extend(batches(rows, base, fit=True))
    fitted = {(name, reg): [fit_stage(training, *settings, stage, reg) for stage in range(3)]
              for name, settings in PLANS.items() for reg in RIDGES}
    coefficient_path = store.write_json("coefficients.json", [
        {"family": name, "ridge": reg, "stages": [v.tolist() for v in vals]} for (name, reg), vals in fitted.items()
    ])

    def overlay(rows, p):
        return replay.apply_frozen_overlay(rows, p, slopes, old_rule["share"], old_rule["family"])

    development, base, _ = frozen._historical(archive, release, evidence, SELECTION)
    incumbent = overlay(development, base)
    layout = v1.labels._fast_layout(development)
    old_loss = v1.labels._scores(incumbent, layout)
    scores, digests = {}, set()
    for key, p in predictions(development, base, incumbent, rules, fitted):
        scores[key] = v1.labels._scores(p, layout)
        digests.add(p.round(12).tobytes())

    def order(code):
        relative = [scores[code][m] / old_loss[m] - 1 for m in v1.METRICS]
        return max(relative), sum(relative), code

    chosen = {family: min((k for k, v in rules.items() if v["family"] == family), key=order)
              for family in (*PLANS, *SCENARIOS)}
    store.write_json("development.json", {"c7": old_loss, "v1": v1.labels._scores(base, layout), "scores": scores})
    selection = common.seal({"registration_sha": registration["registration_sha"], "families": chosen,
                             "coefficient_sha": common.file_sha(coefficient_path)}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"{len(rules)} candidates evaluated; {len(chosen)} frozen", flush=True)
    locked = {key: rules[key] for key in chosen.values()}
    reports, annual = {}, []
    for year in HOLDOUT:
        rows, base, _ = frozen._historical(archive, release, evidence, year)
        incumbent = overlay(rows, base)
        common.require(frozen._score(frozen._panel(rows, base), incumbent)["prediction_sha"] ==
                       previous["results"][str(year)]["trials"][old_rule["id"]]["prediction_sha"],
                       "OBSTACLE_JOINT_C7_VINTAGE_CHANGED")
        preds = dict(predictions(rows, base, incumbent, locked, fitted))
        reports[str(year)] = {k: v1._quality(rows, p, {"v1": base, "c7": incumbent}) for k, p in preds.items()}
        annual.append((rows, base, incumbent, preds))
    pooled = pd.concat([item[0] for item in annual], ignore_index=True)
    controls = {name: np.concatenate([item[i] for item in annual]) for i, name in enumerate(("v1", "c7"), 1)}
    reports["pooled"] = {key: v1._quality(pooled, np.concatenate([item[3][key] for item in annual]), controls) for key in locked}

    morning = pd.read_parquet(v1._manifest_file(frozen.DATA, dataset, "morning-features.parquet"))
    morning = morning.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    actual, supplement = replay._outcomes(dataset, pins)
    morning = morning.merge(actual, on=v1.KEYS, validate="one_to_one", sort=False)
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    booster = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    base = v1._probabilities(booster, morning, spec)
    incumbent = overlay(morning, base)
    check = replay.frozen.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1"
    approved = v1._read(check / "report.json", "replay_sha")
    common.require(replay.frozen._score(frozen._panel(morning, base), incumbent)["prediction_sha"] ==
                   approved["all_six_fields"]["prediction_sha"] and len(morning) == 65,
                   "OBSTACLE_JOINT_C7_MORNING_CHANGED")
    reports["morning"] = {key: v1._quality(morning, p, {"v1": base, "c7": incumbent}) for key, p in
                          predictions(morning, base, incumbent, locked, fitted)}
    improvement = {key: {scope: {baseline: {metric: group[key]["metrics"]["candidate"][metric] - group[key]["metrics"][baseline][metric]
                                           for metric in v1.METRICS} for baseline in ("v1", "c7")}
                         for scope, group in reports.items()} for key in locked}
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "settlement_sha": supplement["manifest_sha"],
        "baseline_morning_input_and_probabilities_match": True, "trials": len(rules),
        "distinct_development_predictions": len(digests), "frozen": locked,
        "delta": improvement, "reports": reports,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
