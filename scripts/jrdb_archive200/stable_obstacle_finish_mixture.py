"""Separate finishing risk from competitive ability in the obstacle rank likelihood."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, roots_legendre
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as replay

v1, common = replay.baseline, replay.common
ABILITIES = {
    "v1_unconditional": None,
    "conditional_shallow": ("all", 7, 75),
    "conditional_standard": ("all", 13, 100),
    "conditional_recent": ("recent", 9, 85),
}
RISKS = ("prior_smoothed", "trained_pooled", "trained_recent")
RISK_COLUMNS = [
    "distance", "open_race", "field_size", "age", "relative_age", "carried_weight",
    "jump_days", "jump_starts", "jump_rank_score3", "last_start_was_jump",
    "flat_days", "flat_starts", "flat_rank_score3",
]
RISK_POOLS = (
    ("jump", "jump_finish_rate3", 3, 4),
    ("flat", "flat_finish_rate3", 3, 8),
    ("jockey_jump", "jockey_jump_finish_rate50", 50, 25),
    ("trainer_jump", "trainer_jump_finish_rate50", 50, 50),
    ("horse_venue_jump", "horse_venue_jump_finish_rate5", 5, 6),
    ("jockey_venue_jump", "jockey_venue_jump_finish_rate20", 20, 25),
    ("trainer_venue_jump", "trainer_venue_jump_finish_rate20", 20, 35),
)
STAGES = ("winner_nll", "top2_brier", "place_brier")
NODES, WEIGHTS = roots_legendre(192)


def _prior_inputs(rows, prior):
    signal = {}
    for scope, column, count, shrinkage in RISK_POOLS:
        exposures = rows[f"{scope}_starts"].fillna(0).clip(0, count).to_numpy(float)
        observations = rows[column].fillna(prior).to_numpy(float)
        share = (exposures * observations + shrinkage * prior) / (exposures + shrinkage)
        signal[column] = logit(share) - logit(prior)
    return pd.DataFrame(signal, index=rows.index)


def _completion(train, test, kind):
    label = train.result_status.eq("finished")
    prior = float(label.mean())
    observed = _prior_inputs(test, prior)
    if kind == "prior_smoothed":
        pooled_adjustments = (.45, .20, .45, .40, .25, .25, .20)
        return expit(logit(prior) + observed.to_numpy() @ pooled_adjustments)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=.04, max_iter=500),
    )
    features = train[RISK_COLUMNS].join(_prior_inputs(train, prior))
    model.fit(features, label)
    return model.predict_proba(test[RISK_COLUMNS].join(observed))[:, 1]


def _finisher_layout(rows):
    ranks, sizes, starts, stages = v1.ranking._stage_layout(rows)
    completed = rows.result_status.eq("finished").to_numpy()
    common.require(
        np.all(completed[ranks <= 3]), "OBSTACLE_MIXTURE_PAID_RANK_WITHOUT_FINISH"
    )
    return ranks, sizes, starts, [(at_risk & completed, winner) for at_risk, winner in stages]


def _ability(train, tune, test, leaves, trees):
    ranks, sizes, starts, stages = _finisher_layout(train)
    columns = v1.inputs.FEATURES

    def objective(scores, dataset):
        common.require(np.array_equal(dataset.get_label(), ranks), "OBSTACLE_MIXTURE_LABEL_ORDER")
        gradient = np.zeros_like(scores)
        hessian = np.zeros_like(scores)
        for risk, winner in stages:
            p = v1.ranking._stage_prob(scores, risk, sizes, starts)
            gradient += p - winner
            hessian += p * (1 - p)
        return gradient / 3, np.maximum(hessian / 3, v1.ranking.race.PROFILE["hessian_floor"])

    model = lgb.train(
        dict(v1.ranking.PARAMS, objective=objective, num_leaves=leaves, min_data_in_leaf=55, lambda_l2=12.0),
        lgb.Dataset(v1._matrix(train, columns), label=ranks, feature_name=columns),
        num_boost_round=trees,
    )
    scores = model.predict(v1._matrix(tune, columns), raw_score=True, num_threads=1)
    _, counts, starts, stages = _finisher_layout(tune)

    def loss(log_temperature):
        score = scores / np.exp(log_temperature)
        return float(np.mean([
            -np.log(v1.ranking._stage_prob(score, risk, counts, starts)[event]).mean()
            for risk, event in stages
        ]))

    fit = minimize_scalar(loss, bounds=(-.7, .7), method="bounded")
    common.require(fit.success and np.isfinite(fit.fun), "OBSTACLE_MIXTURE_CALIBRATION")
    raw = model.predict(v1._matrix(test, columns), raw_score=True, num_threads=1)
    return raw / np.exp(fit.x)


def _first_three_coefficients(earlier):
    """Poisson-binomial P(0, 1, or 2 earlier competitors), omitting each focal runner."""
    remaining = 1 - earlier
    odds = earlier / remaining
    relative = np.sum(odds, axis=-1, keepdims=True) - odds
    square = np.sum(odds**2, axis=-1, keepdims=True) - odds**2
    zero = np.prod(remaining, axis=-1, keepdims=True) / remaining
    return zero, zero * relative, zero * np.maximum((relative**2 - square) / 2, 0)


def _field_marginals(score, completion):
    """Integrate the finishers' exponential order, condition on at least three finishers."""
    log_rates = score - score.mean(axis=1, keepdims=True)
    rates = np.exp(log_rates)
    lower = -34.0 - log_rates.max(axis=1)
    upper = np.log(46.0) - log_rates.min(axis=1)
    half = (upper - lower) / 2
    log_times = lower[:, None] + half[:, None] * (1 + NODES)
    x = np.exp(log_times[:, :, None]) * rates[:, None, :]
    q = completion[:, None, :]
    previous = _first_three_coefficients(q * -np.expm1(-x))
    density = q * x * np.exp(-x) * (half[:, None] * WEIGHTS)[:, :, None]
    result = np.cumsum(np.stack([(density * p).sum(axis=1) for p in previous], axis=2), axis=2)

    # Remove the probability of fields with zero, one, or two finishers.
    fail = 1 - completion
    no_finish = np.prod(fail, axis=1, keepdims=True)
    odds = completion / fail
    alone = no_finish * odds
    pair = alone[:, :, None] * odds[:, None, :]
    diagonal = np.arange(pair.shape[1])
    pair[:, diagonal, diagonal] = 0
    fractions = rates[:, :, None] / (rates[:, :, None] + rates[:, None, :])
    win_remove = alone + (pair * fractions).sum(axis=2)
    podium_remove = alone + pair.sum(axis=2)
    denom = 1 - no_finish - alone.sum(axis=1, keepdims=True) - pair.sum(axis=(1, 2))[:, None] / 2
    common.require((denom > 0).all(), "OBSTACLE_MIXTURE_FIELD_HAS_NO_PODIUM")
    result -= np.stack([win_remove, podium_remove, podium_remove], axis=2)
    return result / denom[:, :, None]


def _marginals(scores, completion, sizes):
    result = np.empty((len(scores), 3))
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    for n in np.unique(sizes):
        select = offsets[sizes == n, None] + np.arange(n)
        result[select] = _field_marginals(scores[select], completion[select])
    common.require(
        np.isfinite(result).all()
        and result.min() >= -1e-10 and result.max() <= 1 + 1e-10
        and (np.diff(result, axis=1) >= -1e-10).all()
        and np.allclose(np.add.reduceat(result, offsets, axis=0), [1, 2, 3], atol=1e-9, rtol=0),
        "OBSTACLE_MIXTURE_PROBABILITY_MASS",
    )
    return np.clip(result, 0, 1)


def _numerical_check():
    # Exhaustive subsets supply a separate reference for the quadrature.
    size = 6
    scores = np.array([-2., -1.1, -.1, .35, .9, 1.8])
    q = np.array([.85, .98, .71, .94, .88, .58])
    totals = np.zeros((size, 3))
    retained = 0.
    for mask in product((False, True), repeat=size):
        mask = np.array(mask)
        if mask.sum() >= 3:
            probability = float(np.where(mask, q, 1 - q).prod())
            retained += probability
            totals[mask] += probability * v1.v7._marginals(scores[mask], np.array([mask.sum()]), [1., 1., 1.])
    observed = _marginals(scores, q, np.array([size]))
    np.testing.assert_allclose(observed, totals / retained, atol=1e-11, rtol=0)
    return float(np.abs(observed - totals / retained).max())


def _cases():
    trials = [
        {"ability": ability, "risk": risk, "scale": scale, "share": share}
        for ability, risk, scale, share in product(ABILITIES, RISKS, (.55, 1.), (.125, .25, .5, 1.))
    ] + [
        {"ability": ability, "risk": "ignore", "scale": 0., "share": share}
        for ability, share in product(list(ABILITIES)[1:], (.125, .25, .5, 1.))
    ]
    return [
        {**x, "id": common.digest(x), "family": (
            "conditional_only" if x["risk"] == "ignore"
            else ("unconditional_hazard" if x["ability"] == "v1_unconditional" else "conditional_hazard")
        )}
        for x in trials
    ]


def _predictions(rows, test, estimator, spec, year, cutoff, cases, frozen, slopes):
    splits = {window: v1._training(rows, year, cutoff, window) for window in ("all", "recent")}
    controls = {"v1": v1._probabilities(estimator, test, spec)}
    controls["experience"] = replay.apply_frozen_overlay(test, controls["v1"], slopes, frozen["share"], frozen["family"])
    raw = estimator.predict(v1._matrix(test, spec["numeric"]), raw_score=True, num_threads=1)
    common.require(len(set(spec["temperatures"])) == 1, "OBSTACLE_MIXTURE_EXPECTS_SHARED_V1_TEMPERATURE")
    abilities = {"v1_unconditional": raw / spec["temperatures"][0]}
    sizes = v1.ranking.race.sizes_from_ids(test.race_id.to_numpy())
    events, diagnostics = {}, {}
    risks = {case["risk"] for case in cases} - {"ignore"}
    completions = {}
    for kind in sorted(risks):
        train, _ = splits["recent" if kind == "trained_recent" else "all"]
        completions[kind] = _completion(train, test, kind)
    for kind, probability in completions.items():
        diagnostics[kind] = {"forecast_mean": float(probability.mean()), "min": float(probability.min())}
    for case in cases:
        name, risk, scale, share = (case[x] for x in ("ability", "risk", "scale", "share"))
        if name not in abilities:
            window, leaves, trees = ABILITIES[name]
            train, tune = splits[window]
            abilities[name] = _ability(train, tune, test, leaves, trees)
        group = name, risk, scale
        if group not in events:
            if risk == "ignore":
                events[group] = v1.v7._marginals(abilities[name], sizes, [1., 1., 1.])
            else:
                probability = np.clip(.96 + scale * (completions[risk] - .96), .45, .999)
                events[group] = _marginals(abilities[name], probability, sizes)
        yield case, (1 - share) * controls["experience"] + share * events[group], controls, diagnostics


def _losses(rows, p):
    layout = v1.labels._fast_layout(rows)
    return v1.labels._scores(p, layout)


def run(output):
    numerical_error = _numerical_check()
    pins = {}
    release, folder, evidence, dataset = replay.frozen._paths(pins)
    old_report, frozen, slopes = replay._recipe(pins)
    live_path = v1.serving.obstacle_release_path(v1.ROOT)
    v1._verified_release(v1.ROOT, release)
    common.require(live_path.parent == folder, "OBSTACLE_MIXTURE_LIVE_RELEASE")
    rows, _ = v1._dataset_rows(replay.frozen.DATA, dataset)
    board = _cases()
    store = ArtifactStore(output.resolve())
    registration = common.seal({
        "code_sha": common.file_sha(Path(__file__)), "data_sha": dataset["manifest_sha"],
        "release_sha": release["release_sha"], "experience_selection_sha": old_report["selection_sha"],
        "same_day_odds_used": False, "select_year": 2023, "holdouts": [2024, 2025, 2026, "original_morning"],
        "settings": board, "features": v1.inputs.FEATURES, "individual_finisher_q_inputs": RISK_COLUMNS,
        "prior_inputs": RISK_POOLS,
        "selection": "Per family select the least worst and best mean relative proper loss on 2023 versus the pre-existing frozen experience adjustment, then freeze.",
        "chronology": "Vintages match sealed v1 training and tune dates. New conditional estimator and completion regression are refit only on splits strictly before each historical test year. Morning uses real release bytes and only complete independently labelled outcomes.",
        "known_outcomes": "Historical reconstruction and the small original-morning set were used in earlier iterations. No post-freeze races.",
        "numeric_check_max_absolute": numerical_error,
    }, "registration_sha")
    store.write_json("registration.json", registration)

    def annual(year, cases):
        frame = rows.loc[rows.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        cutoff = date.fromisoformat(frame.race_date.min())
        train, tune = v1._training(rows, year, cutoff, release["recipe"]["window"])
        model, spec = v1._model(train, tune, release["recipe"], v1.inputs.FEATURES)
        result = list(_predictions(rows, frame, model, spec, year, cutoff, cases, frozen, slopes))
        if year >= 2024:
            saved = evidence["holdouts"][str(year)]["metrics"]["candidate"]
            exact = _losses(frame, result[0][2]["v1"])
            common.require(all(abs(saved[k] - exact[k]) < 1e-12 for k in STAGES), "OBSTACLE_MIXTURE_VINTAGE_CHANGED")
        return frame, result

    print("2023 development", flush=True)
    with threadpool_limits(limits=1):
        frame, trials = annual(2023, board)
        incumbent = _losses(frame, trials[0][2]["experience"])
        development = {case["id"]: _losses(frame, p) for case, p, _, _ in trials}
        distinct = len({hashlib.sha256(p.round(13).tobytes()).hexdigest() for _, p, _, _ in trials})

        def order(case, worst_first):
            relative = [development[case["id"]][k] / incumbent[k] - 1 for k in STAGES]
            keys = (max(relative), np.mean(relative)) if worst_first else (np.mean(relative), max(relative))
            return *keys, case["id"]

        picked = {}
        for name in sorted({case["family"] for case in board}):
            group = [case for case in board if case["family"] == name]
            for worst_first in (True, False):
                selected = min(group, key=lambda case: order(case, worst_first))
                picked[selected["id"]] = selected
        selection = common.seal({
            "registration_sha": registration["registration_sha"], "chosen": list(picked.values()),
            "development_baselines": {k: _losses(frame, p) for k, p in trials[0][2].items()},
            "development_losses": development, "distinct": distinct,
        }, "selection_sha")
        store.write_json("selection.json", selection)

        reports, seasons, hazard_checks = {}, [], {}
        for year in (2024, 2025, 2026):
            print(f"{year} fixed evaluation", flush=True)
            frame, predictions = annual(year, list(picked.values()))
            reports[str(year)] = {case["id"]: v1._quality(frame, p, controls) for case, p, controls, _ in predictions}
            seasons.append((frame, {case["id"]: p for case, p, _, _ in predictions}, predictions[0][2]))
            hazard_checks[str(year)] = {**predictions[0][3], "observed_finish_rate": float(frame.result_status.eq("finished").mean())}

        pooled_rows = pd.concat([season[0] for season in seasons], ignore_index=True)
        pooled_controls = {k: np.concatenate([season[2][k] for season in seasons]) for k in ("v1", "experience")}
        reports["pooled"] = {
            key: v1._quality(pooled_rows, np.concatenate([season[1][key] for season in seasons]), pooled_controls)
            for key in picked
        }

        print("original morning", flush=True)
        path = v1._manifest_file(replay.frozen.DATA, dataset, "morning-features.parquet")
        morning = pd.read_parquet(path).sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
        model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
        spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
        effective = date.fromisoformat(evidence["deployment_requested_date"])
        forecasts = list(_predictions(rows, morning, model, spec, effective.year + 1, effective, list(picked.values()), frozen, slopes))
        expected = evidence["morning"]["original_morning"]["output_sha256"]
        common.require(hashlib.sha256(forecasts[0][2]["v1"].tobytes()).hexdigest() == expected, "OBSTACLE_MIXTURE_MORNING_V1_CHANGED")
        saved_c7 = v1._read(replay.frozen.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1" / "report.json", "replay_sha")
        common.require(hashlib.sha256(forecasts[0][2]["experience"].round(12).tobytes()).hexdigest() == saved_c7["all_six_fields"]["prediction_sha"], "OBSTACLE_MIXTURE_MORNING_EXPERIENCE_CHANGED")
        official, settled = replay._outcomes(dataset, pins)
        morning = morning.merge(official, on=v1.KEYS, how="left", validate="one_to_one")
        common.require(morning.training_eligible.all() and morning.place_training_eligible.all(), "OBSTACLE_MIXTURE_MORNING_LABELS")
        reports["original_morning"] = {case["id"]: v1._quality(morning, p, controls) for case, p, controls, _ in forecasts}
        hazard_checks["original_morning"] = forecasts[0][3]

    comparisons = {
        key: {period: {
            base: {head: info[key]["metrics"]["candidate"][head] - info[key]["metrics"][base][head] for head in STAGES}
            for base in ("v1", "experience")}
            for period, info in reports.items()}
        for key in picked
    }
    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": selection["selection_sha"],
        "settings_checked": len(board), "distinct": distinct, "heldout_races": pooled_rows.race_id.nunique(),
        "original_morning_races": morning.race_id.nunique(), "supplement_sha": settled["manifest_sha"],
        "original_morning_c7_reproduced": True, "historical_v1_reproduced": True, "comparisons": comparisons,
        "hazard_summary": hazard_checks, "results": reports,
        "all_three_better_than_experience_every_period": [
            key for key, periods in comparisons.items()
            if all(max(v["experience"].values()) < 0 for v in periods.values())
        ],
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
