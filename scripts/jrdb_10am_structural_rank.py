"""Fit one race-level Plackett–Luce model from ordered finish prefixes."""

import numpy as np
from scipy.optimize import minimize

from scripts.jrdb_race_probe190 import objective as race


CLIP = 6.0


def _matrix(train, test):
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or not len(train) or train.shape[1] != test.shape[1] or not train.shape[1]:
        raise ValueError("RANK_FEATURE_MATRIX_INVALID")
    if np.isinf(train).any() or np.isinf(test).any():
        raise ValueError("RANK_FEATURE_INFINITY")
    finite = np.isfinite(train)
    counts = np.maximum(finite.sum(axis=0), 1)
    center = np.where(finite, train, 0).sum(axis=0) / counts
    difference = np.where(finite, train - center, 0)
    scale = np.sqrt(np.square(difference).sum(axis=0) / counts)
    scale = np.where(scale > 1e-10, scale, 1)
    fitted = np.clip(difference / scale, -CLIP, CLIP)
    held = np.clip(np.where(np.isfinite(test), (test - center) / scale, 0), -CLIP, CLIP)
    return fitted, held, center, scale


def _market_offset(probs, rows, weight):
    if weight == 0:
        return np.zeros(rows)
    values = np.asarray(probs, dtype=float)
    if values.shape != (rows,) or not np.isfinite(values).all() or np.any(values <= 0) or np.any(values > 1):
        raise ValueError("RANK_MARKET_PROBABILITY_INVALID")
    return weight * np.log(values)


def _rank_layout(counts, won, finish, top_k, decay, equal_races):
    """Keep all entrants in risk sets and stop at the first ambiguous placing."""
    slots = np.arange(counts.max())
    live = slots < counts[:, None]
    finish = np.asarray(finish, dtype=float)
    if finish.shape != won.shape or np.any(np.isfinite(finish[won]) & (finish[won] != 1)):
        raise ValueError("RANK_FINISH_WINNER_CONFLICT")
    valid = np.isfinite(finish) & (finish >= 1) & (finish == np.floor(finish))
    if np.any(valid & ~won & (finish == 1)):
        raise ValueError("RANK_DUPLICATE_WINNER")
    rank = np.where(won, 1, np.where(valid, finish, np.inf))
    order = np.lexsort((rank, np.repeat(np.arange(len(counts)), counts)))
    grid = np.full(live.shape, np.inf)
    grid[live] = rank[order]
    # A tie at rank k censors stage k rather than selecting one tied horse first.
    ordered = live & (grid == slots + 1)
    ordered[:, :-1] &= grid[:, :-1] != grid[:, 1:]
    prefix = np.logical_and.accumulate(ordered, axis=1)
    used = prefix & (slots < counts[:, None] - 1)
    if top_k:
        used &= slots < top_k
    stage_weight = np.where(used, np.power(decay, slots), 0)
    if equal_races:
        stage_weight /= stage_weight.sum(axis=1, keepdims=True)
    if not used[:, 0].all():
        raise ValueError("RANK_WINNER_NOT_IN_PREFIX")
    return live, order, stage_weight


def _ordered_loss(utility, weight):
    # Standard Plackett–Luce loss of the observed prefix, vectorized over races.
    # Padding is -inf and has zero stage weight. Missing places and ties still
    # participate as possible outcomes until right-censoring starts.
    centered = utility - np.max(utility, axis=1, keepdims=True)
    values = np.exp(centered)
    denominators = np.cumsum(values[:, ::-1], axis=1)[:, ::-1]
    used = weight > 0
    safe = denominators[used]
    if np.all(safe > 1e-200):
        loss = np.sum(weight[used] * (np.log(safe) - centered[used]))
        ratios = np.zeros_like(denominators)
        ratios[used] = weight[used] / safe
        gradient = values * np.cumsum(ratios, axis=1) - weight
        return loss, gradient
    # If a suffix is numerically tiny, use log-sum-exp for both recurrences.
    risk = np.logaddexp.accumulate(utility[:, ::-1], axis=1)[:, ::-1]
    log_ratios = np.full_like(risk, -np.inf)
    log_ratios[used] = np.log(weight[used]) - risk[used]
    loss = np.sum(weight[used] * (risk[used] - utility[used]))
    gradient = np.exp(utility + np.logaddexp.accumulate(log_ratios, axis=1)) - weight
    return loss, gradient


def fit_predict(train_x, test_x, train_sizes, test_sizes, train_won, train_finish, train_market, test_market, profile):
    """Train on past races and return held within-race winner probabilities."""
    top_k = profile["top_k"]
    l2 = float(profile["l2"])
    decay = float(profile.get("decay", 1.0))
    market_weight = float(profile.get("market_weight", 0.0))
    maxiter = profile.get("maxiter", 32)
    equal_races = bool(profile.get("equal_race_weight", True))
    if (type(top_k) is not int or top_k < 0 or not np.isfinite(l2) or l2 <= 0
            or not 0 < decay <= 1 or not np.isfinite(market_weight) or market_weight < 0 or type(maxiter) is not int or maxiter < 1):
        raise ValueError("RANK_PROFILE_INVALID")
    train, test, center, scale = _matrix(train_x, test_x)
    labels, counts, starts = race.validate_labels(train_won, train_sizes)
    race.layout(test_sizes, len(test))
    train_offset = _market_offset(train_market, len(train), market_weight)
    test_offset = _market_offset(test_market, len(test), market_weight)
    won = labels.astype(bool)
    if top_k == 1:
        design = train
        stages = len(counts)
        stage_count = stages

        def objective(params):
            utility = train_offset + design @ params
            centered = utility - np.repeat(np.maximum.reduceat(utility, starts), counts)
            values = np.exp(centered)
            partition = np.add.reduceat(values, starts)
            chance = values / np.repeat(partition, counts)
            value = np.mean(np.log(partition) - centered[won])
            derivative = design.T @ (chance - labels) / stages
            return value + .5 * l2 * (params @ params), derivative + l2 * params
    else:
        live, order, weight = _rank_layout(counts, won, train_finish, top_k, decay, equal_races)
        design = np.ascontiguousarray(train[order])
        base = train_offset[order]
        stage_count = int(np.count_nonzero(weight))
        stages = float(weight.sum())
        utility = np.full(live.shape, -np.inf)

        def objective(params):
            utility[live] = base + design @ params
            loss, gradient = _ordered_loss(utility, weight)
            derivative = design.T @ gradient[live] / stages
            return loss / stages + .5 * l2 * (params @ params), derivative + l2 * params

    fit = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                   bounds=[(-6.0, 6.0)] * design.shape[1], options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-5})
    if not (fit.success or fit.status == 1) or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise ValueError(f"RANK_OPTIMIZATION_FAILED_{fit.status}")
    pred = race.probabilities(test_offset + test @ fit.x, test_sizes)
    return pred, {"method": "plackett_luce", "observed_stages": stage_count, "training_races": len(counts),
                  "converged": bool(fit.success), "iterations": int(fit.nit), "objective": float(fit.fun),
                  "coefficient": fit.x.tolist(), "center": center.tolist(), "scale": scale.tolist(),
                  "feature_clip": CLIP, "top_k": top_k, "l2": l2, "decay": decay, "equal_race_weight": equal_races,
                  "market_weight": market_weight}
