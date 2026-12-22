"""Reallocate incumbent win mass as field roles, pairwise contests or domain-balanced logits."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from scripts.jrdb_10am_structural_cash import standardization


MODES = ("role_mass", "role_within", "role_both", "duels", "domain_regret")


def ids(sizes):
    return np.repeat(np.arange(len(sizes)), sizes)


def normalize(values, group):
    return values / np.bincount(group, weights=values)[group]


def probability(logits, group):
    maxima = np.full(group.max() + 1, -np.inf)
    np.maximum.at(maxima, group, logits)
    return normalize(np.exp(logits - maxima[group]), group)


def matrix(x, center, scale):
    return np.clip(np.where(np.isfinite(x), (x - center) / scale, 0), -5, 5)


def population(x, race, role, anchor):
    # Role labels are pre-race rank within the field by early-position tendency.
    keys, group = np.unique(race * 3 + role, return_inverse=True)
    field = keys // 3
    mass = np.bincount(group, weights=anchor)
    own = anchor / mass[group]
    average = np.column_stack([np.bincount(group, weights=own * col) for col in x.T])
    return group, field, mass, own, average


def solve(x, profile, args):
    result = minimize(args, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      bounds=[(-2.0, 2.0)] * x.shape[1], options={"maxiter": profile["maxiter"], "ftol": 1e-9, "gtol": 1e-6})
    if not (result.success or result.status == 1) or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError(f"ANCHORED_ROLE_FIT_{result.status}")
    return {"coef": result.x.tolist(), "iterations": int(result.nit), "converged": bool(result.success), "objective": float(result.fun)}


def listwise(x, prior, group, hit, profile, domain=None):
    logp = np.log(normalize(prior, group))
    positive = np.flatnonzero(hit)
    active = np.bincount(group, weights=hit)[group]
    assert len(positive) and active.max() == 1
    l2 = profile["l2"]
    if domain is None:
        base_weight = active / len(positive)
    else:
        _, domain = np.unique(domain, return_inverse=True)
        winner_domain = domain[positive]
        domain_sizes = np.bincount(winner_domain)
        assert (domain_sizes > 0).all()
        temp = .020

    def objective(b):
        p = probability(logp + x @ b, group)
        regret = logp[positive] - np.log(p[positive])
        if domain is None:
            loss, weight = regret.mean(), base_weight
        else:
            averages = np.bincount(winner_domain, weights=regret) / domain_sizes
            logits = averages / temp
            loss = temp * (np.logaddexp.reduce(logits) - np.log(len(logits)))
            weight = active * (softmax(logits) / domain_sizes)[domain]
        gradient = x.T @ ((p - hit) * weight)
        return loss + .5 * l2 * (b @ b), gradient + l2 * b

    return solve(x, profile, objective)


def pairwise(x, anchor, race, sizes, won, profile):
    winner = np.flatnonzero(won)
    rivals = ~won
    field = race[rivals]
    difference = x[winner[field]] - x[rivals]
    odds_offset = np.log(anchor[winner[field]]) - np.log(anchor[rivals])
    weight = 1 / (sizes[field] - 1) / len(sizes)
    l2 = profile["l2"]

    def objective(b):
        score = odds_offset + difference @ b
        loss = weight @ np.logaddexp(0, -score)
        grad = -difference.T @ (weight * expit(-score))
        return loss + .5 * l2 * (b @ b), grad + l2 * b

    return solve(difference, profile, objective)


def predict(test_x, test_sizes, test_anchor, test_role, state):
    race = ids(test_sizes)
    x = matrix(test_x, state["center"], state["scale"])
    p0 = normalize(test_anchor, race)
    rate = state["profile"]["strength"]
    parts = state["models"]
    if "field" in parts:
        p = probability(np.log(p0) + rate * (x @ parts["field"]["coef"]), race)
    else:
        group, fields, mass, own, average = population(x, race, test_role, p0)
        if "mass" in parts:
            mass = probability(np.log(mass) + rate * (average @ parts["mass"]["coef"]), fields)
        if "within" in parts:
            own = probability(np.log(own) + rate * (x @ parts["within"]["coef"]), group)
        p = mass[group] * own
    raw = p * np.bincount(race, weights=test_anchor)[race]
    invalid = np.bincount(race, weights=raw > 1)[race] > 0
    return np.where(invalid, test_anchor, raw)


def fit_predict(train_x, test_x, train_sizes, test_sizes, train_won, train_anchor, test_anchor, train_role, test_role, train_domain, profile):
    mode = profile["mode"]
    assert mode in MODES
    center, scale = standardization(train_x)
    x = matrix(train_x, center, scale)
    race = ids(train_sizes)
    assert np.array_equal(race[train_won], np.arange(len(train_sizes)))
    anchor = normalize(train_anchor, race)
    fitted = {}
    if mode == "duels":
        fitted["field"] = pairwise(x, anchor, race, train_sizes, train_won, profile)
    elif mode == "domain_regret":
        fitted["field"] = listwise(x, anchor, race, train_won, profile, train_domain)
    else:
        group, fields, mass, own, average = population(x, race, train_role, anchor)
        if mode in {"role_mass", "role_both"}:
            won_group = np.bincount(group, weights=train_won).astype(bool)
            fitted["mass"] = listwise(average, mass, fields, won_group, profile)
        if mode in {"role_within", "role_both"}:
            fitted["within"] = listwise(x, own, group, train_won, profile)
    state = {"profile": profile, "center": center.tolist(), "scale": scale.tolist(), "models": fitted}
    return predict(test_x, test_sizes, test_anchor, test_role, state), state
