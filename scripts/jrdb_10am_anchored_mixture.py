"""Learn race mixtures around an existing win forecast while preserving its mass."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from threadpoolctl import threadpool_limits

from scripts import jrdb_10am_structural_scenarios as scenarios


MODES = ("single", "constant", "gated", "anchor_component", "band_locked")


def _inputs(values, sizes, anchor):
    x, p = np.asarray(values, dtype=float), np.asarray(anchor, dtype=float)
    if x.ndim != 2 or not x.shape[1] or np.isinf(x).any():
        raise ValueError("ANCHOR_MIX_FEATURES_INVALID")
    if p.shape != (len(x),) or not np.isfinite(p).all() or (p <= 0).any() or (p > 1).any():
        raise ValueError("ANCHOR_MIX_PROBABILITIES_INVALID")
    return x, p, *scenarios._layout(sizes, len(x))


def _bands(p, starts, group):
    rows = np.arange(len(p))
    order = np.lexsort((rows, -p, group))
    ranks = rows - starts[group[order]] + 1
    band = 3 * group[order] + np.searchsorted([3, 9], ranks)
    band_start = np.r_[0, np.flatnonzero(band[1:] != band[:-1]) + 1]
    counts = np.diff(np.r_[band_start, len(p)])
    return order, counts, band_start


def _anchor_design(x, counts, starts, positions):
    mean, scale = scenarios._scales(x)
    standardized = scenarios._standardize(x, mean, scale)
    race_mean, race_scale = scenarios._scales(scenarios._race_context(standardized, counts, starts, positions))
    context = scenarios._gate(standardized, counts, starts, positions, race_mean, race_scale)
    return standardized, context, mean, scale, race_mean, race_scale


def _fit_anchor_component(x, p, counts, starts, group, won, profile):
    positions = list(profile.get("gate_columns", range(min(4, x.shape[1]))))
    if len(set(positions)) != len(positions) or any(int(i) != i or not 0 <= i < x.shape[1] for i in positions):
        raise ValueError("ANCHOR_MIX_GATE_COLUMNS_INVALID")
    positions = [int(i) for i in positions]
    design, z, mean, scale, race_mean, race_scale = _anchor_design(x, counts, starts, positions)
    offset = np.log(p)
    baseline = np.log(p[won] / np.add.reduceat(p, starts))
    y = won.astype(float)
    d = design.shape[1]
    reg = float(profile["l2"])
    gate_reg = float(profile["gate_l2"])
    center = np.r_[np.zeros(d), -0.85, np.zeros(z.shape[1] - 1)]
    penalties = np.r_[np.full(d, reg), np.full(z.shape[1], gate_reg)]

    def objective(value):
        probs, centered, denom = scenarios._probability(offset + design @ value[:d], starts, group)
        logit = z @ value[d:]
        free = log_expit(logit) + centered[won] - np.log(denom)
        fixed = log_expit(-logit) + baseline
        mixed = np.logaddexp(free, fixed)
        responsibility = np.exp(free - mixed)
        diff = value - center
        loss = -mixed.mean() + .5 * np.dot(penalties, diff * diff)
        beta = design.T @ ((probs - y) * responsibility[group]) / len(counts)
        gate = z.T @ (expit(logit) - responsibility) / len(counts)
        return loss, np.r_[beta, gate] + penalties * diff

    with threadpool_limits(limits=1, user_api="blas"):
        fit = minimize(objective, center, jac=True, method="L-BFGS-B",
                       options={"maxiter": profile["maxiter"], "ftol": 1e-7, "gtol": 1e-5})
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all() or (not fit.success and fit.status != 1):
        raise ValueError(f"ANCHOR_MIX_OPTIMIZATION_FAILED_{fit.status}")
    return {"mean": mean.tolist(), "scale": scale.tolist(), "gate_mean": race_mean.tolist(), "gate_scale": race_scale.tolist(),
            "gate_columns": positions, "correction": fit.x[:d].tolist(), "gate_weights": fit.x[d:].tolist(),
            "optimizer_converged": bool(fit.success), "iterations": int(fit.nit), "objective": float(fit.fun)}


def _raw_adjustment(x, p, counts, starts, group, state):
    mode, model = state["mode"], state["model"]
    mass = np.add.reduceat(p, starts)
    if mode == "anchor_component":
        design = scenarios._standardize(x, np.asarray(model["mean"]), np.asarray(model["scale"]))
        z = scenarios._gate(design, counts, starts, model["gate_columns"], np.asarray(model["gate_mean"]), np.asarray(model["gate_scale"]))
        with threadpool_limits(limits=1, user_api="blas"):
            q = scenarios._probability(np.log(p) + design @ np.asarray(model["correction"]), starts, group)[0]
            gate = expit(z @ np.asarray(model["gate_weights"]))[group]
        return (1 - gate) * p + gate * q * mass[group]
    if mode == "band_locked":
        order, band_counts, band_starts = _bands(p, starts, group)
        band_group = np.repeat(np.arange(len(band_counts)), band_counts)
        multi = band_counts > 1
        selected = order[multi[band_group]]
        forecast = p.copy()
        if len(selected):
            totals = np.add.reduceat(p[order], band_starts)[multi]
            probs = scenarios.predict(x[selected], band_counts[multi], p[selected], model)
            forecast[selected] = probs * np.repeat(totals, band_counts[multi])
        return forecast
    q = scenarios.predict(x, counts, p, model)
    return q * mass[group]


def predict(test_x, test_sizes, test_anchor, state):
    x, p, counts, starts, group = _inputs(test_x, test_sizes, test_anchor)
    forecast = _raw_adjustment(x, p, counts, starts, group, state)
    if not np.isfinite(forecast).all() or (forecast <= 0).any():
        raise ValueError("ANCHOR_MIX_ADJUSTMENT_INVALID")
    invalid = np.maximum.reduceat(forecast, starts) > 1
    forecast = np.where(invalid[group], p, forecast)
    if not np.allclose(np.add.reduceat(forecast, starts), np.add.reduceat(p, starts), atol=1e-13, rtol=0):
        raise ValueError("ANCHOR_MIX_MASS_CHANGED")
    return forecast


def fit_predict(train_x, test_x, train_sizes, test_sizes, train_won, train_anchor, test_anchor, profile):
    """Fit a prior-year fold, returning raw output and auditable learned parameters."""
    x, p, counts, starts, group = _inputs(train_x, train_sizes, train_anchor)
    y = np.asarray(train_won)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or not (np.add.reduceat(y.astype(int), starts) == 1).all():
        raise ValueError("ANCHOR_MIX_ONE_WINNER_REQUIRED")
    won = y.astype(bool)
    options = {"l2": .035, "tilt_l2": .025, "gate_l2": .06, "maxiter": 60, **profile}
    mode = options["mode"]
    if (mode not in MODES or not np.isfinite([options["l2"], options["tilt_l2"], options["gate_l2"]]).all()
            or min(options["l2"], options["tilt_l2"], options["gate_l2"]) <= 0 or options["maxiter"] <= 0):
        raise ValueError("ANCHOR_MIX_PROFILE_INVALID")
    objective_groups = len(counts)
    if mode == "anchor_component":
        model = _fit_anchor_component(x, p, counts, starts, group, won, options)
    else:
        options["scenarios"] = 1 if mode == "single" else 2
        options["gate"] = "constant" if mode in {"single", "constant"} else "race"
        if mode == "band_locked":
            order, band_counts, band_starts = _bands(p, starts, group)
            proper = (band_counts > 1) & (np.add.reduceat(won[order].astype(int), band_starts) == 1)
            order = order[np.repeat(proper, band_counts)]
            counts = band_counts[proper]
            objective_groups = len(counts)
            x, p, won = x[order], p[order], won[order]
        # The underlying trainer requires a held forecast. This isolated prediction
        # uses the first training group, and the audited held prediction is made below.
        sample = counts[:1]
        _, model = scenarios.fit_predict(x, x[:sum(sample)], counts, sample, won, p, p[:sum(sample)], options)
    state = {"mode": mode, "model": model, "objective_races": objective_groups}
    return predict(test_x, test_sizes, test_anchor, state), state
