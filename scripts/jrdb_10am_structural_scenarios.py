"""Race-level latent mixture trained on pre-race fields and actual winners."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from threadpoolctl import threadpool_limits


def _layout(sizes, row_count):
    raw = np.asarray(sizes)
    counts = raw.astype(np.int64)
    if counts.ndim != 1 or not len(counts) or not np.array_equal(counts, raw) or (counts < 2).any() or counts.sum() != row_count:
        raise ValueError("SCENARIO_RACE_LAYOUT_INVALID")
    return counts, np.r_[0, np.cumsum(counts)[:-1]], np.repeat(np.arange(len(counts)), counts)


def _offset(market, row_count):
    score = np.asarray(market, dtype=float)
    if score.shape != (row_count,) or not np.isfinite(score).all() or (score <= 0).any():
        raise ValueError("SCENARIO_ANCHOR_INVALID")
    return np.log(score)


def _scales(values):
    valid = np.isfinite(values)
    count = np.maximum(valid.sum(axis=0), 1)
    finite = np.where(valid, values, 0.0)
    mean = finite.sum(axis=0) / count
    variance = np.square(np.where(valid, finite - mean, 0.0)).sum(axis=0) / count
    return mean, np.where(variance > 1e-12, np.sqrt(variance), 1.0)


def _standardize(values, mean, scale):
    centered = (values - mean) / scale
    return np.ascontiguousarray(np.clip(np.where(np.isfinite(centered), centered, 0.0), -6.0, 6.0))


def _race_context(x, counts, starts, positions):
    if not positions:
        return np.empty((len(counts), 0))
    components = x[:, positions]
    mean = np.add.reduceat(components, starts, axis=0) / counts[:, None]
    ms = np.add.reduceat(components * components, starts, axis=0) / counts[:, None]
    spread = np.sqrt(np.maximum(ms - mean * mean, 0.0))
    return np.column_stack([mean, spread])


def _gate(x, counts, starts, positions, mean, scale):
    context = _race_context(x, counts, starts, positions)
    return np.column_stack([np.ones(len(counts)), _standardize(context, mean, scale)])


def _probability(scores, starts, group):
    centered = scores - np.maximum.reduceat(scores, starts)[group]
    mass = np.exp(centered)
    denom = np.add.reduceat(mass, starts)
    return mass / denom[group], centered, denom


def predict(test_x, test_sizes, test_market, model):
    """Apply persisted parameters to race-contiguous rows and return normalized win probabilities."""
    raw = np.asarray(test_x, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(model["mean"]):
        raise ValueError("SCENARIO_FEATURE_SHAPE_CHANGED")
    counts, starts, group = _layout(test_sizes, len(raw))
    offset = _offset(test_market, len(raw))
    x = _standardize(raw, np.asarray(model["mean"]), np.asarray(model["scale"]))
    with threadpool_limits(limits=1, user_api="blas"):
        base = offset + x @ np.asarray(model["base"])
        if model["scenarios"] == 1:
            p = _probability(base, starts, group)[0]
        else:
            z = _gate(x, counts, starts, model["gate_columns"], np.asarray(model["gate_mean"]), np.asarray(model["gate_scale"]))
            gate = expit(z @ np.asarray(model["gate_weights"]))[group]
            tilt = x @ np.asarray(model["tilt"])
            left = _probability(base + tilt, starts, group)[0]
            right = _probability(base - tilt, starts, group)[0]
            p = gate * left + (1 - gate) * right
    if not np.isfinite(p).all() or (p <= 0).any() or not np.allclose(np.add.reduceat(p, starts), 1.0, atol=1e-13, rtol=0):
        raise ValueError("SCENARIO_PREDICTION_NOT_NORMALIZED")
    return p


def fit_predict(train_x, test_x, train_sizes, test_sizes, train_won, train_market, test_market, profile):
    """Minimize one winner log-likelihood per race, marginalizing its shared two-state gate."""
    raw = np.asarray(train_x, dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 1:
        raise ValueError("SCENARIO_FEATURES_REQUIRED")
    n, features = raw.shape
    counts, starts, group = _layout(train_sizes, n)
    offset = _offset(train_market, n)
    y = np.asarray(train_won, dtype=float)
    if y.shape != (n,) or not np.isin(y, [0.0, 1.0]).all() or not (np.add.reduceat(y, starts) == 1).all():
        raise ValueError("SCENARIO_ONE_WINNER_PER_RACE_REQUIRED")
    won = y.astype(bool)
    groups = len(counts)
    scenarios = int(profile.get("scenarios", profile.get("components", 2)))
    gate_kind = profile.get("gate", "race")
    if scenarios not in {1, 2} or gate_kind not in {"race", "constant"}:
        raise ValueError("SCENARIO_PROFILE_UNSUPPORTED")
    positions = list(profile.get("gate_columns", range(min(features, 4)))) if scenarios == 2 and gate_kind == "race" else []
    if len(set(positions)) != len(positions) or any(int(i) != i or not 0 <= i < features for i in positions):
        raise ValueError("SCENARIO_GATE_COLUMNS_INVALID")
    positions = [int(i) for i in positions]
    l2 = float(profile.get("l2", .02))
    tilt_l2 = float(profile.get("tilt_l2", .35 * l2))
    gate_l2 = float(profile.get("gate_l2", l2))
    steps = int(profile.get("maxiter", 22))
    if not np.isfinite([l2, tilt_l2, gate_l2]).all() or min(l2, tilt_l2, gate_l2) < 0 or steps <= 0:
        raise ValueError("SCENARIO_REGULARIZATION_INVALID")
    mean, scale = _scales(raw)
    x = _standardize(raw, mean, scale)
    race_mean, race_scale = _scales(_race_context(x, counts, starts, positions))
    z = _gate(x, counts, starts, positions, race_mean, race_scale)

    def single(value):
        p, centered, denom = _probability(offset + x @ value, starts, group)
        loss = np.mean(np.log(denom) - centered[won]) + .5 * l2 * np.dot(value, value)
        return loss, x.T @ (p - y) / groups + l2 * value

    def mixture(value):
        beta, delta, alpha = value[:features], value[features:2 * features], value[2 * features:]
        base, tilt = offset + x @ beta, x @ delta
        a, a_centered, a_denom = _probability(base + tilt, starts, group)
        b, b_centered, b_denom = _probability(base - tilt, starts, group)
        logit = z @ alpha
        left = log_expit(logit) + a_centered[won] - np.log(a_denom)
        right = log_expit(-logit) + b_centered[won] - np.log(b_denom)
        log_mix = np.logaddexp(left, right)
        responsibility = np.exp(left - log_mix)
        row_weight = responsibility[group]
        grad_a = (a - y) * row_weight
        grad_b = (b - y) * (1.0 - row_weight)
        loss = -log_mix.mean() + .5 * (l2 * np.dot(beta, beta) + tilt_l2 * np.dot(delta, delta) + gate_l2 * np.dot(alpha, alpha))
        grad_base = x.T @ (grad_a + grad_b) / groups + l2 * beta
        grad_tilt = x.T @ (grad_a - grad_b) / groups + tilt_l2 * delta
        grad_gate = z.T @ (expit(logit) - responsibility) / groups + gate_l2 * alpha
        return loss, np.r_[grad_base, grad_tilt, grad_gate]

    initial = np.zeros(features if scenarios == 1 else 2 * features + z.shape[1])
    if scenarios == 2:
        rng = np.random.default_rng(int(profile.get("seed", 231)))
        separation = float(profile.get("initial_separation", .6))
        if not np.isfinite(separation) or separation <= 0:
            raise ValueError("SCENARIO_INITIAL_SEPARATION_INVALID")
        initial[features:2 * features] = rng.normal(size=features) * separation / np.sqrt(features)
    loss = single if scenarios == 1 else mixture
    with threadpool_limits(limits=1, user_api="blas"):
        initial_loss = float(loss(initial)[0])
        result = minimize(loss, initial, method="L-BFGS-B", jac=True, options={"maxiter": steps, "ftol": 1e-7, "gtol": 1e-5})
    if (not np.isfinite(result.x).all() or not np.isfinite(result.fun) or result.fun > initial_loss + 1e-12
            or (not result.success and result.status != 1)):
        raise ValueError(f"SCENARIO_OPTIMIZATION_FAILED_{result.status}")
    model = {"scenarios": scenarios, "base": result.x[:features].tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
             "gate_columns": positions, "gate_mean": race_mean.tolist(), "gate_scale": race_scale.tolist(),
             "tilt": result.x[features:2 * features].tolist(), "gate_weights": result.x[2 * features:].tolist(),
             "initial_loss": initial_loss, "objective": float(result.fun), "iterations": int(result.nit),
             "optimizer_converged": bool(result.success), "function_evaluations": int(result.nfev)}
    return predict(test_x, test_sizes, test_market, model), model
