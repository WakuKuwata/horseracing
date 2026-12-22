"""Learn gross single-win cash per 100 yen over every runner, including losers."""

import numpy as np


MODES = ("direct", "market_offset", "tail_components", "uncertainty_penalty", "equal_race")


def design(x, center, scale):
    x = np.asarray(x, dtype=np.float64)
    z = np.clip((np.where(np.isfinite(x), x, center) - center) / scale, -6, 6)
    return np.column_stack((np.ones(len(z)), z))


def standardization(x):
    valid = np.isfinite(x)
    count = np.maximum(1, valid.sum(axis=0))
    center = np.where(valid, x, 0).sum(axis=0) / count
    scaled = np.where(valid, x - center, 0)
    return center, np.maximum(np.sqrt(np.square(scaled).sum(axis=0) / count), 1e-8)


def fit_predict(train_x, test_x, train_sizes, train_cash, train_quote, test_quote, profile):
    mode, l2 = profile["mode"], profile["l2"]
    y = np.asarray(train_cash, dtype=float) / 100
    center, scale = standardization(train_x)
    train = design(train_x, center, scale)
    test = design(test_x, center, scale)
    assert mode in MODES and np.isfinite(y).all() and (y >= 0).all()
    weights = np.repeat(1 / train_sizes, train_sizes) if mode == "equal_race" else np.ones(len(train))
    weights /= weights.sum()
    weighted_design = train.T * weights
    gram = weighted_design @ train
    penalty = np.diag(np.r_[0, np.ones(train.shape[1] - 1)])
    target, adjustments = y[:, None], [1]
    if mode == "market_offset":
        target = (y - train_quote)[:, None]
    elif mode == "tail_components":
        levels = np.array([0, 2, 7, 20, 60], dtype=float)
        cumulative = np.maximum(0, y[:, None] - levels)
        target = np.diff(cumulative, axis=1, append=np.zeros((len(y), 1))) * -1
        adjustments = [1, 2, 4, 8, 16]
    elif mode == "uncertainty_penalty":
        target = np.column_stack((y, np.square(y)))
        adjustments = [1, 6]
    rhs = weighted_design @ target
    params = np.column_stack([np.linalg.solve(gram + l2 * factor * penalty, rhs[:, i])
                             for i, factor in enumerate(adjustments)])
    state = {"centers": center.tolist(), "scales": scale.tolist(), "coefficients": params.tolist(),
             "profile": profile, "train_rows": len(y), "training_nonwinners": int((y == 0).sum())}
    predicted = forecast(test, test_quote, params, profile)
    assert predicted.shape == (len(test),) and np.isfinite(predicted).all()
    return predicted, state


def forecast(test, quote, coefficients, profile):
    result = test @ coefficients
    mode = profile["mode"]
    if mode == "tail_components":
        # Cash contributions beyond each boundary are nonnegative.
        score = np.clip(result, 0, [2, 5, 13, 40, np.inf]).sum(axis=1)
    elif mode == "uncertainty_penalty":
        mean, second = result.T
        score = mean - profile.get("risk_aversion", 0.025) * np.sqrt(np.maximum(0, second - mean**2))
    elif mode == "market_offset":
        score = result[:, 0] + quote
    else:
        score = result[:, 0]
    return np.maximum(1e-12, score)


def predict(test_x, test_quote, state):
    test = design(test_x, np.array(state["centers"]), np.array(state["scales"]))
    return forecast(test, test_quote, np.array(state["coefficients"]), state["profile"])
