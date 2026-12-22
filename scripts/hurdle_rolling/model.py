"""One-field inference for the two-start gate and exact joint maiden podium."""

import itertools

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require

WEIGHT = 0.10
RECIPE = "joint_active_full_shared_48_10"
LOCK = "gate_sign_2_free"


def score(frame, fit):
    spec = fit["scaler"]
    values = frame[spec["features"]].to_numpy(float)
    norm = (values - spec["center"]) / spec["scale"]
    return (
        np.column_stack([np.ones(len(frame)), np.nan_to_num(norm).clip(-3, 3)])
        @ fit["beta"]
    )


def mass(base):
    return np.diff(
        np.column_stack([np.zeros(len(base)), base, np.ones(len(base))]), axis=1
    )


def balance(raw, logits):
    if not logits.any():
        return raw
    start = mass(raw)
    target = start.sum(0)
    x = start * np.exp(logits)
    for _ in range(250):
        x *= target / x.sum(0)
        x /= x.sum(1, keepdims=True)
        if abs(x.sum(0) - target).max() < 1e-13:
            return x[:, :3].cumsum(1)
    raise ValueError("HURDLE_FIELD_BALANCE")


def joint(base, tilt):
    """Explicit ordered triples for a single race. Match the offset before applying tilt."""
    slots = np.arange(3)
    triples = np.array(list(itertools.permutations(range(len(base)), 3)))

    def marginal(logits):
        v = logits[triples, slots].sum(1)
        w = np.exp(v - v.max())
        return (
            np.column_stack([np.bincount(idx, weights=w) for idx in triples.T])
            / w.sum()
        )

    target = mass(base)[:, :3]
    require(target.min() > 0, "HURDLE_FIELD_OFFSET")
    offset = np.log(target)
    for _ in range(500):
        for j in slots:
            offset[:, j] += np.log(target[:, j] / marginal(offset)[:, j])
        if abs(marginal(offset) - target).max() < 1e-11:
            return marginal(offset + tilt).cumsum(1)
    raise ValueError("HURDLE_FIELD_JOINT_CONVERGENCE")


def predict(frame, raw, models):
    require(
        frame.race_id.nunique() == frame.op.nunique() == 1, "HURDLE_FIELD_SINGLE_RACE"
    )
    two = frame.jump_starts.eq(2).to_numpy()
    if not two.any():
        return raw
    is_open = bool(frame.op.iloc[0])
    group = "open" if is_open else "maiden"
    common = score(frame, models["common"])

    def mid(local):
        logits = (common + score(frame, local)) * 0.5
        logits[~two] = 0
        return raw + 0.5 * (balance(raw, logits) - raw)

    fixed = mid(models[group])
    if is_open:
        extra = np.zeros((len(frame), 4))
        for name in ("promo", "veteran"):
            mask = two & frame.promoted.eq(int(name == "promo")).to_numpy()
            extra[mask] = score(frame.loc[mask], models["extra"][name])
        return fixed + 0.25 * (balance(fixed, extra) - fixed)

    weak = mid(models["weak"])
    rank = pd.Series(weak[:, 0]).rank(method="min", ascending=False).to_numpy()
    logwin = np.log(fixed[:, 0])
    middle = ((rank >= 4) & (rank <= 7)).astype(float)
    x = frame.assign(
        midprob=middle,
        topprob=(rank <= 3).astype(float),
        logwin=logwin,
        gap=fixed[:, 0] - fixed[:, 0].max(),
        two_gap=two * frame.idm_gap,
        two_clock=two * frame.last_clock,
        two_prob=two * logwin,
        one_mid=frame.one * middle,
        mid_gap=middle * frame.idm_gap,
    )
    podium = joint(fixed, score(x, models["joint"]))
    return fixed + WEIGHT * (podium - fixed)
