"""Per-head correction weights, with strict chronological and whole-race limits."""

from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from .dirt_end5_fit import DAYS, K, OUT, up, c, cols, read, save
from . import dirt_joint_score as paired

REFS = ["v33", "end5"]
EVENTS = paired.EVENTS
DOC = c.ROOT / "docs/research/dirt-end5.csv"
DECISIONS = DOC.with_name("dirt-end5-decisions.csv")
PRIOR = "v33_joint5"


def adjust(z, weights):
    a = z[cols(PRIOR)].to_numpy(float)
    b = z[cols("end5")].to_numpy(float)
    candidate = a + (b - a) * weights
    # A common step per race toward the full correction preserves all three totals.
    delta = candidate - b
    cap = np.diff(b, axis=1, prepend=0.0, append=1.0)
    change = np.diff(delta, axis=1, prepend=0.0, append=0.0)
    bound = np.where(change < 0, cap / np.maximum(-change, 1e-30), np.inf).min(1)
    start = np.flatnonzero(~z.race_id.duplicated())
    alpha = np.minimum(1.0, np.minimum.reduceat(bound, start) * 0.999999)
    result = b + np.repeat(alpha, np.diff(np.r_[start, len(z)]))[:, None] * delta
    return result, int((alpha < 1).sum())


def learn(train, history_races):
    if train.empty:
        return [0.5] * 3
    y = train[EVENTS].to_numpy(float)
    base = train[cols(PRIOR)].to_numpy(float)
    delta = train[cols("end5")].to_numpy(float) - base
    weights = []
    for i in range(3):
        if i == 0:
            hit = y[:, 0] == 1
            a = base[hit, 0]
            d = delta[hit, 0]
            strength = history_races * np.mean((d / a) ** 2)

            def loss(w):
                return -np.log(a + w * d).sum() + 0.5 * strength * (w - 0.5) ** 2

            weight = minimize_scalar(loss, bounds=(0, 1), method="bounded").x
        else:
            d = delta[:, i]
            ss = d @ d
            strength = ss * history_races / train.race_id.nunique()
            weight = np.clip(
                (d @ (y[:, i] - base[:, i]) + 0.5 * strength)
                / max(ss + strength, 1e-18),
                0.0,
                1.0,
            )
        weights.append(float(weight))
    return weights


def weights(z):
    models = {}
    for k in DAYS:
        start, stop, _ = up.cuts(k)
        train = z[z.race_date.between(start, stop) & z.field_size.ge(8)]
        assert train.empty or train.race_date.max() <= stop < k
        models[k] = dict(
            races=train.race_id.nunique(),
            last=None if train.empty else train.race_date.max(),
            ridge500=learn(train, 500),
            ridge2000=learn(train, 2000),
        )
    return models


def strength(z, models):
    output = {}
    fields = K + cols(PRIOR) + cols("end5")
    moves = {}
    for i, name in enumerate(EVENTS):
        for pct in (0, 50):
            coef = np.ones(3)
            coef[i] = pct / 100
            tag = f"scale_{name}_{pct}"
            output[tag], moves[tag] = adjust(z[fields], coef)
    for arm in ("ridge500", "ridge2000"):
        blocks = []
        moves[arm] = 0
        for k in DAYS:
            _, _, end = up.cuts(k)
            test = z.loc[z.race_date.between(k, end, inclusive="left"), fields]
            pred, limited = adjust(test, models[k][arm])
            moves[arm] += limited
            blocks.append(pred)
        output[arm] = np.vstack(blocks)
    return output, moves


def freeze():
    proof = read("interventions")
    path = OUT / "interventions.parquet"
    assert proof["sha"] == c.file_sha(path) and proof["odds_invariant"]
    z = pd.read_parquet(path)
    models = weights(z)
    extra, moves = strength(z, models)
    for v in (1.1, 999.9):
        probe = z.assign(win_odds=v, place_odds=v, odds10_win=v, odds10_place=v)
        assert weights(probe) == models
        verify, _ = strength(probe, models)
        for tag, p in extra.items():
            np.testing.assert_array_equal(p, verify[tag])
    for tag, p in extra.items():
        z[cols(tag)] = p
    z = z.drop(columns=cols(PRIOR))
    arms = proof["arms"] + list(extra)
    start = np.flatnonzero(~z.race_id.duplicated())
    small = z.field_size.lt(8)
    for arm in REFS + arms:
        p = z[cols(arm)].to_numpy(float)
        assert p.min() > 0 and p.max() < 1 and np.diff(p, axis=1).min() >= 0
        np.testing.assert_array_equal(p[small], z.loc[small, cols("v33")])
        np.testing.assert_allclose(
            np.add.reduceat(p, start, axis=0),
            np.add.reduceat(z[EVENTS].to_numpy(float), start, axis=0),
            rtol=0,
            atol=1e-10,
        )
    path = OUT / "predictions.parquet"
    z.to_parquet(path, index=False)
    save(
        "predictions",
        dict(
            arms=arms,
            limited=moves,
            source=proof["sha256"],
            models=models,
            code=c.file_sha(Path(__file__)),
            sha=c.file_sha(path),
            odds_invariant=True,
        ),
    )


def evaluate():
    proof = read("predictions")
    assert proof["sha"] == c.file_sha(OUT / "predictions.parquet")
    z = pd.read_parquet(OUT / "predictions.parquet")
    prices, _, sha = paired.score.prior.tables()
    z[cols("cap")] = z[cols("v33")].to_numpy(float)
    z = paired.old.market(z, "v33", prices)
    with patch.object(paired, "REFS", REFS):
        df = paired.compare(z, REFS + proof["arms"])
    dec = pd.DataFrame(paired.decision(df))
    passed = dec.groupby("arm").eligible.all()
    df.to_csv(DOC, index=False)
    dec.to_csv(DECISIONS, index=False)
    save(
        "scores",
        dict(
            sha=c.file_sha(DOC),
            decisions=c.file_sha(DECISIONS),
            prices=sha,
            eligible=passed[passed].index.tolist(),
            pred=proof["sha256"],
        ),
    )
    print(len(df), passed[passed].index.tolist())


if __name__ == "__main__":
    freeze()
    evaluate()
