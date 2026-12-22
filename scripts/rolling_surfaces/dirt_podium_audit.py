"""Independently reconstruct mixing, fixed market groups and all point comparisons."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_podium_score as scores
from . import recheck_scores as legacy

fit = scores.fit
OUT, LOCK, c, K, BASE, EVENTS = fit.OUT, fit.LOCK, fit.c, fit.K, fit.BASE, fit.EVENTS


def independent(z, name):
    b = z[BASE].to_numpy(float)
    p = z[fit.FULL].to_numpy(float)
    expected = (b + p) / 2
    if name == LOCK:
        return expected
    rule, w, t = (
        "_" + name if name.startswith("w") and not name.startswith("workout") else name
    ).rsplit("_", 2)
    for j, tag in enumerate([w, t]):
        a = int(tag[1:]) / 100
        if not rule:
            expected[:, j] = (1 - a) * b[:, j] + a * p[:, j]
            continue
        if a == 0.5:
            continue
        sel = dict(
            high_win=z.base_win > 0.2,
            workout=z.workout_relative_index > 0.5,
            layoff=z.previous_days_ago > 84,
        )
        sel["any"] = sel["high_win"] | sel["workout"] | sel["layoff"]
        old = pd.Series(expected[:, j] - b[:, j])
        keep = old.mask(sel[rule].fillna(False) & old.gt(0), old * 2 * a)
        gain = keep.clip(lower=0).groupby(z.race_id).transform("sum")
        drop = -old.clip(upper=0).groupby(z.race_id).transform("sum")
        expected[:, j] = b[:, j] + keep.where(keep >= 0, keep * gain / drop)
    # Small fields retain the exact archived probabilities, including tied top2/place.
    small = z.groupby("race_id").win.transform("size").lt(8)
    expected[small] = b[small]
    return expected


def main():
    receipt = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert receipt["csv"] == c.file_sha(scores.DOC)
    assert c.file_sha(OUT / "fit.json") == receipt["fit"]
    assert not any(c.read(OUT / "fit.json")["clamped"].values())
    table = pd.read_csv(scores.DOC)
    z = pd.read_parquet(
        fit.old.OUT / "dirt.parquet", columns=K + EVENTS + BASE + fit.FULL
    )
    rows = fit.old.panel("dirt")
    z = z.merge(
        rows[K + ["workout_relative_index", "previous_days_ago"]],
        on=K,
        validate="one_to_one",
    )
    z[["new_" + k for k in EVENTS]] = z[BASE].to_numpy(float)
    prices, _, _ = legacy.tables()
    _, m = legacy.score.observations(z, prices, "base")
    keys = z.set_index(K).index
    groups = [
        keys.isin(m[m.market_group.eq(g)].set_index(K).index)
        for g in ["model_higher", "model_lower"]
    ]
    np.testing.assert_array_equal([g.sum() for g in groups], [4864, 14711])
    periods = {name: z.index.isin(q.index) for name, q in legacy.slices(z)}
    periods["2025+"] = z.race_date.ge("2025").to_numpy()
    y = z[EVENTS].to_numpy(float)

    def evaluate(p):
        out = {}
        for period, i in periods.items():
            log = -np.log(p[i & (y[:, 0] == 1), 0]).mean()
            brier = ((y[i, 1:] - p[i, 1:]) ** 2).mean(0)
            err = (
                np.mean([abs(y[i & g].mean(0) - p[i & g].mean(0)) for g in groups])
                * 100
            )
            out[period] = np.array([log, *brier, err])
        return out

    values = {"production": evaluate(z[BASE].to_numpy(float))}
    max_forecast = 0.0
    with np.load(OUT / "predictions.npz") as archive:
        for name in archive.files:
            yhat = independent(z, name)
            val = float(abs(yhat - archive[name]).max())
            assert (
                val < 1e-12
                and yhat.min() > 0
                and yhat.max() < 1
                and np.diff(yhat, axis=1).min() >= 0
            )
            max_forecast = max(max_forecast, val)
            values[name] = evaluate(yhat)
    max_score = 0.0
    keys = ["period", "reference", "arm"]
    assert not table.duplicated(keys).any() and len(table) == 1152
    for _, row in table.iterrows():
        actual = values[row.arm][row.period] - values[row.reference][row.period]
        diff = abs(
            actual - row[[k + "_delta" for k in scores.old.METRICS]].to_numpy(float)
        ).max()
        assert diff < 1e-11
        max_score = max(max_score, float(diff))
    result = dict(
        code=c.file_sha(Path(__file__)),
        score_sha=receipt["score_sha"],
        rows=len(table),
        max_forecast=max_forecast,
        max_score=max_score,
    )
    print(result)
    c.write(OUT / "audit.json", c.seal(result, "audit_sha"))


if __name__ == "__main__":
    main()
