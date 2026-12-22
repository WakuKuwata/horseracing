"""Selection sensitivity across the 40 paired strategies on 2024 through 2026-11-01."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import turf_layers_score as score
from .turf_layers import OUT, KEYS, a, save


def main():
    rows, probs, digests = score.read()
    data = json.loads((OUT / "evaluation.json").read_text())
    assert data["sha"] == digests
    labels = pd.concat(
        [pd.read_parquet(OUT / f"{k}_groups.parquet") for k in ("separate", "recent")],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(rows[KEYS], labels[KEYS])
    groups = labels.market_group.fillna("missing").to_numpy()
    pooled = score.analysis(rows, probs, groups, True)
    # Simultaneous upper confidence bounds for all 40 x 4 deltas. Bootstrap
    # one set of date counts per draw, preserving between-strategy dependence.
    y = rows[["win", "top2", "place"]].to_numpy(float)
    won = y[:, 0] == 1
    days, dates = pd.factorize(rows.race_date, sort=True)
    n = len(dates)
    draws = (
        np.random.default_rng(45821)
        .multinomial(n, np.full(n, 1 / n), size=10000)
        .astype(float)
    )

    def avg(x, use):
        daily = np.zeros((n, x.shape[1]))
        np.add.at(daily, days[use], x[use])
        return (draws @ daily) / (draws @ np.bincount(days[use], minlength=n))[:, None]

    metrics = [avg(-np.log(probs[:, :, 0].clip(1e-15)), won)]
    for j in (1, 2):
        metrics.append(
            avg((probs[:, :, j] - y[:, None, j]) ** 2, np.ones(len(rows), bool))
        )
    market = []
    for group in ("model_higher", "model_lower"):
        for j in range(3):
            market.append(abs(avg(probs[:, :, j] - y[:, None, j], groups == group)))
    metrics.append(np.mean(market, axis=0))
    block = np.stack(metrics, axis=2)
    delta = block[:, 1:] - block[:, :1]
    estimate = np.array([pooled["arms"][name]["delta"] for name in score.NAMES[1:]])
    sigma = delta.std(axis=0, ddof=1)
    assert np.min(sigma) > 0
    quantile = float(np.quantile(((estimate - delta) / sigma).max(axis=(1, 2)), 0.95))
    for name, hi in zip(score.NAMES[1:], estimate + quantile * sigma, strict=True):
        pooled["arms"][name]["simultaneous_upper95"] = hi.tolist()
    pooled["quantile"] = quantile
    pooled["source"] = a.c.file_sha(OUT / "evaluation.json")
    pooled["script"] = a.c.file_sha(Path(__file__))
    save("pooled.json", pooled)
    print(pooled["info"], quantile, pooled["arms"]["all_3"])
    print(
        "all upper bounds negative",
        [
            k
            for k, v in pooled["arms"].items()
            if max(v.get("simultaneous_upper95", [0])) < 0
        ],
    )


if __name__ == "__main__":
    main()
