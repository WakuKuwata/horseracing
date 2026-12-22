"""Replay all joint marginals by explicit triplet enumeration and rescore the CSV."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from . import flat_podium as fit, flat_podium_score as score
from . import recheck_scores as prior

c, K, OUT, BASE, EVENTS = fit.c, fit.K, fit.OUT, fit.BASE, fit.EVENTS


def explicit(sizes, u):
    prob = np.empty_like(u)
    starts = np.cumsum(sizes) - sizes
    for n in np.unique(sizes):
        triples = np.array(list(permutations(range(n), 3)))
        s = starts[sizes == n]
        for part in np.array_split(s, 1 + len(s) // 100):
            rows = part[:, None] + np.arange(n)
            vals = u[rows]
            weights = np.exp(sum(vals[:, triples[:, k], k] for k in range(3)))
            weights /= weights.sum(1, keepdims=True)
            for k in range(3):
                matrix = (triples[:, k, None] == np.arange(n)).astype(float)
                prob[rows, k] = weights @ matrix
    return prob.cumsum(1)


def replay(surface):
    receipt = c.sealed(c.read(OUT / (surface + ".json")), "fit_sha")
    raw = fit.panel(surface)
    z = pd.read_parquet(OUT / (surface + ".parquet"))
    pd.testing.assert_frame_equal(
        z[BASE + EVENTS + K],
        raw.loc[raw.race_date.ge("2024"), BASE + EVENTS + K].reset_index(drop=True),
        check_dtype=False,
    )
    err = 0.0
    for key, fold in receipt["folds"].items():
        day = pd.Timestamp(key)
        train = raw[
            (raw.field_size >= 8)
            & raw.race_date.between(
                (day - pd.DateOffset(years=3)).date().isoformat(),
                (day - pd.Timedelta(days=8)).date().isoformat(),
            )
        ]
        target = raw[
            (raw.field_size >= 8)
            & raw.race_date.between(
                key,
                (day + pd.DateOffset(months=6)).date().isoformat(),
                inclusive="left",
            )
        ]
        idx = z.race_id.isin(target.race_id)
        np.testing.assert_array_equal(target[K], z.loc[idx, K])
        card = fit.joint.Podium(target.race_id)
        base = target[BASE].to_numpy(float)
        offset = card.anchor(base)
        sizes = target.groupby("race_id", sort=False).size().to_numpy()
        np.testing.assert_allclose(explicit(sizes, offset), base, atol=3e-11, rtol=0)
        for tag, model in fold["fits"].items():
            spec = model["spec"]
            cols = spec["features"]
            assert set(cols) <= set(fit.FORM) and not any("odd" in k for k in cols)
            np.testing.assert_allclose(train[cols].mean(), spec["center"])
            np.testing.assert_allclose(train[cols].std(ddof=0), spec["scale"])
            x = ((target[cols] - spec["center"]) / spec["scale"]).fillna(0).clip(-3, 3)
            beta = np.asarray(model["beta"])
            logits = offset + beta[0] + x.to_numpy(float) @ beta[1:]
            expected = explicit(sizes, logits)
            actual = z.loc[idx, [tag + "_" + k for k in EVENTS]].to_numpy(float)
            err = max(err, float(np.abs(expected - actual).max()))
            assert err < 5e-10
    return err


def audit(surface, summary):
    z = pd.read_parquet(OUT / (surface + ".parquet"))
    archive = pd.read_parquet(OUT / "prices.parquet")
    z[["new_" + k for k in EVENTS]] = z[BASE].to_numpy(float)
    _, market = prior.score.observations(z, archive, "base")
    indexed = z.set_index(K)
    groups = [
        indexed.index.get_indexer(
            pd.MultiIndex.from_frame(market.loc[market.market_group.eq(name), K])
        )
        for name in ("model_higher", "model_lower")
    ]
    assert all(ix.min() >= 0 for ix in groups)
    groups = [np.isin(np.arange(len(z)), ix) for ix in groups]
    y = z[EVENTS].to_numpy(float)
    p = z[BASE].to_numpy(float)
    worst = 0.0
    for period, q in prior.slices(z):
        if period == "all":
            continue
        assert period in set(summary.period)
    for period, subset in summary.groupby("period"):
        if period == "2025+":
            mask = z.race_date.ge("2025").to_numpy()
        else:
            selected = dict(prior.slices(z))[period]
            mask = z.index.isin(selected.index)

        def compute(pred):
            won = mask & (y[:, 0] == 1)
            gaps = [
                abs(pred[mask & g].mean(axis=0) - y[mask & g].mean(axis=0))
                for g in groups
            ]
            return np.array(
                [
                    -np.log(pred[won, 0]).mean(),
                    *((pred[mask, 1:] - y[mask, 1:]) ** 2).mean(0),
                    np.mean(gaps) * 100,
                ]
            )

        b = compute(p)
        for _, row in subset.iterrows():
            tag, blend = row.arm.rsplit("_b", 1)
            w = int(blend) / 100
            q = z[[tag + "_" + k for k in EVENTS]].to_numpy(float)
            d = compute(w * q + (1 - w) * p) - b
            worst = max(
                worst,
                float(
                    np.abs(
                        d - row[[k + "_delta" for k in score.METRICS]].to_numpy(float)
                    ).max()
                ),
            )
            assert worst < 1e-11 and bool(np.all(d < 0)) == row.improved
    return worst


def main():
    lock = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert c.file_sha(score.DOC) == lock["csv"]
    summary = pd.read_csv(score.DOC)
    checks = {}
    for surface in ("turf", "dirt"):
        table = summary[summary.surface.eq(surface)]
        assert len(table) == 288 and not table.duplicated(["period", "arm"]).any()
        checks[surface] = dict(
            max_triplet_error=replay(surface),
            max_score_error=audit(surface, table),
            rows=len(table),
        )
        print(surface, checks[surface], flush=True)
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                checks=checks, scores=lock["score_sha"], code=c.file_sha(Path(__file__))
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    main()
