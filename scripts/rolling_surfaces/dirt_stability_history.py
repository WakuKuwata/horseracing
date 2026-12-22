"""Sensitivity to full three-year learning and six dated coefficient vintages."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import (
    dirt_stability as st,
    dirt_second_score as old,
    dirt_top2_score as original,
)

c, f, OUT, K, EVENTS, cols = st.c, st.f, st.OUT, st.K, st.EVENTS, st.cols
DOC = c.ROOT / "docs/research/dirt-stability-history.csv"
TAGS = ["prob_two_6_100", "ratio_two_4_100", "ratio_two_6_100", "both_two_6_100"]
PRE = OUT.parent / "rolling-dirt-windows-v1"


def forecast(z, models):
    active = z.field_size.ge(8).to_numpy()
    a = z[active]
    field = f.Field(a)
    x, off, _ = f.old.second_design(a)
    current = models[-1]
    mat = f.up.matrix(x, current["second"])

    def estimate(beta):
        p = z[st.V].to_numpy(float, copy=True)
        two = field.allocate(off + mat @ beta["weights"], field.room)
        p[active, 1] += 0.30 * (field.win + two - p[active, 1])
        anchor = p[active, 1]
        p[active, 2] += 0.30 * (
            anchor + field.exact(2, current["third"], 1 - anchor) - p[active, 2]
        )
        return p

    preds = {"control": estimate(current["second"])}
    for tag in TAGS:
        group, _, n, pct = st.SMOOTH[tag]
        features = (st.V if group != "ratio" else []) + (
            ["offset"] if group != "prob" else []
        )
        assert len(models) >= n
        preds[tag] = estimate(
            st.smooth([m["second"] for m in models[-n:]], features, pct)
        )
    return preds


def refit():
    proof = c.sealed(c.read(PRE / "early.json"), "early_sha")
    assert proof["sha"] == c.file_sha(PRE / "early.parquet")
    z = pd.concat(
        [pd.read_parquet(PRE / "early.parquet"), f.history()[f.FEATURES + EVENTS]],
        ignore_index=True,
    )
    assert not z.duplicated(K).any() and z.race_date.is_monotonic_increasing
    blocks = []
    fits = {}
    for day in pd.date_range("2020-07-01", "2026-07-01", freq="6MS"):
        key = str(day.date())
        last = str((day - pd.Timedelta(days=8)).date())
        start = str((day - pd.DateOffset(years=3)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = z[z.race_date.between(start, last) & z.field_size.ge(8)]
        assert train.race_date.max() < key and train.race_date.str[:7].nunique() == 36
        fits[key] = dict(
            second=f.old.fit_second(train),
            third=f.exact_train(train, 2),
            first=train.race_date.min(),
            last=train.race_date.max(),
        )
        if key < "2023":
            continue
        test = z[z.race_date.between(key, end, inclusive="left")]
        feed = test[f.FEATURES]
        preds = forecast(feed, list(fits.values()))
        f.check(test, {"third_" + k: v for k, v in preds.items()})
        for val in [1.1, 999.9]:
            check = forecast(f.old.parent.probe(feed, val), list(fits.values()))
            for k, v in preds.items():
                np.testing.assert_array_equal(check[k], v)
        b = test[K + EVENTS + st.V].copy()
        for k, v in preds.items():
            b[cols(k)] = v
        blocks.append(b)
    z = pd.concat(blocks, ignore_index=True)
    earlier = pd.read_parquet(PRE / "predictions.parquet")
    np.testing.assert_array_equal(z.loc[z.race_date.ge("2024"), K], earlier[K])
    np.testing.assert_allclose(
        z.loc[z.race_date.ge("2024"), cols("control")],
        earlier[cols("window3")],
        rtol=0,
        atol=1e-13,
    )
    path = OUT / "mature.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "mature.json",
        c.seal(
            dict(
                folds=fits,
                sha=c.file_sha(path),
                code=c.file_sha(Path(__file__)),
                source=proof["early_sha"],
            ),
            "fit_sha",
        ),
    )
    return pd.read_parquet(path)


def score():
    z = refit()
    z[cols("cap")] = z[cols("control")].to_numpy(float)
    prices, _, sha = old.prior.tables()
    z = original.market(z, "v32", prices)
    dates = z.race_date.drop_duplicates()
    matrix = {
        k: old.daily(z, z[cols(k)].to_numpy(float)) for k in ["v32", "control", *TAGS]
    }
    results = []
    for period, sel in [
        *old.common.periods(dates),
        ("late", dates.ge("2025-07-01")),
        ("2023-26", dates.ge("2023")),
    ]:
        n = int(sel.sum())
        counts = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=4000
                ),
            ]
        )
        metrics = {
            k: old.metrics(counts @ m[sel.to_numpy()]) for k, m in matrix.items()
        }
        q = z[z.race_date.isin(dates[sel])]
        for tag in ["control", *TAGS]:
            for ref in ("v32", "control"):
                if tag == ref:
                    continue
                row = dict(
                    period=period,
                    arm=tag,
                    reference=ref,
                    races=q.race_id.nunique(),
                    market_races=q[q.group.ne(2)].race_id.nunique(),
                )
                for name, d in zip(
                    old.METRICS, (metrics[tag] - metrics[ref]).T, strict=True
                ):
                    row[name + "_delta"] = d[0]
                    row[name + "_lo"], row[name + "_hi"] = np.quantile(
                        d[1:], [0.025, 0.975]
                    )
                results.append(row)
    df = pd.DataFrame(results)
    df.to_csv(DOC, index=False)
    c.write(
        OUT / "mature-scores.json",
        c.seal(
            dict(fit=c.file_sha(OUT / "mature.json"), prices=sha, sha=c.file_sha(DOC)),
            "score_sha",
        ),
    )
    print(
        df[df.period.isin(["all", "2023", "late", "2023-26"]) & df.reference.eq("v32")][
            ["period", "arm"] + [k for k in df if k.endswith("_delta")]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        score()
