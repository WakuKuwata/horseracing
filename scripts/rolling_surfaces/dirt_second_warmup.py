"""Check 2023 sensitivity to adding 2021 out-of-time data before judging third30."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_second_confirm import f, OUT, c, K, EVENTS, cols, score, prev

DOC = score.DOC.with_name("dirt-second-warmup.csv")


def warmup():
    z = f.replay.prepare(True)
    pre = f.replay.prev
    records = []
    info = {}
    for day in pd.date_range("2021-01-01", "2021-07-01", freq="6MS"):
        key = str(day.date())
        last = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = z[z.race_date.le(last) & z.field_size.ge(8)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        assert (
            train.race_date.min() >= "2019"
            and train.race_date.max() < key <= test.race_date.min()
        )
        params = f.up.train(train)
        feed = pre.prediction(test, params)
        model, raw = pre.fit_joint(pre.extend(train), feed)
        feed[f.old.parent.FULL] = raw
        current, n = f.old.parent.adjust(feed, f.old.parent.ARMS[pre.CURRENT])
        assert not n
        q = test[K + EVENTS + f.old.EXTRA].copy()
        q[f.old.V30] = feed[pre.BASE].to_numpy(float)
        q[f.old.V32] = current
        records.append(q)
        info[key] = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
            parent=params,
            model=model,
        )
    return pd.concat(records, ignore_index=True), info


def run():
    older, model = warmup()
    z = pd.concat([older, f.history()[f.FEATURES + EVENTS]], ignore_index=True)
    out = []
    folds = {}
    for day in pd.date_range("2023-01-01", "2023-07-01", freq="6MS"):
        key = str(day.date())
        last = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = z[z.race_date.le(last) & z.field_size.ge(8)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        assert (
            train.race_date.min() >= "2021"
            and train.race_date.max() < key <= test.race_date.min()
        )
        one = f.old.fit_second(train)
        three = f.exact_train(train, 2)
        folds[key] = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
            second=one,
            third=three,
        )

        def forecast(x):
            p = f.old.predict_second(x, one)
            ix = x.field_size.ge(8).to_numpy()
            two = p[ix, 1]
            p[ix, 2] += 0.3 * (two + f.Field(x[ix]).exact(2, three, 1 - two) - p[ix, 2])
            return p

        feed = test[f.FEATURES]
        p = forecast(feed)
        f.check(test, {"third30": p})
        for value in (1.1, 999.9):
            np.testing.assert_array_equal(p, forecast(f.old.parent.probe(feed, value)))
        q = test[K + EVENTS + f.old.V32].copy()
        q[cols("third30")] = p
        out.append(q)
    z = pd.concat(out, ignore_index=True)
    ref = pd.read_parquet(OUT / "confirm.parquet")
    pd.testing.assert_frame_equal(
        z[K + EVENTS + f.old.V32], ref[K + EVENTS + f.old.V32], check_exact=True
    )
    z.to_parquet(OUT / "warmup.parquet", index=False)
    z[cols("cap")] = z[cols("third30")].to_numpy(float)
    prices, _, sha = score.prior.tables()
    z = prev.market(z, "v32", prices)
    rows = []
    for period, q in [
        ("2023", z),
        ("2023H1", z[z.race_date < "2023-07"]),
        ("2023H2", z[z.race_date >= "2023-07"]),
    ]:
        n = q.race_date.nunique()
        w = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=4000
                ),
            ]
        )
        base, cand = [
            score.metrics(w @ score.daily(q, q[cols(k)].to_numpy(float)))
            for k in ("v32", "third30")
        ]
        r = dict(period=period, races=q.race_id.nunique())
        for k, d in zip(score.METRICS, (cand - base).T, strict=True):
            r[k + "_delta"] = d[0]
            r[k + "_lo"], r[k + "_hi"] = np.quantile(d[1:], [0.025, 0.975])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(DOC, index=False)
    c.write(
        OUT / "warmup.json",
        c.seal(
            dict(
                model=model,
                folds=folds,
                code=c.file_sha(Path(__file__)),
                market=sha,
                predictions=c.file_sha(OUT / "warmup.parquet"),
                scores=c.file_sha(DOC),
            ),
            "warmup_sha",
        ),
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
