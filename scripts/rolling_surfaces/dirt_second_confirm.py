"""Additional year for the single selected candidate, plus market gap attribution."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_second_score as score
from . import dirt_top2_score as prev

f = score.trial
OUT, c, K, EVENTS, cols = f.OUT, f.c, f.K, f.EVENTS, f.cols
DOC = score.DOC.with_name("dirt-second-confirm.csv")
DETAIL = score.DOC.with_name("dirt-second-market.csv")


def fit_earlier():
    scores = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert scores["eligible"] == ["third30"] and scores["scores"] == c.file_sha(
        score.DOC
    )
    plan = c.seal(
        dict(
            source=scores["score_sha"],
            candidate="third30",
            test=2023,
            start="2022-01-01",
            code=c.file_sha(Path(__file__)),
        ),
        "plan_sha",
    )
    lock = OUT / "confirm-plan.json"
    if not lock.exists():
        c.write(lock, plan)
    assert plan == c.read(lock)
    z = f.history()
    folds = {}
    blocks = []
    for day in pd.date_range("2023-01-01", "2023-07-01", freq="6MS"):
        start = str(day.date())
        end = str((day + pd.DateOffset(months=6)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        train = z[z.field_size.ge(8) & z.race_date.le(last)]
        test = z[z.race_date.between(start, end, inclusive="left")]
        assert (
            train.race_date.min() >= "2022"
            and train.race_date.max() < test.race_date.min()
        )
        one = f.old.fit_second(train)
        model = f.exact_train(train, 2)
        folds[start] = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            training=train.race_id.nunique(),
            test=test.race_id.nunique(),
            second=one,
            third=model,
        )
        feed = test[f.FEATURES]

        def predict(x):
            second = f.old.predict_second(x, one)
            p = second.copy()
            sel = x.field_size.ge(8).to_numpy()
            a = x[sel]
            v = p[sel, 1]
            p[sel, 2] += 0.3 * (v + f.Field(a).exact(2, model, 1 - v) - p[sel, 2])
            return dict(second=second, third30=p)

        preds = predict(feed)
        f.check(test, preds)
        for value in [1.1, 999.9]:
            other = predict(f.old.parent.probe(feed, value))
            for tag in preds:
                np.testing.assert_array_equal(other[tag], preds[tag])
        q = test[K + EVENTS + f.old.V32].copy()
        for tag, p in preds.items():
            q[cols(tag)] = p
        blocks.append(q)
    path = OUT / "confirm.parquet"
    pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
    c.write(
        OUT / "confirm-fits.json",
        c.seal(
            dict(folds=folds, plan=plan["plan_sha"], sha=c.file_sha(path)), "fit_sha"
        ),
    )
    return pd.read_parquet(path)


def gap(z, period):
    for group in [1, -1]:
        q = z[z.group.eq(group)]
        y = q[EVENTS].to_numpy(float)
        for tag in ["v32", "second", "third30"]:
            p = q[cols(tag)].to_numpy(float)
            err = p - y
            for name, resid in zip(
                EVENTS + ["exact2", "exact3"],
                np.column_stack([err, np.diff(err, axis=1)]).T,
                strict=True,
            ):
                yield dict(
                    period=period,
                    group=group,
                    tag=tag,
                    metric=name,
                    rows=len(q),
                    bias_pp=resid.mean() * 100,
                    abs_pp=abs(resid.mean()) * 100,
                )


def main():
    z = fit_earlier()
    prices, _, sha = score.prior.tables()
    z[cols("cap")] = z[cols("second")].to_numpy(float)
    z = prev.market(z, "v32", prices)
    details = []
    records = []
    for period, mask in [
        ("2023", z.race_date.ge("2023")),
        ("2023H1", z.race_date.lt("2023-07")),
        ("2023H2", z.race_date.ge("2023-07")),
    ]:
        q = z[mask]
        n = q.race_date.nunique()
        weights = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=4000
        )
        counts = np.vstack([np.ones(n), weights])
        stats = {
            k: score.metrics(counts @ score.daily(q, q[cols(k)].to_numpy(float)))
            for k in ["v32", "second", "third30"]
        }
        for ref in ["v32", "second"]:
            diff = stats["third30"] - stats[ref]
            row = dict(
                period=period,
                reference=ref,
                races=q.race_id.nunique(),
                rows=len(q),
                market_races=q.race_id[q.group.ne(2)].nunique(),
            )
            for k, v in zip(score.METRICS, diff.T, strict=True):
                row[k + "_delta"] = v[0]
                row[k + "_lo"], row[k + "_hi"] = np.quantile(v[1:], [0.025, 0.975])
            records.append(row)
        details.extend(gap(q, period))
    recent, _ = score.inputs()
    for key, mask in [
        *score.common.periods(recent.race_date),
        ("late", recent.race_date.ge("2025-07-01")),
    ]:
        details.extend(gap(recent[mask], key))
    df = pd.DataFrame(records)
    df.to_csv(DOC, index=False)
    pd.DataFrame(details).to_csv(DETAIL, index=False)
    print(df[[k for k in df if not k.endswith(("_lo", "_hi"))]].to_string(index=False))
    c.write(
        OUT / "confirm-scores.json",
        c.seal(
            dict(
                fits=c.file_sha(OUT / "confirm-fits.json"),
                scores=c.file_sha(DOC),
                detail=c.file_sha(DETAIL),
                prices=sha,
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
