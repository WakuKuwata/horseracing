"""Descriptive comparisons within the post-hoc short-distance D4 slice."""

import pandas as pd
from learn import OUT
from evaluate import write


def main():
    x = pd.read_parquet(OUT / "audit.parquet")
    x = x[
        x.free
        & x.valid
        & x.market_rank.le(5)
        & x.distance.le(1400)
        & x.D_rank.eq(4)
        & x.source.eq("JRDB")
    ].copy()
    x["both"] = x.both_n.gt(0)
    x["history"] = pd.cut(
        x.history_size, [-1, 1, 4, 7, 8], labels=["0-1", "2-4", "5-7", "8"]
    )
    x["price"] = pd.cut(x.market_rank, [0, 3, 4, 5])
    x["trip"] = x.distance.eq(1400)
    x["grade"] = x.class_name.eq("1勝")
    x["repeat"] = x.both_success.gt(0)
    x["late"] = x.year.ge(2024)
    x["quote"] = x.low * x.win * 100

    def stats(t):
        return dict(
            n=len(t),
            wins=t.win.sum(),
            payout=t.paid.sum(),
            profit=t.paid.sum() - len(t) * 100,
            roi=t.paid.mean(),
            leadwins=t.route.sum(),
            secondwins=t.second_hit.sum(),
            forecast=t.dual_total.mean(),
            market=t.support.mean(),
            D=t.D_win.mean(),
            quote=t.quote.sum(),
            quote_roi=t.quote.mean(),
        )

    rows = []
    for period, v in [("all", x), ("early", x[~x.late]), ("late", x[x.late])]:
        for name in [
            "distance",
            "track_code",
            "class_name",
            "history",
            "repeat",
            "trip",
            "grade",
        ]:
            for (flag, level), a in v.groupby(["both", name], observed=True):
                rows.append(
                    dict(period=period, both=flag, group=name, level=level, **stats(a))
                )
        for (flag, trip, grade), a in v.groupby(["both", "trip", "grade"]):
            rows.append(
                dict(
                    period=period,
                    both=flag,
                    group="trip_grade",
                    level=f"1400={trip},1win={grade}",
                    **stats(a),
                )
            )
        for flag, a in v.groupby("both"):
            rows.append(
                dict(period=period, both=flag, group="total", level="all", **stats(a))
            )
    write(pd.DataFrame(rows), "segments.csv")
    rows = []
    for period, v in [("all", x), ("early", x[~x.late]), ("late", x[x.late])]:
        keys = ["late", "track_code", "history", "trip", "grade", "price"]
        n = v.groupby(keys, observed=True).both.transform("sum")
        size = v.groupby(keys, observed=True).both.transform("size")
        w = v[(n > 0) & (n < size)].copy()
        w["weight"] = (n / (size - n).where(size > n)).where(~v.both, 1)
        for flag, a in w.groupby("both"):
            record = dict(period=period, both=flag, n=len(a), weight=a.weight.sum())
            for col in [
                "paid",
                "win",
                "low",
                "D_win",
                "support",
                "history_size",
                "dual_total",
            ]:
                record[col] = (a[col] * a.weight).sum() / a.weight.sum()
            rows.append(record)
    write(pd.DataFrame(rows), "standardized.csv")


if __name__ == "__main__":
    main()
