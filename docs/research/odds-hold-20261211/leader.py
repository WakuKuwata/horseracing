"""Post-hoc position split. Does not alter the 100 predeclared rules."""

import json
import numpy as np
import pandas as pd
from fit import HERE, OUT, KEY, CONFIG, GROUPS, sha, panels, lgb
from score import write


def main():
    x, inputs = panels()
    x["lead"] = x.s4.eq(1).astype(float).where(x.s4.notna())
    x["lead_win"] = x.won.where(x.s4.eq(1))
    x["pursue_win"] = x.won.where(x.s4.between(2, 3))
    x["first_given_front"] = x.lead.where(x.reach.eq(1))
    tasks = ["lead", "first_given_front", "lead_win", "pursue_win"]
    cols = sum(GROUPS.values(), [])
    forecasts = []
    folds = []
    for yr in range(2021, 2027):
        train = x.available.lt(pd.Timestamp(yr, 1, 1))
        test = x.year.eq(yr) & x.evaluate
        assert x.loc[train, "year"].max() < yr
        v = x.loc[test, KEY].copy()
        for k in tasks:
            rows = train & x[k].notna()
            y = x.loc[rows, k].to_numpy(float)
            ds = lgb.Dataset(
                x.loc[rows, cols].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=cols,
                categorical_feature=["venue"],
            )
            model = lgb.train(CONFIG, ds, num_boost_round=40)
            v[k] = model.predict(
                x.loc[test, cols].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            folds.append(
                dict(
                    year=yr,
                    target=k,
                    n=len(y),
                    positive=int(y.sum()),
                    last=x.loc[rows, "race_date"].max(),
                )
            )
        forecasts.append(v)
        print(yr, flush=True)
    p = pd.concat(forecasts, ignore_index=True)
    p["split_convert"] = (
        p.first_given_front * p.lead_win + (1 - p.first_given_front) * p.pursue_win
    )
    p.to_parquet(OUT / "leader.parquet", index=False)
    z = pd.read_parquet(OUT / "audit.parquet").merge(
        p, on=KEY, how="inner", validate="1:1"
    )
    assert len(z) == 59600
    z["same_first"] = z.s4.eq(1)
    z["front"] = z.s4.le(3)
    z["split_total"] = z.reach * z.split_convert + (1 - z.reach) * z.behind
    z["lead_joint"] = z.lead * z.lead_win
    masks = dict(
        all=z.reach.notna(),
        free47=z.free & z.D_rank.between(4, 7),
        X074=z.X074,
        H084=z.H084,
        H016=z.H016,
        H094=z.H094,
    )
    for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 1)]:
        masks[f"X074_{lo}"] = z.X074 & z.lead.ge(lo) & z.lead.lt(hi)
    stats = []
    for src, t in z.groupby("source"):
        for label, mask in masks.items():
            q = t.loc[mask.loc[t.index]]
            if q.empty:
                continue
            a = q[q.front]
            b = q[q.same_first]
            c = q[q.s4.between(2, 3)]
            stats.append(
                dict(
                    source=src,
                    group=label,
                    n=len(q),
                    observed=q.s4.count(),
                    wins=q.win.sum(),
                    expect=q.total.sum(),
                    split=q.split_total.sum(),
                    leaders=len(b),
                    lead_exp=q.lead.sum(),
                    front=len(a),
                    front_wins=a.win.sum(),
                    convert=a.convert.sum(),
                    split_convert=a.split_convert.sum(),
                    first_wins=b.win.sum(),
                    first_joint=q.lead_joint.sum(),
                    first_old=b.convert.sum(),
                    first_new=b.lead_win.sum(),
                    pursue_n=len(c),
                    pursue_wins=c.win.sum(),
                    pursue_new=c.pursue_win.sum(),
                    brier=((a.convert - a.win.astype(float)) ** 2).mean(),
                    split_brier=((a.split_convert - a.win.astype(float)) ** 2).mean(),
                )
            )
    write(pd.DataFrame(stats), "leader.csv")
    write(
        z.loc[
            z.X074,
            KEY
            + [
                "source",
                "name",
                "lead",
                "lead_win",
                "pursue_win",
                "first_given_front",
                "convert",
                "split_convert",
                "s3",
                "s4",
                "win",
                "paid",
            ],
        ],
        "X074-lead.csv",
    )
    (HERE / "leader-fit.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                folds=folds,
                script=sha(HERE / "leader.py"),
                pred=sha(OUT / "leader.parquet"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
