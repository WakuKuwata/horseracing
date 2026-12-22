"""Settle frozen choices and evaluate probability estimates on their actual risk sets."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from home_raw import KEY, check, s
from late_raw import OUT, PREV, save
from late_select import grid
from rider_score import ci, summary


def load():
    check(OUT / "selection.json")
    check(PREV / "result.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(grid(x))))
    z = pd.read_parquet(PREV / "settled.parquet")
    assert x[KEY + ["source", "decision", "low", "d_p", "d_rank"]].equals(
        z[KEY + ["source", "decision", "low", "d_p", "d_rank"]]
    )
    orig = pd.concat(
        [pd.read_parquet(PREV / "old.parquet"), z[x.old308]], ignore_index=True
    )
    assert orig.race_id.is_unique and x.blocked.equals(x.race_id.isin(orig.race_id))
    for src, n, h, p in [("JRDB", 2325, 371, 304930), ("JRA", 84, 11, 9670)]:
        v = orig[orig.source.eq(src)]
        assert (len(v), v.win.sum(), v.paid.sum()) == (n, h, p)
    ledger = pd.read_csv(
        PREV / "2325-ja.csv", dtype={"馬ID": str, "レースID": str}
    ).set_index("レースID")
    t = orig[orig.source.eq("JRDB")].set_index("race_id").loc[ledger.index]

    def seconds(y):
        a, b, c = y.split(":")
        return 3600 * int(a) + 60 * int(b) + float(c)

    assert np.allclose(
        ledger.判断時刻JST.map(seconds), t.decision * 60, rtol=0, atol=0.00001
    )
    for field, j in [
        ("horse_id", "馬ID"),
        ("low", "時点単勝"),
        ("paid", "払戻円"),
        ("race_date", "日付"),
    ]:
        assert np.array_equal(ledger[j], t[field])
    x = x.join(
        z[
            "win paid placed quote final refund dtop fav s3 s4 reach convert behind joint name".split()
        ]
    )
    y = pd.read_parquet(
        OUT / "panel.parquet",
        columns=KEY + s.eh.read(OUT / "panel.json")["labels"],
        filters=[("evaluate", "=", True)],
    )
    x = x.merge(y, on=KEY, validate="1:1")
    assert x[KEY].equals(z[KEY]) and x.groupby("race_id").win.sum().eq(1).all()
    return x, flags, orig


def accuracy(x):
    rows = []
    pairs = [
        ("passwin", "passwin", "new_behind"),
        ("behind_win", "behind_win", "p_late_prior"),
        ("combined", "behind_win", "p_late_prior"),
        ("bygap", "behind_win", "p_late_prior"),
        ("byfront", "behind_win", "p_late_prior"),
        ("total", "win", "new_total"),
        ("total", "win", "d_p"),
        ("total", "win", "market"),
    ]
    pairs += [
        (k, k, "p_late_base_" + k) for k in ["fastest", "fail_front", "behind_win"]
    ]
    pairs += [
        (k, k, None)
        for k in "stall sweepwin normalwin near_prob mid_prob far_prob near_win mid_win far_win back_fast cleared".split()
    ]
    for src in ["JRDB", "JRA"]:
        for scope, f in dict(
            all=x.d_rank.gt(0),
            focus=x.focus,
            r45=x.focus & x.d_rank.le(5),
            r67=x.focus & x.d_rank.ge(6),
            prior=x.old308,
        ).items():
            for per, g in periods(x[f & x.source.eq(src)]):
                if per != "all" and not (
                    scope == "focus" and per == "later" and src == "JRDB"
                ):
                    continue
                for key, y, ref in pairs:
                    a = g[g[y].notna()]
                    if not len(a):
                        continue
                    if key == "cleared":
                        a = a.drop_duplicates("race_id")
                        p = a.p_cleared
                    else:
                        p = a["p_late_" + key]
                    truth = a[y].astype(float)
                    loss = (truth - p) ** 2
                    item = dict(
                        source=src,
                        scope=scope,
                        period=per,
                        metric=key,
                        reference=ref,
                        n=len(a),
                        hits=truth.sum(),
                        actual=truth.mean(),
                        forecast=p.mean(),
                        brier=loss.mean(),
                    )
                    if ref:
                        base = (truth - a[ref]) ** 2
                        lo, hi = ci(a, base - loss)
                        item.update(
                            base=base.mean(), gain=(base - loss).mean(), lo=lo, hi=hi
                        )
                    rows.append(item)
    return pd.DataFrame(rows)


def stats(v, interval=False):
    assert v.race_id.is_unique
    return summary(v, interval)


def main():
    x, r, orig = load()
    d = pd.read_csv(OUT / "development.csv")
    passed = d[d.passed].rule.tolist()
    rows = []
    for k, m in r.items():
        for src in ["JRDB", "JRA"]:
            for per, v in periods(x[m & x.source.eq(src)]):
                if src == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(
                        source=src,
                        period=per,
                        rule=k,
                        passed=k in passed,
                        **stats(v, k in passed),
                    )
                )
    g = pd.DataFrame(rows)
    print(
        g[g.passed][["rule", "source", "period", "n", "hits", "roi", "net", "zero"]]
        .round(2)
        .to_string(index=False)
    )
    g.to_csv(OUT / "grid.csv", index=False)
    accuracy(x).to_csv(OUT / "accuracy.csv", index=False)
    x.to_parquet(OUT / "settled.parquet", index=False)
    orig.to_parquet(OUT / "old.parquet", index=False)
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            PREV / "result.json",
            OUT / "grid.csv",
            OUT / "settled.parquet",
            OUT / "old.parquet",
            OUT / "accuracy.csv",
        ],
    )


if __name__ == "__main__":
    main()
