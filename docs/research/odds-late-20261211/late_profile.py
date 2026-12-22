"""Descriptive outcomes, pre-race sorting, and conditional calibration."""

from pathlib import Path

import pandas as pd
from home_raw import check
from late_raw import OUT, save
from rider_score import ci


def describe(t):
    b = t[t.reach.eq(0)]
    f = b[b.fastest.eq(1)]
    g = b[b.cleared.eq(1)]
    return dict(
        races=t.race_id.nunique(),
        horses=len(t),
        wins=t.win.sum(),
        n=len(b),
        hits=b.win.sum(),
        rate=b.win.mean(),
        fast=len(f),
        fastwins=f.win.sum(),
        fastconv=f.win.mean(),
        cleared=len(g),
        clearwins=g.win.sum(),
        clearconv=g.win.mean(),
        pack=b.pack.mean(),
        space=b.space.mean(),
        deficit=b.deficit.mean(),
        old=b.new_behind.mean(),
        new=b.p_late_passwin.mean(),
        market=b.market.mean(),
        d=b.d_p.mean(),
        quoted=t.quote.mean(),
        roi=t.paid.mean(),
    )


def profile(x):
    rows = []
    for src in ["JRDB", "JRA"]:
        t = x[x.source.eq(src) & x.focus].copy()
        t["band"] = pd.cut(t.space, [-1, 1, 3, 100], labels=["near", "mid", "far"])
        t["rank"] = t.d_rank.le(5)
        t["split"] = pd.cut(
            t.deficit,
            [-1, 0.5, 1, 1.5, 2, 100],
            labels=["0-.5", ".6-1", "1.1-1.5", "1.6-2", "over2"],
        )
        t["pack_group"] = pd.cut(
            t.pack, [0, 3, 5, 7, 18], labels=["1-3", "4-5", "6-7", "8+"]
        )
        t["corner"] = pd.cut(t.s4, [3, 6, 9, 18], labels=["4-6", "7-9", "10+"])
        t["threat"] = t.p_cleared.ge(0.15)
        t["history"] = pd.cut(
            t.max_catchable, [-1, 1, 3, 100], labels=["near", "mid", "far"]
        )
        t["rapid"] = t.late_back_fast_avg.gt(0)
        rows.append(dict(source=src, feature="all", level="all", **describe(t)))
        for cols in [
            "space",
            "band",
            "pack_group",
            "split",
            "corner",
            "track_code",
            "straight_long",
            "hill",
            "wet",
            "class_name",
            "rank",
            "d_rank",
            "cleared",
            "fastest",
            "threat",
            "history",
            "rapid",
            "band corner",
            "band straight_long",
            "band hill",
            "band wet",
            "band track_code",
            "band fastest",
            "band cleared",
            "cleared fastest",
            "track_code straight_long",
            "track_code wet",
            "corner straight_long",
            "history band",
            "rank band",
        ]:
            for k, g in t.groupby(cols.split(), dropna=False, observed=True):
                rows.append(
                    dict(
                        source=src,
                        feature=cols,
                        level="|".join(map(str, k)),
                        **describe(g),
                    )
                )
    return pd.DataFrame(rows)


def ability(x):
    rows = []
    for src in ["JRDB", "JRA"]:
        t = x[x.source.eq(src) & x.focus]
        for k in "fastest back_fast stall fail_front cleared near_prob mid_prob far_prob near_win mid_win far_win sweepwin normalwin passwin behind_win combined prior bygap byfront market d_p".split():
            col = (
                k
                if k in ["market", "d_p"]
                else "p_cleared"
                if k == "cleared"
                else "p_late_" + k
            )
            target = (
                "behind_win"
                if k in ["combined", "prior", "bygap", "byfront", "market", "d_p"]
                else k
            )
            for label in dict.fromkeys([target, "passwin"]):
                a = t[t[label].notna()]
                if label == "cleared":
                    a = a.drop_duplicates("race_id")
                if len(a) < 4:
                    continue
                for bucket, g in a.groupby(
                    pd.qcut(a[col], 4, labels=False, duplicates="drop")
                ):
                    rows.append(
                        dict(
                            source=src,
                            indicator=k,
                            target=label,
                            quartile=bucket + 1,
                            n=len(g),
                            forecast=g[col].mean(),
                            positive=g[label].sum(),
                            rate=g[label].mean(),
                            market=g.market.mean(),
                            d=g.d_p.mean(),
                        )
                    )
    return pd.DataFrame(rows)


def adjust(x):
    t = x[x.source.eq("JRDB") & x.focus & x.reach.eq(0)].copy()
    t["rankband"] = t.d_rank.le(5)
    t["support"] = pd.qcut(t.market, 10, labels=False)
    flags = {
        k: t[k].gt(t[k].median())
        for k in [
            "p_late_fastest",
            "p_late_passwin",
            "p_late_combined",
            "p_cleared",
            "weight_near",
            "weight_far",
            "rival_loss",
        ]
    }
    flags.update(
        long=t.straight_long,
        hill=t.hill,
        wet=t.wet,
        turf=t.track_code.eq(1),
        past=t.late_back_fast_avg.gt(0).where(t.late_back_fast_avg.notna()),
        proven=t.max_catchable.ge(2).where(t.experience),
    )
    rows = []
    for name, flag in flags.items():
        cols = ["rankband", "support"]
        if name != "turf":
            cols.append("track_code")
        a = t.assign(arm=flag).dropna(subset=["arm"]).copy()
        a["arm"] = a.arm.astype(int)
        a["p"] = a.groupby(cols).arm.transform("mean")
        a = a[a.p.between(0, 1, inclusive="neither")].copy()
        w = a.arm - a.p
        pos = w.clip(lower=0)
        neg = (-w).clip(lower=0)
        high = (pos * a.win).sum() / pos.sum()
        low = (neg * a.win).sum() / neg.sum()
        infl = (pos * (a.win - high) - neg * (a.win - low)) * len(a) / pos.sum()
        lo, hi = ci(a, infl + high - low)
        rows.append(
            dict(
                metric=name, n=len(a), high=high, low=low, diff=high - low, lo=lo, hi=hi
            )
        )
    return pd.DataFrame(rows)


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    files = dict(profile=profile(x), ability=ability(x), adjusted=adjust(x))
    for k, v in files.items():
        v.to_csv(OUT / (k + ".csv"), index=False)
    save(
        "profile",
        [Path(__file__), OUT / "result.json", *[OUT / (k + ".csv") for k in files]],
    )


if __name__ == "__main__":
    main()
