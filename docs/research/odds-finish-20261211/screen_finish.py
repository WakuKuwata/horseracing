"""Define historical exclusions and fix decisions from early outcomes only."""

from pathlib import Path

import numpy as np
import pandas as pd
import train_finish as t

r, s, OUT = t.r, t.s, t.OUT
root = OUT.parent
plan = [
    "Yearly auxiliary predictions only. D ranks 4-7. Every earlier named ticket policy in exclusions.csv excluded by entire race.",
    "Own signal: predicted conversion lift >=2pp; opponents: auxiliary top-three miss >=45%. Evaluate the four quadrants independently of prices.",
    "Bet one per race: max auxiliary win estimate times quote among eligible, then best D rank. Controls without own and field signals included.",
    "Primary joint gate above, EV D 100-150. Secondary grid by D ranks 4-5 vs 6-7, over 1400 vs short, pricing. Surfaces pooled except predeclared dirt/turf diagnostics.",
    "JRDB through 2023 only: per distance and rank family, >=25 tickets >=3 wins, positive net zeroing best payoff. Max stressed net, net, n. No late selection.",
    "All results previously explored, no production changes.",
]


def exclusions(z):
    old = {
        "prior": ~z.unused,
        "earlier_173": z.race_id.isin(z.loc[z.old173, "race_id"]),
    }
    refs = {}

    def path(name, file="tickets", v=1):
        a = root / f"odds-{name}-20261211-v{v}" / (file + ".csv")
        refs[str(a)] = s.eh.sha(a)
        return pd.read_csv(a, dtype={"race_id": str, "レースID": str})

    flags = r.grid(z)
    for k in [
        "core.dirt.near_hidden",
        "six.dirt.closer",
        "fair.dirt.proven",
        "short.all.proven",
        "core.turf.idm",
        "lower.dirt.opposite",
    ]:
        old["last_" + k] = z.race_id.isin(z.loc[flags[k], "race_id"])

    def add(name, df, mask):
        key = "race_id" if "race_id" in df else "レースID"
        old[name] = z.race_id.isin(df.loc[mask, key])

    d = path("stability", "candidates")
    add("stability", d, d.pool.eq("strict") | d["value.tilt_up"] | d["gap.min_p_ge10"])
    for name, fields in [
        ("distance", ["chosen_strict", "chosen_prior"]),
        ("pace", ["relaxed.chosen"]),
        ("shape", ["policy", "post.two_five", "fixed.full_prior"]),
        ("cross", ["chosen_fresh", "chosen_focus", "chosen_control"]),
        ("horse", ["expand", "rotate", "post.union", "D+pick.new_two"]),
    ]:
        d = path(name, v=2 if name in ["pace", "cross", "horse"] else 1)
        add(name, d, d[fields].any(axis=1))
    d = path("trust", "decisions")
    add("trust", d, d["学習案の馬番"].notna() | d["条件案の馬番"].notna())
    d = path("rank45", "candidates")
    add(
        "rank45",
        d,
        d[
            [
                "post.union",
                "D120.topcv35",
                "D120.avg_close_avg_compact_cv10_3",
                "D200.avg_close_balance40_votes6_2",
                "M200.avg_close_balance40_votes6_2",
            ]
        ].any(axis=1),
    )
    d = path("top3", "candidates")
    add(
        "top3",
        d,
        d[
            ["post.chosen_nonoverlap", "post.next3", "post.span0"]
            + [c for c in d if ".combo." in c]
        ].any(axis=1),
    )
    # Also remove two previously reported exploratory expansions, including the larger 402.
    for k in ("six.all.closer", "six.all.opposite"):
        old["extra_" + k] = z.race_id.isin(z.loc[flags[k], "race_id"])
    log = pd.DataFrame(old)
    log["excluded"] = log.any(axis=1)
    assert log.groupby(z.race_id).excluded.nunique().eq(1).all()
    return log, refs


def data():
    assert all(
        s.eh.sha(Path(k)) == v
        for k, v in s.eh.read(OUT / "fits.json")["hashes"].items()
    )
    z, y = r.load()
    past, refs = exclusions(z)
    h = pd.read_parquet(OUT / "predictions.parquet")
    assert set(z) & set(h) == set(t.f.key)
    z = z.merge(h, on=t.f.key, how="left", validate="1:1")
    z = z.copy()
    z["free"] = ~past.excluded
    z["top"] = z.d_rank.le(3)
    z["midrank"] = z.d_rank.between(4, 7)
    z["path_win"] = z.prob_mix * z.conv
    z["path_win"] /= z.groupby("race_id").path_win.transform("sum")
    z["aux"] = (z.direct + z.joint_win + z.path_win) / 3
    z["edge"] = z.conv - z.conv0
    z["rating"] = z.aux * z.low
    z["gain_win"] = z.direct - z.simple
    z["push_ratio"] = z.press_p / z.joint_win

    def top_sum(x):
        return x.where(z.top, 0).groupby(z.race_id).transform("sum")

    for k in ["d_p", "direct", "simple", "aux", "market", "path_win"]:
        z["miss_" + k] = 1 - top_sum(z[k])
    z["miss_delta"] = z.miss_aux - z.miss_d_p
    z["opp_convert"] = top_sum(z.d_p * z.conv) / top_sum(z.d_p)
    z["opp_drop"] = top_sum(z.d_p * z.edge) / top_sum(z.d_p)
    z["weak_count"] = top_sum((z.conv.lt(1 / 3)).astype(int))
    z["repeat_count"] = top_sum(
        (z.repeated_minor.ge(2) & z.history_wins.eq(0)).astype(int)
    )
    z["positive"] = z.edge.ge(0.02)
    z["vulnerable"] = z.miss_aux.ge(0.45)
    z["main"] = z.positive & z.vulnerable
    z["quadrant"] = np.select(
        [z.main, z.positive, z.vulnerable], ["both", "own", "field"], default="none"
    )
    assert z.aux.notna().all() and np.allclose(z.groupby("race_id").aux.sum(), 1)
    assert not z.loc[z.free, "race_id"].isin(z.loc[z.old | z.prior372, "race_id"]).any()
    return z, y, past, refs


def pools(z):
    m = z.free & z.midrank
    return dict(
        mid45=m & ~z.short & z.r45,
        mid67=m & ~z.short & ~z.r45,
        short45=m & z.short & z.r45,
        short67=m & z.short & ~z.r45,
    )


def gates(z):
    return dict(
        own=z.positive,
        third=z.conv.ge(1 / 3),
        strong=z.aux.gt(z.d_p),
        press=z.press_p.ge(0.04) & z.push_ratio.ge(0.5),
        rally=z.rally_p.ge(0.04) & z.push_ratio.lt(0.5),
        relative=z.conv.ge(z.opp_convert),
        proven=z.history_wins.ge(1) & z.history_convert.ge(1 / 3),
        gain=z.gain_win.ge(0.005),
    ), dict(
        weak=z.vulnerable,
        risk=z.miss_delta.ge(0.03),
        drop=z.opp_drop.le(-0.01),
        repeat=z.repeat_count.ge(1),
        two=z.weak_count.ge(2),
    )


def prices(z):
    return dict(
        value=z.band,
        fair=z.d_ev.between(0.8, 1),
        wide=z.d_ev.gt(1) & z.d_ev.le(2),
        ownprice=z.rating.gt(1.2) & z.low.le(30),
    )


def grid(z):
    tests = {}
    own, opp = gates(z)
    for family, mask in pools(z).items():
        idx = (
            z.loc[mask]
            .sort_values(
                ["rating", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .index
        )

        def pick(f):
            return (
                z.loc[idx[f.loc[idx].to_numpy(bool)], "race_id"].drop_duplicates().index
            )

        for price, value in prices(z).items():
            prefix = family + "." + price + "."
            for name, a in own.items():
                for label, b in opp.items():
                    tests[prefix + name + "." + label] = pick(value & a & b)
    return tests


def select(z, y, flags, refs):
    early = (z.source.eq("JRDB") & z.race_date.lt("2024")).to_numpy()
    paid = y.paid.to_numpy()
    hits = y.win.to_numpy()
    results = {}
    for name, i in flags.items():
        j = i[early[i]]
        net = int(paid[j].sum() - len(j) * 100)
        results[name] = dict(
            n=len(j),
            hits=int(hits[j].sum()),
            net=net,
            stress=net - int(paid[j].max(initial=0)),
        )
    choices = {}
    for family in pools(z):
        keys = [
            k
            for k, v in results.items()
            if k.startswith(family + ".") and v["n"] >= 25 and v["hits"] >= 3
        ]
        best = max(
            keys,
            key=lambda k: tuple(results[k][m] for m in ("stress", "net", "n")),
            default=None,
        )
        choices[family] = dict(
            best=best, pick=best if best and results[best]["stress"] > 0 else None
        )
    return dict(
        plan=plan,
        choices=choices,
        early=results,
        hashes={
            **refs,
            **{
                str(k): s.eh.sha(k)
                for k in [Path(__file__), OUT / "fits.json", Path(r.__file__)]
            },
        },
    )


if __name__ == "__main__":
    z, y, log, refs = data()
    print(z.drop_duplicates("race_id").groupby(["source", "short", "free"]).size())
    result = select(z, y, grid(z), refs)
    assert not (OUT / "selection.json").exists()
    pd.concat(
        [z[["source", "race_date", "race_id", "distance"]], log], axis=1
    ).drop_duplicates("race_id").to_csv(OUT / "exclusions.csv", index=False)
    s.eh.write(OUT / "selection.json", result)
    for family, v in result["choices"].items():
        print(family, v, result["early"].get(v["best"]))
