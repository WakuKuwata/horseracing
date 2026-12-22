"""Post-hoc checks on position, ability, and the two non-overlapping extensions."""

import json
import numpy as np
import pandas as pd
from fit import HERE, OUT, KEY, folder, sha
import score as h


def main():
    x = h.data()
    audit = pd.read_parquet(OUT / "audit.parquet")
    assert x[KEY].equals(audit[KEY])
    names = "attack resist tight sustain hold_resist_avg power_surge_avg hold_finishwin_avg strong_rivals straight hill".split()
    v = audit.merge(
        pd.read_parquet(folder("stretch") / "panel.parquet", columns=KEY + names),
        on=KEY,
        how="left",
        validate="1:1",
    )
    assert v[KEY].equals(audit[KEY])
    assert not set(v.loc[v.H016, "race_id"]) & set(v.loc[v.H084, "race_id"])
    v["pair"] = v.H084 | v.H016
    v["A_high"] = v.existing
    v["year"] = v.race_date.str[:4].astype(int)
    v["fore"] = v.s4.le(3) & v.s4.notna()
    v["prior"] = v.s3.le(3) & v.s3.notna()
    v["top3"] = v.real_finish.le(3)
    v["fast"] = v.rank_end.le(3)
    jr = v[v.source.eq("JRDB")]
    x74 = v.X074
    scopes = {
        "X074": x74,
        "stronger": x.X054 & ~x74,
        "win_front": x74 & v.fore & v.win,
        "lose_front": x74 & v.fore & ~v.win,
        "off": x74 & ~v.fore & v.s4.notna(),
        "H084": v.H084,
        "H016": v.H016,
        "H013": v.H013,
        "H094": v.H094,
        "H084_low": v.H083 & ~v.race_id.isin(v.loc[v.H084, "race_id"]),
        "H016_low": v.H012 & ~v.H016,
        "H089": v.H089,
        "H084_A": v.H084 & v.D_rank.eq(4),
        "H084_B": v.H084 & v.D_rank.eq(5),
        "H084_C": v.H084 & v.D_rank.ge(6),
    }
    for k in [1, 2, 3]:
        scopes["pos" + str(k)] = x74 & v.s4.eq(k)
    for c in ["track_code", "class_name", "market_rank", "distance", "year"]:
        for item in v.loc[x74, c].dropna().unique():
            scopes[c + str(item)] = x74 & v[c].eq(item)
    rows = []
    for name, m in scopes.items():
        t = jr.loc[m.loc[jr.index]]
        if t.empty:
            continue
        a = t[t.fore]
        rows.append(
            dict(
                group=name,
                n=len(t),
                wins=t.win.sum(),
                paid=t.paid.sum(),
                roi=t.paid.mean(),
                quoted=(t.win * t.low * 100).mean(),
                expected=t.total.sum(),
                d_expected=t.D_win.sum(),
                market=t.support.sum(),
                front=len(a),
                front_win=a.win.sum(),
                exp_front=t.reach.sum(),
                converted=a.convert.sum(),
                front_top3=a.top3.sum(),
                first=a.s4.eq(1).sum(),
                first_win=a[a.s4.eq(1)].win.sum(),
                maintained=a.prior.sum(),
                maintained_win=a[a.prior].win.sum(),
                fast=a.fast.sum(),
                fast_win=a[a.fast].win.sum(),
                attack=a.attack.sum(),
                attack_n=a.attack.count(),
                attack_wins=a[a.attack.eq(1)].win.sum(),
                resist=a.resist.sum(),
                resist_n=a.resist.count(),
                **{
                    c: t[c].mean()
                    for c in [
                        "power_surge_avg",
                        "hold_resist_avg",
                        "hold_finishwin_avg",
                        "strong_rivals",
                        "D_win",
                        "support",
                        "convert",
                        "low",
                        "joint",
                        "reach",
                        "total",
                        "market_rank",
                    ]
                },
            )
        )
    h.write(pd.DataFrame(rows), "explain.csv")
    summary = []
    for src, t in v.groupby("source"):
        for label, q in (
            [("all", t), ("late", t[t.year >= 2024]), ("early", t[t.year < 2024])]
            + [(str(y), u) for y, u in t.groupby("year")]
            + [("except" + str(y), t[t.year != y]) for y in t.year.unique()]
        ):
            if not len(q):
                continue
            z = h.s.groups(
                q,
                q[["H016", "H084", "H094", "pair"]],
                ci=src == "JRDB" and label in ["all", "late"],
            )
            summary.append(
                z.rename_axis("rule").reset_index().assign(source=src, period=label)
            )
    h.write(pd.concat(summary, ignore_index=True), "pair.csv")
    h.write(
        v.loc[
            v.pair | v.H094,
            h.m.KEY
            + [
                "name",
                "class_name",
                "track_code",
                "distance",
                "D_rank",
                "D_win",
                "market_rank",
                "support",
                "top",
                "favsupport",
                "reach",
                "convert",
                "base_convert",
                "joint",
                "s3",
                "s4",
                "rank_end",
                "real_finish",
                "final",
                "win",
                "paid",
                "H016",
                "H084",
                "H094",
                "pair",
            ],
        ],
        "extra.csv",
    )
    # Paired Brier differences by race date for identical observed front runners.
    out = []
    for label, mask in {
        "all": v.reach.notna(),
        "free47": v.free & v.D_rank.between(4, 7),
        "X074": x74,
    }.items():
        t = jr.loc[mask.loc[jr.index] & jr.fore]
        y = t.win.astype(float)
        for c in ["base_convert", "p_convert"]:
            delta = (y - t.convert) ** 2 - (y - t[c]) ** 2
            d = (
                delta.groupby(t.race_date)
                .agg(["sum", "size"])
                .reindex(jr.race_date.unique(), fill_value=0)
            )
            weights = np.random.default_rng(1211).multinomial(
                len(d), np.full(len(d), 1 / len(d)), size=10000
            )
            diff = weights @ d.to_numpy()
            lower, upper = np.quantile(
                diff[:, 0] / np.maximum(diff[:, 1], 1), [0.025, 0.975]
            )
            out.append(
                dict(
                    group=label,
                    reference=c,
                    n=len(t),
                    diff=delta.mean(),
                    lo=lower,
                    hi=upper,
                )
            )
    h.write(pd.DataFrame(out), "brier.csv")
    (HERE / "audit.json").write_text(
        json.dumps(
            {
                p.name: sha(p)
                for p in [
                    HERE / "analyze.py",
                    OUT / "audit.parquet",
                    HERE / "checks.json",
                ]
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
