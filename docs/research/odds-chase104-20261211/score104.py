"""Settle registered rules. Keep post-hoc checks separate."""

from chase import OUT, HERE, write, s, sha
import pandas as pd
import numpy as np
import json


def choose_horse(x, mask):
    pool = x[mask.fillna(False)].sort_values(
        ["off_win", "horse_number"], ascending=[False, True]
    )
    return x.index.isin(pool.drop_duplicates("race_id").index)


def flags(x):
    base = x.remain & x.valid
    up = x.upper
    d = x.D_rank.between(4, 7)
    normal = x.trip_change.ge(0) & x.f_cross.gt(0)
    broad = up & d & x.market_rank.between(4, 9)
    scopes = [
        ("4-5", up & d & normal & x.market_rank.between(4, 5)),
        ("8-9", up & d & normal & x.market_rank.between(8, 9)),
        ("10-12", up & d & normal & x.market_rank.between(10, 12)),
        ("D2-3", up & x.six & normal & x.D_rank.between(2, 3)),
        ("D8-10", up & x.six & normal & x.D_rank.between(8, 10)),
        ("any blood", up & d & x.six & x.trip_change.ge(0)),
        ("shorten", up & d & x.six & x.trip_change.lt(0) & x.f_cross.gt(0)),
        ("one", x.class_name.eq("1勝") & d & normal & x.market_rank.between(4, 9)),
        ("all upper", broad),
        ("upper K<20", broad & x.retained.lt(0.20)),
    ]
    weak = x.ease.gt(0)
    slower = x.trip_change.gt(0) & x.relief.ge(0.3)
    kick = x.kick_rank.le(3)
    long = x.long_rank.le(3)
    suit = x.f_blood.gt(0) & x.near_podium.gt(0)
    over = x.premium1.ge(0.05)
    vote = pd.concat([weak, slower, kick, long, suit, over], axis=1).sum(axis=1)
    tests = [
        ("all", x.remain),
        ("weaker", weak),
        ("slower", slower),
        ("kick", kick),
        ("sustain", long),
        ("suit", suit),
        ("fav", over),
        ("top3", x.premium3.ge(0.05)),
        ("votes", vote.ge(2)),
        ("kick_plus", kick & (weak | slower | suit | over)),
    ]
    f = {}
    meta = []
    for a, mask in scopes:
        for b, test in tests:
            k = f"C{len(f) + 1:03d}"
            f[k] = choose_horse(x, base & mask & test)
            meta.append(dict(rule=k, scope=a, condition=b))
    return pd.DataFrame(f, index=x.index), pd.DataFrame(meta).set_index("rule")


def main():
    x = pd.read_parquet(OUT / "panel.parquet")
    z, meta = flags(x)
    assert not z[~x.remain].any().any() and z.groupby(x.race_id).sum().max().max() <= 1
    fixed, annual, sel = s.choose(x, z)
    write(sel, "selection")
    for y in range(2023, 2027):
        modified = x.assign(paid=x.paid.mask(x.year.ge(y) | x.source.eq("JRA"), 99999))
        assert s.choose(modified, z)[1][x.year.eq(y)].equals(annual[x.year.eq(y)])
    f = z.assign(fixed=fixed, annual=annual)
    f.to_parquet(OUT / "flags.parquet")
    u = f.assign(existing=x.A_high)
    write(
        u.mul(x.paid - 100, axis=0)
        .groupby([x.source, x.race_date])
        .sum()
        .reset_index(),
        "daily-net",
    )
    write(
        x[
            [
                "source",
                "year",
                "race_id",
                "race_date",
                "horse_number",
                "name",
                "distance",
                "track_code",
                "decision",
                "low",
                "paid",
                "win",
                "class_name",
                "market_rank",
                "D_rank",
                "off_win",
            ]
        ]
        .join(u)
        .loc[u.any(axis=1)],
        "tickets",
    )
    years = []
    cover = []
    for (src, year), t in x.groupby(["source", "year"]):
        v = u.loc[t.index]
        a, b = v.sum(), v.mul(t.paid, axis=0).sum()
        years.append(
            pd.DataFrame(
                dict(
                    source=src,
                    year=year,
                    n=a,
                    wins=v.mul(t.win, axis=0).sum(),
                    paid=b,
                    profit=b - a * 100,
                    roi=b / a,
                )
            )
            .rename_axis("rule")
            .reset_index()
        )
        cover.append(
            dict(
                source=src,
                year=year,
                total=t.race_id.nunique(),
                existing=t.A_high.sum(),
                remain=t[t.remain].race_id.nunique(),
                upper=t[t.remain & t.upper].race_id.nunique(),
                runners=t.remain.sum(),
            )
        )
    write(pd.concat(years), "years")
    write(pd.DataFrame(cover), "coverage")
    results = []
    jr = x.source.eq("JRDB")
    for label, m in [
        ("all", jr),
        ("early", jr & x.year.lt(2024)),
        ("late", jr & x.year.ge(2024)),
        ("official", ~jr),
        ("skipped", jr),
        ("walk", jr & x.year.ge(2023)),
    ]:
        a = f[m]
        if label not in ["walk", "late", "official"]:
            a = a.drop(columns="annual")
        if label == "skipped":
            a = a.mul(x.loc[m, "skipped"], axis=0)
        stats = s.groups(x[m], a, ci=label in ["all", "late", "walk"])
        results.append(stats.rename_axis("rule").reset_index().assign(period=label))
        if label not in ["walk", "skipped"]:
            meta = meta.join(stats.add_prefix(label + "_"))
    write(pd.concat(results, ignore_index=True), "results")
    meta["train_pass"] = meta.early_tickets.ge(50) & meta.early_zero_top1.gt(100)
    meta["test_pass"] = (
        meta.late_zero_top1.gt(100)
        & meta.late_combined_zero_top1.gt(100)
        & meta.late_roi_adj_lo.gt(100)
        & meta.late_combined_adj_lo.gt(100)
        & meta.late_net_adj_lo.gt(0)
    )
    meta["pass_both"] = meta.train_pass & meta.test_pass
    write(meta.reset_index(), "candidates")
    info = dict(
        primary="C100",
        positive=int(meta.all_roi.gt(100).sum()),
        nonempty=int(meta.all_tickets.gt(0).sum()),
        distinct_nonempty=int(len(np.unique(z.loc[:, z.any()].to_numpy().T, axis=0))),
        early=meta.index[meta.train_pass].tolist(),
        test=meta.index[meta.test_pass].tolist(),
        passed=meta.index[meta.pass_both].tolist(),
        selected=sel[sel.selected][["year", "rule"]].to_dict("records"),
        hashes={
            p.name: sha(p)
            for p in [
                HERE / "chase.py",
                HERE / "score104.py",
                HERE / "protocol.md",
                OUT / "panel.parquet",
                OUT / "flags.parquet",
                HERE / "results.csv",
            ]
        },
    )
    (HERE / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
