"""Retrospective diagnostics, excluded from the main adoption decision."""

import json
import numpy as np
import pandas as pd
import study as m


def test():
    x = m.load()
    z, _, _ = m.masks(x)
    cols = m.KEY + ["p_reach", "p_late_fastest"]
    w = pd.read_parquet(m.ROOT / "odds-swap-20261211-v1/decision.parquet", columns=cols)
    t = x.merge(w, on=m.KEY, how="left", validate="1:1")
    assert t[m.KEY].equals(x[m.KEY])
    ok = (
        t.eligible & t.mid & t.rank35 & (t[["D_ev", "A_ev", "mean_ev"]].max(axis=1) < 2)
    )
    order = t.sort_values(["p", "horse_number"], ascending=[False, True]).index
    front = t.p_reach >= 0.30
    promoted = (t.D_rank == 3) & (t.A_rank >= 4)
    fifth = (t.D_rank == 5) & front
    masks = {}
    labels = []
    market = [
        ("全て", ok),
        ("D倍率1以上", t.D_ev >= 1),
        ("人気が同等以上", t.gap <= 0),
        ("人気差1〜2", t.gap.between(1, 2)),
    ]
    rivals = [
        ("全て", ok),
        ("D首位30%未満", t.top < 0.30),
        ("D3頭60%未満", t.top3sum < 0.60),
        ("市場首位30%未満", t.favsupport < 0.30),
        ("両首位30%未満", (t.top < 0.30) & (t.favsupport < 0.30)),
    ]
    horses = [
        ("好位", front),
        ("上がり", t.p_late_fastest >= 0.1),
        ("D3昇格", promoted),
        ("D5好位", fifth),
        ("D3昇格かD5好位", promoted | fifth),
    ]
    for i, ((a, u), (b, v), (c, q)) in enumerate(
        m.itertools.product(market, rivals, horses), 1
    ):
        k = f"X{i:03d}"
        ids = order[(ok & u & v & q).loc[order].fillna(False).to_numpy(bool)]
        masks[k] = t.index.isin(ids[~t.race_id.loc[ids].duplicated()])
        labels.append(dict(rule=k, price=a, rivals=b, horse=c))
    f = pd.DataFrame(masks)
    assert not f.loc[~ok].any().any() and f.groupby(t.race_id).sum().max().max() == 1
    fixed, rolling, selection = m.s.choose(t, f)
    m.write(selection, "extension-selection.csv")
    base = t.assign(A_high=t.base)
    jr = base[base.source.eq("JRDB")]
    official = base[base.source.eq("JRA")]
    table = pd.DataFrame(labels).set_index("rule")
    cols = [
        "tickets",
        "hits",
        "roi",
        "profit",
        "zero_top1",
        "zero_top2",
        "combined_roi",
        "combined_zero_top1",
        "combined_profit",
    ]
    m.s.ALPHA = 0.05 / 201
    for name, y in [
        ("early", jr[jr.year < 2024]),
        ("late", jr[jr.year >= 2024]),
        ("all", jr),
        ("official", official),
    ]:
        score = m.s.groups(y, f.loc[y.index], ci=name == "late")
        table = table.join(
            score[
                cols
                + (
                    [k for k in score if k.endswith("_lo") or k.endswith("_hi")]
                    if name == "late"
                    else []
                )
            ].add_prefix(name + "_")
        )
    table["train_pass"] = (table.early_tickets >= 50) & (table.early_zero_top1 > 100)
    table["late_pass"] = (
        (table.late_roi_adj_lo > 100)
        & (table.late_combined_adj_lo > 100)
        & (table.late_net_adj_lo > 0)
        & (table.late_zero_top1 > 100)
        & (table.late_combined_zero_top1 > 100)
    )
    m.write(table.reset_index(), "extension.csv")
    v = m.outcomes(x)
    # Post-selection diagnostics. Compare separately, never optimize on them.
    v["base"] = t.base
    core = ok & t.D_rank.eq(5)
    backed = t.market_rank.le(5)
    weak = (t.top < 0.30) & (t.favsupport < 0.30)
    assert f.X074.equals((core & backed & front & weak).astype(bool))
    assert f.X054.equals((core & backed & front).astype(bool))
    variants = pd.DataFrame(
        dict(
            X074=f.X074,
            X054=f.X054,
            other_price=core & ~backed & front & weak,
            low_front=core & backed & ~front & weak,
            strong_favorite=core & backed & front & ~weak,
            below_1=f.X074 & (t.D_ev < 1),
            above_1=f.X074 & (t.D_ev >= 1),
            all8_below=f.X074 & (t.max_ev < 2),
            actual_front=f.X074 & v.front.eq(1),
            actual_off=f.X074 & v.front.eq(0),
            D3_control=ok & t.D_rank.eq(3) & t.market_rank.le(3) & front & weak,
        )
    )
    assert not variants.loc[~t.eligible].any().any()
    details = []
    for src, q in base.groupby("source"):
        periods = {"all": q}
        for y, u in q.groupby("year"):
            periods[str(y)] = u
            if src == "JRDB":
                periods["without_" + str(y)] = q[q.year != y]
        for k, u in periods.items():
            a = m.s.groups(u, variants.loc[u.index], ci=k == "all" and src == "JRDB")
            details.append(
                a.rename_axis("rule").reset_index().assign(source=src, period=k)
            )
    m.write(pd.concat(details, ignore_index=True), "diagnostics.csv")
    m.write(
        v.loc[
            f.X054,
            m.KEY
            + [
                "name",
                "D_rank",
                "market_rank",
                "D_win",
                "A_win",
                "p",
                "D_ev",
                "A_ev",
                "mean_ev",
                "top",
                "favsupport",
                "p_reach",
                "class_name",
                "distance",
                "track_code",
                "s4",
                "rank_end",
                "real_finish",
                "final",
                "paid",
                "win",
            ],
        ].assign(X074=f.X074),
        "X054-X074.csv",
    )
    samples = dict(
        old=v.old,
        main=z.main,
        old3=v.old & v.D_rank.eq(3),
        old5=v.old & v.D_rank.eq(5),
        main3=z.main & v.D_rank.eq(3),
        main5=z.main & v.D_rank.eq(5),
        market_near=z.M003 & v.gap.lt(3),
        all35=z.M003,
    )
    rows = []
    for k, mask in samples.items():
        a = v[mask & v.source.eq("JRDB")]
        for name, h in [
            ("all", a),
            ("2022", a[a.year == 2022]),
            ("later", a[a.year.between(2023, 2025)]),
        ]:
            rows.append(
                dict(
                    group=k,
                    period=name,
                    n=len(h),
                    wins=h.win.sum(),
                    roi=h.paid.mean(),
                    p=h.p.sum(),
                    model_D=h.D_win.sum(),
                    model_A=h.A_win.sum(),
                    market=h.support.sum(),
                    median_odds=h.low.median(),
                    top3=h.top3.sum(),
                    top2=h.top2.sum(),
                    front=h.front.sum(),
                    kick=h.kick.sum(),
                    front_kick=((h.front == 1) & (h.kick == 1)).sum(),
                    front_wins=h.loc[h.front.eq(1), "win"].sum(),
                    avg_front=h.p_reach.mean(),
                    avg_kick=h.p_late_fastest.mean(),
                    avg_fav=h.top.mean(),
                    avg_market_fav=h.favsupport.mean(),
                    avg_top3=h.top3sum.mean(),
                    median_price_ratio=h.price_change.median(),
                    D_higher=h.D_win.gt(h.A_win).sum(),
                    d_leader_wins=h.dtop_win.sum(),
                    market_wins=h.fav_win.sum(),
                )
            )
    m.write(pd.DataFrame(rows), "contrast.csv")
    m.write(
        v[
            m.KEY
            + [
                "name",
                "D_rank",
                "A_rank",
                "market_rank",
                "D_ev",
                "A_ev",
                "mean_ev",
                "p_reach",
                "p_late_fastest",
                "final",
                "s4",
                "rank_end",
                "real_finish",
                "win",
                "paid",
            ]
        ]
        .join(f)
        .loc[f.any(axis=1)],
        "extension-tickets.csv",
        m.OUT,
    )
    print(
        table.loc[
            table.train_pass | table.late_pass,
            ["early_tickets", "early_roi", "late_roi", "train_pass", "late_pass"],
        ]
    )
    print(selection[selection.selected])
    print(len(np.unique(f.to_numpy().T, axis=0)), len(table[table.all_roi > 100]))
    print(
        json.dumps(
            dict(
                rolling=m.s.prev.stats(
                    jr[jr.year >= 2023], rolling.loc[jr.index[jr.year >= 2023]]
                )
            ),
            default=float,
        )
    )


if __name__ == "__main__":
    test()
