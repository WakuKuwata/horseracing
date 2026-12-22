"""Matched-price and same-field controls, sensitivity and ticket audit."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from break_fit import OLD, OUT, save
from break_score import measures
from break_select import sets
from home_raw import KEY, check
from swap_score import compare
from upset_fit import SW
from upset_score import periods
from upside_fit import UP


def focus(t):
    flags = {k: pd.read_parquet(OUT / (k + ".parquet")) for k in sets(t)}
    f = flags["top"]["debut.price"]
    m = flags["tail"]["maiden.position"]
    assert not t.loc[f, "race_id"].isin(t.loc[m, "race_id"]).any()
    current = {
        "new": f,
        "maiden": m,
        "combo": f | m,
        "newBoost": flags["top"]["debut.boost"],
        "maidenPrice": flags["tail"]["maiden.price"],
        "mid": flags["mid"]["all.finish"],
        "midnew": flags["mid"]["debut.position"],
        "midmaiden": flags["mid"]["maiden.position"],
    }
    for group in ["old47", "old59", "union"]:
        a = pd.read_csv(OLD / (group + "-ja.csv"), dtype=str)
        ids = pd.MultiIndex.from_frame(a[["レースID", "馬ID"]])
        match = pd.Series(
            pd.MultiIndex.from_frame(t[["race_id", "horse_id"]]).isin(ids),
            index=t.index,
        )
        assert match.sum() == len(a)
        current[group] = match
    return current


def report(t):
    return dict(
        **measures(t, True),
        exp_lead=t.lead.sum(),
        exp_lead_win=t.joint.sum(),
        exp_when=t.loc[t.took, "hold"].sum(),
        d_exp=t.d_p.sum(),
        first=t.loc[t.win, "start"].isna().sum(),
        corner=(t.s4.le(3) & t.win).sum(),
        market_exp=t.market.sum(),
        avg_price=t.low.mean(),
        mean_ev=t.estimate.mean(),
        n_obs=t.observed.sum(),
        payout=t.paid.sum(),
    )


def ledger(t):
    fields = "race_date race_id source decision class_name track_code distance horse_number horse_id name d_rank d_p market_rank low draw work finish pilot_forward yard_forward ped_speed intent other_high pressure lead hold off joint total quick close time_total blend estimate start fast s3 s4 rank_end real_finish refund final paid".split()
    y = t[fields].copy()
    y.decision = (
        pd.to_timedelta((t.decision * 60).round().astype(int), unit="s")
        .astype(str)
        .str[7:]
    )
    y.columns = "日付 レースID 出所 判断時刻JST クラス 芝1ダ2 距離 馬番 馬ID 馬名 D順位 D勝率 市場順位 時点単勝 相対馬番 調教指数 仕上指数 騎手先行傾向 厩舎先行傾向 血統初速傾向 陣営先行傾向 高先行スコア他馬数 先行予測30%以上の他馬数 先行率 先行時勝率 非先行時勝率 先行勝利率 総合勝率 前半高速率 高速時勝率 時計別総合勝率 平均予測 予測回収倍率 実先行 実前半高速 三角 四角 上がり順位 着順 返還 確定単勝 払戻円".split()
    return y.sort_values(["日付", "レースID"])


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    prices = pd.read_parquet(SW / "settled.parquet", columns=KEY + ["final"])
    y = x.merge(prices, on=KEY, validate="1:1")
    assert x[KEY].equals(y[KEY])
    x = y
    a = focus(x)
    files = []

    def write(k, t):
        files.append(OUT / (k + ".csv"))
        pd.DataFrame(t).to_csv(files[-1], index=False, encoding="utf-8-sig")

    rows = []
    comparisons = []
    daily = []
    sens = []
    splits = []
    cal = []
    for key, flag in a.items():
        t = x[flag]
        assert t.race_id.is_unique
        if not key.startswith("old") and key != "union":
            assert t.unused.all()
        if key in ["new", "maiden", "combo", "mid", "old47", "old59", "union"]:
            write(key + "-ja", ledger(t))
        for src, u in t.groupby("source"):
            for p, v in periods(u):
                if len(v):
                    rows.append(dict(group=key, source=src, period=p, **report(v)))
            if key not in ["new", "maiden", "mid", "combo"]:
                continue
            for d, v in u.groupby("race_date"):
                daily.append(
                    dict(
                        group=key,
                        source=src,
                        day=d,
                        n=len(v),
                        hits=v.win.sum(),
                        paid=v.paid.sum(),
                        net=(v.paid - 100).sum(),
                    )
                )
            mask = x.race_id.isin(u.race_id)
            band = mask & (
                x.d_rank.le(3)
                if key == "new"
                else x.d_rank.ge(8)
                if key == "maiden"
                else x.allowed
                if key == "mid"
                else (x.d_rank.le(3) & x.class_name.eq("新馬"))
                | (x.d_rank.ge(8) & x.class_name.eq("未勝利"))
            )
            for name in [
                "d_p",
                "market",
                "lead",
                "hold",
                "joint",
                "blend",
                "base_joint",
            ]:
                b = x[pick(x, band, name)]
                comparisons.append(
                    dict(group=key, source=src, control=name, **compare(u, b))
                )
            for name, j in dict(
                actual=u.took,
                identified=u.start.notna(),
                quick=u.fast.eq(1),
                in_front=u.s4.le(3),
                observed=u.observed,
                primary=~u.primary_block,
                good=u.intent.gt(0),
                not_low=u.market_rank.le(5),
                leader=u.d_rank.eq(1),
                rank8=u.d_rank.eq(8),
                high=u.lead.ge(0.4),
                clear=u.pressure.le(1),
                long=u.distance.gt(1400),
                better=u.gain.gt(0),
            ).items():
                for hit, f in [(True, j), (False, ~j)]:
                    if f.any():
                        splits.append(
                            dict(
                                group=key,
                                source=src,
                                condition=name,
                                yes=hit,
                                **measures(u[f]),
                            )
                        )
    for label in ["new", "maiden"]:
        band = x.d_rank.le(3) if label == "new" else x.d_rank.ge(8)
        scope = band & x.class_name.eq("新馬" if label == "new" else "未勝利")

        def push(name, f):
            for src in ["JRDB", "JRA"]:
                for per, v in periods(x[f & x.source.eq(src)]):
                    if per in ["all", "early", "later"]:
                        sens.append(
                            dict(
                                group=label,
                                method=name,
                                source=src,
                                period=per,
                                **measures(v),
                            )
                        )

        for u, universe in [
            ("remaining", x.unused),
            ("all_fields", x.d_rank.gt(0)),
            ("previous", ~x.open_race),
        ]:
            for by, lead, ev, score in [
                ("full", x.lead, x.estimate, "joint"),
                ("base", x.base_lead, x.base_total * x.low, "base_joint"),
                ("D_price", x.lead, x.d_p * x.low, "joint"),
                ("no_gate", x.lead, x.estimate, "joint"),
                ("price_only", x.lead, x.estimate, "blend"),
            ]:
                valid = scope & universe
                if by != "price_only" and by != "no_gate":
                    valid &= lead.ge(0.25 if label == "new" else 0.30)
                if label == "new":
                    valid &= ev.ge(1)
                f = pick(x, valid, score)
                if u == "remaining" and by == "full":
                    assert a[label].equals(f)
                push(u + "_" + by, f)
        for prob in [0.20, 0.25, 0.30, 0.35, 0.40]:
            push(
                "lead" + str(prob),
                pick(
                    x,
                    scope
                    & x.unused
                    & x.lead.ge(prob)
                    & (x.estimate.ge(1) if label == "new" else True),
                    "joint",
                ),
            )
        if label == "new":
            for e in [0.8, 0.9, 1.1, 1.2]:
                push(
                    "ev" + str(e),
                    pick(
                        x,
                        scope & x.unused & x.lead.ge(0.25) & x.estimate.ge(e),
                        "joint",
                    ),
                )
    for (src, cat), g in x.groupby(["source", "class_name"]):
        for col, truth, h in [
            ("lead", "start", g[g.start.notna()]),
            ("hold", "won", g[g.took]),
            ("quick", "fast", g[g.fast.notna()]),
            ("close", "won", g[g.fast.eq(1)]),
        ]:
            for label, v in h.groupby(
                pd.cut(h[col], [0, 0.1, 0.2, 0.3, 0.4, 0.5, 1]), observed=True
            ):
                cal.append(
                    dict(
                        source=src,
                        group=cat,
                        model=col,
                        bin=str(label),
                        n=len(v),
                        pred=v[col].mean(),
                        actual=v[truth].mean(),
                        wins=v.win.sum(),
                        roi=v.paid.mean(),
                    )
                )
    for name, t in dict(
        groups=rows,
        controls=comparisons,
        days=daily,
        sensitivity=sens,
        splits=splits,
        bins=cal,
    ).items():
        write(name, t)
    for k in [OLD / "union-ja.csv", OLD / "simple-ja.csv", UP / "combined-ja.csv"]:
        prior = pd.read_csv(k, dtype={"レースID": str})
        assert not x.loc[a["combo"], "race_id"].isin(prior.レースID).any()
    save("audit", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
