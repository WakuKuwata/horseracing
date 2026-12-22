"""Audit post-hoc claims, overlaps and source separation. Export human-readable race ledgers."""

from pathlib import Path

import numpy as np
import pandas as pd
from position_followup import load
from position_panel import NAMES, OUT, check, f, write
from position_score import periods, score, weights


def main():
    for k in [
        "inputs",
        "fits",
        "selection",
        "scored",
        "assessed",
        "speciality",
        "followup",
    ]:
        check(OUT / (k + ".json"))
    t = load()
    files = []
    for file, cols in dict(
        flags=["upper", "core_fit", "upper_wide"],
        post_flags=[
            "fast",
            "fast_other",
            "shift",
            "first7",
            "upper_fair_match",
            "fast_same_market",
        ],
    ).items():
        v = pd.read_csv(OUT / (file + ".csv"), dtype={"horse_id": str, "race_id": str})
        t = t.merge(
            v[f.key + cols].rename(columns={k: "pick_" + k for k in cols}),
            on=f.key,
            how="left",
            validate="1:1",
        )
        for k in cols:
            t["pick_" + k] = t["pick_" + k].eq(True)
    x = t[t.new].copy().reset_index(drop=True)
    assert x.supported.ge(0).all() and x.known.le(pd.to_datetime(x.race_date)).all()
    assert x.race_id.nunique() == 246
    j = x.source.eq("JRDB")
    assert (j.sum(), x[j].race_id.nunique()) == (3502, 240)
    assert not set(x.race_id) & set(t.loc[~t.unused, "race_id"])
    # Redo the key choices from raw gates, no use of finish order.
    masks = dict(
        fast=x.d_rank.le(3)
        & x.d_ev.between(0.5, 1)
        & x.likely.le(1)
        & x.p_supported.ge(0.30),
        shift=x.d_ev.between(0.5, 1) & x.adv.ge(0.002) & x.drain.le(0.15),
        first7=x.d_rank.le(7)
        & x.d_ev.between(0.8, 1.5)
        & x.likely.eq(x.supported)
        & x.rival_fast.le(3),
        upper_fair_match=x.d_rank.le(3)
        & x.d_ev.between(0.5, 1)
        & x.speciality.eq(x.likely)
        & x.drain.le(0.15),
        core_fit=x.d_rank.le(7)
        & x.low.between(3, 20)
        & x.likely.eq(x.supported)
        & x.drain.le(0.15),
    )
    checks = []
    for k, m in masks.items():
        z = (
            x[m]
            .assign(rating=x.mix * x.low)
            .sort_values(
                ["rating", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .drop_duplicates("race_id")
        )
        assert set(z.index) == set(x[x["pick_" + k]].index)
        for label, g in z.groupby("source"):
            checks.append(
                dict(
                    rule=k,
                    source=label,
                    races=len(g),
                    wins=int(g.win.sum()),
                    roi=g.paid.mean(),
                    net=int(g.paid.sum() - 100 * len(g)),
                )
            )
    print(pd.DataFrame(checks).to_string(index=False))
    rows = []
    pairs = []
    for src, b in x.groupby("source"):
        for period, u in periods(b):
            if period not in ["all", "early", "later"]:
                continue
            days = sorted(u.race_date.unique())
            w = weights(days)
            ident = dict(source=src, period=period)
            fast = u.pick_fast
            shift = u.pick_shift
            both = u.pick_first7
            extra = ~u.race_id.isin(u[fast].race_id)
            after = ~u.race_id.isin(u[fast | shift].race_id)
            for k, m in dict(
                fast=fast,
                shift_extra=shift & extra,
                first7_extra=both & after,
                union=fast | (shift & extra) | (both & after),
                fast_short=fast & u.short,
                fast_no_m=fast & ~u.maiden,
                fast_real=fast & u.role.isin([0, 1]),
                fast_real_other=fast & u.role.ge(2),
                fast_rank1=fast & u.d_rank.eq(1),
                fast_rank23=fast & u.d_rank.gt(1),
                fast_multi=fast & u.assessable,
                fast_risk=fast & ~u.reserve,
                fast_safe=fast & u.reserve,
                fast_quiet=fast & u.clash.lt(0.3),
                fast_busy=fast & u.clash.ge(0.3),
                fast_known=fast & u.evidence,
                shift_rank47=shift & u.mid,
                shift_rank8=shift & u.d_rank.gt(7),
            ).items():
                v = u[m]
                assert v.race_id.is_unique
                rows.append(dict(**ident, rule=k, **score(v, days, w)))
            if w is not None:
                left = u[u.pick_fast].set_index("race_id")
                right = (
                    u[u.pick_fast_same_market].set_index("race_id").reindex(left.index)
                )
                assert right.paid.notna().all()
                d = (
                    (left.paid - right.paid)
                    .groupby(left.race_date)
                    .agg(["sum", "size"])
                    .reindex(days, fill_value=0)
                )
                ratio = (w @ d["sum"].values) / (w @ d["size"].values)
                lo, hi = np.quantile(ratio, [0.025, 0.975])
                pairs.append(
                    dict(
                        **ident,
                        n=len(left),
                        same=int(left.horse_id.eq(right.horse_id).sum()),
                        delta=float((left.paid - right.paid).mean()),
                        lo=lo,
                        hi=hi,
                    )
                )
    print(pairs)

    def output(name, d):
        file = OUT / (name + ".csv")
        d.to_csv(file, index=False, encoding="utf-8-sig")
        files.append(file)

    output("audit", pd.DataFrame(checks))
    output("overlap", pd.DataFrame(rows))
    output("paired", pd.DataFrame(pairs))
    # Display all runners, with blanks where history does not support a comparison.
    names = dict(enumerate(NAMES))
    out = pd.DataFrame(
        dict(
            出典=t.source,
            開催日=t.race_date,
            レースID=t.race_id,
            判断時刻=pd.to_timedelta(t.decision, unit="m").astype(str).str[7:15],
            クラス=t.class_name,
            馬場=t.track_code.map({1: "芝", 2: "ダート"}),
            距離m=t.distance,
            馬番=t.horse_number,
            馬ID=t.horse_id,
            D順位=t.d_rank,
            単勝=t.low,
            D表示率=(100 * t.d_ev).round(2),
            旧候補レース=~t.unused,
            新規評価対象=t.new,
            直近の位置=t.previous.map(names),
            位置記録数=t.role_runs,
            比較できる位置数=t.distinct,
            予測位置=t.likely.map(names),
            過去の相対得意位置=t.speciality.map(names),
            得意位置の予測確率=(100 * t.p_special).round(2),
            経験内の推定勝率最高位置=t.supported.map(names),
            同位置に入る確率=(100 * t.p_supported).round(2),
            先行型相手数=t.rival_fast,
            前半の速さが近い相手数=t.matched,
            競り予測=(100 * t.clash).round(2),
            失速予測=(100 * t.drain).round(2),
            D勝率=(100 * t.d_p).round(2),
            混合勝率=(100 * t.mix).round(2),
        )
    )
    for i, name in enumerate(NAMES):
        for k, lab in dict(
            pos="位置確率",
            win="位置別勝率",
            drain="失速率",
            count="経験数",
            effect="相対成績",
        ).items():
            val = t[k + str(i)] * (1 if k == "count" else 100)
            if k == "effect":
                val = val.where(t["seen" + str(i)].gt(0))
            out[name + lab] = val.round(2)
    for k, name in dict(
        core_fit="主仮説110",
        upper="前半選択58",
        fast="探索72",
        fast_other="うち未勝利戦以外52",
        shift="探索108",
        first7="探索42",
        upper_fair_match="相対適性103",
        fast_same_market="市場対照72",
    ).items():
        out[name] = t["pick_" + k]
    output("profiles-ja", out)
    out["実際の位置"] = t.role.map(names)
    out["実際の競り"] = t.fight
    out["実際の失速"] = t.fade
    out["的中"] = t.win
    out["払戻円"] = t.paid
    out["返還"] = t.refund
    out["実着順"] = (
        t[f.key]
        .merge(
            pd.read_parquet(f.OUT / "labels.parquet", columns=f.key + ["finish"]),
            on=f.key,
            how="left",
            validate="1:1",
        )
        .finish
    )
    output("tickets-ja", out[t.new].sort_values(["開催日", "レースID", "馬番"]))
    output(
        "watch-ja",
        out[
            t.pick_fast | t.pick_shift | t.pick_first7 | t.pick_upper_fair_match
        ].sort_values(["開催日", "レースID", "馬番"]),
    )
    write("verified.json", [Path(__file__), OUT / "followup.json", *files])


if __name__ == "__main__":
    main()
