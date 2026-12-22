"""Mechanism checks and post-hoc comparisons. Results never feed candidate selection."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from rider_score import ci, summary
from scipy.optimize import linear_sum_assignment
from upset_fit import SW
from upset_score import periods
from upside_fit import OUT, UP, save
from upside_score import front


def ledger(t):
    fields = "race_date race_id source decision class_name track_code distance horse_number horse_id name d_rank market_rank low d_p joint enhanced risk weak_record top_p top_market lost upset share p_reach work finish work_change idm_change clock_change sire_line damsire_line sire dam trainer_id jockey_id trainer prep jockey ride team people s3 s4 rank_end real_finish miss final paid".split()
    result = t[fields].copy()
    result.decision = (
        pd.to_timedelta((t.decision * 60).round().astype(int), unit="s")
        .astype(str)
        .str[7:]
    )
    result.columns = "日付 レースID 出所 判断時刻JST クラス 芝1ダ2 距離 馬番 馬ID 馬名 D順位 市場順位 時点単勝 D勝率 二段階勝率 補助勝率 上位リスク頭数 上位陣営弱頭数 上位D合計 上位市場支持 上位低下幅 上位敗戦予測 条件付勝率 四角好位予測 調教指数 仕上指数 調教変化 IDM変化 着差改善 父系 母父系 父系適性 母父系適性 厩舎ID 騎手ID 厩舎適性 厩舎新馬別 騎手適性 騎手新馬別 コンビ適性 陣営平均 三角 四角 上がり順位 着順 上位敗戦 確定単勝 払戻円".split()
    return result.sort_values(["日付", "レースID"])


def match(v, pool):
    def diff(c):
        return v[c].to_numpy()[:, None] - pool[c].to_numpy()[None, :]

    cost = sum(
        (diff(c) / scale) ** 2
        for c, scale in dict(
            d_p=0.03, upset=0.1, distance=400, field_size=4, year=2, market_rank=2
        ).items()
    )
    cost += (
        np.log(v.low.to_numpy()[:, None] / pool.low.to_numpy()[None, :]) / 0.35
    ) ** 2
    for c in ["class_name", "track_code", "d_rank"]:
        cost += 1e4 * (v[c].to_numpy()[:, None] != pool[c].to_numpy()[None, :])
    # Match without replacement at race level even when ranks 6 and 7 share the race.
    race, labels = pd.factorize(pool.race_id)
    cost_r = np.full((len(v), len(labels)), np.inf)
    np.minimum.at(cost_r.T, race, cost.T)
    i, r = linear_sum_assignment(cost_r)
    j = np.array(
        [
            np.argmin(np.where(race == group, cost[row], np.inf))
            for row, group in zip(i, r, strict=True)
        ]
    )
    assert pool.iloc[j].race_id.is_unique
    assert len(i) == len(v) and cost[i, j].max() < 1e4
    return pool.iloc[j]


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    src = x.source.eq("JRDB")
    prior = pd.read_parquet(UP / "flags.parquet")
    strict = pd.read_parquet(OUT / "strict.parquet")
    small = strict["weak_staff.recovery"]
    alt = dict(front(x, True))["support.weak"]
    union = alt | (small & ~x.race_id.isin(x.loc[alt, "race_id"]))
    reverse = small | (alt & ~x.race_id.isin(x.loc[small, "race_id"]))
    assert not (union & prior.any(axis=1)).any() and x[union].race_id.is_unique
    for name, flag in {
        "old47": x.case47,
        "old59": x.case59,
        "front23": alt,
        "staff55": small,
        "union": union,
        "reverse": reverse,
    }.items():
        x[name] = flag
    allhorses = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY
        + ["d_rank", "s4", "real_finish", "p_reach", "paid", "market_rank", "win"],
    )
    head = allhorses[allhorses.d_rank.le(3)]
    g = head.groupby("race_id")
    x["leader_front"] = x.race_id.map(head.s4.le(3).groupby(head.race_id).sum())
    x["leader_placed"] = x.race_id.map(
        head.real_finish.between(1, 3).groupby(head.race_id).sum()
    )
    x["leader_pred_front"] = x.race_id.map(g.p_reach.sum())
    x["leader_best"] = x.race_id.map(g.real_finish.min())
    x["outer"] = x.draw.ge(0.75)
    files = []

    def write(k, t):
        files.append(OUT / (k + ".csv"))
        pd.DataFrame(t).to_csv(files[-1], index=False, encoding="utf-8-sig")

    stats = []
    profiles = []
    daily = []
    strata = []
    pairs = []
    groups = {
        k: x[x[k]] for k in ["old47", "old59", "front23", "staff55", "union", "reverse"]
    }
    groups["no_primary"] = x[union & ~x.exclude_primary]
    groups["strict47"] = x[x.unseen & x.d_rank.between(6, 7)]
    groups["strict59"] = x[x.unseen & x.d_rank.eq(5) & x.class_name.eq("新馬")]
    for name, mask in dict(
        front_only=alt & ~x.race_id.isin(x.loc[small, "race_id"]),
        staff_only=small & ~x.race_id.isin(x.loc[alt, "race_id"]),
    ).items():
        groups[name] = x[mask]
    for val in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        for risk in [True, False]:
            valid = x.unseen & x.mid & x.market_rank.le(5) & x.p_reach.ge(val)
            if risk:
                valid &= x.risk.ge(1)
            groups["front_" + str(val) + "_" + str(risk)] = x[pick(x, valid, "p_reach")]
    for name in ["old47", "old59"]:
        v = groups[name].query("source=='JRDB'")
        pool = x[
            src
            & x.fresh
            & x.mid
            & ~x.race_id.isin(x.loc[x.case47 | x.case59, "race_id"])
        ]
        pool = pool[pool.d_rank.isin(v.d_rank)]
        c = match(v, pool)
        groups[name + "_matched"] = c
        for lab, d in [("price", v), ("control", c)]:
            w = d[d.win]
            print(
                name,
                lab,
                len(d),
                d.win.sum(),
                d.low.mean(),
                d.front.sum(),
                d.paid.mean(),
            )
        assert len(v) == int(name[-2:])
        assert v[v.win].front.all()
        for a, b in zip(v.itertuples(), c.itertuples(), strict=True):
            pairs.append(
                dict(
                    group=name,
                    race=a.race_id,
                    horse=a.horse_id,
                    control=b.race_id,
                    control_horse=b.horse_id,
                )
            )
        same = x[src & x.race_id.isin(v.race_id) & x.mid]
        groups[name + "_d4"] = same[same.d_rank.eq(4)]
        eligible = (
            same.market_rank.le(7 if name == "old47" else 5)
            & same.ev.ge(1 if name == "old47" else 0.8)
            & ~same[name]
        )
        groups[name + "_other"] = same[pick(same, eligible, "share")]
        groups[name + "_rest"] = x[
            src
            & prior["disagree.value" if name == "old47" else "debut.price"]
            & ~x[name]
        ]
    for name, t in groups.items():
        for so, h in t.groupby("source"):
            if name.startswith("strict"):
                continue
            for dt, d in h.groupby("race_date"):
                daily.append(
                    dict(
                        group=name,
                        source=so,
                        day=dt,
                        n=len(d),
                        hits=d.win.sum(),
                        net=(d.paid - 100).sum(),
                    )
                )
            for period, u in periods(h):
                if not len(u):
                    continue
                if not u.race_id.is_unique:
                    continue
                stats.append(
                    dict(
                        group=name,
                        source=so,
                        period=period,
                        **summary(u, True),
                        payout=u.paid.sum(),
                        quote=u.quote.mean(),
                        expected=u.joint.sum(),
                        new_expected=u.enhanced.sum(),
                        market=u.market.sum(),
                        expected_miss=u.upset.sum(),
                        actual_miss=u.miss.sum(),
                        expected_given=u.loc[u.miss.eq(1), "share"].sum(),
                        front=u.front.sum(),
                        front_win=u.front_win.sum(),
                        price=u.low.mean(),
                        d_p=u.d_p.mean(),
                    )
                )
        u = t[t.source.eq("JRDB")]
        for c in "p_reach workout_rank work finish idm_change work_change finish_change clock_change idm late_rank sire dam cross trainer prep jockey ride switch team people risk soft weak_record top_p top_market lost leader_pred_front leader_front leader_placed leader_best leader_work leader_finish leader_people leader_blood leader_idm rank_end s3 s4 draw outer market_rank low d_p joint enhanced ev age distance field_size share upset".split():
            y = u[c].astype(float)
            w = y[u.win].dropna()
            l = y[~u.win].dropna()
            profiles.append(
                dict(
                    group=name,
                    feature=c,
                    n=y.count(),
                    avg=y.mean(),
                    w_n=len(w),
                    w=w.mean(),
                    l_n=len(l),
                    l=l.mean(),
                    gap=w.mean() - l.mean(),
                )
            )
        for k, m in dict(
            work=u.workout_rank.ge(0.75),
            blood=u.fit_blood,
            staff=u.fit_staff,
            better=u.enhanced.gt(u.d_p),
            prior_idm=u.idm_change.gt(0),
            p30=u.p_reach.ge(0.3),
            p40=u.p_reach.ge(0.4),
            outer=u.outer,
            weak=u.risk.ge(1),
            actual=u.front,
            high=u.market_rank.le(5),
            low=u.market_rank.ge(6),
            turf=u.track_code.eq(1),
            long=u.distance.gt(1400),
            maiden=u.class_name.eq("未勝利"),
            debut=u.class_name.eq("新馬"),
            experienced=~u.class_name.eq("新馬"),
        ).items():
            for yes, f in [(True, m), (False, ~m)]:
                d = u[f]
                if len(d):
                    strata.append(
                        dict(
                            group=name,
                            rule=k,
                            yes=yes,
                            n=len(d),
                            hits=d.win.sum(),
                            roi=d.paid.mean(),
                            front=d.front.sum(),
                            top3=d.real_finish.le(3).sum(),
                        )
                    )
    test = []
    for src_name, k in x[x.mid].groupby("source"):
        for key, m in dict(all=k.mid, eligible=k.eligible, strict=k.unseen).items():
            t = k[m]
            base = (t.win.astype(float) - t.d_p) ** 2
            altbs = (t.win.astype(float) - t.enhanced) ** 2
            lo, hi = ci(t, altbs - base)
            test.append(
                dict(
                    source=src_name,
                    scope=key,
                    n=len(t),
                    races=t.race_id.nunique(),
                    wins=t.win.sum(),
                    roi=t.paid.mean(),
                    D=t.d_p.mean(),
                    adjusted=t.enhanced.mean(),
                    D_brier=base.mean(),
                    adjusted_brier=altbs.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    for k, t in dict(
        groups=stats,
        profiles=profiles,
        days=daily,
        strata=strata,
        pairs=pairs,
        accuracy=test,
    ).items():
        write(k, t)
    for name in ["old47", "old59", "front23", "staff55", "union", "no_primary"]:
        t = groups[name]
        led = ledger(t)
        led["好位案"] = t.front23
        led["陣営案"] = t.staff55
        led["前回中心仮説レース"] = t.exclude_primary
        write(name + "-ja", led)
    save("audit", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
