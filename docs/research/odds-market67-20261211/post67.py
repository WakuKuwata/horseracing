"""Exploratory analyses after opening the test period. No selection or refitting."""

import pandas as pd
import numpy as np
from scipy.stats import fisher_exact
from score67 import s, write
from profiles67 import load, stats


def variants(x):
    eligible = (
        x.free & x.valid & x.six & x.D_rank.between(4, 7) & x.class_type.eq("upper")
    )
    order = x.sort_values(["path67", "horse_number"], ascending=[False, True]).index

    def pick(t, cond, scope=eligible):
        rows = order[
            (scope & x.retained.ge(t) & cond).loc[order].fillna(False).to_numpy(bool)
        ]
        return pd.Series(
            x.index.isin(rows[~x.race_id.loc[rows].duplicated()]), index=x.index
        )

    pos = x.f_cross.gt(0)
    dist = x.trip_change.ge(0)
    assert pick(0.2, pos).equals(x.M035) and pick(0.2, dist).equals(x.M037)
    z = {}
    for h in [0, 15, 20, 25, 30]:
        z[f"all{h}"] = pick(h / 100, True)
        z[f"cross{h}"] = pick(h / 100, pos)
        z[f"both{h}"] = pick(h / 100, pos & dist)
    used = x.groupby("race_id").M035.transform("any")
    extra = x.M075 & ~used
    for group in ["upper", "one", "maiden"]:
        pool = (
            x.free & x.valid & x.six & x.D_rank.between(4, 7) & x.class_type.eq(group)
        )
        z[group + "_trio"] = pick(
            0.20, pos & x.f_workout_rank.ge(0.75) & ~x.rivals, pool
        )
        z[group + "_both"] = pick(0, pos & dist, pool)
    has20 = z["both20"].groupby(x.race_id).transform("any")
    z["below20"] = z["both0"] & ~has20
    z["outside35"] = z["both0"] & ~used
    z["both_skip"] = z["both0"] & x.skipped
    z["both_remainder"] = z["all0"] & ~z["both0"].groupby(x.race_id).transform("any")
    z["both_combined35"] = x.M035 | z["outside35"]
    z["both_reselect"] = z["both0"] & has20 & ~z["both20"]
    cand = x.join(pd.DataFrame(z).add_prefix("test_"))
    new = cand[cand.test_both0]
    assert new.race_id.is_unique and not new.race_id.isin(x[x.existing].race_id).any()
    export(cand, True)
    split = []
    for name in ["both0", "both20", "below20", "outside35", "both_remainder"]:
        for src, t in cand[cand["test_" + name]].groupby("source"):
            for by in [
                "year",
                "class_name",
                "y_keep",
                "track_code",
                "trip",
                "market_rank",
                "D_rank",
                "distance_group",
                "period",
                "rivals",
            ]:
                for value, part in t.groupby(by, dropna=False, observed=True):
                    split.append(
                        dict(
                            test=name, source=src, group=by, level=value, **stats(part)
                        )
                    )
    write(pd.DataFrame(split), "both-parts.csv")
    z.update(
        overlap=x.M035 & x.M037,
        only35=x.M035 & ~x.M037,
        only37=x.M037 & ~x.M035,
        long_extra=extra,
        union=x.M035 | extra,
        removed32=x.M032 & ~x.M035,
        added35=x.M035 & ~x.M032,
        no_shorten=x.M037,
        alt_only=x.M037 & ~used,
    )
    flags = pd.DataFrame(z)
    assert (
        flags.groupby(x.race_id).sum().max().max() <= 1
        and not flags[~x.free].any().any()
    )
    rows = []
    for src, t in x.groupby("source"):
        for p, mask in [
            ("all", t.year.gt(0)),
            ("early", t.year.lt(2024)),
            ("late", t.year.ge(2024)),
        ]:
            u = t[mask].copy()
            if not len(u):
                continue
            u["A_high"] = u.existing
            v = s.groups(u, flags.loc[u.index], ci=src == "JRDB" and p != "early")
            rows.append(
                v.rename_axis("test").reset_index().assign(source=src, period=p)
            )
    write(pd.concat(rows, ignore_index=True), "sensitivity.csv")


def analysis(j):
    base = j.T079 & j.six
    a = base & ~j.maiden
    b = base & j.maiden
    k = j.y_keep.eq(1)
    groups = {
        "58": a,
        "46": b,
        "raced": a & ~j.debut,
        "debut": a & j.debut,
        "M035": j.M035,
    }
    dd = []
    for label, m in groups.items():
        t = j[m]
        for facet, cond in dict(
            all=t.six,
            K=t.y_keep.eq(1),
            nonK=t.y_keep.eq(0),
            K_fight=t.y_keep.eq(1) & t.y_fight.eq(1),
            K_quiet=t.y_keep.eq(1) & t.y_fight.eq(0),
            K_lead=t.y_keep.eq(1) & t.s4.eq(1),
            K_follow=t.y_keep.eq(1) & t.s4.gt(1),
            trio=t.strong_work.eq(True) & t.cross_positive.eq(True) & ~t.rivals,
            opp_weaker=t.m_weaken.gt(0),
            opp_other=t.m_weaken.le(0),
            unseen4=t.f_unseen_rivals.ge(4),
            seen=t.f_unseen_rivals.lt(4),
        ).items():
            h = t[cond]
            if not len(h):
                continue
            kk = h[h.y_keep.eq(1)]
            dd.append(
                dict(
                    scope=label,
                    facet=facet,
                    **stats(h),
                    K_zero_prob=(1 - kk.reach_win).prod() if len(kk) else np.nan,
                    K_late_bottom=kk.late_pct.gt(0.5).sum(),
                    K_worse5=kk.finish_loss.ge(5).sum(),
                    K_leaders=kk.s4.eq(1).sum(),
                    K_toplate=kk.rank_end.le(3).sum(),
                    Kavg4=kk.s4.mean(),
                    Kfinish=kk.real_finish.mean(),
                    quiet=kk.y_fight.eq(0).sum(),
                    pred_market=t.loc[cond, "support"].mean(),
                    min_hit=len(h) / h.low.sum(),
                    k_new=h.retained.sum(),
                    kw_new=h.path67.sum(),
                    realized_quote=(h.low * h.win * 100).sum() / len(h),
                )
            )
    write(pd.DataFrame(dd), "paths.csv")
    # Same sampled dates for both cohorts. Always keep non-bet dates.
    rng = np.random.default_rng(6712)
    contrasts = []
    for name, m in groups.items():
        if name in ["46", "M035"]:
            continue
        for sub, f in [("all", j.year.gt(0)), ("K", k)]:
            aa = m & f
            bb = b & f
            count = [[int(j.win[q].sum()), int((~j.win[q]).sum())] for q in [aa, bb]]
            v = (
                pd.DataFrame(dict(a=aa, ap=aa * j.paid, b=bb, bp=bb * j.paid))
                .groupby(j.race_date)
                .sum()
                .to_numpy(float)
            )
            vv = v[v.sum(axis=1) > 0]
            probs = np.r_[np.ones(len(vv)), len(v) - len(vv)] / len(v)
            n, pa, o, pb = (rng.multinomial(len(v), probs, size=50000)[:, :-1] @ vv).T
            keep = (n > 0) & (o > 0)
            p = pa[keep] / n[keep]
            q = pb[keep] / o[keep]
            row = dict(
                scope=name,
                subset=sub,
                Fisher_p=fisher_exact(count).pvalue,
                draws=keep.sum(),
            )
            for tag, opt in [("a", p), ("b", q), ("diff", p - q)]:
                row[tag + "_lo"], row[tag + "_hi"] = np.quantile(opt, [0.025, 0.975])
            contrasts.append(row)
    write(pd.DataFrame(contrasts), "intervals.csv")


def export(x, both=False):
    t = (
        x[x.test_both0 if both else x.T079 | x.M035]
        .copy()
        .sort_values(["race_date", "race_id"])
    )
    t["set"] = np.select([t.M035, t.maiden], ["M035", "T079未勝利"], default="T079厳選")
    columns = "set source race_date race_id horse_number name class_name distance track_code decision low market_rank D_rank D_win A_ev D_ev mean_ev trip_change f_idm_velocity f_gap_velocity f_work f_finish f_workout_rank f_cross f_rival_fast f_unseen_rivals keep turn_total retained convert67 outside67 total67 path67 M037 s3 s4 y_keep y_fight rank_end real_finish paid win".split()
    titles = "区分 オッズ元 日付 レースID 馬番 馬名 クラス 距離 馬場コード 判断時点JST分 単勝 時点人気 D順位 D勝率 A期待倍率 D期待倍率 8平均期待倍率 距離増減 IDM変化30日 着差改善秒毎km30日 調教 仕上 調教百分位 父系母父系評価 先行型他馬 履歴2走未満他馬 前回K確率 前回総合勝率 新K確率 新K条件付勝率 新K以外勝率 新総合勝率 新K経由勝率 M037にも該当 実3角 実4角 実K 実前半競合 上がり順位 確定着順 払戻円 的中".split()
    if both:
        t["set"] = "事後・血統正かつ同距離以上"
        columns += ["M035", "test_both20", "test_below20", "test_outside35", "skipped"]
        titles += [
            "M035にも該当",
            "両条件K20にも該当",
            "K制約解除で増えたレース",
            "M035の見送りレース",
            "現行A見送り",
        ]
    write(
        t[columns].rename(columns=dict(zip(columns, titles, strict=True))),
        "both-detail.csv" if both else "detail.csv",
    )


if __name__ == "__main__":
    x = load()
    export(x)
    analysis(x[x.source.eq("JRDB")])
    variants(x)
