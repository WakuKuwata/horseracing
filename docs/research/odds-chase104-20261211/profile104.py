"""Descriptive slices only. Does not change the registered rules."""

from chase import HERE, OUT, sha, s, write
from score104 import choose_horse
import numpy as np
import pandas as pd
import json


def summary(v):
    p = v.paid
    return dict(
        n=len(v),
        wins=v.win.sum(),
        pay=p.sum(),
        roi=p.mean(),
        profit=p.sum() - len(v) * 100,
        zero1=(p.sum() - p.max()) / len(v),
        zero2=(p.sum() - p.nlargest(2).sum()) / len(v),
        quote=(v.win * v.low * 100).sum(),
        market=v.support.sum(),
        D=v.D_win.sum(),
        model=v.total67.sum(),
        off=v.off_win.sum(),
        fav1=v.fav1_win.sum(),
        m1=v.fav1_support.sum(),
        d1=v.fav1_D_win.sum(),
        fav3=v.fav3_win.sum(),
        m3=v.fav3_support.sum(),
        d3=v.fav3_D_win.sum(),
        back=v.actual_back.sum(),
        late=v.actual_late3.sum(),
        known=v.sustained.count(),
        sustain=v.sustained.sum(),
        burst=v.burst.sum(),
        premium3=v.premium3.mean(),
        surface=v.same_surface.sum(),
    )


def main():
    x = pd.read_parquet(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "flags.parquet")
    hashes = json.loads((HERE / "result.json").read_text())["hashes"]
    for file in ["panel.parquet", "flags.parquet"]:
        assert hashes[file] == sha(OUT / file)
    x["period"] = np.where(x.year.lt(2024), "early", "late")
    x["trip"] = np.sign(x.trip_change)
    x["path"] = np.select(
        [x.sustained.eq(1), x.burst.eq(1), x.sustained.isna()],
        ["sustain", "burst", "unknown"],
        default="other",
    )
    x["near_ok"] = x.near_podium.gt(0)
    x["dist_fit"] = x.f_blood.gt(0).where(x.f_blood.notna())
    x["weaker"] = x.ease.gt(0).where(x.ease.notna())
    x["weaker_last"] = x.ease_last.gt(0).where(x.ease_last.notna())
    x["last3"] = x.last_late_rank.le(3).where(x.last_late_rank.notna())
    x["closing"] = x.kick_rank.le(3)
    x["sustained3"] = x.long_rank.le(3)
    x["prev_sustain"] = x.hist_sustained_avg.gt(0).where(x.hist_sustained_avg.notna())
    x["speed"] = np.sign(x.clock_delta)
    x["less_pressure"] = x.relief.ge(0.3).where(x.relief.notna())
    x["over1"] = x.premium1.ge(0.05)
    x["over3"] = x.premium3.ge(0.05)
    x["trip_type"] = np.select(
        [
            x.trip_change.lt(0),
            x.trip_change.eq(0),
            x.trip_change.gt(0) & x.same_surface,
            x.trip_change.gt(0) & ~x.same_surface,
        ],
        ["shorter", "same", "extend", "switch"],
        default="other",
    )
    x["top4"] = x.market_rank.le(5)
    x["prev_and_strong"] = x.last_late_rank.le(3) & x.ease_last.le(0)
    x["Klow"] = x.retained.lt(0.2)
    x["hit_route"] = np.select(
        [x.y_keep.eq(1), x.s3.le(3), x.s3.gt(3)],
        ["K", "lost", "behind"],
        default="unknown",
    )
    x["passed"] = x.real_finish.lt(x.s4)
    x["close_rank"] = pd.cut(x.kick_rank, [0, 3, 5, 20])
    x["odds_group"] = pd.cut(x.low, [0, 10, 15, 20, 1000])
    x["race_group"] = np.where(
        x.groupby("race_id").A_high.transform("any"), "prior", "unused"
    )
    x["distance_band"] = pd.cut(x.distance, [0, 1400, 2000, 9999])
    x["same_prev"] = x.last_meters.eq(x.distance)
    x["early_late"] = x.last_late_rank.le(3) & x.near_ok
    x["had_podium"] = x.past_behind3.gt(0)
    x["actual_late1"] = x.rank_end.eq(1)
    x["actual_late_pos"] = x.rank_end / x.field_size
    x["new"] = (
        x.remain
        & x.upper
        & x.valid
        & x.market_rank.between(4, 9)
        & x.D_rank.between(4, 7)
    )
    all_upper = (
        x.retained.notna()
        & x.upper
        & x.valid
        & x.market_rank.between(4, 9)
        & x.D_rank.between(4, 7)
    )
    replay = pd.Series(choose_horse(x, all_upper), index=x.index)
    assert (replay & x.remain).equals(z.C081)
    alt = {}
    for i in [0, 3, 5, 7, 10]:
        alt["top3_" + str(i)] = z.C081 & x.premium3.ge(i / 100)
    assert alt["top3_5"].equals(z.C088)
    for group, mask in [("upper", x.upper), ("one", x.class_name.eq("1勝"))]:
        pool = (
            x.valid
            & x.remain
            & mask
            & x.D_rank.between(4, 7)
            & x.market_rank.between(4, 9)
            & x.Klow
        )
        for name, flt in [
            ("last", x.last_late_rank.le(3)),
            ("strong", x.prev_and_strong),
            ("strong_same", x.prev_and_strong & x.trip_change.ge(0)),
            ("strong_premium", x.prev_and_strong & x.over3),
            ("late_fit", x.early_late),
        ]:
            alt[group + "_" + name] = choose_horse(x, pool & flt)
    used = z.C088.groupby(x.race_id).transform("any")
    alt["C081_rest"] = z.C081 & ~used
    alt["C091_rest"] = z.C091 & ~used
    alt["union"] = z.C088 | alt["C091_rest"]
    alt["C088_and_098"] = z.C088 & z.C098
    alt["C088_only"] = z.C088 & ~z.C098
    alt["C098_only"] = z.C098 & ~z.C088
    alt["C088_and_051"] = z.C088 & z.C051
    alt["C051_rest"] = z.C051 & ~used
    alt["prior104"] = x.prior104
    alt["prior103"] = x.prior103
    prior = pd.DataFrame({key: alt.pop(key) for key in ["prior104", "prior103"]})
    flags = pd.DataFrame(alt)
    assert not flags.loc[~x.remain].any().any()
    rows = []
    profile = []
    means = []
    for src, q in x.groupby("source"):
        for period, mask in [
            ("all", q.year.ge(0)),
            ("early", q.year.lt(2024)),
            ("late", q.year.ge(2024)),
        ]:
            t = q[mask]
            if len(t):
                u = s.groups(
                    t, flags.loc[t.index], ci=src == "JRDB" and period == "all"
                )
                rows.append(
                    u.rename_axis("rule")
                    .reset_index()
                    .assign(source=src, period=period)
                )
        scopes = dict(
            old104=x.prior104,
            old103=x.prior103,
            extended=x.prior104 & x.trip_change.gt(0) & x.same_surface,
            all_upper=replay,
            excluded_upper=replay & ~x.remain,
            prev_strong=x.prior104 & x.prev_and_strong,
        )
        for k in "C051 C055 C081 C088 C091 C094 C098 C100".split():
            scopes[k] = z[k]
        for key, mask in scopes.items():
            a = x[mask & x.source.eq(src)]
            if not len(a):
                continue
            profile.append(
                dict(source=src, scope=key, group="total", level="all", **summary(a))
            )
            for field in "year win period class_name track_code distance_band market_rank D_rank trip trip_type near_ok dist_fit weaker weaker_last last3 closing sustained3 prev_sustain speed less_pressure over1 over3 close_rank path actual_late1 actual_late3 actual_back actual_advance top4 prev_and_strong Klow hit_route odds_group had_podium race_group y_fight".split():
                for label, v in a.groupby(field, dropna=False, observed=True):
                    profile.append(
                        dict(
                            source=src,
                            scope=key,
                            group=field,
                            level=label,
                            **summary(v),
                        )
                    )
            for subset, v in [("all", a), ("win", a[a.win]), ("lose", a[~a.win])]:
                if not len(v):
                    continue
                for k in "ease ease_last enemy last_enemy enemy_n class_gap hard_close last_late_rank last_finish last_s4 previous_kick past_kick past_late3 past_behind3 near_starts near_podium near_kick f_blood f_cross f_sire f_dam f_work f_idm_velocity f_rival_fast hist_burst_avg hist_sustained_avg hist_good_finish_avg p_run_sustained p_run_burst kick_p kick_rank long_rank relief pace_delta clock_delta gap_delta actual_gap actual_kick rank_end s3 s4 actual_late_pos paid low D_win support total67 off_win retained premium1 premium3".split():
                    b = v[k].dropna()
                    if len(b):
                        means.append(
                            dict(
                                source=src,
                                scope=key,
                                subset=subset,
                                variable=k,
                                n=len(b),
                                avg=b.mean(),
                                median=b.median(),
                            )
                        )
    write(pd.DataFrame(profile), "profiles")
    write(pd.DataFrame(means), "means")
    write(pd.concat(rows), "sensitivity")
    orig = []
    for src, t in x.groupby("source"):
        orig.append(
            s.groups(t.assign(A_high=False), prior.loc[t.index], ci=src == "JRDB")
            .rename_axis("rule")
            .reset_index()
            .assign(source=src)
        )
    write(pd.concat(orig), "previous")
    base = "source race_date race_id horse_number name class_name distance track_code decision market_rank low D_rank D_win support total67 retained off_win last_date last_track last_meters last_finish last_late_rank trip_change last_enemy enemy ease_last ease enemy_n relief near_podium f_cross f_blood hist_sustained_avg hist_burst_avg kick_rank long_rank fav1_support fav1_D_win fav3_support fav3_D_win premium3".split()
    titles = "情報元 日付 レースID 馬番 馬名 クラス 距離 芝ダ 判断時点JST分 時点人気 単勝 D順位 D勝率 市場支持率 前回総合勝率 K確率 K外経由勝率 前走日 前走芝ダ 前走距離 前走着順 前走上がり順位 距離増減 前走相手IDM 今回相手IDM 前走相手との差 直近平均相手との差 相手IDM集計走数 先頭時計基準差秒 類似距離3着内数 父系母父系評価 距離帯血統評価 過去持続型率 過去瞬発型率 末脚予測順位 持続型予測順位 市場1位支持率 市場1位D勝率 市場上位3頭支持率 市場上位3頭D勝率 上位3頭支持差".split()
    after = "s3 s4 rank_end path clock_delta pace_delta gap_delta actual_kick fav1_win fav3_win real_finish win paid".split()
    labels = "実3角 実4角 上がり順位 末脚型 自身前半時計差秒 先頭時計差秒 先頭からの差の変化秒 上がり中央値との差秒 市場1位勝利 市場上位3頭勝利 着順 的中 払戻円".split()
    out = x[base + after].rename(
        columns=dict(zip(base + after, titles + labels, strict=True))
    )
    write(out[x.prior104], "detail104")
    write(out[x.prior104 & x.win], "winners")
    for k in ["C088", "C091", "C051", "C100"]:
        write(out[z[k]], k)


if __name__ == "__main__":
    main()
