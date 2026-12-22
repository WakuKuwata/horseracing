"""Compare 38 with the rest and settle frozen additions separately."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_distance as sd
import select_rebound as r

s, OUT = r.s, r.OUT


def summaries(a):
    return dict(
        n=len(a),
        races=a.race_id.nunique(),
        hits=int(a.win.sum()),
        net=int(a.paid.sum() - 100 * len(a)),
        roi=a.paid.mean(),
        hit=a.win.mean(),
        D=a.d_p.mean(),
        market=a.market.mean(),
        odds=a.low.mean(),
        display=a.d_ev.mean(),
        quote=(100 * a.low * a.win).mean(),
        paid_hit=a.loc[a.win, "paid"].mean(),
        p3=a.prob_mix.mean(),
        valid=a.prev_valid.sum(),
        gain=a.gain.mean(),
        gap3=a.d3gap.mean(),
        gap1=a.d1gap.mean(),
        gap_mix=a.p3gap.mean(),
        cv=a.cv.mean(),
        idm=a.top_idm.mean(),
        prior_finish=a.prev_finish.mean(),
        margin=a.beaten.mean(),
    )


def fields(z):
    core = r.families(z)["core"]
    target = z.target
    priors = z.old157
    other = core & z.d_gap.ge(1) & z.up1
    vals = dict(
        target=target,
        old157=priors,
        old_top=priors & z.band & z.d_rank.le(3),
        old_high=priors & ~z.band & z.r45,
        core=core,
        lower=core & z.d_gap.ge(1),
        near_miss=other,
        old=z.old,
        D=z.D,
        prior27=z.old27,
        prior372=z.prior372,
        back_all=~z.short & z.novel & z.r45 & z.band & z.d_gap.ge(1),
    )
    for i in range(1, 4):
        vals["same_D" + str(i)] = z.race_id.isin(
            z.loc[target, "race_id"]
        ) & z.d_rank.eq(i)
    for k in ("target", "core", "near_miss"):
        for signal in (
            "near",
            "eased",
            "hidden",
            "relief",
            "previous",
            "opposite",
            "idm",
        ):
            vals[k + "." + signal] = vals[k] & r.gates(z)[signal]
    return vals


def splitters(z):
    d = dict(
        near=z.d3gap.le(0.02),
        mix=z.p3gap.le(0),
        idm=z.top_idm.le(3),
        late=z.prev_finish.ge(6),
        higher=z.d1gap.le(0.15),
        odds20=z.low.ge(20),
        priced=z.d_gap.ge(3),
        turf=~z.dirt,
        last_min=z.prev_distance.gt(z.distance),
        extended=z.prev_distance.lt(z.distance),
    )
    for k in "bad against_front against_back eased shape_loss shape_eased less_pressure return_trip class_relief reversal course_fit good_record stable loss narrow finish_kick hidden pace_aligned up1".split():
        d[k] = z[k]
    return d


def main():
    z, y = r.load()
    flags = r.grid(z)
    plan = s.eh.read(OUT / "selection.json")
    assert r.select(z, y, flags) == plan
    masks = fields(z)
    parts = splitters(z)
    chosen = {}
    for fam, rule in plan["choices"].items():
        if rule["pick"]:
            b = pd.Series(z.index.isin(flags[rule["pick"]]), index=z.index)
            chosen[fam] = b
            masks["pick." + fam] = b
            masks["combined." + fam] = z.old | b
            for k, m in [("mid", z.mid), ("long", z.long), ("cheap", z.band & z.r45)]:
                masks["pick." + fam + "." + k] = b & m
    for idx in flags.values():
        assert z.loc[idx, "race_id"].is_unique and z.loc[idx, "unused"].all()
    t = pd.concat([z, y], axis=1)
    t["year"] = t.race_date.str[:4].astype(int)
    profiles, trial, scores, daily = [], [], [], []
    for src, panel in t.groupby("source"):
        for period, u in sd.et.periods(panel):
            if period == "forward" or not len(u):
                continue
            ident = dict(source=src, period=period)
            core = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = sd.ev.weights(len(days)) if core else None
            for name, mask in masks.items():
                a = u[mask.loc[u.index]]
                if not core and not (name.startswith("pick.") or name == "target"):
                    continue
                val = sd.et.sc.metrics(a, days, w)
                val.update(summaries(a))
                scores.append(dict(**ident, rule=name, **val))
                if period == "all" and (name.startswith("pick.") or name == "target"):
                    d = (
                        a.groupby("race_date")
                        .agg(
                            n=("win", "size"), paid=("paid", "sum"), hits=("win", "sum")
                        )
                        .reindex(days, fill_value=0)
                    )
                    daily.append(
                        d.assign(
                            source=src, rule=name, net=d.paid - 100 * d.n
                        ).reset_index()
                    )
            if not core:
                continue
            for name, idx in flags.items():
                a = u.loc[u.index.intersection(idx)]
                net = int(a.paid.sum() - 100 * len(a))
                trial.append(
                    dict(
                        **ident,
                        rule=name,
                        n=len(a),
                        hits=int(a.win.sum()),
                        roi=a.paid.mean(),
                        net=net,
                        stress=net - int(a.paid.max() if len(a) else 0),
                    )
                )
            for pool in ["target", "core", "near_miss", "lower"]:
                a = u[masks[pool].loc[u.index]]
                for axis, m in parts.items():
                    for lev, b in a.groupby(m.loc[a.index]):
                        profiles.append(
                            dict(
                                **ident, pool=pool, axis=axis, level=lev, **summaries(b)
                            )
                        )
    for name, table in dict(
        scores=scores, grid=trial, profiles=profiles, daily=pd.concat(daily)
    ).items():
        pd.DataFrame(table).to_csv(
            OUT / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    post = pd.read_parquet(r.q.OUT / "observed.parquet")
    assert (t[r.p.f.key].to_numpy() == post[r.p.f.key].to_numpy()).all()
    t["actual"] = np.array(r.q.tr.SCENES)[post.scenario.astype(int)]
    t["finish"] = post.finish
    t["final"] = post.final_corner
    t["initial"] = post.early
    t["course"] = t.venue + t.surface + t.distance.astype(str)
    t["time"] = pd.to_timedelta(t.decision, unit="m").astype(str).str[7:15]
    cols = "source race_date race_id time course horse_id horse_number old157 target unused d_rank market_rank low d_p d_ev d3gap d1gap prob_mix p3gap gain top_idm cv votes5 prev_day prev_distance prev_finish prev_early prev_final_corner prev_split_rank prev_delta_sec beaten bad eased shape_loss shape_eased less_pressure return_trip class_relief reversal hidden hist_credit predicted actual initial final finish win paid".split()
    a = t[cols].copy()
    a.columns = "出典 日付 レースID 時刻 コース 馬ID 馬番 前回157 該当38 新規レース D順位 人気 単勝 D勝率 期待倍率 D3位差 D1位差 履歴込3着内率 D3位馬との3着内率差 履歴上昇幅 IDM順位 変動係数 上位5票 前走日 前走距離 前着 前走初回 前走最終 前走上がり順位 前走秒差 前走着差秒 前走ペース不利 予測改善 前走隊列不利 隊列改善 先行競合減 得意距離候補 クラス低下 改善いずれか 着順以上候補 近3走該当数 ペース予測 実ペース 今回初回 今回最終 着順 的中 払戻円".split()
    keep = t.old157 | masks["core"]
    for k, v in chosen.items():
        a[k] = v
        keep = keep | v
    for file, b in [("tickets", keep), ("focus", z.target)]:
        a[b].sort_values(["日付", "レースID", "馬番"]).to_csv(
            OUT / (file + ".csv"), index=False, encoding="utf-8-sig"
        )
    s.eh.write(
        OUT / "manifest.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                Path(__file__),
                OUT / "selection.json",
                *[
                    OUT / (n + ".csv")
                    for n in ["scores", "grid", "profiles", "daily", "tickets", "focus"]
                ],
            ]
        },
    )


if __name__ == "__main__":
    main()
