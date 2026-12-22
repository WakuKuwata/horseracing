"""Replay unchanged D tickets and independent additions. Evaluate forecast skill first."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_distance as sd
import screen as sc

s, OUT = sc.s, sc.OUT


def skill(t, days, w):
    r = t.drop_duplicates("race_id")
    row = dict(
        races=len(r),
        horses=len(t),
        actual_front=t.front.mean(),
        lead=t.loc[t.pos_rank.eq(1), "front"].mean(),
        front_hits=t.loc[t.ahead, "front"].mean(),
        base_hits=t.loc[t.pos_base_rank.le(3), "front"].mean(),
    )
    for k, u, y, b, p in [
        ("pace", r, r.seconds, r.pace_normal, r.pace_normal + r.pace_shift),
        ("held", r, r.held, r.retain_normal, r.retain_normal + r.retain_shift),
        ("front", t, t.front, t.pos_base, t.pos),
        ("place", t, t.placed, t.neutral, t.situated),
    ]:
        if k in ("pace", "held"):
            row[k + "_direction"] = ((p > b) == (y > b)).mean()
            row[k + "_increase"] = (y - b)[p > b].mean()
            row[k + "_decrease"] = (y - b)[p < b].mean()
            row[k + "_corr"] = (y - b).corr(p - b)
            a, c = (y - b).abs(), (y - p).abs()
        else:
            a, c = (y - b) ** 2, (y - p) ** 2
        row[k + "_base"] = a.mean()
        row[k + "_full"] = c.mean()
        row[k + "_gain"] = (a - c).mean()
        if w is not None:
            nums = (
                (a - c)
                .groupby(u.race_date)
                .agg(["sum", "size"])
                .reindex(days, fill_value=0)
                .to_numpy()
            )
            lo, hi = sd.ev.ci(sd.ev.ratios(*(w @ nums).T)) or (None, None)
            row[k + "_low"] = lo
            row[k + "_high"] = hi
    return row


def programs(z, flags, plan):
    m = z.extension
    assert (z.loc[m, "prior372"]).all()
    programs = dict(
        D=z.D,
        prior234=z.prior234,
        old27=z.old27,
        dirt60=m & z.dirt,
        prior=m,
        short=z.short & z.model_pick,
    )
    for family, pool in s.groups(z).items():
        programs[family] = sc.pick(z, pool)
        for j in (
            "flow",
            "up",
            "hold",
            "both",
            "either",
            "lead",
            "close",
            "front",
            "closing",
            "positive",
            "up_or_flow",
        ):
            programs[family + "." + j] = flags[family + ".all." + j]
        best = plan["choices"][family]["best"]
        if best:
            programs[family + ".best"] = flags[best]
        choice = plan["choices"][family]["pick"]
        if choice:
            programs[family + ".chosen"] = flags[choice]
    for name, mask in dict(
        dirt=m & z.dirt,
        turf=m & ~z.dirt,
        old=z.old27,
        rest=m & z.dirt & ~z.match,
        prior=m,
    ).items():
        programs[name + ".all"] = mask
        for k, v in dict(
            flow=z.flow,
            up=z.upgrade,
            hold=z.retention_fit,
            neither=~z.flow & ~z.upgrade,
            union=z.flow | z.upgrade,
        ).items():
            programs[name + "." + k] = mask & v
    for name, flag in list(programs.items()):
        if name in ("D", "prior234", "short"):
            continue
        assert (
            not (flag & (z.D | z.prior234 | z.short)).any()
            and z.loc[flag, "race_id"].is_unique
        )
        if name.startswith(("strict", "relaxed")):
            assert not (flag & (z.prior372 | z.D_race)).any()
        if name.endswith(".chosen") or name in (
            "prior.flow",
            "prior.up",
            "prior.hold",
            "dirt.flow",
        ):
            for k, base in dict(D=z.D, full=z.D | z.prior234, plus=z.prior234).items():
                programs[k + "+" + name] = flag | base
            programs[name + ".only_new_race"] = flag & ~z.D_race
            programs[name + ".mid"] = flag & z.mid
            programs[name + ".long"] = flag & z.long
            programs[name + ".outside27"] = flag & ~z.old27
    return programs


def main():
    plan = s.eh.read(OUT / "plan.json")
    z, y = sc.load()
    flags = sc.grid(z)
    assert sc.select(z, y, flags) == plan
    policies = programs(z, flags, plan)
    t = z.merge(
        pd.read_parquet(OUT / "actual.parquet"), on=sc.f.key, how="left", validate="1:1"
    )
    assert (t[sc.f.key].to_numpy() == z[sc.f.key].to_numpy()).all()
    t = pd.concat([t, y], axis=1)
    assert t.front.notna().all() and t.groupby("race_id").placed.sum().eq(3).all()
    t["year"] = t.race_date.str[:4].astype(int)
    accuracy, rows, trial, signal, daily = [], [], [], [], []
    groups = {
        "all": z.distance.gt(0),
        "over": ~z.short,
        "short": z.short,
        "over_turf": ~z.short & ~z.dirt,
        "over_dirt": ~z.short & z.dirt,
        "prior": z.extension,
        "broad": ~z.short & z["add"],
    }
    for src, part in t.groupby("source"):
        for period, u in sd.et.periods(part):
            if u.empty or period == "forward":
                continue
            ident = dict(source=src, period=period)
            core = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = sd.ev.weights(len(days)) if core else None
            for name, mask in policies.items():
                a = u[mask.loc[u.index]]
                rows.append(
                    dict(
                        **ident,
                        rule=name,
                        old27=int(a.old27.sum()),
                        **sd.et.sc.metrics(a, days, w),
                    )
                )
                if period == "all":
                    v = (
                        a.groupby("race_date")
                        .agg(
                            n=("win", "size"),
                            hits=("win", "sum"),
                            payout=("paid", "sum"),
                        )
                        .reindex(days, fill_value=0)
                    )
                    daily.append(
                        v.assign(
                            source=src, rule=name, net=v.payout - 100 * v.n
                        ).reset_index()
                    )
            if not core:
                continue
            for name, mask in groups.items():
                a = u[mask.loc[u.index]]
                if a.empty:
                    continue
                if name not in ("prior", "broad"):
                    accuracy.append(dict(**ident, pool=name, **skill(a, days, w)))
                for axis, values in dict(
                    flow=a.flow_class,
                    upgrade=np.select(
                        [~a.ready, a.upgrade, a.lift.le(-0.01)],
                        ["unknown", "up", "down"],
                        default="flat",
                    ),
                    position=a.ahead,
                    hold=a.retention_fit,
                ).items():
                    for level, b in a.groupby(values):
                        signal.append(
                            dict(
                                **ident,
                                pool=name,
                                axis=axis,
                                level=level,
                                n=len(b),
                                hits=int(b.win.sum()),
                                placed=b.placed.mean(),
                                neutral=b.neutral.mean(),
                                situated=b.situated.mean(),
                                win=b.win.mean(),
                                D=b.d_p.mean(),
                                market=b.market.mean(),
                                roi=b.paid.mean(),
                                front=b.front.mean(),
                                held=b.held.mean(),
                                seconds_shift=(b.seconds - b.pace_normal).mean(),
                            )
                        )
            for name, mask in flags.items():
                b = u[mask.loc[u.index]]
                trial.append(
                    dict(
                        **ident,
                        rule=name,
                        n=len(b),
                        hits=int(b.win.sum()),
                        roi=b.paid.mean(),
                        net=int((b.paid - 100).sum()),
                        stress=int(
                            (b.paid - 100).sum() - (b.paid.max() if len(b) else 0)
                        ),
                    )
                )
    for name, rows2 in dict(
        accuracy=accuracy,
        signal=signal,
        scores=rows,
        grid=trial,
        daily=pd.concat(daily),
    ).items():
        pd.DataFrame(rows2).to_csv(
            OUT / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    keep = t.extension | t.D
    for name, mask in policies.items():
        if name.endswith(".chosen") or name in ("strict.flow", "relaxed.flow"):
            t[name] = mask
            keep = keep | mask
    t["course"] = t.venue + t.surface + t.distance.astype(str)
    t["time"] = pd.to_timedelta(t.decision, unit="m").astype(str).str[7:15]
    cols = (
        "source race_date race_id time course horse_number frame D extension old27 d_rank market_rank d_p low d_ev first3 last3 inside outside_fast near pos pos_rank pace_normal pace_shift retain_shift flow_class flow retention_fit neutral situated lift upgrade seconds held front placed win paid".split()
        + [
            k
            for k in t
            if k.endswith(".chosen") or k in ("strict.flow", "relaxed.flow")
        ]
    )
    tickets = t.loc[keep, cols].copy()
    jp = "出典 日付 レースID 時刻 コース 馬番 枠 D基準 前回117 前回27 D順位 人気 D勝率 単勝 期待倍率 過去前半順位比 過去上がり順位比 内の先行型 外の先行型 両隣の先行型 先行確率 先行予測順位 基準秒 予測秒差 予測前残り増減 展開分類 展開有利 前残り適合 基準3着内率 展開込3着内率 変化 1pt上昇 結果前半秒 結果前残り数 結果先行 結果3着内 的中 払戻円".split()
    tickets.columns = jp + cols[len(jp) :]
    tickets.to_csv(OUT / "tickets.csv", encoding="utf-8-sig", index=False)
    s.eh.write(
        OUT / "manifest.json",
        {
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                Path(sd.__file__),
                OUT / "plan.json",
                *OUT.glob("*.csv"),
            ]
        },
    )


if __name__ == "__main__":
    main()
