"""Descriptive results and explicitly retrospective rules. Never used in selection."""

from pathlib import Path

import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import OUT, check, save
from rider_score import ci, summary


def masks(x):
    r = pd.read_parquet(OUT / "flags.parquet")
    m = {
        k: r[name]
        for k, name in dict(
            A="r45.past.higher",
            B="r45.regain.higher",
            C="r67.recovered.maiden",
            D="r67.pressure.other",
            reference="r45.convert.higher",
            front="r45.stable.mid",
            wide="r47.all3.mid",
        ).items()
    }
    ok = x.focus & x.reach_n.gt(0)
    a = ok & x.d_rank.le(5)
    high = x.class_name.isin(["2勝", "3勝", "オープン"])

    def ids(f):
        return x.race_id.isin(x.loc[f, "race_id"])

    def top(f):
        return pick(x, f, "new_joint")

    for j in (3, 4, 5, 6, 7):
        conv = a & x.rank_convert.le(j)
        m["A" + str(j)] = high & top(conv & x.power_attack_avg.gt(0))
        m["B" + str(j)] = high & top(conv & x.rank_recovery.le(j))
        m["AB" + str(j)] = m["A" + str(j)] | (m["B" + str(j)] & ~ids(m["A" + str(j)]))
    for k in "AB":
        assert m[k].equals(m[k + "5"])
    m["AB"] = m["AB5"]
    m["Bextra"] = m["AB"] & ~m["A"]
    m["common"] = m["A"] & m["B"]
    m["Cextra"] = m["C"] & ~ids(m["AB"])
    m["ABC"] = m["AB"] | m["Cextra"]
    m["Dextra"] = m["D"] & ~ids(m["ABC"])
    m["ABCD"] = m["ABC"] | m["Dextra"]
    m["noPast"] = high & top(a & x.rank_convert.le(5) & x.power_attack_avg.eq(0))
    m["unknown"] = high & top(a & x.rank_convert.le(5) & x.power_attack_avg.isna())
    m["without_class"] = (
        top(a & x.rank_convert.le(5) & x.power_attack_avg.gt(0)) & ~high
    )
    m["broad"] = top(a) & high
    m["past_only"] = top(a & x.power_attack_avg.gt(0)) & high
    m["prior"] = (
        pick(x, a & x.r_convert.le(5) & x.power_attack_avg.gt(0), "p_joint") & high
    )
    m["old552"] = x.old552
    return m


def profile(v):
    u = v[v.reach.eq(1)]
    return dict(
        horses=len(v),
        wins=v.win.sum(),
        observed=v.reach.count(),
        reached=len(u),
        won=u.win.sum(),
        reach=v.reach.mean(),
        conv=u.win.mean(),
        pred=u.new_convert.mean(),
        base=u.p_convert.mean(),
        market=u.market.mean(),
        back=v.behind.sum(),
        att=u.attack.mean(),
        res=u.resist.mean(),
        rec=u.recovery.mean(),
        sustain=u.sustain.mean(),
        threat=u.threats.mean(),
        d=u.d_p.mean(),
        avg=v.low.mean(),
        price=v.final.mean(),
        quoted=v.quote.mean(),
        total=v.new_total.mean(),
        p_reach=v.p_reach.mean(),
    )


def profiles(x):
    rows = []
    for src in ["JRDB", "JRA"]:
        v = x[x.source.eq(src) & x.focus]
        for name, f in dict(
            all=v.focus,
            short=v.straight_long.eq(0),
            long=v.straight_long.eq(1),
            hill=v.hill.eq(1),
            other=v.hill.eq(0),
            turf=v.track_code.eq(1),
            dirt=v.track_code.eq(2),
            good=v.wet.eq(0),
            wet=v.wet.eq(1),
            missing=v.wet.isna(),
            danger=v.threats.ge(3),
            clear=v.threats.lt(3),
            past=v.power_attack_avg.gt(0),
            no=v.power_attack_avg.eq(0),
            hold=v.hold_resist_avg.gt(0),
            lost=v.hold_resist_avg.eq(0),
            rally=v.rally_recovery_avg.gt(0),
            fail=v.rally_recovery_avg.eq(0),
            r45=v.d_rank.le(5),
            r67=v.d_rank.ge(6),
            higher=v.class_name.isin(["2勝", "3勝", "オープン"]),
            attack=v.attack.eq(1),
            slow=v.attack.eq(0),
            resist=v.resist.eq(1),
            caught=v.resist.eq(0),
            open=v.tight.eq(0),
            dropped=v.reverse_run.notna(),
        ).items():
            rows.append(dict(source=src, group=name, **profile(v[f])))
        for keys in [
            ["track_code", "wet"],
            ["straight_long", "hill", "threats3"],
            ["track_code", "threats3"],
            ["class_name", "d_rank"],
        ]:
            for k, t in v.assign(threats3=v.threats.ge(3)).groupby(keys, dropna=False):
                rows.append(
                    dict(source=src, group=str(list(zip(keys, k))), **profile(t))
                )
    return pd.DataFrame(rows)


def ability(x):
    rows = []
    for src in ["JRDB", "JRA"]:
        v = x[x.focus & x.source.eq(src)]
        for k in [
            "attack",
            "resist",
            "sustain",
            "recovery",
            "reverse_run",
            "convert",
            "chaser",
            "market",
            "d_p",
        ]:
            col = k if k in ["market", "d_p"] else "new_" + k
            for label in dict.fromkeys(
                ["convert", k if k not in ["d_p", "market"] else "convert"]
            ):
                u = v[v[label].notna()]
                if len(u) < 4:
                    continue
                for bucket, t in u.groupby(
                    pd.qcut(u[col], 4, duplicates="drop", labels=False)
                ):
                    rows.append(
                        dict(
                            source=src,
                            indicator=k,
                            target=label,
                            quartile=bucket + 1,
                            n=len(t),
                            pred=t[col].mean(),
                            rate=t[label].mean(),
                            positive=t[label].sum(),
                            market=t.market.mean(),
                            d=t.d_p.mean(),
                        )
                    )
    return pd.DataFrame(rows)


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    old = pd.read_parquet(OUT / "old.parquet")
    m = masks(x)
    rows = []
    pairs = []
    daily = []
    for label, mask in m.items():
        assert x[mask].race_id.is_unique
        if label != "old552":
            assert x.loc[mask, "focus"].all()
        for src in ["JRDB", "JRA"]:
            u = x[mask & x.source.eq(src)]
            for per, t in periods(u, True):
                if not len(t):
                    continue
                rows.append(
                    dict(
                        source=src,
                        rule=label,
                        period=per,
                        **summary(t, True),
                        **profile(t),
                    )
                )
            if label not in ["A", "B", "AB", "ABC", "ABCD", "front", "wide"]:
                continue
            for per, t in periods(
                pd.concat([old[old.source.eq(src)], u], ignore_index=True)
            ):
                if not len(t):
                    continue
                assert t.race_id.is_unique
                rows.append(
                    dict(
                        source=src, rule="old+" + label, period=per, **summary(t, True)
                    )
                )
            if not len(u):
                continue
            for dt, t in u.groupby("race_date"):
                daily.append(dict(source=src, rule=label, date=dt, **summary(t)))
            field = x[x.race_id.isin(u.race_id)]
            for name, k in dict(
                D="d_p",
                market="market",
                old="p_joint",
                new="new_joint",
                convert="new_convert",
                prior="p_convert",
                total="new_total",
            ).items():
                for scope, candidates in dict(
                    rank45=field.d_rank.between(4, 5) & field.reach_n.gt(0),
                    rank47=field.d_rank.between(4, 7) & field.reach_n.gt(0),
                    all=field.d_rank.gt(0),
                ).items():
                    a = field[pick(field, candidates, k)].set_index("race_id")
                    if len(a) != len(u):
                        continue
                    for per, t in periods(u):
                        if not len(t):
                            continue
                        t = t.set_index("race_id")
                        b = a.loc[t.index]
                        assert b.decision.equals(t.decision)
                        delta = t.paid - b.paid
                        lo, hi = ci(t, delta)
                        pairs.append(
                            dict(
                                source=src,
                                rule=label,
                                period=per,
                                scope=scope,
                                metric=name,
                                same=t.horse_id.eq(b.horse_id).sum(),
                                gain=delta.mean(),
                                lower=lo,
                                upper=hi,
                                **summary(b),
                            )
                        )
    files = dict(
        scores=pd.DataFrame(rows),
        paired=pd.DataFrame(pairs),
        daily=pd.DataFrame(daily),
        profile=profiles(x),
        ability=ability(x),
    )
    for k, v in files.items():
        v.to_csv(OUT / (k + ".csv"), index=False)
    save(
        "analysis",
        [Path(__file__), OUT / "result.json", *[OUT / (k + ".csv") for k in files]],
    )


if __name__ == "__main__":
    main()
