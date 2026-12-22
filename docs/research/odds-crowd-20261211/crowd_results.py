"""Settlement and ex-post SED diagnostics, separate from candidate selection."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from crowd_select import KEY, OUT, PREV, RIDER, check, rules, s, store
from rider_score import ci, summary


def closing(days):
    pins = s.eh.read(RIDER / "inputs.json")["sed"]
    rows = []
    used = set()
    for day, b, _ in s.eh.members():
        if day not in days or day in used:
            continue
        assert hashlib.sha256(b).hexdigest() == pins[day]["sha"]
        used.add(day)
        for line in b.splitlines():
            if (
                len(line) < 180
                or not line[8:10].isdigit()
                or line[18:26] != day.replace("-", "").encode()
            ):
                continue
            yr = int(day[:4])
            rid = s.eh.race_id_from_key(line[:8].decode("ascii"), file_year=yr)
            hid = s.eh.horse_id_from_blood_no(line[10:18].decode("ascii"), race_year=yr)
            if not rid or not hid:
                continue
            try:
                price = float(line[174:180])
            except ValueError:
                price = np.nan
            rows.append(
                (rid, day, hid, int(line[8:10]), price if price > 0 else np.nan)
            )
    assert used == days
    return pd.DataFrame(rows, columns=KEY + ["final"])


def load():
    check(OUT / "selection.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    r = pd.read_parquet(OUT / "rules.parquet")
    assert r.equals(pd.DataFrame(dict(rules(z))))
    t = s.eh.read(OUT / "selection.json")
    result = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["paid", "win", "refund", "early", "fade", "fight", "gap"],
    )
    fin = closing(set(z.race_date))
    x = z.merge(result, on=KEY, validate="1:1").merge(
        fin, on=KEY, validate="1:1", how="left"
    )
    assert x[KEY].equals(z[KEY])
    assert np.allclose(x.loc[x.win, "final"] * 100, x.loc[x.win, "paid"])
    assert x.groupby("race_id").win.sum().eq(1).all()
    x["qfinal"] = (1 / x.final) / (1 / x.final).groupby(x.race_id).transform("sum")
    x.loc[x.final.isna().groupby(x.race_id).transform("any"), "qfinal"] = np.nan
    x["quote"] = 100 * (x.low * x.win + x.refund)
    x["ratio_final"] = x.final / x.low
    for side, mask in dict(D=x.dtop, M=x.fav).items():
        v = x[mask].set_index("race_id")
        for k in [
            "paid",
            "win",
            "quote",
            "qfinal",
            "final",
            "low",
            "market",
            "first8",
            "early",
            "fade",
            "gap",
            "front_full",
            "horse_number",
        ]:
            x[side + "_" + k] = x.race_id.map(v[k])
    old = pd.read_csv(
        RIDER / "532-ja.csv", dtype={"レースID": str, "馬ID": str}
    ).set_index("レースID")
    a = x[x.old & x.source.eq("JRDB")]
    assert (
        len(a) == len(old) == 532
        and (old.loc[a.race_id, "馬ID"].to_numpy() == a.horse_id).all()
    )
    assert (old.loc[a.race_id, "払戻円"].to_numpy() == a.paid).all()
    assert x.loc[x.focus, "paid"].sum() == 6550 and x.focus.sum() == 45
    assert x.race_id[x.old].is_unique
    assert not r[x.excluded].any().any()
    return x, r, t


def periods(x, years=False):
    yield "all", x
    yield "early", x[x.year.le(2023)]
    yield "later", x[x.year.ge(2024)]
    if years:
        for y, g in x.groupby("year"):
            yield str(y), g


def report(g, interval=False):
    if not len(g):
        return dict(n=0, hits=0, net=0)
    assert g.race_id.is_unique
    b = summary(g, interval)
    b.update(
        quote=g.quote.mean(),
        price=g.low.mean(),
        close=g.final.mean(),
        lower=g.final.lt(g.low).sum(),
        q=g.market.mean(),
        qfinal=g.qfinal.mean(),
        p=g.prob_full.mean(),
        ev=g.ev.mean(),
        d_p=g.d_p.mean(),
        M_hits=g.M_win.sum(),
        M_roi=g.M_paid.mean(),
        M_q=g.fav_market.mean(),
        M_p=g.full_M.mean(),
        M_fin=g.M_qfinal.mean(),
        D_hits=g.D_win.sum(),
        D_roi=g.D_paid.mean(),
        D_p=g.full_D.mean(),
        D_q=g.dtop_market.mean(),
        D_fin=g.D_qfinal.mean(),
        ratio=g.ratio.mean(),
        diff=g.price_gap.mean(),
        over=g.over.mean(),
        under=g.under.mean(),
        votes=g.first8.mean(),
        cv=g.cv.mean(),
        eff=g.meff.mean(),
        rider=g.push.mean(),
        rival=g.othermax.mean(),
        debut=g.debut.sum(),
        edge8=g.edge8.mean(),
        rank=g.d_rank.mean(),
        odds_rank=g.market_rank.mean(),
        red_day_min=(g.paid - 100).groupby(g.race_date).sum().min(),
    )
    if interval:
        for side in ["M", "D"]:
            delta = g.paid - g[side + "_paid"]
            lo, hi = ci(g, delta)
            b.update(
                {side + "_lo": lo, side + "_hi": hi, side + "_delta": delta.mean()}
            )
    return b


def groups(x):
    return dict(
        all=x.low.gt(0),
        over=x.over.gt(0),
        over2=x.over.ge(0.02),
        not_over=x.over.le(0),
        share30=x.fav_market.ge(0.30),
        below30=x.fav_market.lt(0.30),
        gap10=x.price_gap.ge(0.1),
        gaplow=x.price_gap.lt(0.1),
        big=x.ratio.ge(1.7),
        small=x.ratio.lt(1.7),
        under2=x.under.ge(0.02),
        underlow=x.under.lt(0.02),
        isolated=x.othermax.lt(0.15),
        other=x.othermax.ge(0.15),
        pair5=x.excess.ge(0.05),
        pairlow=x.excess.lt(0.05),
        concentrated=x.meff.lt(7),
        dispersed=x.meff.ge(7),
        value=x.ev.ge(1),
        below=x.ev.lt(1),
        **{"rank" + str(i): x.market_rank.eq(i) for i in [2, 3]},
        rank4plus=x.market_rank.ge(4),
        stable=x.first8.ge(6),
        unstable=x.first8.lt(6),
        debut=x.debut,
        raced=~x.debut,
        maiden=x.class_name.eq("未勝利"),
        short=x.distance.le(1400),
        long=x.distance.gt(1400),
        turf=x.track_code.eq(1),
        dirt=x.track_code.eq(2),
        push=x.push.ge(0),
        negative=x.push.lt(0),
        change=x.changed.eq(1),
        same=x.changed.eq(0),
        front=x.frontgap.ge(0),
        back=x.frontgap.lt(0),
        risk=x.m_trouble.ge(0.15),
        safe=x.m_trouble.lt(0.15),
        fall=x.final.lt(x.low),
        rise=x.final.ge(x.low),
        M_leads=x.M_early.le(3),
        M_held=x.M_early.gt(3),
        M_fade=x.M_fade.eq(1),
        M_finish=x.M_fade.eq(0),
        rev=x.reverse,
        nonrev=~x.reverse,
        top8=x.top_votes.eq(8),
        positive=x.edge8.gt(0),
        nonpositive=x.edge8.le(0),
    )


def main():
    x, r, t = load()
    print(x.groupby("source").final.agg(["size", "count"]))
    x.to_parquet(OUT / "settled.parquet", index=False)
    scores = []
    selected = list(dict.fromkeys(t["passed"] + list(t["choices"].values())))
    for name, mask in r.items():
        for source in ["JRDB", "JRA"]:
            b = x[mask & x.source.eq(source)]
            for k, g in periods(b):
                if source == "JRA" and k != "all":
                    continue
                scores.append(
                    dict(
                        source=source,
                        rule=name,
                        period=k,
                        **report(g, name in selected),
                    )
                )
    a = pd.DataFrame(scores)
    dev = pd.read_csv(OUT / "development.csv").set_index("rule")
    assert (
        a.query("source=='JRDB' and period=='early'")
        .set_index("rule")[["n", "hits", "net"]]
        .eq(dev[["n", "hits", "net"]])
        .all()
        .all()
    )
    a.to_csv(OUT / "grid.csv", index=False)
    print(
        a[a.rule.isin(selected) & a.period.ne("early")][
            ["source", "period", "rule", "n", "hits", "roi", "net", "zero", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )
    sets = dict(
        focus=x.focus,
        old=x.old,
        outside=x.dtop & ~x.excluded,
        reverse=x.dtop & ~x.excluded & x.reverse,
        allReverse=x.dtop & x.reverse,
        prior=x.reverse & x.dtop & x.old389race,
        aligned=r["aligned.all.any"],
        other=x.dtop & ~x.excluded & x.reverse & ~x.over.gt(0),
        over=x.dtop & ~x.excluded & x.over.gt(0),
    )
    for k in selected:
        sets[k] = r[k]
        sets["combined." + k] = x.old | r[k]
    rows = []
    profiles = []
    daily = []
    for name, mask in sets.items():
        for src in ["JRDB", "JRA"]:
            b = x[mask & x.source.eq(src)]
            for per, g in periods(b, True):
                rows.append(
                    dict(
                        source=src,
                        rule=name,
                        period=per,
                        **report(g, per in ("all", "early", "later")),
                    )
                )
            for day, g in b.groupby("race_date"):
                daily.append(
                    dict(
                        rule=name,
                        source=src,
                        day=day,
                        n=len(g),
                        hits=g.win.sum(),
                        net=g.paid.sum() - 100 * len(g),
                    )
                )
            if src == "JRDB" and not name.startswith("combined"):
                for tag, m in groups(b).items():
                    v = b[m]
                    if len(v):
                        profiles.append(dict(rule=name, group=tag, **report(v)))
    files = [OUT / "settled.parquet", OUT / "grid.csv"]
    for k, rows0 in dict(scores=rows, profiles=profiles, daily=daily).items():
        files.append(OUT / (k + ".csv"))
        pd.DataFrame(rows0).to_csv(files[-1], index=False)
    store(
        "results",
        [
            Path(__file__),
            OUT / "selection.json",
            PREV / "replay.parquet",
            RIDER / "inputs.json",
            RIDER / "532-ja.csv",
            *files,
        ],
    )


if __name__ == "__main__":
    main()
