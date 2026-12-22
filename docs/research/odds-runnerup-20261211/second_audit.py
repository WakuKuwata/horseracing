"""Post-selection comparisons. Never use the later diagnostics for the original choice."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from second_score import periods, stats
from second_select import OUT, check, save


def labels(x):
    ext = x.strict & x.usable & x.consensus
    alt = x.scope.eq("different") & ext
    pop = x.scope.eq("favorite") & ext
    agree = x.scope.eq("agree") & x.usable & x.consensus
    dual = x.bothways.ge(0.05)
    near = x.ability.le(0.06)
    strong = x.conv.ge(0.38)
    back = x.chance_held.ge(0.14)
    r = dict(
        original=x.focus,
        old=x.old,
        old_other=x.group174 & ~x.focus & x.d2,
        different=alt,
        favorite=pop,
        agree=agree,
        extra=ext,
        primary=alt & near,
        selected=pop & near & strong,
        **{
            "25": alt & dual,
            "90": pop & dual,
            "115": ext & dual,
            "21": alt & strong,
            "95": pop & strong,
            "116": ext & strong,
            "80": pop & near & back,
            "821": x.old | (ext & dual),
            "765": x.old | (pop & near & strong),
        },
    )
    for k in ["115", "116", "25", "90", "21", "80", "selected", "primary"]:
        assert not x.loc[r[k], "excluded"].any() and x.loc[r[k], "race_id"].is_unique
    for tag, m in {
        "75": x.focus,
        "242": ext,
        "63": alt,
        "179": pop,
        "agree": agree,
    }.items():
        for c in [0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07]:
            r[f"{tag}.dual{c}"] = m & x.bothways.ge(c)
        for c in [0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.41]:
            r[f"{tag}.conv{c}"] = m & x.conv.ge(c)
    for k in ["115", "25", "90", "116", "21", "80", "selected", "primary", "original"]:
        for label, m in dict(
            debut=x.deb,
            raced=~x.deb,
            near=near,
            far=~near,
            dual=dual,
            other=~dual,
            strong=strong,
            off=~strong,
            single=dual & ~strong,
            both=dual & strong,
            neither=~dual & ~strong,
            onlyConv=~dual & strong,
        ).items():
            r[k + "." + label] = r[k] & m
    r.update(
        {
            "79": ext & dual & strong,
            "785": x.old | (ext & dual & strong),
            "127": ext & ~dual,
            "focus26": x.focus & dual,
            "focus49": x.focus & ~dual,
            "bothOther": alt & dual & strong,
            "bothM": pop & dual & strong,
            "onlyD": ext & dual & ~strong,
            "onlyC": ext & ~dual & strong,
            "neither": ext & ~dual & ~strong,
            "79raced": ext & strong & dual & ~x.deb,
            "79debut": ext & strong & dual & x.deb,
        }
    )
    return r


def slices(x):
    dual = x.bothways.ge(0.05)
    near = x.ability.le(0.06)
    return dict(
        all=x.d2,
        near=near,
        far=~near,
        close3=x.ability.le(0.03),
        gap36=x.ability.gt(0.03) & near,
        gap610=x.ability.gt(0.06) & x.ability.le(0.1),
        gap10=x.ability.gt(0.1),
        ratio=x.relative.ge(0.8),
        no1=x.votes1.eq(0),
        some1=x.votes1.gt(0),
        all2=x.votes2.eq(8),
        lower=x.votes2.lt(8),
        top=x.d_p.ge(0.18),
        rest=x.d_p.lt(0.18),
        sim=x.beat1,
        nosim=~x.beat1,
        floor=x.resist,
        nofloor=~x.resist,
        front=x.front_full.ge(x.one_front_full),
        back=x.front_full.lt(x.one_front_full),
        cover=x.chance_held.ge(0.14),
        weak=x.chance_held.lt(0.14),
        balance=x.balance.le(0.35),
        unbalance=x.balance.gt(0.35),
        prove=x.successful_styles.ge(2),
        unproven=x.successful_styles.lt(2),
        risk=x.one_trouble_full.ge(0.15),
        safe=x.one_trouble_full.lt(0.15),
        strong=x.conv.ge(0.38),
        soft=x.conv.lt(0.38),
        vs=x.conv.ge(x.one_conv),
        vslose=x.conv.lt(x.one_conv),
        gained=x.winlift.gt(0) & x.haspast,
        losing=x.winlift.le(0) & x.haspast,
        hist=x.history_wins.gt(0),
        virgin=x.history_wins.eq(0) & x.haspast,
        recentwin=x.recent_wins.gt(0),
        minor=x.repeated_minor.ge(2),
        dual=dual,
        notdual=~dual,
        dualnear=dual & near,
        dualfar=dual & ~near,
        oneSideNear=~dual & near,
        oneSideFar=~dual & ~near,
        dualHigh=dual & x.joint_win.ge(0.15),
        singleHigh=~dual & x.joint_win.ge(0.15),
        dualLow=dual & x.joint_win.lt(0.15),
        singleLow=~dual & x.joint_win.lt(0.15),
        press=x.press_p.ge(0.05) & x.rally_p.lt(0.05),
        rally=x.rally_p.ge(0.05) & x.press_p.lt(0.05),
        small=x.press_p.lt(0.05) & x.rally_p.lt(0.05),
        debut=x.deb,
        raced=~x.deb,
        maiden=x.class_name.eq("未勝利"),
        one=x.class_name.eq("1勝"),
        short=x.distance.le(1400),
        long=x.distance.gt(1400),
        grass=x.track_code.eq(1),
        dirt=x.track_code.eq(2),
        change=x.changed.eq(1),
        unchanged=x.changed.eq(0),
        rank23=x.market_rank.le(3),
        rank4=x.market_rank.ge(4),
        positive=x.edge.gt(0),
        cheap=x.edge.ge(0.04),
        smaller=x.edge.lt(0.04),
        mid=x.value8.between(1, 1.5, inclusive="left"),
        high=x.value8.ge(1.5),
        low=x.value8.lt(1),
        oddsDown=x.final.lt(x.low),
        oddsUp=x.final.ge(x.low),
        frontActual=x.early.le(3),
        heldActual=x.early.gt(3),
        frontEnd=x.final_corner.le(3),
        backEnd=x.final_corner.gt(3),
        leaderFade=x.one_fade.eq(1),
        leaderOk=x.one_fade.eq(0),
        marketFade=x.market1_fade.eq(1),
        marketOk=x.market1_fade.eq(0),
    )


def match(a):
    # No replacement. Fix group, debut and era, then match on market share and total predicted win.
    rows = []
    for key, b in a.groupby(["scope", "deb", a.year.ge(2024)]):
        pos = b[b.bothways.ge(0.05)]
        neg = b[b.bothways.lt(0.05)]
        if not len(pos) or not len(neg):
            continue

        def dist(k):
            return abs(pos[k].to_numpy()[:, None] - neg[k].to_numpy()[None, :])

        market = dist("market")
        strength = dist("joint_win")
        cost = np.where((market <= 0.04) & (strength <= 0.04), market + strength, 1e4)
        i, j = linear_sum_assignment(cost)
        for l, h in zip(i, j, strict=True):
            if cost[l, h] > 1:
                continue
            t, u = pos.iloc[l], neg.iloc[h]
            row = {k: t[k] for k in ["scope", "deb", "year"]}
            for side, xx in [("target", t), ("control", u)]:
                for k in [
                    "race_id",
                    "race_date",
                    "market",
                    "joint_win",
                    "win",
                    "paid",
                    "low",
                ]:
                    row[side + "_" + k] = xx[k]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    check(OUT / "settlement.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    r = pd.read_parquet(OUT / "flags.parquet")
    masks = labels(x)
    for key, name in {
        "selected": "favorite.near.strong",
        "primary": "different.any.near",
        "25": "different.any.dual",
        "90": "favorite.any.dual",
        "21": "different.any.strong",
        "80": "favorite.near.back",
    }.items():
        assert np.array_equal(masks[key][x.d2], r[name])
    files = []

    def write(name, b):
        dest = OUT / (name + ".csv")
        b.to_csv(dest, index=False)
        files.append(dest)

    scores = []
    daily = []
    profiles = []
    for name, m in masks.items():
        for src in ["JRDB", "JRA"]:
            v = x[m & x.source.eq(src)]
            annual = "." not in name
            for per, g in periods(v, annual):
                if src == "JRA" and per != "all":
                    continue
                scores.append(
                    dict(
                        source=src,
                        rule=name,
                        period=per,
                        **stats(g, annual and per in ["all", "early", "later"]),
                    )
                )
            if annual:
                for d, b in v.groupby("race_date"):
                    daily.append(
                        dict(
                            source=src,
                            rule=name,
                            date=d,
                            n=len(b),
                            net=b.paid.sum() - 100 * len(b),
                            hits=b.win.sum(),
                        )
                    )
            if src != "JRDB" or name not in [
                "original",
                "original.raced",
                "original.debut",
                "extra",
                "different",
                "favorite",
                "115",
                "25",
                "90",
                "agree",
            ]:
                continue
            for tag, q in slices(v).items():
                h = v[q]
                if len(h):
                    profiles.append(dict(rule=name, group=tag, **stats(h)))
    write("scores", pd.DataFrame(scores))
    write("profiles", pd.DataFrame(profiles))
    write("daily", pd.DataFrame(daily))
    jp = x.source.eq("JRDB")
    compare = []
    cols = "d_p mean market qfinal low final win paid placed top_votes votes1 cv ability relative sim change floor5 chance_held front_full trouble_full direct conv joint_win press_p rally_p history_runs history_wins history_places history_convert history_rate repeated_minor recent_wins recent_places successful_styles winlift convlift value8 edge".split()
    for tag in [
        "original",
        "original.raced",
        "original.debut",
        "extra",
        "115",
        "25",
        "90",
    ]:
        b = x[masks[tag] & jp]
        field = x[x.race_id.isin(b.race_id)]
        for who, g in {
            "D1": field[field.dtop],
            "D2": b,
            "M": field[field.fav],
            "D2won": b[b.win],
            "D2lost": b[~b.win],
        }.items():
            compare.append(
                dict(rule=tag, who=who, n=len(g), **g[cols].mean().to_dict())
            )
    write("comparison", pd.DataFrame(compare))
    linked = match(x[masks["extra"] & jp])
    write("matched", linked)
    print(
        linked.groupby("scope").agg(
            n=("target_paid", "size"),
            p=("target_paid", "mean"),
            q=("control_paid", "mean"),
        )
    )
    save("audit", [Path(__file__), OUT / "settlement.json", *files])


if __name__ == "__main__":
    main()
