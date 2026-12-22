"""Source-separated attribution of prior and additional tickets; no selection by results."""

import json
import pandas as pd
import numpy as np
from turn import HERE, OUT, sha
from settle import write
from dual_profiles import accuracy


def stats(a):
    n = len(a)
    if not n:
        return {}
    pay = a.paid.sum()
    return dict(
        n=n,
        wins=a.win.sum(),
        hit=a.win.mean(),
        paid=pay,
        roi=pay / n,
        profit=pay - 100 * n,
        zero1=(pay - a.paid.max()) / n,
        zero2=(pay - a.paid.nlargest(2).sum()) / n,
        odds=a.low.mean(),
        quote=(a.low * a.win * 100).sum(),
        D=a.D_win.sum(),
        market=a.support.sum(),
        previous=a.dual_total.sum(),
        forecast=a.turn_total.sum(),
        fast=a.y_rapid.sum(),
        fast_wins=a.loc[a.y_rapid.eq(1), "win"].sum(),
        lead=a.s4.eq(1).sum(),
        lead_wins=a.route.sum(),
        second=a.s4.eq(2).sum(),
        second_wins=a.second_hit.sum(),
        front=a.y_front3.sum(),
        predkeep=a.keep.sum(),
        kept=a.y_keep.sum(),
        keptwins=a.kept_hit.sum(),
        keptpaid=a.paid[a.kept_hit].sum(),
        expkeepwin=a.turn_path.sum(),
        given=a.reach_win[a.y_keep.eq(1)].sum(),
        behind=a.y_pass3.count(),
        over4=a.y_over3.sum(),
        passed=a.y_pass3.sum(),
        passwins=a.win[a.y_pass3.eq(1)].sum(),
        experienced=a.both_n.gt(0).sum(),
        earlyspeed=a.rapid.mean(),
        prior_keep=a.keep_rate.mean(),
        avgstarts=a.history_size.mean(),
        prior_class=a.c_n_one.mean(),
    )


def derive(x):
    a = x.copy()
    a["one"] = a.class_name.eq("1勝")
    a["period"] = np.where(a.year.ge(2024), "late", "early")
    a["trip"] = np.select(
        [a.distance.eq(1200), a.distance.eq(1400)], ["1200", "1400"], default="other"
    )
    a["oldgroup"] = np.select(
        [a.one & a.distance.eq(1400), a.one, a.distance.eq(1400)],
        ["both", "only1", "only14"],
        default="neither",
    )
    a["path"] = np.select(
        [
            a.c_maiden.eq(1) & a.c_direct_up.eq(1),
            a.c_maiden.eq(1) & a.c_n_one.gt(0),
            a.c_debut_win.eq(1),
        ],
        ["direct", "later", "debut"],
        default="unresolved",
    )
    a["hold"] = np.select(
        [
            a.y_keep.eq(1) & a.s3.eq(a.s4),
            a.y_keep.eq(1) & a.s3.gt(a.s4),
            a.y_front3.eq(1),
            a.y_front3.eq(0),
        ],
        ["same", "gain", "drop", "off"],
        default="unknown",
    )
    a["progress"] = np.select(
        [a.s3.gt(a.s4), a.s3.eq(a.s4), a.s3.lt(a.s4)],
        ["gain", "same", "drop"],
        default="unknown",
    )
    a["stage"] = np.select(
        [a.s3.eq(2) & a.s4.eq(2), a.s3.eq(1) & a.s4.eq(1), a.y_keep.eq(1)],
        ["22", "11", "other_front"],
        default="other",
    )
    a["fight_side"] = np.select(
        [a.y_fight.eq(1) & a.y_rapid.eq(1), a.y_fight.eq(1), a.y_fight.eq(0)],
        ["joined", "avoided", "quiet"],
        default="unknown",
    )
    a["record"] = np.select(
        [a.both_n.gt(0), a.head_win_n.gt(0), a.secwin_n.gt(0)],
        ["both", "head", "second"],
        default="none",
    )
    a["finish_band"] = pd.cut(a.rank_end, [0, 3, 6, 18])
    a["prior_fast"] = pd.cut(a.rapid_rate, [-1, 0.25, 0.5, 1])
    a["prior_one"] = pd.cut(a.c_n_one, [-1, 0, 2, 5, 1000])
    a["ease_sign"] = np.sign(a.c_ease)
    a["last_gap"] = pd.cut(a.c_l_gap, [-1, 0.3, 0.6, 100])
    a["history"] = pd.cut(a.history_size, [-1, 1, 4, 7, 8])
    a["trip_dir"] = np.sign(a.trip_change)
    a["tightened"] = np.sign(a.gap_reduction)
    a["peak"] = a.s3.between(2, 3)
    a["earlytype"] = pd.cut(a.market_rank, [0, 3, 4, 5, 99])
    return a


def main():
    assert (
        sha(OUT / "audit.parquet")
        == json.loads((HERE / "result.json").read_text())["hashes"]["audit.parquet"]
    )
    x = derive(pd.read_parquet(OUT / "audit.parquet"))
    diag = []
    acc = []
    diffs = []
    for src, j in x.groupby("source"):
        old = j[j.old171]
        one = old[old.one]
        u = j[j.free]
        for scope, t in [
            ("prior", old),
            ("one", one),
            ("d14", old[old.distance.eq(1400)]),
            ("d12", old[old.distance.eq(1200)]),
            ("one12", one[one.distance.eq(1200)]),
            ("one14", one[one.distance.eq(1400)]),
            ("later", one[one.path.eq("later")]),
            ("direct", one[one.path.eq("direct")]),
            ("new", u),
            ("new1", u[u.one]),
            ("new14", u[u.distance.eq(1400)]),
            ("new12", u[u.distance.eq(1200)]),
        ]:
            if t.empty:
                continue
            diag.append(
                dict(source=src, scope=scope, group="total", level="all", **stats(t))
            )
            groups = "period year track_code class_name oldgroup trip D_rank".split()
            if not scope.startswith("new"):
                groups += "venue age market_rank history trip_dir hold move stage y_rapid fight_side y_pass3 y_over3 y_keep y_front3 prior_fast finish_band tightened progress peak".split()
                if scope in ["one", "later", "one12", "one14", "direct"]:
                    groups += "path prior_one c_win_front c_last_one c_l_credit ease_sign last_gap c_same_surface c_l_front".split()
            for group in groups:
                for k, a in t.groupby(group, observed=True):
                    diag.append(
                        dict(source=src, scope=scope, group=group, level=k, **stats(a))
                    )
            if not scope.startswith("new"):
                for col, col2 in [
                    ("period", "trip"),
                    ("period", "path"),
                    ("period", "oldgroup"),
                    ("class_name", "trip"),
                    ("hold", "move"),
                    ("track_code", "trip"),
                    ("period", "class_name"),
                ]:
                    if col2 == "path" and scope not in ["later", "one"]:
                        continue
                    for (k, v), a in t.groupby([col, col2], observed=True):
                        diag.append(
                            dict(
                                source=src,
                                scope=scope,
                                group=col + "_" + col2,
                                level=f"{k}_{v}",
                                **stats(a),
                            )
                        )
            t = t.copy()
            t["y_keptwin"] = t.kept_hit.astype(float).where(t.y_keep.notna())
            t["y_total"] = t.win.astype(float).where(t.y_keep.notna())
            tasks = dict(
                y_rapid=["rapid"],
                y_front3=["front3"],
                y_keep=["base_keep", "keep"],
                y_step=["step"],
                y_pass3=["pass3"],
                y_reach_win=["base_reach_win", "noclass_win", "reach_win"],
                y_keptwin=["turn_path"],
                y_total=["D_win", "support", "dual_total", "old_turn", "turn_total"],
            )
            for target, models in tasks.items():
                for m in models:
                    acc.append(
                        dict(
                            source=src,
                            scope=scope,
                            target=target,
                            model=m,
                            **accuracy(t, target, m),
                        )
                    )
                if scope in ["new", "new1"] and src == "JRDB":
                    for oldmodel in models[:-1]:
                        delta = (t[models[-1]] - t[target]) ** 2 - (
                            t[oldmodel] - t[target]
                        ) ** 2
                        mat = (
                            delta.groupby(t.race_date).agg(["sum", "count"]).to_numpy()
                        )
                        rng = np.random.default_rng(1211)
                        sim = (
                            rng.multinomial(
                                len(mat), np.repeat(1 / len(mat), len(mat)), size=10000
                            )
                            @ mat
                        )
                        lo, hi = np.quantile(
                            sim[:, 0] / np.maximum(sim[:, 1], 1), [0.025, 0.975]
                        )
                        diffs.append(
                            dict(
                                scope=scope,
                                task=target,
                                baseline=oldmodel,
                                model=models[-1],
                                delta=delta.mean(),
                                lo=lo,
                                hi=hi,
                            )
                        )
        for k in ["T%03d" % i for i in range(1, 101)] + ["fixed", "annual"]:
            p = j[j[k]]
            if p.empty:
                continue
            for label, v in [
                ("all", p),
                ("early", p[p.year < 2024]),
                ("late", p[p.year >= 2024]),
            ]:
                if not v.empty:
                    diag.append(
                        dict(
                            source=src, scope=k, group="total", level=label, **stats(v)
                        )
                    )
    write(pd.DataFrame(diag), "attribution.csv")
    write(pd.DataFrame(acc), "accuracy.csv")
    write(pd.DataFrame(diffs), "paired.csv")
    a = x[x.old171]
    cols = "source race_date race_id horse_number horse_id name class_name distance track_code venue D_rank market_rank low D_win support history_size head_win_n secwin_n path c_win_day c_last_day c_n_one c_win_front c_win_margin c_l_gap c_ease rapid keep reach_win turn_path turn_total s3 s4 y_change34 gap_reduction y_fight y_gap y_pass3 rank_end paid win".split()
    write(a[cols], "prior.csv")


if __name__ == "__main__":
    main()
