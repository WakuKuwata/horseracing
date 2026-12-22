"""Prediction accuracy and after-the-fact attribution. No ticket generation."""

import json
import numpy as np
import pandas as pd
from learn import HERE, OUT, sha
from evaluate import write


def accuracy(t, y, m):
    v = t[[y, m]].dropna()
    p = v[m].clip(1e-7, 1 - 1e-7)
    a = v[y].astype(float)
    n = a.sum()
    b = len(a) - n
    return dict(
        n=len(a),
        hits=n,
        pred=p.sum(),
        brier=((p - a) ** 2).mean(),
        loss=(-a * np.log(p) - (1 - a) * np.log1p(-p)).mean(),
        auc=(p.rank()[a.eq(1)].sum() - n * (n + 1) / 2) / n / b if n * b else np.nan,
    )


def measure(t):
    leader = t[t.s4.eq(1)]
    a = t[t.s4.eq(2)]
    n = len(t)
    pay = t.paid.sum()

    def counts(k):
        return {
            k + "_n": a["y_" + k].count(),
            k + "_yes": a["y_" + k].sum(),
            k + "_wins": a.loc[a["y_" + k].eq(1), "win"].sum(),
        }

    rec = dict(
        n=n,
        hits=t.win.sum(),
        paid=pay,
        roi=pay / n if n else np.nan,
        profit=pay - 100 * n,
        zero1=(pay - t.paid.max()) / n if n else np.nan,
        lead=len(leader),
        w1=leader.win.sum(),
        pay1=leader.paid.sum(),
        second=len(a),
        w2=a.win.sum(),
        pay2=a.paid.sum(),
        peers=a.y_peers.gt(1).sum(),
        otherwin=t.win.sum() - leader.win.sum() - a.win.sum(),
        pred1=t.onlead.sum(),
        pred2=t.second.sum(),
        exp1=t.lead_path.sum(),
        exp2=t.second_path.sum(),
        given1=leader.first_win.sum(),
        given2=a.secwin.sum(),
        D=t.D_win.sum(),
        market=t.support.sum(),
        overall=t.dual_total.sum(),
        quote_paid=(t.low * t.win * 100).sum(),
        both_history=t.both_n.gt(0).sum(),
        both_wins=t.both_success.gt(0).sum(),
    )
    for k in [
        "takeover",
        "defend",
        "sweep2",
        "peer_clear",
        "relax",
        "sit_out",
        "controlled",
        "press2",
        "reserve2",
    ]:
        rec.update(counts(k))
    return rec


def main():
    path = OUT / "audit.parquet"
    assert (
        sha(path) == json.loads((HERE / "result.json").read_text())["hashes"][path.name]
    )
    x = pd.read_parquet(path)
    x["base_path"] = x.second_base * x.base_secwin
    x["prior_front"] = x.escape + x.base_path
    for k, v in [
        ("lead_hit", x.route),
        ("sec_hit", x.second_hit),
        ("two", x.route | x.second_hit),
        ("overall", x.win),
    ]:
        x["y_" + k] = v.astype(float).where(x.s4.notna())
    x["high12"] = x.first_win.ge(0.12) & x.secwin.ge(0.12)
    x["balance"] = np.select(
        [x.high12, x.first_win.ge(0.12), x.secwin.ge(0.12)],
        ["both", "first", "second"],
        default="neither",
    )
    x["record"] = np.select(
        [x.both_success.gt(0), x.both_n.gt(0), x.head_win_n.gt(0), x.secwin_n.gt(0)],
        ["won_both", "ran_both", "first", "second"],
        default="neither",
    )
    metrics = []
    profiles = []
    differences = []
    rank = []
    for src, j in x.groupby("source"):
        u = j[j.free]
        eligible = u[
            u.D_rank.between(4, 7)
            & u.valid
            & u.market_rank.le(5)
            & u.onlead.ge(0.05)
            & u.second.ge(0.10)
        ]
        for scope, a in [
            ("free", u),
            ("4-7", u[u.D_rank.between(4, 7)]),
            ("old88", j[j.P052]),
            ("eligible", eligible),
        ]:
            for target, methods in dict(
                onlead=["head", "onlead"],
                first_win=["head_win", "first_win"],
                second=["second_base", "second"],
                secwin=["base_secwin", "secwin"],
                lead_hit=["escape", "lead_path"],
                sec_hit=["base_path", "second_path"],
                two=["prior_front", "front_paths"],
                overall=["D_win", "support", "overall", "dual_total"],
                **{
                    k: [k]
                    for k in "takeover defend relax controlled press2 sit_out reserve2".split()
                },
            ).items():
                y = "y_" + target
                for m in methods:
                    metrics.append(
                        dict(
                            source=src,
                            scope=scope,
                            target=target,
                            model=m,
                            **accuracy(a, y, m),
                        )
                    )
                if scope == "free" and len(methods) >= 2:
                    for baseline in methods[:-1]:
                        newer = methods[-1]
                        delta = (a[newer] - a[y]) ** 2 - (a[baseline] - a[y]) ** 2
                        day = delta.groupby(a.race_date).agg(["sum", "count"])
                        rng = np.random.default_rng(1211)
                        sim = (
                            rng.multinomial(
                                len(day), np.repeat(1 / len(day), len(day)), size=10000
                            )
                            @ day.to_numpy()
                        )
                        lo, hi = np.quantile(
                            sim[:, 0] / np.maximum(1, sim[:, 1]), [0.025, 0.975]
                        )
                        differences.append(
                            dict(
                                source=src,
                                target=target,
                                baseline=baseline,
                                new=newer,
                                diff=delta.mean(),
                                lo=lo,
                                hi=hi,
                            )
                        )
            profiles.append(
                dict(source=src, scope=scope, group="total", level="all", **measure(a))
            )
            for k in ["balance", "record"]:
                for level, v in a.groupby(k):
                    profiles.append(
                        dict(
                            source=src, scope=scope, group=k, level=level, **measure(v)
                        )
                    )
            b = a[a.s4.eq(2)]
            for k in [
                "takeover",
                "defend",
                "relax",
                "controlled",
                "sit_out",
                "press2",
                "reserve2",
                "secwin",
            ]:
                test = b[b["y_" + k].notna()]
                if len(test) < 6:
                    continue
                for level, v in test.groupby(
                    pd.qcut(
                        test[k].rank(method="first"), 3, labels=["low", "mid", "high"]
                    ),
                    observed=True,
                ):
                    rank.append(
                        dict(
                            source=src,
                            scope=scope,
                            task=k,
                            level=level,
                            n=len(v),
                            expected=v[k].mean(),
                            actual=v["y_" + k].mean(),
                            win=v.win.mean(),
                            old=v.base_secwin.mean(),
                            D=v.D_win.mean(),
                            support=v.support.mean(),
                        )
                    )
        for k in ["Q%03d" % i for i in range(1, 101)] + ["fixed", "annual", "P052"]:
            a = j[j[k]]
            if k == "annual":
                a = a[a.year.ge(2023)]
            for name, t in [
                ("all", a),
                ("early", a[a.year < 2024]),
                ("late", a[a.year >= 2024]),
            ]:
                if len(t):
                    profiles.append(
                        dict(
                            source=src,
                            scope=k,
                            group="period",
                            level=name,
                            **measure(t),
                        )
                    )
    for name, rows in [
        ("accuracy", metrics),
        ("profiles", profiles),
        ("paired", differences),
        ("skills", rank),
    ]:
        write(pd.DataFrame(rows), name + ".csv")


if __name__ == "__main__":
    main()
