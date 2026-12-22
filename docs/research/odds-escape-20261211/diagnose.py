"""Descriptive validation, including post-selection stress tests, no new adoption."""

import pandas as pd
import numpy as np
import json
from train import HERE, OUT, sha
from replay import write


def score(y, p):
    y = y.to_numpy(float)
    p = p.to_numpy(float).clip(1e-7, 1 - 1e-7)
    a = y.sum()
    b = len(y) - a
    return dict(
        n=len(y),
        observed=a,
        expected=p.sum(),
        brier=np.mean((p - y) ** 2),
        loss=-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)),
        auc=(pd.Series(p).rank()[y == 1].sum() - a * (a + 1) / 2) / (a * b)
        if a * b
        else np.nan,
    )


def ticket(t):
    n = len(t)
    pays = t.paid.sum()
    return dict(
        n=n,
        wins=t.win.sum(),
        lead=t.y_head.sum(),
        leadwins=t.route.sum(),
        leadpay=t.paid[t.route].sum(),
        paid=pays,
        profit=pays - 100 * n,
        roi=pays / n if n else np.nan,
        zero1=(pays - t.paid.max()) / n if n else np.nan,
        expected=t.overall.sum(),
        market=t.support.sum(),
        D=t.D_win.sum(),
        projected_lead=t["head"].sum(),
        projected_escape=t.escape.sum(),
        expected_if_led=t.head_win[t.y_head == 1].sum(),
    )


def main():
    assert (
        sha(OUT / "audit.parquet")
        == json.loads((HERE / "result.json").read_text())["hashes"]["audit.parquet"]
    )
    x = pd.read_parquet(OUT / "audit.parquet")
    x["y_escape"] = x.route.astype(float).where(x.y_head.notna())
    x["y_win"] = x.win.astype(float).where(x.y_head.notna())
    scores = []
    profiles = []
    detail = []
    checks = []
    for src, j in x.groupby("source"):
        u = j[j.free]
        r = u.D_rank
        a = u[u.P052]
        for scope, f in [
            ("all", j[j["head"].notna()]),
            ("existing", j[j.existing & j["head"].notna()]),
            ("free", u),
            ("4-7", u[r.between(4, 7)]),
            ("P052", a),
            ("7popular", u[r.eq(7) & u.valid & u.market_rank.le(5)]),
        ]:
            for target, models in dict(
                head=["lead", "head"],
                head_win="lead_win head_win no_early no_reserve no_pressure".split(),
                escape=["old_joint", "escape"],
                win=["D_win", "support", "total", "overall"],
                **{
                    k: [k]
                    for k in [
                        "cheap",
                        "quiet",
                        "relaunch",
                        "leader_burst",
                        "front_resist",
                    ]
                },
            ).items():
                for m in models:
                    temp = f[["y_" + target, m]].dropna()
                    if len(temp):
                        scores.append(
                            dict(
                                source=src,
                                scope=scope,
                                target=target,
                                model=m,
                                **score(temp["y_" + target], temp[m]),
                            )
                        )
            leaders = f[f.s4.eq(1)]
            for k in [
                "quiet",
                "relaunch",
                "leader_burst",
                "front_resist",
                "cheap",
                "head_win",
                "head",
            ]:
                b = leaders[leaders[k].notna()]
                if k == "front_resist":
                    samples = [("all_leaders", b), ("tested", b[b.y_tested.eq(1)])]
                else:
                    samples = [("all_leaders", b)]
                for sample, t in samples:
                    if len(t) < 3:
                        continue
                    grp = pd.qcut(
                        t[k].rank(method="first"), 3, labels=["low", "mid", "high"]
                    )
                    for level, v in t.groupby(grp, observed=True):
                        profiles.append(
                            dict(
                                source=src,
                                scope=scope,
                                skill=k,
                                sample=sample,
                                level=level,
                                n=len(v),
                                estimate=v[k].mean(),
                                realized=v["y_" + k].mean(),
                                winrate=v.win.mean(),
                                expected=v.head_win.mean(),
                                old=v.lead_win.mean(),
                                support=v.support.mean(),
                                D=v.D_win.mean(),
                            )
                        )
            for k in [
                "y_quiet",
                "y_relaunch",
                "y_tested",
                "y_leader_burst",
                "y_resisted",
                "y_fought",
            ]:
                for level, v in leaders.groupby(k):
                    profiles.append(
                        dict(
                            source=src,
                            scope=scope,
                            skill=k,
                            sample="post",
                            level=str(level),
                            n=len(v),
                            winrate=v.win.mean(),
                            expected=v.head_win.mean(),
                            old=v.lead_win.mean(),
                            support=v.support.mean(),
                            D=v.D_win.mean(),
                        )
                    )
        for period, source in [
            ("all", u),
            ("early", u[u.year < 2024]),
            ("late", u[u.year >= 2024]),
        ]:
            if not len(source):
                continue
            p = source[source.P052]
            for k, mask in dict(
                P052=source.P052,
                common=source.P052 & source.P051,
                old_only=source.P051 & ~source.P052,
                new_only=source.P052 & ~source.P051,
            ).items():
                detail.append(
                    dict(source=src, period=period, split=k, **ticket(source[mask]))
                )
            for k, g in dict(
                corner=p.s4.clip(upper=4),
                track=p.track_code,
                short=p.distance.le(1400),
                popular=p.market_rank,
                year=p.year,
                history=p.history_size.gt(0),
                head_win20=p.head_win.ge(0.2),
            ).items():
                for level, t in p.groupby(g):
                    detail.append(
                        dict(
                            source=src,
                            period=period,
                            split=k + "_" + str(level),
                            **ticket(t),
                        )
                    )
            common = source[source.valid & source.market_rank.le(5)]
            for rank in [4, 5, 6, 7, 8]:
                pool = common[common.D_rank == rank]
                for threshold in [0, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3]:
                    t = pool[pool["head"] >= threshold]
                    assert t.race_id.is_unique
                    if rank == 7 and threshold == 0.15:
                        assert t.index.equals(p.index)
                    checks.append(
                        dict(
                            source=src,
                            period=period,
                            rank=rank,
                            threshold=threshold,
                            **ticket(t),
                        )
                    )
            b = common[common["head"].ge(0.15) & common.head_win.ge(0.20)]
            for name, mask in [
                ("all", b.D_rank.notna()),
                ("4-7", b.D_rank.between(4, 7)),
                ("4", b.D_rank.eq(4)),
                ("7", b.D_rank.eq(7)),
            ]:
                for threshold in [0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
                    t = (
                        b[mask & b.front_resist.ge(threshold)]
                        .sort_values(
                            ["escape", "horse_number"], ascending=[False, True]
                        )
                        .drop_duplicates("race_id")
                    )
                    checks.append(
                        dict(
                            source=src,
                            period=period,
                            rank="resist_" + name,
                            threshold=threshold,
                            **ticket(t),
                        )
                    )
        # Same-date paired uncertainty for changes to the two old component models.
        for task, old, new in [
            ("head", "lead", "head"),
            ("head_win", "lead_win", "head_win"),
            ("escape", "old_joint", "escape"),
        ]:
            t = u.dropna(subset=["y_" + task])
            diff = (t[new] - t["y_" + task]) ** 2 - (t[old] - t["y_" + task]) ** 2
            days = diff.groupby(t.race_date).agg(["sum", "size"])
            rng = np.random.default_rng(1211)
            runs = (
                rng.multinomial(
                    len(days), np.repeat(1 / len(days), len(days)), size=10000
                )
                @ days.to_numpy()
            )
            lo, hi = np.quantile(runs[:, 0] / runs[:, 1], [0.025, 0.975])
            scores.append(
                dict(
                    source=src,
                    scope="free",
                    target=task,
                    model="delta",
                    n=len(t),
                    brier=diff.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    for rows, path in [
        (scores, "accuracy"),
        (profiles, "abilities"),
        (detail, "decomposition"),
        (checks, "sensitivity"),
    ]:
        write(pd.DataFrame(rows), path + ".csv")
    write(
        x.loc[
            x.P052,
            "race_date race_id horse_id horse_number name source decision distance D_rank D_win market_rank support low A_ev D_ev mean_ev lead head head_win escape overall quiet relaunch front_resist P051 s3 s4 rank_end win paid route y_quiet y_relaunch y_tested y_resisted".split(),
        ],
        "P052.csv",
    )


if __name__ == "__main__":
    main()
