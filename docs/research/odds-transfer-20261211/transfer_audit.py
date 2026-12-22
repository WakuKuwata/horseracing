"""Check ledger isolation, historical rule replays and front-runner diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from transfer_fit import OUT, PREV, check, save
from transfer_score import load, stats
from transfer_select import pick


def main():
    files = []

    def write(k, rows):
        out = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        files.append(out)

    for k in ["fit", "choice", "selection", "score", "analysis"]:
        check(OUT / (k + ".json"))
    z, flags = load()
    old = pd.read_csv(PREV / "exclusions.csv", dtype={"race_id": str})
    blocked = set(old[~old.unused].race_id)
    for name, keys in dict(
        flags=["core_fit", "upper", "upper_wide"],
        post_flags=["fast", "shift", "first7", "upper_fair_match"],
    ).items():
        q = pd.read_csv(PREV / (name + ".csv"), dtype={"race_id": str})
        blocked.update(q[q[keys].any(axis=1)].race_id)
    assert z.fresh.eq(~z.race_id.isin(blocked)).all()
    assert z.groupby("race_id").decision.nunique().eq(1).all()
    assert z[z.fresh].groupby("source").race_id.nunique().to_dict() == dict(
        JRDB=18, JRA=1
    )
    assert z.loc[z.fresh & z.isfav, "market_rank"].eq(1).all()
    prob = z.groupby("race_id")[
        ["normal", "duel", "behind", "combined", "plain", "joint_win"]
    ].sum()
    assert np.allclose(prob, 1)
    z["adjusted"] = z.low * (z.d_p + z.change)
    z["benefit"] = z.delta.ge(0.005)
    eligible = ~z.isfav & z.role_runs.gt(0)
    checks = []
    for row in pd.read_csv(OUT / "training.csv").itertuples():
        fam, price, risk, effect, by = row.name.split(".")
        b = dict(
            top=z.d_rank.le(3),
            mid=z.d_rank.between(4, 7),
            seven=z.d_rank.le(7),
            any=z.d_rank.ge(1),
        )[fam]
        p = dict(
            broad=z.low.between(3, 20),
            fair=z.d_ev.between(0.5, 1),
            over=z.d_ev.ge(1) & z.low.le(30),
        )[price]
        r = dict(
            medium=z.risk.ge(0.15), high=z.risk.ge(0.2), spent=z.p_spent.ge(0.025)
        )[risk]
        e = dict(
            min=z.benefit,
            high=z.delta.ge(0.015),
            slow=z.benefit & z.drain.le(0.15),
            challenged=z.benefit & z.f_d_rank.gt(1),
        )[effect]
        ix = pick(z, eligible & b & p & r & e, by)
        if row.name == "seven.broad.spent.min.conditional":
            assert set(ix) == set(z[flags.selected].index)
        a = z.loc[ix]
        dev = stats(a[(~a.fresh) & a.source.eq("JRDB") & a.year.le(2023)])
        assert (dev["n"], dev["hits"], dev["net"]) == (row.n, row.hits, row.net)
        for src in ["JRA", "JRDB"]:
            v = a[a.source.eq(src)]
            for pool, g in dict(
                fresh=v[v.fresh], old_later=v[~v.fresh & v.year.ge(2024)]
            ).items():
                checks.append(
                    dict(
                        rule=row.name,
                        source=src,
                        pool=pool,
                        tickets=" ".join(map(str, sorted(g.index))),
                        **stats(g),
                    )
                )
    write("grid", checks)
    t = pd.DataFrame(checks)
    a = t.query('source=="JRDB" and pool=="fresh"')
    print(
        a[a.roi > 100]
        .sort_values("n", ascending=False)
        .head(5)[["rule", "n", "hits", "roi", "net"]]
    )
    print(
        "positive",
        sum(a.roi > 100),
        "max",
        a.roi.max(),
        "nonempty",
        sum(a.n > 0),
        "unique",
        a[a.n > 0].tickets.nunique(),
    )
    races = z[z.isfav & z.f_state.ge(0)]
    detail = []
    for src, g in races.groupby("source"):
        for per, u in dict(
            all=g, early=g[g.year.le(2023)], later=g[g.year.ge(2024)]
        ).items():
            for name, v in dict(
                front=u[u.f_leading.eq(1)], all=u, nonfront=u[u.f_leading.eq(0)]
            ).items():
                for k, r in dict(
                    all=v,
                    high=v[v.risk.ge(0.15)],
                    low=v[v.risk.lt(0.15)],
                    top=v[v.risk.ge(0.25)],
                ).items():
                    if not len(r):
                        continue
                    y = r.event.astype(int)
                    n = y.sum()
                    auc = (
                        (r.risk.rank()[r.event].sum() - n * (n + 1) / 2)
                        / (n * (len(r) - n))
                        if 0 < n < len(r)
                        else np.nan
                    )
                    detail.append(
                        dict(
                            source=src,
                            period=per,
                            subset=name,
                            band=k,
                            n=len(r),
                            AUC=auc,
                            win=r.win.mean(),
                            market=r.market.mean(),
                            pred=r.risk.mean(),
                            obs=y.mean(),
                            roi=r.paid.mean(),
                        )
                    )
    write("risk", detail)
    # Compare the very same strategy on previously unseen years and nonfresh races.
    policies = []
    for base in ["primary", "selected", "strong", "support", "duel", "pressure", "all"]:
        for target in ["market", "d_p", "conditional"]:
            x = z[flags[base + "_same_" + target]]
            for src, v in x.groupby("source"):
                for scope, a in dict(fresh=v[v.fresh], old=v[~v.fresh], full=v).items():
                    for per, h in dict(
                        all=a, early=a[a.year.le(2023)], later=a[a.year.ge(2024)]
                    ).items():
                        if len(h):
                            policies.append(
                                dict(
                                    source=src,
                                    pool=scope,
                                    period=per,
                                    gate=base,
                                    by=target,
                                    **stats(h, scope == "fresh"),
                                )
                            )
    write("controls", policies)
    save(
        "audit",
        [
            Path(__file__),
            *files,
            OUT / "analysis.json",
            PREV / "exclusions.csv",
            PREV / "flags.csv",
            PREV / "post_flags.csv",
        ],
    )


if __name__ == "__main__":
    main()
