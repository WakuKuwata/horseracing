"""Calibrate role, pressure, late cost and win forecasts. Use actual roles only for evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
from position_score import OUT, check, periods, weights, write
from position_select import matrix


def diag(z, days, w):
    r = z[z.role.ge(0)]
    races = z[z.fight.notna()].drop_duplicates("race_id")
    cost = z[z.fade.notna()]
    observed = r[r.fade.notna()]

    def by_role(x, key):
        return matrix(x, key)[np.arange(len(x)), x.role.to_numpy(int)]

    def err(a):
        target = np.eye(5)[r.role.to_numpy(int)]
        return np.square(matrix(r, a) - target).sum(1)

    def contrast(x, key, alt, ref, mean=None, label=None):
        delta = pd.Series(ref - alt, index=x.index)
        low, high = None, None
        if w is not None and x.race_date.nunique() >= 20:
            d = (
                delta.groupby(x.race_date)
                .agg(["sum", "size"])
                .reindex(days, fill_value=0)
            )
            total = w @ d["size"].values
            k = total > 0
            low, high = np.quantile((w @ d["sum"].values)[k] / total[k], [0.025, 0.975])
        return dict(
            task=key,
            n=len(x),
            pred=mean,
            actual=label,
            baseline=np.mean(ref),
            loss=np.mean(alt),
            gain=delta.mean(),
            lo=low,
            hi=high,
        )

    yield contrast(
        r,
        "position",
        err("pos"),
        err("personal"),
        r.likely.eq(r.role).mean(),
        (matrix(r, "personal").argmax(1) == r.role.to_numpy()).mean(),
    )

    def compare(x, k, y, a, b):
        return contrast(x, k, (a - y) ** 2, (b - y) ** 2, a.mean(), y.mean())

    yield compare(races, "fight", races.fight, races.clash, 0.30 + 0 * races.clash)
    yield compare(cost, "drain", cost.fade, cost.drain, 0.20 + 0 * cost.fade)
    yield compare(
        observed, "drain_if", observed.fade, by_role(observed, "drain"), observed.drain
    )
    yield compare(r, "win_if", r.won, by_role(r, "win"), by_role(r, "basic"))
    for k in ["d_p", "market", "direct", "basic_mix"]:
        yield compare(z, "mix_vs_" + k, z.won, z.mix, z[k])


def stat(a):
    b = a[a.role.ge(0)]
    return dict(
        n=len(a),
        races=a.race_id.nunique(),
        wins=int(a.win.sum()),
        places=int(a.placed.sum()),
        roi=a.paid.mean(),
        actual=a.win.mean(),
        d=a.d_p.mean(),
        market=a.market.mean(),
        mix=a.mix.mean(),
        actual_role=b.role.eq(b.likely).mean(),
        best_hit=b.role.eq(b.best).mean(),
        known_hit=b.role.eq(b.supported).mean(),
        drain=a.drain.mean(),
        fade=a.fade.mean(),
        clash=a.clash.mean(),
        fight=a.fight.mean(),
        repeat=a.repeat.mean(),
        tested=a.tested.mean(),
        possible=a.p_best.mean(),
        support=a.breadth.mean(),
        gap=a.adv.mean(),
    )


def diagnostic_rows(a):
    yield dict(axis="total", segment="all", **stat(a))
    for k, x in dict(
        likely=a.likely,
        best=a.best,
        tested_best=a.supported,
        reality=a.role,
        probable_and_best=a.optimal,
        probable_and_known=a.evidence,
        benefit=a.adv.ge(0.002),
        near=a.near_peak.ge(0.45),
        pressure=pd.cut(a.clash, [0, 0.2, 0.3, 0.4, 1], right=False),
        wear=pd.cut(a.drain, [0, 0.10, 0.15, 0.20, 0.30, 1], right=False),
        clashes=pd.cut(a.matched, [-1, 0, 1, 2, 20]),
        competition=pd.cut(a.rival_fast, [-1, 1, 3, 5, 20]),
        history=a.breadth,
        rank=pd.cut(a.d_rank, [0, 3, 5, 7, 20]),
        leader=a.lead_chance.ge(0.3),
        trial=a.fit,
        classes=a.class_name,
    ).items():
        for label, b in a.groupby(x, observed=True):
            yield dict(axis=k, segment=str(label), **stat(b))
    for key, mask in dict(
        early=a.front_like,
        other=~a.front_like,
        front_actual=a.role.isin([0, 1]),
        late_actual=a.role.ge(2),
        lead_actual=a.role.eq(0),
    ).items():
        b = a[mask]
        for k, x in dict(
            busy=b.clash.ge(0.30),
            duel=b.fight,
            other_fast=b.rival_fast.ge(4),
            fatigue=b.reserve,
        ).items():
            for label, u in b.groupby(x, observed=True):
                yield dict(axis=key + "_" + k, segment=str(label), **stat(u))


def main():
    check(OUT / "scored.json")
    t = pd.read_parquet(OUT / "replay.parquet")
    rows = []
    summary = []
    stats = []
    for source, x in t.groupby("source"):
        for period, u in periods(x):
            if period not in ["all", "early", "later"]:
                continue
            days = sorted(u.race_date.unique())
            w = weights(days)
            for pool, b in dict(
                full=u[u.eligible],
                new=u[u.new],
                mid=u[u.new & u.mid],
                maiden=u[u.new & u.maiden],
                start=u[u.class_name.eq("新馬")],
            ).items():
                if b.empty:
                    continue
                tags = dict(source=source, period=period, pool=pool)
                rows.extend(dict(**tags, **rec) for rec in diag(b, days, w))
                if pool != "new" and not (pool == "mid" and period == "all"):
                    continue
                summary.extend(dict(**tags, **rec) for rec in diagnostic_rows(b))
                if source != "JRDB":
                    continue
                # Same D probability bin, surface, distance and maiden status. Use shared support only.
                grp = b.assign(
                    db=pd.cut(
                        b.d_p,
                        [0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.45, 1],
                        include_lowest=True,
                    )
                )
                for name, v in dict(
                    match=b.evidence,
                    top=b.optimal,
                    adv=b.adv.ge(0.002),
                    reserve=b.reserve,
                    fit=b.fit,
                    drain=b.drain.ge(0.3),
                    conflict=b.clash.ge(0.3),
                    role=b.role.eq(b.supported),
                ).items():
                    a = (
                        grp.assign(label=v)
                        .groupby(
                            ["db", "track_code", "short", "maiden", "label"],
                            observed=True,
                        )
                        .agg(
                            n=("won", "size"),
                            wins=("won", "mean"),
                            d=("d_p", "mean"),
                            roi=("paid", "mean"),
                            fade=("fade", "mean"),
                        )
                        .unstack()
                        .dropna()
                    )
                    if len(a) == 0 or a.n.shape[1] != 2:
                        continue
                    weight = a.n.min(axis=1)
                    for val in [False, True]:
                        stats.append(
                            dict(
                                **tags,
                                key=name,
                                yes=val,
                                n=weight.sum(),
                                **{
                                    k: np.average(a[k][val], weights=weight)
                                    for k in ["wins", "d", "roi", "fade"]
                                },
                            )
                        )
    paths = []
    for name, r in dict(profiles=summary, accuracy=rows, adjusted=stats).items():
        path = OUT / (name + ".csv")
        pd.DataFrame(r).to_csv(path, index=False)
        paths.append(path)
    write("assessed.json", [Path(__file__), OUT / "scored.json", *paths])


if __name__ == "__main__":
    main()
