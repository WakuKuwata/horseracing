"""Paired comparisons and diagnostics for the additional feature groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from rider_inputs import OUT, check, save
from rider_score import ci, load, periods, summary


def metric(g, k, actual, before, after, log=False):
    if log:
        loss = -np.log(after)
        ref = -np.log(before)
    else:
        loss = (actual - after) ** 2
        ref = (actual - before) ** 2
    diff = ref - loss
    lo, hi = ci(g, diff)
    return dict(
        metric=k,
        n=len(g),
        base=ref.mean(),
        model=loss.mean(),
        gain=diff.mean(),
        lo=lo,
        hi=hi,
    )


def accuracy(b):
    v = b[b.dtop | b.fav]
    for y, name in [
        ("slow", "cold"),
        ("led", "escape"),
        ("front_real", "front"),
        ("trouble", "trouble"),
    ]:
        h = v[v[y].notna()]
        if not len(h):
            continue
        yield metric(h, y, h[y], h[name + "_base"], h[name + "_full"])
    w = b[b.win]
    for col in "p_base p_no_rider p_no_switch p_no_start p_no_style market d_p".split():
        yield metric(w, "win_vs_" + col, None, w[col], w.p_full, True)
    q = b[b.fav].copy()
    d = b[b.dtop].set_index("race_id")
    for col in ["market", "d_p"]:
        q[col + "_M"] = q[col]
        q[col + "_D"] = q.race_id.map(d[col])
        q[col + "_other"] = 1 - q[col + "_D"] - q[col + "_M"]

    def realized(arm):
        return q[arm + "_D"].where(
            q.result.eq("D"), q[arm + "_M"].where(q.result.eq("M"), q[arm + "_other"])
        )

    for col in ["odds", "base", "market", "d_p"]:
        yield metric(
            q, "decision_vs_" + col, None, realized(col), realized("full"), True
        )


def groups(q):
    return dict(
        all=q.d_rank.gt(0),
        known=q.changed.notna(),
        switch=q.changed.eq(1),
        same=q.changed.eq(0),
        new=q.returning.eq(0) & q.changed.eq(1),
        returning=q.returning.eq(1),
        push_up=q.push_diff.ge(0.03),
        push_down=q.push_diff.le(-0.03),
        push_high=q.push.ge(0.03),
        push_low=q.push.le(-0.03),
        reliable=q.start_delay.lt(10),
        delay=q.start_delay.ge(25),
        slow=q.cold_full.ge(0.3),
        fast=q.cold_full.lt(0.15),
        steady=q.gap_sd.lt(0.25),
        unstable=q.gap_sd.ge(0.4),
        need=q.need,
        flex=q.flexible,
        trap=q.trap,
        can_lead=q.need & ~q.trap,
        lead_unknown=q.dependence.isna(),
        turn=q.early_change.ge(0.03),
        lower=q.early_change.le(-0.03),
        weak=q.risk_change.gt(0.02),
        safe=q.risk_change.lt(-0.02),
        warning=q.trouble_full.ge(0.25),
        lower_risk=q.trouble_full.lt(0.15),
    )


def describe(g):
    return dict(
        n=len(g),
        hits=int(g.win.sum()),
        win=g.win.mean(),
        market=g.market.mean(),
        D=g.d_p.mean(),
        new_prob=g.prob_full.mean(),
        roi=g.paid.mean(),
        first=g.led.mean(),
        front=g.front_real.mean(),
        pred=g.front_full.mean(),
        front_base=g.front_base.mean(),
        trouble=g.trouble.mean(),
        slow=g.slow.mean(),
        observed=g.front_real.count(),
        delay_n=g.slow.count(),
        known=g.trouble.count(),
        retained=int((g.led.eq(0) & g.win).sum()),
        offlead=int(g.led.eq(0).sum()),
    )


def main():
    check(OUT / "scored.json")
    x, m = load()
    rows = []
    profiles = []
    results = []
    pairs = []
    extra = []
    files = []

    def put(name, arr):
        p = OUT / (name + ".csv")
        pd.DataFrame(arr).to_csv(p, index=False)
        files.append(p)

    for src, h in x.groupby("source"):
        for per, q in periods(h):
            if per not in ["all", "later", "early"] or not len(q):
                continue
            meta = dict(source=src, period=per)
            rows.extend(dict(**meta, **r) for r in accuracy(q))
            for tag, y in dict(pair=q[q.fav | q.dtop], D=q[q.dtop], M=q[q.fav]).items():
                for k, b in groups(y).items():
                    v = y[b]
                    if len(v):
                        profiles.append(dict(**meta, side=tag, group=k, **describe(v)))
            for rule in [
                "always",
                "main",
                "direct",
                "increment",
                "incrementextra389",
                "incrementextra310",
                "directextra389",
                "directextra310",
            ]:
                if rule not in m:
                    continue
                v = q[m.loc[q.index, rule]]
                for side, g in dict(
                    D=v[v.dtop],
                    M=v[v.fav],
                    all=v,
                    flip=v[~v.chosen],
                    aligned=v[v.chosen],
                ).items():
                    if not len(g):
                        continue
                    results.append(
                        dict(
                            **meta,
                            rule=rule,
                            side=side,
                            right=int(g.win.sum()),
                            opposite=int((~g.win & g.result.ne("other")).sum()),
                            neither=int(g.result.eq("other").sum()),
                            **summary(
                                g,
                                side == "all"
                                or rule in ["direct", "incrementextra389"],
                            ),
                        )
                    )
                    if side != "all":
                        continue
                    for alt in [
                        "D",
                        "M",
                        "base",
                        "odds",
                        "always",
                        "price",
                        "personal",
                    ]:
                        y = q[m.loc[q.index, alt]].set_index("race_id").loc[g.race_id]
                        assert (g.decision == y.decision.to_numpy()).all()
                        diff = g.paid - y.paid.to_numpy()
                        lo, hi = ci(g, diff)
                        pairs.append(
                            dict(
                                **meta,
                                rule=rule,
                                alt=alt,
                                n=len(g),
                                same=int((g.horse_id == y.horse_id.to_numpy()).sum()),
                                roi=g.paid.mean(),
                                compare=y.paid.mean(),
                                gain=diff.mean(),
                                lo=lo,
                                hi=hi,
                            )
                        )
            for label in ["310", "389"]:
                ref = q[m.loc[q.index, "old" + label]]
                for score in ["always", "main", "direct", "increment"]:
                    if score not in m:
                        continue
                    a = q[m.loc[q.index, score]]
                    same = a[a.race_id.isin(ref.race_id)]
                    add = a[~a.race_id.isin(ref.race_id)]
                    joined = pd.concat([ref, add])
                    for part, t in dict(
                        baseline=ref, additional=add, total=joined, overlap=same
                    ).items():
                        assert t.race_id.is_unique
                        extra.append(
                            dict(
                                **meta,
                                label=label,
                                rule=score,
                                part=part,
                                **summary(t, score in ["direct", "increment"]),
                            )
                        )
    put("diagnosis", rows)
    put("profiles", profiles)
    put("sides", results)
    put("controls", pairs)
    put("addition", extra)
    save("analysis", [Path(__file__), OUT / "scored.json", *files])


if __name__ == "__main__":
    main()
