"""Independent diagnostics. Actual race events are never used as selection filters."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import OUT, check, save
from adapt_score import periods, stats
from adapt_select import pick
from rider_score import ci

A = "r67.pressure.mid"
B = "middle.floor3.mid"
C = "middle.experienced.mid"
D = "r67.lift.one"


def masks(x, r):
    a, b = r[A], r[B]
    ids = lambda mark: x.race_id.isin(x.loc[mark, "race_id"])
    valid = ~x.excluded & x.history_ok
    mid = x.consensus_ev.between(1, 1.5, inclusive="left")
    six = valid & x.d_rank.between(6, 7)
    middle = valid & x.d_rank.between(4, 7)
    assert (pick(x, six & x.pressure) & mid).equals(a)
    assert (pick(x, middle & x.r_adj_floor.le(3)) & mid).equals(b)
    assert (pick(x, six & x.pressure) & x.distance.gt(1400)).equals(
        r["r67.pressure.long"]
    )
    rank = lambda k: x[k].groupby(x.race_id).rank(ascending=False, method="min")
    p = rank("base_duel_keep").le(5) & rank("base_duel_win").le(5)
    out = dict(
        A=a,
        B=b,
        C=r[C],
        D=r[D],
        fourfive=r["r45.experienced.mid"],
        primary=r["middle.two.any"],
        old=x.original,
        oldA=x.original | a,
        oldB=x.original | b,
        onlyA=a & ~ids(b),
        onlyB=b & ~ids(a),
        same=a & b,
        overlapA=a & ids(b),
        overlapB=b & ids(a),
        priorityA=a | (b & ~ids(a)),
        priorityB=b | (a & ~ids(b)),
        Aplain=pick(x, six & p, "prior") & mid,
        Bplain=pick(x, middle & rank("plain_floor").le(3), "prior") & mid,
        Anopress=pick(x, six) & mid,
        Bnofloor=pick(x, middle) & mid,
        A_D=pick(x, six, "d_p") & mid,
        B_D=pick(x, middle, "d_p") & mid,
        Aall=pick(x, six & x.pressure),
        Ball=pick(x, middle & x.r_adj_floor.le(3)),
        long=r["r67.pressure.long"],
        turf=r["r67.pressure.turf"],
    )
    for k in [4, 5, 6]:
        out[f"A_r{k}"] = (
            pick(x, six & x.r_new_duel_keep.le(k) & x.r_new_duel_win.le(k)) & mid
        )
    for k in [2, 3, 4]:
        out[f"B_r{k}"] = pick(x, middle & x.r_adj_floor.le(k)) & mid
    for k in ["A", "B"]:
        for lo, hi in [(0.9, 1.5), (1.1, 1.5), (1, 1.4), (1, 1.6), (1.5, 2), (0, 1)]:
            out[f"{k}_{lo}_{hi}"] = out[k + "all"] & x.consensus_ev.between(
                lo, hi, inclusive="left"
            )
        for tag, flag in dict(
            past_duel=x.duel_n.gt(0),
            no_duel=x.duel_n.eq(0),
            past_back=x.back_n.gt(0),
            past_both=x.both_seen,
            seen=x.evidence,
            proved=x.proved,
            uniform=x.score.eq(3),
            both=x.chase & x.pressure,
            rise=x.gain.gt(0),
            other=x.gain.le(0),
            short=x.distance.le(1400),
            long=x.distance.gt(1400),
            turf=x.track_code.eq(1),
            dirt=x.track_code.eq(2),
            rival=x.strict,
            maiden=x.class_name.eq("未勝利"),
            one=x.class_name.eq("1勝"),
            fast=x.tempo.eq(0),
            level=x.tempo.eq(1),
            slowpace=x.tempo.eq(2),
            duelled=x.duelled.eq(1),
            nofight=x.duelled.eq(0),
            fellback=x.late_start.eq(1),
            notback=x.late_start.eq(0),
            **{"rank" + str(i): x.d_rank.eq(i) for i in range(4, 8)},
        ).items():
            out[k + "." + tag] = out[k] & flag
    return out


def compare(x):
    rows = []

    def measure(label, b, ref, after):
        delta = ref - after
        lo, hi = ci(b, delta)
        return dict(
            metric=label,
            n=len(b),
            before=ref.mean(),
            after=after.mean(),
            gain=delta.mean(),
            lo=lo,
            hi=hi,
        )

    for src in ["JRDB", "JRA"]:
        for tag, mask in {
            "all": ~x.excluded,
            "middle": x.target,
            "experienced": x.target & x.evidence,
            "r67": x.target & x.d_rank.ge(6),
        }.items():
            for per, v in periods(x[x.source.eq(src) & mask]):
                if (src == "JRA" and per != "all") or not len(v):
                    continue
                meta = dict(source=src, scope=tag, period=per)
                for k in ["duel_keep", "duel_win", "back_top", "back_win", "won"]:
                    g = v[v[k].notna()]
                    if not len(g):
                        continue
                    row = measure(
                        k, g, (g["base_" + k] - g[k]) ** 2, (g["new_" + k] - g[k]) ** 2
                    )
                    rows.append(
                        dict(
                            **meta, **row, actual=g[k].mean(), pred=g["new_" + k].mean()
                        )
                    )
                if tag == "all":
                    winners = v[v.win]
                    for col, base in [
                        ("adj_mix", "plain_mix"),
                        ("new_won", "base_won"),
                        ("adaptive", "market"),
                        ("adaptive", "d_p"),
                    ]:
                        rows.append(
                            dict(
                                **meta,
                                **measure(
                                    col + "_vs_" + base,
                                    winners,
                                    -np.log(winners[base]),
                                    -np.log(winners[col]),
                                ),
                            )
                        )
                for k in ["adj_mix", "adaptive", "adj_floor"]:
                    rows.append(
                        dict(
                            **meta,
                            **measure(
                                k,
                                v,
                                (v.plain_mix - v.win.astype(float)) ** 2,
                                (v[k] - v.win.astype(float)) ** 2,
                            ),
                        )
                    )
    return pd.DataFrame(rows)


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    r = pd.read_parquet(OUT / "flags.parquet")
    sets = masks(x, r)
    rows = []
    daily = []
    controls = []
    for name, m in sets.items():
        assert x.loc[m, "race_id"].is_unique
        if not name.startswith("old"):
            assert not x.loc[m, "excluded"].any()
        for src in ["JRDB", "JRA"]:
            v = x[m & x.source.eq(src)]
            for per, g in periods(
                v,
                name
                in [
                    "old",
                    "oldA",
                    "oldB",
                    "A",
                    "B",
                    "C",
                    "D",
                    "priorityA",
                    "priorityB",
                    "long",
                ],
            ):
                if src == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(
                        source=src,
                        rule=name,
                        period=per,
                        **stats(
                            g,
                            name
                            in [
                                "old",
                                "oldA",
                                "oldB",
                                "A",
                                "B",
                                "C",
                                "D",
                                "priorityA",
                                "priorityB",
                                "primary",
                                "long",
                            ]
                            and per in ["all", "early", "later"],
                        ),
                    )
                )
            if name in [
                "old",
                "A",
                "B",
                "C",
                "D",
                "priorityA",
                "priorityB",
                "oldA",
                "oldB",
                "primary",
                "long",
            ]:
                for day, g in v.groupby("race_date"):
                    daily.append(
                        dict(
                            name=name,
                            source=src,
                            date=day,
                            n=len(g),
                            hits=g.win.sum(),
                            net=g.paid.sum() - 100 * len(g),
                        )
                    )
            if name not in ["A", "B", "C", "D"]:
                continue
            for per, g in periods(v):
                if not len(g):
                    continue
                field = x[x.race_id.isin(g.race_id)]
                band = field.d_rank.between(6 if name in ["A", "D"] else 4, 7)
                for other, metric in dict(
                    D="d_p",
                    market="market",
                    before="prior",
                    direct="base_won",
                    oldsim="sim",
                ).items():
                    b = (
                        field[pick(field, band, metric)]
                        .set_index("race_id")
                        .loc[g.race_id]
                    )
                    assert np.array_equal(b.decision, g.decision)
                    delta = g.paid - b.paid.to_numpy()
                    lo, hi = ci(g, delta)
                    controls.append(
                        dict(
                            rule=name,
                            period=per,
                            source=src,
                            ref=other,
                            n=len(g),
                            same=(b.horse_id.to_numpy() == g.horse_id).sum(),
                            roi=g.paid.mean(),
                            refroi=b.paid.mean(),
                            gain=delta.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    segments = []
    for src in ["JRDB", "JRA"]:
        v = x[x.source.eq(src) & x.target]
        for per, g in periods(v):
            for key, flag in dict(
                all=g.target,
                history=g.history_ok,
                duel=g.pressure,
                otherduel=~g.pressure,
                chase=g.chase,
                otherchase=~g.chase,
                floor=g.r_adj_floor.le(3),
                otherfloor=g.r_adj_floor.gt(3),
                uniform=g.balanced,
                none=g.score.eq(0),
                two=g.two,
                seen=g.evidence,
                both=g.both_seen,
                had_duel=g.duel_n.gt(0),
                had_back=g.back_n.gt(0),
                had_paces=g.varied,
                low=g.score.le(1),
                nohistory=~g.history_ok,
                proven=g.proved,
                r45=g.d_rank.le(5),
                r67=g.d_rank.ge(6),
            ).items():
                b = g[flag]
                if not len(b):
                    continue
                rec = dict(
                    source=src,
                    period=per,
                    segment=key,
                    n=len(b),
                    hits=b.win.sum(),
                    rate=b.win.mean(),
                    roi=b.paid.mean(),
                    d=b.d_p.mean(),
                    market=b.market.mean(),
                    q=b.adaptive.mean(),
                )
                for k in ["duel_keep", "duel_win", "back_win", "back_top"]:
                    z = b[b[k].notna()]
                    rec[k + "_n"] = len(z)
                    rec[k + "_hits"] = z[k].sum()
                    rec[k] = z[k].mean()
                    rec[k + "_pred"] = z["new_" + k].mean()
                for i, k in enumerate(["fast", "level", "slow"]):
                    z = b[b.tempo.eq(i)]
                    rec[k + "_n"] = len(z)
                    rec[k] = z.win.mean()
                segments.append(rec)
    files = []
    for k, table in dict(
        scores=rows,
        daily=daily,
        controls=controls,
        performance=segments,
        accuracy=compare(x),
    ).items():
        dest = OUT / (k + ".csv")
        pd.DataFrame(table).to_csv(dest, index=False)
        files.append(dest)
    save("diagnosis", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
