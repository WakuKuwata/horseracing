"""Ablations and calibration checks after the fixed replay."""

from pathlib import Path

import evaluate_finish as e
import numpy as np
import pandas as pd

s, sc, OUT = e.s, e.sc, e.OUT


def main():
    for k in ("manifest", "fits", "selection"):
        obj = s.eh.read(OUT / (k + ".json"))
        assert all(s.eh.sha(Path(f)) == h for f, h in obj.get("hashes", obj).items())
    z, y, past, refs = sc.data()
    flags = sc.grid(z)
    plan = s.eh.read(OUT / "selection.json")
    arms = e.policies(z, plan, flags)
    assert all(
        z.loc[ix, "free"].all() and z.loc[ix, "race_id"].is_unique
        for ix in flags.values()
    )
    old = pd.read_csv(sc.r.OUT / "additions.csv", dtype={"レースID": str})
    assert (
        not z.loc[z.free, "race_id"]
        .isin(
            old.loc[old[["rank67", "fair", "short", "subject"]].any(axis=1), "レースID"]
        )
        .any()
    )
    z = z.copy()
    q = z.free & z.r45 & z.d_ev.between(0.8, 1)
    base = q & z.short
    gain = (z.direct - z.simple) >= 0.005
    pick = e.one(z, base & gain)
    assert pick.equals(arms["short45.own"])
    assert (pick & z.vulnerable).equals(arms["short45"])
    hist = pd.read_parquet(sc.t.f.OUT / "labels.parquet")
    hist["day"] = pd.to_datetime(hist.race_date)
    hist["avail"] = pd.concat(
        [hist.day + pd.Timedelta(days=7), hist.day.map(sc.t.availability())], axis=1
    ).max(axis=1)
    # Independently recalculate the selected horses' preceding starts.
    sample = z[pick | arms["joint.all"]][
        [
            "horse_id",
            "race_date",
            "history_runs",
            "history_wins",
            "press_wins",
            "rally_wins",
        ]
    ].copy()
    prior = hist[hist.horse_id.isin(sample.horse_id)].groupby("horse_id")
    for row in sample.itertuples():
        a = prior.get_group(row.horse_id)
        a = a[a.avail.le(pd.Timestamp(row.race_date))].sort_values("day").tail(10)
        won = a.finish.eq(1)
        assert (
            len(a),
            won.sum(),
            (won & a.final_corner.le(3)).sum(),
            (won & a.final_corner.gt(3)).sum(),
        ) == (row.history_runs, row.history_wins, row.press_wins, row.rally_wins)
    masks = {
        "short97": pick,
        "short55": pick & z.vulnerable,
        "complement": pick & ~z.vulnerable,
        "over_same": e.one(z, q & ~z.short & gain),
        "over_both": e.one(z, q & ~z.short & gain & z.vulnerable),
        "short67_same": e.one(
            z, z.free & z.short & z.d_rank.between(6, 7) & z.d_ev.between(0.8, 1) & gain
        ),
        "over67_same": e.one(
            z,
            z.free & ~z.short & z.d_rank.between(6, 7) & z.d_ev.between(0.8, 1) & gain,
        ),
        "price_only": arms["short45.price"],
        "no_gain": e.one(z, base & ~gain),
        "without_filter": e.one(z, base),
        "over_selected": arms["joint.over"],
        "original38": z.target,
        "previous157": z.old157,
    }
    for name, field in [
        ("turf", ~z.dirt),
        ("dirt", z.dirt),
        ("four", z.d_rank.eq(4)),
        ("five", z.d_rank.eq(5)),
        ("lower", z.d_gap.gt(0)),
        ("market_support", z.d_gap.le(0)),
        ("press", z.push_ratio.ge(0.5)),
        ("rally", z.push_ratio.lt(0.5)),
        ("won_before", z.history_wins.gt(0)),
        ("no_wins", z.history_wins.eq(0)),
        ("lift1", z.gain_win.ge(0.01)),
        ("positive", z.positive),
    ]:
        masks[name] = pick & field
    for threshold in (0.0025, 0.0075, 0.01):
        masks["lift" + str(threshold)] = e.one(z, base & z.gain_win.ge(threshold))
    masks["d_sort"] = z.index.isin(
        z[base & gain].sort_values("d_rank").drop_duplicates("race_id").index
    )
    masks["low_sort"] = z.index.isin(
        z[base & gain]
        .sort_values(["low", "horse_number"])
        .drop_duplicates("race_id")
        .index
    )
    for name in ("mid45", "mid67", "short45"):
        masks[name + "_sameD"] = z.race_id.isin(
            z.loc[arms[name], "race_id"]
        ) & z.d_rank.eq(1)
    t = pd.concat([z, y], axis=1)
    observed = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    t["placed"] = observed.placed
    t["press_win"] = t.win & observed.final_corner.le(3)
    t["rally_win"] = t.win & observed.final_corner.gt(3)
    t["missed"] = (t.win & t.top).groupby(t.race_id).transform("sum").eq(0)
    t["year"] = t.race_date.str[:4].astype(int)
    t["mid_won"] = (t.win & t.midrank).groupby(t.race_id).transform("max")
    t["missbin"] = np.floor(t.miss_d_p * 20).astype(int)
    rows, calibration = [], []
    for source, panel in t.groupby("source"):
        for period, u in e.sd.et.periods(panel):
            if period == "forward" or u.empty:
                continue
            core = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = e.sd.ev.weights(len(days)) if core else None
            for k, b in masks.items():
                a = u.loc[u.index.intersection(t.index[b])]
                v = e.sd.et.sc.metrics(a, days, w)
                v.update(e.profile(a))
                rows.append(dict(source=source, period=period, rule=k, **v))
            if not core:
                continue
            for label, a in [
                ("over", u[u.free & ~u.short]),
                ("short", u[u.free & u.short]),
                ("all", u[u.free]),
            ]:
                race = a.drop_duplicates("race_id")
                for strat, vals in dict(
                    primary=race.vulnerable,
                    larger_gap=race.miss_delta.ge(0.13),
                    drop=race.opp_drop.le(-0.01),
                    weak=race.weak_count.ge(2),
                    repeated=race.repeat_count.ge(1),
                ).items():
                    grp = (
                        race.assign(indicator=vals)
                        .groupby(["missbin", "indicator"])
                        .agg(
                            n=("win", "size"),
                            miss=("missed", "mean"),
                            candidate=("mid_won", "mean"),
                            expected=("miss_d_p", "mean"),
                        )
                        .unstack()
                        .dropna()
                    )
                    if not len(grp):
                        continue
                    weight = grp["n"].min(axis=1)
                    for i in [False, True]:
                        raw = race[vals.eq(i)]
                        calibration.append(
                            dict(
                                source=source,
                                period=period,
                                pool=label,
                                signal=strat,
                                on=i,
                                n=len(raw),
                                wins=raw.mid_won.sum(),
                                miss=raw.missed.mean(),
                                rawD=raw.miss_d_p.mean(),
                                rawAux=raw.miss_aux.mean(),
                                common=int(weight.sum()),
                                **{
                                    "std_" + k: np.average(grp[k][i], weights=weight)
                                    for k in ("miss", "candidate", "expected")
                                },
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(
        OUT / "standardized.csv", index=False, encoding="utf-8-sig"
    )
    a = pd.read_csv(OUT / "tickets.csv", dtype={"レースID": str})
    assert len(a) == int((t.midrank & t.free).sum())
    a["短距離97"] = pick.loc[t.midrank & t.free].to_numpy()
    a["短距離追加42"] = masks["complement"].loc[t.midrank & t.free].to_numpy()
    assert (
        a["馬番"].to_numpy() == t.loc[t.midrank & t.free, "horse_number"].to_numpy()
    ).all()
    assert (
        a["レースID"].to_numpy() == t.loc[t.midrank & t.free, "race_id"].to_numpy()
    ).all()
    a[a["joint.all"] | a["短距離97"]].to_csv(
        OUT / "candidates.csv", index=False, encoding="utf-8-sig"
    )
    s.eh.write(
        OUT / "checked.json",
        {
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                OUT / "manifest.json",
                OUT / "checks.csv",
                OUT / "standardized.csv",
                OUT / "candidates.csv",
            ]
        },
    )


if __name__ == "__main__":
    main()
