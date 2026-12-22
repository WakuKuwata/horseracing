"""Race-level exclusions, decision-time-only rules and early-only selection."""

from pathlib import Path

import pandas as pd
from forward_fit import OUT, check, f, maiden, record, sc


def read(d, k):
    return pd.read_csv(d / (k + ".csv"), dtype={"race_id": str, "レースID": str})


def universe():
    z, y, _, _ = sc.data()
    past = read(sc.OUT, "tickets")
    exc = read(maiden, "exclusions")
    details = read(maiden, "details")
    reported = read(maiden, "comparison")

    def races(df, fields, key="race_id"):
        return z.race_id.isin(df.loc[df[fields].any(axis=1), key])

    gain = z.free & z.midrank & z.d_ev.between(0.8, 1) & z.gain_win.ge(0.005)
    ex = pd.DataFrame(
        dict(
            earlier=~z.free,
            finish=races(
                past,
                ["mid45", "mid67", "short45", "all.primary.both", "joint.all"],
                "レースID",
            ),
            finish_gain=z.race_id.isin(z.loc[gain, "race_id"]),
            maiden_old=z.race_id.isin(exc.loc[~exc.eligible, "race_id"]),
            maiden_pick=races(
                details,
                [
                    "over45",
                    "over67",
                    "over13",
                    "short45",
                    "short67",
                    "short13",
                    "all_primary",
                    "all_combined",
                ],
            ),
            maiden_extra=races(reported, list(reported.loc[:, "new_all":].columns)),
        )
    )
    z["unused_forward"] = ~ex.any(axis=1)
    ex["unused_forward"] = z.unused_forward
    ex["has_runner"] = z.prev_early.ge(4).groupby(z.race_id).transform("max")
    log = pd.concat(
        [z[["source", "race_date", "race_id", "distance", "class_name"]], ex], axis=1
    ).drop_duplicates()
    assert len(log) == 4066 and log.race_id.is_unique
    assert not set(reported.loc[reported.new_all, "race_id"]) & set(
        z.loc[z.unused_forward, "race_id"]
    )
    assert not set(past.loc[past["joint.all"], "レースID"]) & set(
        z.loc[z.unused_forward, "race_id"]
    )
    old = details[details.old52 | details.old_control | details.old_long][
        ["race_id", "horse_number", "old52", "old_control", "old_long"]
    ]
    key = ["race_id", "horse_number"]
    left = z[key].merge(old, on=key, how="left", validate="1:1")
    for j in ["old52", "old_control", "old_long"]:
        z[j] = left[j].eq(True)
    z["old99"] = (
        z[key]
        .merge(
            reported[reported.new_all][key + ["new_all"]],
            on=key,
            how="left",
            validate="1:1",
        )
        .new_all.eq(True)
    )
    z["year"] = z.race_date.str[:4].astype(int)
    sel = z.prev_valid & z.prev_early.ge(4)
    return z[sel].reset_index(drop=True), y[sel].reset_index(drop=True), log


def data():
    check(OUT / "fits.json")
    z, y, log = universe()
    h = pd.read_parquet(OUT / "forward.parquet")
    h = h.rename(columns={k: "fit_" + k for k in set(z) & set(h) - set(f.key)})
    z = z.merge(h, on=f.key, how="left", validate="1:1")
    assert z.p_switch.notna().all() and z.prev_code.eq(z.prev_race_id).all()
    assert z.prev_position.eq(z.prev_early).all()
    assert z.known_at.le(pd.to_datetime(z.race_date)).all()
    z["joint"] = z.p_switch * z.p_hold
    z["mix"] = z.joint + (1 - z.p_switch) * z.p_back
    z["adv"] = z.p_switch - z.neutral_switch
    z["front_edge"] = z.p_hold - z.p_back
    z["score"] = z.mix * z.low
    z["front_score"] = z.joint * z.low
    z["maiden_race"] = z.class_name.eq("未勝利")
    z["main"] = z.p_switch.ge(0.25) & z.p_hold.ge(0.12)
    z["fresh47"] = z.unused_forward & z.midrank
    assert z.loc[z.unused_forward & z.source.eq("JRDB"), "race_id"].nunique() == 499
    assert z.loc[z.old52 & z.source.eq("JRDB")].shape[0] == 39
    return z, y, log


def choose(z, mask, by="score"):
    return (
        z[mask]
        .sort_values([by, "d_rank", "horse_number"], ascending=[False, True, True])
        .drop_duplicates("race_id")
        .index
    )


def families(z):
    return {
        d + k: z.unused_forward & dist & rank
        for d, dist in {"short": z.short, "over": ~z.short}.items()
        for k, rank in {"47": z.midrank, "13": z.top}.items()
    }


def gates(z):
    return (
        dict(
            enter=z.p_switch.ge(0.25),
            strong=z.p_switch.ge(0.35),
            gain=z.adv.ge(0.05) & z.p_switch.ge(0.15),
            high=z.p_switch.ge(0.20),
            prior=z.p_switch.gt(z.pos) & z.p_switch.ge(0.15),
        ),
        dict(
            hold=z.p_hold.ge(0.12),
            good=z.p_hold.ge(0.20),
            edge=z.front_edge.ge(0.05),
            joint=z.joint.ge(0.035),
            better=z.mix.gt(z.d_p),
        ),
        dict(
            fair=z.d_ev.between(0.6, 1),
            wide=z.d_ev.between(0.6, 1.5),
            value=z.d_ev.gt(1) & z.d_ev.le(2),
            model=z.score.ge(1) & z.low.le(30),
            common=z.low.between(3, 20),
        ),
        dict(
            all=z.low.gt(0),
            inner=z.draw.lt(0.5),
            extend=z.cut.lt(0),
            weak=z.other_fast.le(3),
            recent=z.prev_position.le(7),
            same=z.prev_surface.eq(z.track_code),
        ),
    )


def grid(z):
    tests = {}
    moves, holds, prices, conditions = gates(z)
    for family, m in families(z).items():
        idx = (
            z[m]
            .sort_values(
                ["score", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .index
        )
        ids = z.race_id
        for a, move in moves.items():
            for b, hold in holds.items():
                for c, price in prices.items():
                    u = idx[(move & hold & price).to_numpy()[idx]]
                    for d, condition in conditions.items():
                        i = u[condition.to_numpy()[u]]
                        tests[".".join((family, a, b, c, d))] = (
                            ids.loc[i].drop_duplicates().index
                        )
    return tests


plan = [
    "D4-7, previous recorded position >=4. Primary: switch >=25%, p(win|front)>=12%, quote 3-20. One highest mix times quote, tie D then number.",
    "JRDB through 2023; JRA separate. Grid: per rank x distance family require 20+ and 3+ wins and positive net zeroing maximum. Max stressed net then net, n, enumeration. Secondary select highest volume passing 100% both 2021-22 and 2023 and same criteria, tie stressed net. No later tuning.",
    "All models use prior years. Unseen here means new races relative to past selections, not virgin outcomes.",
]


def main():
    z, y, log = data()
    log.to_csv(OUT / "exclusions.csv", index=False)
    flags = grid(z)
    early = (z.source.eq("JRDB") & z.year.lt(2024)).to_numpy()
    pre = z.year.lt(2023).to_numpy()
    results = {}
    paid = y.paid.to_numpy()
    win = y.win.to_numpy()
    for k, i in flags.items():
        b = i[early[i]]
        ret = paid[b] - 100
        results[k] = dict(
            n=len(b),
            wins=int(win[b].sum()),
            net=int(ret.sum()),
            stress=int(ret.sum() - paid[b].max(initial=0)),
            first=int(ret[pre[b]].sum()),
            second=int(ret[~pre[b]].sum()),
        )
    choices = {}
    for fam in families(z):
        ok = [
            k
            for k, t in results.items()
            if k.startswith(fam + ".")
            and t["n"] >= 20
            and t["wins"] >= 3
            and t["stress"] > 0
        ]
        steady = [k for k in ok if min(results[k]["first"], results[k]["second"]) > 0]
        choices[fam] = max(
            ok,
            key=lambda k: tuple(results[k][m] for m in ["stress", "net", "n"]),
            default=None,
        )
        choices[fam + "_stable"] = max(
            steady,
            key=lambda k: tuple(results[k][m] for m in ["n", "stress"]),
            default=None,
        )
    assert not (OUT / "selection.json").exists()
    record(
        "selection.json",
        [
            Path(__file__),
            OUT / "fits.json",
            OUT / "exclusions.csv",
            sc.OUT / "tickets.csv",
            maiden / "comparison.csv",
            maiden / "details.csv",
            maiden / "exclusions.csv",
            Path(sc.__file__),
        ],
        plan=plan,
        choices=choices,
        results=results,
    )
    print(choices)
    print(
        z[z.unused_forward]
        .groupby(["source", "short", "maiden_race"])
        .race_id.nunique()
    )


if __name__ == "__main__":
    main()
