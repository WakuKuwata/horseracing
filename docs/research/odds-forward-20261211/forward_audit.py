"""Independently restore all frozen selections, then compare ablations and subgroups."""

from pathlib import Path

import forward_score as v
import numpy as np
import pandas as pd
from forward_fit import OUT, check, record


def choose(z, b, order="score"):
    sol = z[b].sort_values(
        [order, "d_rank", "horse_number"], ascending=[False, True, True]
    )
    return z.index.isin(sol.drop_duplicates("race_id").index)


def flags(t):
    d = t.unused_forward
    front = t.p_switch.ge(0.20)
    short = d & t.midrank & t.short & t.low.between(3, 20)
    over = d & t.midrank & ~t.short & t.d_ev.between(0.6, 1)
    fav = d & t.top & ~t.short & t.d_ev.between(0.6, 1)
    joint = t.joint.ge(0.035)
    weak = t.other_fast.le(3)
    same = t.prev_surface.eq(t.track_code)
    plus = t.mix.gt(t.d_p)
    high = t.front_edge.ge(0.05)
    rules = dict(
        short47=short & front & joint & weak,
        over47=over & front & plus & same,
        over13=fav & front & high & weak,
        short47_stable=short & front & joint,
        over47_stable=over & front & plus,
        over13_stable=fav & front & t.p_hold.ge(0.12),
    )
    for name, b in rules.items():
        assert (choose(t, b) == t[name]).all(), name
    picks = dict(
        merged=t.combined,
        rank47=t.group47,
        extra=t.combined_stable & ~t.race_id.isin(t.loc[t.combined, "race_id"]),
        stable=t.combined_stable,
    )
    for key, a in {
        "rank47": t.group47,
        "merged": t.combined,
        "stable": t.combined_stable,
    }.items():
        for k, m in dict(
            maiden=t.maiden_race,
            other=~t.maiden_race,
            turf=~t.dirt,
            dirt=t.dirt,
            extend=t.cut.lt(0),
            cut=t.cut.gt(0),
            same=t.cut.eq(0),
            strong=t.p_switch.ge(0.35),
            medium=t.p_switch.lt(0.35),
            best=t.d_rank.le(3),
            middle=t.r45,
            lower=t.d_rank.between(6, 7),
            hold=t.p_hold.ge(0.12),
            lowhold=t.p_hold.lt(0.12),
            card=t.card,
        ).items():
            picks[key + "_" + k] = a & m
        picks[key + "_first"] = t.index.isin(
            t[a].sort_values("race_date").drop_duplicates(["source", "horse_id"]).index
        )
        for n, c in [
            ("d", "d_p"),
            ("model", "mix"),
            ("market", "market"),
            ("next", "p_switch"),
        ]:
            picks[key + "_compare_" + n] = choose(
                t, t.race_id.isin(t.loc[a, "race_id"]) & t.d_rank.le(7), c
            )
    for key, shorter, longer, top in [
        ("main", short & weak, over & same, fav & weak),
        ("wide", short, over, fav),
    ]:
        for k, p in [
            ("both", shorter & joint & front | longer & plus & front),
            ("no_front", (shorter & joint) | (longer & plus)),
            ("no_quality", (shorter | longer) & front),
            ("neither", shorter | longer),
            ("opposite", (shorter | longer) & ~front),
            ("enter", (shorter & joint | longer & plus) & t.pos.ge(0.2)),
        ]:
            picks[key + "_" + k] = choose(t, p)
            picks[key + "_same_" + k] = choose(
                t,
                p
                & t.race_id.isin(
                    t.loc[t.group47 if key == "main" else t.group47_stable, "race_id"]
                ),
            )
    for key, mask in dict(
        old52=t.old52, control=t.old_control, long=t.old_long, older99=t.old99
    ).items():
        for name, b in dict(
            any=mask,
            switch=mask & front,
            high=mask & t.p_switch.ge(0.35),
            both=mask & t.main,
        ).items():
            picks[key + "_" + name] = b
    return picks


def standard(x):
    x = x[x.early.notna()].copy()
    x["strata"] = pd.cut(
        x.d_p, [0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.2, 0.3, 1], include_lowest=True
    )
    groups = dict(
        chance=x.p_switch.ge(0.25),
        hold=x.p_hold.ge(0.12),
        both=x.main,
        previous=x.prev_position.le(7),
        inner=x.draw.lt(0.5),
        extend=x.cut.lt(0),
        space=x.other_fast.le(3),
        experienced=x.past_history_front.gt(0),
    )
    for label, mask in groups.items():
        for task, y, r in [
            ("lead", "converted", x),
            ("win", "win", x),
            ("convert_win", "win", x[x.converted]),
        ]:
            p = (
                r.assign(gate=mask.loc[r.index])
                .groupby(["strata", "maiden_race", "short", "gate"], observed=True)[y]
                .agg(["size", "mean"])
                .unstack()
                .dropna()
            )
            if len(p) and p["size"].shape[1] == 2:
                w = p["size"].min(axis=1)
                yield dict(
                    rule=label,
                    task=task,
                    n=w.sum(),
                    high=np.average(p["mean"][True], weights=w),
                    low=np.average(p["mean"][False], weights=w),
                )


def main():
    for k in ["fits", "selection", "result"]:
        check(OUT / (k + ".json"))
    t = pd.read_parquet(
        OUT / "replay.parquet",
        columns=list(
            dict.fromkeys(
                "source race_date race_id decision venue surface distance class_name horse_id horse_number frame draw prev_day prev_position prev_meters prev_surface cut other_fast d_rank d_p low d_ev pos p_switch p_hold p_back joint mix score short47 over47 over13 group47 combined short47_stable over47_stable over13_stable combined_stable  early final_corner finish win paid refund unused_forward track_code card year short midrank top joint front_edge other_fast r45 maiden_race dirt p_switch p_hold market converted placed enhanced reference pos neutral_switch early pushwin top_loss prev_position past_history_front known_at main old52 old_control old_long old99 group47_stable short13 short13_stable".split()
            )
        ),
    )
    a = flags(t)
    t = pd.concat([t, pd.DataFrame(a, index=t.index).add_prefix("audit_")], axis=1)
    rows, standardized = [], []
    for src, z in t.groupby("source"):
        for period, u in v.em.e.sd.et.periods(z):
            if u.empty or period not in ["early", "later", "all"]:
                continue
            ident = dict(source=src, period=period)
            days = sorted(u.race_date.unique())
            w = v.em.e.sd.ev.weights(len(days))
            if src == "JRDB":
                standardized.extend(
                    dict(**ident, **m) for m in standard(u[u.unused_forward])
                )
            for name in a:
                data = u[u["audit_" + name]]
                assert data.race_id.is_unique
                rows.append(dict(**ident, rule=name, **v.extend(data, days, w)))
    files = [OUT / "result.json", Path(__file__)]
    cols = "source race_date race_id decision venue surface distance class_name horse_id horse_number frame draw prev_day prev_position prev_meters prev_surface cut other_fast d_rank d_p low d_ev pos p_switch p_hold p_back joint mix score short47 over47 over13 group47 combined short47_stable over47_stable over13_stable combined_stable audit_extra early final_corner finish win paid refund".split()
    sel = t[t.combined | t.combined_stable][cols]
    log = pd.read_csv(OUT / "exclusions.csv", dtype={"race_id": str})
    assert not sel.race_id.isin(log[~log.unused_forward].race_id).any()
    assert (t.known_at <= pd.to_datetime(t.race_date)).all()
    for name, b in dict(
        candidates=sel,
        sensitivity=pd.DataFrame(rows),
        standardized=pd.DataFrame(standardized),
    ).items():
        file = OUT / (name + ".csv")
        b.to_csv(file, index=False, encoding="utf-8-sig")
        files.append(file)
    record("audit.json", files)


if __name__ == "__main__":
    main()
