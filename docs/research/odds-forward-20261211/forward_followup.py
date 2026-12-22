"""Post hoc follow-up. No change to earlier selections."""

from pathlib import Path

import forward_score as v
import pandas as pd
from forward_fit import OUT, check, record


def main():
    check(OUT / "audit.json")
    cols = "source race_date race_id decision venue surface class_name distance horse_id horse_number frame draw low d_ev d_rank d_p market prev_position prev_meters prev_surface track_code other_fast score p_switch p_hold p_back neutral_switch adv joint mix early final_corner finish win paid refund unused_forward year midrank short front_edge converted placed enhanced reference pos pushwin top_loss group47 combined main maiden_race combined_stable".split()
    t = pd.read_parquet(OUT / "replay.parquet", columns=cols)

    def pick(b):
        return t.index.isin(v.c.choose(t, b))

    z = t.unused_forward & t.midrank
    same = t.track_code.eq(t.prev_surface)
    short = z & t.short & t.p_switch.ge(0.15) & t.adv.ge(0.05) & t.low.between(3, 20)
    long = z & ~t.short & t.p_switch.ge(0.2) & t.d_ev.between(0.6, 1)
    good = t.joint.ge(0.035)
    b = {
        "s37": pick(short & same & good),
        "s43": pick(short & good),
        "s48": pick(short & same & t.front_edge.ge(0.05)),
        "l47": pick(long & same & good),
        "l52": pick(long & good),
    }
    b["joint84"] = b["s37"] | b["l47"]
    b["joint95"] = b["s43"] | b["l52"]
    b["medium"] = t.group47 & t.p_switch.lt(0.35)
    b["strong"] = t.group47 & t.p_switch.ge(0.35)
    b["medium_other"] = b["medium"] & ~t.maiden_race
    b["old_rules"] = t.group47
    for name in ["joint84", "joint95", "medium"]:
        a = b[name]
        for k, m in dict(
            other=~t.maiden_race,
            maiden=t.maiden_race,
            turf=t.surface.eq("芝"),
            dirt=t.surface.eq("ダート"),
            r45=t.d_rank.le(5),
            r67=t.d_rank.ge(6),
            extra=~t.race_id.isin(t.loc[t.combined, "race_id"]),
            both=~t.race_id.isin(t.loc[t.combined | t.combined_stable, "race_id"]),
        ).items():
            b[name + "_" + k] = a & m
        b[name + "_first"] = t.index.isin(
            t[a].sort_values("race_date").drop_duplicates(["source", "horse_id"]).index
        )
        for k, var in dict(
            next="p_switch", D="d_p", market="market", h="p_hold"
        ).items():
            b[name + "_same_" + k] = t.index.isin(
                v.c.choose(t, t.race_id.isin(t.loc[a, "race_id"]) & t.midrank, var)
            )
    assert all(
        t.loc[a, "unused_forward"].all() and t.loc[a, "race_id"].is_unique
        for a in b.values()
    )
    j = t.source.eq("JRDB")
    assert (
        t.loc[j & b["s37"] & t.win].index == t.loc[j & b["s43"] & t.win].index
    ).all()
    assert (
        t.loc[j & b["s37"] & t.win].index == t.loc[j & b["s48"] & t.win].index
    ).all()
    t = pd.concat([t, pd.DataFrame(b, index=t.index)], axis=1)
    rows = []
    for src, p in t.groupby("source"):
        for period, u in v.em.e.sd.et.periods(p):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            w = (
                v.em.e.sd.ev.weights(len(days))
                if period in ("all", "early", "later")
                else None
            )
            for k in b:
                rows.append(
                    dict(
                        source=src, period=period, rule=k, **v.extend(u[u[k]], days, w)
                    )
                )
    paths = []
    for name, a in dict(
        posthoc=pd.DataFrame(rows),
        post_tickets=t[t.joint95 | t.s48 | t.group47],
        post_days=t[t.joint84]
        .groupby(["source", "race_date"])
        .paid.agg(["size", "sum"])
        .reset_index(),
    ).items():
        path = OUT / (name + ".csv")
        a.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    record("delivery.json", [Path(__file__), OUT / "audit.json", *paths])


if __name__ == "__main__":
    main()
