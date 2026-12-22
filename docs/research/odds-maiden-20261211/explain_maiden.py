"""Post-hoc only. Keep earlier selections and prior race controls identifiable."""

from pathlib import Path

import pandas as pd
from evaluate_maiden import OUT, big, check, e, save
from select_maiden import grid, one


def probes(t):
    b = t.unused_now & t.midrank
    over = b & ~t.short
    short = t.short & b
    a = t.shorter.gt(0)
    r = t.supported
    w = t.easier
    flags = {}

    def pick(k, m, sort="value_new"):
        flags[k] = t.index.isin(one(t, m, sort))

    for key, m in dict(
        easy=w,
        rivals=r,
        cut=a,
        either=w | r,
        both=w & r,
        cut_rival=a & r,
        cut_easy=a & w,
        fresh=r & t.previous_days_ago.ge(35),
        cut_either=a & (r | w),
        cut_both=a & w & r,
        cut_neither=a & ~(r | w),
        cut_r_only=a & r & ~w,
        cut_e_only=a & w & ~r,
    ).items():
        for dist, u in dict(over=over, short=short).items():
            for sort in ["value_new", "enhanced", "d_p"]:
                pick(dist + "." + key + "." + sort, m & u, sort)
    name = "over.cut_either.value_new"
    core = flags[name]
    allr = ~t.short & t.midrank & a & (w | r)
    turf = t.prev_track_code.eq(1)
    low = t.d_ev.lt(0.8)
    for k, m in dict(full=t.d_rank.gt(0), past=~t.unused_now, new=t.unused_now).items():
        pick(k + "_all", m & allr)
        for l, x in dict(turf=turf, low=low, turf_low=turf & low).items():
            flags[k + "_" + l] = flags[k + "_all"] & x
            pick(k + "_pre_" + l, m & allr & x)
    for k, m in dict(
        low=low,
        turf=turf,
        high=~low,
        dirt=~turf,
        switch=turf & t.dirt,
        stay=turf & ~t.dirt,
        low_switch=low & turf & t.dirt,
        low_stay=low & turf & ~t.dirt,
        short200=t.shorter.eq(200),
        r45=t.r45,
        r67=~t.r45,
        either=t.enhanced.gt(t.reference),
        same_frozen=t.over_combined,
        other=~t.over_combined,
        after_primary=~t.race_id.isin(
            t.loc[t.over_combined | t.over_primary | t.over67 | t.over13, "race_id"]
        ),
        no_class_price=~t.race_id.isin(t.loc[t.old_long_base, "race_id"]),
    ).items():
        flags["core_" + k] = core & m
    for delta in [0, 1, 3, 4]:
        pick("delta" + str(delta), over & a & (r | t.weaken.ge(delta)))
    for name in ["new_all", "new_turf_low", "new_pre_turf_low"]:
        flags[name + "_first"] = t.index.isin(
            t[flags[name]].sort_values("race_date").drop_duplicates("horse_id").index
        )
    for k, m in dict(
        before=t.was_front.eq(0),
        cut=a,
        support=r,
        weak=w,
        growth=t.faster,
        narrow=t.close,
        idm=t.improve,
    ).items():
        pick("oldcut_" + k, short & t.r45 & t.d_ev.between(0.8, 1) & m)
    checks = grid(t)
    for name in [
        "over45.lower.beatD.easier",
        "over67.model.beatD.idm",
        "over13.model.positive.idm",
        "short45.lower.gain.any",
        "short13.value.positive.any",
    ]:
        flags[name] = t.index.isin(checks[name])
    for k, v in flags.items():
        assert t.loc[v, "race_id"].is_unique
        if not k.startswith(("past_", "full_")):
            assert t.loc[v, "unused_now"].all()
    return pd.DataFrame(flags, index=t.index)


def profile(t):
    for label, x in dict(
        old52=t.old52,
        wins=t.old52 & t.win,
        defeats=t.old52 & ~t.win,
        others=t.old_control,
        long=t.old_long,
        original_long_others=t.long_control,
        allpast=t.old_excluded,
        new99=t.new_all,
        other47=t.unused_now & t.midrank & ~t.short,
    ).items():
        u = t[x]
        if u.empty:
            continue
        attrs = dict(
            all=u.win.notna(),
            close=u.close,
            gap_large=u.gap.gt(0.6),
            improving=u.improve,
            slower=u.gap_step.lt(0.2),
            faster=u.faster,
            no_growth=u.idm_step.lt(3),
            easier=u.easier,
            harder=u.weaken.lt(0),
            no_relief=u.weaken.lt(2),
            next=u.supported,
            no_next=u.next_runs.gt(0) & ~u.supported,
            unseen=u.next_runs.eq(0),
            shorter=u.shorter.gt(0),
            not_cut=u.shorter.le(0),
            front=u.was_front.eq(1),
            notfront=u.was_front.eq(0),
            front_near=u.was_front.eq(1) & u.close,
            front_far=u.was_front.eq(1) & ~u.close,
            collapse=u.collapsed.eq(1),
            alone=u.alone_fade.eq(1),
            duel=u.duel.eq(1),
            pace=u.high_pressure.lt(-0.4),
            resolved=u.relief_front,
            early=u.early.le(3),
            late=u.final_corner.le(3),
            took=u.was_front.eq(0) & u.early.le(3),
            held=u.was_front.eq(1) & u.early.le(3),
            never=u.was_front.eq(0) & u.early.gt(3),
            rise=u.up.ge(0.005),
            fall=u.up.lt(0.005),
            rest=u.previous_days_ago.ge(35),
            fav=u.low.le(10),
            near3=u.d3gap.le(0.03),
            press=u.pos.ge(0.25),
            prior_good=u.prev_finish.le(3),
            prior_bad=u.prev_finish.ge(4),
            switch=u.prev_track_code.eq(1) & u.dirt,
            stayed=u.prev_track_code.eq(1) & ~u.dirt,
        )
        cols = "d_p market d_ev low d3gap pos enhanced reference up idm idm_step idm_speed gap gap_second gap_step gap_speed kick_step prev_finish before_top today_top weaken relative_step next_runs next_win previous_days_ago gain_win".split()
        for k, m in attrs.items():
            a = u[m]
            if not len(a):
                continue
            yield dict(
                group=label,
                part=k,
                n=len(a),
                wins=int(a.win.sum()),
                roi=a.paid.mean(),
                places=int(a.placed.sum()),
                push=int(a.pushwin.sum()),
                early=int(a.early.le(3).sum()),
                last3=int(a.final_corner.le(3).sum()),
                top_miss=a.top_loss.mean(),
                **a[cols].mean().to_dict(),
                **{"count_" + i: int(a[i].count()) for i in cols},
            )


def main():
    check(OUT / "evaluated.json")
    t = pd.read_parquet(OUT / "replay.parquet")
    flags = probes(t)
    t = pd.concat([t, flags], axis=1)
    scores, rows = [], []
    for src, a in t.groupby("source"):
        for period, u in e.sd.et.periods(a):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            core = period in ("all", "early", "later")
            w = e.sd.ev.weights(len(days)) if core else None
            if core:
                rows.extend(dict(source=src, period=period, **r) for r in profile(u))
            for k in flags:
                scores.append(
                    dict(source=src, period=period, rule=k, **big(u[u[k]], days, w))
                )
    cols = "source race_date race_id decision venue surface distance horse_number horse_id d_rank market_rank low d_ev d_p enhanced reference up value_new prev_id past_day prev_track_code prev_distance prev_early prev_final_corner prev_finish gap gap_step idm_step idm_speed before_top today_top weaken next_runs next_win next_place shorter supported easier early final_corner finish paid win placed unused_now old52 old_control old_long over_combined over_primary".split()
    special = [
        "new_all",
        "new_turf_low",
        "new_pre_turf_low",
        "core_after_primary",
        "over.cut_rival.value_new",
        "over.cut_easy.value_new",
        "over45.lower.beatD.easier",
        "over67.model.beatD.idm",
        "over13.model.positive.idm",
        "short45.lower.gain.any",
        "short13.value.positive.any",
    ]
    detail = t.loc[
        t[special + ["old52", "old_control", "old_long"]].any(axis=1), cols + special
    ]

    def out(k, x):
        file = OUT / (k + ".csv")
        x.to_csv(file, index=False, encoding="utf-8-sig")
        return file

    daily = (
        t[t.new_all]
        .groupby(["source", "race_date"])
        .paid.agg(["size", "sum"])
        .reset_index()
    )
    daily["net"] = daily["sum"] - 100 * daily["size"]
    old = t[t.old52].sort_values(["source", "race_date", "race_id"])
    check52 = old[old.source.eq("JRDB")]
    assert (
        len(check52) == 52
        and check52.win.sum() == 16
        and check52.horse_id.nunique() == 50
    )
    assert not t.loc[t.new_all, "race_id"].isin(t.loc[~t.unused_now, "race_id"]).any()
    files = [
        out("posthoc", pd.DataFrame(scores)),
        out("profile", pd.DataFrame(rows)),
        out("comparison", detail),
        out("new_daily", daily),
        out("previous52", check52[cols]),
    ]
    save("report.json", [Path(__file__), OUT / "evaluated.json", *files])


if __name__ == "__main__":
    main()
