"""Annual maiden-only win models, with group ablations on identical fields."""

from pathlib import Path

import pandas as pd
from margins import OUT, check, f, save, sc

groups = {
    "rivals": "before_top before_mean before_best winner_idm better_lost next_runs next_win next_place next_rate",
    "margin": "gap gap_km gap_second norm_position best_gap typical_gap",
    "growth": "idm_step idm_speed gap_step gap_speed kick_step order_step gap_trend spacing",
    "loss": "was_front high_pressure alone_fade collapsed duel early_drop late_drop last_rank speed_diff fewer_fast shorter",
    "relief": "today_top today_mean today_best weaken weaken_best weaken_mean relative_step",
}
groups = {k: v.split() for k, v in groups.items()}
base = sc.t.BASE + ["idm", "previous_finish_order"]


def field(df):
    m = df.idm
    g = df.race_id
    rank = m.groupby(g).rank(method="first", ascending=False)
    full = m.groupby(g).count().eq(g.groupby(g).size())
    total = m.where(rank.le(4), 0).groupby(g).transform("sum")
    fourth = m.where(rank.eq(4)).groupby(g).transform("max")
    ok = g.map(full) & fourth.notna()
    return pd.DataFrame(
        {
            "top": ((total - m.where(rank.le(3), fourth)) / 3).where(ok),
            "mean": (
                (m.groupby(g).transform("sum") - m)
                / (g.groupby(g).transform("size") - 1)
            ).where(ok),
            "best": m.where(rank.eq(1))
            .groupby(g)
            .transform("max")
            .where(rank.ne(1), m.where(rank.eq(2)).groupby(g).transform("max"))
            .where(ok),
        }
    )


def features():
    check(OUT / "inputs.json")
    df = f.data()
    src = pd.concat(
        [
            pd.read_parquet(k, columns=f.key + ["idm", "previous_finish_order"])
            for k in f.s.p.FILES
        ]
    )
    df = df.merge(src, on=f.key, validate="1:1")
    df["idm"] = df.idm.astype(float)
    df["previous_finish_order"] = df.previous_finish_order.astype(float)
    raw = pd.read_parquet(f.OUT / "labels.parquet").merge(
        pd.read_parquet(OUT / "margins.parquet"),
        on=["race_date", "horse_id"],
        how="left",
        validate="1:1",
    )
    raw = (
        raw.merge(
            df[f.key + ["idm", "fast_count"]], on=f.key, how="left", validate="1:1"
        )
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    raw["day"] = pd.to_datetime(raw.race_date)
    raw["avail"] = pd.concat(
        [raw.day + pd.Timedelta(days=7), raw.day.map(sc.t.availability())], axis=1
    ).max(axis=1)
    raw["idx"] = raw.index
    raw["gap"] = raw.seconds_back.clip(0, 8)
    raw["gap_km"] = raw.gap * 1000 / raw.meters
    h = raw.groupby("horse_id")
    g = raw.race_id
    raw["next_day"] = h.avail.shift(-1)
    raw["next_finish"] = h.finish.shift(-1)
    raw["gap_second"] = raw.gap - raw.gap.where(raw.finish.eq(2)).groupby(g).transform(
        "min"
    )
    raw["norm_position"] = raw.finish.where(raw.finish.gt(0)) / g.groupby(g).transform(
        "size"
    )
    raw["last_rank"] = raw["last"].groupby(g).rank(pct=True)
    raw["winner_idm"] = raw.idm.where(raw.finish.eq(1)).groupby(g).transform("max")
    raw["better_lost"] = (
        (raw.idm.gt(raw.winner_idm))
        .astype(float)
        .where(raw.winner_idm.notna() & raw.idm.notna())
    )
    raw = raw.join(field(raw).add_prefix("before_"))
    front = raw.early.between(1, 3)
    top = raw.finish.between(1, 3)
    others = (front & top).groupby(g).transform("sum") - (front & top).astype(int)
    lost = front & raw.finish.gt(1)
    raw["was_front"] = front.astype(float).where(raw.early.notna())
    raw["collapsed"] = (lost & others.eq(0)).astype(float)
    raw["alone_fade"] = (lost & ~top & others.gt(0)).astype(float)
    raw["early_drop"] = (raw.final_corner - raw.early).where(front)
    raw["late_drop"] = (raw.finish - raw.final_corner).where(front)
    raw["speed_diff"] = (raw["first"] - raw["first"].groupby(g).transform("min")) / 10
    raw["duel"] = (
        lost
        & raw.speed_diff.le(0.2)
        & raw.speed_diff.le(0.2).groupby(g).transform("sum").ge(3)
    ).astype(float)
    ref = sc.r.q.tr.race_bins(df)[["race_id", "refsec"]].set_index("race_id").refsec
    raw["high_pressure"] = (
        raw["first"].groupby(g).transform("min") / 10 - g.map(ref)
    ).where(front)
    a = df[df.joken_code.eq("A3")].copy().reset_index(drop=True)
    a = a.join(field(a).add_prefix("today_"))
    a["target_date"] = pd.to_datetime(a.race_date)
    a["expected"] = a.target_date - pd.to_timedelta(a.previous_days_ago, unit="D")
    # Anchor on the previous start named by the existing dated forecast.
    j = a[["expected", "horse_id", "target_date", "previous_finish_order"]].merge(
        raw[["horse_id", "day", "avail", "idx", "finish"]],
        left_on=["horse_id", "expected"],
        right_on=["horse_id", "day"],
        how="left",
        validate="m:1",
    )
    valid = (
        j.avail.le(j.target_date)
        & j.previous_finish_order.eq(j.finish)
        & j.finish.gt(0)
    )
    i = j.idx.where(valid, -1).astype(int).to_numpy()

    def get(k, lag=0):
        p = i - lag
        hit = (
            (p >= 0)
            & (raw.horse_id.to_numpy()[p] == a.horse_id.to_numpy())
            & (raw.avail.to_numpy()[p] <= a.target_date.to_numpy())
        )
        return raw[k].iloc[p].reset_index(drop=True).where(hit)

    a["prev_id"] = get("race_id")
    a["past_day"] = get("day")
    a["known"] = get("avail")
    assert a.known.dropna().le(a.target_date).loc[valid].all()
    for k in "before_top before_mean before_best winner_idm better_lost gap gap_km gap_second norm_position was_front high_pressure alone_fade collapsed duel early_drop late_drop last_rank speed_diff".split():
        a[k] = get(k)
    a["prev_idm"] = get("idm")
    a["prev_finish"] = get("finish")
    a["weaken"] = a.before_top - a.today_top
    a["weaken_best"] = a.before_best - a.today_best
    a["weaken_mean"] = a.before_mean - a.today_mean
    a["relative_step"] = a.idm - a.today_top - (a.prev_idm - a.before_top)
    a["fewer_fast"] = get("fast_count") - a.fast_count
    a["shorter"] = get("meters") - a.distance
    a["idm_step"] = a.idm - a.prev_idm
    a["idm_speed"] = a.idm_step * 30 / a.previous_days_ago.clip(lower=14)
    a["spacing"] = (a.past_day - get("day", 1)).dt.days
    a["gap_step"] = get("gap_km", 1) - a.gap_km
    a["gap_speed"] = a.gap_step * 30 / a.spacing.clip(lower=14)
    a["order_step"] = get("norm_position", 1) - a.norm_position
    a["kick_step"] = get("last_rank", 1) - a.last_rank
    a["gap_trend"] = (get("gap_km", 2) - a.gap_km) / 2
    gaps = pd.concat([get("gap_km", idx) for idx in range(3)], axis=1)
    a["best_gap"] = gaps.min(axis=1)
    a["typical_gap"] = gaps.mean(axis=1)
    # Only the first subsequent run of each rival, if results were already available.
    run = (
        a.loc[valid, ["horse_id", "prev_id", "target_date"]]
        .reset_index()
        .merge(
            raw[["race_id", "horse_id", "next_day", "next_finish"]],
            left_on="prev_id",
            right_on="race_id",
            suffixes=("", "_other"),
        )
    )
    run = run[run.horse_id.ne(run.horse_id_other) & run.next_day.le(run.target_date)]
    run["next_win"] = run.next_finish.eq(1)
    run["next_place"] = run.next_finish.between(1, 3)
    res = run.groupby("index").agg(
        next_runs=("next_day", "size"),
        next_win=("next_win", "sum"),
        next_place=("next_place", "sum"),
        latest=("next_day", "max"),
    )
    a = a.join(res)
    for c in ["next_win", "next_place", "next_runs"]:
        a[c] = a[c].fillna(0).where(valid)
    a["next_rate"] = (a.next_win + 0.4) / (a.next_runs + 5)
    assert (a.latest.isna() | a.latest.le(a.target_date)).all()
    return a


def main():
    a = features()
    full = base + sum(groups.values(), [])
    tasks = {
        "reference": base,
        "enhanced": full,
        **{"no_" + k: [x for x in full if x not in v] for k, v in groups.items()},
    }
    folds = []
    for year in range(2021, 2027):
        end = pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7)
        tr = a.year.ge(2018) & a.target_date.le(end) & a.meters.notna()
        te = a.year.eq(year)
        folds.append(
            dict(
                year=year,
                last=a.loc[tr, "race_date"].max(),
                train=int(tr.sum()),
                test=int(te.sum()),
            )
        )
        print(folds[-1], flush=True)
        for name, cols in tasks.items():
            a.loc[te, name] = f.fit(
                a[cols],
                a.finish.eq(1).astype(float).values,
                tr.to_numpy(),
                te.to_numpy(),
                True,
                rounds=70,
                cat=["route", "venue"],
            )
    for k in tasks:
        a[k] = a[k] / a[k].groupby(a.race_id).transform("sum")
    te = a.year.ge(2021)
    names = (
        f.key
        + ["prev_id", "past_day", "known", "latest", "prev_idm", "prev_finish", "idm"]
        + sum(groups.values(), [])
        + list(tasks)
    )
    assert a.loc[te, list(tasks)].notna().all().all()
    a.loc[te, names].to_parquet(OUT / "forecast.parquet", index=False)
    save(
        "learn.json",
        [
            Path(__file__),
            OUT / "inputs.json",
            OUT / "forecast.parquet",
            Path(f.__file__),
            Path(sc.r.q.tr.__file__),
        ],
        tasks=tasks,
        folds=folds,
    )


if __name__ == "__main__":
    main()
