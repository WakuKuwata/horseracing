"""Prior-year models for lane demand, contention, fatigue and winner allocation."""

from pathlib import Path

import numpy as np
import pandas as pd
import position_fit as pf
from position_panel import OUT as PREV
from position_panel import check, cuts, f, s

OUT = PREV.with_name("odds-racesim-20261211-v1")
KEY = f.key
SEED = 62121


def store(name, files, **data):
    s.eh.write(
        OUT / (name + ".json"),
        dict(**data, hashes={str(p): s.eh.sha(p) for p in files}),
    )


def role_of(order, n):
    a, b = cuts(n)
    return (order > 1).astype(int) + (order > 3) + (order > a) + (order > b)


def panel():
    x = (
        pd.read_parquet(PREV / "panel.parquet")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert (x.known.isna() | x.known.le(pd.to_datetime(x.race_date))).all()
    g = x.race_id
    x["day"] = pd.to_datetime(x.race_date)
    n = x.field_size
    assert n.eq(g.groupby(g).transform("size")).all()
    x["complete"] = x.early.notna().groupby(g).transform("all")
    # Simultaneous occupants of a reported rank receive fractional credit at evaluation.
    starts = x.early.groupby(g).rank(method="min")
    ends = x.early.groupby(g).rank(method="max")
    a, b = cuts(n)
    for i, (l, h) in enumerate(zip([0, 1, 3, a, b], [1, 3, a, b, n], strict=True)):
        x["actual" + str(i)] = (
            (np.minimum(ends, h) - np.maximum(starts - 1, l)).clip(lower=0)
            / (ends - starts + 1)
        ).where(x.complete)
    x["midrank"] = (starts + ends) / 2
    x["slot"] = (
        (x.early + np.random.default_rng(SEED).random(len(x)) * 0.01)
        .groupby(g)
        .rank(method="first")
    )
    x["area"] = role_of(x.slot, n)
    x["duel"] = (x.gap.le(0.2) & x.fight.eq(1)).astype(int)
    x["mode"] = x.fight.fillna(0).astype(int) + x.duel
    x["k"] = x.duel.groupby(g).transform("sum")
    x["early_known"] = x.gap.notna().groupby(g).transform("all")
    x["habit"] = (x.count0 + x.count1) / x.role_runs.replace(0, np.nan)
    x["pace"] = x.form_first3f_frac_mean3.fillna(x.recent_pos)
    x["late"] = x.fade.fillna(0).astype(int)
    x["isfront"] = x.slot.le(3)
    for k in ["pace", "habit", "draw", "relative_idm_rank"]:
        x["front_" + k] = x[k].where(x.isfront).groupby(g).transform("mean")
    return x


def main():
    OUT.mkdir(exist_ok=True)
    for k in ["inputs", "fits", "scored", "verified"]:
        check(PREV / (k + ".json"))
    x = panel()
    own = pf.base + ["habit", "pace", "count0", "count1", "count2", "count3", "count4"]
    cond = (
        own
        + pf.pressure
        + pf.fatigue
        + ["assumed", "mode"]
        + [k + "_here" for k in pf.history]
        + ["rate_here", "top_here"]
    )
    duel = own + pf.pressure + ["assumed"]
    context = (
        f.course
        + "fast_count last_count near_pairs strong_front avg_speed dispersion best_speed top_gap evidence closers".split()
    )
    leader = ["front_" + k for k in ["pace", "habit", "draw", "relative_idm_rank"]]
    # Each scenario is evaluated without any of the current observed labels.
    x = pf.situate(x, x.area.to_numpy())
    races = x.drop_duplicates("race_id").copy()
    folds = []
    frames = []
    for year in range(2021, 2027):
        cut = pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7)
        before = x.day.le(cut)
        tr = before & x.complete
        valid = tr & x.early_known
        rt = races.day.le(cut) & races.complete & races.early_known
        test = x[x.year.eq(year) & x.evaluate].copy()
        sizes = (
            races[rt & races.fight.eq(1)]
            .groupby(["field_size", "k"])
            .size()
            .unstack(fill_value=0)
        )
        dist = {
            str(int(n)): dict(
                zip(map(str, map(int, sizes.columns)), map(int, row), strict=True)
            )
            for n, row in sizes.iterrows()
        }
        info = dict(
            year=year,
            last=x.loc[before, "race_date"].max(),
            train=int(tr.sum()),
            valid=int(valid.sum()),
            races=int(rt.sum()),
            test=len(test),
            size=dist,
        )
        assert x.loc[before, "year"].max() < year
        print(year, info["last"], len(test), flush=True)
        folds.append(info)
        fit = pf.model
        pred = pf.predict
        bid = fit(x, own, x.area, tr, 40, True)
        contest = fit(races, context + leader, races.fight, rt, 40)
        # Contest participation depends on the occupied slot, not just a horse's past speed.
        member = fit(x, duel, x.duel, valid & x.fight.eq(1), 40)
        fatigue = fit(x, cond, x.fade, valid & x.fade.notna(), 50)
        winner = fit(
            x, cond + ["late"], x.won, valid & x.fade.notna() & x.won.notna(), 55
        )
        result = {}
        probs = pred(bid, test, own)
        probs[test.field_size.eq(5).to_numpy(), 3] = 0
        probs /= probs.sum(1, keepdims=True)
        for i in range(5):
            result["want" + str(i)] = probs[:, i]
            q = pf.situate(test, i)
            result["member" + str(i)] = pred(member, q, duel)
            for mode in range(3):
                q["mode"] = mode
                k = str(mode * 5 + i)
                result["fade" + k] = pred(fatigue, q, cond)
                for u in range(2):
                    q["late"] = u
                    result["win" + str(u) + "_" + k] = pred(winner, q, cond + ["late"])
        pre = test[
            KEY
            + [
                "pace",
                "habit",
                "recent_pos",
                "relative_idm_rank",
                "draw",
                "rival_fast",
                "matched",
                "trip_change",
                "role_runs",
                "field_size",
                "distance",
                "track_code",
                "year",
            ]
        ].copy()
        frames.append(pd.concat([pre, pd.DataFrame(result, index=pre.index)], axis=1))
        # Precompute contest probabilities for each feasible trio of front runners in each field.
        import itertools

        blocks = []
        for n, q in test.groupby("field_size"):
            n = int(n)
            indices = np.array(list(itertools.combinations(range(n), 3)))
            rows = q.iloc[::n].copy()
            flat = rows[context].to_numpy(float).repeat(len(indices), axis=0)
            values = (
                q[["pace", "habit", "draw", "relative_idm_rank"]]
                .to_numpy(float)
                .reshape(-1, n, 4)[:, indices]
            )
            num = np.isfinite(values).sum(2)
            avg = (np.nansum(values, axis=2) / np.where(num == 0, np.nan, num)).reshape(
                -1, 4
            )
            contest_p = contest.predict(
                np.c_[flat, avg].astype(np.float32), num_threads=1
            ).reshape(len(rows), -1)
            blocks.append(
                pd.DataFrame(dict(race_id=rows.race_id, contest=list(contest_p)))
            )
        pd.concat(blocks).to_parquet(OUT / f"contest_{year}.parquet", index=False)
    z = pd.concat(frames)
    assert len(z) == 60205 and not z.duplicated(KEY).any()
    z.to_parquet(OUT / "bids.parquet", index=False)
    store(
        "fit",
        [
            Path(__file__),
            PREV / "panel.parquet",
            PREV / "replay.parquet",
            OUT / "bids.parquet",
            *sorted(OUT.glob("contest*.parquet")),
        ],
        folds=folds,
        own=own,
        condition=cond,
        contest=context + leader,
    )


if __name__ == "__main__":
    main()
