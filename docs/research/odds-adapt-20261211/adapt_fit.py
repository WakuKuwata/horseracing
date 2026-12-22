"""Annual conditional outcome models; no target-day realized scenario enters inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import BASE, KEY, OUT, check, date, f, pf, s, save

SCENES = ["fast", "level", "slowpace"]
TASKS = ["duel_keep", "duel_win", "back_top", "back_win", "won"]


def situate(q, k):
    z = q.copy()
    z["assumed"] = k
    for name in ["n", "wr", "top", "gain", "end"]:
        mat = q[[a + "_" + name for a in SCENES]].to_numpy()
        z["within_" + name] = mat[np.arange(len(q)), k]
    return z


def main():
    check(OUT / "history.json")
    q = pd.read_parquet(OUT / "panel.parquet")
    history = s.eh.read(OUT / "history.json")["history"]
    basic = BASE + ["expected_pos"]
    full = basic + history
    assert set(full).isdisjoint(
        {
            "won",
            "placed",
            "slow",
            "gap",
            "early",
            "clock_delta",
            "seconds",
            "tempo",
            "fight",
            "final_corner",
            "pct",
            "duel_keep",
            "duel_win",
            "late_start",
            "back_win",
            "back_top",
            "back_joint",
            "duelled",
            "duel_joint",
        }
    )
    racecols = list(dict.fromkeys(f.course + f.race_features))
    races = q.drop_duplicates("race_id").copy()
    races["available"] = races.race_id.map(q.groupby("race_id").available.max())
    cols = full + [
        "assumed",
        "within_n",
        "within_wr",
        "within_top",
        "within_gain",
        "within_end",
    ]
    fitted = situate(q, q.tempo.to_numpy())
    frames = []
    folds = []
    for year in range(2021, 2027):
        train = q.available.le(date(year))
        test = q.year.eq(year) & q.evaluate
        assert q.loc[train, "year"].max() < year
        te = q.loc[test].copy()
        fold = dict(
            year=year,
            n=int(train.sum()),
            through=q.loc[train, "race_date"].max(),
            test=len(te),
        )
        pr = te[KEY + ["expected_pos", "last_known"] + history].copy()

        def norm(val):
            u = pd.Series(val, index=te.index)
            return u / u.groupby(te.race_id).transform("sum")

        for k in TASKS:
            tr = train & q[k].notna()
            fold[k] = [int(tr.sum()), int(q.loc[tr, k].sum())]
            for name, fs in [("base", basic), ("new", full)]:
                model = pf.model(q, fs, q[k], tr, 36 if k != "won" else 51)
                u = pf.predict(model, te, fs)
                pr[name + "_" + k] = norm(u) if k == "won" else u
        print(year, "conditional", fold, flush=True)
        rm = races.available.le(date(year))
        rt = races.year.eq(year) & races.evaluate
        for i, k in enumerate(SCENES):
            model = pf.model(races, racecols, races.tempo.eq(i), rm, 28)
            y = pd.Series(
                pf.predict(model, races[rt], racecols), index=races.loc[rt, "race_id"]
            )
            pr["pr_" + k] = te.race_id.map(y)
        names = ["pr_" + k for k in SCENES]
        pr[names] = pr[names].div(pr[names].sum(axis=1), axis=0)
        for name, fs in [("plain", basic + ["assumed"]), ("adj", cols)]:
            model = pf.model(fitted, fs, q.won, train & q.won.notna(), 52)
            for i, k in enumerate(SCENES):
                pr[name + "_" + k] = norm(pf.predict(model, situate(te, i), fs))
            pr[name + "_mix"] = sum(pr[name + "_" + k] * pr["pr_" + k] for k in SCENES)
            pr[name + "_floor"] = pr[[name + "_" + k for k in SCENES]].min(axis=1)
        pr["floor_ratio"] = pr.adj_floor / pr.adj_mix
        pr["tempo_gain"] = pr.adj_mix - pr.plain_mix
        pr["history_gain"] = pr.new_won - pr.base_won
        pr["adaptive"] = np.sqrt(pr.adj_mix * pr.new_won)
        pr["adaptive"] = norm(pr.adaptive)
        assert np.allclose(
            pr.groupby("race_id")[
                ["adaptive", "adj_mix", "new_won", "plain_mix"]
            ].sum(),
            1,
        )
        folds.append(fold)
        frames.append(pr)
        print("finished", year, flush=True)
    x = pd.concat(frames, ignore_index=True)
    assert len(x) == 60205 and not x.duplicated(KEY).any()
    x.to_parquet(OUT / "predictions.parquet", index=False)
    save(
        "fit",
        [Path(__file__), OUT / "history.json", OUT / "predictions.parquet"],
        folds=folds,
        base=basic,
        full=full,
        pace=racecols,
        scenarios=cols,
    )


if __name__ == "__main__":
    main()
