"""Yearly predictions using earlier seasons only. Separate race and horse outcomes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from home_raw import KEY, check, s
from late_raw import OUT, PREV, save


def field(q):
    # One row per race, using distributions of prior front exposure and weakness.
    k = "distance track_code venue straight hill wet field_size month pace_gap fast_count".split()
    g = q.groupby("race_id")
    a = g[k + ["year", "evaluate"]].first()
    a["available"] = g.available.max()
    a["cleared"] = g.cleared.max()
    for f in "reach_avg late_fail_front_avg late_stall_avg late_back_fast_avg late_fastest_avg late_passwin_avg late_back_top_avg late_deficit_avg".split():
        for stat in ("mean", "max", "std"):
            col = f + "_" + stat
            a[col] = g[f].agg(stat)
            k.append(col)
    for name, m in dict(
        forward=q.reach_avg.ge(0.5),
        weak=q.reach_avg.ge(0.5) & q.late_fail_front_avg.ge(0.5),
        deep=q.late_fastest_avg.gt(0),
    ).items():
        a[name] = m.groupby(q.race_id).sum()
        k.append(name)
    return a, k


def main():
    check(OUT / "panel.json")
    meta = s.eh.read(OUT / "panel.json")
    full = meta["base"] + meta["extra"]
    tasks = {
        k: (k, full)
        for k in "fastest back_fast fail_front stall sweepwin normalwin passwin behind_win near_prob mid_prob far_prob near_win mid_win far_win".split()
    }
    for k in ["fastest", "fail_front", "behind_win"]:
        tasks["base_" + k] = (k, meta["base"])
    assert set(full).isdisjoint(
        meta["labels"] + ["available", "behind", "reach", "won", "known"]
    )
    if len(sys.argv) > 1:
        q = pd.read_parquet(OUT / "panel.parquet")
        a, rc = field(q)
        for y in range(int(sys.argv[1]), 2027, 2):
            tr = q.available.le(pd.Timestamp(y, 1, 1))
            assert q.loc[tr, "year"].max() < y
            test = q[q.evaluate & q.year.eq(y)]
            pred = test[KEY].copy()
            rec = dict(year=y, through=q.loc[tr, "race_date"].max(), test=len(pred))
            train = a[a.available.le(pd.Timestamp(y, 1, 1)) & a.cleared.notna()]
            assert train.year.max() < y
            rf = pf.model(train, rc, train.cleared, np.ones(len(train), dtype=bool), 28)
            pred["p_cleared"] = pf.predict(rf, a.loc[test.race_id], rc)
            rec["cleared"] = [len(train), int(train.cleared.sum())]
            for name, (label, cols) in tasks.items():
                ok = tr & q[label].notna()
                rec[label] = [int(ok.sum()), int(q.loc[ok, label].sum())]
                model = pf.model(
                    q,
                    cols,
                    q[label],
                    ok,
                    40 if label in ["passwin", "behind_win"] else 28,
                )
                pred["p_late_" + name] = pf.predict(model, test, cols)
            path = OUT / f"year{y}.parquet"
            pred.to_parquet(path, index=False)
            save(f"fit{y}", [Path(__file__), OUT / "panel.json", path], fold=rec)
            print(rec, flush=True)
        return
    paths = [OUT / f"fit{y}.json" for y in range(2021, 2027)]
    for k in paths:
        check(k)
    check(PREV / "fit.json")
    out = pd.concat(
        [pd.read_parquet(OUT / f"year{y}.parquet") for y in range(2021, 2027)],
        ignore_index=True,
    )
    assert len(out) == 59600 and not out.duplicated(KEY).any()
    assert np.isfinite(out.filter(regex="^p_").to_numpy()).all()
    out.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [Path(__file__), *paths, PREV / "fit.json", OUT / "pred.parquet"],
        folds=[s.eh.read(k)["fold"] for k in paths],
        tasks=list(tasks),
    )


if __name__ == "__main__":
    main()
