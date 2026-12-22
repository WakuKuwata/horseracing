"""Separate year-forward fits of two late-effort patterns and wins with leaders still placed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from home_raw import KEY, check, s
from run_panel import OUT, PREV, save


def main():
    check(OUT / "panel.json")
    meta = s.eh.read(OUT / "panel.json")
    cols = meta["base"] + meta["extra"]
    tasks = {
        k: (k, cols)
        for k in "burst sustained second_wave route_ok route_win route_top specific passwin behind_win".split()
    }
    for k in ["burst", "sustained", "specific", "passwin"]:
        tasks["base_" + k] = (k, meta["base"])
    assert set(cols).isdisjoint(
        meta["labels"]
        + ["passwin", "behind_win", "fastest", "cleared", "evaluate", "available"]
    )
    if len(sys.argv) > 1:
        q = pd.read_parquet(OUT / "panel.parquet")
        for y in range(int(sys.argv[1]), 2027, 2):
            tr = q.available.le(pd.Timestamp(y, 1, 1))
            assert q.loc[tr, "year"].max() < y
            test = q[q.evaluate & q.year.eq(y)]
            pred = test[KEY].copy()
            rec = dict(year=y, through=q.loc[tr, "race_date"].max(), test=len(test))
            for name, (label, fields) in tasks.items():
                ok = tr & q[label].notna()
                rec[label] = [int(ok.sum()), int(q.loc[ok, label].sum())]
                model = pf.model(
                    q,
                    fields,
                    q[label],
                    ok,
                    30 if label not in ["specific", "route_win"] else 20,
                )
                pred["p_run_" + name] = pf.predict(model, test, fields)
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
    assert np.isfinite(out.filter(regex="^p_run_").to_numpy()).all()
    out.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [Path(__file__), *paths, PREV / "fit.json", OUT / "pred.parquet"],
        folds=[s.eh.read(k)["fold"] for k in paths],
        tasks=list(tasks),
    )


if __name__ == "__main__":
    main()
