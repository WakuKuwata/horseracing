"""Prior-year only models for home-stretch outcomes and field threats."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from home_raw import BEND, KEY, OUT, check, s, save


def main():
    check(OUT / "panel.json")
    meta = s.eh.read(OUT / "panel.json")
    base = meta["base"]
    groups = meta["groups"]
    full = base + sum(groups.values(), [])
    tasks = {
        k: (k, full)
        for k in [
            "convert",
            "attack",
            "resist",
            "sustain",
            "recovery",
            "reverse_run",
            "chaser",
            "behind",
        ]
    }
    for k in ["attack", "resist", "recovery", "reverse_run"]:
        tasks["base_" + k] = (k, base)
    for k in ["power", "hold", "rally", "env", "opponents"]:
        tasks["no_" + k] = ("convert", [c for c in full if c not in groups[k]])
    assert set(full).isdisjoint(
        meta["labels"]
        + ["convert", "won", "behind", "reach", "s4", "available", "name"]
    )
    if len(sys.argv) > 1:
        q = pd.read_parquet(OUT / "panel.parquet")
        for y in range(int(sys.argv[1]), 2027, 2):
            tr = q.available.le(pd.Timestamp(y, 1, 1))
            assert q.loc[tr, "year"].max() < y
            test = q[q.evaluate & q.year.eq(y)]
            pred = test[KEY].copy()
            rec = dict(year=y, through=q.loc[tr, "race_date"].max(), test=len(pred))
            for name, (label, cols) in tasks.items():
                train = q[tr & q[label].notna()]
                rec[label] = [len(train), int(train[label].sum())]
                model = pf.model(
                    train,
                    cols,
                    train[label],
                    np.ones(len(train), dtype=bool),
                    40 if label in ["convert", "behind"] else 28,
                )
                pred["new_" + name] = pf.predict(model, test, cols)
            path = OUT / f"year{y}.parquet"
            pred.to_parquet(path, index=False)
            save(f"fit{y}", [Path(__file__), OUT / "panel.json", path], fold=rec)
            print(rec, flush=True)
        return
    paths = [OUT / f"fit{y}.json" for y in range(2021, 2027)]
    for k in paths:
        check(k)
    check(BEND / "fit.json")
    out = pd.concat(
        [pd.read_parquet(OUT / f"year{y}.parquet") for y in range(2021, 2027)],
        ignore_index=True,
    )
    assert len(out) == 59600 and not out.duplicated(KEY).any()
    assert np.isfinite(out.filter(regex="^new_").to_numpy()).all()
    out.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [Path(__file__), *paths, BEND / "fit.json", OUT / "pred.parquet"],
        folds=[s.eh.read(k)["fold"] for k in paths],
        tasks=list(tasks),
    )


if __name__ == "__main__":
    main()
