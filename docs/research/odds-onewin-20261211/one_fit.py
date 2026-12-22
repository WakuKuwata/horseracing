"""Annual within-class prediction and five leave-group-out tests."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from one_history import KEY, OUT, check, s, save


def main():
    check(OUT / "features.json")
    d = s.eh.read(OUT / "features.json")
    x = pd.read_parquet(OUT / "panel.parquet")
    groups = d["groups"]
    features = d["basic"] + sum(groups.values(), [])
    assert len(set(features)) == len(features) and not set(features) & {
        "won",
        "placed",
        "available",
        "year",
        "evaluate",
    }
    specs = {
        "base": d["basic"],
        "full": features,
        **{"no_" + k: [a for a in features if a not in v] for k, v in groups.items()},
    }
    folds = []
    pred = []
    for y in range(2021, 2027):
        tr = x.available.le(pd.Timestamp(y, 1, 1)) & x.won.notna()
        te = x[x.evaluate & x.year.eq(y)]
        assert x.loc[tr, "year"].max() < y
        z = te.drop(columns=["available", "won", "placed", "evaluate"]).copy()
        for key, cols in specs.items():
            model = pf.model(x, cols, x.won, tr, 55)
            u = pd.Series(pf.predict(model, te, cols), index=te.index)
            z[key] = u / u.groupby(z.race_id).transform("sum")
        for key, cols in [("podium", features), ("podium_base", d["basic"])]:
            model = pf.model(x, cols, x.placed, tr, 55)
            z[key] = pf.predict(model, te, cols)
        z["convert"] = z.full / z.podium
        z["delta"] = z.full - z.base
        z["bonus"] = z.podium - z.podium_base
        assert np.allclose(z.groupby("race_id")[list(specs)].sum(), 1)
        stat = dict(
            year=y,
            train=int(tr.sum()),
            through=x.loc[tr, "race_date"].max(),
            test=len(z),
        )
        folds.append(stat)
        print(stat, flush=True)
        pred.append(z)
    v = pd.concat(pred, ignore_index=True)
    assert len(v) == 16269 and not v.duplicated(KEY).any()
    v.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [Path(__file__), OUT / "features.json", OUT / "pred.parquet"],
        folds=folds,
        specs=specs,
    )


if __name__ == "__main__":
    main()
