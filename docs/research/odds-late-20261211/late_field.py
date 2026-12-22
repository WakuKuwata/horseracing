"""Replace exploratory race score with a symmetric summary over the entire field."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from home_raw import KEY, check
from late_fit import field
from late_raw import OUT, save


def main():
    check(OUT / "fit.json")
    q = pd.read_parquet(OUT / "panel.parquet")
    a, cols = field(q)
    g = q.groupby("race_id")
    for k in [
        "distance",
        "track_code",
        "venue",
        "straight",
        "hill",
        "wet",
        "field_size",
        "month",
        "fast_count",
    ]:
        assert g[k].nunique().le(1).all()
    a["pace_gap"] = g.pace_gap.mean()
    z = pd.read_parquet(OUT / "pred.parquet").drop(columns="p_cleared")
    p = {}
    for y in range(2021, 2027):
        tr = a[a.available.le(pd.Timestamp(y, 1, 1)) & a.cleared.notna()]
        assert tr.year.max() < y
        test = a[a.evaluate & a.year.eq(y)]
        m = pf.model(tr, cols, tr.cleared, np.ones(len(tr), dtype=bool), 28)
        p.update(zip(test.index, pf.predict(m, test, cols)))
    z["p_cleared"] = z.race_id.map(p)
    assert (
        z.p_cleared.between(0, 1).all()
        and len(p) == 4030
        and not z.duplicated(KEY).any()
    )
    z.to_parquet(OUT / "combined.parquet", index=False)
    save(
        "field",
        [Path(__file__), OUT / "fit.json", OUT / "combined.parquet"],
        race_features=cols,
    )


if __name__ == "__main__":
    main()
