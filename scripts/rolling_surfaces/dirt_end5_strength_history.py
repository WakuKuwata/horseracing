"""Secondary check of per-head weights, adding early folds before learning them."""

from unittest.mock import patch
from pathlib import Path
import pandas as pd
import numpy as np
from . import dirt_end5_score as main, dirt_end5_history_score as early
from .dirt_end5_fit import OUT, DAYS, cols, c, K, read, save

DOC = main.DOC.with_name("dirt-end5-strength-history.csv")
DATES = ["2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", *DAYS]


def run():
    path = early.OUT / "predictions.parquet"
    info = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
    assert info["odds_invariant"] and c.file_sha(path) == info["sha"]
    keep = (
        K + main.EVENTS + ["field_size"] + sum(map(cols, main.REFS + [main.PRIOR]), [])
    )
    piece = OUT / "interventions.parquet"
    assert c.file_sha(piece) == read("interventions")["sha"]
    z = pd.concat(
        [pd.read_parquet(p, columns=keep) for p in (path, piece)], ignore_index=True
    )
    assert z.race_date.is_monotonic_increasing and not z.duplicated(K).any()
    with patch.object(main, "DAYS", DATES):
        models = main.weights(z)
        results, limits = main.strength(z, models)
    starts = np.flatnonzero(~z.race_id.duplicated())
    small = z.field_size.lt(8)
    for name, p in results.items():
        np.testing.assert_array_equal(p[small], z.loc[small, cols("v33")])
        np.testing.assert_allclose(
            np.add.reduceat(p, starts, axis=0),
            np.add.reduceat(z[main.EVENTS].to_numpy(float), starts, axis=0),
            atol=1e-10,
            rtol=0,
        )
        assert p.min() > 0 and p.max() < 1 and np.diff(p, axis=1).min() >= 0
        z[cols(name)] = p
    path = OUT / "ten-halves.parquet"
    z.to_parquet(path, index=False)
    save(
        "ten-halves",
        dict(
            sha=c.file_sha(path),
            code=c.file_sha(Path(__file__)),
            models=models,
            limited=limits,
        ),
    )
    prices, _, _ = main.paired.score.prior.tables()
    z[cols("cap")] = z[cols("v33")].to_numpy(float)
    z = main.paired.old.market(z, "v33", prices)
    tags = main.REFS + list(results)
    with (
        patch.object(early, "REFS", main.REFS),
        patch.object(main.paired, "REFS", main.REFS),
    ):
        old = early.compare(z[z.race_date.lt("2024")], tags)
        new = main.paired.compare(
            z[z.race_date.ge("2024")].reset_index(drop=True), tags
        )
    old["scope"] = "2022-23"
    new["scope"] = "2024-26"
    both = pd.concat([old, new], ignore_index=True)
    both.to_csv(DOC, index=False)
    print(
        both.loc[
            both.reference.eq("v33") & both.period.eq("all"),
            [
                "scope",
                "arm",
                "win_nll_delta",
                "top2_brier_delta",
                "place_brier_delta",
                "market_pp_delta",
            ],
        ].to_string(index=False)
    )
    save("ten-halves-scores", dict(sha=c.file_sha(DOC), rows=len(both)))


if __name__ == "__main__":
    run()
