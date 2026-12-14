"""218: the harness must reproduce the registered place-head predictions for ``BASE`` seeds 1..3."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import fit as F

REGISTERED = F.ROOT / "artifacts/source-exclusive180/training"


def registered(head, year, seed):
    done = json.loads(
        (REGISTERED / f"completed/{head}/year={year}/seed={seed}.json").read_bytes()
    )
    return pd.read_parquet(REGISTERED / done["output"] / "predictions.parquet")


def main(argv=None):
    out = {}
    for path in sorted((F.ART / "fits/BASE").glob("*/year=*/seed=[123].parquet")):
        head, year, seed = path.parts[-3], int(path.parts[-2][5:]), int(path.stem[5:])
        mine, theirs = pd.read_parquet(path), registered(head, year, seed)
        keys = ["race_id", "horse_id", "horse_number"]
        F.require(
            mine[keys]
            .reset_index(drop=True)
            .equals(theirs[keys].reset_index(drop=True)),
            "ROWS_DIFFER",
        )
        out[f"{head}/{year}/{seed}"] = float(
            np.max(np.abs(mine.p_raw.to_numpy() - theirs.p_raw.to_numpy()))
        )
    print(
        json.dumps(
            {
                "compared": len(out),
                "max_abs_diff": max(out.values()) if out else None,
                "detail": out,
            }
        )
    )
    return 0 if out and max(out.values()) == 0.0 else 1


if __name__ == "__main__":
    sys.exit(main())
