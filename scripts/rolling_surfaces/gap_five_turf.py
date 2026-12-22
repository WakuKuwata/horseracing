"""Full turf refits. Run one scenario per process with the frozen 2022/23 replay."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import gap_fit_turf as root, gap_fit_turf_correct as post
from . import gap_fit_turf_early as early, gap_fit_turf_early_correct as prior
from .gap_five_inputs import c, OUT, ARMS, K, PRIOR

INPUT = OUT / "workouts.parquet"


def join(rows, pins, fields):
    proof = c.sealed(c.read(INPUT.with_suffix(".json")), "input_sha")
    assert proof["sha"] == c.file_sha(INPUT)
    pins[str(INPUT)] = proof["sha"]
    extra = pd.read_parquet(INPUT, columns=K + fields)
    assert not set(fields).intersection(rows)
    enriched = rows.merge(extra, on=K, validate="1:1", how="left", indicator=True)
    assert enriched.pop("_merge").eq("both").all()
    np.testing.assert_array_equal(enriched[K], rows[K])
    return enriched


@threadpool_limits.wrap(limits=1)
def run(arm, year):
    dest = OUT / arm / year
    dest.mkdir(exist_ok=True, parents=True)
    fields = ARMS[arm]
    extra = {"control": [], "both": fields}
    # The "both" slot in the frozen replay means its single joint candidate.
    # All paths, including intermediate control files, are local to this run.
    with patch.multiple(
        root,
        OUT=dest,
        EXTRA=extra,
        INPUT=INPUT,
        add_features=lambda rows, pins: join(rows, pins, fields),
    ):
        if year == "2023":
            if not (dest / "both.json").exists():
                root.roots(list(extra))
            with patch.multiple(post, OUT=dest, EXTRA=extra, INPUT=INPUT):
                post.main()
        else:
            with patch.multiple(early, OUT=dest, INPUT=INPUT):
                if not (dest / "both.json").exists():
                    early.main()
            with patch.object(prior, "OUT", dest):
                prior.main()
    trained = c.sealed(c.read(dest / "both.json"), "root_sha")
    assert trained["source"][str(INPUT)] == c.file_sha(INPUT)
    assert trained["price_invariant"]
    for fold in trained["folds"].values():
        for model in fold["streams"].values():
            assert model["splits"].keys() == set(fields)
    receipt = c.sealed(c.read(dest / "report.json"), "report_sha")
    path = dest / "predictions.parquet"
    assert receipt["predictions"] == c.file_sha(path) and receipt["odds_invariant"]
    pred = pd.read_parquet(path).sort_values(K).reset_index(drop=True)
    old = PRIOR / ("turf" if year == "2023" else "turf2022")
    base = (
        pd.read_parquet(old / "predictions.parquet")
        .sort_values(K)
        .reset_index(drop=True)
    )
    ctrl = K + root.EVENTS + [f for f in pred if f.startswith("control_")]
    pd.testing.assert_frame_equal(
        pred[ctrl], base[ctrl], check_exact=True, check_dtype=False
    )
    pred = pred.rename(
        columns={
            f: f.replace("both_", arm + "_") for f in pred if f.startswith("both_")
        }
    )
    file = OUT / arm / (year + ".parquet")
    pred.to_parquet(file, index=False)
    c.write(
        file.with_suffix(".json"),
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                year=year,
                report=receipt["report_sha"],
                fields=fields,
                source=c.file_sha(INPUT),
                sha=c.file_sha(file),
                odds_invariant=True,
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=list(ARMS))
    parser.add_argument("year", choices=["2023", "2022"])
    args = parser.parse_args()
    run(args.arm, args.year)
