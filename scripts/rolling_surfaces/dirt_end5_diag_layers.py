"""Intersect the diagnostic groups with dated single-layer resets, no fitting."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_end5_diag as base

OUT = base.OUT.parent
c = base.c


def run():
    z, source = base.inputs()
    proof = c.sealed(c.read(OUT / "interventions.json"), "sha256")
    p = OUT / "interventions.parquet"
    assert (
        proof["sha"] == c.file_sha(p)
        and proof["odds_invariant"]
        and proof["control_error"] < 1e-12
    )
    frame = pd.read_parquet(p)
    np.testing.assert_array_equal(z[base.K], frame[base.K])
    np.testing.assert_array_equal(z.place, frame.place)
    np.testing.assert_array_equal(z.end5_place, frame.end5_place)
    groups = base.levels(z)
    strata = (
        "total",
        "strong",
        "strong_direction",
        "short_outer",
        "medium",
        "market",
        "actual",
        "strong_outer_short",
    )
    records = []
    for tag in ("draw_0", "pace_0", "opponent_0", "incident_0", "vintage"):
        assert tag in proof["arms"]
        q = frame[tag + "_place"].to_numpy(float)
        y = z.place.to_numpy(float)
        loss = (q - y) ** 2
        u = z.assign(
            arm_place=q,
            reset_diff=loss - (z.end5_place - y) ** 2,
            live_diff=loss - (z.v33_place - y) ** 2,
        )
        for dim in strata:
            data = (
                u.groupby([u.period, groups[dim].rename("level")])
                .agg(
                    n=("place", "size"),
                    days=("race_date", "nunique"),
                    races=("race_id", "nunique"),
                    actual=("place", "mean"),
                    live=("v33_place", "mean"),
                    end5=("end5_place", "mean"),
                    reset=("arm_place", "mean"),
                    original=("diff", "sum"),
                    reset_vs_end5=("reset_diff", "sum"),
                    reset_vs_live=("live_diff", "sum"),
                )
                .reset_index()
            )
            denom = data.groupby("period").n.transform("sum")
            for key in ("original", "reset_vs_end5", "reset_vs_live"):
                data[key] /= denom
            data["dimension"] = dim
            data["arm"] = tag
            np.testing.assert_allclose(
                data.original + data.reset_vs_end5,
                data.reset_vs_live,
                atol=1e-14,
                rtol=0,
            )
            np.testing.assert_allclose(
                data.groupby("period").reset_vs_end5.sum(),
                u.groupby("period").reset_diff.mean(),
                atol=1e-14,
                rtol=0,
            )
            records.append(data)
    result = pd.concat(records, ignore_index=True)
    path = base.DOC / "dirt-end5-diag-layers.csv"
    result.to_csv(path, index=False)
    c.write(
        base.OUT / "layers.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                diag=source,
                interventions=proof["sha256"],
                sha=c.file_sha(path),
            ),
            "layers_sha",
        ),
    )
    print(path, len(result), "rows")


if __name__ == "__main__":
    run()
