"""Post-hoc ablation. Omit the extra PL mixture while refitting all exposed layers."""

from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from . import dirt_joint_refit_up as up, dirt_joint_refit as refit
from .dirt_joint import OUT, K, cols, c

DIR = OUT / "ablation"


@patch.object(up.g.dirt.parents, "_panel", up.d.stock._panel)
def run():
    DIR.mkdir(exist_ok=True)
    native, _ = up.ri.cv.source()
    z = up.source()
    old = z[K].merge(native[K + up.ri.H], on=K, validate="one_to_one")
    np.testing.assert_array_equal(old[K], z[K])
    # Each active row gets exactly x + .05*(x - x) = x.
    z[cols("pl")] = old[up.ri.H].to_numpy(float)
    cards, legacy, stock, opp, form = up.d.load()
    part, conversion = up.upfit(z, cards, legacy, stock)
    data = c.sealed(c.read(up.ri.OUT / "inputs.json"), "input_sha")
    assert all(
        val["fit"] == data["folds"][key]["fit"] for key, val in conversion.items()
    )
    p, params = up.legacy_fit(part, cards, opp, form, True)
    np.testing.assert_array_equal(p[K], z[K])
    path = DIR / "zero.parquet"
    p.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                legacy=params,
                conversion=conversion,
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
            ),
            "up_sha",
        ),
    )
    prior = refit.prior
    early = prior.replay.prepare(True)
    tape = pd.concat(
        [early[early.race_date.lt("2021")], prior.replay.prepare(False)],
        ignore_index=True,
    )
    hist = prior.history().merge(
        z.drop(columns="field_size"), on=K, how="left", validate="one_to_one"
    )
    models = {}
    with patch.object(refit, "OUT", DIR):
        upstream = refit.lower(tape, hist, "zero", models)
    pred = refit.finish(hist, models)
    source = refit.w.source(False)
    np.testing.assert_array_equal(source[K], hist.loc[hist.race_date.ge("2024"), K])
    small = source.field_size.lt(8).to_numpy(bool)
    pred[small] = source.loc[small, cols("v33")].to_numpy(float)
    refit.w.direct.check(source, {"zero": pred}, lock=False)
    result = source[K].copy()
    result[cols("zero")] = pred
    path = DIR / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                folds=models,
                upstream=upstream,
                arms=["zero"],
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
            ),
            "control_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
