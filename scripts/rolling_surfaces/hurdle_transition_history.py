"""Recover earlier hurdle offsets without applying later release weights backwards."""

from dataclasses import replace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_experience as prev

h, n, c = prev.h, prev.n, prev.c
r = h.r
OUT = prev.OUT.with_name("rolling-hurdle-transition-v1")


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    pins = {}
    profile, roots, _, _ = r._read_inputs(r.ArtifactStore(r.source.OUT.resolve()), pins)
    history, clock = r._archive_history(pins)
    years = range(2015, 2020)
    early, audit = h.early.fit_predict(
        profile, roots, history, clock, years=years, training_first=2009
    )
    projected = h.middle.project(profile, history)
    _, p6, params, middle = r._middle_folds(early, projected)
    book = r.v7.study.CollateralBook(history)
    old, data, receipt = prev.w.hv.load(prev.w.hv.OUT)
    results, fits = [], {}
    for year in years:
        obj = early[year]
        rows = obj.rows
        limit = r._cutoff(year, rows)
        train, scores, proof = r._fit_archive(
            {k: f for k, f in p6.items() if k < year}, limit
        )
        assert train.race_date.max() <= limit < rows.race_date.min()
        panel, design = r._collateral_design(train, scores, book)
        recipe = r.v7.RECIPE
        coef = r.v7.study.scoring._fit(
            panel, design, recipe["objective"], recipe["penalty"]
        )
        theta = (*obj.coefficients, *params[year], coef)
        fits[str(year)] = dict(
            early=audit[year], middle=middle[year], last=proof, params=h.save(theta)
        )
        if year == 2019:
            ref = h.vintage(year, pins)
            for a, b in zip(theta, ref, strict=True):
                if isinstance(a, tuple):
                    assert a[1] == b[1]
                    a, b = a[0], b[0]
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            print("2019 reference matched", flush=True)
            continue
        mask = old.race_date.str.startswith(str(year))
        card = old.loc[mask].reset_index(drop=True)
        r.source._keys(rows, card, labels=True)
        pd.testing.assert_frame_equal(
            rows[n.K + ["idm", "jump_starts", "distance", "flat_starts"]],
            card[n.K + ["idm", "jump_starts", "distance", "flat_starts"]],
            check_dtype=False,
            check_exact=True,
        )
        control, held, _ = r._alternate(
            obj, data["raw"][mask], projected, *theta[4:], book
        )
        probe = replace(obj, rows=rows.assign(**h.PROBE))
        dirty, other, _ = r._alternate(
            probe, data["raw"][mask], projected, *theta[4:], book
        )
        assert held == other
        np.testing.assert_array_equal(control["v7"], dirty["v7"])
        card[n.H] = control["v7"]
        results.append(card)
        fits[str(year)]["fallback"] = len(held["v7"])
        print(year, len(card), flush=True)
    path = OUT / "archive.parquet"
    pd.concat(results, ignore_index=True).to_parquet(path, index=False)
    c.write(
        OUT / "archive.json",
        c.seal(
            dict(
                fits=fits,
                source=receipt["input_sha"],
                pins=pins,
                odds_invariant=True,
                code=c.file_sha(__file__),
                sha=c.file_sha(path),
            ),
            "archive_sha",
        ),
    )


if __name__ == "__main__":
    run()
