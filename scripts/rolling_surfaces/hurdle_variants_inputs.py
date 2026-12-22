"""Extend the sealed 2019–26 hurdle inputs with earlier half-year OOF roots."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle as h

c = h.c
OUT = h.OUT.parents[1] / "rolling-variants-v1" / "hurdle"
ANCHORS = [dt.date(y, m, 1) for y in range(2009, 2019) for m in (1, 7)]


@threadpool_limits.wrap(limits=1)
def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    pins = {}
    signed = h.prior._read(h.study.OUT / "archive-inputs.json", "cache_sha", pins)
    archive = h.prior._table(
        h.study.OUT / "archive-training.parquet",
        signed["files"]["archive-training.parquet"],
        pins,
    )
    c.require(
        not any("odds" in k or k in h.s.LABELS for k in signed["numeric"]),
        "HURDLE_PRICE_COLUMNS",
    )
    with patch.object(h.s, "YEARS", tuple(range(2021, 2027))):
        all_rows, _, _, history, clock = h.s._correction_inputs(pins)
    rows = h.s.source._sort(all_rows.loc[all_rows.race_date.lt("2019-01-01")])
    print(
        "history",
        rows.groupby(rows.race_date.str[:4]).race_id.nunique().to_dict(),
        flush=True,
    )
    c.require(not set(h.PROBE) & set(rows), "HURDLE_CARD_PRICE")
    raw = np.full((len(rows), 3), np.nan)
    stamps = rows.race_date.map(h.study.prior._anchor)
    receipt = {}
    for anchor in ANCHORS:
        mask = stamps.eq(anchor)
        target = rows.loc[mask]
        subset = h.s.source._sort(archive.loc[archive.race_id.isin(target.race_id)])
        h.s.source._keys(target, subset, labels=True)
        fold = h.study.window._fold(archive, anchor, None)
        c.require(
            fold["calibration_last"] <= (anchor - dt.timedelta(days=8)).isoformat(),
            "HURDLE_ROOT_TIMING",
        )
        train, tune = (
            archive.loc[
                archive.race_date.between(fold[f"{k}_first"], fold[f"{k}_last"])
            ]
            for k in ("fit", "calibration")
        )
        model, spec = h.study.training._model(
            train, tune, signed["original_recipe"], signed["numeric"]
        )
        c.require(spec["numeric"] == signed["numeric"], "HURDLE_ROOT_FIELDS")
        raw[mask] = h.study._predict(model, subset, spec)
        np.testing.assert_array_equal(
            raw[mask], h.study._predict(model, subset.assign(**h.PROBE), spec)
        )
        receipt[str(anchor)] = {
            **fold,
            "races": int(target.race_id.nunique()),
            "spec": spec,
            "model_sha": c.digest(model.model_to_string()),
        }
        print("root", anchor, flush=True)
    c.require(np.isfinite(raw).all(), "HURDLE_ROOT_UNCOVERED")
    clocks = h.early.v3.clock.project(rows, clock)
    ratings = h.early.research._opponent_strength(
        history[h.early.research.HISTORY_COLUMNS], pd.Index(rows.horse_id.unique())
    )
    form = h.early.research._form(ratings, rows, clock)
    rows.to_parquet(OUT / "cards.parquet", index=False)
    np.savez(OUT / "projection.npz", raw=raw, clock=clocks, form=form)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                pins=pins,
                root_folds=receipt,
                recipe=signed["original_recipe"],
                files={
                    n: c.file_sha(OUT / n) for n in ("cards.parquet", "projection.npz")
                },
                root_price_invariance=True,
                script_sha=c.file_sha(__file__),
            ),
            "input_sha",
        ),
    )
    print("history ready", flush=True)


if __name__ == "__main__":
    prepare()
