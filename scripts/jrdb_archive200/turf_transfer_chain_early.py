"""Prepare an earlier, non-overlapping calendar using JRDB controls."""

from datetime import date
import json
import pandas as pd
from threadpoolctl import threadpool_limits
from .turf_transfer_chain_sources import OUT, KEYS, LABELS, a, save, t

base = t.base
back = t.warm.vintage.old_backbone


@threadpool_limits.wrap(limits=1)
def main():
    pins = {}
    files, config, contract = base._load_source(pins)
    full = a.flat._order(
        pd.read_parquet(
            files["training_full.parquet"], filters=[("race_date", "<", "2020-01-01")]
        )
    )
    axes, spec, _, _, refs, _, choices, _ = back.q._load_history()
    original = next(x for x in choices["candidates"] if x["id"] == back.w.ANCHOR)
    assert original["weight"] == 0.4 and original["scope"] == "all_turf"
    meta = {}
    for year in (2018, 2019):
        y = str(year)
        turf = a.flat._order(
            axes.loc[axes.race_date.str.startswith(y) & axes.track_code.eq(1)]
        )
        assert turf.place_training_eligible.all()
        known = axes.loc[
            axes.race_date.str[:4].astype(int).between(2016, year - 2)
        ].reset_index(drop=True)
        back.w.lite._prepare(known, turf, spec, year)
        try:
            scores, _ = back.w.lite._fit(
                back.w.lite._key(original), {original["trees"]}, None
            )
        finally:
            back.w.lite.CACHE.clear()
        sizes = back.w.refine.prev._fast_layout(turf)[0]
        specialist = back.w.lite.s._compose(
            "joint", scores[original["trees"]], (), sizes
        )
        past = axes.loc[
            axes.race_date.str[:4].astype(int).between(2016, year - 1)
        ].reset_index(drop=True)
        identity, record = back.study._fit(
            past,
            turf,
            spec,
            date.fromisoformat(turf.race_date.min()),
            year,
            {"identity_card": {70}},
            None,
        )
        pieces = []
        for month in (1, 7):
            stamp = date(year, month, 1)
            rules = base.train.period(stamp, config)
            train, tune = base.train._split(
                full, "flat", rules, config, full.race_date.max()
            )
            held = base.study._rows_for_fold(full[full.track_code.eq(1)], rules)
            model, recipe = base.train._fit_flat(train, tune, contract, stamp)
            points = a.flat._predict(model, held, recipe)
            pd.testing.assert_frame_equal(
                points,
                a.flat._predict(
                    model, held.assign(**base.PRICE_AND_LABEL_PROBES), recipe
                ),
                check_exact=True,
            )
            pd.testing.assert_frame_equal(held[KEYS], points[KEYS], check_exact=True)
            pieces.append(
                a._with_predictions(
                    held[[*KEYS, *t.prev.FIELDS]], a._forecast(points), "raw_control"
                )
            )
            meta[str(stamp)] = dict(
                fit_last=train.race_date.max(),
                tune_last=tune.race_date.max(),
                n=len(held),
                specialist_last=known.race_date.max(),
                identity_last=record["identity_card"]["date_last"],
            )
        raw = pd.concat(pieces, ignore_index=True)
        pd.testing.assert_frame_equal(turf[KEYS], raw[KEYS], check_dtype=False)
        joined = a.flat._join(raw, turf, LABELS)
        v7 = (
            0.6 * a._forecast(raw, "raw_control")
            + 0.2 * specialist
            + 0.2 * identity["identity_card"][70]
        )
        a.p.Panel(a._with_predictions(joined, v7))
        a._with_predictions(joined, v7, "v7_control").to_parquet(
            OUT / f"{y}.parquet", index=False
        )
        print(y, len(raw), flush=True)
    proof = json.loads((t.OUT / "warmup.json").read_text())
    data = pd.read_parquet(
        a.flat._checked_file(t.OUT / "warmup.parquet", proof["sha"], pins)
    )
    data = a._with_predictions(
        data, a._forecast(data, "corrected_control"), "v7_control"
    )
    assert len(data) == 21708 and data.race_id.nunique() == 1585
    data.to_parquet(OUT / "2020.parquet", index=False)
    save(
        "early.json",
        dict(fits=meta, pins=pins, references={str(k): v for k, v in refs.items()}),
    )


if __name__ == "__main__":
    main()
