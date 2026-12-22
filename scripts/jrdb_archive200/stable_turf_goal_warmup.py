"""Replay the adopted turf blend with exact semiannual fits in 2022."""

from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_rival_base_study as rival
from . import stable_turf_blend_production_training as adopted
from . import stable_turf_rival_meta_search as meta

flat, train, c = rival.flat, rival.train, rival.c
OUT = meta.OUT.with_name("stable-turf-goal-warmup-20261203-v1")


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT.resolve())
    if (OUT / "report.json").exists():
        return OUT / "report.json"
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, adopted.__file__, rival.__file__, train.__file__)
    }
    read = flat.production._doc
    origin = read(meta.OUT / "registration.json", "registration_sha", pins)
    manifest = read(rival.OUT / "registration.json", "registration_sha", pins)
    c.require(
        origin["same_day_jra_odds_in_input"] is False
        and origin["fixed"][adopted.CASE] == [0.25, 0, 0]
        and all(manifest["arms"][k] == rival.ARMS[k] for k in adopted.STREAMS),
        "TURF_GOAL_WARMUP_POLICY",
    )
    rows, _, form, _, _, numeric, cats, _ = flat._inputs(pins)
    rows = rows.loc[rows.race_date.lt("2023-01-01")].reset_index(drop=True)
    rows = rows.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(rows, form.loc[form.race_date.lt("2023-01-01")]).T,
                strict=True,
            )
        )
    )
    path = flat.refinement.RELEASE / "form.parquet"
    flat._checked_file(path, manifest["source_files"][str(path)], pins)
    columns = list(dict.fromkeys([*rival.KEYS, *rival.style.RAW]))
    raw = pd.read_parquet(
        path, columns=columns, filters=[("race_date", "<", "2023-01-01")]
    )
    rows = rival._project(rows, raw)
    _, panels = flat.production.load(pins)
    archive = panels["turf"][0]
    panel = flat.p.Panel(archive.loc[archive.race_date.str.startswith("2022")])
    archive = panel.rows
    calendar = train.policy()
    anchors = [train.period(date(2022, m, 1), calendar) for m in (1, 7)]
    registration = c.seal(
        {
            "sources": pins,
            "anchors": anchors,
            "policy": adopted.policy(),
            "same_day_jra_odds_in_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    pieces, fits = [], {}
    for window in anchors:
        blocks, files = rival._fit(
            rows,
            rows.head(0),
            window,
            numeric + flat.CLOCK,
            cats,
            adopted.STREAMS,
            calendar,
            store,
            {},
        )
        pieces.append(blocks)
        fits[window["anchor"]] = files
    merged = rival.scores._combine(pieces)
    vectors = [
        flat._join(archive[flat.KEYS], merged[arm][0], flat.HEADS)[flat.HEADS].to_numpy(
            float
        )
        for arm in adopted.STREAMS
    ]
    values = adopted._compose(*vectors)
    panel.check(values)
    output = store.write_parquet(
        "warmup.parquet",
        archive[flat.KEYS].assign(**dict(zip(flat.HEADS, values.T, strict=True))),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fits": fits,
                "predictions_sha": c.file_sha(output),
                "warmup_races": int(archive.race_id.nunique()),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
