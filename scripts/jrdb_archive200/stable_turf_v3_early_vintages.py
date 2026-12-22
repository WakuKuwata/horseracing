"""Rebuild the adopted turf v3 before any previous candidate-scoring cohort."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_transport_locked_replay as locked

admitted, study, flat, train, c, rival = (
    locked.admitted,
    locked.study,
    locked.flat,
    locked.train,
    locked.c,
    locked.rival,
)
OUT = study.OUT.with_name("stable-turf-v3-early-vintages-20261203-v1")
STOP = "2020-01-01"
ANCHORS = tuple(date(y, m, 1) for y in (2018, 2019) for m in (1, 7))
KEYS, HEADS = study.KEYS, study.HEADS


@threadpool_limits.wrap(limits=1)
def run():
    if (OUT / "report.json").exists():
        return OUT / "report.json"
    store = ArtifactStore(OUT)
    pins = {
        str(Path(x).resolve()): c.file_sha(x)
        for x in (
            __file__,
            locked.__file__,
            admitted.__file__,
            rival.__file__,
            train.__file__,
        )
    }
    _, signed, layers = admitted._proof(pins, admitted.policy())
    frozen = layers[0][0]
    rows, _, form, _, _, numeric, cats, _ = flat._inputs(pins)
    rows = rows.loc[rows.race_date.lt(STOP)].reset_index(drop=True)
    rows = rows.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(rows, form.loc[form.race_date.lt(STOP)]).T,
                strict=True,
            )
        )
    )
    original = flat.production._doc(
        rival.OUT / "registration.json", "registration_sha", pins
    )
    raw_path = flat.refinement.RELEASE / "form.parquet"
    flat._checked_file(raw_path, original["source_files"][str(raw_path)], pins)
    raw = pd.read_parquet(
        raw_path,
        columns=list(dict.fromkeys([*KEYS, *rival.style.RAW])),
        filters=[("race_date", "<", STOP)],
    )
    rows = rival._project(rows, raw)
    fields = list(
        dict.fromkeys(
            [
                *KEYS,
                *locked.LABELS,
                "field_size",
                "distance",
                "course_surface_count",
                *study.HYPOTHESES[frozen["hypothesis"]],
            ]
        )
    )
    cards = flat._order(
        pd.read_parquet(
            flat.SOURCE / "features.parquet",
            columns=fields,
            filters=[
                ("track_code", "==", 1),
                ("race_date", ">=", "2018-01-01"),
                ("race_date", "<", STOP),
            ],
        )
    )
    schedule = train.policy()
    windows = [train.period(anchor, schedule) for anchor in ANCHORS]
    declaration = c.seal(
        {
            "sources": pins,
            "old_study_sha": signed["report_sha"],
            "partitions": windows,
            "initial_history": "2018 75/25 only, because prior complete 75/25 folds are unavailable",
            "untested_cohort": "2019 was used only as an early training support in the earlier locked replay, not evaluated there",
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", declaration)
    panel, parent_fits = locked._parent_fits(
        store, rows, cards, numeric + flat.CLOCK, cats, windows, schedule
    )
    revised = panel.p.copy()
    layer_fits = {}
    for interval in windows[2:]:
        anchor = interval["anchor"]
        bound = (date.fromisoformat(anchor) - timedelta(days=study.LAG)).isoformat()
        subset = panel.rows.race_date.le(bound)
        target = panel.rows.race_date.ge(anchor) & panel.rows.race_date.lt(
            interval["next_anchor"]
        )
        prior = flat.p.Panel(panel.rows.loc[subset])
        basis = admitted._features(
            prior.rows, admitted._layout(prior.rows), prior.p, frozen
        )
        gradient, curvature = study._terms(prior, prior.p, basis)
        weights = study._coefficients(gradient, curvature, frozen["ridge"])
        learned = {**frozen, "weights": weights.tolist()}
        revised[target] = admitted._apply(
            panel.rows.loc[target], panel.p[target], [learned]
        )
        layer_fits[anchor] = {
            "end": str(prior.days[-1]),
            "races": len(prior.days),
            "weights": weights.tolist(),
        }
    panel.check(revised)
    tape = store.write_parquet(
        "predictions.parquet",
        panel.rows[[*KEYS, *locked.LABELS, *HEADS]].assign(
            **{f"v3_{head}": revised[:, index] for index, head in enumerate(HEADS)},
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": declaration["registration_sha"],
                "refitted_parent": parent_fits,
                "refitted_v3": layer_fits,
                "prediction_sha": c.file_sha(tape),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
