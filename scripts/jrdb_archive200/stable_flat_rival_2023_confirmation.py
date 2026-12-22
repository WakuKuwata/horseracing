"""Replay the two fixed turf challengers on 2023 races outside recipe selection."""

from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_base_2023_replay as baseline2023
from . import stable_flat_rival_base_study as study

OUT = study.OUT.with_name("stable-flat-rival-2023-confirmation-20261203-v1")
CANDIDATES = ("all_rival_and_pace", "both_rival_sources")


@threadpool_limits.wrap(limits=1)
def run(output=OUT):
    store = ArtifactStore(output.resolve())
    c, flat, train = study.c, study.flat, study.train
    pins = {
        str(Path(path).resolve()): c.file_sha(Path(path))
        for path in (__file__, study.__file__, train.__file__, train.CONFIG)
    }
    read = flat.production._doc
    prior = read(study.OUT / "report.json", "report_sha", pins)
    config = read(study.OUT / "registration.json", "registration_sha", pins)
    control_folder = baseline2023.study.OUT.with_name(
        "stable-flat-base-2023-20261203-v1"
    )
    control = read(control_folder / "report.json", "report_sha", pins)
    control_name = "small_leaves.parquet"
    replay = flat.production._table(
        control_folder / control_name, control["predictions_sha"][control_name], pins
    )
    c.require(
        prior["registration_sha"] == config["registration_sha"]
        and all(study.ARMS[arm] == config["arms"][arm] for arm in CANDIDATES)
        and all(
            all(
                prior["confirmation"]["turf"][arm]["vs_halfyear_foundation"][cohort][
                    "all_three_improved"
                ]
                for cohort in ("2026", "morning")
            )
            for arm in CANDIDATES
        ),
        "RIVAL_2023_FROZEN_ARMS",
    )
    history, _, clock_form, _, _, numeric, categories, _ = flat._inputs(pins)
    history = history.loc[history.race_date.lt("2024-01-01")].reset_index(drop=True)
    history = history.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(
                    history, clock_form.loc[clock_form.race_date.lt("2024-01-01")]
                ).T,
                strict=True,
            )
        )
    )
    columns = list(dict.fromkeys([*study.KEYS, *study.style.RAW]))
    path = flat.refinement.RELEASE / "form.parquet"
    raw = pd.read_parquet(
        path, columns=columns, filters=[("race_date", "<", "2024-01-01")]
    )
    history = study._project(history, raw)
    active, comparison = flat.production.load(pins)
    policy = train.policy()
    bounds = [train.period(date(2023, month, 1), policy) for month in (1, 7)]
    registration = c.seal(
        {
            "sources": pins,
            "selected": CANDIDATES,
            "bounds": bounds,
            "serving_reference": active,
            "adopted_recipe": policy["flat_recipe"],
            "source_study_sha": prior["report_sha"],
            "used_same_day_jra_odds": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits, outputs = [], []
    for interval in bounds:
        values, details = study._fit(
            history,
            history.head(0),
            interval,
            numeric + flat.CLOCK,
            categories,
            CANDIDATES,
            policy,
            store,
            {},
        )
        fits.append(details)
        outputs.append(values)
    forecasts = {"control": (replay, None), **study.scores._combine(outputs)}
    scored = study.scores._summaries(
        study.scores._panels(comparison, ("2023",)), forecasts
    )
    checksums = {}
    for name, (frame, _) in forecasts.items():
        output = store.write_parquet(f"{name}.parquet", frame)
        checksums[output.name] = c.file_sha(output)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "source_study_sha": prior["report_sha"],
                "2023": scored,
                "fits": fits,
                "prediction_sha": checksums,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
