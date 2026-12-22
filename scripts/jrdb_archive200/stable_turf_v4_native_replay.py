"""Build the adopted v4 from original morning cards through the native v16 graph."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_three_year_production_training as v4

flat, c, study, native = v4.flat, v4.c, v4.study, v4.native
KEYS, HEADS = v4.KEYS, v4.HEADS
OUT = study.OUT.with_name("stable-turf-v4-native-replay-20261204-v1")


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, v4.__file__, native.__file__)
    }
    read = flat.production._doc
    bundle = v4.train.OUTPUT / v4.FIRST / v4.policy()["id"]
    training = read(bundle / "report.json", "report_sha", pins)
    build = read(bundle / "registration.json", "registration_sha", pins)
    layer_file = flat._checked_file(
        bundle / "layers.json", training["coefficients_sha"], pins
    )
    c.require(
        training["registration_sha"] == build["registration_sha"]
        and training["serving_activation"] is False
        and training["saved_morning_odds_mutation_bitwise"],
        "TURF_V4_NATIVE_TRAINING_LINK",
    )
    experiment = read(study.OUT / "report.json", "report_sha", pins)
    freeze = flat.production._table(
        study.OUT / "frozen-candidate.parquet", experiment["forecast_sha"], pins
    )
    c.require(
        build["study_report_sha"] == experiment["report_sha"],
        "TURF_V4_NATIVE_EXPERIMENT_LINK",
    )
    turf = freeze.loc[freeze.source.eq("saved_morning_original")]
    c.require(
        turf.race_id.nunique() == training["saved_morning_replay_races"] == 57,
        "TURF_V4_NATIVE_MORNING_FIELD_COUNT",
    )
    active, controls = flat.production.load(pins)
    combined = pd.concat(
        (turf.assign(track_code=1), controls["dirt"][1].assign(track_code=2)),
        ignore_index=True,
    )
    days = sorted(combined.race_date.unique())
    retained = native.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    c.require(set(days) == set(retained["days"]), "TURF_V4_NATIVE_MORNING_DAYS")
    originals = native.native.replay._morning_raw(retained, days)
    registry = {"release": active, "layers": c.read(layer_file)["layers"]}
    reg = c.seal(
        {
            "inputs": pins,
            "training_report_sha": training["report_sha"],
            "original_saved_morning_days": days,
            "active_v16": active,
            "handling": "full native odds-free features built from actual captured originals, all existing v16 corrections",
            "publish_to_production": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)

    def forecast(rows, history, sizes, day, _layers):
        card = native._projection(rows, sizes, history, day)
        previous = v4.v3.predict(card, native.TRAINING)
        prediction = v4.predict(card, bundle, native.TRAINING)
        pd.testing.assert_frame_equal(
            previous[KEYS], prediction[KEYS], check_dtype=False
        )
        return (
            card[KEYS],
            previous[HEADS].to_numpy(float),
            prediction[HEADS].to_numpy(float),
        )

    replay, evidence = [], {}
    now = datetime.now(UTC)
    with patch.object(native, "_estimate", side_effect=forecast):
        for stamp in days:
            when = datetime.fromisoformat(retained["days"][stamp]["cutoff"])
            output, sources = native._run_day(
                date.fromisoformat(stamp),
                when,
                now,
                originals[stamp],
                combined.loc[combined.race_date.eq(stamp)],
                registry,
                rehearsal=True,
            )
            replay.append(output)
            evidence[stamp] = sources
            print(stamp, output.race_id.nunique(), "native turf races", flush=True)
    rows = flat._order(pd.concat(replay, ignore_index=True))
    official = flat._join(rows[KEYS], turf, list(v4.LABELS))
    score = study.Scores(official)
    candidate = score.events(rows[[f"campaign_{h}" for h in HEADS]].to_numpy(float))
    results = {
        name: score.compare(
            score.events(rows[[f"{name}_{h}" for h in HEADS]].to_numpy(float)),
            candidate,
            intervals=True,
        )
        for name in ("v16", "v3")
    }
    original_v16 = controls["turf"][1]
    same_races = set(original_v16.race_id) & set(rows.race_id)
    overlapping = rows.race_id.isin(same_races)
    np.testing.assert_allclose(
        rows.loc[overlapping, [f"v16_{h}" for h in HEADS]],
        flat._join(rows.loc[overlapping, KEYS], original_v16, HEADS)[HEADS],
        atol=2e-12,
        rtol=0,
    )
    tape = store.write_parquet("native-turf-predictions.parquet", rows)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "native_races": int(rows.race_id.nunique()),
                "native_v16_reference_overlap": len(same_races),
                "same_day_win_place_odds_mutation_bitwise": True,
                "unmodified_dirt_predictions_bitwise": True,
                "history_source_proofs": evidence,
                "results": results,
                "original_saved_mornings_reused": True,
                "serving_activation": False,
                "files": {tape.name: c.file_sha(tape)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
