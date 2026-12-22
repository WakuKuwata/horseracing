"""Recheck the fixed SRB recency arms after normalizing equivalent runner-key dtypes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_srb_recency as registered


c, flat, replay = registered.c, registered.flat, registered.replay
KEYS, LABELS, HEADS, ARMS = (
    registered.KEYS,
    registered.LABELS,
    registered.HEADS,
    registered.ARMS,
)
CURRENT, PACE, RECENT = registered.CURRENT, registered.PACE, registered.RECENT
OUT = registered.OUT.with_name("stable-goal-dirt-srb-recency-native-20261205-v2")


def _check_uniform(replay_predictions, witness, stage):
    # The saved Parquet decodes some string keys with pandas StringDtype,
    # while the native replay returns the same key values as object strings.
    pd.testing.assert_frame_equal(
        replay_predictions[KEYS], witness[KEYS], check_exact=True, check_dtype=False
    )
    columns = [f"{stage}_{arm}_{head}" for arm in (CURRENT, PACE) for head in HEADS]
    np.testing.assert_array_equal(
        replay_predictions[columns].to_numpy(), witness[columns].to_numpy()
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, registered.__file__, replay.__file__)
    }
    original = read(registered.OUT / "registration.json", "registration_sha", pins)
    raw = read(registered.OUT / "raw-report.json", "report_sha", pins)
    pace = read(registered.pace.OUT / "report.json", "report_sha", pins)
    release, _ = flat.production._active(pins)
    c.require(
        raw["registration_sha"] == original["registration_sha"]
        and original["sources"][str(Path(registered.__file__).resolve())]
        == c.file_sha(registered.__file__)
        and original["uniform_corrected_report_sha"] == pace["report_sha"]
        and release["release_sha"] == original["native_release_sha"],
        "GOAL_SRB_RECENCY_NATIVE_PROOF",
    )
    path = registered.OUT / registered.TAPES["morning"]
    dirt = table(path, raw["files"][path.name], pins)
    witness = table(
        registered.pace.OUT / "native-predictions.parquet",
        pace["native_predictions_sha"],
        pins,
    )
    _, original_raw, _ = replay.replay._witnesses(pins)
    source = read(registered.fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    turf = table(registered.fitting.OUT / file, source["files"][file], pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], original_raw["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    both = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    registration = c.seal(
        {
            "role": "Unchanged four-arm native replay of frozen input and fits; normalize only compared runner-key representation.",
            "previous_attempt": "All six dates reached exact source and quote checks, then the final witness comparison rejected pandas object/string dtype equivalence before checking probability values.",
            "original_registration_sha": original["registration_sha"],
            "original_raw_report_sha": raw["report_sha"],
            "uniform_native_report_sha": pace["report_sha"],
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    predictions, audit = replay.run(both, ARMS, (CURRENT, PACE, RECENT), pins)
    scores = {}
    for stage in ("raw", "corrected"):
        _check_uniform(predictions, witness, stage)
        active = predictions.loc[predictions.track_code.eq(2)]
        chosen = [
            *KEYS,
            *LABELS,
            *(f"{stage}_{arm}_{head}" for arm in ARMS for head in HEADS),
        ]
        stage_tape = active[chosen].rename(
            columns=lambda name: name.removeprefix(f"{stage}_")
        )
        scores[stage] = registered._compare(stage_tape)
        untouched = predictions.loc[predictions.track_code.eq(1)]
        reference = untouched[
            [f"{stage}_{CURRENT}_{head}" for head in HEADS]
        ].to_numpy()
        for arm in ARMS:
            np.testing.assert_array_equal(
                untouched[[f"{stage}_{arm}_{head}" for head in HEADS]].to_numpy(),
                reference,
            )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "native_registration_sha": registration["registration_sha"],
                "original_registration_sha": original["registration_sha"],
                "raw_report_sha": raw["report_sha"],
                "old_uniform_controls_exact_through_v16": True,
                "unchanged_turf_arms_exact": True,
                "genuine_morning_same_cohort": scores,
                "native": audit,
                "prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
