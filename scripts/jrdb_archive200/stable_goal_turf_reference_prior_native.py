"""Evaluate the flat JRDB form-conditioned reference candidates in v16."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as replay
from . import stable_goal_turf_reference_prior as trial

c, flat, training = trial.c, trial.flat, trial.training
KEYS, HEADS, LABELS = trial.KEYS, trial.HEADS, trial.LABELS
PUBLIC, V4, ARMS = replay.PUBLIC, replay.V4, trial.ARMS
OUT = trial.OUT


def _scoring(rows, stage, witness):
    answer = {}
    for name, track in training.SURFACES.items():
        table = rows.loc[rows.track_code.eq(track), [*KEYS, *LABELS]]
        for arm in (PUBLIC, *ARMS):
            for head in HEADS:
                table[f"{arm}_{head}"] = rows.loc[
                    rows.track_code.eq(track), f"{stage}_{arm}_{head}"
                ].to_numpy()
        answer[name] = {
            "against_same_fixed_reference": training.measure(
                table, reference=ARMS[0], arms=ARMS
            ),
            "against_public_v16": training.measure(table, reference=PUBLIC, arms=ARMS),
        }
        if name == "turf":
            columns = {f"repaired_{stage}_v4_{head}": f"{V4}_{head}" for head in HEADS}
            compared = flat._join(
                table, witness.rename(columns=columns), columns.values()
            )
            answer[name]["against_turf_v4"] = training.measure(
                compared, reference=V4, arms=ARMS
            )
    return answer


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (__file__, trial.__file__, replay.__file__)
    }
    report = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    inputs = flat.production._doc(
        store.root / "registration.json", "registration_sha", pins
    )
    c.require(
        report["registration_sha"] == inputs["registration_sha"]
        and report["same_day_jra_odds_mutation_bitwise"],
        "GOAL_REFERENCE_NATIVE_FIT",
    )
    chunks = []
    for name, track in training.SURFACES.items():
        file = f"{name}_original_morning.parquet"
        tape = flat.production._table(store.root / file, report["files"][file], pins)
        chunks.append(tape.assign(track_code=track))
    targets = flat._order(pd.concat(chunks, ignore_index=True))

    repair, public, turf = replay._witnesses(pins)
    release, receipt = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = replay.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        repair["active_graph"] == release["release_sha"]
        and parent["release_sha"] == release["turf_connection_release_sha"],
        "GOAL_REFERENCE_NATIVE_RELEASE",
    )
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = replay.REPLAY._morning_raw(manifest, sorted(targets.race_date.unique()))
    reg = c.seal(
        {
            "fit_report_sha": report["report_sha"],
            "files": pins,
            "release_sha": release["release_sha"],
            "activation_receipt_sha": receipt["receipt_sha"],
            "same_exact_graph_and_original_inputs": True,
            "original_morning_days": sorted(targets.race_date.unique()),
        },
        "registration_sha",
    )
    store.write_json("native-registration.json", reg)

    day_evidence, outputs = {}, []
    for stamp, entries in targets.groupby("race_date", sort=True):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, source = replay._day(
            entries,
            date.fromisoformat(stamp),
            cutoff,
            originals[stamp],
            release,
            parent,
            now,
            arms=ARMS,
        )
        frame = entries[[*KEYS, *LABELS, "track_code"]].reset_index(drop=True)
        for stage, candidates in (("raw", raw), ("corrected", corrected)):
            for arm, values in candidates.items():
                vector = flat._join(frame[KEYS], values, HEADS)
                if arm == PUBLIC:
                    replay._assert_witness(
                        vector, flat._join(frame[KEYS], public[stage], HEADS)
                    )
                for head in HEADS:
                    frame[f"{stage}_{arm}_{head}"] = vector[head].to_numpy()
        outputs.append(frame)
        day_evidence[stamp] = source
        print(
            stamp,
            frame.race_id.nunique(),
            "exact original same-graph comparison",
            flush=True,
        )

    scored = flat._order(pd.concat(outputs, ignore_index=True))
    tape = store.write_parquet("native-predictions.parquet", scored)
    raw = _scoring(scored, "raw", turf)
    corrected = _scoring(scored, "corrected", turf)
    return store.write_json(
        "native-report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "days": day_evidence,
                "same_day_jra_odds_mutation_bitwise": True,
                "raw": raw,
                "corrected": corrected,
                "new_independent_confirmation_days": [],
                "serving_changed": False,
                "files": {tape.name: c.file_sha(tape)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
