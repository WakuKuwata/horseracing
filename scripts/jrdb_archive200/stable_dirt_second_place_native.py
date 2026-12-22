"""Replay the locked second-place-only dirt forecast through repaired native v16."""

from __future__ import annotations

import argparse
import re
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_three_arm_native as native

c, flat, KEYS, HEADS = native.c, native.flat, native.KEYS, native.HEADS
publisher, serving = native.publisher, native.serving
SOURCE = native.OUT.with_name("stable-dirt-second-place-study-20261204-v1")
OUT = native.OUT.with_name("stable-dirt-second-place-native-20261204-v1")
BASELINE = "input_only"


def _load(manifest_path, pins):
    read, table = flat.production._doc, flat.production._table
    manifest = read(manifest_path, "manifest_sha", pins)
    registration = read(
        manifest_path.parent.parent / "registration.json", "registration_sha", pins
    )
    c.require(
        manifest["registration_sha"] == registration["registration_sha"]
        and manifest["baseline_arm"] == BASELINE
        and manifest.get("same_day_jra_odds_in_foundation") is False
        and manifest.get("same_day_odds_mutation_bitwise") is True
        and 2 <= len(manifest["arms"]) <= 4
        and BASELINE in manifest["arms"]
        and all(
            re.fullmatch(r"(input_only|second_place[a-z0-9_]*)", arm)
            for arm in manifest["arms"]
        ),
        "DIRT_SECOND_NATIVE_MANIFEST",
    )
    target_source = native.support.study.OUT / "inputs"
    signed = read(target_source / "report.json", "report_sha", pins)
    target = flat._order(
        table(
            target_source / "morning.parquet",
            signed["races"]["morning"]["sha256"],
            pins,
        )
    )
    c.require(
        target.race_id.nunique() == manifest["races"] == 60
        and len(target) == 849
        and not target.duplicated(KEYS).any(),
        "DIRT_SECOND_NATIVE_FIELDS",
    )
    cohort = native.support.study.old.Cohort(target)
    vectors = {}
    for arm, artifact in manifest["arms"].items():
        path = (manifest_path.parent / artifact["path"]).resolve()
        data = table(path, artifact["sha256"], pins)
        if not set(HEADS) <= set(data):
            data = data.rename(columns=native.ALIAS)
        data = flat._order(data[KEYS + HEADS])
        pd.testing.assert_frame_equal(data[KEYS], target[KEYS], check_dtype=False)
        flat.p.Panel.check(cohort, data[HEADS].to_numpy(float))
        vectors[arm] = data
    win = vectors[BASELINE][HEADS[0]].to_numpy(float).view(np.uint64)
    for vector in vectors.values():
        np.testing.assert_array_equal(
            win, vector[HEADS[0]].to_numpy(float).view(np.uint64)
        )
    return manifest, target, vectors, cohort


def _vectors(tape, arm, stage):
    names = {f"{arm}_{stage}_{head}": head for head in HEADS}
    return tape[[*KEYS, *names]].rename(columns=names)


@threadpool_limits.wrap(limits=1)
def run(manifest_path, output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (
            __file__,
            native.__file__,
            native.support.__file__,
            publisher.__file__,
            publisher.history_sources.__file__,
            serving.__file__,
            native.support.shadow.native.replay.__file__,
        )
    }
    manifest, target, vectors, cohort = _load(manifest_path.resolve(), pins)
    read, table = flat.production._doc, flat.production._table
    earlier = read(native.OUT / "report.json", "report_sha", pins)
    enrollment = read(native.OUT / "registration.json", "registration_sha", pins)
    known = flat._order(
        table(
            native.OUT / "matched-predictions.parquet",
            earlier["files"]["matched-predictions.parquet"],
            pins,
        )
    )
    pd.testing.assert_frame_equal(known[KEYS], target[KEYS], check_dtype=False)
    release, active = flat.production._active(pins)
    c.require(
        earlier["registration_sha"] == enrollment["registration_sha"]
        and earlier["all_three_arms_native_market_mutation_bitwise"] is True
        and enrollment["native_release_sha"] == release["release_sha"]
        and enrollment["native_activation_receipt_sha"] == active["receipt_sha"],
        "DIRT_SECOND_NATIVE_CONTROL_GRAPH",
    )
    prior = _vectors(known, BASELINE, "raw")[HEADS].to_numpy(float)
    current = vectors[BASELINE][HEADS].to_numpy(float)
    reused = np.array_equal(prior.view(np.uint64), current.view(np.uint64))
    candidates, aliases = native._native_arms(vectors, BASELINE)
    if reused:
        del candidates[BASELINE]
    audited = read(native.history.OUT / "report.json", "report_sha", pins)
    c.require(
        audited["report_sha"] == enrollment["native_history_replay_sha"],
        "DIRT_SECOND_NATIVE_HISTORY_BINDING",
    )
    companion_source = table(
        native.history.OUT / "recovered-served.parquet",
        audited["files"]["recovered-served.parquet"],
        pins,
    )
    companion = companion_source.loc[
        ~companion_source.race_id.isin(target.race_id), KEYS
    ]
    c.require(companion.race_id.nunique() == 57, "DIRT_SECOND_NATIVE_COMPANIONS")
    source = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    dates = sorted(target.race_date.unique())
    original = native.support.shadow.native.replay._morning_raw(source, dates)
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    declaration = c.seal(
        {
            "input_files": pins,
            "candidate_manifest_sha": manifest["manifest_sha"],
            "three_arm_replay_sha": earlier["report_sha"],
            "live_release_sha": release["release_sha"],
            "matching_morning_dates": dates,
            "bitwise_identical_input_only_native_replay_reused": bool(reused),
            "replay_aliases": aliases,
        },
        "registration_sha",
    )
    store.write_json("registration.json", declaration)
    per_day, evidence = [], {}
    for stamp, part in target.groupby("race_date", sort=True):
        field = part.reset_index(drop=True)
        turf = companion.loc[companion.race_date.eq(stamp)]
        wanted = flat._order(pd.concat((field[KEYS], turf), ignore_index=True))
        corrected, public, raw, receipts = native._correct(
            date.fromisoformat(stamp),
            datetime.fromisoformat(source["days"][stamp]["cutoff"]),
            original[stamp],
            wanted,
            field,
            turf,
            candidates,
            release,
            parent,
            now,
        )
        c.require(
            receipts == earlier["bound_correction_inputs"][stamp],
            "DIRT_SECOND_NATIVE_HISTORY_DRIFT",
        )
        for stage, data in (("raw", raw), ("corrected", public)):
            expected = _vectors(known, native.PUBLIC, stage)
            pd.testing.assert_frame_equal(
                flat._join(field[KEYS], expected, HEADS),
                data,
                check_exact=True,
                check_dtype=False,
            )
        result = field[KEYS].copy()
        if reused:
            corrected[BASELINE] = _vectors(known, BASELINE, "corrected")
        corrected.update(
            {arm: corrected[reference] for arm, reference in aliases.items()}
        )
        for stage, arms in (
            ("raw", {**vectors, native.PUBLIC: raw}),
            ("corrected", {**corrected, native.PUBLIC: public}),
        ):
            for arm, tape in arms.items():
                aligned = flat._join(field[KEYS], tape, HEADS)
                result = result.assign(
                    **{f"{arm}_{stage}_{head}": aligned[head] for head in HEADS}
                )
        per_day.append(result)
        evidence[stamp] = len(receipts)
    c.require(
        all(c.file_sha(path) == sha for path, sha in pins.items()),
        "DIRT_SECOND_NATIVE_SOURCE_CHANGED",
    )
    data = flat._order(pd.concat(per_day, ignore_index=True))
    scores = native._metrics(target, data, vectors, BASELINE, cohort)
    file = store.write_parquet("matched-predictions.parquet", data)
    return store.write_json(
        "report.json",
        c.seal(
            {
                **scores,
                "registration_sha": declaration["registration_sha"],
                "native_replays_executed": list(candidates),
                "proven_identical_baseline_replayed_by_reference": bool(reused),
                "raw_win_bitwise_identical_all_arms": True,
                "native_jra_odds_mutation_bitwise_all_arms": True,
                "all_companion_turf_probabilities_bitwise_unchanged": True,
                "matched_history_receipts_by_date": evidence,
                "reused_original_morning_cohort": True,
                "serving_changed": False,
                "files": {file.name: c.file_sha(file)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=SOURCE / "native-input/manifest.json"
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.manifest, args.output), flush=True)
