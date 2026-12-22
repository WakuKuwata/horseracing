"""Trace paid-place changes across the unmodified production correction stages."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as native
from . import stable_goal_availability_train as fitting

c, flat, parent = native.c, native.flat, fitting.parent
KEYS, HEADS, LABELS = native.KEYS, native.HEADS, native.LABELS
REGISTRY = native.serving
OUT = fitting.OUT.with_name("stable-goal-dirt-correction-trace-20261205-v1")
ARMS = ("margin50", "catboost25", "srb_pace")
ROOT = fitting.OUT.parent
CATBOOST = ROOT / "stable-goal-flat-catboost-ranker-20261205-v1"
PACE = ROOT / "stable-goal-dirt-srb-pace-20261205-v1"
STAGES = (
    REGISTRY.REFINED_MODEL,
    REGISTRY.TURF_MODEL,
    REGISTRY.SURFACE_MODEL,
    REGISTRY.DISTANCE_MODEL,
    REGISTRY.SEASON_MODEL,
    REGISTRY.TURF_IDENTITY_MODEL,
    REGISTRY.DIRT_DRAW_MODEL,
    REGISTRY.DIRT_PACE_MODEL,
    REGISTRY.TURF_CLOCK_MODEL,
    REGISTRY.DIRT_OPPONENT_MODEL,
    REGISTRY.DIRT_OPPONENT_WEIGHT_MODEL,
    REGISTRY.FLAT_RECENT_TEACHER_MODEL,
    REGISTRY.TURF_MATCHUP_AMPLIFIED_MODEL,
    REGISTRY.TURF_CONNECTION_MODEL,
    REGISTRY.TURF_CLOCK_PROFILE_MODEL,
)


def _historical(root, pins):
    read, table = flat.production._doc, flat.production._table
    proof = read(root / "report.json", "report_sha", pins)
    tape = table(
        root / "native-predictions.parquet", proof["native_predictions_sha"], pins
    )
    return flat._order(tape.loc[tape.track_code.eq(2)]), proof["report_sha"]


def _array(frame, phase, arm):
    return frame[[f"{phase}_{arm}_{head}" for head in HEADS]].to_numpy(float)


def _rows(pins):
    cat, cat_hash = _historical(CATBOOST, pins)
    lap, lap_hash = _historical(PACE, pins)
    pd.testing.assert_frame_equal(
        cat[[*KEYS, *LABELS]], lap[[*KEYS, *LABELS]], check_dtype=False
    )
    for phase in ("raw", "corrected"):
        np.testing.assert_array_equal(
            _array(cat, phase, "current"), _array(lap, phase, "current")
        )
    contestants = {ARMS[0]: cat, ARMS[1]: cat, ARMS[2]: lap}
    own = dict(zip(ARMS, ("current", "catboost25", "srb_pace"), strict=True))
    dirt = cat[[*KEYS, *LABELS, "track_code"]].assign(
        **{
            f"{arm}_{head}": _array(contestants[arm], "raw", own[arm])[:, i]
            for arm in ARMS
            for i, head in enumerate(HEADS)
        }
    )
    origin = flat.production._doc(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    _, witness, _ = native._witnesses(pins)
    other = flat.production._table(fitting.OUT / file, origin["files"][file], pins)
    controls = flat._join(other[[*KEYS, *LABELS]], witness["raw"], HEADS)
    turf = controls.assign(
        track_code=1,
        **{
            f"{arm}_{head}": controls[head].to_numpy() for arm in ARMS for head in HEADS
        },
    )
    rows = flat._order(pd.concat([dirt, turf[dirt.columns]], ignore_index=True))
    known = {}
    for stage in ("raw", "corrected"):
        known[stage] = dirt[KEYS].assign(
            **{
                f"{arm}_{head}": _array(contestants[arm], stage, own[arm])[:, i]
                for arm in ARMS
                for i, head in enumerate(HEADS)
            }
        )
    return rows, known, (cat_hash, lap_hash)


def _trace_day(rows, day, clock, members, release, upstream, now):
    snapshots, version = {}, {}
    original_call = native.REPLAY._replay_day
    original_writer = native.publisher._write_forecasts

    def label(kind, path, *args, **kwargs):
        version["arm"] = path.name
        return original_call(kind, path, *args, **kwargs)

    def capture(
        day_, native_rows, probability, model, model_sha, pending, *args, **kwargs
    ):
        pd.testing.assert_frame_equal(native_rows[KEYS], rows[KEYS], check_dtype=False)
        key = version["arm"], model
        c.require(
            key not in snapshots and set(pending) == set(rows.race_id),
            "GOAL_CORRECTION_TRACE_CENSUS",
        )
        snapshots[key] = (np.array(probability, copy=True), model_sha)
        return original_writer(
            day_, native_rows, probability, model, model_sha, pending, *args, **kwargs
        )

    with (
        patch.object(native.REPLAY, "_replay_day", side_effect=label),
        patch.object(native.publisher, "_write_forecasts", side_effect=capture),
    ):
        raw, corrected, proof = native._day(
            rows, day, clock, members, release, upstream, now, arms=ARMS
        )
    refs = {}
    for model in STAGES:
        for arm in (*ARMS, native.PUBLIC):
            regular, normal_release = snapshots[arm, model]
            jittered, changed_release = snapshots[f"{arm}_odds", model]
            np.testing.assert_array_equal(regular, jittered)
            c.require(
                normal_release == changed_release, "GOAL_CORRECTION_TRACE_MODEL_RELEASE"
            )
            refs[model] = normal_release
    for arm in ARMS:
        observed = corrected[arm][HEADS].to_numpy(float)
        np.testing.assert_array_equal(observed, snapshots[arm, STAGES[-1]][0])
    result = rows[[*KEYS, *LABELS, "track_code"]].assign(
        **{
            f"{version_}__{arm}__{head}": snapshots[arm, version_][0][:, i]
            for version_ in STAGES
            for arm in ARMS
            for i, head in enumerate(HEADS)
        },
        **{
            f"raw__{arm}__{head}": raw[arm][head].to_numpy()
            for arm in ARMS
            for head in HEADS
        },
    )
    return result, {"native_inputs_sha": c.digest(proof), "stage_release_shas": refs}


def _check_endpoints(rows, known):
    dirt = flat._order(rows.loc[rows.track_code.eq(2)])
    for stage, head in (("raw", "raw"), ("corrected", STAGES[-1])):
        labels = {
            f"{head}__{case}__{name}": f"{case}_{name}"
            for case in ARMS
            for name in HEADS
        }
        selected = dirt.rename(columns=labels)[[*KEYS, *labels.values()]]
        pd.testing.assert_frame_equal(
            selected,
            known[stage][selected.columns],
            check_exact=True,
            check_dtype=False,
        )
    return dirt


def _losses(dirt):
    output = {}
    for stage in ("raw", *STAGES):
        baseline = [f"{stage}__margin50__{head}" for head in HEADS]
        panel = parent.scoring.Cohort(
            dirt.assign(
                **{head: dirt[col] for head, col in zip(HEADS, baseline, strict=True)}
            )
        )
        reference = panel.p
        labels = panel.place[panel.paid]
        positions, payout_depth = panel.indices[panel.paid], panel.depth[panel.paid]
        base = reference[positions, payout_depth]
        old, units = panel.measure(reference)
        result = {}
        for arm in ARMS[1:]:
            names = [f"{stage}__{arm}__{head}" for head in HEADS]
            alternative = panel.rows[names].to_numpy(float)
            new, candidate_units = panel.measure(alternative)
            np.testing.assert_array_equal(units, candidate_units)
            totals = (new - old).sum(axis=0) / units.sum(axis=0)
            shift = alternative[positions, payout_depth] - base
            alignment = float(2 * np.mean(shift * (base - labels)))
            shift_size = float(np.mean(shift**2))
            np.testing.assert_allclose(
                totals[-1], alignment + shift_size, atol=2e-16, rtol=0
            )
            result[arm] = {
                **dict(
                    zip(
                        ("winner_nll", "top2_brier", "paid_place_brier"),
                        totals.tolist(),
                        strict=True,
                    )
                ),
                "paid_place_alignment": alignment,
                "paid_place_squared_movement": shift_size,
            }
        output[stage] = result
    return output


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, native.__file__, native.publisher.__file__)
    }
    frames, known, prior = _rows(pins)
    release, activation = flat.production._active(pins)
    now = datetime.now(UTC)
    parent_release = native.serving.turf_connection_activation(c.ROOT, now=now)
    manifest = native.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    originals = native.REPLAY._morning_raw(manifest, sorted(frames.race_date.unique()))
    plan = c.seal(
        {
            "purpose": "Contrast fixed candidate probability movements relative to signed training margin50 at every exact v16 stage. Same previously used 60 saved dirt races, signed 56 companion turf fields and original odds mutation.",
            "candidate_inputs": list(prior),
            "arms": list(ARMS),
            "native_versions": list(STAGES),
            "prev_release_sha": release["release_sha"],
            "activation_sha": activation["receipt_sha"],
            "signed_source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    segments, receipts = [], {}
    for stamp, cohort in frames.groupby("race_date", sort=True):
        clock = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        stage, receipts[stamp] = _trace_day(
            flat._order(cohort),
            date.fromisoformat(stamp),
            clock,
            originals[stamp],
            release,
            parent_release,
            now,
        )
        segments.append(stage)
        print(
            stamp,
            "original production stage trace and price mutation matched",
            flush=True,
        )
    content = flat._order(pd.concat(segments, ignore_index=True))
    dirt = _check_endpoints(content, known)
    c.require(dirt.race_id.nunique() == 60, "GOAL_CORRECTION_TRACE_DIRT_COHORT")
    for arm in ARMS:
        terminal = dirt[[f"{STAGES[-1]}__{arm}__{head}" for head in HEADS]].to_numpy(
            float
        )
        for stage in STAGES[-4:-1]:
            compared = dirt[[f"{stage}__{arm}__{head}" for head in HEADS]].to_numpy(
                float
            )
            np.testing.assert_array_equal(terminal, compared)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "probabilities_sha": c.file_sha(
                    store.write_parquet("stages.parquet", dirt)
                ),
                "races": int(dirt.race_id.nunique()),
                "source": receipts,
                "paid_place_stage_changes": _losses(dirt),
                "same_day_jra_odds_mutation_bitwise_all_stages": True,
                "independent_test_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
