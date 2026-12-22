"""Replay flat availability candidates through the exact signed v16 corrections."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_three_arm_native as graph
from . import stable_goal_availability_train as training
from . import stable_history_recovery_replay as recovered
from . import stable_turf_v4_history_repair_diagnostics as turf_witness

c, flat, publisher, serving = graph.c, graph.flat, graph.publisher, graph.serving
KEYS, HEADS, LABELS = training.KEYS, training.HEADS, training.LABELS
ARMS, OUT = training.ARMS, training.OUT
PUBLIC, V4 = "native_v16", "registered_v4"
REPLAY = graph.support.shadow.native.replay


def _last_fold(store, pins):
    read = flat.production._doc
    plan = read(store.root / training.FIT_REGISTRATION, "registration_sha", pins)
    anchor = plan["folds"][-1]["anchor"]
    report = read(store.root / f"folds/{anchor}/receipt.json", "fold_sha", pins)
    c.require(
        report["registration_sha"] == plan["registration_sha"]
        and report["original_morning_price_invariance_verified"],
        "GOAL_AVAILABILITY_REPLAY_REGISTRATION",
    )
    frames = []
    for side, track in training.SURFACES.items():
        item = report["outputs"][f"{side}_original_morning"]
        frame = flat.production._table(store.root / item["path"], item["sha256"], pins)
        frames.append(frame.assign(track_code=track))
    return flat._order(pd.concat(frames, ignore_index=True)), report


def _witnesses(pins):
    read, table = flat.production._doc, flat.production._table
    history = read(recovered.OUT / "report.json", "report_sha", pins)
    benchmark = {
        stage: table(recovered.OUT / filename, history["files"][filename], pins)
        for stage, filename in (
            ("raw", "recovered-base.parquet"),
            ("corrected", "recovered-served.parquet"),
        )
    }
    comparison = read(turf_witness.OUT / "report.json", "report_sha", pins)
    name = "matched-runners.parquet"
    turf = table(turf_witness.OUT / name, comparison["files"][name], pins)
    return history, benchmark, turf


def _verify_snapshot(root, day, ids, release, parent, cutoff):
    return {rid: graph._proof(root, day, rid, release, parent, cutoff) for rid in ids}


def _assert_witness(actual, expected):
    pd.testing.assert_frame_equal(
        actual[KEYS], expected[KEYS], check_exact=True, check_dtype=False
    )
    pd.testing.assert_frame_equal(actual[HEADS], expected[HEADS], check_exact=True)


def _day(rows, day, clock, members, release, parent, now, *, arms=ARMS):
    rows = flat._order(rows)
    keys = rows[KEYS]
    outputs, base_raw, receipts = {}, {}, {}
    native_predict = publisher._predict

    def replace(native_rows, spec, model, sizes):
        pd.testing.assert_frame_equal(
            native_rows[KEYS].reset_index(drop=True),
            keys.reset_index(drop=True),
            check_dtype=False,
        )
        if arm == PUBLIC:
            probability = native_predict(native_rows, spec, model, sizes)
        else:
            probability = rows[[f"{arm}_{name}" for name in HEADS]].to_numpy(float)
        base_raw[arm] = keys.assign(**dict(zip(HEADS, probability.T, strict=True)))
        return probability

    with TemporaryDirectory(prefix="stable-availability-v16-replay-") as temporary:
        root = Path(temporary).resolve()
        with patch.object(publisher, "_predict", side_effect=replace):
            for arm in (PUBLIC, *arms):
                regular, _ = REPLAY._replay_day(
                    "flat", root / arm, members, day, keys, clock, now, release, parent
                )
                changed, _ = REPLAY._replay_day(
                    "flat",
                    root / f"{arm}_odds",
                    members,
                    day,
                    keys,
                    clock,
                    now,
                    release,
                    parent,
                    mutate=True,
                )
                pd.testing.assert_frame_equal(regular, changed, check_exact=True)
                outputs[arm] = flat._join(keys, regular, HEADS)
                if arm == PUBLIC:
                    receipts = _verify_snapshot(
                        root / arm, day, rows.race_id.unique(), release, parent, clock
                    )
                for name in (arm, f"{arm}_odds"):
                    c.require(
                        _verify_snapshot(
                            root / name,
                            day,
                            rows.race_id.unique(),
                            release,
                            parent,
                            clock,
                        )
                        == receipts,
                        "GOAL_AVAILABILITY_NATIVE_INPUT_CHANGED",
                    )
    return base_raw, outputs, receipts


def _scoring(rows, stage, turf):
    summary = {}
    for side, track in training.SURFACES.items():
        data = rows.loc[rows.track_code.eq(track), [*KEYS, *LABELS]].copy()
        for arm in (PUBLIC, *ARMS):
            for head in HEADS:
                data[f"{arm}_{head}"] = rows.loc[
                    rows.track_code.eq(track), f"{stage}_{arm}_{head}"
                ].to_numpy()
        comparisons = {
            "against_training_incumbent": training.measure(data),
            "against_public_v16": training.measure(data, reference=PUBLIC, arms=ARMS),
        }
        if side == "turf":
            names = {f"repaired_{stage}_v4_{head}": f"{V4}_{head}" for head in HEADS}
            match = flat._join(data, turf.rename(columns=names), names.values())
            comparisons["against_training_v4"] = training.measure(
                match, reference=V4, arms=ARMS
            )
        summary[side] = comparisons
    return summary


@threadpool_limits.wrap(limits=1)
def run(output, days=None):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, publisher.__file__, serving.__file__, REPLAY.__file__)
    }
    rows, last_fold = _last_fold(store, pins)
    history, reference, turf = _witnesses(pins)
    release, receipt = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        history["active_graph"] == release["release_sha"]
        and parent["release_sha"] == release["turf_connection_release_sha"],
        "GOAL_AVAILABILITY_REPLAY_GRAPH",
    )
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    registration = c.seal(
        {
            "release_sha": release["release_sha"],
            "activation_receipt_sha": receipt["receipt_sha"],
            "last_fold_sha": last_fold["fold_sha"],
            "source_pins": pins,
            "evaluation_days_reused": sorted(rows.race_date.unique()),
            "rules": "Existing v16 graph, signed repaired history, identical saved morning inputs, same field keys; JRA target win and place quotes perturbed separately for each arm.",
        },
        "registration_sha",
    )
    store.write_json("native-daily-registration.json", registration)

    receipts = {}
    all_days = set(rows.race_date)
    selected = all_days if days is None else set(days)
    c.require(bool(selected) and selected <= all_days, "GOAL_AVAILABILITY_REPLAY_DAYS")
    for stamp, target in rows.groupby("race_date", sort=True):
        daily = f"native-days/{stamp}"
        receipt_path = store.root / daily / "receipt.json"
        if receipt_path.exists():
            item = flat.production._doc(receipt_path, "receipt_sha", pins)
            c.require(
                item["registration_sha"] == registration["registration_sha"],
                "GOAL_AVAILABILITY_REPLAY_STALE_DAY",
            )
            receipts[stamp] = item
            continue
        if stamp not in selected:
            continue
        clock = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, source = _day(
            target,
            date.fromisoformat(stamp),
            clock,
            originals[stamp],
            release,
            parent,
            now,
        )
        table = target[[*KEYS, *LABELS, "track_code"]].reset_index(drop=True)
        for stage, forecasts in (("raw", raw), ("corrected", corrected)):
            for arm, frame in forecasts.items():
                vector = flat._join(table[KEYS], frame, HEADS)
                if arm == PUBLIC:
                    expected = flat._join(table[KEYS], reference[stage], HEADS)
                    _assert_witness(vector, expected)
                for head in HEADS:
                    table[f"{stage}_{arm}_{head}"] = vector[head].to_numpy()
        written = store.write_parquet(f"{daily}/predictions.parquet", table)
        item = c.seal(
            {
                "date": stamp,
                "registration_sha": registration["registration_sha"],
                "races": int(table.race_id.nunique()),
                "predictions_sha": c.file_sha(written),
                "source": source,
                "same_day_odds_mutation_bitwise": True,
            },
            "receipt_sha",
        )
        store.write_json(f"{daily}/receipt.json", item)
        receipts[stamp] = item
        print(
            stamp,
            table.race_id.nunique(),
            "exact native replays and quote tests passed",
            flush=True,
        )

    if set(receipts) != all_days:
        return sorted(receipts)
    frames = [
        flat.production._table(
            store.root / f"native-days/{date}/predictions.parquet",
            receipt["predictions_sha"],
            pins,
        )
        for date, receipt in sorted(receipts.items())
    ]
    combined = flat._order(pd.concat(frames, ignore_index=True))
    pd.testing.assert_frame_equal(combined[KEYS], rows[KEYS], check_dtype=False)
    path = store.write_parquet("native-predictions.parquet", combined)
    return store.write_json(
        "native-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "native_prediction_sha": c.file_sha(path),
                "native_input_receipts": receipts,
                "raw": _scoring(combined, "raw", turf),
                "corrected": _scoring(combined, "corrected", turf),
                "same_day_odds_mutation_bitwise": True,
                "same_race_keys_before_and_after_correction": True,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--day", action="append")
    args = parser.parse_args()
    print(run(args.output, args.day), flush=True)
