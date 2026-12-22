"""Compare three frozen dirt foundations through the same repaired production graph."""

from __future__ import annotations

import argparse
import re
from datetime import UTC, date, datetime
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_context_factorial as support
from . import stable_history_recovery_replay as history

flat, c, KEYS, HEADS = support.flat, support.c, support.KEYS, support.HEADS
publisher, serving = support.publisher, support.serving
OUT = support.OUT.with_name("stable-dirt-three-arm-native-20261204-v1")
PUBLIC = "native_v16"
ALIAS = dict(zip(("p_win", "p_top2", "p_top3"), HEADS, strict=True))


def _data(manifest_path, pins):
    read, table = flat.production._doc, flat.production._table
    manifest = read(manifest_path, "manifest_sha", pins)
    training = read(
        manifest_path.parent.parent / "registration.json", "registration_sha", pins
    )
    arms = manifest["arms"]
    c.require(
        len(arms) == 3
        and all(re.fullmatch(r"[a-z][a-z0-9_]{0,39}", key) for key in arms)
        and PUBLIC not in arms
        and manifest["baseline_arm"] in arms
        and manifest.get("same_day_jra_odds_in_foundation") is False
        and manifest.get("same_day_odds_mutation_bitwise") is True
        and manifest["registration_sha"] == training["registration_sha"]
        and set(training["comparison_arms"]) == set(arms)
        and training["same_day_jra_odds_in_predictors"] is False,
        "DIRT_THREE_ARM_CONTRACT",
    )
    source = support.study.OUT / "inputs"
    signed = read(source / "report.json", "report_sha", pins)
    target = flat._order(
        table(source / "morning.parquet", signed["races"]["morning"]["sha256"], pins)
    )
    c.require(
        target.race_id.nunique() == manifest["races"] == 60
        and not target.duplicated(KEYS).any(),
        "DIRT_THREE_ARM_SAVED_MORNING_COVERAGE",
    )
    cohort = support.study.old.Cohort(target)
    rows = {}
    for name, artifact in arms.items():
        path = (manifest_path.parent / artifact["path"]).resolve()
        data = table(path, artifact["sha256"], pins)
        if not set(HEADS) <= set(data.columns):
            data = data.rename(columns=ALIAS)
        data = flat._order(data[KEYS + HEADS])
        pd.testing.assert_frame_equal(data[KEYS], target[KEYS], check_dtype=False)
        flat.p.Panel.check(cohort, data[HEADS].to_numpy(float))
        rows[name] = data
    return manifest, target, rows, cohort


def _proof(root, day, race, release, parent, cutoff):
    support.shadow.native.deployed._verify_proof(
        root, day, race, release, parent, cutoff
    )
    path = serving.forecast_path(root, day, race, model=release["model_version"])
    value = c.sealed(c.read(path), "forecast_sha")
    proof = c.sealed(
        c.read(path.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha"
    )
    keys = (
        "as_of",
        "release_sha",
        "morning",
        "target_market_prices_used",
        "previous_runs_sha",
        "recent_formal_sed",
        "recovered_prior_results",
        "recent_card_collections",
    )
    return {key: proof[key] for key in keys if key in proof}


def _correct(day, cutoff, original, wanted, field, turf, vectors, release, parent, now):
    replay = support.shadow.native.replay._replay_day
    arguments = original, day, wanted, cutoff, now, release, parent
    original_predict = publisher._predict
    corrected, published_raw = {}, None

    def capture(rows, spec, model, sizes):
        nonlocal published_raw
        probability = original_predict(rows, spec, model, sizes)
        selected = rows.track_code.eq(2).to_numpy(dtype=bool)
        keys = rows.loc[selected, KEYS].reset_index(drop=True)
        pd.testing.assert_frame_equal(keys, field[KEYS], check_dtype=False)
        published_raw = keys.assign(
            **dict(zip(HEADS, probability[selected].T, strict=True))
        )
        return probability

    def substitute(rows, spec, model, sizes):
        probability = original_predict(rows, spec, model, sizes)
        selected = rows.track_code.eq(2).to_numpy(dtype=bool)
        dirt = rows.loc[selected, KEYS].reset_index(drop=True)
        pd.testing.assert_frame_equal(dirt, field[KEYS], check_dtype=False)
        probability[selected] = flat._join(dirt, vectors[arm], HEADS)[HEADS].to_numpy(
            float
        )
        return probability

    with TemporaryDirectory(prefix="dirt-three-arm-native-") as temporary:
        scratch = Path(temporary).resolve()
        with patch.object(publisher, "_predict", side_effect=capture):
            public, _ = replay("flat", scratch / PUBLIC, *arguments)
        proofs = {
            rid: _proof(scratch / PUBLIC, day, rid, release, parent, cutoff)
            for rid in field.race_id.unique()
        }
        with patch.object(publisher, "_predict", side_effect=substitute):
            for arm in vectors:
                output, _ = replay("flat", scratch / f"{arm}_normal", *arguments)
                mutated, _ = replay(
                    "flat", scratch / f"{arm}_price_test", *arguments, mutate=True
                )
                pd.testing.assert_frame_equal(output, mutated, check_exact=True)
                pd.testing.assert_frame_equal(
                    flat._join(turf, public, HEADS),
                    flat._join(turf, output, HEADS),
                    check_exact=True,
                )
                for rid, receipt in proofs.items():
                    for suffix in ("normal", "price_test"):
                        c.require(
                            _proof(
                                scratch / f"{arm}_{suffix}",
                                day,
                                rid,
                                release,
                                parent,
                                cutoff,
                            )
                            == receipt,
                            "DIRT_THREE_ARM_CORRECTION_INPUT_DRIFT",
                        )
                corrected[arm] = flat._join(field[KEYS], output, HEADS)
                print(
                    day, arm, "published shadow and odds-mutation verified", flush=True
                )
    return corrected, flat._join(field[KEYS], public, HEADS), published_raw, proofs


def _metrics(target, table, arms, baseline, cohort):
    def probability(label, stage):
        return table[[f"{label}_{stage}_{head}" for head in HEADS]].to_numpy(float)

    def compare(first, second, stage):
        return support._readout(
            cohort, probability(first, stage), probability(second, stage)
        )

    ordered = [baseline, *(arm for arm in arms if arm != baseline)]
    for arm in (*ordered, PUBLIC):
        for stage in ("raw", "corrected"):
            flat.p.Panel.check(cohort, probability(arm, stage))
    return {
        "races": int(target.race_id.nunique()),
        "runner_rows": len(target),
        "same_graph_pairwise": {
            stage: {
                f"{second}_vs_{first}": compare(first, second, stage)
                for first, second in combinations(ordered, 2)
            }
            for stage in ("raw", "corrected")
        },
        "against_native_v16": {
            stage: {arm: compare(PUBLIC, arm, stage) for arm in ordered}
            for stage in ("raw", "corrected")
        },
        "correction_effect": {
            arm: support._readout(
                cohort, probability(arm, "raw"), probability(arm, "corrected")
            )
            for arm in (*ordered, PUBLIC)
        },
    }


def _native_arms(vectors, baseline):
    representatives, aliases = {}, {}
    ordered = [baseline, *(name for name in vectors if name != baseline)]
    for name in ordered:
        frame = vectors[name]
        bits = frame[HEADS].to_numpy(np.float64).view(np.uint64)
        equivalent = next(
            (
                arm
                for arm, current in representatives.items()
                if np.array_equal(
                    bits, current[HEADS].to_numpy(np.float64).view(np.uint64)
                )
            ),
            name,
        )
        if equivalent == name:
            representatives[name] = frame
        else:
            pd.testing.assert_frame_equal(
                frame[KEYS],
                representatives[equivalent][KEYS],
                check_dtype=False,
                check_exact=True,
            )
            aliases[name] = equivalent
    return representatives, aliases


@threadpool_limits.wrap(limits=1)
def run(manifest_path, output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (
            __file__,
            support.__file__,
            history.__file__,
            publisher.__file__,
            serving.__file__,
            publisher.history_sources.__file__,
            support.shadow.native.replay.__file__,
        )
    }
    manifest, target, vectors, cohort = _data(manifest_path.resolve(), pins)
    representative, equivalent = _native_arms(vectors, manifest["baseline_arm"])
    read, table = flat.production._doc, flat.production._table
    audited = read(history.OUT / "report.json", "report_sha", pins)
    control = {
        role: table(history.OUT / name, audited["files"][name], pins)
        for role, name in (
            ("base", "recovered-base.parquet"),
            ("served", "recovered-served.parquet"),
        )
    }
    companion = control["served"].loc[
        ~control["served"].race_id.isin(target.race_id), KEYS
    ]
    c.require(companion.race_id.nunique() == 57, "DIRT_THREE_ARM_COMPANION_FIELDS")
    release, active = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        release["model_version"] == serving.TURF_CLOCK_PROFILE_MODEL
        and parent["release_sha"] == release["turf_connection_release_sha"]
        and audited["active_graph"] == release["release_sha"],
        "DIRT_THREE_ARM_RELEASE_BINDING",
    )
    source = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    days = sorted(target.race_date.unique())
    captured = support.shadow.native.replay._morning_raw(source, days)
    registration = c.seal(
        {
            "input_files": pins,
            "arm_manifest_sha": manifest["manifest_sha"],
            "training_registration_sha": manifest["registration_sha"],
            "baseline_arm": manifest["baseline_arm"],
            "identical_arm_replay_aliases": equivalent,
            "native_history_replay_sha": audited["report_sha"],
            "native_release_sha": release["release_sha"],
            "native_activation_receipt_sha": active["receipt_sha"],
            "previously_used_saved_days": days,
            "same_day_jra_odds_enter_foundations_per_artifact_contract": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    outputs, bound_inputs = [], {}
    for stamp, field in target.groupby("race_date", sort=True):
        field = field.reset_index(drop=True)
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(source["days"][stamp]["cutoff"])
        turf = companion.loc[companion.race_date.eq(stamp)]
        wanted = flat._order(pd.concat([field[KEYS], turf], ignore_index=True))
        corrected, public, raw, proofs = _correct(
            day,
            cutoff,
            captured[stamp],
            wanted,
            field,
            turf,
            representative,
            release,
            parent,
            now,
        )
        references = audited["acquisition_proofs"][stamp]["recovered"]
        rank = [ref for ref in references if ref.get("history_role")]
        formal = [ref for ref in references if not ref.get("history_role")]
        c.require(
            all(
                item.get("recovered_prior_results", []) == rank
                and item["recent_formal_sed"] == formal
                and item["target_market_prices_used"] is False
                for item in proofs.values()
            ),
            "DIRT_THREE_ARM_REPAIRED_HISTORY_DRIFT",
        )
        for frame, role in ((raw, "base"), (public, "served")):
            pd.testing.assert_frame_equal(
                frame,
                flat._join(field[KEYS], control[role], HEADS),
                check_exact=True,
                check_dtype=False,
            )
        frames = {
            "raw": {**vectors, PUBLIC: raw},
            "corrected": {
                **corrected,
                **{arm: corrected[other] for arm, other in equivalent.items()},
                PUBLIC: public,
            },
        }
        result = field[KEYS].copy()
        for stage, sources in frames.items():
            for arm, vector in sources.items():
                aligned = flat._join(field[KEYS], vector, HEADS)
                for head in HEADS:
                    result[f"{arm}_{stage}_{head}"] = aligned[head]
        outputs.append(result)
        bound_inputs[stamp] = proofs
    c.require(
        all(c.file_sha(path) == digest for path, digest in pins.items()),
        "DIRT_THREE_ARM_INPUT_CHANGED_DURING_REPLAY",
    )
    data = flat._order(pd.concat(outputs, ignore_index=True))
    report = _metrics(target, data, vectors, manifest["baseline_arm"], cohort)
    tape = store.write_parquet("matched-predictions.parquet", data)
    return store.write_json(
        "report.json",
        c.seal(
            {
                **report,
                "registration_sha": registration["registration_sha"],
                "bound_correction_inputs": bound_inputs,
                "arm_replays_executed": list(representative),
                "identical_arm_replay_aliases": equivalent,
                "turf_companions_unchanged_bitwise": True,
                "all_three_arms_foundation_market_mutation_bitwise_in_input_receipt": True,
                "all_three_arms_native_market_mutation_bitwise": True,
                "independent_repaired_native_control_bitwise": True,
                "same_saved_morning_dates_reused": True,
                "scope": "Frozen dirt raw forecasts enter the actual repaired native publisher at the foundation boundary. All other conditions use the same signed original 09:00 full fields.",
                "serving_changed": False,
                "files": {tape.name: c.file_sha(tape)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.manifest, args.output), flush=True)
