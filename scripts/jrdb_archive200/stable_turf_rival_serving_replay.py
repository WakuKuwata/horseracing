"""Replay the native v16 flat publisher with turf-only rival foundation forecasts."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_foundation_serving_replay as stack
from . import stable_flat_rival_base_study as rival

c, p, flat = stack.c, stack.p, stack.flat
KEYS, HEADS = stack.KEYS, stack.HEADS
publisher, serving, replay = stack.publisher, stack.serving, stack.replay
ARMS = ("all_rival_and_pace", "both_rival_sources")
OUT = flat.production.ROOT / "stable-turf-rival-serving-replay-20261203-v1"


def _load_candidates(pins):
    source = rival.OUT
    read = flat.production._doc
    registered = read(source / "registration.json", "registration_sha", pins)
    selection = read(source / "selection.json", "selection_sha", pins)
    report = read(source / "report.json", "report_sha", pins)
    c.require(
        registered["registration_sha"]
        == selection["registration_sha"]
        == report["registration_sha"]
        and selection["selection_sha"] == report["selection_sha"]
        and registered["same_day_jra_odds_used"] is False
        and report["same_day_odds_mutation_invariance"] is True,
        "TURF_RIVAL_REPLAY_STUDY",
    )
    candidates = {}
    for arm in ARMS:
        files = report["fits"][stack.ANCHOR][arm]
        by_name = {
            Path(name).name: flat._checked_file(source / name, sha, pins)
            for name, sha in files.items()
        }
        spec = c.read(by_name["model-inputs.json"])
        c.require(
            spec["numeric"][-len(rival.ARMS[arm]) :] == rival.ARMS[arm],
            "TURF_RIVAL_REPLAY_FEATURES",
        )
        model = lgb.Booster(model_file=str(by_name["model.txt"]))
        name = f"predictions/{arm}-morning.parquet"
        expected = flat.production._table(
            source / name, report["prediction_sha"][name], pins
        )
        candidates[arm] = model, spec, expected
    return candidates, report


def _run_day(day, cutoff, sandbox, originals, wanted, timing, candidates, source_proof):
    original_history, original_predict = (
        publisher._history_with_form,
        publisher._predict,
    )
    available_form = None
    projections = {}
    result = {}

    def history(*args, **kwargs):
        nonlocal available_form
        rows, evidence, previous, available_form = original_history(*args, **kwargs)
        c.require(evidence == source_proof, "TURF_RIVAL_REPLAY_FORM_RECEIPTS")
        return rows, evidence, previous, available_form

    def forecast(arm, rows, spec, model, sizes):
        incumbent = original_predict(rows, spec, model, sizes)
        if arm == "v16":
            return incumbent
        c.require(available_form is not None, "TURF_RIVAL_REPLAY_FORM_MISSING")
        turf = rows.track_code.eq(1).to_numpy(dtype=bool)
        c.require(turf.any(), "TURF_RIVAL_REPLAY_TURF_MISSING")
        # Use the same full-field cards and signed D-7 form as the original publisher.
        # The cache is safe across this day's arms since every call rebuilds the same inputs.
        if not projections:
            known = available_form.loc[
                available_form.race_date.between(
                    (day - timedelta(days=600)).isoformat(),
                    (day - timedelta(days=rival.LAG)).isoformat(),
                )
            ]
            clocks = stack._clock_rows(rows, sizes, available_form, day)
            inputs = rival._project(clocks.loc[turf].copy(), known)
            projections["inputs"] = inputs
        inputs = projections["inputs"]
        pd.testing.assert_frame_equal(
            inputs[KEYS].reset_index(drop=True),
            rows.loc[turf, KEYS].reset_index(drop=True),
            check_dtype=False,
        )
        candidate_model, candidate_spec, expected = candidates[arm]
        values = flat._predict(candidate_model, inputs, candidate_spec)[HEADS].to_numpy(
            float
        )
        target = flat._join(rows.loc[turf, KEYS], expected, HEADS)[HEADS].to_numpy(
            float
        )
        np.testing.assert_allclose(values, target, atol=2e-12, rtol=0)
        mutated = inputs.assign(
            win_odds=842.0,
            place_odds=4.2,
            odds10_win=111,
            place_low=2.1,
            place_high=222.0,
        )
        np.testing.assert_array_equal(
            values,
            flat._predict(candidate_model, mutated, candidate_spec)[HEADS].to_numpy(
                float
            ),
        )
        incumbent[turf] = values
        return incumbent

    for arm in ("v16", *candidates):
        with (
            patch.object(publisher, "_history_with_form", side_effect=history),
            patch.object(
                publisher,
                "_predict",
                side_effect=lambda rows, spec, model, sizes: forecast(
                    arm, rows, spec, model, sizes
                ),
            ),
        ):
            now, active, parent = timing
            args = (
                "flat",
                sandbox / arm,
                originals,
                day,
                wanted,
                cutoff,
                now,
                active,
                parent,
            )
            frame, _ = replay._replay_day(*args)
            result[arm] = flat._join(wanted, frame, HEADS)
            for rid in wanted.race_id.unique():
                stack.deployed._verify_proof(
                    sandbox / arm, day, rid, active, parent, cutoff
                )
            if day == date(2026, 11, 21):
                # Recompute from the altered cards instead of reusing unmodified projections.
                projections.clear()
                frame_mutated, _ = replay._replay_day(
                    "flat", sandbox / (arm + "-mutated"), *args[2:], mutate=True
                )
                pd.testing.assert_frame_equal(frame_mutated, frame, check_exact=True)
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(path): c.file_sha(path)
        for path in (
            Path(__file__).resolve(),
            *(
                Path(module.__file__).resolve()
                for module in (rival, stack, publisher, serving, replay, stack.deployed)
            ),
        )
    }
    active, controls = flat.production.load(pins)
    candidates, study = _load_candidates(pins)
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "TURF_RIVAL_REPLAY_PARENT",
    )
    base = pd.concat([morning for _, morning in controls.values()])
    days = sorted(base.race_date.unique())
    originals = replay._morning_raw(manifest, days)
    registered = c.seal(
        {
            "input_sha": pins,
            "active_control": active,
            "study_report_sha": study["report_sha"],
            "arms": list(candidates),
            "selection": "frozen before native publisher replay",
            "method": "Native publisher on saved official morning cards. Replace foundation on turf only in memory. Original downstream rules and coefficients.",
            "saved_morning_days": days,
            "same_day_jra_odds_prediction_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    all_predictions = {arm: [] for arm in ("v16", *candidates)}
    with TemporaryDirectory(prefix="turf-rival-serving-") as scratch:
        sandbox = Path(scratch).resolve()
        for stamp in days:
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            wanted = flat._order(base.loc[base.race_date.eq(stamp), KEYS])
            predictions = _run_day(
                day,
                cutoff,
                sandbox,
                originals[stamp],
                wanted,
                (now, active, parent),
                candidates,
                study["saved_morning_source_receipts"]["turf"][stamp]["formal_sed"],
            )
            for arm, frame in predictions.items():
                all_predictions[arm].append(frame)
            print(stamp, len(wanted), flush=True)
    combined = {
        arm: pd.concat(parts, ignore_index=True)
        for arm, parts in all_predictions.items()
    }
    result = {}
    for side, (_, morning) in controls.items():
        panel = p.Panel(morning)
        incumbent = flat._join(panel.rows[KEYS], combined["v16"], HEADS)[
            HEADS
        ].to_numpy(float)
        np.testing.assert_allclose(incumbent, panel.p, atol=2e-12, rtol=0)
        result[side] = {}
        for arm in candidates:
            values = flat._join(panel.rows[KEYS], combined[arm], HEADS)[HEADS].to_numpy(
                float
            )
            panel.check(values)
            if side == "dirt":
                np.testing.assert_array_equal(values, incumbent)
            events = flat.comparison._vector_scores(panel, values)
            result[side][arm] = flat.comparison._summary(
                {"morning": (panel.base, events, panel.days)}, ["morning"]
            )
    for name, sha in pins.items():
        c.require(c.file_sha(Path(name)) == sha, "TURF_RIVAL_REPLAY_PIN_CHANGED")
    hashes = {
        arm: c.file_sha(store.write_parquet(f"{arm}.parquet", frame))
        for arm, frame in combined.items()
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "saved_morning": result,
                "turf_all_three_improved_against_v16": [
                    arm
                    for arm in candidates
                    if result["turf"][arm]["all_three_improved"]
                ],
                "dirt_unchanged_bitwise": True,
                "signed_v16_control_reproduced": True,
                "turf_candidate_base_matched_signed_study": True,
                "same_day_odds_mutation_invariant": True,
                "vector_sha": hashes,
                "mode": "offline scratch replay; no production release or serving writes",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
