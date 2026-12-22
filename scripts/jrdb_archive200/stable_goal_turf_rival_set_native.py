"""Replay the fixed turf opponent-set fits through the actual repaired v16 graph."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_rival_set as training
from . import stable_history_recovery_replay as repaired
from . import stable_turf_v4_history_repair_diagnostics as witness

v4, c, flat, study = training.v4, training.c, training.flat, training.study
native = v4.native
KEYS, HEADS, LABELS = training.KEYS, training.HEADS, training.LABELS
OUT, ARMS = training.OUT, training.ARMS
ANCHOR = "2026-07-01"


def _compare(rows, columns):
    evaluator = study.Scores(rows)
    events = {
        arm: evaluator.events(
            rows[[f"{label}_{head}" for head in HEADS]].to_numpy(float)
        )
        for arm, label in columns.items()
    }
    return {
        f"{arm}_vs_{base}": evaluator.compare(events[base], events[arm], intervals=True)
        for base in ("v4", "v16", "own_form")
        for arm in ARMS
        if base != arm
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (__file__, training.__file__, native.__file__, repaired.__file__)
    }
    fit = read(store.root / "raw-report.json", "report_sha", pins)
    plan = read(store.root / "registration.json", "registration_sha", pins)
    c.require(
        plan["registration_sha"] == fit["registration_sha"]
        and fit["real_refits"] == 2 * len(plan["folds"]),
        "GOAL_TURF_SET_NATIVE_FIT",
    )
    coeff = flat._checked_file(
        store.root / "weights.json", fit["files"]["weights.json"], pins
    )
    prepared = c.read(coeff)
    models = {
        arm: np.asarray(prepared[arm][ANCHOR]["weights"], dtype=float) for arm in ARMS
    }
    training_tape = flat.production._table(
        store.root / "raw-predictions.parquet",
        fit["files"]["raw-predictions.parquet"],
        pins,
    )
    targets = training_tape.loc[
        training_tape.source.eq("saved_morning_original"), [*KEYS, *LABELS]
    ]
    c.require(targets.race_id.nunique() == 57, "GOAL_TURF_SET_NATIVE_CENSUS")

    bundle = v4.train.OUTPUT / v4.FIRST / v4.policy()["id"]
    prior = read(bundle / "report.json", "report_sha", pins)
    c.require(prior["report_sha"] == plan["v4_training_sha"], "GOAL_TURF_SET_NATIVE_V4")
    flat._checked_file(bundle / "layers.json", prior["coefficients_sha"], pins)
    known_ref = read(witness.OUT / "report.json", "report_sha", pins)
    known = flat.production._table(
        witness.OUT / "matched-runners.parquet",
        known_ref["files"]["matched-runners.parquet"],
        pins,
    )
    known_history = read(repaired.OUT / "report.json", "report_sha", pins)
    raw_public_ref = flat.production._table(
        repaired.OUT / "recovered-base.parquet",
        known_history["files"]["recovered-base.parquet"],
        pins,
    )
    active, controls = flat.production.load(pins)
    c.require(
        active["release_sha"] == known_history["active_graph"],
        "GOAL_TURF_SET_NATIVE_V16",
    )
    archive = witness.history.Archive(pins)
    dates = sorted(targets.race_date.unique())
    reg = c.seal(
        {
            "raw_report_sha": fit["report_sha"],
            "board_sha": plan["registration_sha"],
            "pins": pins,
            "actual_release_sha": active["release_sha"],
            "saved_days": dates,
            "archived_edition": "No counterfactual inputs. Reuse verified original cards and full-field repaired history from the active publisher.",
        },
        "registration_sha",
    )
    store.write_json("native-registration.json", reg)

    recordings, receipts = [], {}
    now = datetime.now(UTC)
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(archive.morning["days"][stamp]["cutoff"])
        expected = flat._order(targets.loc[targets.race_date.eq(stamp)])
        card_raw, form, edition = archive.project(day, expected[KEYS])
        c.require(edition == "saved_morning_original", "GOAL_TURF_SET_NATIVE_EDITION")
        sizes = flat.refinement.odds.sizes_from_ids(card_raw.race_id.to_numpy())
        card = flat._order(native._projection(card_raw, sizes, form, day))
        pd.testing.assert_frame_equal(card[KEYS], expected[KEYS], check_dtype=False)
        reference = v4.predict(card, bundle)[HEADS].to_numpy(float)
        pred = {arm: training.apply(card, reference, arm, models[arm]) for arm in ARMS}
        changed = card.assign(**training.ODDS_PROBE)
        no_prices = v4.predict(changed, bundle)[HEADS].to_numpy(float)
        np.testing.assert_array_equal(reference, no_prices)
        for arm in ARMS:
            np.testing.assert_array_equal(
                pred[arm], training.apply(changed, no_prices, arm, models[arm])
            )
        raw = expected[KEYS].assign(**dict(zip(HEADS, reference.T, strict=True)))

        turf_witness = flat._join(
            expected[KEYS],
            known,
            [
                f"repaired_{model}_{head}"
                for model in ("raw_v4", "corrected_v4", "public_v16")
                for head in HEADS
            ],
        )
        np.testing.assert_allclose(
            reference,
            turf_witness[[f"repaired_raw_v4_{head}" for head in HEADS]],
            rtol=0,
            atol=2e-12,
        )
        recorded = expected.assign(
            **{f"raw_v4_{name}": reference[:, i] for i, name in enumerate(HEADS)}
        )
        raw_public = flat._join(expected[KEYS], raw_public_ref, HEADS)
        recorded = recorded.assign(
            **{f"raw_v16_{name}": raw_public[name] for name in HEADS}
        )
        dirt = controls["dirt"][1]
        dirt = dirt.loc[dirt.race_date.eq(stamp), KEYS].assign(track_code=2)
        receipts[stamp] = {}
        for arm in ARMS:
            forecast = pd.concat(
                (
                    raw.assign(
                        track_code=1,
                        **{
                            f"candidate_{name}": pred[arm][:, i]
                            for i, name in enumerate(HEADS)
                        },
                    ),
                    dirt,
                ),
                ignore_index=True,
            )

            def estimate(
                rows, history, field_sizes, publish_day, _layers, *, trial=arm
            ):
                rebuilt = flat._order(
                    native._projection(rows, field_sizes, history, publish_day)
                )
                base = v4.predict(rebuilt, bundle)[HEADS].to_numpy(float)
                return (
                    rebuilt[KEYS],
                    base,
                    training.apply(rebuilt, base, trial, models[trial]),
                )

            with patch.object(native, "_estimate", side_effect=estimate):
                result, refs = native._run_day(
                    day,
                    cutoff,
                    now,
                    archive.saved[stamp],
                    forecast,
                    {"release": active, "layers": []},
                    rehearsal=True,
                )
            c.require(
                refs == archive.traces[f"{day}/live_history"],
                "GOAL_TURF_SET_NATIVE_INPUT_DRIFT",
            )
            result = flat._join(
                expected[KEYS],
                result,
                [
                    f"{model}_{head}"
                    for model in ("v16", "v3", "campaign")
                    for head in HEADS
                ],
            )
            np.testing.assert_allclose(
                result[[f"v3_{head}" for head in HEADS]],
                turf_witness[[f"repaired_corrected_v4_{head}" for head in HEADS]],
                rtol=0,
                atol=2e-12,
            )
            np.testing.assert_array_equal(
                result[[f"v16_{head}" for head in HEADS]],
                turf_witness[[f"repaired_public_v16_{head}" for head in HEADS]],
            )
            recorded = recorded.assign(
                **{
                    f"raw_{arm}_{name}": pred[arm][:, i] for i, name in enumerate(HEADS)
                },
                **{
                    f"native_{arm}_{name}": result[f"campaign_{name}"] for name in HEADS
                },
                **{f"native_v4_{name}": result[f"v3_{name}"] for name in HEADS},
                **{f"native_v16_{name}": result[f"v16_{name}"] for name in HEADS},
            )
            receipts[stamp][arm] = refs
            print(
                stamp,
                arm,
                len(expected),
                "same protected v16 graph and odds invariance",
                flush=True,
            )
        recordings.append(recorded)
    joined = flat._order(pd.concat(recordings, ignore_index=True))
    raw_scores = _compare(
        joined, {name: f"raw_{name}" for name in ("v4", "v16", *ARMS)}
    )
    native_scores = _compare(
        joined, {name: f"native_{name}" for name in ("v4", "v16", *ARMS)}
    )
    prediction = store.write_parquet("native-predictions.parquet", joined)
    return store.write_json(
        "native-report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "evidence": receipts,
                "raw": raw_scores,
                "corrected": native_scores,
                "reused_original_morning_races": int(joined.race_id.nunique()),
                "new_final_evaluation_dates": [],
                "same_day_target_jra_odds_mutation_bitwise": True,
                "unmodified_dirt_forecasts_bitwise": True,
                "serving_changed": False,
                "files": {prediction.name: c.file_sha(prediction)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
