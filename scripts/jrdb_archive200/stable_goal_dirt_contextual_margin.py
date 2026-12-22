"""Refit dirt finish-margin weights relative to historical course and trip gaps."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-dirt-contextual-margin-20261205-v1")
ARMS = ("current", "contextual_margin")
GROUP_PRIOR = 125
RATIO_LIMITS = (0.65, 1.55)


def _course_trip(rows):
    band = np.searchsorted([1400, 1800], rows.distance, side="left")
    return pd.MultiIndex.from_arrays([rows.venue_code.to_numpy(), band])


def _gap_scales(rows, counts, starts):
    seconds = rows.training_finish_seconds.to_numpy(float, na_value=np.nan)
    clock = 1000 * seconds / rows.distance.to_numpy(float, na_value=np.nan)
    valid = (
        (clock >= 44)
        & (clock <= 96)
        & ~rows.training_result_incident.isin((3, 4, 5, 6)).to_numpy()
    )
    places = rows.finish_order.to_numpy(float, na_value=np.nan)
    selected = rows.iloc[starts]
    dirt = selected.track_code.eq(2).to_numpy()
    group = _course_trip(selected)
    times, seen = [], []
    for place in range(1, 5):
        member = valid & (places == place)
        times.append(np.add.reduceat(np.where(member, clock, 0), starts))
        seen.append(np.add.reduceat(member.astype(int), starts) == 1)
    evidence, scales = {}, []
    for stage, (first, second) in enumerate(zip(times, times[1:]), start=1):
        gap = second - first
        eligible = dirt & seen[stage - 1] & seen[stage] & (gap >= 0) & (gap <= 2)
        c.require(eligible.any(), "GOAL_DIRT_MARGIN_NO_TIMED_CUTOFF")
        reference = max(float(np.median(gap[eligible])), 0.05)
        summary = pd.Series(gap[eligible], index=group[eligible]).groupby(level=[0, 1])
        cells = summary.agg(["size", "median"])
        rates = (cells["size"] * cells["median"] + GROUP_PRIOR * reference) / (
            cells["size"] + GROUP_PRIOR
        )
        ratios = (rates / reference).clip(*RATIO_LIMITS)
        value = np.where(dirt, ratios.reindex(group).fillna(1).to_numpy(float), 1.0)
        scales.append(np.repeat(value, counts))
        evidence[str(stage)] = {
            "adjacent_valid_dirt_races": int(eligible.sum()),
            "reference_gap_seconds_per_km": reference,
            "cells": [
                {
                    "venue_code": str(venue),
                    "distance_band": int(band),
                    "races": int(cells.loc[(venue, band), "size"]),
                    "scale": float(ratio),
                }
                for (venue, band), ratio in ratios.items()
            ],
        }
    return scales, evidence


def _objective(frame):
    rank = flat.refinement.rank
    ranks, counts, starts, stages = rank._stage_layout(frame)
    scales, evidence = _gap_scales(frame, counts, starts)
    controls = parent.margin.ARMS[parent.adopted.MARGIN]
    c.require(controls["alpha"] == (0, 0, 0), "GOAL_DIRT_MARGIN_NONHARD_CONTROL")
    dirt = frame.track_code.eq(2).to_numpy()
    baseline = parent.margin._targets(frame, counts, starts, stages, controls)
    reweighted = []
    for i, ratio in enumerate(scales):
        risk, target, new_weight = parent.margin._targets(
            frame,
            counts,
            starts,
            stages,
            {**controls, "decay": controls["decay"] * ratio},
        )[i]
        old_risk, old_target, old_weight = baseline[i]
        np.testing.assert_array_equal(risk, old_risk)
        np.testing.assert_array_equal(target, old_target)
        weight = old_weight.copy()
        weight[dirt] = new_weight[dirt] * (
            old_weight[dirt].sum() / new_weight[dirt].sum()
        )
        reweighted.append((risk, target, weight))

    def fn(score, dataset):
        c.require(np.array_equal(ranks, dataset.get_label()), "GOAL_DIRT_MARGIN_ORDER")
        gradient, hessian = np.zeros_like(score), np.zeros_like(score)
        for risk, target, weight in reweighted:
            probability = rank._stage_prob(score, risk, counts, starts)
            gradient += weight * (probability - target)
            hessian += weight * probability * (1 - probability)
        return gradient, np.maximum(hessian, rank.race.PROFILE["hessian_floor"])

    return (ranks, fn), evidence


def _predict(rows, incumbent, alternative):
    baseline = parent.adopted._predict_blend(rows, incumbent, 2)
    candidate = parent.adopted._predict_blend(
        rows, {**incumbent, parent.adopted.MARGIN: alternative}, 2
    )
    pd.testing.assert_frame_equal(baseline[KEYS], candidate[KEYS], check_dtype=False)
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": table[head].to_numpy()
            for arm, table in zip(ARMS, (baseline, candidate), strict=True)
            for head in HEADS
        }
    )


def _load(source, name, pins):
    path = f"{name}.parquet"
    return flat.production._table(fitting.OUT / path, source["files"][path], pins)


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, replay.__file__, parent.margin.__file__)
    }
    read = flat.production._doc
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    teachers = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = read(teachers.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teachers, release["files"][teachers.name], pins)
    original = parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    plan = c.seal(
        {
            "hypothesis": "Compare supervised gaps to the venue- and trip-specific typical gap, maintaining hard finish ranks to improve both early and paid places.",
            "held_constant": "Adopted small-leaves component, hard rank targets, turf stage weights, total dirt weight per stage, halfyear cadence, 50% mixture and production correction.",
            "cohorts": "Common reused reconstructed archive and observed morning. Reserve genuinely unused dates for final adoption only if indicated.",
            "group_prior_races": GROUP_PRIOR,
            "distance_band_upper_meters": [1400, 1800],
            "scale_limits": list(RATIO_LIMITS),
            "valid_adjacent_gap_seconds_per_km": [0, 2],
            "base_floor_seconds_per_km": 0.05,
            "stage_gap_estimation": "Unique official adjacent finishers from dirt-only fit subset, not calibration or evaluation.",
            "windows": windows,
            "official_results_used_as_predictors": False,
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    training = _load(source, "training_full", pins)
    archived = _load(source, "dirt_archive_full", pins)
    actual = _load(source, "dirt_original_morning", pins)
    blocks, receipts = [], {}
    for window in windows:
        anchor = window["anchor"]
        learn, tune = parent.train._split(
            training, "flat", window, config, training.race_date.max()
        )
        teacher = parent.margin._join_teacher(learn, pins)
        objective, grouped = _objective(teacher)
        model, spec = parent.train._fit_flat(
            learn, tune, contract, date.fromisoformat(anchor), objective=objective
        )
        stem = f"fits/{anchor}"
        receipts[anchor] = {
            "train_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "training_races": int(learn.race_id.nunique()),
            "normalizers": grouped,
            "model_sha": c.file_sha(
                store.write_bytes(f"{stem}/model.txt", model.model_to_string().encode())
            ),
            "inputs_sha": c.file_sha(store.write_json(f"{stem}/inputs.json", spec)),
        }
        blocks.append(
            _predict(
                fitting._rows_for_fold(archived, window),
                original[anchor],
                (model, spec),
            )
        )
        if window == windows[-1]:
            saved = _predict(actual, original[anchor], (model, spec))
            alternate = {
                **parent.ODDS_PROBES,
                **dict.fromkeys(parent.margin.TEACHER, -999),
            }
            pd.testing.assert_frame_equal(
                saved,
                _predict(actual.assign(**alternate), original[anchor], (model, spec)),
                check_exact=True,
            )
        print(anchor, "contextual dirt finish-gap tree fitted", flush=True)
    historical = flat._order(pd.concat(blocks, ignore_index=True))
    pd.testing.assert_frame_equal(
        historical[KEYS], flat._order(archived)[KEYS], check_dtype=False
    )
    files = {
        name: c.file_sha(store.write_parquet(name, rows))
        for name, rows in (
            ("archive.parquet", historical),
            ("original-morning.parquet", saved),
        )
    }
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "files": files,
                "fits": receipts,
                "archive": fitting.measure(historical, arms=ARMS),
                "original_morning": fitting.measure(saved, arms=ARMS),
                "quotes_and_teachers_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    dirt_file = "original-morning.parquet"
    dirt = flat.production._table(store.root / dirt_file, raw["files"][dirt_file], pins)
    _, public, _ = replay.replay._witnesses(pins)
    turf = public["raw"].loc[~public["raw"].race_id.isin(dirt.race_id)]
    base = flat.production._doc(fitting.OUT / "inputs.json", "inputs_sha", pins)
    turf = flat._join(
        _load(base, "turf_original_morning", pins)[[*KEYS, *LABELS]], turf, HEADS
    )
    c.require(len(turf) == 831, "GOAL_DIRT_MARGIN_TURF_COMPANION_COUNT")
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    rows = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    probabilities, result = replay.run(rows, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": result,
                "probabilities_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", probabilities)
                ),
                "independent_final_dates": [],
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
