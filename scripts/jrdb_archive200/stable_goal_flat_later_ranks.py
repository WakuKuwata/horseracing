"""Supervise two later official finishing ranks within the flat rank models."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_turf_long_graph_train as turf
from . import stable_goal_turf_rival_graph_embedding as rival

c, flat, fitting, parent = rival.c, rival.flat, rival.fitting, rival.parent
KEYS, HEADS, LABELS = rival.KEYS, rival.HEADS, rival.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-later-ranks-20261205-v1")
ARMS = ("current", "late_rank_supervision")
SHARE = 0.12


def _objective(rows, share):
    rank = flat.refinement.rank
    labels, sizes, starts, primary = rank._stage_layout(rows)
    finish = rows.finish_order.to_numpy(float, na_value=np.nan)
    classified = np.isfinite(finish) & rows.training_result_incident.eq(0).to_numpy()
    preceding = np.ones(len(sizes), dtype=bool)
    auxiliary = []
    for position in (4, 5):
        observed = finish == position
        target = classified & observed
        remaining = classified & (finish >= position)
        preceding &= (np.add.reduceat(observed.astype(int), starts) == 1) & (
            np.add.reduceat(target.astype(int), starts) == 1
        )
        valid = preceding & (np.add.reduceat(remaining.astype(int), starts) >= 2)
        enabled = np.repeat(valid, sizes)
        winner = np.where(enabled, target, primary[0][1])
        risk = np.where(enabled, remaining, primary[0][1])
        auxiliary.append((risk, winner, enabled))
    number = sum(item[2].astype(int) for item in auxiliary)
    weight = share / number.clip(min=1)
    core = (1 - share * (number > 0)) / 3
    stages = [(*pair, core) for pair in primary] + [
        (risk, winner, weight * enabled) for risk, winner, enabled in auxiliary
    ]
    arrays = [w for _, _, w in stages]
    np.testing.assert_allclose(sum(arrays), 1, atol=1e-15, rtol=0)

    def fn(scores, data):
        c.require(
            np.array_equal(data.get_label(), labels), "GOAL_LATE_RANK_LABEL_ORDER"
        )
        gradient, hessian = np.zeros_like(scores), np.zeros_like(scores)
        for risk, target, scale in stages:
            probability = rank._stage_prob(scores, risk, sizes, starts)
            gradient += scale * (probability - target)
            hessian += scale * probability * (1 - probability)
        return gradient, np.maximum(hessian, rank.race.PROFILE["hessian_floor"])

    counts = {
        f"about_rank_{position}": int(item[2][starts].sum())
        for position, item in enumerate(auxiliary, 4)
    }
    return (labels, fn), counts


def _fixture(learn, year):
    days = learn.race_date.unique()[:12]
    sample = learn.loc[learn.race_date.isin(days)]
    current = flat.refinement._weighted_objective(
        sample, "reference_residual", None, year
    )
    neutral, _ = _objective(sample, 0.0)
    changed, _ = _objective(sample, SHARE)

    class HonestLabels:
        def get_label(self):
            return current[0]

    trial = np.random.default_rng(20261205).normal(0, 0.5, len(sample))
    for old, new in zip(
        current[1](trial, HonestLabels()),
        neutral[1](trial, HonestLabels()),
        strict=True,
    ):
        np.testing.assert_array_equal(old, new)
    c.require(
        all(np.isfinite(a).all() for a in changed[1](trial, HonestLabels())),
        "GOAL_LATE_RANK_NONFINITE",
    )


def _load(root, ledger, name, pins):
    return flat.production._table(root / name, ledger["files"][name], pins)


def _columns(rows, baseline, candidate):
    return rows[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": probability[:, j]
            for arm, probability in zip(ARMS, (baseline, candidate), strict=True)
            for j, head in enumerate(HEADS)
        }
    )


def _turf_predictions(rows, challenger, transform):
    current = rows[[f"v4_{name}" for name in HEADS]].to_numpy(float)
    predicted = turf._graph(rows, challenger, *transform)["v4"]
    return _columns(rows, current, predicted)


def _dirt_predictions(rows, original, candidate):
    replace = {**original, parent.adopted.CONTROL: candidate}
    p = [
        parent.adopted._predict_blend(rows, pack, 2)[HEADS].to_numpy(float)
        for pack in (original, replace)
    ]
    return _columns(rows, *p)


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, turf.__file__, rival.__file__, parent.train.__file__)
    }
    read = flat.production._doc
    recipe = read(turf.OUT / "registration.json", "registration_sha", pins)
    provenance = read(turf.OUT / "inputs.json", "input_sha", pins)
    c.require(
        provenance["registration_sha"] == recipe["registration_sha"],
        "GOAL_LATE_RANK_SOURCE",
    )
    trees = c.read(
        flat._checked_file(
            turf.OUT / "registered-vintages.json",
            provenance["files"]["registered-vintages.json"],
            pins,
        )
    )
    baseline = parent.earlier._models(pins)
    result_file = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = read(result_file.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(result_file, release["files"][result_file.name], pins)
    schedule = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=schedule["flat_recipe"])[
        "flat"
    ]
    bounds = [parent.train.period(anchor, schedule) for anchor in parent.ANCHORS]
    plan = c.seal(
        {
            "hypothesis": "Well-supported fourth and fifth ranks supply useful relative ability supervision for podium precision under the same feature and market policy.",
            "frozen_primary": "Original exact top-three masks. Keep total loss weight per race fixed: allocate 12% evenly to valid auxiliary positions. Skip a stage and later stages after an ambiguous rank. Require at least two normally classified risk horses.",
            "held_architecture": "Modify both actual v4 v2 rank trees and keep dated v3/v4 graphs; modify only control half of adopted dirt margin50 and leave the margin component fixed.",
            "input_archive": "Long-v4 contract with 2016 training start unchanged. Independent output-date counts reused for research.",
            "fixed_auxiliary_share": SHARE,
            "folds": bounds,
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    train = _load(turf.OUT, provenance, "long-rival-training.parquet", pins)
    training = flat._order(
        train.loc[train.race_date.ge(schedule["history_from"]["flat"])]
    )
    archived_turf = _load(
        turf.OUT, provenance, "turf-archive-paired-inputs.parquet", pins
    )
    rival_result = read(rival.OUT / "raw-report.json", "report_sha", pins)
    v4_witness = flat.production._table(
        rival.OUT / "archived-predictions.parquet",
        rival_result["predictions_sha"],
        pins,
    )
    archived_turf = flat._join(
        archived_turf, v4_witness, [f"v4_{head}" for head in HEADS]
    )
    common = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    archived_dirt = _load(fitting.OUT, common, "dirt_archive_full.parquet", pins)
    morning_dirt = _load(fitting.OUT, common, "dirt_original_morning.parquet", pins)
    official = read(fitting.projection.LEDGER / "report.json", "report_sha", pins)
    truth = _load(fitting.projection.LEDGER, official, "runners.parquet", pins)
    morning_turf, _, on_time = rival._original(truth, pins)
    store.write_json("original-sources.json", c.seal(on_time, "receipt_sha"))
    archive_blocks, original, receipts = {"turf": [], "dirt": []}, {}, {}
    for fold in bounds:
        stamp = fold["anchor"]
        day = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", fold, schedule, training.race_date.max()
        )
        teacher = parent.margin._join_teacher(learn, pins)
        objective, stages = _objective(teacher, SHARE)
        if fold == bounds[0]:
            _fixture(teacher, day.year)
        challenger_turf = {
            stream: parent.train._fit_flat(
                learn, tune, recipe["architecture"][stream], day, objective=objective
            )
            for stream in turf.v2.STREAMS
        }
        challenger_dirt = parent.train._fit_flat(
            learn, tune, contract, day, objective=objective
        )
        vintage = trees["v3"][stamp], trees["v4"][stamp]
        reference_turf = turf._current(
            trees["models"], stamp, recipe["fixed_source_files"]
        )
        control_arch = fitting._rows_for_fold(archived_turf, fold)
        derived = turf._graph(control_arch, reference_turf, *vintage)["v4"]
        stored = control_arch[[f"v4_{head}" for head in HEADS]].to_numpy(float)
        match = np.max(np.abs(derived - stored), axis=1) <= 2e-12
        eligible = (
            pd.Series(match).groupby(control_arch.race_id, sort=False).transform("all")
        )
        t = _turf_predictions(control_arch.loc[eligible], challenger_turf, vintage)
        d = _dirt_predictions(
            fitting._rows_for_fold(archived_dirt, fold),
            baseline[stamp],
            challenger_dirt,
        )
        archive_blocks["turf"].append(t)
        archive_blocks["dirt"].append(d)
        receipts[stamp] = {
            "train_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "auxiliary_race_counts": stages,
            "turf_archived_matched_races": int(t.race_id.nunique()),
            "models": parent._weights_files(
                store,
                stamp,
                ARMS[1],
                {
                    key: ([model], terms)
                    for key, (model, terms) in {
                        **challenger_turf,
                        "dirt": challenger_dirt,
                    }.items()
                },
            ),
        }
        if fold == bounds[-1]:
            turf_saved = _turf_predictions(morning_turf, challenger_turf, vintage)
            pd.testing.assert_frame_equal(
                turf_saved,
                _turf_predictions(
                    morning_turf.assign(**parent.ODDS_PROBES), challenger_turf, vintage
                ),
                check_exact=True,
            )
            original = {
                "turf": turf_saved,
                "dirt": _dirt_predictions(
                    morning_dirt, baseline[stamp], challenger_dirt
                ),
            }
            pd.testing.assert_frame_equal(
                original["dirt"],
                _dirt_predictions(
                    morning_dirt.assign(**parent.ODDS_PROBES),
                    baseline[stamp],
                    challenger_dirt,
                ),
                check_exact=True,
            )
        print(
            stamp,
            "fitted turf and dirt with auxiliary official fourth/fifth ranks",
            flush=True,
        )
    outputs, scores = {}, {}
    for track, blocks in archive_blocks.items():
        archived = flat._order(pd.concat(blocks, ignore_index=True))
        c.require(
            archived.race_id.nunique() == {"turf": 4921, "dirt": 4880}[track],
            "GOAL_LATE_RANK_ARCHIVE_SCOPE",
        )
        for role, frame in (("archive", archived), ("morning", original[track])):
            name = f"{track}-{role}"
            filename = f"{name}.parquet"
            outputs[filename] = c.file_sha(store.write_parquet(filename, frame))
            scores[name] = fitting.measure(frame, arms=ARMS)
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "files": outputs,
                "fits": receipts,
                "scores": scores,
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    frames = [
        _load(store.root, raw, f"{side}-morning.parquet", pins).assign(track_code=track)
        for side, track in fitting.SURFACES.items()
    ]
    rows = flat._order(pd.concat(frames, ignore_index=True))
    predictions, report = replay.run(rows, ARMS, ("current",), pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": report,
                "same_day_odds_mutation_bitwise": True,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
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
