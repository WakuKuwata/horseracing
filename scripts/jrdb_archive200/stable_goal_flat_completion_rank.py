"""Relearn flat ordering conditional on a settled finish and model finish risk."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay
from . import stable_obstacle_finish_mixture as mixture

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-flat-completion-rank-20261205-v2")
ARMS = ("current", "conditional_rank", "rank_and_completion")
WEIGHT = 0.25


def _conditioned(rows):
    rank = flat.refinement.rank
    ranks, counts, starts, stages = rank._stage_layout(rows)
    complete = rows.finish_order.notna().to_numpy(bool)
    c.require(
        all(not (winner & ~complete).any() for _, winner in stages),
        "GOAL_FLAT_COMPLETION_LABELS",
    )
    risk_sets = [(risk & complete, winner) for risk, winner in stages]
    return ranks, counts, starts, risk_sets


def _fit(archive, config, window, contract, pins):
    learn, tune = parent.train._split(
        archive, "flat", window, config, archive.race_date.max()
    )
    learn, tune = (flat._order(part) for part in (learn, tune))
    learn_clock, tune_clock = (
        parent.margin._join_teacher(part, pins) for part in (learn, tune)
    )
    numeric, categorical = contract["numeric"], contract["categorical"]
    vocab, seen = category_maps(learn, categorical)
    spec = {
        "numeric": numeric,
        "categorical": categorical,
        "cat_maps": vocab,
        "observed_categories": seen,
    }
    x, z = design_matrix(learn, spec), design_matrix(tune, spec)
    ranker = flat.refinement.rank
    ranks, counts, starts, stages = _conditioned(learn)

    def objective(score, source):
        np.testing.assert_array_equal(source.get_label(), ranks)
        gradient = np.zeros_like(score)
        hessian = np.zeros_like(score)
        for risk, winner in stages:
            probability = ranker._stage_prob(score, risk, counts, starts)
            gradient += probability - winner
            hessian += probability * (1 - probability)
        return gradient / 3, np.maximum(
            hessian / 3, ranker.race.PROFILE["hessian_floor"]
        )

    recipe = contract["recipe"]
    offset = flat.refinement._offset(learn)
    ranking = lgb.train(
        {
            **ranker.PARAMS,
            **{
                k: recipe[k]
                for k in (
                    "num_leaves",
                    "learning_rate",
                    "min_data_in_leaf",
                    "lambda_l2",
                )
            },
            "objective": objective,
        },
        lgb.Dataset(
            x,
            label=ranks,
            init_score=offset,
            categorical_feature=categorical,
            feature_name=numeric + categorical,
        ),
        num_boost_round=recipe["trees"],
    )
    incident = parent.margin.TEACHER[1]

    def classified(rows):
        return rows.finish_order.notna() | rows[incident].isin((3, 4))

    learn_certain, tune_certain = classified(learn_clock), classified(tune_clock)
    valid, finished = (
        learn_certain.to_numpy(),
        learn_clock.finish_order.notna().to_numpy(),
    )
    observed = tune_clock.finish_order.notna().to_numpy()[tune_certain.to_numpy()]
    c.require(
        (valid & ~finished).sum() > 100 and (~observed).sum() >= 10,
        "GOAL_FLAT_COMPLETION_TOO_FEW_NONFINISHERS",
    )
    finish_model = lgb.train(
        {
            **ranker.PARAMS,
            "objective": "binary",
            "learning_rate": 0.06,
            "num_leaves": 7,
            "min_data_in_leaf": 260,
            "lambda_l2": 16.0,
        },
        lgb.Dataset(
            x[valid],
            label=finished[valid].astype(int),
            categorical_feature=categorical,
            feature_name=numeric + categorical,
        ),
        num_boost_round=60,
    )
    raw = ranking.predict(z, raw_score=True, num_threads=1) + flat.refinement._offset(
        tune
    )
    _, nc, ns, validation = _conditioned(tune)

    def rank_loss(log_temp):
        losses = [
            -np.log(
                ranker._stage_prob(raw / np.exp(log_temp), risk, nc, ns)[winner].clip(
                    min=1e-14
                )
            )
            for risk, winner in validation
        ]
        return float(np.concatenate(losses).mean())

    log_temp = minimize_scalar(rank_loss, bounds=(-0.7, 0.7), method="bounded")
    raw_finish = finish_model.predict(
        z[tune_certain.to_numpy()], raw_score=True, num_threads=1
    )

    def finish_loss(shift):
        return float(
            (
                np.logaddexp(0, raw_finish + shift) - observed * (raw_finish + shift)
            ).mean()
        )

    bias = minimize_scalar(finish_loss, bounds=(-2.0, 2.0), method="bounded")
    c.require(
        log_temp.success and bias.success, "GOAL_FLAT_COMPLETION_CALIBRATION_FAILED"
    )
    spec.update(
        {
            "temperature": float(np.exp(log_temp.x)),
            "finish_calibration_bias": float(bias.x),
        }
    )
    return (
        ranking,
        finish_model,
        spec,
        {
            "fit_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "training_observed_nonfinishers": int((valid & ~finished).sum()),
            "training_result_known": int(valid.sum()),
            "calibration_observed_nonfinishers": int((~observed).sum()),
            "calibration_result_known": len(observed),
        },
    )


def _predict(rows, incumbent, side, learned):
    model, complete, spec = learned
    matrix = design_matrix(rows, spec)
    raw = model.predict(
        matrix, raw_score=True, num_threads=1
    ) + flat.refinement._offset(rows)
    latent = raw / spec["temperature"]
    potential = expit(
        complete.predict(matrix, raw_score=True, num_threads=1)
        + spec["finish_calibration_bias"]
    ).clip(0.80, 0.9999)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    orders = flat.refinement.odds.marginals(latent, sizes)
    integrated = orders.copy()
    can_have_nonfinishers = sizes > 3
    if can_have_nonfinishers.any():
        runners = np.repeat(can_have_nonfinishers, sizes)
        integrated[runners] = mixture._marginals(
            latent[runners], potential[runners], sizes[can_have_nonfinishers]
        )
    control = fitting._predict(rows, incumbent, side)
    p = control[HEADS].to_numpy(float)
    panel = parent.scoring.Cohort(flat._join(rows[[*KEYS, *LABELS]], control, HEADS))
    frame = rows[[*KEYS, *LABELS]].assign(
        observed_rank_probability=potential,
    )
    for arm, values in (
        ("current", p),
        ("conditional_rank", (1 - WEIGHT) * p + WEIGHT * orders),
        ("rank_and_completion", (1 - WEIGHT) * p + WEIGHT * integrated),
    ):
        flat.p.Panel.check(panel, values)
        frame = frame.assign(
            **{f"{arm}_{name}": values[:, i] for i, name in enumerate(HEADS)}
        )
    return frame


def _placement_observation_score(rows):
    actual = rows.finish_order.notna().to_numpy(bool)
    predicted = rows.observed_rank_probability.to_numpy(float)
    return {
        "runners": len(rows),
        "without_a_valid_rank": int((~actual).sum()),
        "mean_predicted_valid_rank": float(predicted.mean()),
        "observed_valid_rank": float(actual.mean()),
        "binary_logloss": float(
            -np.where(actual, np.log(predicted), np.log1p(-predicted)).mean()
        ),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, replay.__file__, mixture.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    origin = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, release["files"][teacher.name], pins)
    config, incumbent = parent.train.policy(), parent.earlier._models(pins)
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    plan = c.seal(
        {
            "hypothesis": "Learn performance among formally ranked finishers instead of forcing an ordinary rank label on nonfinishers, and recover unconditional placement probabilities by integrating the separately learned chance of finishing.",
            "comparison": "Same packaged odds-free incumbent, 25% conditional rank only versus 25% of the same latent ranking with completion uncertainty.",
            "target_result_observation": "Ranked official finish and signed SED abnormal status are training outcomes only; exclude unknown completion labels.",
            "same_day_jra_odds_in_predictors": False,
            "windows": windows,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)

    def load(label):
        name = f"{label}.parquet"
        return flat._order(table(fitting.OUT / name, origin["files"][name], pins))

    learned = load("training_full")
    archive = {side: load(f"{side}_archive_full") for side in fitting.SURFACES}
    saved = {side: load(f"{side}_original_morning") for side in fitting.SURFACES}
    predictions, morning, matches = {side: [] for side in archive}, [], {}
    for window in windows:
        stamp = window["anchor"]
        tree, propensity, spec, evidence = _fit(learned, config, window, contract, pins)
        evidence["model_files"] = parent._weights_files(
            store,
            stamp,
            "conditional_finish",
            {"rank_and_finish": ([tree, propensity], spec)},
        )
        bundle = tree, propensity, spec
        for side, track in fitting.SURFACES.items():
            part = fitting._rows_for_fold(archive[side], window)
            predictions[side].append(_predict(part, incumbent[stamp], side, bundle))
            if window == windows[-1]:
                original = saved[side]
                forecast = _predict(original, incumbent[stamp], side, bundle)
                pd.testing.assert_frame_equal(
                    forecast,
                    _predict(
                        original.assign(**parent.ODDS_PROBES),
                        incumbent[stamp],
                        side,
                        bundle,
                    ),
                    check_exact=True,
                )
                morning.append(forecast.assign(track_code=track))
        matches[stamp] = evidence
        store.write_json(f"folds/{stamp}.json", evidence)
        print(stamp, "finish-conditioned rank and completion refit", flush=True)
    joined = {
        side: flat._order(pd.concat(rows, ignore_index=True))
        for side, rows in predictions.items()
    }
    for side, rows in joined.items():
        pd.testing.assert_frame_equal(
            rows[KEYS], archive[side][KEYS], check_dtype=False
        )
    morning = flat._order(pd.concat(morning, ignore_index=True))
    raw = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "actual_halfyear_model_fits": len(matches) * 2,
                "fits": matches,
                "scores": {
                    side: {
                        ref: fitting.measure(rows, reference=ref, arms=ARMS)
                        for ref in ("current", "conditional_rank")
                    }
                    for side, rows in joined.items()
                },
                "settled_rank_probability_check": {
                    side: _placement_observation_score(rows)
                    for side, rows in joined.items()
                },
                "archive_prediction_sha": {
                    side: c.file_sha(
                        store.write_parquet(f"{side}-archive.parquet", rows)
                    )
                    for side, rows in joined.items()
                },
                "saved_prediction_sha": c.file_sha(
                    store.write_parquet("saved-raw-predictions.parquet", morning)
                ),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    output_rows, native = replay.run(
        morning, ARMS, ("current", "conditional_rank"), pins
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw),
                "native": native,
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", output_rows)
                ),
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
