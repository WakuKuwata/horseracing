"""Learn dirt form with the size of observed past finish margins as supervision."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_resampling_study as prior

flat, train, c, scores = prior.flat, prior.train, prior.c, prior.scores
KEYS, HEADS, DEV = flat.KEYS, flat.HEADS, prior.DEV
OUT = flat.production.ROOT / "stable-dirt-finish-margin-study-20261203-v2"
ARMS = {
    "small_soft_margin": {"alpha": (0.12, 0.12, 0.12), "decay": 0.18},
    "wide_soft_margin": {"alpha": (0.24, 0.24, 0.24), "decay": 0.31},
    "placing_margin": {"alpha": (0.04, 0.23, 0.23), "decay": 0.24, "paid_depth": True},
    "decisive_result_weight": {"alpha": (0, 0, 0), "decay": 0.20, "decisiveness": 0.35},
    "near_finish_weight": {"alpha": (0, 0, 0), "decay": 0.20, "decisiveness": -0.30},
}
BLENDS = {
    **{name: {name: 1.0} for name in ARMS},
    **{f"{name}_half": {"control": 0.5, name: 0.5} for name in ARMS},
    "margin_consensus": {
        "control": 0.5,
        "small_soft_margin": 0.25,
        "placing_margin": 0.25,
    },
    "weight_consensus": {
        "control": 0.5,
        "decisive_result_weight": 0.25,
        "near_finish_weight": 0.25,
    },
}
TEACHER = ["training_finish_seconds", "training_result_incident"]


def _join_teacher(rows, pins):
    path = flat.refinement.RELEASE / "form.parquet"
    c.require(c.file_sha(path) == pins[str(path)], "DIRT_MARGIN_TEACHER_ORIGIN")
    values = pd.read_parquet(path, columns=[*KEYS, "finish_time", "abnormal_code"])
    values = values.rename(
        columns=dict(zip(("finish_time", "abnormal_code"), TEACHER, strict=True))
    )
    linked = rows.merge(values, on=KEYS, validate="one_to_one", how="left")
    pd.testing.assert_frame_equal(rows[KEYS], linked[KEYS], check_dtype=False)
    return linked


def _targets(rows, counts, starts, stages, setting):
    seconds = rows.training_finish_seconds.to_numpy(float, na_value=np.nan)
    trip = rows.distance.to_numpy(float, na_value=np.nan) / 1000
    clock = seconds / trip
    valid = (
        (clock >= 44)
        & (clock <= 96)
        & ~rows.training_result_incident.isin((3, 4, 5, 6)).to_numpy()
    )
    raw_rank = rows.finish_order.to_numpy(float, na_value=np.nan)
    result = []
    for place, (risk, actual) in enumerate(stages, 1):
        winner_clock = np.repeat(
            np.add.reduceat(np.where(actual, clock, 0), starts), counts
        )
        winner_valid = np.repeat(np.add.reduceat(valid & actual, starts) == 1, counts)
        gap = clock - winner_clock
        eligible = (
            risk
            & ~actual
            & valid
            & winner_valid
            & (raw_rank <= place + 2)
            & (gap >= -0.12)
        )
        distances = np.where(eligible, gap.clip(min=0), np.inf)
        closest = np.repeat(np.minimum.reduceat(distances, starts), counts)
        close = np.exp(-closest / setting["decay"])
        affinities = np.where(
            distances <= 0.85, np.exp(-distances / setting["decay"]), 0
        )
        totals = np.repeat(np.add.reduceat(affinities, starts), counts)
        share = np.where(totals > 0, setting["alpha"][place - 1] * close, 0)
        if setting.get("paid_depth") and place == 3:
            share *= np.repeat(np.where(counts <= 7, 0.30, 1.0), counts)
        target = np.where(
            actual, 1 - share, share * affinities / np.maximum(totals, 1e-30)
        )
        scale = 1 + setting.get("decisiveness", 0) * (0.50 - close)
        scale = np.where(np.isfinite(closest), scale, 1.0)
        scale /= scale.mean()
        c.require(
            np.allclose(np.add.reduceat(target, starts), 1, rtol=0, atol=1e-12)
            and (target[~risk] == 0).all()
            and np.isfinite(scale).all(),
            "DIRT_MARGIN_INVALID_STAGE_TARGET",
        )
        result.append((risk, target, scale / 3))
    return result


def _objective(frame, setting):
    ranker = flat.refinement.rank
    ranks, counts, starts, original = ranker._stage_layout(frame)
    stages = _targets(frame, counts, starts, original, setting)

    def objective(score, data):
        c.require(np.array_equal(ranks, data.get_label()), "DIRT_MARGIN_LABEL_ORDER")
        grad, hess = np.zeros_like(score), np.zeros_like(score)
        for risk, label, w in stages:
            p = ranker._stage_prob(score, risk, counts, starts)
            grad += w * (p - label)
            hess += w * p * (1 - p)
        return grad, np.maximum(hess, ranker.race.PROFILE["hessian_floor"])

    return ranks, objective


def _half(rows, morning, numeric, cats, bounds, config, store, pins):
    start, stop = bounds["anchor"], bounds["next_anchor"]
    learn, tune = train._split(rows, "flat", bounds, config, rows.race_date.max())
    test = rows.loc[
        rows.race_date.ge(start) & rows.race_date.lt(stop) & rows.track_code.eq(2)
    ]
    saved = morning.loc[
        morning.race_date.ge(start)
        & morning.race_date.lt(stop)
        & morning.track_code.eq(2)
    ]
    output, hashes = {}, {}
    old, old_spec = prior.reference._lookup(pins, start)
    output["control"] = (
        flat._predict(old, test, old_spec),
        flat._predict(old, saved, old_spec) if len(saved) else None,
    )
    c.require(
        not set(TEACHER).intersection(numeric + cats),
        "DIRT_MARGIN_TEACHER_IN_PREDICTORS",
    )
    maps, seen = category_maps(learn, cats)
    spec = {
        "numeric": numeric,
        "categorical": cats,
        "cat_maps": maps,
        "observed_categories": seen,
        "reference_offset": 0.65,
    }
    r = flat.refinement
    params = {**r.PROFILES["deep"], **config["flat_recipe"]["tree_overrides"]}
    x, x_tune = np.asfortranarray(design_matrix(learn, spec)), design_matrix(tune, spec)
    offset, tune_offset = r._offset(learn), r._offset(tune)
    for name, setting in ARMS.items():
        ranks, objective = _objective(learn, setting)
        data = lgb.Dataset(
            x,
            label=ranks,
            init_score=offset,
            feature_name=numeric + cats,
            categorical_feature=cats,
        )
        estimator = lgb.train(
            {
                **r.rank.PARAMS,
                "objective": objective,
                **{
                    k: params[k]
                    for k in (
                        "num_leaves",
                        "learning_rate",
                        "min_data_in_leaf",
                        "lambda_l2",
                    )
                },
            },
            data,
            num_boost_round=params["trees"],
        )
        c.require(
            estimator.current_iteration() == params["trees"],
            "DIRT_MARGIN_FIT_TREE_COUNT",
        )
        raw = estimator.predict(x_tune, raw_score=True, num_threads=1) + tune_offset
        inputs = {**spec, "temperatures": r._temperatures(raw, tune, "stage")}
        stem = f"models/{start}/{name}"
        file = store.write_bytes(
            f"{stem}/model.txt", estimator.model_to_string().encode()
        )
        schema = store.write_json(f"{stem}/model-inputs.json", inputs)
        hashes[name] = {
            str(p.relative_to(store.root)): c.file_sha(p) for p in (file, schema)
        }
        model = lgb.Booster(model_file=str(file))
        observed = flat._predict(model, saved, inputs) if len(saved) else None
        if observed is not None:
            alterations = {
                **train.hurdle.baseline.deployed.PRICE_MUTATION,
                TEACHER[0]: -1,
                TEACHER[1]: 999,
            }
            np.testing.assert_array_equal(
                observed[HEADS],
                flat._predict(model, saved.assign(**alterations), inputs)[HEADS],
            )
        output[name] = flat._predict(model, test, inputs), observed
        print(start, name, flush=True)
    return output, hashes


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, prior.__file__, train.__file__, train.CONFIG)
    }
    rows, morning, num, cats, controls, active, receipts, limit = prior._source(pins)
    rows = _join_teacher(rows, pins)
    config = train.policy()
    anchors = {
        y: [train.period(date(int(y), m, 1), config) for m in (1, 7)]
        for y in (*DEV, "2026")
    }
    for windows in anchors.values():
        for interval in windows:
            prior.reference._lookup(pins, interval["anchor"])
    registration = c.seal(
        {
            "source_files": pins,
            "arms": ARMS,
            "mixes": BLENDS,
            "anchors": anchors,
            "training_outcomes_only": TEACHER,
            "same_day_jra_odds_predictor": False,
            "reference": config["flat_recipe"]["id"],
            "v16_reference": active,
            "historic_source_limit": limit,
            "selection": "all three gain on 2024–2025 pooled; verify 2026 and saved AM independently",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits = {}

    def evaluate(years):
        rounds = []
        for y in years:
            for bounds in anchors[y]:
                values, fit = _half(rows, morning, num, cats, bounds, config, store, {})
                rounds.append(values)
                fits[bounds["anchor"]] = fit
        return prior._mix(scores._combine(rounds), BLENDS)

    development = scores._summaries(scores._panels(controls, DEV), evaluate(DEV))
    shortlist = [
        k
        for k in BLENDS
        if development["dirt"][k]["vs_halfyear_foundation"]["pooled"][
            "all_three_improved"
        ]
    ]
    selection = c.seal(
        {"registration_sha": registration["registration_sha"], "selected": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    predictions = evaluate(("2026",))
    confirmation = scores._summaries(
        scores._panels(controls, ("2026", "morning")), predictions
    )
    qualified = [
        k
        for k in shortlist
        if all(
            confirmation["dirt"][k]["vs_halfyear_foundation"][role][
                "all_three_improved"
            ]
            for role in ("2026", "morning")
        )
    ]
    checksums = {}
    for name, forecasts in predictions.items():
        for role, frame in zip(("archive", "morning"), forecasts, strict=True):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            checksums[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "qualified": qualified,
                "fits": fits,
                "prediction_sha": checksums,
                "saved_morning_receipts": receipts,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
