"""Refit hurdle rank likelihood with clock-aware supervision for adjacent finishers."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_transfer as prior


c, study, training, deploy = prior.c, prior.study, prior.training, prior.deploy
KEYS, CONTROL = prior.KEYS, prior.CONTROL
OUT = study.OUT.with_name("stable-goal-hurdle-soft-adjacent-ranks-20261204-v1")
PURE = "clock_soft_adjacent_ranks"
CANDIDATE = f"{PURE}_half"
CLOCK_LIMITS = (140, 430)
SOFT_MASS = 0.20
GAP_LIMIT = 0.6
GAP_DECAY = 0.35
MIX = 0.50


def _teacher(archive, pins):
    clock = prior.replay.finalist.clock_release
    path = study.prior.baseline.serving.obstacle_clock_release_path(prior.src.ROOT)
    signed = prior._read(path, "release_sha", pins)
    keys = KEYS[:3]
    source = prior._table(
        path.with_name("clock-history.parquet"),
        signed["files"]["clock-history.parquet"],
        pins,
        [*keys, "distance", "rank", "seconds"],
    )
    c.require(not source.duplicated(keys).any(), "HURDLE_SOFT_ADJACENT_CLOCK_KEYS")
    joined = archive.merge(
        source, on=keys, how="left", suffixes=("", "_clock"), validate="one_to_one"
    )
    study.prior.baseline._align(archive, joined)
    measured = joined.seconds.between(*CLOCK_LIMITS).fillna(False)
    matched = joined.distance.eq(joined.distance_clock).fillna(
        False
    ) & joined.finish_order.eq(joined["rank"]).fillna(False)
    seconds = joined.seconds.where(measured & matched)
    pins[str(Path(clock.__file__).resolve())] = c.file_sha(clock.__file__)
    return archive.assign(teacher_seconds=seconds), {
        "clock_release_sha": signed["release_sha"],
        "valid_matching_training_rows": int(seconds.notna().sum()),
        "contradicting_card_or_rank_rows_excluded": int((measured & ~matched).sum()),
        "no_clock_as_prediction_input": True,
    }


def _soft_targets(learn, stages, starts, sizes, peak):
    rank = learn.finish_order.to_numpy(float, na_value=np.nan)
    time = learn.teacher_seconds.to_numpy(float, na_value=np.nan)
    valid = np.isfinite(time)
    targets, evidence = [], {}
    for depth, (risk, observed) in enumerate(stages, 1):
        candidate = risk & valid & (rank == depth + 1)
        current = risk & valid & observed & (rank == depth)
        unique_current = np.add.reduceat(current, starts) == 1
        unique_next = np.add.reduceat(candidate, starts) == 1
        gap = np.add.reduceat(np.where(candidate, time, 0.0), starts) - np.add.reduceat(
            np.where(current, time, 0.0), starts
        )
        eligible = (
            unique_current & unique_next & (gap >= 0) & (gap <= GAP_LIMIT + 1e-10)
        )
        race_shift = np.where(eligible, peak * np.exp(-gap.clip(0) / GAP_DECAY), 0.0)
        shift = np.repeat(race_shift, sizes)
        target = observed.astype(float) - current * shift + candidate * shift
        np.testing.assert_allclose(
            np.add.reduceat(target, starts),
            np.add.reduceat(observed, starts),
            atol=1e-12,
            rtol=0,
        )
        c.require(
            (target[~risk] == 0).all() and (target >= 0).all(),
            "HURDLE_SOFT_ADJACENT_INVALID_TARGET",
        )
        targets.append((risk, target))
        evidence[str(depth)] = {
            "close_races_with_both_clocks": int(eligible.sum()),
            "softened_races": int((race_shift > 0).sum()),
            "sum_transferred_probability": float(race_shift.sum()),
        }
    return targets, evidence


def _fit(learn, tune, recipe, numeric, peak):
    ranker = training.ranking
    ranks, sizes, starts, hard = ranker._stage_layout(learn)
    targets, evidence = _soft_targets(learn, hard, starts, sizes, peak)
    weights = np.asarray(recipe["stage_weights"], dtype=float)
    weights /= weights.sum()
    c.require(
        not set(numeric).intersection(
            {"teacher_seconds", "finish_order", *prior.LABELS}
        )
        and learn.race_date.max() < tune.race_date.min(),
        "HURDLE_SOFT_ADJACENT_FEATURE_OR_DATE_CONTRACT",
    )

    def objective(score, source):
        c.require(
            np.array_equal(source.get_label(), ranks),
            "HURDLE_SOFT_ADJACENT_LABEL_ORDER",
        )
        gradient, hessian = np.zeros_like(score), np.zeros_like(score)
        for (risk, target), weight in zip(targets, weights, strict=True):
            probability = ranker._stage_prob(score, risk, sizes, starts)
            gradient += weight * (probability - target)
            hessian += weight * probability * (1 - probability)
        return gradient, np.maximum(hessian, ranker.race.PROFILE["hessian_floor"])

    model = lgb.train(
        {
            **ranker.PARAMS,
            "objective": objective,
            "num_leaves": recipe["leaves"],
            "min_data_in_leaf": 55,
            "lambda_l2": 10.0,
        },
        lgb.Dataset(
            training._matrix(learn, numeric), label=ranks, feature_name=list(numeric)
        ),
        num_boost_round=recipe["trees"],
    )
    tune_score = model.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    return (
        model,
        {
            "numeric": list(numeric),
            "temperatures": training.v7._temperatures(tune_score, tune, "shared"),
            "objective": "top-three-plackett-luce-adjacent-clock",
        },
        evidence,
    )


def _forecast(parts, rows, numeric, recipe, store, control):
    period = rows.race_date.map(study.prior._anchor)
    predictions = np.full((len(rows), 3), np.nan)
    receipts = {}
    for anchor, (learn, tune, fold) in parts.items():
        valid = period.eq(anchor)
        if not valid.any():
            continue
        target = rows.loc[valid]
        estimator, spec, evidence = _fit(learn, tune, recipe, numeric, SOFT_MASS)
        forecast = study._predict(estimator, target, spec)
        np.testing.assert_array_equal(
            forecast,
            study._predict(estimator, target.assign(**deploy.PRICE_MUTATION), spec),
        )
        if not receipts:
            hard, hard_spec, _ = _fit(learn, tune, recipe, numeric, 0.0)
            np.testing.assert_array_equal(
                study._predict(hard, target, hard_spec), control[valid]
            )
        receipts[str(anchor)] = {
            "fold": fold,
            "teacher": evidence,
            "model": study.prior._persist_fit(store, PURE, anchor, estimator, spec),
        }
        predictions[valid] = forecast
        print(PURE, anchor, target.race_id.nunique(), flush=True)
    c.require(np.isfinite(predictions).all(), "HURDLE_SOFT_ADJACENT_COVERAGE")
    return predictions, receipts


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (prior, study, training, deploy)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    archive, rows, reference, origin, morning_ids, recipe, source, events = prior._load(
        pins
    )
    archive, clock = _teacher(archive, pins)
    control = prior.replay.old._array(reference, CONTROL)
    year = rows.race_date.str[:4]
    saved = rows.race_id.isin(morning_ids)
    panels = {
        "all_366_reused": rows.race_date.notna(),
        **{y: year.eq(y) for y in ("2023", "2024", "2025", "2026")},
        "saved_morning_reused": saved,
    }
    plan = c.seal(
        {
            "hypothesis": "Reliable narrow time gaps give weak evidence that adjacent finishers have similar underlying ability. Soften their rank labels only during model training.",
            "clock_seconds_limits": list(CLOCK_LIMITS),
            "adjacent_time_window_seconds": GAP_LIMIT,
            "exponential_decay_seconds": GAP_DECAY,
            "maximum_soft_target_mass": SOFT_MASS,
            "fixed_treatment_for_v7": CANDIDATE,
            "candidate_model_share": MIX,
            "source": pins.copy(),
            "clock_source": clock,
            "prediction_inputs": recipe["numeric"],
            "hard_target_reference": recipe["adopted_witness_sha"],
            "independent_final_race_ids": [],
            "reused_panel_race_ids": {
                key: sorted(set(rows.race_id[mask])) for key, mask in panels.items()
            },
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    prediction, models = _forecast(
        study._fit_parts(archive),
        rows,
        recipe["numeric"],
        recipe["original_recipe"],
        store,
        control,
    )
    blend = (1.0 - MIX) * control + MIX * prediction
    raw = {CONTROL: control, PURE: prediction, CANDIDATE: blend}
    losses = {
        name: {
            key: study._score(rows.loc[mask], value[mask], control[mask])
            for key, mask in panels.items()
            if mask.any()
        }
        for name, value in raw.items()
        if name != CONTROL
    }
    raw_path = store.write_parquet("raw-predictions.parquet", study._frame(rows, raw))
    original_rows = rows.loc[saved].reset_index(drop=True)
    _, cards, available = prior._saved_input(original_rows, events, source, pins)
    predictions_v7, release_sha = prior._correct(
        {CONTROL: control[saved], prior.CANDIDATE: blend[saved]},
        original_rows,
        cards,
        origin,
        pins,
    )
    adjusted = {
        name.replace(prior.CANDIDATE, CANDIDATE): p
        for name, p in predictions_v7.items()
    }
    comparison = {
        name: study._score(original_rows, adjusted[f"{CANDIDATE}_v7"], adjusted[name])
        for name in ("production_v7", f"{CONTROL}_v7")
    }
    morning_path = store.write_parquet(
        "saved-morning-predictions.parquet",
        study._frame(
            original_rows, {**{k: p[saved] for k, p in raw.items()}, **adjusted}
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "candidate_actual_half_year_refits": len(models),
                "fixed_hypotheses_tested": 1,
                "hard_target_exact_unit_control_refits": 1,
                "training_clock": clock,
                "models": models,
                "raw": losses,
                "saved_morning": {
                    "reproduced_v7_release": release_sha,
                    "known_v7_exactly_reproduced": True,
                    "availability": available,
                    "comparisons": comparison,
                },
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "disposition": "No new final evidence; improvements must be independently verified before adoption",
                "deployment_changed": False,
                "source_hashes": pins,
                "prediction_files": {
                    p.name: c.file_sha(p) for p in (raw_path, morning_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
