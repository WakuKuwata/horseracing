"""Review ten families of independently refitted half-year obstacle models."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_training_window_study as window

base, finalist, training = window.base, window.finalist, window.training
baseline, c = window.baseline, window.common
KEYS, LABELS, HEADS = window.KEYS, window.LABELS, window.HEADS
CONTROL = "halfyear_expanding_2007"
OUT = baseline.ref.ROOT / "stable-hurdle-ten-rounds-20261203-v1"
YEARS = (2023, *base.YEARS)
PERIODS = (*map(str, YEARS), "morning")
ANCHORS = tuple(date(y, m, 1) for y in YEARS for m in (1, 7))
ROUNDS = (
    (
        "newcomer_prevalence",
        {"weights": ("inexperience", 0.34)},
        {"weights": ("inexperience", -0.26)},
    ),
    (
        "rider_trainer_signal_agreement",
        {"extra": "connections", "trees": 100},
        {"extra": "connections", "min_leaf": 90},
    ),
    (
        "course_transfer_geometry",
        {"extra": "transfer"},
        {"extra": "transfer", "weights": ("route_shift", 0.30)},
    ),
    (
        "recency_by_regime",
        {"weights": ("regime_recent", 0.52)},
        {"weights": ("regime_recent", 0.78), "l2": 16},
    ),
    (
        "handling_incomplete_training_results",
        {"weights": ("incomplete", -0.40)},
        {"weights": ("incomplete", 0.35)},
    ),
    (
        "course_frequency_balance",
        {"weights": ("route_frequency", 0.32)},
        {"weights": ("route_frequency", -0.25)},
    ),
    (
        "field_ability_distribution",
        {"extra": "distribution"},
        {"extra": "distribution", "trees": 75, "min_leaf": 85},
    ),
    (
        "block_dropout",
        {"feature_fraction": 0.67},
        {"feature_fraction": 0.55, "trees": 120, "l2": 14},
    ),
    (
        "data_availability",
        {"extra": "availability", "weights": ("input_support", -0.25)},
        {"extra": "availability", "weights": ("input_support", 0.30)},
    ),
    (
        "race_context_temperatures",
        {"temperature": "experience"},
        {"temperature": "form_agreement"},
    ),
)


def _anchor(stamp):
    day = date.fromisoformat(stamp)
    return date(day.year, 1 if day.month <= 6 else 7, 1)


def _prepare(rows):
    race = rows.race_id
    field = rows.groupby(race, sort=False)
    starts = rows.jump_starts.clip(0, 12).fillna(0)
    coach = (rows.trainer_venue_jump_top3_rate20 - rows.trainer_jump_top3_rate50) * (
        rows.trainer_venue_jump_starts / (8 + rows.trainer_venue_jump_starts)
    )
    rider = (rows.jockey_venue_jump_top3_rate20 - rows.jockey_jump_top3_rate50) * (
        rows.jockey_venue_jump_starts / (8 + rows.jockey_venue_jump_starts)
    )
    route_gain = rows.recent_route_quality - rows.recent_hurdle_quality
    route_strength = rows.recent_route_support / (rows.recent_route_support + 2)
    form = rows.jump_rank_score3.groupby(race, sort=False).rank(pct=True)
    clock = rows.sed_course_clock.groupby(race, sort=False).rank(pct=True)
    form_agreement = (form - clock).abs()
    valid_sources = (
        rows[["idm", "chokyo_index", "sed_course_clock", "rival_flat_form_margin"]]
        .notna()
        .sum(axis=1)
    )
    blocks = {
        "connections": {
            "goal_coach_rider_agreement": coach * rider,
            "goal_coach_rider_gap": (coach - rider).abs(),
            "goal_coach_rider_min": np.minimum(coach, rider),
            "goal_rider_route_transfer": rider * route_gain,
            "goal_trainer_newcomer_transfer": coach / (1 + starts),
        },
        "transfer": {
            "goal_route_offset": route_strength * route_gain,
            "goal_transfer_unknown": route_gain * (1 - route_strength),
            "goal_trip_change_fatigue": rows.jump_last_distance_delta.abs()
            * (1 + rows.jump_days.clip(0, 500) / 250),
            "goal_cross_race_form_transfer": (
                rows.jump_rank_score3 - rows.flat_rank_score3
            )
            / (1 + starts),
        },
        "distribution": {
            "goal_field_experienced": starts.ge(3)
            .groupby(race, sort=False)
            .transform("mean"),
            "goal_field_strength_width": field.jump_rank_score3.transform("std"),
            "goal_rank_clock_disagreement": form_agreement,
            "goal_field_clock_agreement": form_agreement.groupby(
                race, sort=False
            ).transform("mean"),
            "goal_field_route_spread": field.recent_route_quality.transform("std"),
        },
        "availability": {
            "goal_source_coverage": valid_sources,
            "goal_field_source_coverage": valid_sources.groupby(
                race, sort=False
            ).transform("mean"),
            "goal_route_and_clock_support": np.minimum(
                rows.sed_course_support.clip(0, 10),
                rows.recent_route_support.clip(0, 10),
            ),
            "goal_weak_support_alternate_form": rows.flat_rank_score3
            / (1 + starts + rows.sed_clock_support.fillna(0)),
        },
    }
    return rows.assign(
        **{k: v for block in blocks.values() for k, v in block.items()}
    ), {name: list(columns) for name, columns in blocks.items()}


def _weights(learn, sizes, starts, anchor, setting):
    if setting is None:
        return np.ones(len(learn))
    mode, strength = setting
    group = learn.iloc[starts]
    if mode == "inexperience":
        level = (
            np.add.reduceat(learn.jump_starts.fillna(0).lt(2).to_numpy(float), starts)
            / sizes
        )
    elif mode == "route_shift":
        level = (
            np.add.reduceat(
                learn.jump_last_distance_delta.fillna(0)
                .abs()
                .clip(0, 750)
                .to_numpy(float)
                / 750,
                starts,
            )
            / sizes
        )
    elif mode == "regime_recent":
        age = (
            np.datetime64(anchor) - group.race_date.to_numpy(dtype="datetime64[D]")
        ).astype(float)
        life = np.where(group.open_race.fillna(0).gt(0), 8.0, 4.0)
        level = 2 * np.exp2(-age / (365.25 * life))
    elif mode == "incomplete":
        incomplete = ~np.isfinite(learn.finish_order.to_numpy(float, na_value=np.nan))
        level = np.add.reduceat(incomplete.astype(float), starts) / sizes * 3
    elif mode == "route_frequency":
        segment = group.assign(trip=group.distance.round(-2)).groupby(
            ["venue", "trip"], sort=False
        )
        count = segment.race_id.transform("size").to_numpy(float)
        level = np.log1p(count) / 2
    else:
        c.require(mode == "input_support", "HURDLE_ROUNDS_UNKNOWN_WEIGHTS")
        level = learn.goal_field_source_coverage.to_numpy(float)[starts] / 2
    weight = np.exp(strength * (level - level.mean())).clip(0.3, 3.0)
    return np.repeat(weight / np.average(weight, weights=sizes), sizes)


def _fit(learn, tune, numeric, recipe, anchor, settings):
    ranker = training.ranking
    ranks, sizes, starts, stages = ranker._stage_layout(learn)
    weights = _weights(learn, sizes, starts, anchor, settings.get("weights"))
    stage_weights = np.asarray(recipe["stage_weights"], dtype=float)
    stage_weights /= stage_weights.sum()

    def objective(score, dataset):
        c.require(
            np.array_equal(dataset.get_label(), ranks), "HURDLE_ROUNDS_LABEL_ORDER"
        )
        grad, hess = np.zeros_like(score), np.zeros_like(score)
        for (risk, observed), weight in zip(stages, stage_weights, strict=True):
            p = ranker._stage_prob(score, risk, sizes, starts)
            grad += weight * (p - observed)
            hess += weight * p * (1 - p)
        return weights * grad, np.maximum(
            weights * hess, ranker.race.PROFILE["hessian_floor"]
        )

    estimator = lgb.train(
        {
            **ranker.PARAMS,
            "objective": objective,
            "num_leaves": recipe["leaves"],
            "min_data_in_leaf": settings.get("min_leaf", 55),
            "lambda_l2": settings.get("l2", 10.0),
            **(
                {
                    "feature_fraction": settings["feature_fraction"],
                    "feature_fraction_seed": 439,
                }
                if "feature_fraction" in settings
                else {}
            ),
        },
        lgb.Dataset(
            training._matrix(learn, numeric), label=ranks, feature_name=list(numeric)
        ),
        num_boost_round=settings.get("trees", recipe["trees"]),
    )
    fit_score = estimator.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    shared = training.v7._temperatures(fit_score, tune, "shared")
    spec = {
        "numeric": numeric,
        "temperatures": shared,
        "objective": "top-three-plackett-luce",
    }
    if mode := settings.get("temperature"):
        spec["temperature_context"] = mode
        spec["context_temperatures"] = {}
        regime = _regime(tune, mode)
        for key in (False, True):
            take = regime == key
            n = tune.loc[take, "race_id"].nunique()
            minimum = 10
            if n >= minimum:
                local = training.v7._temperatures(
                    fit_score[take], tune.loc[take], "shared"
                )
                strength = n / (80 + n)
                temperature = np.exp(
                    strength * np.log(local) + (1 - strength) * np.log(shared)
                )
                spec["context_temperatures"][str(key)] = temperature.tolist()
    return estimator, spec


def _regime(rows, mode):
    if mode == "experience":
        level = (
            rows.jump_starts.fillna(0)
            .lt(2)
            .groupby(rows.race_id, sort=False)
            .transform("mean")
        )
        return level.to_numpy() >= 0.4
    return rows.goal_field_clock_agreement.fillna(0.33).to_numpy() > 0.31


def _predict(model, rows, spec):
    if "temperature_context" not in spec:
        return training._probabilities(model, rows, spec)
    result = np.empty((len(rows), len(HEADS)))
    regime = _regime(rows, spec["temperature_context"])
    for key in (False, True):
        mask = regime == key
        if mask.any():
            temp = spec["context_temperatures"].get(str(key), spec["temperatures"])
            result[mask] = training._probabilities(
                model, rows.loc[mask], {**spec, "temperatures": temp}
            )
    return result


def _fold(archive, anchor, design):
    fold = window._fold(archive, anchor, None)
    if anchor.year in base.YEARS:
        c.require(
            fold == design["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_ROUNDS_EVIDENCE_FOLD",
        )
    c.require(
        fold["calibration_last"] <= (anchor - timedelta(days=8)).isoformat(),
        "HURDLE_ROUNDS_LABEL_CUTOFF",
    )
    return fold


def _source(pins):
    read, parquet = baseline.risk.reference._read, baseline.risk.reference._parquet
    design = read(window.OUT / "registration.json", "registration_sha", pins)
    prior = read(window.OUT / "report.json", "report_sha", pins)
    control = parquet(
        window.OUT / "predictions.parquet", prior["predictions_sha"], pins
    )
    archive, morning, active, recipe, release, receipts = base._load_data(pins)
    c.require(
        design["registration_sha"] == prior["registration_sha"]
        and design["control"] == release["v7_release_sha"]
        and recipe == design["recipe"]
        and receipts == prior["morning_receipts"],
        "HURDLE_ROUNDS_SIGNED_INPUTS",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    return archive, morning, recipe, design, prior, control, active, receipts


def _score(rows, forecasts, reference):
    hold = {"development": rows.cohort.isin(("2024", "2025"))}
    hold.update({name: rows.cohort.eq(name) for name in PERIODS})
    return {
        cohort: window._score(
            rows.loc[mask],
            {name: p[mask] for name, p in forecasts.items()},
            [
                (name, reference)
                for name in forecasts
                if name not in (reference, "production_v7")
            ],
        )
        for cohort, mask in hold.items()
    }


def _merit(report, cohort, name, reference):
    metrics = report[cohort]["paired_policy_deltas"][f"{name}__vs__{reference}"]
    reference_scores = report[cohort]["scores"][reference]
    return max(
        metrics[m]["delta"] / reference_scores[m]["loss"] for m in training.METRICS
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (
            __file__,
            window.__file__,
            base.__file__,
            finalist.__file__,
            training.__file__,
            training.ranking.__file__,
        )
    }
    archive, morning, recipe, design, prior, known, active, receipts = _source(pins)
    archive, blocks = _prepare(archive)
    morning, _ = _prepare(morning)
    base_numeric = design["fixed_features"]
    numeric = base_numeric + [field for columns in blocks.values() for field in columns]
    c.require(
        not set(numeric).intersection(KEYS + LABELS)
        and all("odds" not in f for f in numeric),
        "HURDLE_ROUNDS_PREDICTOR_CONTRACT",
    )
    folds = {anchor: _fold(archive, anchor, design) for anchor in ANCHORS}
    learn_tune = {
        anchor: (
            archive.loc[archive.race_date.between(f["fit_first"], f["fit_last"])],
            archive.loc[
                archive.race_date.between(f["calibration_first"], f["calibration_last"])
            ],
        )
        for anchor, f in folds.items()
    }
    target = pd.concat(
        [
            archive.loc[archive.race_date.str[:4].eq(period)].assign(cohort=period)
            for period in PERIODS[:-1]
        ]
        + [morning.assign(cohort="morning")],
        ignore_index=True,
    )
    replay_anchors = target.race_date.map(_anchor)
    registered = c.seal(
        {
            "source_files": pins,
            "control_report_sha": prior["report_sha"],
            "round_recipes": ROUNDS,
            "refit_folds": {str(k): v for k, v in folds.items()},
            "original_recipe": recipe,
            "morning_receipts": receipts,
            "conditions": "2024/25 rank; every year and saved morning must each improve all 3",
            "reuses_saved_morning_and_archive_confirmation_across_rounds": True,
            "same_day_jra_odds_in_predictors": False,
            "qualification_is_training_recipe_only": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    digest = registered["registration_sha"]
    control = np.empty((len(target), len(HEADS)))
    frozen = ~target.cohort.eq("2023")
    baseline._align(target.loc[frozen], known, [*KEYS, *LABELS])
    control[frozen] = known[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    early_fits = {}
    for anchor in ANCHORS[:2]:
        learn, tune = learn_tune[anchor]
        model, spec = training._model(learn, tune, recipe, base_numeric)
        take = replay_anchors.eq(anchor)
        control[take] = training._probabilities(model, target.loc[take], spec)
        early_fits[str(anchor)] = _persist_fit(
            store, "original_2023", anchor, model, spec
        )
    production = np.empty_like(control)
    for cohort in PERIODS:
        take = target.cohort.eq(cohort)
        production[take] = base._aligned(target.loc[take], cohort, active)
    np.testing.assert_array_equal(
        production[frozen], known[[f"production_v7_{h}" for h in HEADS]]
    )
    incumbent_name, incumbent = CONTROL, control
    lineage, all_rounds = [CONTROL], []
    for number, (title, *settings) in enumerate(ROUNDS, 1):
        forecasts, fits = {incumbent_name: incumbent, "production_v7": production}, {}
        for variant, mode in enumerate(settings, 1):
            name = f"r{number:02d}_{variant}"
            values = np.empty((len(target), len(HEADS)))
            columns = [*base_numeric, *blocks.get(mode.get("extra"), ())]
            hashes = {}
            for anchor, (learn, tune) in learn_tune.items():
                model, spec = _fit(learn, tune, columns, recipe, anchor, mode)
                hashes[str(anchor)] = _persist_fit(store, name, anchor, model, spec)
                take = replay_anchors.eq(anchor)
                fitted = target.loc[take]
                values[take] = _predict(model, fitted, spec)
                saved = fitted.loc[fitted.cohort.eq("morning")]
                if not saved.empty:
                    np.testing.assert_array_equal(
                        _predict(model, saved, spec),
                        _predict(
                            model,
                            saved.assign(**baseline.deployed.PRICE_MUTATION),
                            spec,
                        ),
                    )
            forecasts[name] = values
            forecasts[f"{name}_half"] = (incumbent + values) / 2
            fits[name] = hashes
        results = _score(target, forecasts, incumbent_name)
        candidates = set(forecasts) - {incumbent_name, "production_v7"}
        proposed = sorted(
            candidates,
            key=lambda n: (_merit(results, "development", n, incumbent_name), n),
        )
        qualified = [
            name
            for name in proposed
            if all(
                _merit(results, group, name, incumbent_name) < 0 for group in PERIODS
            )
        ]
        next_name = qualified[0] if qualified else incumbent_name
        predictions = target[[*KEYS, *LABELS, "cohort"]].assign(
            **{
                f"{name}_{head}": matrix[:, j]
                for name, matrix in forecasts.items()
                for j, head in enumerate(HEADS)
            }
        )
        path = store.write_parquet(
            f"round-{number:02d}/predictions.parquet", predictions
        )
        report = c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "previous_report_sha": digest,
                "round": number,
                "hypothesis_family": title,
                "base": incumbent_name,
                "proposed": proposed,
                "qualified": qualified,
                "next_base": next_name,
                "evaluation": results,
                "fits": fits,
                "prediction_sha": c.file_sha(path),
                "odds_mutation_invariant": True,
            },
            "report_sha",
        )
        round_path = store.write_json(f"round-{number:02d}/report.json", report)
        digest = report["report_sha"]
        lineage.append(next_name)
        all_rounds.append(
            {
                "file": str(round_path.relative_to(store.root)),
                "sha256": c.file_sha(round_path),
                "report_sha": digest,
            }
        )
        incumbent_name, incumbent = next_name, forecasts[next_name]
        print(
            number,
            title,
            "baseline",
            incumbent_name,
            "qualified",
            qualified,
            flush=True,
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "rounds": all_rounds,
                "adoptable_training_chain": lineage,
                "actual_candidate_refits": len(ROUNDS) * 2 * len(ANCHORS),
                "original_2023_fits": early_fits,
                "candidate_configurations": len(ROUNDS) * 4,
                "current_serving_changed": False,
            },
            "report_sha",
        ),
    )


def _persist_fit(store, name, anchor, model, spec):
    files = {
        store.write_bytes(
            f"models/{name}/{anchor}.txt", model.model_to_string().encode()
        ),
        store.write_json(f"models/{name}/{anchor}.json", spec),
    }
    return {str(path.relative_to(store.root)): c.file_sha(path) for path in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
