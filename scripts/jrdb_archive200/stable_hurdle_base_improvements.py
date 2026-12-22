"""Test fixed obstacle base-model changes with expanding semester retraining."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import stable_hurdle_training_window_study as previous

base, finalist, training, common = (
    previous.base,
    previous.finalist,
    previous.training,
    previous.common,
)
baseline = previous.baseline
KEYS, LABELS, HEADS = previous.KEYS, previous.LABELS, previous.HEADS
REFERENCE = "halfyear_expanding_2007"
OUT = baseline.ref.ROOT / "stable-hurdle-base-improvements-20261203-v1"
STAGES = {
    "win": (1.5, 1.0, 1.0),
    "close_win": (1.2, 1.0, 0.85),
    "top2": (1.0, 1.5, 1.0),
    "top3": (1.0, 1.0, 1.5),
    "places": (1.0, 1.4, 1.5),
}
RECIPES = {
    **{f"stage_{name}": {"stages": stages} for name, stages in STAGES.items()},
    **{f"recent_{years}y": {"half_life": years} for years in (4, 8, 12)},
    "paid_depth": {"depth_weight": True},
    "regularized": {"leaves": 7, "trees": 125, "min_leaf": 105, "l2": 22},
    "shallow": {"leaves": 5, "trees": 150, "min_leaf": 70, "l2": 15},
    "interaction": {"extra": "reliability"},
    "field_relative": {"extra": "field"},
    "relative_reliability": {"extra": "both"},
    "interaction_recent": {"extra": "reliability", "half_life": 8},
    "relative_depth": {"extra": "field", "depth_weight": True},
    "stage_temperature": {"calibration": "stage"},
    "stage_and_recency": {"stages": STAGES["close_win"], "half_life": 8},
    "direct_places": {"objective": "multiclass", "trees": 75},
    "direct_places_balanced": {
        "objective": "multiclass",
        "trees": 75,
        "class_weight": (2, 2, 2, 1),
    },
    "direct_places_recent": {"objective": "multiclass", "trees": 75, "half_life": 8},
}
ENSEMBLES = {
    "model_average_objectives": ("stage_win", "stage_top2", "stage_top3"),
    "model_average_representations": ("regularized", "interaction", "field_relative"),
    "model_average_recent": (REFERENCE, "recent_4y", "recent_8y"),
}


def _represent(rows):
    """Add continuous support and field-relative views of existing JRDB inputs."""
    age = rows.jump_days.clip(0, 730).astype(float)
    jump = rows.jump_starts.fillna(0).clip(0, 20).astype(float)
    experience = jump / (jump + 2)
    freshness = np.exp(-age / 120).fillna(0)
    reliability = {
        "known_hurdle_ability": experience * rows.jump_rank_score3,
        "fresh_hurdle_ability": freshness * rows.jump_rank_score3,
        "flat_ability_when_new": (1 - experience) * rows.flat_rank_score3,
        "recent_route_covered": rows.recent_route_quality
        * (rows.recent_route_support / (rows.recent_route_support + 0.75)),
        "coach_course_vs_overall": (
            rows.trainer_venue_jump_top3_rate20 - rows.trainer_jump_top3_rate50
        )
        * (rows.trainer_venue_jump_starts / (rows.trainer_venue_jump_starts + 8)),
        "rider_course_vs_overall": (
            rows.jockey_venue_jump_top3_rate20 - rows.jockey_jump_top3_rate50
        )
        * (rows.jockey_venue_jump_starts / (rows.jockey_venue_jump_starts + 8)),
    }
    groups = rows.groupby([rows.race_date, rows.race_id], sort=False)
    field = {}
    for name in (
        "idm",
        "kyusha_index",
        "chokyo_index",
        "recent_hurdle_quality",
        "recent_route_completion",
        "sed_clock_quality",
        "rival_flat_form_margin",
    ):
        median = groups[name].transform("median").astype(float)
        spread = (
            (rows[name].astype(float) - median)
            .abs()
            .groupby([rows.race_date, rows.race_id], sort=False)
            .transform("median")
        )
        field[f"{name}_field_position"] = (
            (rows[name] - median) / (spread + 1e-3)
        ).clip(-8, 8)
        field[f"{name}_field_coverage"] = (
            groups[name].transform("count") / rows.field_size
        )
    context = {
        "reliability": list(reliability),
        "field": list(field),
        "both": [*reliability, *field],
    }
    return rows.assign(**reliability, **field), context


def _partitions(data, anchor):
    fold = previous._fold(data, anchor, None)
    lower, upper = (
        date.fromisoformat(fold["fit_last"]),
        date.fromisoformat(fold["calibration_last"]),
    )
    assert lower < upper < anchor
    phases = tuple(
        data.loc[data.race_date.between(fold[f"{span}_first"], fold[f"{span}_last"])]
        for span in ("fit", "calibration")
    )
    return phases, fold


def _coherent(logits, sizes):
    """Normalize mutually exclusive finishing slots to the whole field."""
    result = np.empty((len(logits), 3))
    starts = np.r_[0, sizes.cumsum()[:-1]]
    for size in np.unique(sizes):
        index = starts[sizes == size, None] + np.arange(size)
        mass = softmax(logits[index], axis=2).clip(1e-10)
        target = np.array([1, 1, 1, size - 3], dtype=float)
        for _ in range(350):
            mass *= (target[None, :] / mass.sum(axis=1).clip(1e-15))[:, None, :]
            mass /= mass.sum(axis=2, keepdims=True)
            if np.max(np.abs(mass.sum(axis=1) - target)) < 2e-11:
                break
        result[index] = np.cumsum(mass[:, :, :3], axis=2)
    common.require(
        np.isfinite(result).all()
        and (np.diff(result, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(result, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0
        ),
        "HURDLE_BASE_COHERENT_RANK_MASS",
    )
    return result.clip(0, 1)


def _fit(learn, tune, config, numeric, anchor):
    ranking = training.ranking
    ranks, counts, starts, stages = ranking._stage_layout(learn)
    weights = np.ones(len(learn))
    if half_life := config.get("half_life"):
        age = np.datetime64(anchor) - learn.race_date.to_numpy(dtype="datetime64[D]")
        weights *= np.exp2(-age.astype(float) / (365.25 * half_life))
        weights /= weights.mean()
    params = {
        **ranking.PARAMS,
        "num_leaves": config.get("leaves", 13),
        "min_data_in_leaf": config.get("min_leaf", 55),
        "lambda_l2": config.get("l2", 10.0),
    }
    rounds = config.get("trees", 100)
    objective = config.get("objective", "plackett_luce")
    if objective == "multiclass":
        params.update(objective="multiclass", num_class=4, boost_from_average=True)
        labels = ranks - 1
        weights *= np.asarray(config.get("class_weight", (1, 1, 1, 1)))[labels]
        dataset = lgb.Dataset(
            training._matrix(learn, numeric),
            label=labels,
            weight=weights,
            feature_name=list(numeric),
        )
        model = lgb.train(params, dataset, num_boost_round=rounds)
        logits = model.predict(
            training._matrix(tune, numeric), raw_score=True, num_threads=1
        )
        layout = training.labels._fast_layout(tune)
        runners = len(tune)

        def validation(log_temp):
            p = _coherent(logits / np.exp(log_temp), layout[0])
            events = training.evaluation._events(tune, p, layout)
            first, second, paid = (events[name] for name in training.METRICS)
            return first[0].sum() / first[1].sum() + (
                10 * (second[0].sum() + paid[0].sum()) / (runners + paid[1].sum())
            )

        fit = minimize_scalar(
            validation, bounds=(-0.35, 0.85), method="bounded", options={"xatol": 0.02}
        )
        common.require(fit.success, "HURDLE_BASE_DIRECT_CALIBRATION")
        return model, {
            "numeric": numeric,
            "objective": objective,
            "temperature": float(np.exp(fit.x)),
        }

    stages_weight = np.broadcast_to(
        np.asarray(config.get("stages", (1, 1, 1)), dtype=float)[:, None],
        (3, len(learn)),
    ).copy()
    if config.get("depth_weight"):
        stages_weight[1] *= np.where(counts <= 7, 1.35, 1.0).repeat(counts)
        stages_weight[2] *= np.where(counts <= 7, 0.50, 1.05).repeat(counts)
    stages_weight /= stages_weight.sum(axis=0)

    def joint(score, source):
        common.require(
            np.array_equal(source.get_label(), ranks), "HURDLE_BASE_PL_LABEL_ORDER"
        )
        grad, hess = np.zeros_like(score), np.zeros_like(score)
        for (risk, observed), weight in zip(stages, stages_weight, strict=True):
            chance = ranking._stage_prob(score, risk, counts, starts)
            grad += weight * (chance - observed)
            hess += weight * chance * (1 - chance)
        return weights * grad, np.maximum(
            weights * hess, ranking.race.PROFILE["hessian_floor"]
        )

    dataset = lgb.Dataset(
        training._matrix(learn, numeric), label=ranks, feature_name=list(numeric)
    )
    model = lgb.train({**params, "objective": joint}, dataset, num_boost_round=rounds)
    score = model.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    temps = training.v7._temperatures(score, tune, config.get("calibration", "shared"))
    return model, {"numeric": numeric, "objective": objective, "temperatures": temps}


def _predict(model, spec, rows):
    if spec["objective"] != "multiclass":
        return training._probabilities(model, rows, spec)
    sizes = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    raw = model.predict(
        training._matrix(rows, spec["numeric"]), raw_score=True, num_threads=1
    )
    return _coherent(raw / spec["temperature"], sizes)


def _forecast(rows, labels, models):
    old = labels.reset_index(drop=True)
    baseline._align(rows, old, [*KEYS, *LABELS])
    values = {
        name: old[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
        for name in (REFERENCE, "production_v7")
    }
    anchors = np.array(
        [previous._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
    )
    for name in RECIPES:
        p = np.empty((len(rows), 3))
        for anchor in np.unique(anchors):
            take = anchors == anchor
            model, spec = models[anchor, name]
            part = rows.loc[take]
            p[take] = _predict(model, spec, part)
            if old.cohort.iat[0] == "morning":
                np.testing.assert_array_equal(
                    p[take],
                    _predict(
                        model, spec, part.assign(**baseline.deployed.PRICE_MUTATION)
                    ),
                )
        values[name] = p
    for name, members in ENSEMBLES.items():
        values[name] = np.mean([values[member] for member in members], axis=0)
    return (
        rows[[*KEYS, *LABELS]]
        .assign(cohort=old.cohort.iat[0])
        .assign(
            **{
                f"{name}_{head}": values[name][:, slot]
                for name, slot, head in (
                    (n, i, h) for n in values for i, h in enumerate(HEADS)
                )
            }
        )
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    modules = (previous, base, finalist, training)
    pins = {
        str(Path(f)): common.file_sha(Path(f))
        for f in (__file__, *(m.__file__ for m in modules))
    }
    read = baseline.risk.reference._read
    registration = read(previous.OUT / "registration.json", "registration_sha", pins)
    report = read(previous.OUT / "report.json", "report_sha", pins)
    old = baseline.risk.reference._parquet(
        previous.OUT / "predictions.parquet", report["predictions_sha"], pins
    )
    archive, morning, _, recipe, release, receipts = base._load_data(pins)
    common.require(
        registration["registration_sha"] == report["registration_sha"]
        and registration["control"] == release["v7_release_sha"]
        and registration["recipe"] == recipe
        and registration["morning_input_contract"]
        and receipts == report["morning_receipts"],
        "HURDLE_BASE_REFERENCE_BINDING",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    archive, extras = _represent(archive)
    morning, _ = _represent(morning)
    features = registration["fixed_features"]
    columns = {
        name: [*features, *extras.get(conf.get("extra"), [])]
        for name, conf in RECIPES.items()
    }
    common.require(
        all(
            all("odds" not in c.lower() and c not in LABELS for c in schema)
            for schema in columns.values()
        ),
        "HURDLE_BASE_MODEL_INPUT_FORBIDDEN",
    )
    registered = common.seal(
        {
            "input_files": pins,
            "recipe": recipe,
            "reference": REFERENCE,
            "candidate_recipes": RECIPES,
            "ensembles": ENSEMBLES,
            "features": columns,
            "archived_input_limit": registration["archived_input_limit"],
            "morning_receipts": receipts,
            "no_same_day_odds": True,
            "schedule": "Jan and Jul; expanding 2007 onward, previous year calibration, outcome cutoff D−8",
            "selection": "Freeze development shortlist by all-three improvement vs half-year base on 2024–25 only; then compare 2026 and saved morning.",
            "evaluation_dates_seen_in_prior_research": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    models, fits = {}, {}
    for anchor in previous.ANCHORS:
        (learn, tune), fold = _partitions(archive, anchor)
        common.require(
            fold == registration["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_BASE_HALF_YEAR_COHORT",
        )
        fits[str(anchor)] = {"dates": fold, "models": {}}
        for name, config in RECIPES.items():
            model, spec = _fit(learn, tune, config, columns[name], anchor)
            model_path = store.write_bytes(
                f"models/{anchor}/{name}/model.txt", model.model_to_string().encode()
            )
            spec_path = store.write_json(
                f"models/{anchor}/{name}/model-inputs.json", spec
            )
            fits[str(anchor)]["models"][name] = {
                "model_sha": common.file_sha(model_path),
                "spec_sha": common.file_sha(spec_path),
                "iterations": model.current_iteration(),
            }
            models[anchor, name] = lgb.Booster(model_file=str(model_path)), spec
        print(anchor, len(learn), len(tune), len(RECIPES), flush=True)

    sections = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    sections["morning"] = morning
    scored = pd.concat(
        [
            _forecast(rows, old.loc[old.cohort.eq(name)], models)
            for name, rows in sections.items()
        ],
        ignore_index=True,
    )
    evidence = store.write_parquet("predictions.parquet", scored)
    names = [*RECIPES, *ENSEMBLES]

    def score(periods):
        rows = scored.loc[scored.cohort.isin(periods)]
        return previous._score(
            rows,
            {
                name: rows[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
                for name in ("production_v7", REFERENCE, *names)
            },
            [(name, REFERENCE) for name in names],
        )

    def improves(name, outcome):
        return all(
            v["delta"] < 0
            for v in outcome["paired_policy_deltas"][
                f"{name}__vs__{REFERENCE}"
            ].values()
        )

    dev = score(("2024", "2025"))
    shortlist = [name for name in names if improves(name, dev)]
    confirm = {period: score((period,)) for period in sections}
    approved = [
        name
        for name in shortlist
        if all(
            improves(name, confirm[p]) and name in confirm[p]["all_three_lower_than_v7"]
            for p in ("2026", "morning")
        )
    ]
    report = common.seal(
        {
            "registration_sha": registered["registration_sha"],
            "report_status": "complete",
            "learned_tree_fits": len(previous.ANCHORS) * len(RECIPES),
            "candidate_count": len(names),
            "fits": fits,
            "shortlist_2024_2025": shortlist,
            "eligible_shadow_candidates": approved,
            "development": dev,
            "periods": confirm,
            "predictions_sha": common.file_sha(evidence),
            "saved_morning_same_day_odds_mutation_invariant": True,
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
