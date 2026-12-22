"""Train the flat foundation at fixed half-year cutoffs with alternate inputs or objectives."""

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

from . import refine_stable_features as blocks
from . import stable_flat_walkforward_retrain as flat
from . import stable_production_training as production

c, r = flat.c, flat.refinement
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = flat.production.ROOT / "stable-flat-base-improvement-20261203-v1"
DEVELOPMENT = ("2024", "2025")
METRICS = tuple(flat.comparison.METRICS)
FEATURE_BLOCKS = {
    "ability_trend": ("history_consistency", "history_trend"),
    "course_fit": ("course_fit", "rest_context"),
    "pedigree_people": ("pedigree_context", "people_context"),
}
ARMS = {
    "control": {},
    "ability_trend": {"feature_blocks": ("ability_trend",)},
    "course_fit": {"feature_blocks": ("course_fit",)},
    "pedigree_people": {"feature_blocks": ("pedigree_people",)},
    "combined_form": {"feature_blocks": tuple(FEATURE_BLOCKS)},
    "recent_decay": {"decay_years": 4},
    "recent_plus_form": {
        "decay_years": 4,
        "feature_blocks": ("ability_trend", "course_fit"),
    },
    "winner_weighted": {"weights": (2, 1, 1)},
    "placing_weighted": {"weights": (1, 1.45, 1.6)},
    "depth_weighted": {"weights": (1, 1.25, 1.15), "small_field_third_factor": 0.45},
    "reduced_reference": {"reference_offset": 0.30},
    "richer_trees": {
        "tree_overrides": {"trees": 90, "learning_rate": 0.055, "num_leaves": 39}
    },
    "small_leaves": {
        "tree_overrides": {
            "trees": 82,
            "learning_rate": 0.06,
            "num_leaves": 15,
            "min_data_in_leaf": 180,
        }
    },
}


def _join_features(frame, path, columns):
    support = pd.read_parquet(path, columns=[*KEYS, *columns])
    return flat._join(frame, support, columns)


def _load(pins):
    rows, morning, form, archive, manifest, numeric, cats, limit = flat._inputs(pins)
    active, controls = flat.production.load(pins)
    extra = [
        col
        for group in FEATURE_BLOCKS.values()
        for block in group
        for col in blocks.BLOCKS[block]
    ]
    c.require(
        len(extra) == len(set(extra)) and not set(extra).intersection(numeric + cats),
        "FLAT_BASE_STUDY_FEATURES",
    )
    rows = _join_features(rows, flat.SOURCE / "features.parquet", extra)
    raw_morning = _join_features(
        morning, flat.SOURCE / "morning-replay/morning-features.parquet", extra
    )
    projected, receipts = flat._clock_morning(
        raw_morning, controls, form, archive, manifest
    )
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, form).T, strict=True))
    )
    wanted = [*numeric, *flat.CLOCK]
    return rows, projected, wanted, cats, controls, active, receipts, limit


def _columns(numeric, arm):
    return [
        *numeric,
        *(
            field
            for family in arm.get("feature_blocks", ())
            for block in FEATURE_BLOCKS[family]
            for field in blocks.BLOCKS[block]
        ),
    ]


def _objective(rows, archive_anchor, arm):
    if not {"weights", "decay_years", "small_field_third_factor"}.intersection(arm):
        return r._weighted_objective(
            rows, "reference_residual", None, int(archive_anchor[:4])
        )
    ranks, sizes, starts, stages = r.rank._stage_layout(rows)
    weights = np.broadcast_to(
        np.asarray(arm.get("weights", (1, 1, 1)), dtype=float)[:, None], (3, len(rows))
    ).copy()
    if "small_field_third_factor" in arm:
        weights[2, np.repeat(sizes <= 7, sizes)] *= arm["small_field_third_factor"]
    weights /= weights.sum(axis=0)
    if "decay_years" in arm:
        age = (
            np.datetime64(archive_anchor)
            - rows.race_date.to_numpy(dtype="datetime64[D]")
        ).astype(float)
        weights *= 0.30 + 0.70 * np.exp2(-age / (365.25 * arm["decay_years"]))

    def loss(score, dataset):
        c.require(
            np.array_equal(dataset.get_label(), ranks), "FLAT_BASE_STUDY_LABEL_ORDER"
        )
        gradient, hessian = np.zeros_like(score), np.zeros_like(score)
        for (risk, actual), weight in zip(stages, weights, strict=True):
            p = r.rank._stage_prob(score, risk, sizes, starts)
            gradient += weight * (p - actual)
            hessian += weight * p * (1 - p)
        return gradient, np.maximum(hessian, r.rank.race.PROFILE["hessian_floor"])

    return ranks, loss


def _predict(model, frame, spec):
    size = r.odds.sizes_from_ids(frame.race_id.to_numpy())
    raw = model.predict(design_matrix(frame, spec), raw_score=True, num_threads=1)
    raw += (spec["reference_offset"] / 0.65) * r._offset(frame)
    probs = r._marginals(raw, size, spec["temperatures"])
    return frame[KEYS].assign(**dict(zip(HEADS, probs.T, strict=True)))


def _fit(rows, morning, rules, config, wanted, categorical, names, store):
    train, tune = production._split(rows, "flat", rules, config, rows.race_date.max())
    archive = rows.loc[
        rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])
    ]
    saved = morning.loc[
        morning.race_date.ge(rules["anchor"])
        & morning.race_date.lt(rules["next_anchor"])
    ]
    maps, seen = category_maps(train, categorical)
    feature_sets = {name: _columns(wanted, ARMS[name]) for name in names}
    union = list(
        dict.fromkeys(field for columns in feature_sets.values() for field in columns)
    )
    layout = {
        "numeric": union,
        "categorical": categorical,
        "cat_maps": maps,
        "observed_categories": seen,
    }
    x, xx = [design_matrix(frame, layout) for frame in (train, tune)]
    indices = {field: n for n, field in enumerate(union + categorical)}
    train_offset, tune_offset = r._offset(train), r._offset(tune)
    predictions, fits = {}, {}
    for name, numeric in feature_sets.items():
        arm, profile = (
            ARMS[name],
            {**r.PROFILES["deep"], **ARMS[name].get("tree_overrides", {})},
        )
        coefficient = arm.get("reference_offset", 0.65)
        use = [indices[key] for key in numeric + categorical]
        features = numeric + categorical
        ranks, objective = _objective(train, rules["anchor"], arm)
        data = lgb.Dataset(
            np.asfortranarray(x[:, use]),
            label=ranks,
            feature_name=features,
            categorical_feature=categorical,
            init_score=coefficient / 0.65 * train_offset,
        )
        model = lgb.train(
            {
                **r.rank.PARAMS,
                "objective": objective,
                **{
                    k: profile[k]
                    for k in (
                        "num_leaves",
                        "learning_rate",
                        "min_data_in_leaf",
                        "lambda_l2",
                    )
                },
            },
            data,
            num_boost_round=profile["trees"],
        )
        c.require(
            model.feature_name() == features
            and model.current_iteration() == profile["trees"],
            "FLAT_BASE_STUDY_FIT",
        )
        score = (
            model.predict(xx[:, use], raw_score=True, num_threads=1)
            + coefficient / 0.65 * tune_offset
        )
        spec = {
            **layout,
            "numeric": numeric,
            "reference_offset": coefficient,
            "temperatures": r._temperatures(score, tune, "stage"),
        }
        path = f"models/{rules['anchor']}/{name}"
        weight_path = store.write_bytes(
            f"{path}/model.txt", model.model_to_string().encode()
        )
        spec_path = store.write_json(f"{path}/model-inputs.json", spec)
        loaded = lgb.Booster(model_file=str(weight_path))
        replay = _predict(loaded, archive, spec)
        captured = None
        if len(saved):
            captured = _predict(loaded, saved, spec)
            mutated = saved.assign(
                win_odds=900.0,
                place_odds=75.0,
                odds10_win=1.01,
                jra_win_odds=3,
                jra_place_odds_low=80,
                jra_place_odds_high=90,
            )
            np.testing.assert_array_equal(
                captured[HEADS], _predict(loaded, mutated, spec)[HEADS]
            )
        predictions[name] = replay, captured
        fits[name] = {
            "trees": model.current_iteration(),
            "trained_through": train.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "files": {
                str(f.relative_to(store.root)): c.file_sha(f)
                for f in (weight_path, spec_path)
            },
        }
        print(rules["anchor"], name, flush=True)
    return predictions, fits


def _panels(controls, periods):
    return {
        side: {
            period: flat.p.Panel(
                saved
                if period == "morning"
                else historical.loc[historical.race_date.str[:4].eq(period)]
            )
            for period in periods
        }
        for side, (historical, saved) in controls.items()
    }


def _summaries(panels, forecasts):
    result = {}
    for side, slices in panels.items():
        result[side] = {}
        for arm, prediction in forecasts.items():
            events, current = {}, {}
            for period, panel in slices.items():
                source = prediction[1] if period == "morning" else prediction[0]
                incumbent = forecasts["control"][1 if period == "morning" else 0]
                matched = flat._join(panel.rows[KEYS], source, HEADS)[HEADS].to_numpy(
                    float
                )
                base = flat._join(panel.rows[KEYS], incumbent, HEADS)[HEADS].to_numpy(
                    float
                )
                panel.check(matched)
                our_events = flat.comparison._vector_scores(panel, matched)
                events[period] = (
                    flat.comparison._vector_scores(panel, base),
                    our_events,
                    panel.days,
                )
                current[period] = panel.base, our_events, panel.days
            cohorts = [period for period in slices if period != "morning"]
            keys = {period: [period] for period in slices}
            if len(cohorts) > 1:
                keys["pooled"] = cohorts
            result[side][arm] = {
                "vs_halfyear_foundation": {
                    k: flat.comparison._summary(events, v) for k, v in keys.items()
                },
                "vs_v16": {
                    k: flat.comparison._summary(current, v) for k, v in keys.items()
                },
            }
    return result


def _combine(dated):
    return {
        name: (
            pd.concat([batch[name][0] for batch in dated], ignore_index=True),
            pd.concat(saved, ignore_index=True)
            if (
                saved := [
                    batch[name][1] for batch in dated if batch[name][1] is not None
                ]
            )
            else None,
        )
        for name in dated[0]
    }


def _select(scores):
    chosen = {"control"}
    for variants in scores.values():
        values = {
            k: v["vs_halfyear_foundation"]["pooled"]
            for k, v in variants.items()
            if k != "control"
        }
        chosen.update(
            sorted(
                values,
                key=lambda k: (
                    not values[k]["all_three_improved"],
                    max(
                        values[k]["delta"][m] / values[k]["reference"][m]
                        for m in METRICS
                    ),
                    k,
                ),
            )[:3]
        )
    return [name for name in ARMS if name in chosen]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    sources = (
        __file__,
        flat.__file__,
        production.__file__,
        blocks.__file__,
        r.__file__,
        r.rank.__file__,
    )
    pins = {str(Path(f).resolve()): c.file_sha(Path(f)) for f in sources}
    rows, morning, numeric, cats, controls, active, receipts, limit = _load(pins)
    policy = production.policy()
    pins[str(production.CONFIG)] = c.file_sha(production.CONFIG)
    rules = {
        year: [production.period(date(int(year), month, 1), policy) for month in (1, 7)]
        for year in (*DEVELOPMENT, "2026")
    }
    registered = c.seal(
        {
            "inputs": pins,
            "recipes": ARMS,
            "folds": rules,
            "fixed_clock_base": numeric,
            "categorical": cats,
            "v16_release": active,
            "historic_source_limit": limit,
            "target_day_jra_win_place_odds_used": False,
            "selection": "Three per surface frozen using only 2024–25, rank by three-head improvement then worst relative delta.",
            "confirmation": "2026 and signed saved morning displayed separately; already available in earlier studies.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    fits = {}

    def execute(years, names):
        rounds = []
        for year in years:
            for rule in rules[year]:
                predictions, details = _fit(
                    rows, morning, rule, policy, numeric, cats, names, store
                )
                rounds.append(predictions)
                fits[rule["anchor"]] = details
        return _combine(rounds)

    development = _summaries(
        _panels(controls, DEVELOPMENT), execute(DEVELOPMENT, list(ARMS))
    )
    finalists = _select(development)
    selection = c.seal(
        {
            "registration_sha": registered["registration_sha"],
            "finalists": finalists,
            "development": development,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    predicted = execute(("2026",), finalists)
    # Reproduce the currently registered candidate bytes at its exact July anchor.
    existing = flat.production._doc(
        production.OUTPUT / "2026-07-01/report.json", "report_sha", {}
    )
    for file, checksum in existing["models"]["flat"]["files"].items():
        target = store.root / "models/2026-07-01/control" / Path(file).name
        c.require(
            c.file_sha(target) == checksum, "FLAT_BASE_STUDY_PRODUCTION_TRAINING_PARITY"
        )
    confirmation = _summaries(_panels(controls, ("2026", "morning")), predicted)
    outputs = {}
    for name, (archive, observed) in predicted.items():
        for role, frame in (("archive", archive), ("morning", observed)):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            outputs[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "fits": fits,
                "development": development,
                "confirmation": confirmation,
                "prediction_sha": outputs,
                "morning_receipts": receipts,
                "production_training_control_reproduced": True,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
