"""Relearn dirt probabilities under grouped resampling and feature constraints."""

from __future__ import annotations

import argparse
from datetime import date
from itertools import product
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

from . import stable_flat_rival_base_study as reference

flat, train, scores, c = reference.flat, reference.train, reference.scores, reference.c
KEYS, HEADS = flat.KEYS, flat.HEADS
DEV = ("2024", "2025")
OUT = flat.production.ROOT / "stable-dirt-resampling-study-20261203-v1"
TREES = {
    "day_a": {"day_seed": 271},
    "day_b": {"day_seed": 509},
    "columns": {"feature_fraction": 0.74, "feature_fraction_seed": 641},
    "both": {"day_seed": 733, "feature_fraction": 0.78, "feature_fraction_seed": 811},
    "monotone_idm": {"monotone": ["idm", "relative_idm_rank", "relative_idm_gap"]},
}
BLENDS = {
    **{k: {k: 1.0} for k in TREES},
    "day_pair": {"day_a": 0.5, "day_b": 0.5},
    "columns_pair": {"columns": 0.5, "both": 0.5},
    "diversified": dict.fromkeys(("day_a", "day_b", "columns", "both"), 0.25),
    **{
        f"diversified_{int(100 * weight)}": {
            "control": 1 - weight,
            **dict.fromkeys(("day_a", "day_b", "columns", "both"), weight / 4),
        }
        for weight in (0.25, 0.5, 0.75)
    },
    **{
        f"monotone_{int(100 * weight)}": {"control": 1 - weight, "monotone_idm": weight}
        for weight in (0.25, 0.5)
    },
    "all_five": dict.fromkeys(TREES, 0.20),
}


def _source(pins):
    rows, morning, form, archive, manifest, numeric, cats, limit = flat._inputs(pins)
    active, controls = flat.production.load(pins)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, form).T, strict=True))
    )
    morning, refs = flat._clock_morning(morning, controls, form, archive, manifest)
    return (
        rows,
        morning,
        numeric + flat.CLOCK,
        cats,
        {"dirt": controls["dirt"]},
        active,
        refs,
        limit,
    )


def _day_weights(rows, seed):
    groups, days = pd.factorize(rows.race_date, sort=True)
    draws = np.clip(
        np.random.default_rng(seed).lognormal(0, 0.38, len(days)), 0.30, 2.10
    )
    weights = draws[groups]
    return weights / weights.mean()


def _objective(rows, anchor, settings):
    ranks, base = flat.refinement._weighted_objective(
        rows, "reference_residual", None, anchor.year
    )
    if "day_seed" not in settings:
        return ranks, base
    scale = _day_weights(rows, settings["day_seed"])

    def objective(scores, data):
        grad, hess = base(scores, data)
        return scale * grad, scale * hess

    return ranks, objective


def _half(rows, saved, numeric, categories, rules, config, names, store, pins):
    before, end = rules["anchor"], rules["next_anchor"]
    learn, tune = train._split(rows, "flat", rules, config, rows.race_date.max())
    test = rows.loc[
        rows.track_code.eq(2) & rows.race_date.ge(before) & rows.race_date.lt(end)
    ]
    morning = saved.loc[
        saved.track_code.eq(2) & saved.race_date.ge(before) & saved.race_date.lt(end)
    ]
    control, spec = reference._lookup(pins, before)
    c.require(
        spec["numeric"] == numeric and control.current_iteration() == 82,
        "DIRT_RESAMPLE_CONTROL",
    )
    output = {
        "control": (
            flat._predict(control, test, spec),
            flat._predict(control, morning, spec) if len(morning) else None,
        ),
    }
    maps, seen = category_maps(learn, categories)
    layout = {
        "numeric": numeric,
        "categorical": categories,
        "cat_maps": maps,
        "observed_categories": seen,
        "reference_offset": 0.65,
    }
    ranker = flat.refinement
    spec = {**ranker.PROFILES["deep"], **config["flat_recipe"]["tree_overrides"]}
    x, calibration = (
        np.asfortranarray(design_matrix(learn, layout)),
        design_matrix(tune, layout),
    )
    offset, tune_offset = ranker._offset(learn), ranker._offset(tune)
    files = {}
    for name in names:
        setting = TREES[name]
        ranks, objective = _objective(learn, date.fromisoformat(before), setting)
        params = {
            **ranker.rank.PARAMS,
            **{
                k: spec[k]
                for k in (
                    "num_leaves",
                    "learning_rate",
                    "min_data_in_leaf",
                    "lambda_l2",
                )
            },
            "objective": objective,
        }
        params.update(
            {k: v for k, v in setting.items() if k.startswith("feature_fraction")}
        )
        if "monotone" in setting:
            params["monotone_constraints"] = [
                int(k in setting["monotone"]) for k in numeric + categories
            ]
            params["monotone_constraints_method"] = "intermediate"
        data = lgb.Dataset(
            x,
            label=ranks,
            init_score=offset,
            feature_name=numeric + categories,
            categorical_feature=categories,
        )
        model = lgb.train(params, data, num_boost_round=spec["trees"])
        c.require(
            model.current_iteration() == spec["trees"], "DIRT_RESAMPLE_TREE_COUNT"
        )
        cal_scores = (
            model.predict(calibration, raw_score=True, num_threads=1) + tune_offset
        )
        model_spec = {
            **layout,
            "temperatures": ranker._temperatures(cal_scores, tune, "stage"),
        }
        stem = f"models/{before}/{name}"
        path = store.write_bytes(f"{stem}/model.txt", model.model_to_string().encode())
        meta = store.write_json(f"{stem}/model-inputs.json", model_spec)
        files[name] = {
            str(p.relative_to(store.root)): c.file_sha(p) for p in (path, meta)
        }
        model = lgb.Booster(model_file=str(path))
        now = flat._predict(model, morning, model_spec) if len(morning) else None
        if now is not None:
            mut = morning.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
            np.testing.assert_array_equal(
                now[HEADS], flat._predict(model, mut, model_spec)[HEADS]
            )
        output[name] = flat._predict(model, test, model_spec), now
        print(before, name, flush=True)
    return output, files


def _mix(predictions, recipes):
    base = predictions["control"]
    result = {"control": base}
    for name, weights in recipes.items():
        roles = []
        c.require(
            all(v >= 0 for v in weights.values())
            and abs(sum(weights.values()) - 1) < 1e-12,
            "DIRT_RESAMPLE_BLEND_WEIGHTS",
        )
        for i, frame in enumerate(base):
            if frame is None:
                roles.append(None)
                continue
            mixed = np.zeros((len(frame), len(HEADS)))
            for component, weight in weights.items():
                chosen = predictions[component][i]
                pd.testing.assert_frame_equal(
                    frame[KEYS], chosen[KEYS], check_dtype=False
                )
                mixed += weight * chosen[HEADS].to_numpy(float)
            roles.append(frame[KEYS].assign(**dict(zip(HEADS, mixed.T, strict=True))))
        result[name] = tuple(roles)
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (__file__, reference.__file__, train.__file__, train.CONFIG)
    }
    rows, morning, numeric, cats, controls, active, refs, archive_limit = _source(pins)
    config = train.policy()
    anchors = {
        year: [train.period(date(int(year), month, 1), config) for month in (1, 7)]
        for year in (*DEV, "2026")
    }
    for year, i in product(anchors, range(2)):
        reference._lookup(pins, anchors[year][i]["anchor"])
    registration = c.seal(
        {
            "inputs": pins,
            "branches": TREES,
            "mixes": BLENDS,
            "anchors": anchors,
            "model_comparator": config["flat_recipe"]["id"],
            "serving_reference": active,
            "same_day_jra_odds_predictor": False,
            "historic_source_limit": archive_limit,
            "selection": "2024–2025 pooled, all three point improvements; separate saved AM and 2026",
            "sampling": "multiply gradients and Hessians only after whole-race conditional probabilities are computed",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits = {}

    def periods(years):
        result = []
        for year in years:
            for bound in anchors[year]:
                p, files = _half(
                    rows, morning, numeric, cats, bound, config, list(TREES), store, {}
                )
                result.append(p)
                fits[bound["anchor"]] = files
        return _mix(scores._combine(result), BLENDS)

    development = scores._summaries(scores._panels(controls, DEV), periods(DEV))
    candidates = [
        k
        for k in BLENDS
        if development["dirt"][k]["vs_halfyear_foundation"]["pooled"][
            "all_three_improved"
        ]
    ]
    selected = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "candidates": candidates,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    p = periods(("2026",))
    confirmation = scores._summaries(scores._panels(controls, ("2026", "morning")), p)
    qualified = [
        k
        for k in candidates
        if all(
            confirmation["dirt"][k]["vs_halfyear_foundation"][role][
                "all_three_improved"
            ]
            for role in ("2026", "morning")
        )
    ]
    hashes = {}
    for name, parts in p.items():
        for role, frame in zip(("archive", "morning"), parts, strict=True):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            hashes[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "qualified": qualified,
                "fits": fits,
                "prediction_sha": hashes,
                "morning_receipts": refs,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
