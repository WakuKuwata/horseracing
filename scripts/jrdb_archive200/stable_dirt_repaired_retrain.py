"""Compare the adopted dirt blend, an unchanged refit, and separate stage fits."""

from __future__ import annotations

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
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_dirt_three_year_inputs as earlier
from . import stable_dirt_three_year_rounds as scoring

c, flat, adopted = earlier.c, earlier.flat, earlier.adopted
train, margin = adopted.train, adopted.study
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = earlier.OUT.with_name("stable-dirt-repaired-retrain-20261204-v1")
ARMS = ("input_only", "same_method", "stage_specific")
ANCHORS = tuple(
    date(year, month, 1)
    for year in range(2023, 2027)
    for month in (1, 7)
    if (year, month) != (2023, 1)
)
ODDS_PROBES = {
    "win_odds": 91.7,
    "place_odds": 24.1,
    "odds10_win": 1.1,
    "jra_win_odds": 999.9,
    "jra_place_odds_low": 3.2,
    "jra_place_odds_high": 31.0,
}


def _stage_marginals(logits, sizes):
    """Sum ordered outcomes while using its own horse utilities for each place."""
    output = np.empty_like(logits)
    first_row = np.r_[0, sizes.cumsum()[:-1]]
    for size in np.unique(sizes):
        selected = first_row[sizes == size, None] + np.arange(size)
        at = logits[selected]
        weights = np.exp(at - at.max(axis=1, keepdims=True))
        first, second, third = (weights / weights.sum(axis=1, keepdims=True)).transpose(
            2, 0, 1
        )
        different = ~np.eye(size, dtype=bool)
        pair = first[:, :, None] * second[:, None, :] * different
        pair /= np.maximum(1 - second[:, :, None], 1e-15)
        top2 = first + pair.sum(axis=1)
        pair /= np.maximum(1 - third[:, :, None] - third[:, None, :], 1e-15)
        remaining = pair.sum(axis=(1, 2))[:, None] - pair.sum(axis=1) - pair.sum(axis=2)
        output[selected] = np.stack((first, top2, top2 + third * remaining), axis=-1)
    c.require(
        np.isfinite(output).all()
        and (np.diff(output, axis=1) >= -1e-10).all()
        and np.allclose(
            np.add.reduceat(output, first_row, axis=0), [1, 2, 3], atol=1e-9, rtol=0
        ),
        "DIRT_RETRAIN_STAGE_RACE_MASS",
    )
    return output.clip(0, 1)


def _fit_stages(learn, calibration, teacher, contract):
    ranker = flat.refinement.rank
    names, cats = contract["numeric"], contract["categorical"]
    maps, seen = category_maps(learn, cats)
    spec = {
        "numeric": names,
        "categorical": cats,
        "cat_maps": maps,
        "observed_categories": seen,
        "reference_offset": 0.65,
    }
    x = np.asfortranarray(design_matrix(learn, spec))
    z = design_matrix(calibration, spec)
    ranks, counts, starts, truth = ranker._stage_layout(learn)
    _, cc, cs, ct = ranker._stage_layout(calibration)
    offset = flat.refinement._offset(learn)
    tune_offset = flat.refinement._offset(calibration)
    target = {
        adopted.CONTROL: [
            (risk, label, weight)
            for (risk, label), weight in zip(
                truth,
                np.array(flat.refinement.OBJECTIVES["reference_residual"])
                / sum(flat.refinement.OBJECTIVES["reference_residual"]),
                strict=True,
            )
        ],
        adopted.MARGIN: margin._targets(
            teacher, counts, starts, truth, margin.ARMS[adopted.MARGIN]
        ),
    }
    recipe = contract["recipe"]
    params = {
        **ranker.PARAMS,
        **{
            name: recipe[name]
            for name in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")
        },
    }
    result = {}
    for component, stages in target.items():
        models, temperatures = [], []
        for (risk, label, weight), (tune_risk, tune_winner) in zip(
            stages, ct, strict=True
        ):

            def objective(raw, data):
                c.require(
                    np.array_equal(ranks, data.get_label()),
                    "DIRT_RETRAIN_RANKS_CHANGED",
                )
                probability = ranker._stage_prob(raw, risk, counts, starts)
                return (
                    weight * (probability - label),
                    np.maximum(
                        weight * probability * (1 - probability),
                        ranker.race.PROFILE["hessian_floor"],
                    ),
                )

            sample = lgb.Dataset(
                x,
                label=ranks,
                init_score=offset,
                feature_name=names + cats,
                categorical_feature=cats,
            )
            model = lgb.train(
                {**params, "objective": objective},
                sample,
                num_boost_round=recipe["trees"],
            )
            raw_tune = model.predict(z, raw_score=True, num_threads=1) + tune_offset

            def loss(log_temperature):
                p = ranker._stage_prob(
                    raw_tune / np.exp(log_temperature), tune_risk, cc, cs
                )
                return float(-np.log(p[tune_winner].clip(min=1e-15)).mean())

            calibrated = minimize_scalar(loss, bounds=(-0.7, 0.7), method="bounded")
            c.require(
                calibrated.success and np.isfinite(calibrated.fun),
                "DIRT_RETRAIN_STAGE_CALIBRATION",
            )
            models.append(model)
            temperatures.append(float(np.exp(calibrated.x)))
        result[component] = (models, {**spec, "temperatures": temperatures})
    return result


def _predict_stages(rows, components):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    offset = flat.refinement._offset(rows)
    total = np.zeros((len(rows), 3))
    for name, (models, spec) in components.items():
        x = design_matrix(rows, spec)
        logits = np.column_stack(
            [
                (m.predict(x, raw_score=True, num_threads=1) + offset) / t
                for m, t in zip(models, spec["temperatures"], strict=True)
            ]
        )
        total += adopted.WEIGHTS[name] * _stage_marginals(logits, sizes)
    return rows[KEYS].assign(**dict(zip(HEADS, total.T, strict=True)))


def _score(rows, predictions):
    original = rows.drop(columns=HEADS, errors="ignore")
    panel = scoring.Cohort(flat._join(original, predictions["input_only"], HEADS))
    vectors = {
        name: flat._join(panel.rows[KEYS], candidate, HEADS)[HEADS].to_numpy(float)
        for name, candidate in predictions.items()
    }
    estimates = {name: panel.measure(p) for name, p in vectors.items()}
    cohorts = {"all": np.ones(len(panel.sizes), bool)}
    for year in sorted({day[:4] for day in panel.days}):
        cohorts[year] = np.char.startswith(panel.days.astype(str), year)
    result = {}
    for cohort, mask in cohorts.items():
        before, units = estimates["input_only"]
        result[cohort] = {
            "races": int(mask.sum()),
            "racing_days": len(set(panel.days[mask])),
            "arm_losses": {
                name: dict(
                    zip(
                        scoring.METRICS,
                        (events[mask].sum(axis=0) / units[mask].sum(axis=0)).tolist(),
                        strict=True,
                    )
                )
                for name, (events, _) in estimates.items()
            },
        }
        for target, parent in (
            ("same_method", "input_only"),
            ("stage_specific", "same_method"),
            ("stage_specific", "input_only"),
        ):
            delta = (estimates[target][0] - estimates[parent][0])[mask]
            pieces = (
                pd.DataFrame(np.column_stack([delta, units[mask]]))
                .groupby(panel.days[mask])
                .sum()
                .to_numpy()
            )
            rng = np.random.default_rng(20261204)
            bootstrap = []
            for _ in range(8):
                draw = pieces[rng.integers(len(pieces), size=(512, len(pieces)))].sum(
                    axis=1
                )
                bootstrap.append(draw[:, :3] / draw[:, 3:])
            bound = np.quantile(np.concatenate(bootstrap), [0.025, 0.975], axis=0).T
            result[cohort][f"{target}_vs_{parent}"] = {
                metric: {"delta": float(value), "paired_day95": ci.tolist()}
                for metric, value, ci in zip(
                    scoring.METRICS,
                    delta.sum(axis=0) / units[mask].sum(axis=0),
                    bound,
                    strict=True,
                )
            }
    return result


def _weights_files(store, anchor, arm, components):
    files = {}
    for name, (models, spec) in components.items():
        paths = [
            store.write_json(f"fits/{anchor}/{arm}/{name}/model-inputs.json", spec)
        ]
        for index, model in enumerate(models, 1):
            paths.append(
                store.write_bytes(
                    f"fits/{anchor}/{arm}/{name}/stage-{index}.txt",
                    model.model_to_string().encode(),
                )
            )
        files.update({str(p.relative_to(store.root)): c.file_sha(p) for p in paths})
    return files


def _native_manifest(store, outputs, registration_sha):
    columns = dict(zip(HEADS, ("p_win", "p_top2", "p_top3"), strict=True))
    native = {}
    for name, frame in outputs.items():
        p = store.write_parquet(
            f"native-input/{name}.parquet", frame.rename(columns=columns)
        )
        native[name] = {"path": p.name, "sha256": c.file_sha(p)}
    return store.write_json(
        "native-input/manifest.json",
        c.seal(
            {
                "registration_sha": registration_sha,
                "arms": native,
                "baseline_arm": "input_only",
                "races": 60,
                "same_day_jra_odds_in_foundation": False,
                "same_day_odds_mutation_bitwise": True,
            },
            "manifest_sha",
        ),
    )


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    origin = flat.production._doc(OUT / "inputs/report.json", "report_sha", pins)
    tables = {
        name: flat._order(
            flat.production._table(
                OUT / f"inputs/{name}.parquet", origin["files"][f"{name}.parquet"], pins
            )
        )
        for name in ("training", "archive", "morning")
    }
    historical, morning = tables["archive"], tables["morning"]
    c.require(
        historical.race_id.nunique() == 4943 and morning.race_id.nunique() == 60,
        "DIRT_RETRAIN_INPUT_SCOPE",
    )
    config = train.policy()
    contract = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    columns = set(contract["numeric"] + contract["categorical"])
    c.require(
        all(columns <= set(rows) for rows in tables.values())
        and not columns.intersection(ODDS_PROBES)
        and not columns.intersection(margin.TEACHER),
        "DIRT_RETRAIN_FEATURE_CONTRACT",
    )
    base_models = earlier._models(pins)
    teacher_path = flat.refinement.RELEASE / "form.parquet"
    release = flat.production._doc(
        teacher_path.with_name("manifest.json"), "release_sha", pins
    )
    flat._checked_file(teacher_path, release["files"][teacher_path.name], pins)
    windows = [train.period(day, config) for day in ANCHORS]
    registration = c.seal(
        {
            "parent_recipe": adopted.policy()["id"],
            "folds": windows,
            "comparison_arms": ARMS,
            "sources": pins,
            "projection_report_sha": origin["report_sha"],
            "same_day_jra_odds_in_predictors": False,
            "sealed_confirmation": ["2026", "saved morning"],
            "tuning": "Each fold uses only the existing prior 12-month stage temperature calibration. All three hypotheses and hyperparameters are fixed.",
            "model_difference": "One common utility for the first three places versus three separately learned utilities, with the same 50/50 blend and stage losses.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    all_segments, am_output, receipts = {name: [] for name in ARMS}, {}, {}
    folds = tuple(zip(ANCHORS, windows, strict=True))
    for anchor, rules in (folds[-1], *folds[:-1]):
        stamp, stop = rules["anchor"], rules["next_anchor"]
        learn, tune = train._split(
            tables["training"],
            "flat",
            rules,
            config,
            tables["training"].race_date.max(),
        )
        projected = flat._order(
            historical.loc[
                historical.race_date.ge(stamp) & historical.race_date.lt(stop)
            ]
        )
        teacher = margin._join_teacher(learn, pins)
        incumbent = base_models[stamp]
        refitted = {
            adopted.CONTROL: train._fit_flat(learn, tune, contract, anchor),
            adopted.MARGIN: train._fit_flat(
                learn,
                tune,
                contract,
                anchor,
                objective=margin._objective(teacher, margin.ARMS[adopted.MARGIN]),
            ),
        }
        fits = _fit_stages(learn, tune, teacher, contract)
        files = _weights_files(
            store,
            stamp,
            "same_method",
            {name: ([model], spec) for name, (model, spec) in refitted.items()},
        )
        files.update(_weights_files(store, stamp, "stage_specific", fits))

        def predict(rows):
            return {
                "input_only": adopted._predict_blend(rows, incumbent, 2),
                "same_method": adopted._predict_blend(rows, refitted, 2),
                "stage_specific": _predict_stages(rows, fits),
            }

        by_fold = predict(projected)
        for name, frame in by_fold.items():
            all_segments[name].append(frame)
        if stamp == "2026-07-01":
            am_output = predict(morning)
            changed = predict(morning.assign(**ODDS_PROBES))
            for name, output in am_output.items():
                pd.testing.assert_frame_equal(output, changed[name], check_exact=True)
            manifest = _native_manifest(
                store, am_output, registration["registration_sha"]
            )
        receipts[stamp] = {
            "trained_through": learn.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "training_races": int(learn.race_id.nunique()),
            "calibration_races": int(tune.race_id.nunique()),
            "scored_races": int(projected.race_id.nunique()),
            "files": files,
            "refit_weights_bitwise_same_as_adopted": {
                name: model.model_to_string() == incumbent[name][0].model_to_string()
                for name, (model, _) in refitted.items()
            },
        }
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        print(
            stamp,
            "done",
            receipts[stamp]["scored_races"],
            receipts[stamp]["refit_weights_bitwise_same_as_adopted"],
            flush=True,
        )
    combined = {
        name: flat._order(pd.concat(block, ignore_index=True))
        for name, block in all_segments.items()
    }
    for name in ARMS:
        pd.testing.assert_frame_equal(
            combined[name][KEYS], historical[KEYS], check_dtype=False
        )
    artifacts = {}
    for name in ARMS:
        path = store.write_parquet(f"archive/{name}.parquet", combined[name])
        artifacts[str(path.relative_to(OUT))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "projection_report_sha": origin["report_sha"],
                "folds": receipts,
                "archive": _score(historical, combined),
                "saved_morning": _score(morning, am_output),
                "archive_files": artifacts,
                "native_input_manifest_sha": c.file_sha(manifest),
                "same_day_odds_mutation_bitwise": True,
                "public_release_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
