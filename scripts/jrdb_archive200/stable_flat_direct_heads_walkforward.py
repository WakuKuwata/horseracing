"""Compare direct finish probabilities with the expanding half-year flat ranker."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_flat_walkforward_retrain as flat
from . import stable_production_training as policy

c, p = flat.c, flat.p
KEYS, HEADS = list(flat.KEYS), list(flat.HEADS)
MODES = ("ordinal", "cumulative")
YEARS = ("2024", "2025", "2026")
OUT = flat.production.ROOT / "stable-flat-direct-heads-20261203-v1"
ODDS = {
    "win_odds": 915.0,
    "place_odds": 1.02,
    "jra_win_odds": 801.0,
    "jra_place_odds_low": 5.5,
    "jra_place_odds_high": 115.0,
}


def _sizes(rows):
    return flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())


def _project(probability, sizes, scale):
    """Project horse×finish probabilities to the legal mass of each full field."""
    starts = np.r_[0, sizes.cumsum()[:-1]]
    output = np.empty((len(probability), 3), dtype=float)
    for size in np.unique(sizes):
        at = starts[sizes == size, None] + np.arange(size)
        needed = np.array([1, 1, 1, size - 3], dtype=float)
        if size == 3:
            needed = needed[:3]
        mass = np.maximum(probability[at, : len(needed)], 1e-11) ** scale
        for _ in range(200):
            mass /= mass.sum(axis=2, keepdims=True)
            mass *= needed / mass.sum(axis=1, keepdims=True)
            if np.max(np.abs(mass.sum(axis=2) - 1.0)) < 1e-12:
                break
        c.require(
            np.max(np.abs(mass.sum(axis=2) - 1.0)) < 1e-9,
            "DIRECT_HEADS_FIELD_MASS",
        )
        output[at] = np.cumsum(mass, axis=2)[:, :, :3].clip(0, 1)
    return output


def _raw(models, matrix, mode):
    if mode == "ordinal":
        return models[0].predict(matrix, num_threads=1)
    values = np.column_stack([m.predict(matrix, num_threads=1) for m in models])
    cumulative = 0.5 * (
        np.maximum.accumulate(values, axis=1)
        + np.minimum.accumulate(values[:, ::-1], axis=1)[:, ::-1]
    )
    return np.diff(
        np.column_stack((np.zeros(len(values)), cumulative, np.ones(len(values)))),
        axis=1,
    )


def _scale(probability, rows):
    sizes = _sizes(rows)
    ranks = rows.finish_order.to_numpy(float, na_value=99.0)
    actual = ranks[:, None] <= np.arange(1, 4)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    place_depth = np.repeat(np.where(sizes <= 7, 1, 2), sizes)

    def objective(log_scale):
        predicted = _project(probability, sizes, np.exp(log_scale)).clip(
            1e-12, 1 - 1e-12
        )
        winner = -np.log(predicted[actual[:, 0], 0]).sum() / len(starts)
        losses = np.where(actual, -np.log(predicted), -np.log1p(-predicted))
        paid_loss = losses[np.arange(len(losses)), place_depth].mean()
        return winner + losses[:, 1].mean() + paid_loss

    fitted = minimize_scalar(
        objective, bounds=(-0.7, 0.7), method="bounded", options={"xatol": 2e-3}
    )
    c.require(fitted.success and np.isfinite(fitted.fun), "DIRECT_HEADS_CALIBRATION")
    return float(np.exp(fitted.x))


def _fit_direct(matrix, ranks, contract, mode):
    profile = contract["recipe"]
    params = {
        **flat.refinement.rank.PARAMS,
        **{
            key: profile[key]
            for key in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")
        },
        "objective": "multiclass" if mode == "ordinal" else "binary",
    }
    if mode == "ordinal":
        params["num_class"] = 4
        targets = (ranks - 1,)
    else:
        targets = tuple(ranks <= depth for depth in (1, 2, 3))
    return [
        lgb.train(
            params,
            lgb.Dataset(
                matrix,
                label=target,
                feature_name=contract["numeric"] + contract["categorical"],
                categorical_feature=contract["categorical"],
            ),
            num_boost_round=profile["trees"],
        )
        for target in targets
    ]


def _aligned(model_map, rows, spec, scales):
    matrix = design_matrix(rows, spec)
    sizes = _sizes(rows)
    output = {}
    for mode, models in model_map.items():
        probability = _raw(models, matrix, mode)
        for name, scale in ((mode, 1.0), (f"{mode}_cal", scales[mode])):
            output[name] = _project(probability, sizes, scale)
    return output


def _predicted(rows, refit, others):
    return pd.concat(
        [
            rows[KEYS],
            flat._predict(refit[0], rows, refit[1])[HEADS].add_prefix("halfyear_pl_"),
            *(
                pd.DataFrame(values, columns=HEADS, index=rows.index).add_prefix(
                    f"{name}_"
                )
                for name, values in others.items()
            ),
        ],
        axis=1,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {}
    config = policy.policy()
    active, controls = flat.production.load(pins)
    rows, raw_morning, forms, archive, manifest, numeric, categories, limit = (
        flat._inputs(pins)
    )
    contracts = policy._contracts(pins)
    contract = contracts["flat"]
    c.require(
        contract["numeric"] == numeric + flat.CLOCK, "DIRECT_HEADS_RECIPE_BINDING"
    )
    c.require(contract["categorical"] == categories, "DIRECT_HEADS_CATEGORY_BINDING")
    days = [date(int(year), month, 1) for year in YEARS for month in (1, 7)]
    store = ArtifactStore(output.resolve())
    for module in (flat, policy):
        source = Path(module.__file__).resolve()
        pins[str(source)] = c.file_sha(source)
    pins[str(Path(__file__).resolve())] = c.file_sha(Path(__file__))
    registration = c.seal(
        {
            "production": active,
            "sources": pins,
            "periods": [policy.period(day, config) for day in days],
            "contract": contract,
            "modes": list(MODES),
            "same_day_jra_odds_in_input": False,
            "calibration_labels": "disjoint prior 12 months through anchor D−8",
            "calibration_objective": "winner conditional log loss, top2 log loss, field-size paid-approximation log loss",
            "retrospective_input_limit": limit,
            "metric_holdout": "2024–25 archive development comparison; 2026 and signed saved morning confirmation",
            "saved_morning_reused_from_previous_research": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    print(
        "registered direct ordinal and cumulative fits for 6 half-year cutoffs",
        flush=True,
    )
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, forms).T, strict=True))
    )
    morning, receipts = flat._clock_morning(
        raw_morning, controls, forms, archive, manifest
    )
    panels = {
        side: {
            **{
                year: history.loc[history.race_date.str.startswith(year)]
                for year in YEARS
            },
            "morning": am,
        }
        for side, (history, am) in controls.items()
    }
    frozen = policy.OUTPUT / "2026-07-01"
    prior = flat.production._doc(frozen / "report.json", "report_sha", pins)
    fits, tapes = [], []
    for day in days:
        rule = policy.period(day, config)
        first, last = rule["anchor"], rule["next_anchor"]
        train, tune = policy._split(rows, "flat", rule, config, rows.race_date.max())
        test = rows.loc[rows.race_date.ge(first) & rows.race_date.lt(last)].reset_index(
            drop=True
        )
        saved = morning.loc[
            morning.race_date.ge(first) & morning.race_date.lt(last)
        ].reset_index(drop=True)
        refit = policy._fit_flat(train, tune, contract, day)
        wheel = Path(first)
        pl_path = store.write_bytes(
            wheel / "halfyear-pl.txt", refit[0].model_to_string().encode()
        )
        pl_spec = store.write_json(wheel / "halfyear-pl.json", refit[1])
        hashes = {
            str(f.relative_to(store.root)): c.file_sha(f) for f in (pl_path, pl_spec)
        }
        if first == "2026-07-01":
            expected = prior["models"]["flat"]["files"]
            c.require(
                c.file_sha(pl_path) == expected["flat/model.txt"]
                and c.file_sha(pl_spec) == expected["flat/model-inputs.json"],
                "DIRECT_HEADS_MATCHED_FROZEN_HALF",
            )
        spec = {
            name: value
            for name, value in refit[1].items()
            if name
            in (
                "numeric",
                "categorical",
                "cat_maps",
                "observed_categories",
            )
        }
        x = np.asfortranarray(design_matrix(train, spec))
        z = design_matrix(tune, spec)
        r = np.minimum(train.finish_order.to_numpy(dtype=float, na_value=4), 4).astype(
            np.int8
        )
        model_map, scales = {}, {}
        for mode in MODES:
            fitted = _fit_direct(x, r, contract, mode)
            reloaded = []
            for i, booster in enumerate(fitted):
                path = store.write_bytes(
                    wheel / f"{mode}-{i}.txt", booster.model_to_string().encode()
                )
                hashes[str(path.relative_to(store.root))] = c.file_sha(path)
                reloaded.append(lgb.Booster(model_file=str(path)))
            model_map[mode] = reloaded
            scales[mode] = _scale(_raw(reloaded, z, mode), tune)
        inputs = store.write_json(
            wheel / "direct-inputs.json", {**spec, "scales": scales}
        )
        hashes[str(inputs.relative_to(store.root))] = c.file_sha(inputs)
        fit = {
            "anchor": first,
            "trained_through": train.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "train_rows": len(train),
            "tune_rows": len(tune),
            "fit_counts": {"pl": 1, "ordinal": 1, "cumulative": 3},
            "scales": scales,
            "hashes": hashes,
        }
        if len(saved):
            am = _aligned(model_map, saved, spec, scales)
            changed = _aligned(model_map, saved.assign(**ODDS), spec, scales)
            for name in am:
                np.testing.assert_array_equal(am[name], changed[name])
            tapes.append(_predicted(saved, refit, am).assign(group="morning"))
            fit["saved_morning_mutation_verified"] = True
        tapes.append(
            _predicted(test, refit, _aligned(model_map, test, spec, scales)).assign(
                group="archive"
            )
        )
        fits.append(fit)
        print(first, "trained all 5", scales, flush=True)

    tape = pd.concat(tapes, ignore_index=True)
    tape_path = store.write_parquet("predictions.parquet", tape)
    comparisons = {}
    names = ("halfyear_pl", *(name for mode in MODES for name in (mode, f"{mode}_cal")))
    for side, cohorts in panels.items():
        comparisons[side] = {}
        for name in names:
            events = {}
            for cohort, ref in cohorts.items():
                population = (
                    tape.loc[tape.group.eq("morning")]
                    if cohort == "morning"
                    else tape.loc[
                        tape.group.eq("archive") & tape.race_date.str.startswith(cohort)
                    ]
                )
                panel = p.Panel(ref)
                columns = [
                    *KEYS,
                    *(f"{n}_{h}" for n in ("halfyear_pl", name) for h in HEADS),
                ]
                aligned = flat._join(
                    panel.rows[KEYS], population, list(dict.fromkeys(columns[4:]))
                )
                values = aligned[[f"{name}_{h}" for h in HEADS]].to_numpy(float)
                matched = aligned[[f"halfyear_pl_{h}" for h in HEADS]].to_numpy(float)
                panel.check(values)
                panel.check(matched)
                events[cohort] = (
                    panel.base,
                    flat.comparison._vector_scores(panel, matched),
                    flat.comparison._vector_scores(panel, values),
                    panel.days,
                )
            scores = {}
            cohorts_to_score = {
                "archive": list(YEARS),
                "2024-25": list(YEARS[:2]),
                **{cohort: [cohort] for cohort in cohorts},
            }
            for cohort, blocks in cohorts_to_score.items():
                scores[cohort] = {
                    baseline: flat.comparison._summary(
                        {k: (v[offset], v[2], v[3]) for k, v in events.items()}, blocks
                    )
                    for baseline, offset in (("vs_v16", 0), ("vs_halfyear_pl", 1))
                }
            comparisons[side][name] = scores
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "same_day_jra_odds_in_input": False,
            "model_count": sum(sum(f["fit_counts"].values()) for f in fits),
            "folds": fits,
            "sealed_current_flat_model_bitwise_reproduced": True,
            "current_production_candidate_report_sha": prior["report_sha"],
            "saved_morning_formal_sed": receipts,
            "prediction_sha": c.file_sha(tape_path),
            "comparisons": comparisons,
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)


if __name__ == "__main__":
    main()
