"""Exercise 100 new obstacle training recipes against a complete three-year race roster."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_hurdle_ten_rounds as prior

c, training, window, native = prior.c, prior.training, prior.window, prior.base.native
KEYS, HEADS, BASE = prior.KEYS, prior.HEADS, prior.CONTROL
ROOT = prior.baseline.ref.ROOT
OUT = ROOT / "stable-hurdle-three-year-cycles-20261204-v1"
OFFICIAL = ROOT / "stable-three-year-official-races-20261204-v1"
FIRST, LAST = "2023-12-04", "2026-12-03"
ANCHORS = (
    date(2023, 7, 1),
    *(date(y, m, 1) for y in (2024, 2025, 2026) for m in (1, 7)),
)
OBJECTIVES = {
    "top3_listwise": ("listwise", (1.0, 1.0, 1.0)),
    "progressive_rank": ("listwise", (1.0, 1.0, 0.8, 0.45, 0.25)),
    "runner_exposure": ("listwise", (1.0, 1.22, 0.9, 0.26)),
    "ordinal_distance": ("regression", 0.64),
    "ordinal_early_emphasis": ("regression", 1.70),
    "rank_ndcg": ("lambdarank", (1, 2, 4, 8, 16)),
    "rank_early_ndcg": ("lambdarank", (0, 1, 3, 7, 21)),
    "rank_xendcg": ("rank_xendcg", (0, 1, 3, 7, 21)),
    "win_direct": ("binary", "win"),
    "place_direct": ("binary", "top3"),
}
STRUCTURES = (
    ("shallow", 5, 100, 0.075, 40, 9.0, 1.0),
    ("short_smooth", 7, 125, 0.045, 70, 17.0, 1.0),
    ("small_groups", 9, 110, 0.050, 105, 11.0, 1.0),
    ("deeper_strong_l2", 21, 65, 0.085, 95, 26.0, 1.0),
    ("high_capacity", 17, 65, 0.065, 65, 20.0, 1.0),
    ("low_learning_rate", 12, 145, 0.035, 88, 15.0, 1.0),
    ("column_sampling", 12, 88, 0.070, 65, 14.0, 0.75),
    ("column_sampling_shallow", 7, 125, 0.055, 85, 10.0, 0.60),
    ("medium_high_regularization", 11, 85, 0.075, 128, 33.0, 1.0),
    ("small_low_regularization", 7, 110, 0.060, 52, 4.0, 0.85),
)


def _prepare(store):
    cache = store.root / "archive-inputs.json"
    if cache.exists():
        record = c.sealed(c.read(cache), "cache_sha")
        c.require(
            record["script_sha"] == c.file_sha(__file__),
            "HURDLE_THREE_YEARS_ARCHIVE_CACHE_CODE",
        )
        for name, digest in record["files"].items():
            c.require(
                c.file_sha(store.root / name) == digest,
                "HURDLE_THREE_YEARS_ARCHIVE_CACHE_BYTES",
            )
        return *(
            pd.read_parquet(store.root / name)
            for name in ("archive-training.parquet", "saved-morning.parquet")
        ), record
    paths = (
        __file__,
        prior.__file__,
        training.__file__,
        window.__file__,
        native.__file__,
    )
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in paths}
    archive, morning, recipe, design, previous, _, _, receipts = prior._source(pins)
    columns = [*KEYS, *prior.LABELS, "finish_order", *design["fixed_features"]]
    # The authenticated morning tape carries ordinal event labels only.
    morning = morning.reindex(columns=columns)
    files = {
        p.name: c.file_sha(p)
        for p in (
            store.write_parquet("archive-training.parquet", archive[columns]),
            store.write_parquet("saved-morning.parquet", morning[columns]),
        )
    }
    record = c.seal(
        {
            "script_sha": c.file_sha(__file__),
            "files": files,
            "source_files": pins,
            "numeric": design["fixed_features"],
            "original_recipe": recipe,
            "adopted_witness_sha": previous["report_sha"],
            "morning_receipts": receipts,
        },
        "cache_sha",
    )
    store.write_json("archive-inputs.json", record)
    return archive[columns], morning[columns], record


def _listwise(rows, params, primary):
    ranker = training.ranking
    sizes = ranker.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    finish = rows.finish_order.to_numpy(float, na_value=np.inf)
    observations = []
    for depth, weight in enumerate(primary, 1):
        observed = finish == depth
        exactly = np.add.reduceat(observed.astype(int), starts) == 1
        risk = (finish >= depth) & np.repeat(exactly, sizes)
        # Keep valid softmax support in races with fewer measurable finishers, assign zero weight.
        risk = risk | (~np.repeat(exactly, sizes) & (finish == 1))
        observations.append(
            (
                risk,
                np.where(np.repeat(exactly, sizes), observed, finish == 1),
                np.repeat(exactly, sizes) * weight / sum(primary),
            )
        )
    labels = np.minimum(finish, 6).astype(int)

    def objective(raw, data):
        c.require(
            np.array_equal(data.get_label(), labels), "HURDLE_THREE_YEARS_LABEL_ORDER"
        )
        grad, hess = np.zeros_like(raw), np.zeros_like(raw)
        for risk, winner, weight in observations:
            probabilities = ranker._stage_prob(raw, risk, sizes, starts)
            grad += weight * (probabilities - winner)
            hess += weight * probabilities * (1 - probabilities)
        return grad, hess.clip(min=ranker.race.PROFILE["hessian_floor"])

    return labels, None, {**params, "objective": objective}


def _loss(rows, code, detail, params):
    if code == "listwise":
        return _listwise(rows, params, detail)
    if code == "binary":
        return rows[detail].to_numpy(int), None, {**params, "objective": code}
    finish = rows.finish_order.to_numpy(float, na_value=np.inf)
    if code == "regression":
        percentile = (
            (1 + rows.field_size.to_numpy(float) - finish)
            / rows.field_size.to_numpy(float)
        ).clip(0, 1)
        return percentile**detail, None, {**params, "objective": code}
    group = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    gain = np.maximum(0, 5 - np.minimum(finish, 5)).astype(int)
    return (
        gain,
        group,
        {
            **params,
            "objective": code,
            "label_gain": detail,
            "lambdarank_truncation_level": 5,
            "eval_at": [1, 2, 3],
        },
    )


def _fit(learn, tune, numeric, objective, tree):
    name, leaves, rounds, eta, minimum, ridge, fraction = tree
    labels, group, params = _loss(
        learn,
        *objective,
        {
            **training.ranking.PARAMS,
            "num_leaves": leaves,
            "min_data_in_leaf": minimum,
            "lambda_l2": ridge,
            "learning_rate": eta,
            "feature_fraction": fraction,
            "feature_fraction_seed": 7017,
        },
    )
    model = lgb.train(
        params,
        lgb.Dataset(
            training._matrix(learn, numeric),
            label=labels,
            group=group,
            feature_name=numeric,
        ),
        num_boost_round=rounds,
    )
    tune_score = model.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    # Standardize the score range; the shared Plackett–Luce temperature searches a fixed range.
    scale = max(float(np.std(tune_score)), 1e-6)
    temp = training.v7._temperatures(tune_score / scale, tune, "shared")
    return model, {
        "numeric": numeric,
        "temperatures": [float(v * scale) for v in temp],
        "objective": objective[0],
        "tree_profile": name,
    }


def _predict(model, rows, spec):
    values = model.predict(
        training._matrix(rows, spec["numeric"]), raw_score=True, num_threads=1
    )
    field = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    result = np.ones((len(rows), 3))
    begins = np.r_[0, field.cumsum()[:-1]]
    regular = np.repeat(field >= 3, field)
    if regular.any():
        result[regular] = training.v7._marginals(
            values[regular], field[field >= 3], spec["temperatures"]
        )
    rare = field == 2
    if rare.any():
        groups = begins[rare, None] + np.array([0, 1])
        temp = spec["temperatures"][0]
        first = expit((values[groups[:, 0]] - values[groups[:, 1]]) / temp)
        result[groups[:, 0], 0], result[groups[:, 1], 0] = first, 1 - first
    np.testing.assert_allclose(
        np.add.reduceat(result, begins, axis=0),
        np.minimum(field[:, None], [1, 2, 3]),
        atol=1e-9,
        rtol=0,
    )
    return result


def _losses(rows, probability):
    count = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, count.cumsum()[:-1]]
    win = rows.win.fillna(False).to_numpy(bool)
    win_weight = (np.add.reduceat(win.astype(int), starts) > 0).astype(float)
    first = (
        -np.log(np.add.reduceat(probability[:, 0] * win, starts).clip(1e-15))
        * win_weight
    )
    rank2 = rows.top2.to_numpy(float, na_value=np.nan)
    rank_weight = np.add.reduceat(np.isfinite(rank2).astype(float), starts)
    second = np.add.reduceat(np.nan_to_num((probability[:, 1] - rank2) ** 2), starts)
    paid = rows.place.where(rows.place_training_eligible.fillna(False)).to_numpy(
        float, na_value=np.nan
    )
    place_depth = np.add.reduceat(np.nan_to_num(paid), starts)
    valid = np.repeat(place_depth >= 2, count) & np.isfinite(paid)
    pos = np.where(
        np.repeat(place_depth, count) == 2, probability[:, 1], probability[:, 2]
    )
    third = np.add.reduceat(np.where(valid, (pos - paid) ** 2, 0), starts)
    place_weight = np.add.reduceat(valid.astype(float), starts)
    return {
        "winner_nll": (first, win_weight),
        "top2_brier": (second, rank_weight),
        "place_brier": (third, place_weight),
    }


def _score(rows, forecast, previous):
    candidate, baseline = (_losses(rows, p) for p in (forecast, previous))
    sizes = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    _, day = np.unique(
        rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]], return_inverse=True
    )
    stats = {}
    for name, (loss, weight) in candidate.items():
        original, reference_weight = baseline[name]
        c.require(
            np.array_equal(weight, reference_weight), "HURDLE_THREE_YEARS_DENOMINATOR"
        )
        denominator = weight.sum()
        diff = np.bincount(day, weights=loss - original)
        stats[name] = {
            "baseline": float(original.sum() / denominator) if denominator else None,
            "candidate": float(loss.sum() / denominator) if denominator else None,
            "delta": float(diff.sum() / denominator) if denominator else None,
            "races": int(np.count_nonzero(weight)),
            "units": int(denominator),
            "day95": training._resample(diff, np.bincount(day, weights=weight))
            if denominator
            else None,
        }
    return {
        "races": len(day),
        "runners": len(rows),
        "metrics": stats,
        "all_three_improved": all(
            k["delta"] is not None and k["delta"] < 0 for k in stats.values()
        ),
    }


def _fit_parts(archive):
    result = {}
    for anchor in ANCHORS:
        fold = window._fold(archive, anchor, None)
        c.require(
            fold["calibration_last"] <= (anchor - timedelta(days=8)).isoformat(),
            "HURDLE_THREE_YEARS_TRAINING_TIMING",
        )
        windows = tuple(
            archive.loc[
                archive.race_date.between(fold[f"{name}_first"], fold[f"{name}_last"])
            ]
            for name in ("fit", "calibration")
        )
        result[anchor] = (*windows, fold)
    return result


def _forecasts(rows, parts, recipe, numeric, store, name=None, detail=None):
    result = np.empty((len(rows), 3))
    dates = rows.race_date.map(prior._anchor)
    receipts = {}
    for anchor, (train, tune, rule) in parts.items():
        selected = dates.eq(anchor)
        if not selected.any():
            continue
        if name:
            tree, method = detail
            model, spec = _fit(train, tune, numeric, OBJECTIVES[method], tree)
        else:
            model, spec = training._model(train, tune, recipe, numeric)
        result[selected] = _predict(model, rows.loc[selected], spec)
        receipts[str(anchor)] = {
            "fold": rule,
            "files": prior._persist_fit(store, name or BASE, anchor, model, spec),
        }
    c.require(
        np.isfinite(result).all() and dates.isin(parts).all(),
        "HURDLE_THREE_YEARS_FORECAST_COVERAGE",
    )
    return result, receipts


def _evaluate(rows, current, candidate):
    years = {
        str(y): rows.race_date.str.startswith(str(y)) for y in (2023, 2024, 2025, 2026)
    }
    years["all"] = rows.race_date.notna()
    return {
        period: _score(rows.loc[mask], candidate[mask], current[mask])
        for period, mask in years.items()
        if mask.any()
    }


def _frame(rows, predictions):
    return rows[[*KEYS, *prior.LABELS]].assign(
        **{
            f"{ident}_{head}": values[:, i]
            for ident, values in predictions.items()
            for i, head in enumerate(HEADS)
        }
    )


@threadpool_limits.wrap(limits=1)
def run(output, official, end_round, *, prepare_only=False):
    store = ArtifactStore(output.resolve())
    archive, morning, design = _prepare(store)
    if prepare_only:
        return store.root / "archive-inputs.json"
    from .stable_hurdle_three_year_projection import project_official_roster

    rows, expected, blockers, proof = project_official_roster(
        official, archive, morning, design, store
    )
    numeric = design["numeric"]
    c.require(
        not any("odds" in x.lower() for x in numeric), "HURDLE_THREE_YEARS_PRICE_INPUT"
    )
    parts = _fit_parts(archive)
    profiles = [(tree, obj) for tree in STRUCTURES for obj in OBJECTIVES]
    plan = c.seal(
        {
            "official": proof,
            "scope": [FIRST, LAST],
            "number_of_recipes": len(profiles),
            "recipes": profiles,
            "training": design["cache_sha"],
            "code_sha": c.file_sha(__file__),
            "selection": "Annual 2024/25/26 and entire cohort all 3; incomplete scope may screen, no canonical adoption.",
            "same_day_odds_predictors": False,
            "expected_races": expected,
            "unprojectable": blockers,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    baseline, model_records = _forecasts(
        rows, parts, design["original_recipe"], numeric, store
    )
    pinned = store.write_parquet(
        "original-predictions.parquet", _frame(rows, {BASE: baseline})
    )
    current, ident, last, chronology, index = (
        baseline,
        BASE,
        plan["registration_sha"],
        [],
        [],
    )
    for n, recipe in enumerate(profiles[:end_round], 1):
        name = f"round-{n:03d}"
        existing = store.root / name / "report.json"
        if existing.is_file():
            report = c.sealed(c.read(existing), "report_sha")
            c.require(
                report["previous_round_sha"] == last
                and report["baseline"] == ident
                and report["registration_sha"] == plan["registration_sha"],
                "HURDLE_THREE_YEARS_CHAIN",
            )
            next_name = report["next_baseline"]
            if next_name != ident:
                path = existing.with_name("predictions.parquet")
                c.require(
                    c.file_sha(path) == report["predictions_sha"],
                    "HURDLE_THREE_YEARS_PREDICTION_BYTES",
                )
                tape = pd.read_parquet(path)
                prior.baseline._align(rows, tape)
                current = tape[[f"{next_name}_{h}" for h in HEADS]].to_numpy(float)
        else:
            prediction, fit = _forecasts(
                rows, parts, design["original_recipe"], numeric, store, name, recipe
            )
            options = {
                f"{name}-{weight}": current + (prediction - current) * (weight / 100)
                for weight in (25, 50)
            }
            scores = {k: _evaluate(rows, current, x) for k, x in options.items()}
            eligible = [
                k
                for k, group in scores.items()
                if all(
                    group[z]["all_three_improved"]
                    for z in ("2024", "2025", "2026", "all")
                )
            ]
            ordered = sorted(
                eligible,
                key=lambda k: max(
                    v["delta"] / v["baseline"]
                    for v in scores[k]["all"]["metrics"].values()
                ),
            )
            next_name = ordered[0] if ordered else ident
            path = store.write_parquet(
                f"{name}/predictions.parquet", _frame(rows, options)
            )
            if ordered:
                current = options[next_name]
            report = c.seal(
                {
                    "registration_sha": plan["registration_sha"],
                    "previous_round_sha": last,
                    "baseline": ident,
                    "next_baseline": next_name,
                    "recipe": recipe,
                    "scores": scores,
                    "fit": fit,
                    "qualified": ordered,
                    "predictions_sha": c.file_sha(path),
                },
                "report_sha",
            )
            store.write_json(f"{name}/report.json", report)
            print(n, recipe[0][0], recipe[1], "->", next_name, flush=True)
        if next_name != ident:
            chronology.append({"before": ident, "after": next_name, "round": n})
        ident, last = next_name, report["report_sha"]
        index.append({"round": n, "report_sha": last, "file_sha": c.file_sha(existing)})
    return store.write_json(
        f"report-{end_round:03d}.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "rounds_completed": end_round,
                "expected_races": expected,
                "evaluated_races": int(rows.race_id.nunique()),
                "blocking_projections": blockers,
                "baseline_predictions_sha": c.file_sha(pinned),
                "baseline_actual_refits": model_records,
                "hypothesis_count": end_round * 2,
                "rounds": index,
                "experimental_training_chain": chronology,
                "trained_recipe_for_more_validation": ident,
                "canonical_training_changed": False,
                "approval_scope": "No release change. A three-year screen reuses retrospective evaluation years; measure a locked winner on separate evidence before promotion.",
                "same_day_odds_predictors": False,
                "serving_activation": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--official", type=Path, default=OFFICIAL)
    parser.add_argument("--end-round", type=int, choices=range(1, 101), default=100)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    print(
        run(args.output, args.official, args.end_round, prepare_only=args.prepare),
        flush=True,
    )
