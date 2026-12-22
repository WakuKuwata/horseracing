"""Test changes to turf training weights with the deployed JRDB feature contract."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_probability_ensemble_search as ensemble
from . import stable_turf_release as release

a, c, common, lite, rank, refine = (
    ensemble.a,
    ensemble.c,
    ensemble.common,
    ensemble.lite,
    ensemble.rank,
    ensemble.refine,
)
ANCHOR = release.RECIPE
BANDS = ensemble.BANDS
CENTERS = dict(zip(BANDS, (1200, 1800, 2400), strict=True))
METRICS = ensemble.OBJECTIVES
TREES = (35, 50, 70)
REPLACE = (0.25, 0.50, 0.75, 1.0)


def _specifications():
    designs = [
        {"name": f"half_{n}", "family": "recency", "half_life": n} for n in (2, 4, 8)
    ]
    designs += [
        {"name": f"window_{n}", "family": "window", "years": n} for n in (4, 5, 6)
    ]
    designs += [
        {"name": f"stage_{kind}", "family": "stage", "stage": kind}
        for kind in ("balanced", "top2", "small_field")
    ]
    designs += [
        {"name": f"borrow_{int(w * 100)}", "family": "cross_surface", "dirt_weight": w}
        for w in (0.10, 0.25)
    ]
    for width, half in ((400, None), (700, None), (500, 4)):
        for band, center in CENTERS.items():
            designs.append(
                {
                    "name": f"soft_{width}_{half}_{band}",
                    "family": "soft_distance",
                    "width": width,
                    "center": center,
                    "band": band,
                    "half_life": half,
                }
            )
    return {d["name"]: d for d in designs}


def _grid(specs):
    structures = [
        (d["family"], (name,), gate)
        for name, d in specs.items()
        for gate in ((d["band"],) if "band" in d else ("all_turf", *BANDS))
    ]
    for width, half in ((400, None), (700, None), (500, 4)):
        structures.append(
            (
                "soft_distance",
                tuple(f"soft_{width}_{half}_{band}" for band in BANDS),
                "all_turf",
            )
        )
    plans = [
        {"family": family, "models": names, "gate": gate, "trees": n, "replace": w}
        for (family, names, gate), n, w in product(structures, TREES, REPLACE)
    ]
    return [{**plan, "id": common.digest(plan)} for plan in plans]


def _weight(train, recipe, year):
    season = train.race_date.str[:4].astype(int).to_numpy()
    delay = year - 2 - season
    c.REQUIRE((delay >= 0).all(), "TURF_WEIGHT_TRAINING_DATE")
    half = recipe.get("half_life")
    weights = np.exp2(-delay / half) if half else np.ones(len(train))
    if "width" in recipe:
        gap = (train.distance.to_numpy(dtype=float) - recipe["center"]) / recipe[
            "width"
        ]
        weights *= 0.20 + 0.80 * np.exp(-0.5 * gap**2)
    if "dirt_weight" in recipe:
        weights *= np.where(train.track_code.eq(1), 1.0, recipe["dirt_weight"])
    return weights / weights.mean()


def _objective(train, sample, stage):
    if stage is None:
        ranks, function = lite._objective(train, "place_priority")

        def weighted(scores, dataset):
            grad, hess = function(scores, dataset)
            return grad * sample, hess * sample

        return ranks, weighted
    ranks, counts, starts, stages = rank._stage_layout(train)
    if stage == "small_field":
        small = np.repeat(counts <= 7, counts)
        weights = (0.25, np.where(small, 0.60, 0.30), np.where(small, 0.15, 0.45))
    else:
        weights = {"balanced": (0.40, 0.30, 0.30), "top2": (0.30, 0.45, 0.25)}[stage]

    def weighted(scores, dataset):
        c.REQUIRE(np.array_equal(dataset.get_label(), ranks), "TURF_WEIGHT_LABEL_ORDER")
        grad, hess = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, winner), weight, temp in zip(
            stages, weights, lite.s.TEMPERATURES, strict=True
        ):
            probability = rank._stage_prob(scores / temp, risk, counts, starts)
            grad += (weight / temp) * (probability - winner)
            hess += (weight / temp**2) * probability * (1 - probability)
        return grad * sample, np.maximum(
            hess, rank.race.PROFILE["hessian_floor"]
        ) * sample

    return ranks, weighted


def _fit(train, test, native, recipe, year, checkpoints, models):
    if "dirt_weight" not in recipe:
        train = train.loc[train.track_code.eq(1)]
    if "years" in recipe:
        train = train.loc[
            train.race_date.str[:4].astype(int).gt(year - 2 - recipe["years"])
        ]
    train = train.reset_index(drop=True)
    cats, cols = native["categorical"], native["numeric"]
    dictionary, observed = a.category_maps(train, cats)
    spec = dict(
        numeric=cols,
        categorical=cats,
        cat_maps=dictionary,
        observed_categories=observed,
        reference_offset=0.65,
        temperatures=lite.s.TEMPERATURES,
    )
    sample = _weight(train, recipe, year)
    sizes = rank.race.sizes_from_ids(train.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    per_race = sample[starts]
    c.REQUIRE(
        np.array_equal(sample, np.repeat(per_race, sizes)),
        "TURF_WEIGHT_FIELD_INCOMPLETE",
    )
    labels, objective = _objective(train, sample, recipe.get("stage"))
    data = lgb.Dataset(
        np.asfortranarray(a.design_matrix(train, spec)),
        label=labels,
        init_score=refine._offset(train),
        feature_name=cols + cats,
        categorical_feature=cats,
    )
    leaves, minimum, regularization = lite.PROFILES["compact"]
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "learning_rate": 0.08,
            "num_leaves": leaves,
            "min_data_in_leaf": minimum,
            "lambda_l2": regularization,
        },
        data,
        num_boost_round=max(checkpoints),
    )
    if models is not None:
        store = ArtifactStore(models / recipe["name"])
        store.write_bytes("model.txt", model.model_to_string().encode())
        store.write_json("inputs.json", {**spec, "rounds": sorted(checkpoints)})
    result = _project(test, spec, model, checkpoints)
    return result, {
        "races": len(sizes),
        "first": train.race_date.min(),
        "last": train.race_date.max(),
        "effective_races": float(per_race.sum() ** 2 / (per_race**2).sum()),
    }


def _project(rows, spec, model, checkpoints):
    c.REQUIRE(
        model.feature_name() == spec["numeric"] + spec["categorical"],
        "TURF_WEIGHT_SPEC_CHANGED",
    )
    x = a.design_matrix(rows, spec)
    sizes = rank.race.sizes_from_ids(rows.race_id.to_numpy())
    offset = refine._offset(rows)
    return {
        n: refine._marginals(
            model.predict(x, raw_score=True, num_iteration=n, num_threads=1) + offset,
            sizes,
            spec["temperatures"],
        )
        for n in checkpoints
    }


def _model_rounds(grid):
    return {
        name: {t["trees"] for t in grid if name in t["models"]}
        for name in sorted({name for t in grid for name in t["models"]})
    }


def _slice(rows, projections):
    mask = rows.track_code.eq(1).to_numpy(dtype=bool)
    return rows.loc[mask].reset_index(drop=True), {
        k: v[mask] for k, v in projections.items()
    }


def _evaluate(rows, probability, specialists, trials, stamp, store):
    labels = refine.prev._fast_layout(rows)
    sizes = labels[0]
    buckets = lite._masks(rows, sizes)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[starts]
    baseline, previous = probability["production"], probability[ANCHOR]
    prior_events = ensemble._metrics(previous, labels)
    prior = a._summarize(prior_events)
    output = []
    for t in trials:
        positions = t["models"]
        gate = buckets[t["gate"]]
        if len(positions) == 1:
            raw = specialists[positions[0]][t["trees"]]
        else:
            raw = np.empty_like(previous)
            for band, key in zip(BANDS, positions, strict=True):
                mask = np.repeat(buckets[band], sizes)
                raw[mask] = specialists[key][t["trees"]][mask]
        active = np.repeat(gate, sizes)
        candidate = 0.60 * baseline[active] + 0.40 * raw[active]
        pred = previous.copy()
        pred[active] += t["replace"] * (candidate - previous[active])
        ensemble._probability_contract(pred, sizes)
        events = ensemble._metrics(pred, labels)
        scores = a._summarize(events)
        result = {
            **t,
            "applied_races": int(gate.sum()),
            "applied_days": len(set(days[gate])),
            "metrics": scores,
            "delta": {m: scores[m] - prior[m] for m in METRICS},
            "prediction_sha": c._hash(pred),
        }
        if stamp != "2024":
            result["paired_day95"] = ensemble._day_interval(events, prior_events, days)
        if stamp in ("2026", "saved_morning"):
            values = dict(zip(rank.PREDICTIONS, pred.T, strict=True))
            file = store.write_parquet(
                f"{stamp}/predictions/{t['id']}.parquet", rows[c.KEYS].assign(**values)
            )
            result["file_sha"] = common.file_sha(file)
        output.append(result)
    return {"races": len(sizes), "baseline": prior, "trials": output}


def _pick(result, grid):
    trial_map = {t["id"]: t for t in grid}
    pool = [
        r
        for r in result["trials"]
        if r["applied_races"] >= 100 and r["applied_days"] >= 20
    ]

    def balanced(r):
        return max(r["delta"][m] / result["baseline"][m] for m in METRICS), r["id"]

    families = sorted({r["family"] for r in pool})
    selected = {
        family: min((r for r in pool if r["family"] == family), key=balanced)["id"]
        for family in families
    }
    for metric in METRICS:
        selected[metric] = min(pool, key=lambda r: (r["delta"][metric], r["id"]))["id"]
    picked = [trial_map[key] for key in dict.fromkeys(selected.values())]
    return common.seal({"picked": selected, "trials": picked}, "selection_sha")


def run(output):
    store = ArtifactStore(output.resolve())
    axes, native, release_path, base, refs, snapshots, prior_selection, prior = (
        ensemble._load_history()
    )
    active = serving.surface_activation(ensemble.ROOT, now=datetime.now(UTC))
    turf_manifest = serving.turf_release_path(ensemble.ROOT)
    turf = c._sealed(turf_manifest, "release_sha")
    c.REQUIRE(
        active["turf_release_sha"] == turf["release_sha"]
        and turf["base_release_sha"] == base["release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.40,
        "TURF_WEIGHT_ACTIVE_CHANGED",
    )
    old_trial = next(x for x in prior_selection["candidates"] if x["id"] == ANCHOR)
    designs = _specifications()
    grid = _grid(designs)
    for path in (Path(__file__), turf_manifest, c.MORNING, c.REPLAY, c.RESULT_EVIDENCE):
        refs[str(path)] = common.file_sha(path)
    registration = common.seal(
        {
            "active_release_sha": active["release_sha"],
            "anchor": ANCHOR,
            "features": native["numeric"] + native["categorical"],
            "method": "One weight per full historical field; average one; no target JRA odds. Same forecast recipe as current turf. Some branches use a smaller incremental blend.",
            "training": "2016 onward unless a rolling-window proposal trims the years. All train through evaluation year minus two.",
            "selection": "2024 only, worst relative loss by family, plus each individual loss. Same 2025, 2026 and archive mornings as prior work.",
            "sources": refs,
            "recipes": designs,
            "trials": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = axes.race_date.str[:4].astype(int)
    report, trials = {}, grid
    for year in (2024, 2025, 2026):
        train = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        test = axes.loc[years.eq(year)].reset_index(drop=True)
        full_sizes = refine.prev._fast_layout(test)[0]
        baseline, stages = snapshots[year]
        projections = ensemble._trained(
            year,
            train,
            test,
            native,
            [old_trial],
            baseline,
            stages,
            full_sizes,
            lite._masks(test, full_sizes),
            1,
            prior,
        )
        test, probability = _slice(test, projections)
        specialists, trained = {}, {}
        model_root = store.root / "2026/models" if year == 2026 else None
        for name, checkpoints in _model_rounds(trials).items():
            specialists[name], trained[name] = _fit(
                train, test, native, designs[name], year, checkpoints, model_root
            )
            print(year, "trained", name, flush=True)
        summary = {
            **_evaluate(test, probability, specialists, trials, str(year), store),
            "training": trained,
        }
        store.write_json(f"{year}/results.json", summary)
        report[str(year)] = summary
        if year == 2024:
            selection = _pick(summary, grid)
            store.write_json("selection.json", selection)
            trials = selection["trials"]
    rows, projections, evidence = ensemble._morning(release_path, [old_trial], prior)
    rows, probability = _slice(rows, projections)
    specialists = {}
    for name, checkpoints in _model_rounds(trials).items():
        path = store.root / "2026/models" / name
        specialists[name] = _project(
            rows,
            common.read(path / "inputs.json"),
            lgb.Booster(model_file=str(path / "model.txt")),
            checkpoints,
        )
    morning = _evaluate(rows, probability, specialists, trials, "saved_morning", store)
    store.write_json("saved_morning/results.json", morning)
    cohorts = (report["2025"], report["2026"], morning)
    joint = set.intersection(
        *[
            {r["id"] for r in studies["trials"] if max(r["delta"].values()) < 0}
            for studies in cohorts
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "candidate_count": len(grid),
                "development_fits": len(designs),
                "distinct_development_predictions": len(
                    {r["prediction_sha"] for r in report["2024"]["trials"]}
                ),
                "replays": {y: report[y] for y in ("2025", "2026")},
                "saved_morning": morning,
                "saved_morning_evidence": evidence,
                "all_three_all_cohorts": sorted(joint),
                "prospective_data_used": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    print(run(p.parse_args().output), flush=True)
