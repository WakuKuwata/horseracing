"""Check whether adding the most recent complete JRDB season improves turf forecasts."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving

from . import stable_probability_audit as audit
from . import stable_turf_training_weights as experiment

q, a, c, common = experiment.ensemble, experiment.a, experiment.c, experiment.common
lite, rank, refine = experiment.lite, experiment.rank, experiment.refine
ANCHOR, METRICS = experiment.ANCHOR, experiment.METRICS
MONTHS = (
    ("full_25", 12, 0.25),
    ("full_50", 12, 0.50),
    ("full_100", 12, 1.0),
    ("full_175", 12, 1.75),
    ("autumn_100", 9, 1.0),
)
LAG = timedelta(days=7)
TREES = (35, 50, 70)


def _book():
    recipes = {
        key: {"name": key, "last_month": month, "relative_weight": w}
        for key, month, w in MONTHS
    }
    variants = [
        {
            "models": (name,),
            "family": name,
            "gate": gate,
            "trees": trees,
            "replace": weight,
        }
        for name, gate, trees, weight in product(
            recipes,
            ("all_turf", *experiment.BANDS),
            TREES,
            (0.25, 0.5, 0.75, 1.0),
        )
    ]
    return recipes, [{**r, "id": common.digest(r)} for r in variants]


def _train(train, test, spec, config, year, snapshot, rounds, model_dir):
    # One model per year, using prior-season outcomes aged at least seven days
    # at the first evaluation meeting. No training on the evaluation season.
    add_end = (
        date(year - 1, 12, 31) if config["last_month"] == 12 else date(year - 1, 9, 30)
    )
    end = min(add_end, snapshot - LAG - timedelta(days=1))
    rows = train.loc[
        train.track_code.eq(1) & train.race_date.le(end.isoformat())
    ].reset_index(drop=True)
    newer = rows.race_date.str[:4].astype(int).eq(year - 1).to_numpy()
    c.REQUIRE(
        newer.any() and rows.race_date.max() < str(snapshot),
        "TURF_PRIOR_SEASON_DATA_MISSING",
    )
    vocabulary, known = a.category_maps(rows, spec["categorical"])
    prepared = dict(
        numeric=spec["numeric"],
        categorical=spec["categorical"],
        cat_maps=vocabulary,
        observed_categories=known,
        reference_offset=0.65,
        temperatures=lite.s.TEMPERATURES,
    )
    sizes = rank.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    c.REQUIRE(
        np.array_equal(newer, np.repeat(newer[starts], sizes)),
        "TURF_PRIOR_SEASON_FIELD_SPLIT",
    )
    sample = np.where(newer, config["relative_weight"], 1.0)
    labels, objective = experiment._objective(rows, sample / sample.mean(), None)
    cols = prepared["numeric"] + prepared["categorical"]
    data = lgb.Dataset(
        np.asfortranarray(a.design_matrix(rows, prepared)),
        label=labels,
        init_score=refine._offset(rows),
        feature_name=cols,
        categorical_feature=prepared["categorical"],
    )
    leaves, minimum, regularization = lite.PROFILES["compact"]
    booster = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "learning_rate": 0.08,
            "num_leaves": leaves,
            "min_data_in_leaf": minimum,
            "lambda_l2": regularization,
        },
        data,
        num_boost_round=max(rounds),
    )
    receipt = {
        "races": len(sizes),
        "added_races": int(newer[starts].sum()),
        "training_first_day": rows.race_date.min(),
        "training_last_day": rows.race_date.max(),
        "first_evaluation_day": snapshot.isoformat(),
        "last_admissible": end.isoformat(),
    }
    if model_dir:
        store = experiment.ArtifactStore(model_dir / config["name"])
        store.write_bytes("model.txt", booster.model_to_string().encode())
        store.write_json(
            "inputs.json", {**prepared, "rounds": sorted(rounds), **receipt}
        )
    print(
        year,
        config["name"],
        receipt["added_races"],
        receipt["training_last_day"],
        flush=True,
    )
    return experiment._project(test, prepared, booster, rounds), receipt


def _pick(results, grid):
    years = ("2023", "2024")
    boards = {y: {t["id"]: t for t in results[y]["trials"]} for y in years}
    pool = [
        t
        for t in grid
        if all(
            boards[y][t["id"]]["applied_races"] >= 100
            and boards[y][t["id"]]["applied_days"] >= 20
            for y in years
        )
    ]

    def score(t):
        key = t["id"]
        return max(
            boards[y][key]["delta"][m] / results[y]["baseline"][m]
            for y in years
            for m in METRICS
        ), key

    nominated = {
        gate: min((t for t in pool if t["gate"] == gate), key=score)["id"]
        for gate in ("all_turf", *experiment.BANDS)
    }
    for family in sorted({t["family"] for t in pool}):
        nominated[family] = min((t for t in pool if t["family"] == family), key=score)[
            "id"
        ]
    index = {t["id"]: t for t in grid}
    return common.seal(
        {
            "nominations": nominated,
            "trials": [index[k] for k in dict.fromkeys(nominated.values())],
        },
        "selection_sha",
    )


def _anchor_for(year, initial, rows, spec, raw2023, snapshots, control, evidence):
    labels = refine.prev._fast_layout(rows)
    sizes = labels[0]
    masks = lite._masks(rows, sizes)
    if year != 2023:
        base, stages = snapshots[year]
        return q._trained(
            year,
            initial,
            rows,
            spec,
            [control],
            base,
            stages,
            sizes,
            masks,
            1,
            evidence,
        )
    c.REQUIRE(raw2023[c.KEYS].equals(rows[c.KEYS]), "TURF_PRIOR_SEASON_2023_KEYS")
    p = raw2023[list(serving.PROBABILITIES)].to_numpy()
    lite._prepare(initial, rows, spec, year)
    fitted, _ = lite._fit(lite._key(control), {control["trees"]}, None)
    lite.CACHE.clear()
    specialist = lite.s._compose("joint", fitted[control["trees"]], (), sizes)
    return {
        "production": p,
        ANCHOR: lite.s._mix(p, specialist, masks["all_turf"], sizes, control["weight"]),
    }


def run(output):
    store = experiment.ArtifactStore(output.resolve())
    axes, spec, base_path, release, refs, snapshots, original_choices, prior = (
        q._load_history()
    )
    manifest = c._sealed(audit.LONG / "report.json", "report_sha")
    earlier = audit._probabilities(base_path, release, manifest, refs)[2023]
    active = serving.distance_activation(q.ROOT, now=datetime.now(UTC))
    v4 = c._sealed(serving.surface_release_path(q.ROOT), "release_sha")
    turf = c._sealed(serving.turf_release_path(q.ROOT), "release_sha")
    c.REQUIRE(
        active
        and active["surface_release_sha"] == v4["release_sha"]
        and v4["turf_release_sha"] == turf["release_sha"]
        and release["release_sha"] == turf["base_release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.4,
        "TURF_PRIOR_SEASON_ACTIVE_CHANGED",
    )
    recipes, initial = _book()
    control = next(t for t in original_choices["candidates"] if t["id"] == ANCHOR)
    for f in (
        Path(__file__),
        Path(experiment.__file__),
        audit.LONG / "report.json",
        serving.distance_activation_path(q.ROOT),
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(f)] = common.file_sha(f)
    registration = common.seal(
        {
            "release_sha": active["release_sha"],
            "anchor": ANCHOR,
            "method": "Add prior-season turf records to existing 2016–Y−2 training. Fixed original features, loss and temperatures. The retrospective archive excludes records on or after the date seven days before the first evaluation meeting; original time-of-day receipt is unavailable historically. No same-race JRA market.",
            "selection": "Minimize the worst relative difference across all three losses and both development seasons 2023 and 2024. Evaluate fixed trials in 2025, 2026 and saved morning.",
            "sources": refs,
            "recipes": recipes,
            "trials": initial,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = axes.race_date.str[:4].astype(int)
    results, trials = {}, initial
    for year in (2023, 2024, 2025, 2026):
        old = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        test = axes.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(test.race_date.min())
        probs = _anchor_for(year, old, test, spec, earlier, snapshots, control, prior)
        test, probs = experiment._slice(test, probs)
        eligible = axes.loc[years.between(2016, year - 1)].reset_index(drop=True)
        variants, training = {}, {}
        for key, checkpoints in experiment._model_rounds(trials).items():
            variants[key], training[key] = _train(
                eligible,
                test,
                spec,
                recipes[key],
                year,
                snapshot,
                checkpoints,
                store.root / "2026/models" if year == 2026 else None,
            )
        stamp = str(year)
        # 2023 is also a selection period here. Do not save holdout artefacts in it.
        scored = experiment._evaluate(
            test, probs, variants, trials, "2024" if year == 2023 else stamp, store
        )
        scored["training"] = training
        results[stamp] = scored
        store.write_json(f"{stamp}/results.json", scored)
        if year == 2024:
            selection = _pick(results, initial)
            store.write_json("selection.json", selection)
            trials = selection["trials"]
    rows, probs, evidence = q._morning(base_path, [control], prior)
    rows, probs = experiment._slice(rows, probs)
    variants = {}
    for key, checkpoints in experiment._model_rounds(trials).items():
        path = store.root / "2026/models" / key
        variants[key] = experiment._project(
            rows,
            common.read(path / "inputs.json"),
            lgb.Booster(model_file=str(path / "model.txt")),
            checkpoints,
        )
    observed = experiment._evaluate(
        rows, probs, variants, trials, "saved_morning", store
    )
    store.write_json("saved_morning/results.json", observed)
    same = [
        {t["id"] for t in view["trials"] if max(t["delta"].values()) < 0}
        for view in (results["2025"], results["2026"], observed)
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "variants": len(initial),
                "training_recipes": len(recipes),
                "distinct_development_forecasts": {
                    y: len({t["prediction_sha"] for t in results[y]["trials"]})
                    for y in ("2023", "2024")
                },
                "replays": {y: results[y] for y in ("2025", "2026")},
                "saved_morning": observed,
                "morning_evidence": evidence,
                "improves_three_in_both_years": sorted(same[0] & same[1]),
                "improves_three_in_both_years_and_morning": sorted(
                    set.intersection(*same)
                ),
                "fresh_future_holdout": False,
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
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
