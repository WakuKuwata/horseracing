"""Test turf training that simulates missing morning feature groups."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving

from . import stable_turf_training_weights as trial

q, c, lite, common, refine = (
    trial.ensemble,
    trial.c,
    trial.lite,
    trial.common,
    trial.refine,
)
ANCHOR = trial.ANCHOR


def _groups(numeric):
    support = {
        "workouts": [n for n in numeric if n.startswith(("cha_", "cyb_", "workout_"))],
        "prior_form": [
            n
            for n in numeric
            if n.startswith(("form_", "previous_", "early_", "late_", "finish_gain_"))
            or n in ("relative_late_rank", "relative_last_clock_rank")
        ],
    }
    support["both"] = support["workouts"] + support["prior_form"]
    c.REQUIRE(
        all(support.values()) and len(set(support["both"])) == len(support["both"]),
        "TURF_MISSING_GROUP_CONTRACT",
    )
    return support


def _recipes(support):
    recipes = {
        f"{name}_{rate}": (name, rate) for name, rate in product(support, (10, 25))
    }
    items = [
        {
            "models": (name,),
            "family": group,
            "gate": gate,
            "trees": trees,
            "replace": weight,
        }
        for (name, (group, _)), gate, trees, weight in product(
            recipes.items(),
            ("all_turf", *trial.BANDS),
            (35, 50, 70),
            (0.25, 0.50, 0.75, 1.0),
        )
    ]
    return recipes, [{**r, "id": common.digest(r)} for r in items]


def _masked(rows, columns, group, rate):
    digest = {
        value: int(common.digest(["turf-morning-missing-v1", group, value])[:8], 16)
        for value in rows.race_id.unique()
    }
    field = rows.race_id.map(digest).to_numpy(dtype=np.uint64)
    mask = (field % 100) < rate
    altered = rows.copy()
    altered.loc[mask, columns] = np.nan
    return altered, int(altered.loc[mask, "race_id"].nunique())


def run(output):
    store = trial.ArtifactStore(output.resolve())
    axes, spec, path, base, refs, snapshots, original_selection, previous = (
        q._load_history()
    )
    active = serving.surface_activation(q.ROOT, now=datetime.now(UTC))
    manifest = serving.turf_release_path(q.ROOT)
    turf = c._sealed(manifest, "release_sha")
    c.REQUIRE(
        active
        and active["turf_release_sha"] == turf["release_sha"]
        and turf["base_release_sha"] == base["release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.40,
        "TURF_MISSING_ACTIVE_CHANGED",
    )
    original = next(t for t in original_selection["candidates"] if t["id"] == ANCHOR)
    support = _groups(spec["numeric"])
    recipes, universe = _recipes(support)
    for p in (
        Path(__file__),
        Path(trial.__file__),
        manifest,
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(p)] = common.file_sha(p)
    protocol = common.seal(
        {
            "release_sha": active["release_sha"],
            "anchor": ANCHOR,
            "method": "In training only, set complete specified JRDB feature groups missing for the whole field. Deterministic hash of race ID without labels. Evaluation uses observed inputs unmodified.",
            "market": "No target JRA market data. Unchanged deployed input features.",
            "selection": "2024 only; historical refits use 2016 through Y−2.",
            "inputs": refs,
            "feature_groups": support,
            "recipes": recipes,
            "proposals": universe,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    years = axes.race_date.str[:4].astype(int)
    scores, choices = {}, universe
    for year in (2024, 2025, 2026):
        train = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(rows)[0]
        benchmark, stages = snapshots[year]
        proposals = q._trained(
            year,
            train,
            rows,
            spec,
            [original],
            benchmark,
            stages,
            sizes,
            lite._masks(rows, sizes),
            1,
            previous,
        )
        train = train.loc[train.track_code.eq(1)].reset_index(drop=True)
        rows, projections = trial._slice(rows, proposals)
        forecasts, training = {}, {}
        for name, trees in trial._model_rounds(choices).items():
            group, rate = recipes[name]
            altered, masked_count = _masked(train, support[group], group, rate)
            forecasts[name], training[name] = trial._fit(
                altered,
                rows,
                spec,
                {"name": name},
                year,
                trees,
                store.root / "2026/models" if year == 2026 else None,
            )
            training[name]["masked_races"] = masked_count
            print(year, name, masked_count, flush=True)
        stamp = str(year)
        score = trial._evaluate(rows, projections, forecasts, choices, stamp, store)
        score["training"] = training
        store.write_json(f"{stamp}/results.json", score)
        scores[stamp] = score
        if year == 2024:
            selection = trial._pick(score, universe)
            store.write_json("selection.json", selection)
            choices = selection["trials"]
    rows, preds, proof = q._morning(path, [original], previous)
    rows, projections = trial._slice(rows, preds)
    forecasts = {}
    for name, trees in trial._model_rounds(choices).items():
        model = store.root / "2026/models" / name
        forecasts[name] = trial._project(
            rows,
            common.read(model / "inputs.json"),
            lgb.Booster(model_file=str(model / "model.txt")),
            trees,
        )
    observed = trial._evaluate(
        rows, projections, forecasts, choices, "saved_morning", store
    )
    store.write_json("saved_morning/results.json", observed)
    verified = set.intersection(
        *[
            {t["id"] for t in year["trials"] if max(t["delta"].values()) < 0}
            for year in (scores["2025"], scores["2026"], observed)
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": protocol["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development_fits": len(recipes),
                "candidates": len(universe),
                "distinct_development_forecasts": len(
                    {t["prediction_sha"] for t in scores["2024"]["trials"]}
                ),
                "replays": {k: scores[k] for k in ("2025", "2026")},
                "saved_morning": observed,
                "morning_input": proof,
                "all_three_all_cohorts": sorted(verified),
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
