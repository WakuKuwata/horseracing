"""Matched JRDB refits of surface and distance specialists on complete fields."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_specialist_search as specialist

accuracy = specialist.accuracy
core, refine, rank, common = (
    specialist.core,
    specialist.refine,
    specialist.rank,
    specialist.common,
)
PRIOR = core.PRIOR.parent / "stable-specialists224-20261201-v2"
MIN_TRAINING_RACES = 300
YEARS = (2024, 2025, 2026)
BANDS = {
    "3band": ("short", "mid_2000", "long_2000"),
    "4band": ("short", "mile", "mid_2200", "long_2200"),
}
DISTANCES = {
    "short": (0, 1400),
    "mid_2000": (1400, 2000),
    "long_2000": (2000, None),
    "mile": (1400, 1800),
    "mid_2200": (1800, 2200),
    "long_2200": (2200, None),
}
POLICIES = {
    "global": (None, False, False),
    "surface": (None, True, False),
    "distance3": ("3band", False, False),
    "distance4": ("4band", False, False),
    "surface_distance3": ("3band", True, False),
    "surface_distance4": ("4band", True, False),
    "partial_surface_distance3": ("3band", True, True),
    "partial_surface_distance4": ("4band", True, True),
}
TIMES = (30, 50)
WEIGHTS = (0.25, 0.50, 0.75, 1.0)
SURFACES = ("turf", "dirt")
HEADLINE = "winner_nll"


def _gates(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    field = rows.iloc[starts]
    distance = field.distance.to_numpy(dtype=int, na_value=0)
    course = field.track_code.to_numpy(dtype=int, na_value=0)
    core.REQUIRE(
        np.array_equal(
            np.repeat(course, sizes), rows.track_code.to_numpy(dtype=int, na_value=0)
        )
        and np.array_equal(
            np.repeat(distance, sizes), rows.distance.to_numpy(dtype=int, na_value=0)
        )
        and np.isin(course, [1, 2]).all()
        and (distance > 0).all(),
        "DISTANCE_CARD_FIELD_CHANGED",
    )
    masks = {
        "global_study": np.ones(len(sizes), dtype=bool),
        "turf": course == 1,
        "dirt": course == 2,
    }
    for name, (left, right) in DISTANCES.items():
        within = (distance > left) & (True if right is None else distance <= right)
        masks[name] = within
        for surface in SURFACES:
            masks[f"{surface}_{name}"] = masks[surface] & within
    for members in BANDS.values():
        core.REQUIRE(
            np.all(np.sum([masks[part] for part in members], axis=0) == 1),
            "DISTANCE_PARTITION_INVALID",
        )
    masks["distance_switch"] = specialist._gates(rows, sizes)["distance_change"]
    return masks


def proposals():
    return [
        {
            "id": common.digest([name, trees, weight]),
            "policy": name,
            "trees": trees,
            "weight": weight,
        }
        for name, trees, weight in itertools.product(POLICIES, TIMES, WEIGHTS)
    ]


def _input():
    rows, groups, spec, baseline, release, refs = accuracy._baseline()
    form_path = refine.RELEASE / "form.parquet"
    features = specialist._prior_experience(rows, pd.read_parquet(form_path))
    numeric = (
        spec["numeric"]
        + [
            column
            for group in accuracy.FAMILIES["combined_jrdb"]
            for column in groups[group]
        ]
        + features.columns.tolist()
    )
    rows = pd.concat([rows, features], axis=1)
    rows = rows[
        list(dict.fromkeys([*core.KEYS, *core.LABELS, *numeric, *spec["categorical"]]))
    ]
    for path in (
        Path(__file__),
        Path(specialist.__file__),
        Path(accuracy.__file__),
        PRIOR / "report.json",
        PRIOR / "selection.json",
    ):
        refs[str(path)] = common.file_sha(path)
    return rows, numeric, spec, baseline, release, refs


def _worker(train, test, numeric, spec, year):
    specialist._init(train, test, {"experience": numeric}, spec, year)
    specialist.STATE["gates"].update(_gates(train, specialist.STATE["sizes"]))


def _replace(out, values, gate, sizes):
    chosen = np.repeat(gate, sizes)
    out[chosen] = values[chosen]


def _policy(name, full, gates, sizes):
    band, by_surface, partial = POLICIES[name]
    if band is None and not by_surface:
        return full["global_study"]
    result = full["global_study"].copy()
    if by_surface:
        for surface in SURFACES:
            _replace(result, full[surface], gates[surface], sizes)
    if band is None:
        return result
    if not by_surface:
        for sub in BANDS[band]:
            _replace(result, full[sub], gates[sub], sizes)
        return result
    for surface, sub in itertools.product(SURFACES, BANDS[band]):
        child = f"{surface}_{sub}"
        if child in full:
            candidate = (full[child] + full[surface]) * 0.5 if partial else full[child]
            _replace(result, candidate, gates[child], sizes)
    return result


def _delta_interval(events, comparison, days, mask):
    if len(set(days[mask])) < 10:
        return None
    return accuracy._day_bounds(
        specialist._subset(events, mask),
        specialist._subset(comparison, mask),
        days[mask],
    )


def _evaluate(test, sizes, labels, baseline, candidate, masks, surface):
    samples = accuracy._events(test, candidate, labels)
    original = accuracy._events(test, baseline, labels)
    surface_events = accuracy._events(test, surface, labels)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = test.race_date.to_numpy()[starts]
    return {
        name: {
            "races": int(mask.sum()),
            "production": accuracy._summarize(specialist._subset(original, mask)),
            "surface_only": accuracy._summarize(
                specialist._subset(surface_events, mask)
            ),
            "candidate": accuracy._summarize(specialist._subset(samples, mask)),
            "delta_vs_production_day95": _delta_interval(samples, original, days, mask),
            "delta_vs_surface_day95": _delta_interval(
                samples, surface_events, days, mask
            ),
        }
        for name, mask in masks.items()
        if mask.any()
    }


def _match_previous(year, test, sizes, masks, base, surface, previous, selection):
    for scope in SURFACES:
        key = selection["selections"][f"{scope}_winner_nll"]
        rel = f"{year}/predictions/{key}.parquet"
        path = PRIOR / rel
        core.REQUIRE(
            common.file_sha(path) == previous["outputs"][rel],
            "DISTANCE_SURFACE_INPUT_CHANGED",
        )
        target = next(x for x in selection["shortlist"] if x["id"] == key)
        core.REQUIRE(
            target["rounds"] == 50 and target["model_weight"] == 0.25,
            "DISTANCE_SURFACE_REFERENCE_CHANGED",
        )
        saved = pd.read_parquet(path)
        fields = saved[rank.PREDICTIONS].to_numpy()
        picked = np.repeat(masks[scope], sizes)
        core.REQUIRE(
            saved[core.KEYS].equals(test[core.KEYS])
            and np.allclose(fields[picked], surface[picked], atol=1e-12, rtol=0)
            and np.allclose(fields[~picked], base[~picked], atol=1e-12, rtol=0),
            "DISTANCE_SURFACE_REPLAY_DIFFERS",
        )


def _year(
    year,
    rows,
    numeric,
    spec,
    baseline,
    grid,
    fixed,
    workers,
    store,
    previous,
    selection,
):
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(2016, year - 2)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    masks = _gates(test, sizes)
    train_gates = _gates(train, rank.race.sizes_from_ids(train.race_id.to_numpy()))
    available = {
        k: int(v.sum()) for k, v in train_gates.items() if k != "distance_switch"
    }
    jobs = [k for k, n in available.items() if n >= MIN_TRAINING_RACES]
    projected, meta = {n: {} for n in TIMES}, {}
    base, base_scores = baseline
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker,
        initargs=(train, test, numeric, spec, year),
    ) as pool:
        running = {
            name: pool.submit(
                specialist._fit,
                ("experience", name, "joint"),
                TIMES,
                store.root / "2026/models" if year == 2026 else None,
            )
            for name in jobs
        }
        for name, job in running.items():
            scores, info = job.result()
            core.REQUIRE(
                info["train_races"] == available[name],
                "DISTANCE_SPECIALIST_SCOPE_CHANGED",
            )
            for n, score in scores.items():
                projected[n][name] = specialist._compose(
                    "joint", score, base_scores, sizes
                )
            meta[name] = info
    policies = {
        n: {p: _policy(p, src, masks, sizes) for p in POLICIES}
        for n, src in projected.items()
    }
    surface = specialist._mix(
        base, policies[50]["surface"], masks["global_study"], sizes, 0.25
    )
    if year in (2025, 2026):
        _match_previous(year, test, sizes, masks, base, surface, previous, selection)
    primary = {t["id"] for t in grid if t["trees"] == 50 and t["weight"] == 0.25}
    requested = primary | fixed
    baseline_metrics = accuracy._summarize(accuracy._events(test, base, labels))
    out, detailed = [], {}
    for trial in grid:
        values = specialist._mix(
            base,
            policies[trial["trees"]][trial["policy"]],
            masks["global_study"],
            sizes,
            trial["weight"],
        )
        events = accuracy._events(test, values, labels)
        out.append(
            {
                **trial,
                "metrics": accuracy._summarize(events),
                "probability_sha256": core._hash(values),
            }
        )
        if trial["id"] in requested:
            groups = (
                masks
                if trial["id"] in primary
                else {"global_study": masks["global_study"]}
            )
            detailed[trial["id"]] = _evaluate(
                test, sizes, labels, base, values, groups, surface
            )
            if year == 2026:
                store.write_parquet(
                    f"2026/predictions/{trial['id']}.parquet",
                    test[core.KEYS].assign(
                        **dict(zip(rank.PREDICTIONS, values.T, strict=True))
                    ),
                )
    return {
        "races": len(sizes),
        "baseline": baseline_metrics,
        "training_support": available,
        "fitted": meta,
        "trials": out,
        "comparisons": detailed,
    }


def _freeze(items):
    board = items["trials"]
    return {
        name: min(
            (r for r in board if r["policy"] == name),
            key=lambda x: (x["metrics"][HEADLINE], x["id"]),
        )["id"]
        for name in POLICIES
    }


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, numeric, spec, baseline, release, refs = _input()
    previous = core._sealed(PRIOR / "report.json", "report_sha")
    selection = core._sealed(PRIOR / "selection.json", "selection_sha")
    grid = proposals()
    registration = common.seal(
        {
            "study": "Distance and surface only change which prior races train the expert. All models use the same features, objective, fixed equal training-year weights and 100 minimum rows per leaf.",
            "release_sha": release["release_sha"],
            "inputs": refs,
            "previous_selection": selection["selection_sha"],
            "market": "No same-race odds. Past odds and JRDB reference retained.",
            "feature_vintage": "Same experience features as prior specialist, with whole histories through the registered seven-day lag. Archived historical morning inputs are reconstructed.",
            "distances_exclusive_lower_inclusive_upper": DISTANCES,
            "partitions": BANDS,
            "structures": POLICIES,
            "split": "Development 2024; every predefined policy replayed 2025–2026. Best per structure fixed using 2024 winner NLL.",
            "matched_comparison": "50 trees, new model 25%, fixed before evaluation",
            "min_expert_training_races": MIN_TRAINING_RACES,
            "unsupported_cell": "reuse surface specialist",
            "trials": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    board = _year(
        2024,
        rows,
        numeric,
        spec,
        baseline[2024],
        grid,
        set(),
        workers,
        store,
        previous,
        selection,
    )
    store.write_json("2024/results.json", board)
    options = _freeze(board)
    frozen = common.seal({"best_by_structure": options}, "selection_sha")
    store.write_json("selection.json", frozen)
    replays = {}
    for year in (2025, 2026):
        y = _year(
            year,
            rows,
            numeric,
            spec,
            baseline[year],
            grid,
            set(options.values()),
            workers,
            store,
            previous,
            selection,
        )
        store.write_json(f"{year}/results.json", y)
        replays[str(year)] = y
    report = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": frozen["selection_sha"],
            "patterns": len(grid),
            "distinct_development_forecasts": len(
                {v["probability_sha256"] for v in board["trials"]}
            ),
            "fixed_by_structure": options,
            "replays": replays,
            "prior_surface_prediction_reproduced": True,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
