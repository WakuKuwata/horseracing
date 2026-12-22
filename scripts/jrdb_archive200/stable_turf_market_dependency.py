"""Replay reference-odds and historical-odds reductions with the same turf model."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving

from . import stable_turf_training_weights as experiment

q, a, c, common = experiment.ensemble, experiment.a, experiment.c, experiment.common
rank, refine, lite = experiment.rank, experiment.refine, experiment.lite
ANCHOR, METRICS = experiment.ANCHOR, experiment.METRICS


def _design():
    rows = (
        ("matched_current", "control", True, "all", 0.65),
        ("offset_half", "offset", True, "all", 0.325),
        ("offset_zero", "offset", True, "all", 0.0),
        ("no_reference", "reference_features", False, "all", 0.0),
        ("reference_offset_only", "reference_features", False, "all", 0.65),
        ("no_past", "past_features", True, "none", 0.65),
        ("no_past_half", "past_features", True, "none", 0.325),
        ("no_past_zero_offset", "past_features", True, "none", 0.0),
        ("past_final", "past_final_only", True, "final", 0.65),
        ("past_final_half", "past_final_only", True, "final", 0.325),
        ("no_direct_odds", "no_direct_odds", False, "none", 0.0),
        ("only_past_final", "past_final_only", False, "final", 0.0),
    )
    configs = {
        name: dict(name=name, family=family, ref=ref, past=past, offset=offset)
        for name, family, ref, past, offset in rows
    }
    trials = [
        {
            "family": d["family"],
            "models": (d["name"],),
            "gate": gate,
            "trees": n,
            "replace": w,
        }
        for d, gate, n, w in product(
            configs.values(),
            ("all_turf", *experiment.BANDS),
            (35, 50, 70),
            (0.25, 0.50, 0.75, 1.0),
        )
    ]
    return configs, [{**r, "id": common.digest(r)} for r in trials]


def _columns(numeric, panel):
    c.REQUIRE({"ref_win", "ref_place"} <= set(numeric), "TURF_MARKET_REFERENCE_COLUMNS")
    reference = ("ref_",) if not panel["ref"] else ()
    past = {
        "all": (),
        "none": ("past_",),
        "final": ("past_morning_", "past_win_move_", "past_place_move_"),
    }[panel["past"]]
    return [col for col in numeric if not col.startswith(reference + past)]


def _offset(rows, strength):
    return (
        np.zeros(len(rows))
        if strength == 0
        else refine._offset(rows) * (strength / 0.65)
    )


def _predict(rows, spec, model, rounds):
    c.REQUIRE(
        model.feature_name() == spec["numeric"] + spec["categorical"],
        "TURF_MARKET_SPEC_CHANGED",
    )
    x = a.design_matrix(rows, spec)
    sizes = rank.race.sizes_from_ids(rows.race_id.to_numpy())
    offset = _offset(rows, spec["reference_offset"])
    return {
        n: refine._marginals(
            model.predict(x, raw_score=True, num_iteration=n, num_threads=1) + offset,
            sizes,
            spec["temperatures"],
        )
        for n in rounds
    }


def _train(train, test, native, panel, rounds, store):
    cats = native["categorical"]
    cols = _columns(native["numeric"], panel)
    dictionary, observed = a.category_maps(train, cats)
    spec = dict(
        numeric=cols,
        categorical=cats,
        cat_maps=dictionary,
        observed_categories=observed,
        reference_offset=panel["offset"],
        temperatures=lite.s.TEMPERATURES,
    )
    target, objective = lite._objective(train, "place_priority")
    inputs = lgb.Dataset(
        np.asfortranarray(a.design_matrix(train, spec)),
        label=target,
        init_score=_offset(train, panel["offset"]),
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
        inputs,
        num_boost_round=max(rounds),
    )
    if store is not None:
        models = experiment.ArtifactStore(store / panel["name"])
        models.write_bytes("model.txt", model.model_to_string().encode())
        models.write_json("inputs.json", {**spec, "rounds": sorted(rounds)})
    return _predict(test, spec, model, rounds)


def _pick(development, trials):
    table = development["trials"]
    baseline = development["baseline"]
    pool = [
        t
        for t in table
        if t["applied_races"] >= 100
        and t["applied_days"] >= 20
        and t["family"] != "control"
        and any(abs(v) > 1e-13 for v in t["delta"].values())
    ]

    def balanced(t):
        return max(t["delta"][k] / baseline[k] for k in METRICS), t["id"]

    families = sorted({t["family"] for t in pool})
    markers = {
        family: min((t for t in pool if t["family"] == family), key=balanced)["id"]
        for family in families
    }
    for scope in ("all_turf", *experiment.BANDS):
        markers[scope] = min((t for t in pool if t["gate"] == scope), key=balanced)[
            "id"
        ]
    index = {t["id"]: t for t in trials}
    selections = [index[key] for key in dict.fromkeys(markers.values())]
    return common.seal({"picks": markers, "trials": selections}, "selection_sha")


def run(output):
    store = experiment.ArtifactStore(output.resolve())
    axes, native, path, base, refs, snapshots, selection, evidence = q._load_history()
    now = datetime.now(UTC)
    active = serving.distance_activation(q.ROOT, now=now)
    surface = serving.surface_activation(q.ROOT, now=now)
    turf_path = serving.turf_release_path(q.ROOT)
    turf = c._sealed(turf_path, "release_sha")
    c.REQUIRE(
        active
        and surface
        and active["surface_release_sha"] == surface["release_sha"]
        and surface["turf_release_sha"] == turf["release_sha"]
        and active["base_release_sha"]
        == turf["base_release_sha"]
        == base["release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.40,
        "TURF_MARKET_ANCHOR_CHANGED",
    )
    original = next(t for t in selection["candidates"] if t["id"] == ANCHOR)
    configurations, candidates = _design()
    for file in (
        Path(__file__),
        Path(experiment.__file__),
        turf_path,
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
        serving.distance_activation_path(q.ROOT),
    ):
        refs[str(file)] = common.file_sha(file)
    registration = common.seal(
        {
            "active_release": active["release_sha"],
            "anchor": ANCHOR,
            "source_pins": refs,
            "method": "Separate the pre-race JRDB reference columns and initial offset from the market fields of earlier races. Current JRA win/place odds are never used. The base 60% of each deployed turf forecast stays fixed.",
            "selection": "2024 only, minimum worst relative loss per ablation family and turf distance band. Exclude candidates with unchanged probabilities as reflected by identical losses.",
            "configurations": configurations,
            "candidates": candidates,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    output, trials = {}, candidates
    years = axes.race_date.str[:4].astype(int)
    for year in (2024, 2025, 2026):
        train = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(rows)[0]
        baseline, stages = snapshots[year]
        compared = q._trained(
            year,
            train,
            rows,
            native,
            [original],
            baseline,
            stages,
            sizes,
            lite._masks(rows, sizes),
            1,
            evidence,
        )
        train = train.loc[train.track_code.eq(1)].reset_index(drop=True)
        rows, compared = experiment._slice(rows, compared)
        models = {}
        for name, rounds in experiment._model_rounds(trials).items():
            models[name] = _train(
                train,
                rows,
                native,
                configurations[name],
                rounds,
                store.root / "2026/models" if year == 2026 else None,
            )
            print(year, name, flush=True)
        if year == 2024:
            control = (
                0.60 * compared["production"] + 0.40 * models["matched_current"][50]
            )
            c.REQUIRE(
                np.allclose(control, compared[ANCHOR], rtol=0, atol=1e-12),
                "TURF_MARKET_MATCHED_CONTROL_DIFFERS",
            )
        stamp = str(year)
        result = experiment._evaluate(rows, compared, models, trials, stamp, store)
        store.write_json(f"{stamp}/results.json", result)
        output[stamp] = result
        if year == 2024:
            locked = _pick(result, candidates)
            store.write_json("selection.json", locked)
            trials = locked["trials"]
    rows, compared, morning_proof = q._morning(path, [original], evidence)
    rows, compared = experiment._slice(rows, compared)
    models = {}
    for name, rounds in experiment._model_rounds(trials).items():
        folder = store.root / "2026/models" / name
        models[name] = _predict(
            rows,
            common.read(folder / "inputs.json"),
            lgb.Booster(model_file=str(folder / "model.txt")),
            rounds,
        )
    morning = experiment._evaluate(
        rows, compared, models, trials, "saved_morning", store
    )
    store.write_json("saved_morning/results.json", morning)
    groups = (output["2025"], output["2026"], morning)
    passed = set.intersection(
        *[
            {t["id"] for t in panel["trials"] if max(t["delta"].values()) < 0}
            for panel in groups
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": locked["selection_sha"],
                "development_fits": len(configurations),
                "candidate_count": len(candidates),
                "distinct_development_forecasts": len(
                    {t["prediction_sha"] for t in output["2024"]["trials"]}
                ),
                "replays": {y: output[y] for y in ("2025", "2026")},
                "saved_morning": morning,
                "morning_evidence": morning_proof,
                "all_three_all_cohorts": sorted(passed),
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print(run(p.parse_args().output), flush=True)
