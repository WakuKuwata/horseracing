"""Compare regularized categorical interactions within the turf specialist."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import stable_turf_prior_season as prior

w, q, c, common = prior.experiment, prior.q, prior.c, prior.common
MARKET = ("ref_", "past_")
PEOPLE = {"jockey_id", "trainer_id"}
LINEAGE = {"sire_line", "damsire_line"}
CARD = {
    "track_code",
    "joken_code",
    "grade_code",
    "distance",
    "frame",
    "carried_weight",
    "age",
    "sex_code",
    "field_size",
}
FORM = {
    "form_surface_starts",
    "form_surface_top3_mean3",
    "form_last_same_surface",
    "previous_days_ago",
    "form_last_distance_gap",
    "form_finish_frac_mean3",
}
CONFIGS = (
    "identity_card",
    "identity_form",
    "people_and_lineage_separate",
    "market_separate",
    "venue_on_course",
    "category_penalty_mild",
    "category_penalty_strong",
)
METRICS = w.METRICS


def _params(name, columns):
    if name.startswith("category_penalty_"):
        smooth, ridge = (20, 15) if name.endswith("mild") else (50, 30)
        return {"cat_smooth": smooth, "cat_l2": ridge}, []
    all_columns = set(columns)
    identity = PEOPLE | LINEAGE
    market = {key for key in columns if key.startswith(MARKET)}
    territory = {"venue_code"}
    course = (
        CARD
        | FORM
        | {
            "early_pressure",
            "early_observed_share",
            "early_fast_share",
            "form_early_pos_frac_mean3",
            "form_last3f_frac_mean3",
        }
    )
    groups = {
        "identity_card": (all_columns - identity, CARD | identity),
        "identity_form": (all_columns - identity, CARD | FORM | identity),
        "people_and_lineage_separate": (
            all_columns - identity,
            CARD | FORM | PEOPLE,
            CARD | FORM | LINEAGE,
        ),
        "market_separate": (all_columns - market, CARD | market),
        "venue_on_course": (all_columns - territory, course | territory),
    }[name]
    c.REQUIRE(
        all_columns == set.union(*groups) and all(bool(g) for g in groups),
        "TURF_INTERACTION_FEATURE_MISSING",
    )
    indices = [
        [i for i, feature in enumerate(columns) if feature in group] for group in groups
    ]
    return {
        "interaction_constraints": json.dumps(indices, separators=(",", ":"))
    }, groups


def _paths(model):
    columns = model.feature_name()

    def collect(node, used):
        if "split_feature" not in node:
            yield used
            return
        new = used | {columns[node["split_feature"]]}
        yield from collect(node["left_child"], new)
        yield from collect(node["right_child"], new)

    for tree in model.dump_model()["tree_info"]:
        yield from collect(tree["tree_structure"], set())


def _book():
    trials = [
        {
            "family": name,
            "models": (name,),
            "gate": gate,
            "trees": trees,
            "replace": share,
        }
        for name, gate, trees, share in product(
            CONFIGS, ("all_turf", *w.BANDS), prior.TREES, (0.125, 0.25, 0.5)
        )
    ]
    return [{**trial, "id": common.digest(trial)} for trial in trials]


def _fit(eligible, rows, native, snapshot, year, rounds, output):
    end = min(date(year - 1, 12, 31), snapshot - timedelta(days=8))
    train = eligible.loc[
        eligible.track_code.eq(1) & eligible.race_date.le(end.isoformat())
    ].reset_index(drop=True)
    c.REQUIRE(
        train.race_date.max().startswith(str(year - 1)),
        "TURF_INTERACTION_LAGGED_TRAINING_MISSING",
    )
    num, cats = native["numeric"], native["categorical"]
    columns = num + cats
    vocab, observed = w.a.category_maps(train, cats)
    spec = {
        "numeric": num,
        "categorical": cats,
        "cat_maps": vocab,
        "observed_categories": observed,
        "reference_offset": 0.65,
        "temperatures": w.lite.s.TEMPERATURES,
    }
    labels, objective = w.lite._objective(train, "place_priority")
    dataset = lgb.Dataset(
        np.asfortranarray(w.a.design_matrix(train, spec)),
        label=labels,
        init_score=w.refine._offset(train),
        feature_name=columns,
        categorical_feature=cats,
    )
    leaves, minimum, regularization = w.lite.PROFILES["compact"]
    values, records = {}, {}
    for name, counts in rounds.items():
        additions, groups = _params(name, columns)
        model = lgb.train(
            {
                **w.rank.PARAMS,
                "objective": objective,
                "learning_rate": 0.08,
                "num_leaves": leaves,
                "min_data_in_leaf": minimum,
                "lambda_l2": regularization,
                **additions,
            },
            dataset,
            num_boost_round=max(counts),
        )
        if groups:
            c.REQUIRE(
                all(any(path <= group for group in groups) for path in _paths(model)),
                "TURF_INTERACTION_PATH_VIOLATION",
            )
        numbers = {
            "date_first": train.race_date.min(),
            "date_last": train.race_date.max(),
            "races": int(train.race_id.nunique()),
            "parameters": additions,
            "groups": [sorted(g) for g in groups],
        }
        records[name] = numbers
        values[name] = w._project(rows, spec, model, counts)
        if output:
            sub = w.ArtifactStore(output / name)
            sub.write_bytes("model.txt", model.model_to_string().encode())
            sub.write_json(
                "inputs.json", {**spec, "fit": numbers, "rounds": sorted(counts)}
            )
        print(year, name, max(counts), numbers["races"], flush=True)
    return values, records


def run(output):
    out = w.ArtifactStore(output.resolve())
    old_folder = out.root.parent / "stable-turf-prior-season-20261201-v1"
    expected = c._sealed(old_folder / "report.json", "report_sha")
    axes, spec, base_path, release, refs, snapshots, choices, evidence = (
        q._load_history()
    )
    now = datetime.now(UTC)
    selected = prior.serving.season_activation(q.ROOT, now=now)
    previous = prior.serving.distance_activation(q.ROOT, now=now)
    v6 = c._sealed(prior.serving.season_release_path(q.ROOT), "release_sha")
    c.REQUIRE(
        selected["release_sha"] == v6["release_sha"]
        and selected["distance_release_sha"]
        == v6["distance_release_sha"]
        == previous["release_sha"]
        and v6["base_release_sha"] == release["release_sha"]
        and prior.serving.release_for(
            q.ROOT, date.fromisoformat(selected["effective_date"]), now=now
        )
        == selected,
        "TURF_INTERACTION_V6_NOT_ACTIVE",
    )
    manifest = c._sealed(prior.audit.LONG / "report.json", "report_sha")
    early = prior.audit._probabilities(base_path, release, manifest, refs)[2023]
    current = next(t for t in choices["candidates"] if t["id"] == w.ANCHOR)
    for p in (
        Path(__file__),
        Path(prior.__file__),
        Path(w.__file__),
        old_folder / "report.json",
        prior.serving.season_release_path(q.ROOT),
        prior.serving.season_activation_path(q.ROOT),
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(p)] = common.file_sha(p)
    grid = _book()
    design = {
        name: _params(name, spec["numeric"] + spec["categorical"])[0]
        for name in CONFIGS
    }
    registry = common.seal(
        {
            "v6_release_sha": v6["release_sha"],
            "sources": refs,
            "trials": grid,
            "parameters": design,
            "schema": "Unchanged native feature set and model temperatures. Test categorical smoothing and restrict what can share a tree path with connections, pedigree, track, or JRDB reference and past odds columns. Current-race JRA odds excluded.",
            "selection": "Fixed with 2023 and 2024 only, minimizing worst relative loss by family and scope. All scored cohorts reused from prior studies.",
        },
        "registration_sha",
    )
    out.write_json("registration.json", registry)
    results, trials, training = {}, grid, {}
    years = axes.race_date.str[:4].astype(int)
    model_dir = out.root / "2026/models"
    for year in (2023, 2024, 2025, 2026):
        stamp = str(year)
        old = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(rows.race_date.min())
        reference = prior._anchor_for(
            year, old, rows, spec, early, snapshots, current, evidence
        )
        rows, reference = w._slice(rows, reference)
        available = axes.loc[years.between(2016, year - 1)].reset_index(drop=True)
        predictions, training[stamp] = _fit(
            available,
            rows,
            spec,
            snapshot,
            year,
            w._model_rounds(trials),
            model_dir if year == 2026 else None,
        )
        tables = w._evaluate(
            rows, reference, predictions, trials, "2024" if year < 2025 else stamp, out
        )
        file = f"{stamp}/results.json"
        c.REQUIRE(
            common.file_sha(old_folder / file) == expected["outputs"][file],
            "TURF_INTERACTION_PREVIOUS_REPORT_CHANGED",
        )
        old_board = common.read(old_folder / file)
        c.REQUIRE(
            tables["baseline"] == old_board["baseline"]
            and tables["races"] == old_board["races"],
            "TURF_INTERACTION_COHORT_CHANGED",
        )
        control = next(
            t["delta"]
            for t in old_board["trials"]
            if t["models"] == ["full_100"]
            and t["gate"] == "all_turf"
            and t["trees"] == 50
            and t["replace"] == 0.25
        )
        for candidate in tables["trials"]:
            candidate["delta_prior_season"] = {
                m: candidate["delta"][m] - control[m] for m in METRICS
            }
        results[stamp] = tables
        out.write_json(file, tables)
        print(stamp, tables["races"], len(trials), flush=True)
        if year == 2024:
            selection = prior._pick(results, grid)
            out.write_json("selection.json", selection)
            trials = selection["trials"]
    rows, reference, sources = q._morning(base_path, [current], evidence)
    rows, reference = w._slice(rows, reference)
    predictions = {}
    for name, counts in w._model_rounds(trials).items():
        path = model_dir / name
        predictions[name] = w._project(
            rows,
            common.read(path / "inputs.json"),
            lgb.Booster(model_file=str(path / "model.txt")),
            counts,
        )
    saved = w._evaluate(rows, reference, predictions, trials, "saved_morning", out)
    old = expected["saved_morning"]
    c.REQUIRE(
        saved["baseline"] == old["baseline"] and saved["races"] == old["races"],
        "TURF_INTERACTION_MORNING_CHANGED",
    )
    control = next(
        t["delta"]
        for t in old["trials"]
        if t["models"] == ["full_100"]
        and t["gate"] == "all_turf"
        and t["trees"] == 50
        and t["replace"] == 0.25
    )
    for candidate in saved["trials"]:
        candidate["delta_prior_season"] = {
            m: candidate["delta"][m] - control[m] for m in METRICS
        }
    results["saved_morning"] = saved
    out.write_json("saved_morning/results.json", saved)
    periods = ("2025", "2026", "saved_morning")
    passes = {
        f: {
            p: sorted(t["id"] for t in results[p]["trials"] if max(t[f].values()) < 0)
            for p in periods
        }
        for f in ("delta", "delta_prior_season")
    }
    return out.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registry["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "trials": len(grid),
                "finalists": len(trials),
                "distinct_development": {
                    p: len({r["prediction_sha"] for r in results[p]["trials"]})
                    for p in ("2023", "2024")
                },
                "training": training,
                "morning_sources": sources,
                "fresh_future_holdout": False,
                "evidence": {p: results[p] for p in periods},
                "passes": passes,
                "passes_all": {
                    k: sorted(set.intersection(*(set(ids) for ids in v.values())))
                    for k, v in passes.items()
                },
                "outputs": {
                    str(p.relative_to(out.root)): common.file_sha(p)
                    for p in out.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
