"""Build candidate model artifacts for the current production training half."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.source_exclusive180 import rolling_history

from . import stable_flat_walkforward_retrain as flat
from . import stable_hurdle_training_window_study as hurdle

c = flat.c
ROOT = c.ROOT
CONFIG = ROOT / "config/stable-training.json"
OUTPUT = ROOT / "artifacts/source-exclusive180/stable-forecast/training"
FAMILIES = ("flat", "obstacle")
FLAT_RECIPE = {
    "id": "small-leaves-v1",
    "tree_overrides": {
        "trees": 82,
        "num_leaves": 15,
        "learning_rate": 0.06,
        "min_data_in_leaf": 180,
    },
}


def policy():
    result = c.read(CONFIG)
    c.require(
        result
        == {
            "schema": "stable-production-training-v1",
            "timezone": "Asia/Tokyo",
            "update_months": [1, 7],
            "calibration_months": 12,
            "outcome_lag_days": 8,
            "flat_recipe": FLAT_RECIPE,
            "history_from": {"flat": flat.MIN_DAY, "obstacle": "2007-01-01"},
            "surfaces": {"turf": "flat", "dirt": "flat", "obstacle": "obstacle"},
        },
        "STABLE_TRAINING_POLICY",
    )
    return result


def period(day, config):
    months = config["update_months"]
    anchor = date(day.year, max(month for month in months if month <= day.month), 1)
    stop = (
        date(day.year, months[1], 1)
        if anchor.month == months[0]
        else date(day.year + 1, months[0], 1)
    )
    return {
        "anchor": anchor.isoformat(),
        "next_anchor": stop.isoformat(),
        "calibration_from": anchor.replace(
            year=anchor.year - config["calibration_months"] // 12
        ).isoformat(),
        "results_through": (
            anchor - timedelta(days=config["outcome_lag_days"])
        ).isoformat(),
    }


def _contracts(pins, *, flat_recipe=None):
    sealed = flat.production._doc(
        flat.FOUNDATION / "manifest.json", "release_sha", pins
    )
    path = flat.FOUNDATION / "model-inputs.json"
    spec = c.read(flat._checked_file(path, sealed["files"][path.name], pins))
    obstacle = hurdle.baseline.serving.obstacle_release_path(ROOT)
    source = flat.production._doc(obstacle, "release_sha", pins)
    proof = flat.production._doc(
        hurdle.finalist.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        spec["categorical"] == flat.refinement.CATEGORIES
        and source["recipe"] == proof["tree_recipe"]
        and source["same_day_win_or_place_odds"] is False
        and proof["same_day_odds_in_predictors"] is False,
        "STABLE_TRAINING_RECIPE_BINDING",
    )
    return {
        "flat": {
            "numeric": [*spec["numeric"], *flat.CLOCK],
            "categorical": spec["categorical"],
            "recipe": {
                **flat.refinement.PROFILES["deep"],
                **(flat_recipe or {}).get("tree_overrides", {}),
            },
        },
        "obstacle": {
            "numeric": [
                *hurdle.native.FEATURES,
                *hurdle.finalist.ARMS[hurdle.FINALIST],
            ],
            "categorical": [],
            "recipe": source["recipe"],
        },
    }


def _flat_adoption(config, pins):
    parent = flat.production.ROOT / "stable-flat-base-improvement-20261203-v1"
    extra = flat.production.ROOT / "stable-flat-base-2023-20261203-v1"
    read = flat.production._doc
    design = read(parent / "registration.json", "registration_sha", pins)
    main = read(parent / "report.json", "report_sha", pins)
    early = read(extra / "report.json", "report_sha", pins)
    key = "small_leaves"
    control = "vs_halfyear_foundation"
    c.require(
        main["registration_sha"] == design["registration_sha"]
        and early["parents"] == main["report_sha"]
        and design["recipes"][key]
        == {"tree_overrides": config["flat_recipe"]["tree_overrides"]}
        and design["target_day_jra_win_place_odds_used"] is False
        and main["production_training_control_reproduced"] is True
        and main["same_day_odds_mutation_invariance"] is True
        and all(
            early["score"][side][key][control]["2023"]["all_three_improved"]
            and all(
                main["development"][side][key][control][year]["all_three_improved"]
                for year in ("2024", "2025")
            )
            and all(
                main["confirmation"][side][key][control][period]["all_three_improved"]
                for period in ("2026", "morning")
            )
            for side in ("turf", "dirt")
        ),
        "STABLE_TRAINING_FLAT_ADOPTION_EVIDENCE",
    )
    reference = main["fits"]["2026-07-01"][key]["files"]
    for relative, checksum in reference.items():
        flat._checked_file(parent / relative, checksum, pins)
    return {
        "research_report_sha": main["report_sha"],
        "earlier_2023_report_sha": early["report_sha"],
        "verified_reference_anchor": "2026-07-01",
        "reference_model_files": {
            Path(path).name: sha for path, sha in reference.items()
        },
    }


def _bootstrap(contracts, pins):
    """Rebuild the most recent previously certified JRDB projections."""
    flat_rows, morning, forms, archive, morning_manifest, numeric, categories, _ = (
        flat._inputs(pins)
    )
    c.require(
        [*numeric, *flat.CLOCK] == contracts["flat"]["numeric"]
        and categories == contracts["flat"]["categorical"],
        "STABLE_TRAINING_FLAT_SCHEMA",
    )
    flat_rows = flat_rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(flat_rows, forms).T, strict=True))
    )
    _, controls = flat.production.load(pins)
    flat_morning, _ = flat._clock_morning(
        morning, controls, forms, archive, morning_manifest
    )
    obstacle, obstacle_morning, old, recipe, _, receipts = hurdle.base._load_data(pins)
    c.require(
        recipe == contracts["obstacle"]["recipe"], "STABLE_TRAINING_OBSTACLE_RECIPE"
    )
    obstacle, obstacle_morning = hurdle.finalist._production_inputs(
        obstacle, obstacle_morning, pins, receipts
    )
    return {"flat": flat_rows, "obstacle": obstacle}, (
        flat_morning,
        controls,
        obstacle_morning,
        old,
    )


def _load_input_packet(path, contracts, pins, rules):
    packet = flat.production._doc(path, "projection_sha", pins)
    c.require(
        packet["schema"] == "stable-production-training-inputs-v1"
        and packet["source"] == "JRDB"
        and packet["same_day_jra_odds_in_predictors"] is False
        and set(packet["families"]) == set(FAMILIES)
        and bool(packet["upstream"]),
        "STABLE_TRAINING_INPUT_CONTRACT",
    )
    for file in packet["upstream"]:
        flat._checked_file(path.parent / file["path"], file["sha256"], pins)
    calendar_record = packet["official_calendar"]
    calendar_path = path.parent / calendar_record["path"]
    calendar = rolling_history.load_calendar(
        calendar_path, expected_sha=calendar_record["sha256"]
    )
    pins[str(calendar_path)] = calendar_record["sha256"]
    cutoff = rules["results_through"]
    start = (date.fromisoformat(cutoff) - timedelta(days=21)).isoformat()
    c.require(
        calendar["coverage_from"] <= start <= cutoff <= calendar["coverage_through"],
        "STABLE_TRAINING_CALENDAR_COVERAGE",
    )
    expected = {
        stamp for stamp in calendar["venues_by_day"] if start <= stamp <= cutoff
    }
    rows, through = {}, {}
    for family, item in packet["families"].items():
        c.require(
            all(
                item["contract"].get(k) == contracts[family][k]
                for k in ("numeric", "categorical")
            ),
            "STABLE_TRAINING_INPUT_FEATURES",
        )
        file = flat._checked_file(path.parent / item["path"], item["sha256"], pins)
        rows[family] = flat._order(pd.read_parquet(file))
        through[family] = date.fromisoformat(item["covered_through"]).isoformat()
        c.require(
            rows[family].race_date.max() <= through[family],
            "STABLE_TRAINING_COVERAGE_ORDER",
        )
    c.require(
        bool(expected)
        and expected <= set(rows["flat"].race_date)
        and bool(expected.intersection(rows["obstacle"].race_date)),
        "STABLE_TRAINING_LATEST_RACES_MISSING",
    )
    return rows, through


def _split(rows, family, rules, config, through):
    day = rows.race_date
    c.require(
        through >= rules["results_through"] and not rows.duplicated(flat.KEYS).any(),
        f"STABLE_TRAINING_INCOMPLETE_JRDB: {family}, through {through}, need {rules['results_through']}",
    )
    train = rows.loc[
        day.ge(config["history_from"][family]) & day.lt(rules["calibration_from"])
    ]
    tune = rows.loc[day.between(rules["calibration_from"], rules["results_through"])]
    c.require(
        not train.empty
        and not tune.empty
        and train.race_date.min()[:4] == config["history_from"][family][:4]
        and train.race_date.max()
        < tune.race_date.min()
        <= tune.race_date.max()
        <= rules["results_through"]
        < rules["anchor"],
        "STABLE_TRAINING_TIME_BOUNDARY",
    )
    return train, tune


def _fit_flat(train, tune, contract, anchor, *, objective=None):
    numeric, categorical = contract["numeric"], contract["categorical"]
    maps, observed = category_maps(train, categorical)
    spec = {
        "numeric": numeric,
        "categorical": categorical,
        "cat_maps": maps,
        "observed_categories": observed,
        "reference_offset": 0.65,
    }
    recipe, ranker = contract["recipe"], flat.refinement
    if objective is None:
        objective = ranker._weighted_objective(
            train, "reference_residual", None, anchor.year
        )
    ranks, loss = objective
    sample = lgb.Dataset(
        np.asfortranarray(design_matrix(train, spec)),
        label=ranks,
        init_score=ranker._offset(train),
        feature_name=numeric + categorical,
        categorical_feature=categorical,
    )
    model = lgb.train(
        {
            **ranker.rank.PARAMS,
            "objective": loss,
            **{
                name: recipe[name]
                for name in (
                    "num_leaves",
                    "learning_rate",
                    "min_data_in_leaf",
                    "lambda_l2",
                )
            },
        },
        sample,
        num_boost_round=recipe["trees"],
    )
    score = model.predict(design_matrix(tune, spec), raw_score=True, num_threads=1)
    spec["temperatures"] = ranker._temperatures(
        score + ranker._offset(tune), tune, "stage"
    )
    return model, spec


def _replay(models, evidence, rules):
    flat_morning, flat_controls, obstacle_rows, obstacle_control = evidence
    report = {}

    def during(frame):
        return frame.race_date.ge(rules["anchor"]) & frame.race_date.lt(
            rules["next_anchor"]
        )

    rows = flat_morning.loc[during(flat_morning)]
    model, spec = models["flat"]
    if not rows.empty:
        values = flat._predict(model, rows, spec)
        np.testing.assert_array_equal(
            values[flat.HEADS],
            flat._predict(
                model, rows.assign(**hurdle.baseline.deployed.PRICE_MUTATION), spec
            )[flat.HEADS],
        )
        for side, (_, morning) in flat_controls.items():
            morning = morning.loc[during(morning)]
            if morning.empty:
                continue
            panel = flat.p.Panel(morning)
            paired = flat._join(panel.rows[flat.KEYS], values, flat.HEADS)
            numbers = paired[flat.HEADS].to_numpy(float)
            panel.check(numbers)
            report[side] = flat.comparison._summary(
                {
                    "morning": (
                        panel.base,
                        flat.comparison._vector_scores(panel, numbers),
                        panel.days,
                    )
                },
                ["morning"],
            )
    model, spec = models["obstacle"]
    rows = obstacle_rows.loc[during(obstacle_rows)]
    if not rows.empty:
        obs = obstacle_control.loc[
            obstacle_control.cohort.eq("morning") & during(obstacle_control)
        ]
        hurdle.baseline._align(rows, obs, [*hurdle.KEYS, *hurdle.LABELS])
        values = hurdle.training._probabilities(model, rows, spec)
        np.testing.assert_array_equal(
            values,
            hurdle.training._probabilities(
                model, rows.assign(**hurdle.baseline.deployed.PRICE_MUTATION), spec
            ),
        )
        report["obstacle"] = hurdle._score(
            rows,
            {
                "production_v7": obs[list(hurdle.HEADS)].to_numpy(float),
                "candidate": values,
            },
            [],
        )
    return report


@threadpool_limits.wrap(limits=1)
def train(day, output, packet=None):
    config = policy()
    rules = period(day, config)
    anchor = date.fromisoformat(rules["anchor"])
    c.require(
        anchor <= datetime.now(ZoneInfo(config["timezone"])).date(),
        "STABLE_TRAINING_FUTURE_PERIOD",
    )
    sources = (
        flat,
        flat.refinement,
        flat.refinement.rank,
        flat.clock,
        hurdle,
        hurdle.training,
        hurdle.finalist,
        hurdle.base,
        rolling_history,
    )
    pins = {
        str(path): c.file_sha(path)
        for path in (
            CONFIG,
            Path(__file__).resolve(),
            *(Path(module.__file__) for module in sources),
        )
    }
    adoption = _flat_adoption(config, pins)
    contracts = _contracts(pins, flat_recipe=config["flat_recipe"])
    evidence = None
    if packet is None:
        rows, evidence = _bootstrap(contracts, pins)
        through = {family: tape.race_date.max() for family, tape in rows.items()}
    else:
        rows, through = _load_input_packet(packet, contracts, pins, rules)
    partitions = {f: _split(rows[f], f, rules, config, through[f]) for f in FAMILIES}
    store = ArtifactStore(output.resolve())
    registered = c.seal(
        {
            "policy": config,
            "period": rules,
            "covered_through": through,
            "inputs": pins,
            "contracts": contracts,
            "flat_recipe_adoption": adoption,
            "same_day_jra_odds_in_predictors": False,
            "status": "candidate_training",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    models, summaries = {}, {}
    for family, (learn, tune) in partitions.items():
        contract = contracts[family]
        if family == "flat":
            model, spec = _fit_flat(learn, tune, contract, anchor)
        else:
            model, spec = hurdle.training._model(
                learn, tune, contract["recipe"], contract["numeric"]
            )
        expected = contract["numeric"] + contract["categorical"]
        c.require(
            model.current_iteration() == contract["recipe"]["trees"]
            and model.feature_name() == expected,
            "STABLE_TRAINING_TREE_CONTRACT",
        )
        model_path = store.write_bytes(
            f"{family}/model.txt", model.model_to_string().encode()
        )
        spec_path = store.write_json(f"{family}/model-inputs.json", spec)
        files = {path.name: c.file_sha(path) for path in (model_path, spec_path)}
        if (
            family == "flat"
            and packet is None
            and rules["anchor"] == adoption["verified_reference_anchor"]
        ):
            c.require(
                files == adoption["reference_model_files"],
                "STABLE_TRAINING_ADOPTED_MODEL_PARITY",
            )
        models[family] = (
            lgb.Booster(model_file=str(model_path), params={"num_threads": 1}),
            spec,
        )
        summaries[family] = {
            "trained_from": learn.race_date.min(),
            "trained_through": learn.race_date.max(),
            "calibrated_from": tune.race_date.min(),
            "calibrated_through": tune.race_date.max(),
            "training_races": learn.race_id.nunique(),
            "calibration_races": tune.race_id.nunique(),
            "files": {
                str(path.relative_to(store.root)): files[path.name]
                for path in (model_path, spec_path)
            },
        }
    replay = _replay(models, evidence, rules) if evidence is not None else {}
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "status": "candidate_trained",
                "surfaces": config["surfaces"],
                "flat_training_recipe": config["flat_recipe"]["id"],
                "models": summaries,
                "saved_morning": replay,
                "publishing": "requires separate serving integration and release verification",
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    config = policy()
    default = datetime.now(ZoneInfo(config["timezone"])).date()
    parser.add_argument("--date", type=date.fromisoformat, default=default)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rules = period(args.date, config)
    output = args.output or OUTPUT / rules["anchor"] / config["flat_recipe"]["id"]
    if args.command == "plan":
        import json

        print(
            json.dumps(
                {
                    **rules,
                    "surfaces": config["surfaces"],
                    "flat_recipe": config["flat_recipe"]["id"],
                    "output": str(output),
                },
                ensure_ascii=False,
            )
        )
        return
    print(
        train(args.date, output, args.inputs),
        flush=True,
    )


if __name__ == "__main__":
    main()
