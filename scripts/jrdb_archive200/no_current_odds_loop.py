"""Run the existing adaptive proposals against the stable JRDB probability model."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179 import runner
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import jrdb_adaptive_experiment_loop as adaptive
from scripts.jrdb_morning184.common import file_sha, seal

from . import ability_ablation as ability
from . import morning_model as rank
from . import odds_ablation as odds

DEVELOPMENT = 2025
REPLAY = 2026
WIDTH = 3
ROUNDS = 2
SEED = rank.PARAMS["seed"]
KEYS = rank.KEYS
BASE = rank.NUMERIC + ability.GROUPS["H"] + ability.GROUPS["K"]
LABELS = rank.LABELS + ["place", "place_training_eligible"]
RECENCY = {
    "finish_trend": ("form_finish_frac_last", "form_finish_frac_mean3"),
    "margin_trend": ("form_time_gap_km_last", "form_time_gap_km_mean3"),
    "late_speed_trend": ("form_last3f_frac_last", "form_last3f_frac_mean3"),
}
PEERS = {
    "idm_vs_field": "idm",
    "late_speed_vs_field": "form_last3f_frac_last",
    "early_position_vs_field": "form_early_pos_frac_last",
    "finish_gain_vs_field": "form_finish_gain_frac_last",
}
PEOPLE = {
    f"{person}_{rate}_trend": (
        f"{person}_90d_{rate}_rate",
        f"{person}_365d_{rate}_rate",
    )
    for person in ("trainer", "jockey")
    for rate in ("win", "top3")
}
BLOCKS = {
    "pace": ("同レースの相手との走力・位置取りの差", tuple(PEERS)),
    "people": ("騎手・厩舎の好調度の変化", tuple(PEOPLE)),
    "recency": ("前走と過去3走の内容差", tuple(RECENCY)),
}


def _read_seal(path, key):
    doc = json.loads(path.read_bytes())
    rank.require(
        seal({k: v for k, v in doc.items() if k != key}, key) == doc,
        "EXPERIMENT_RECEIPT_CHANGED",
    )
    return doc


def _input(directory):
    path = directory / "inputs.json"
    source = odds._open_inputs(path)
    rank.require(
        source["odds_scope"] == "past and KYI reference only"
        and source["excluded_by_current_odds_or_post_time"] == 0,
        "CURRENT_PRICE_INPUT_OR_SELECTION_NOT_ALLOWED",
    )
    differences = RECENCY | PEOPLE
    columns = list(
        dict.fromkeys(
            KEYS
            + BASE
            + rank.CATEGORICAL
            + LABELS
            + list(PEERS.values())
            + list(itertools.chain.from_iterable(differences.values()))
        )
    )
    rows = rank._read(path, source["files"]["historical"], columns)
    for name, (current, earlier) in differences.items():
        rows[name] = rows[current] - rows[earlier]
    for name, field in PEERS.items():
        rows[name] = rows[field] - rows.groupby("race_id", sort=False)[field].transform(
            "median"
        )
    return rows, path


def _control(directory, rows, year):
    folder = directory / str(year) / "HK"
    manifest = folder / "manifest.json"
    receipt = _read_seal(manifest, "manifest_sha")
    rank.require(
        receipt["odds_rule"] == "past and KYI reference only"
        and receipt["numeric"] == BASE,
        "CONTROL_INPUTS_DIFFER",
    )
    held = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(drop=True)
    pred = rank._read(
        manifest,
        {"path": "historical.parquet", "sha256": receipt["predictions"]["historical"]},
        KEYS + rank.PREDICTIONS,
    )
    rank.require(held[KEYS].equals(pred[KEYS]), "CONTROL_WHOLE_FIELD_DIFFERS")
    return pred, manifest


def _register(store, inputs, baseline_manifests):
    bound_paths = [
        inputs,
        *baseline_manifests,
        Path(__file__),
        Path(adaptive.__file__),
        Path(runner.__file__),
        Path(rank.__file__),
        Path(odds.__file__),
    ]
    data = {
        "sources": {str(path.resolve()): file_sha(path) for path in bound_paths},
        "baseline": {"numeric": BASE, "categorical": rank.CATEGORICAL},
        "blocks": {
            key: {"label": text, "columns": list(cols)}
            for key, (text, cols) in BLOCKS.items()
        },
        "deployment_scope": {
            "all": "価格の有無にかかわらず全頭",
            "middle": "この精度試験では使用不可",
        },
        "params": rank.PARAMS,
        "trees": ability.ROUNDS,
        "width": WIDTH,
        "rounds": ROUNDS,
        "recent_window": 6,
        "development_year": DEVELOPMENT,
        "replay_year": REPLAY,
        "odds": "past settled-race summaries and fixed JRDB KYI reference only",
        "selection": "winner NLL in 2025; one retrospective confirmation in 2026",
        "budget": {
            "max_fits": WIDTH * ROUNDS + 1,
            "max_attempts": WIDTH * ROUNDS + 3,
            "max_worker_seconds": 1800,
            "max_rss_bytes": 8 * 1024**3,
        },
    }
    frozen = seal(data, "registration_sha")
    store.write_json("registration.json", frozen)
    return frozen


def proposals(reg, observed):
    # Reuse the existing proposal engine without carrying over the morning-popularity scope.
    broad = adaptive.proposals({**reg, "width": len(observed) * 5 + WIDTH}, observed)
    return [trial for trial in broad if trial["config"]["scope"] == "all"][:WIDTH]


def _train_trial(rows, trial, reg, year, destination):
    config = trial["config"]
    rank.require(config["scope"] == "all", "MORNING_POPULARITY_SCOPING_DISABLED")
    candidates = adaptive.columns(config, reg)
    allowed = set(itertools.chain.from_iterable(x[1] for x in BLOCKS.values()))
    rank.require(set(candidates) <= allowed, "CANDIDATE_FEATURE_OUTSIDE_ALLOWLIST")
    numeric = BASE + candidates
    last = year - 2
    first = (
        max(odds.TRAIN_START, last - config["window"] + 1)
        if config["window"]
        else odds.TRAIN_START
    )
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(first, last)].reset_index(drop=True)
    tune = rows.loc[years.eq(year - 1)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    maps, observed = category_maps(train, rank.CATEGORICAL)
    model_spec = {
        "numeric": numeric,
        "categorical": rank.CATEGORICAL,
        "cat_maps": maps,
        "observed_categories": observed,
    }
    y, objective = rank.top_three_objective(train)
    dataset = lgb.Dataset(
        design_matrix(train, model_spec),
        label=y,
        feature_name=numeric + rank.CATEGORICAL,
        categorical_feature=rank.CATEGORICAL,
    )
    model = lgb.train(
        {**reg["params"], "objective": objective}, dataset, num_boost_round=reg["trees"]
    )
    val_score = model.predict(
        design_matrix(tune, model_spec), raw_score=True, num_threads=1
    )
    temp, _ = rank._calibrate(val_score, tune)
    store = ArtifactStore(destination)
    file = store.write_bytes("model.txt", model.model_to_string().encode())
    x = design_matrix(test, model_spec)
    actual = model.predict(x, raw_score=True, num_threads=1)
    rank.require(
        np.array_equal(
            actual,
            lgb.Booster(model_file=str(file)).predict(x, raw_score=True, num_threads=1),
        ),
        "MODEL_REPLAY_DIFFERS",
    )
    values = odds.marginals(actual / temp, odds.sizes_from_ids(test.race_id.to_numpy()))
    pred = pd.concat(
        [test[KEYS], pd.DataFrame(values, columns=rank.PREDICTIONS)], axis=1
    )
    path = store.write_parquet("predictions.parquet", pred)
    return {
        "predictions_sha256": file_sha(path),
        "model_sha256": file_sha(file),
        "training_first_year": first,
        "calibration_year": year - 1,
        "temperature": temp,
        "input_manifest": model_spec,
    }


def _scores(rows, baseline, candidate):
    rank.require(
        rows[KEYS].equals(candidate[KEYS]) and baseline[KEYS].equals(candidate[KEYS]),
        "EXPERIMENT_EVALUATION_FIELD_DIFFERS",
    )
    a = rank.evaluate(rows, baseline, observed=False)
    b = rank.evaluate(rows, candidate, observed=False)
    winning = rows.win.to_numpy(bool)
    delta = np.log(
        baseline.loc[winning, "p_win"].to_numpy()
        / candidate.loc[winning, "p_win"].to_numpy()
    )
    days = pd.DataFrame(
        {"day": rows.loc[winning, "race_date"].to_numpy(), "delta": delta}
    )
    by_day = days.groupby("day").delta.agg(["sum", "count"])
    indices = np.random.default_rng(SEED).integers(
        len(by_day), size=(10000, len(by_day))
    )
    interval = np.quantile(
        by_day["sum"].to_numpy()[indices].sum(axis=1)
        / by_day["count"].to_numpy()[indices].sum(axis=1),
        [0.025, 0.975],
    ).tolist()
    return {
        "current": a,
        "candidate": b,
        "winner_nll_change": b["winner_nll"] - a["winner_nll"],
        "winner_nll_day_interval_95": interval,
        "place_brier_change": b["place"]["brier"] - a["place"]["brier"],
    }


def _batch(output, rows, reg, baseline, batch, year, label, budget):
    tasks = {
        runner.Job(f"{label}-{trial['id']}", year=year, seed=1): trial
        for trial in batch
    }

    def worker(job, destination):
        return _train_trial(rows, tasks[job], reg, job.year, destination)

    location = output / "jobs"
    result = runner.run_jobs(
        tasks,
        trainer=worker,
        output=location,
        identity=reg["registration_sha"],
        budget=budget,
    )
    rank.require(
        result["status"] == "COMPLETE", result.get("reason", "EXPERIMENT_FIT_FAILED")
    )
    test = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(drop=True)
    indexed = {item["job"]["recipe"]: item for item in result["outputs"]}
    output_rows = []
    for job, trial in tasks.items():
        verified = indexed[job.recipe]
        rank.require(
            verified["job"]["year"] == job.year and verified["job"]["seed"] == job.seed,
            "RUNNER_JOB_IDENTITY_CHANGED",
        )
        fit_path = location / verified["output"]
        manifest = fit_path.with_name("result.json")
        receipt = json.loads(manifest.read_bytes())
        rank.require(
            verified["result_sha"] == runner.identity_sha(receipt),
            "RUNNER_RESULT_CHANGED",
        )
        pred = rank._read(
            manifest,
            {
                "path": f"{fit_path.name}/predictions.parquet",
                "sha256": receipt["predictions_sha256"],
            },
            KEYS + rank.PREDICTIONS,
        )
        scores = _scores(test, baseline, pred)
        metric = scores["winner_nll_change"]
        output_rows.append(
            {
                **trial,
                "phase": label,
                "year": year,
                "delta_nll": metric,
                "better_years": int(metric < 0),
                "metrics": scores,
            }
        )
        print(label, trial["title"], round(metric, 6), flush=True)
    return output_rows


def run(ability_root, output):
    store = ArtifactStore(output)
    rows, input_path = _input(ability_root)
    baselines = {
        year: _control(ability_root, rows, year) for year in (DEVELOPMENT, REPLAY)
    }
    reg = _register(store, input_path, [p for _, p in baselines.values()])
    completed = store.path("report.json")
    if completed.is_file():
        saved = _read_seal(completed, "report_sha")
        rank.require(
            saved["registration_sha"] == reg["registration_sha"], "REPORT_SCOPE_DIFFERS"
        )
        return completed
    budget = runner.ResourceBudget(**reg["budget"])
    tested = []
    for number in range(1, ROUNDS + 1):
        batch = proposals(reg, tested)
        if not batch:
            break
        store.write_json(
            f"round-{number}-proposals.json",
            seal(
                {
                    "candidates": batch,
                    "screen_feedback_sha": runner.identity_sha(tested),
                },
                "proposal_sha",
            ),
        )
        results = _batch(
            output,
            rows,
            reg,
            baselines[DEVELOPMENT][0],
            batch,
            DEVELOPMENT,
            "screen",
            budget,
        )
        store.write_json(
            f"round-{number}-screen.json", seal({"results": results}, "screen_sha")
        )
        tested.extend(results)
    selected = min(tested, key=lambda t: (t["delta_nll"], t["id"]))
    store.write_json(
        "selected.json",
        seal(
            {
                "trial_id": selected["id"],
                "registration_sha": reg["registration_sha"],
                "development_year": DEVELOPMENT,
            },
            "selection_sha",
        ),
    )
    confirmed = _batch(
        output, rows, reg, baselines[REPLAY][0], [selected], REPLAY, "replay", budget
    )[0]
    return store.write_json(
        "report.json",
        seal(
            {
                "developed": tested,
                "frozen_replay": confirmed,
                "completed_fits": len(tested) + 1,
                "registration_sha": reg["registration_sha"],
                "prospective_validation": False,
                "current_market_features_used": False,
                "automatic_adoption": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ability-study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.ability_study.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
