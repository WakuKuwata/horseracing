"""Run a second 300-fit search against the adopted JRDB stable model."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import platform
import resource

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from horseracing_training.jrdb_feature_cycle179 import runner
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import morning_model as rank, no_current_odds_loop as loop, no_current_odds_search as prev
from . import odds_ablation as odds, refine_stable_features as context

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "artifacts/jrdb-morning-dataset/no-current-odds-search300-20261130-v1"
RELEASE = ROOT / "artifacts/source-exclusive180/stable-forecast/release"
DEVELOPMENT = 2025
REPLAYS = (2024, 2026)
START = 2016
METRIC_TOLERANCE = {"winner_nll": 0.001, "top2_brier": 0.00010, "place_brier": 0.00010}
CATEGORIES = rank.CATEGORICAL
FEATURE_SETS = {
    "incumbent_features": (),
    **{name: (name,) for name in context.BLOCKS},
    "pace_and_workout": ("pace_context", "workout_context", "relative"),
    "ability_context": ("history_consistency", "history_trend", "course_fit", "relative"),
    "reference_only_context": ("reference_context", "history_consistency", "course_fit"),
}
OBJECTIVES = {
    "equal_steps": (1, 1, 1),
    "winner_first": (3, 1, 1),
    "place_first": (1, 1.7, 2.8),
    "field_depth": (1, 1.4, 1.1),
    "reference_residual": (1, 1, 1),
}
PROFILES = {
    "small": {"trees": 37, "num_leaves": 11, "learning_rate": .10, "min_data_in_leaf": 240,
              "lambda_l2": 14, "window": None, "half_life_years": None, "calibration": "shared"},
    "deep": {"trees": 55, "num_leaves": 25, "learning_rate": .08, "min_data_in_leaf": 125,
             "lambda_l2": 10, "window": None, "half_life_years": None, "calibration": "stage"},
    "recent": {"trees": 44, "num_leaves": 17, "learning_rate": .095, "min_data_in_leaf": 180,
               "lambda_l2": 10, "window": 6, "half_life_years": None, "calibration": "stage"},
    "year_decay": {"trees": 45, "num_leaves": 17, "learning_rate": .095, "min_data_in_leaf": 180,
                   "lambda_l2": 10, "window": None, "half_life_years": 4, "calibration": "shared"},
}
CONTROL_PROFILE = {**prev.PROFILES["compact"], "window": None, "half_life_years": None,
                   "calibration": "shared"}
_STATE = {}


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _inputs(store):
    previous = _sealed(PRIOR / "registration.json", "registration_sha")
    previous_report = _sealed(PRIOR / "report.json", "report_sha")
    release = _sealed(RELEASE / "manifest.json", "release_sha")
    adopted = previous_report["best_by_target"]["place_brier"]
    rank.require(adopted["development"]["id"] == adopted["replay"]["id"] == release["recipe"]
                 and previous_report["report_sha"] == release["search_report_sha"]
                 and previous_report["registration_sha"] == previous["registration_sha"],
                 "REFINEMENT_INCUMBENT_DIFFERS")
    prior_features = PRIOR / "features.parquet"
    rank.require(common.file_sha(prior_features) == previous["sources"][str(prior_features)]
                 and previous["current_market_columns"] == previous["current_market_filters"] == [],
                 "REFINEMENT_ORIGINAL_INPUT_CHANGED")
    form = rank._read(RELEASE / "manifest.json", {"path": "form.parquet",
                     "sha256": release["files"]["form.parquet"]}, None)
    spec_path = RELEASE / "model-inputs.json"
    rank.require(common.file_sha(spec_path) == release["files"][spec_path.name],
                 "REFINEMENT_INCUMBENT_SPEC_CHANGED")
    numeric = common.read(spec_path)["numeric"]
    derived = list(itertools.chain.from_iterable(context.BLOCKS.values()))
    market_past = prev.MARKET["H"]
    rank.require(set(numeric) <= set(prev.UNIVERSE)
                 and set(CATEGORIES).isdisjoint(numeric + derived),
                 "REFINEMENT_INPUT_OUTSIDE_ALLOWLIST")
    variants = {
        name: [col for col in numeric if not (name == "reference_only_context" and col in market_past)]
              + [col for group in groups for col in context.BLOCKS[group]]
        for name, groups in FEATURE_SETS.items()
    }
    rank.require(len({tuple(sorted(cols)) for cols in variants.values()}) == len(variants) == 15,
                 "REFINEMENT_FEATURES_DUPLICATE")
    wanted = dict.fromkeys(loop.KEYS + loop.LABELS + prev.UNIVERSE + CATEGORIES)
    initial = pd.read_parquet(prior_features, columns=list(wanted))
    rows = context.prepare(initial, form)
    rank.require(rows[loop.KEYS].equals(initial[loop.KEYS]), "REFINEMENT_FIELD_CHANGED")
    data = store.write_parquet("features.parquet", rows[loop.KEYS + loop.LABELS + numeric + derived + CATEGORIES])
    references = [PRIOR / "registration.json", PRIOR / "report.json", prior_features,
                  RELEASE / "manifest.json", RELEASE / "form.parquet", spec_path]
    return data, adopted, variants, references


def _recipes(variants):
    trials = []
    for features, objective, profile in itertools.product(variants, OBJECTIVES, PROFILES):
        recipe = {"features": features, "objective": objective, "profile": profile}
        fingerprint = identity_sha({"columns": variants[features], "categories": CATEGORIES,
                                    "params": PROFILES[profile], "loss": objective,
                                    "stages": OBJECTIVES[objective]})
        trials.append({"id": fingerprint, "config": recipe})
    rank.require(len(trials) == len({t["id"] for t in trials}) == 300,
                 "REFINEMENT_RECIPE_COUNT_INVALID")
    return trials


def _init(path, sha, reg):
    rank.require(common.file_sha(path) == sha, "REFINEMENT_FEATURE_BYTES_CHANGED")
    rows = pd.read_parquet(path)
    _STATE.update(reg=reg, rows=rows, years=rows.race_date.str[:4].astype(int), cache={})


def _prepared(window, year):
    key = window, year
    cache = _STATE["cache"]
    if key not in cache:
        years = _STATE["years"]
        last = year - 2
        first = max(START, last - window + 1) if window is not None else START
        rows = _STATE["rows"]
        frames = [rows.loc[mask].reset_index(drop=True)
                  for mask in (years.between(first, last), years.eq(year - 1), years.eq(year))]
        train, tune, test = frames
        vocabulary, categories = category_maps(train, CATEGORIES)
        spec = {"numeric": _STATE["reg"]["universe"], "categorical": CATEGORIES,
                "cat_maps": vocabulary, "observed_categories": categories}
        matrices = [np.asfortranarray(design_matrix(frame, spec)) for frame in frames]
        cache[key] = matrices, train, tune, test, prev._fast_layout(test), spec
    return cache[key]


def _weighted_objective(train, kind, half_life, year):
    ranks, counts, starts, stages = rank._stage_layout(train)
    weights = np.array(OBJECTIVES[kind], dtype=float)
    weights /= weights.sum()
    weights = np.broadcast_to(weights[:, None], (3, len(train)))
    if kind == "field_depth":
        weights = weights.copy()
        weights[2, np.repeat(counts <= 7, counts)] *= 0.4
        weights /= weights.sum(axis=0)
    if half_life is not None:
        year_age = year - 2 - train.race_date.str[:4].astype(int).to_numpy()
        weights = weights * np.exp2(-year_age / half_life)
    def objective(scores, dataset):
        rank.require(np.array_equal(dataset.get_label(), ranks), "REFINE_PL_LABEL_ORDER_CHANGED")
        grad, hess = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, winner), weight in zip(stages, weights, strict=True):
            probabilities = rank._stage_prob(scores, risk, counts, starts)
            grad += weight * (probabilities - winner)
            hess += weight * probabilities * (1 - probabilities)
        return grad, np.maximum(hess, rank.race.PROFILE["hessian_floor"])
    return ranks, objective


def _offset(rows):
    ref = rows.ref_win.astype(float)
    center = ref.groupby(rows.race_id).transform("mean")
    return .65 * (ref - center).fillna(0).to_numpy()


def _temperatures(scores, tune, mode):
    if mode == "shared":
        temp, _ = rank._calibrate(scores, tune)
        return [temp] * 3
    _, counts, starts, stages = rank._stage_layout(tune)
    temperatures = []
    for risk, winner in stages:
        def loss(log_temp):
            p = rank._stage_prob(scores / np.exp(log_temp), risk, counts, starts)
            return -np.log(np.maximum(p[winner], 1e-15)).mean()
        fit = minimize_scalar(loss, bounds=(-.7, .7), method="bounded")
        rank.require(fit.success and np.isfinite(fit.fun), "REFINE_PL_CALIBRATION_INVALID")
        temperatures.append(float(np.exp(fit.x)))
    return temperatures


def _marginals(scores, sizes, temps):
    if temps[0] == temps[1] == temps[2]:
        return odds.marginals(scores / temps[0], sizes)
    w = np.stack([rank.race.probabilities(scores / temp, sizes) for temp in temps])
    output = np.empty((len(scores), 3))
    starts = np.r_[0, sizes.cumsum()[:-1]]
    for size in np.unique(sizes):
        index = starts[sizes == size, None] + np.arange(size)
        first, second, third = w[:, index]
        diagonal = np.eye(size, dtype=bool)
        pair = first[:, :, None] * second[:, None, :] / np.maximum(1 - second[:, :, None], 1e-15)
        pair[:, diagonal] = 0
        top2 = first + pair.sum(axis=1)
        pair /= np.maximum(1 - third[:, :, None] - third[:, None, :], 1e-15)
        top3 = top2 + third * (pair.sum(axis=(1, 2))[:, None] - pair.sum(axis=1) - pair.sum(axis=2))
        output[index] = np.stack([first, top2, top3], axis=-1)
    rank.require(np.isfinite(output).all() and (np.diff(output, axis=1) >= -1e-10).all()
                 and np.allclose(np.add.reduceat(output, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0),
                 "REFINE_STAGE_MASS_INVALID")
    return output.clip(0, 1)


def _fit(trial, year, path):
    config = trial["config"]
    reg = _STATE["reg"]
    control = config["profile"] == "adopted"
    profile = CONTROL_PROFILE if control else PROFILES[config["profile"]]
    numeric = reg["variants"][config["features"]]
    matrices, train, tune, test, labels, spec = _prepared(profile["window"], year)
    positions = [(reg["universe"] + CATEGORIES).index(f) for f in numeric + CATEGORIES]
    train_x, tune_x, test_x = [matrix[:, positions] for matrix in matrices]
    if control:
        ranks, objective = rank.top_three_objective(train)
    else:
        ranks, objective = _weighted_objective(train, config["objective"], profile["half_life_years"], year)
    residual = config["objective"] == "reference_residual"
    train_offset = _offset(train) if residual else None
    dataset = lgb.Dataset(train_x, label=ranks, init_score=train_offset,
                          feature_name=numeric + CATEGORIES, categorical_feature=CATEGORIES)
    booster = lgb.train(
        {**rank.PARAMS, "objective": objective,
         **{k: profile[k] for k in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")}},
        dataset, num_boost_round=profile["trees"],
    )
    offset = _offset(tune) if residual else 0
    temps = _temperatures(booster.predict(tune_x, raw_score=True, num_threads=1) + offset,
                          tune, profile["calibration"])
    raw = booster.predict(test_x, raw_score=True, num_threads=1)
    scores = raw + (_offset(test) if residual else 0)
    values = _marginals(scores, labels[0], temps)
    store = ArtifactStore(path)
    model = booster.model_to_string()
    store.write_bytes("model.txt", model.encode())
    if year != DEVELOPMENT:
        restored = lgb.Booster(model_str=model)
        rank.require(np.array_equal(raw, restored.predict(test_x, raw_score=True, num_threads=1)),
                     "REFINE_MODEL_REPLAY_DIFFERS")
        store.write_json("model-inputs.json", {**spec, "numeric": numeric, "temperatures": temps,
                                             "reference_offset": .65 if residual else 0})
        store.write_parquet("predictions.parquet", pd.concat(
            [test[loop.KEYS], pd.DataFrame(values, columns=rank.PREDICTIONS)], axis=1,
        ))
    return {
        **trial, "metrics": prev._scores(values, labels),
        "prediction_values_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "temperatures": temps, "trees_fitted": booster.current_iteration(),
        "training_rows": len(train), "training_first_day": train.race_date.min(),
        "training_last_day": train.race_date.max(), "calibration_year": year - 1,
    }


def _shard(out, identity, batch, year):
    trials = {trial["id"]: trial for trial in batch}
    jobs = [runner.Job(key, year, loop.SEED) for key in trials]
    def trainer(job, path):
        result = _fit(trials[job.recipe], year, path)
        print(f"{year} {job.recipe[:10]} {result['metrics']['winner_nll']:.6f} "
              f"{result['metrics']['place_brier']:.6f}", flush=True)
        return result
    receipt = runner.run_jobs(
        jobs, trainer=trainer, output=out, identity=identity,
        budget=runner.ResourceBudget(**_STATE["reg"]["per_worker_budget"]),
        resource_probe=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
    )
    rank.require(receipt["status"] == "COMPLETE",
                 f"REFINEMENT_SHARD_{receipt['status']}_{receipt['reason']}")
    return [
        {**json.loads((out / item["output"]).parent.joinpath("result.json").read_bytes()),
         "fit": str(out / item["output"]), "runner_receipt_sha": item["result_sha"]}
        for item in receipt["outputs"]
    ]


def _execute(pool, out, reg, batch, year):
    tasks = [pool.submit(_shard, out / f"worker-{i}", reg["registration_sha"], batch[i::2], year)
             for i in range(2) if batch[i::2]]
    return [item for task in tasks for item in task.result()]


def _control(data, adopted, year, *, release=False):
    numeric = common.read(RELEASE / "model-inputs.json")["numeric"]
    rows = pd.read_parquet(data, columns=loop.KEYS + loop.LABELS + numeric + CATEGORIES)
    years = rows.race_date.str[:4].astype(int)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    if release:
        spec = common.read(RELEASE / "model-inputs.json")
        path = RELEASE / "model.txt"
        manifest = _sealed(RELEASE / "manifest.json", "release_sha")
        rank.require(common.file_sha(path) == manifest["files"][path.name], "DEPLOYED_MODEL_CHANGED")
        fit = adopted["replay"]
    else:
        train = rows.loc[years.between(START, year - 2)]
        maps, observed = category_maps(train, CATEGORIES)
        fit = adopted["development"]
        spec = {"numeric": numeric, "categorical": CATEGORIES, "cat_maps": maps,
                "observed_categories": observed, "temperature": fit["temperature"]}
        path = Path(fit["fit"]) / "model.txt"
        worker = path.parents[3]
        receipt = common.read(worker / f"completed/{fit['id']}/year={year}/seed={loop.SEED}.json")
        stored = {a["path"]: a["sha256"] for a in receipt["artifacts"]}
        rank.require(common.file_sha(path) == stored[str(path.relative_to(worker))],
                     "REFERENCE_DEVELOPMENT_MODEL_CHANGED")
    booster = lgb.Booster(model_file=str(path))
    raw = booster.predict(design_matrix(test, spec), raw_score=True, num_threads=1)
    values = odds.marginals(raw / spec["temperature"], odds.sizes_from_ids(test.race_id.to_numpy()))
    rank.require(hashlib.sha256(values.tobytes()).hexdigest() == fit["prediction_values_sha256"],
                 "INCUMBENT_CONTROL_REPLAY_DIFFERS")
    return test, pd.concat([test[loop.KEYS], pd.DataFrame(values, columns=rank.PREDICTIONS)], axis=1)


def _summarize(rows, incumbent, candidate):
    base = incumbent[rank.PREDICTIONS].to_numpy()
    trial = candidate[rank.PREDICTIONS].to_numpy()
    rank.require(rows[loop.KEYS].equals(incumbent[loop.KEYS])
                 and rows[loop.KEYS].equals(candidate[loop.KEYS]), "REFINEMENT_REPLAY_FIELD_CHANGED")
    labels = prev._fast_layout(rows)
    _, win, top2, place, idx, slot = labels
    delta_vectors = {
        "winner_nll": (np.flatnonzero(win), np.log(base[win, 0] / trial[win, 0])),
        "top2_brier": (np.arange(len(rows)), (trial[:, 1] - top2)**2 - (base[:, 1] - top2)**2),
        "place_brier": (idx, (trial[idx, slot] - place)**2 - (base[idx, slot] - place)**2),
    }
    intervals = {}
    for key, (indices, delta) in delta_vectors.items():
        buckets = pd.DataFrame({"day": rows.race_date.iloc[indices].to_numpy(), "delta": delta})
        by_day = buckets.groupby("day").delta.agg(["sum", "count"])
        boot = np.random.default_rng(loop.SEED).integers(len(by_day), size=(10000, len(by_day)))
        estimates = by_day["sum"].to_numpy()[boot].sum(axis=1) / by_day["count"].to_numpy()[boot].sum(axis=1)
        intervals[key] = np.quantile(estimates, [.025, .975]).tolist()
    return {"incumbent": prev._scores(base, labels), "candidate": prev._scores(trial, labels),
            "day_bootstrap95_delta": intervals}


def _pick(results, baseline):
    boards = {key: sorted(results, key=lambda r: (r["metrics"][key], r["id"])) for key in prev.TARGETS}
    chosen = {key: board[0] for key, board in boards.items()}
    qualifying = [
        r for r in boards["place_brier"]
        if r["metrics"]["place_brier"] < baseline["place_brier"]
        and all(r["metrics"][metric] <= baseline[metric] + tolerance
                for metric, tolerance in METRIC_TOLERANCE.items() if metric != "place_brier")
    ]
    if qualifying:
        chosen["place_guarded"] = qualifying[0]
    return chosen, boards


def run(output):
    store = ArtifactStore(output.resolve())
    data, adopted, variants, refs = _inputs(store)
    trials = _recipes(variants)
    universe = list(dict.fromkeys(itertools.chain.from_iterable(variants.values())))
    reg = common.seal({
        "sources": {str(p): common.file_sha(p) for p in [data, *refs, Path(__file__),
                    Path(context.__file__), Path(prev.__file__), Path(rank.__file__),
                    Path(odds.__file__), Path(runner.__file__)]},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "lightgbm": lgb.__version__},
        "production_recipe": adopted["replay"]["id"], "variants": variants, "universe": universe,
        "objectives": OBJECTIVES, "profiles": PROFILES, "adopted_profile": CONTROL_PROFILE,
        "development_year": DEVELOPMENT, "replay_years": REPLAYS,
        "split": "learn through target year - 2, calibrate preceding calendar year; select only on 2025",
        "scope": "all eligible fields; no same-race JRA odds in fit, features, filter or selection",
        "place_label": "HJC for scoring only, when whole-field payout depth is proven",
        "historic_source_limit": "CHA and CYB archives are retrospective",
        "guard": METRIC_TOLERANCE,
        "per_worker_budget": {"max_fits": 160, "max_attempts": 165,
                              "max_worker_seconds": 7200, "max_rss_bytes": 7 * 1024**3},
    }, "registration_sha")
    store.write_json("registration.json", reg)
    store.write_json("proposals.json", trials)
    dev_rows, dev_control = _control(data, adopted, DEVELOPMENT)
    baseline = prev._scores(dev_control[rank.PREDICTIONS].to_numpy(), prev._fast_layout(dev_rows))
    print(f"REGISTERED {reg['registration_sha']} | 300 recipes, incumbent {baseline}", flush=True)
    control_trial = {"id": "adopted-profile-control", "config": {
        "features": "incumbent_features", "objective": "equal_steps", "profile": "adopted",
    }}
    results, replay_reports = [], {}
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(data, common.file_sha(data), reg)) as pool:
        for start in range(0, len(trials), 30):
            results.extend(_execute(pool, store.root, reg, trials[start:start+30], DEVELOPMENT))
            print(f"DEVELOPMENT {len(results)}/300", flush=True)
        rank.require(len(results) == len({r["id"] for r in results}) == 300, "REFINEMENT_INCOMPLETE")
        chosen, boards = _pick(results, baseline)
        finalists = list({r["id"]: r for r in chosen.values()}.values())
        store.write_json("all-300-results.json", results)
        store.write_json("frozen-finalists.json", {"selected": {k: v["id"] for k, v in chosen.items()},
                         "development_baseline": baseline, "refits": finalists})
        for year in REPLAYS:
            batch = [*finalists, control_trial] if year == 2024 else finalists
            replay = _execute(pool, store.root, reg, batch, year)
            if year == 2024:
                rows = pd.read_parquet(data, columns=loop.KEYS + loop.LABELS)
                rows = rows.loc[rows.race_date.str[:4].eq(str(year))].reset_index(drop=True)
                matched = next(r for r in replay if r["id"] == control_trial["id"])
                ref = pd.read_parquet(Path(matched["fit"]) / "predictions.parquet")
            else:
                rows, ref = _control(data, adopted, year, release=True)
            report = {}
            for item in replay:
                if item["id"] == control_trial["id"]:
                    continue
                prediction = pd.read_parquet(Path(item["fit"]) / "predictions.parquet")
                report[item["id"]] = {**item, **_summarize(rows, ref, prediction)}
            replay_reports[str(year)] = {
                "races": int(rows.race_id.nunique()), "rows": len(rows), "days": int(rows.race_date.nunique()),
                "last_day": rows.race_date.max(), "candidates": report,
            }
    store.write_json("report.json", common.seal({
        "registration_sha": reg["registration_sha"], "completed_development_fits": len(results),
        "unique_prediction_outputs": len({r["prediction_values_sha256"] for r in results}),
        "incumbent_2025": baseline, "development_races": int(dev_rows.race_id.nunique()),
        "better_than_incumbent": {k: sum(r["metrics"][k] < baseline[k] for r in results) for k in prev.TARGETS},
        "selected": chosen, "top_five": {k: rows[:5] for k, rows in boards.items()},
        "historical_replays": replay_reports, "independent_future_holdout": False,
    }, "report_sha"))
    print(f"COMPLETE {store.root / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
