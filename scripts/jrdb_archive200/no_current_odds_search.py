"""Run 300 independent no-same-race-market fits; research artifacts only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import resource
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179 import runner
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import jrdb_adaptive_experiment_loop as adaptive
from scripts.jrdb_morning184.common import file_sha, seal

from . import ability_ablation as ability
from . import morning_model as rank
from . import no_current_odds_loop as loop
from . import odds_ablation as odds

ART = Path("artifacts/jrdb-morning-dataset")
DATABASE = Path("artifacts/jrdb-candidates/inputs.sqlite3")
INVENTORY = Path("artifacts/source-exclusive180/dataset-base/adopted-bundle-files.v2.json")
TARGETS = ("winner_nll", "top2_brier", "place_brier")
WORKOUT = ["cha_workout_days_ago", "cyb_workout_index", "cyb_finish_index"]
MARKET = {k: ability.GROUPS[k] for k in ("H", "K")}
BLOCKS = loop.BLOCKS | {
    "clock": ("過去走の時計・上がり・序盤速度", [
        f for f in ability.PERFORMANCE if f.startswith((
            "form_time_gap_", "form_last3f_", "form_first3f_"
        ))
    ]),
    "finish": ("過去走の着順・位置取り・進出度", [
        f for f in ability.PERFORMANCE if f.startswith((
            "form_finish_", "form_early_pos_"
        ))
    ]),
    "surface": ("距離替わり・芝ダート適性", ability.PERFORMANCE[-4:]),
    "human_level": ("騎手・厩舎の90日・365日成績", ability.HUMANS),
    "workout": ("調教からの日数・調教指数・仕上指数", WORKOUT),
}
UNIVERSE = list(dict.fromkeys(
    rank.NUMERIC + MARKET["H"] + MARKET["K"]
    + list(itertools.chain.from_iterable(cols for _, cols in BLOCKS.values()))
))
PROFILES = {
    "compact": {"trees": 40, "learning_rate": 0.095, "num_leaves": 15,
                "min_data_in_leaf": 200, "lambda_l2": 12.0},
    "balanced": {"trees": 64, "learning_rate": 0.08, "num_leaves": 31,
                 "min_data_in_leaf": 100, "lambda_l2": 8.0},
    "flexible": {"trees": 85, "learning_rate": 0.065, "num_leaves": 47,
                 "min_data_in_leaf": 90, "lambda_l2": 7.0},
}
WINDOWS = (None, 5)
CONTROL = "HK"
_STATE = {}


def _workouts(rows, inventory):
    """Join unique historical member versions through the adopted KYI horse roster."""
    first, last = rows.race_date.min(), rows.race_date.max()
    versions = [
        (r["data_date"], r["sha256"])
        for r in json.loads(inventory.read_bytes())
        if r["kind"] == "KYI" and r["variant"] == "archive"
        and r["bytes_verified"] and first <= r["data_date"] <= last
    ]
    rank.require(len({d for d, _ in versions}) == len(versions), "AMBIGUOUS_KYI_PIN")
    with sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        db.execute("CREATE TEMP TABLE pins (day TEXT PRIMARY KEY, sha TEXT) WITHOUT ROWID")
        db.executemany("INSERT INTO pins VALUES (?, ?)", versions)
        chosen = pd.read_sql_query(
            """
            SELECT v.kind, v.day, MIN(v.member_sha) AS sha
            FROM versions v
            JOIN pins p ON v.day = p.day
            WHERE v.kind IN ('CHA', 'CYB') AND v.rejected = 0
              AND EXISTS (SELECT 1 FROM sources s WHERE s.kind = v.kind
                          AND s.day = v.day AND s.member_sha = v.member_sha)
            GROUP BY v.kind, v.day HAVING COUNT(*) = 1
            ORDER BY v.kind, v.day
            """, db,
        )
        db.execute("""CREATE TEMP TABLE chosen (
                      kind TEXT, day TEXT, sha TEXT, PRIMARY KEY(kind, day)) WITHOUT ROWID""")
        db.executemany("INSERT INTO chosen VALUES (?, ?, ?)", chosen.itertuples(index=False, name=None))
        features = pd.read_sql_query(
            """
            SELECT p.day AS race_date, k.race_id, k.horse_id, k.horse_number,
                   a.workout_date, b.workout_index AS cyb_workout_index,
                   b.finish_index AS cyb_finish_index
            FROM pins p
            JOIN rows_KYI k ON k.day = p.day AND k.member_sha = p.sha
            LEFT JOIN chosen c ON c.kind = 'CHA' AND c.day = k.day
            LEFT JOIN chosen d ON d.kind = 'CYB' AND d.day = k.day
            LEFT JOIN rows_CHA a ON a.day = k.day AND a.member_sha = c.sha
              AND a.race_id = k.race_id AND a.horse_number = k.horse_number
            LEFT JOIN rows_CYB b ON b.day = k.day AND b.member_sha = d.sha
              AND b.race_id = k.race_id AND b.horse_number = k.horse_number
            """, db,
        )
    elapsed = (
        pd.to_datetime(features.race_date, format="%Y-%m-%d")
        - pd.to_datetime(features.pop("workout_date"), format="%Y-%m-%d")
    ).dt.days
    rank.require(not elapsed.lt(0).any(), "FUTURE_WORKOUT_DATE")
    features["cha_workout_days_ago"] = elapsed
    features = features.astype(rows[loop.KEYS].dtypes.to_dict())
    merged = rows.merge(features, on=loop.KEYS, how="left", sort=False,
                        validate="one_to_one", indicator=True)
    rank.require(
        merged[loop.KEYS].equals(rows[loop.KEYS]) and merged["_merge"].eq("both").all(),
        "WORKOUT_KYI_FIELD_DIFFERS",
    )
    receipts = [
        [kind, day, sha] for kind, day, sha in chosen.itertuples(index=False, name=None)
    ]
    return merged.drop(columns="_merge"), receipts


def _prepare(ability_root, store):
    path = ability_root / "inputs.json"
    source = odds._open_inputs(path)
    rank.require(source["odds_scope"] == "past and KYI reference only"
                 and source["excluded_by_current_odds_or_post_time"] == 0,
                 "CURRENT_PRICE_INPUT_OR_SELECTION_NOT_ALLOWED")
    inventory = Path(source["source_inventory"]["path"])
    rank.require(inventory == INVENTORY and file_sha(inventory) == source["source_inventory"]["sha256"],
                 "ADOPTED_INVENTORY_CHANGED")
    additions = set(loop.RECENCY) | set(loop.PEERS) | set(loop.PEOPLE) | set(WORKOUT)
    original = set(UNIVERSE) - additions
    original.update(itertools.chain.from_iterable((loop.RECENCY | loop.PEOPLE).values()))
    original.update(loop.PEERS.values())
    rows = rank._read(path, source["files"]["historical"],
                      loop.KEYS + loop.LABELS + rank.CATEGORICAL + sorted(original))
    rank.require(rows.training_eligible.all() and not rows.duplicated(loop.KEYS).any(),
                 "ELIGIBLE_COMPLETE_ROSTER_REQUIRED")
    for name, (current, previous) in (loop.RECENCY | loop.PEOPLE).items():
        rows[name] = rows[current] - rows[previous]
    for name, field in loop.PEERS.items():
        rows[name] = rows[field] - rows.groupby("race_id", sort=False)[field].transform("median")
    rows, workouts = _workouts(rows, inventory)
    rows = rows[loop.KEYS + loop.LABELS + UNIVERSE + rank.CATEGORICAL]
    data = store.write_parquet("features.parquet", rows)
    receipt = store.write_json("workout-members.json", {
        "scope": "retrospective archive variants linked to adopted KYI keys",
        "coverage": {
            str(year): {col: int(count) for col, count in counts.items()}
            for year, counts in rows.groupby(rows.race_date.str[:4])[WORKOUT].count().iterrows()
        },
        "members": workouts,
    })
    return rows, data, path, inventory, receipt


def _numeric(config, reg):
    return rank.NUMERIC + [
        f for key, cols in MARKET.items() if key in config["market"] for f in cols
    ] + adaptive.columns(config, reg)


def _make_candidate(blocks, market, window, profile, reg, proposal):
    config = {**adaptive.recipe(blocks, window=window), "market": market, "profile": profile}
    inputs = _numeric(config, reg)
    recipe = {
        "numeric": inputs,
        "categorical": rank.CATEGORICAL,
        "first_year": _first_year(window, loop.DEVELOPMENT),
        "profile": PROFILES[profile],
        "objective": "top-three Plackett-Luce",
    }
    return {"id": identity_sha(recipe), "config": config, "hypothesis": proposal}


def _first_year(window, year):
    return max(odds.TRAIN_START, year - 1 - window) if window else odds.TRAIN_START


def _group(batch, reg, results, seen):
    if batch == 0:
        options = [((), CONTROL, "追加特徴なしの学習設定対照")]
        options.extend(((key,), CONTROL, note) for key, (note, _) in sorted(BLOCKS.items()))
        options.append((tuple(sorted(BLOCKS)), CONTROL, "能力特徴をまとめて追加"))
        return options

    candidates = sorted(results, key=lambda r: (r["metrics"]["winner_nll"], r["id"]))
    parents = []
    used = set()
    for item in candidates:
        blocks = tuple(item["config"]["blocks"])
        if blocks not in used:
            parents.append({
                **adaptive.new_candidate(adaptive.recipe(blocks), reg, "2025年の上位案", None),
                "phase": "screen", "delta_nll": item["metrics"]["winner_nll"],
                "better_years": 1,
            })
            used.add(blocks)
    proposed = adaptive.proposals({**reg, "width": 100}, parents)
    queue = [
        (tuple(p["config"]["blocks"]), CONTROL, p["hypothesis"])
        for p in proposed if p["config"]["window"] is None and p["config"]["scope"] == "all"
    ]
    queue.extend(
        (tuple(sorted(set(p["config"]["blocks"]) - {key})), CONTROL, "上位構成から一群を外す")
        for p in parents for key in p["config"]["blocks"]
    )
    queue.extend(
        (keys, CONTROL, "未探索の能力群を比較")
        for length in (2, 3)
        for keys in itertools.combinations(sorted(BLOCKS), length)
    )
    selected = []
    markets = ("K", "H", "")
    for market in markets:
        anchors = [tuple(p["config"]["blocks"]) for p in parents]
        if batch == 1:
            anchors = [(), *anchors]
        for blocks in anchors:
            if (blocks, market) not in seen:
                selected.append((blocks, market, "過去オッズ・JRDB基準オッズの採否を比較"))
                break
    for option in queue:
        if (option[0], option[1]) not in seen:
            selected.append(option)
            seen.add((option[0], option[1]))
        if len(selected) == 5:
            break
    rank.require(len(selected) == 5, "PROPOSAL_SPACE_EXHAUSTED")
    return selected


def _fast_layout(rows):
    sizes = odds.sizes_from_ids(rows.race_id.to_numpy())
    win = rows.win.to_numpy(bool)
    top2 = rows.top2.to_numpy(bool)
    place = rows.place.to_numpy(dtype=bool, na_value=False)
    paid = rows.place_training_eligible.to_numpy(bool)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    paid_count = np.add.reduceat(paid, starts)
    depth = np.add.reduceat(paid & place, starts)
    place_slots = np.repeat(depth, sizes)
    rank.require(
        (((paid_count == 0) | (paid_count == sizes)).all()
         and np.isin(place_slots[paid], (2, 3)).all()
         and np.array_equal(place[paid], np.where(
             place_slots[paid] == 2, top2[paid], rows.top3.to_numpy(bool)[paid]))),
        "HJC_PAYOUT_DEPTH_AMBIGUOUS",
    )
    return sizes, win, top2, place[paid], np.flatnonzero(paid), place_slots[paid] - 1


def _scores(probabilities, labels):
    _, win, top2, place, indices, slots = labels
    return {
        "winner_nll": float(-np.log(probabilities[win, 0]).mean()),
        "top2_brier": float(np.square(probabilities[:, 1] - top2).mean()),
        "place_brier": float(np.square(probabilities[indices, slots] - place).mean()),
    }


def _init(path, sha, reg):
    rank.require(file_sha(path) == sha, "SEARCH_DATA_CHANGED")
    rows = pd.read_parquet(path)
    _STATE.update(rows=rows, years=rows.race_date.str[:4].astype(int), reg=reg, prepared={})


def _prepare_fit(window, year):
    state = _STATE
    key = (window, year)
    if key in state["prepared"]:
        return state["prepared"][key]
    years = state["years"]
    rows = state["rows"]
    train = rows.loc[years.between(_first_year(window, year), year - 2)].reset_index(drop=True)
    calibrate = rows.loc[years.eq(year - 1)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    categories, observed = category_maps(train, rank.CATEGORICAL)
    spec = {"numeric": UNIVERSE, "categorical": rank.CATEGORICAL,
            "cat_maps": categories, "observed_categories": observed}
    y, objective = rank.top_three_objective(train)
    matrices = tuple(np.asfortranarray(design_matrix(frame, spec))
                     for frame in (train, calibrate, test))
    prepared = y, objective, matrices, calibrate, test, _fast_layout(test), spec
    state["prepared"][key] = prepared
    return prepared


def _fit(trial, year, path):
    config = trial["config"]
    y, objective, matrices, calibration, test, labels, spec = _prepare_fit(config["window"], year)
    numeric = _numeric(config, _STATE["reg"])
    features = numeric + rank.CATEGORICAL
    positions = [(UNIVERSE + rank.CATEGORICAL).index(f) for f in features]
    train_x, cal_x, test_x = [np.ascontiguousarray(matrix[:, positions].T).T for matrix in matrices]
    profile = PROFILES[config["profile"]]
    params = {**rank.PARAMS, **{k: v for k, v in profile.items() if k != "trees"}}
    data = lgb.Dataset(train_x, label=y, feature_name=features,
                       categorical_feature=rank.CATEGORICAL)
    model = lgb.train({**params, "objective": objective}, data, num_boost_round=profile["trees"])
    temperature, _ = rank._calibrate(model.predict(cal_x, raw_score=True, num_threads=1), calibration)
    raw = model.predict(test_x, raw_score=True, num_threads=1)
    model_bytes = model.model_to_string().encode()
    probabilities = odds.marginals(raw / temperature, labels[0])
    result = {
        **trial, "metrics": _scores(probabilities, labels),
        "prediction_values_sha256": hashlib.sha256(probabilities.tobytes()).hexdigest(),
        "temperature": temperature, "train_first_year": _first_year(config["window"], year),
        "train_last_year": year - 2, "calibration_year": year - 1,
        "trees_fitted": model.current_iteration(),
    }
    store = ArtifactStore(path)
    store.write_bytes("model.txt", model_bytes)
    if year == loop.REPLAY:
        reloaded = lgb.Booster(model_str=model_bytes.decode())
        rank.require(np.array_equal(raw, reloaded.predict(test_x, raw_score=True, num_threads=1)),
                     "SEARCH_REPLAY_MODEL_DIFFERS")
        store.write_json("model-inputs.json", {**spec, "numeric": numeric, "temperature": temperature})
        store.write_parquet("predictions.parquet", pd.concat(
            [test[loop.KEYS], pd.DataFrame(probabilities, columns=rank.PREDICTIONS)], axis=1
        ))
    return result


def _shard(out, identity, batch, year):
    reg = _STATE["reg"]
    trials = {trial["id"]: trial for trial in batch}
    jobs = [runner.Job(key, year, loop.SEED) for key in trials]

    def trainer(job, path):
        result = _fit(trials[job.recipe], year, path)
        print(f"{year} {job.recipe[:10]} {result['metrics']['winner_nll']:.6f}", flush=True)
        return result

    receipt = runner.run_jobs(
        jobs, trainer=trainer, output=out, identity=identity,
        budget=runner.ResourceBudget(**reg["per_worker_budget"]),
        resource_probe=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
    )
    rank.require(receipt["status"] == "COMPLETE",
                 f"FIT_SHARD_{receipt['status']}_{receipt['reason']}")
    return [
        {**json.loads((out / item["output"]).parent.joinpath("result.json").read_bytes()),
         "fit": str(out / item["output"]), "runner_receipt_sha": item["result_sha"]}
        for item in receipt["outputs"]
    ]


def _execute(pool, out, reg, batch, year):
    tasks = [
        pool.submit(_shard, out / f"worker-{i}", reg["registration_sha"], batch[i::2], year)
        for i in range(2) if batch[i::2]
    ]
    return [item for task in tasks for item in task.result()]


def run(ability_root, output):
    store = ArtifactStore(output.resolve())
    rows, data, source, inventory, workout_receipt = _prepare(ability_root, store)
    held = {year: rows.loc[rows.race_date.str[:4].eq(str(year))].reset_index(drop=True)
            for year in (loop.DEVELOPMENT, loop.REPLAY)}
    control, manifests = {}, []
    for year, cohort in held.items():
        pred, manifest = loop._control(ability_root, rows, year)
        control[year] = pred
        manifests.append(manifest)
    reg = seal({
        "sources": {str(p.resolve()): file_sha(p) for p in
                    (data, source, inventory, workout_receipt, *manifests, Path(__file__),
                     Path(adaptive.__file__), Path(loop.__file__), Path(rank.__file__),
                     Path(odds.__file__), Path(runner.__file__))},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "lightgbm": lgb.__version__},
        "blocks": {k: {"label": note, "columns": list(cols)} for k, (note, cols) in BLOCKS.items()},
        "profiles": PROFILES, "windows": WINDOWS, "params": rank.PARAMS, "trees": 64,
        "market": MARKET, "numeric": UNIVERSE, "categorical": rank.CATEGORICAL,
        "deployment_scope": {"all": "全出走馬", "middle": "禁止"},
        "recent_window": 5, "selection": "2025 minimum of each of the three frozen metrics",
        "proposal": "10 initial sets; 8 rounds of 5 sets; each set uses all 6 training profiles",
        "partition": {"development": 2025, "development_calibration": 2024,
                      "replay": 2026, "replay_calibration": 2025},
        "current_market_columns": [], "current_market_filters": [],
        "workout_scope": "historical import, original pre-race arrival is not established",
        "per_worker_budget": {"max_fits": 160, "max_attempts": 165,
                              "max_worker_seconds": 7200, "max_rss_bytes": 6 * 1024**3},
    }, "registration_sha")
    store.write_json("registration.json", reg)
    print(f"REGISTERED {reg['registration_sha']} | {len(rows):,} rows", flush=True)
    seen = set()
    results = []
    with ProcessPoolExecutor(max_workers=2, initializer=_init,
                             initargs=(data, file_sha(data), reg)) as pool:
        for wave in range(9):
            groups = _group(wave, reg, results, seen)
            seen.update((blocks, market) for blocks, market, _ in groups)
            batch = [
                _make_candidate(blocks, market, window, profile, reg, proposal)
                for blocks, market, proposal in groups
                for window, profile in itertools.product(WINDOWS, PROFILES)
            ]
            rank.require(len({r["id"] for r in [*results, *batch]}) == len(results) + len(batch),
                         "DUPLICATE_MODEL_RECIPE")
            store.write_json(f"waves/{wave:02d}-proposals.json", batch)
            results.extend(_execute(pool, store.root, reg, batch, loop.DEVELOPMENT))
            print(f"DEVELOPMENT {len(results)}/300", flush=True)
        rank.require(len(results) == 300 and len(seen) == 50, "SEARCH_BUDGET_NOT_COMPLETED")
        leaderboards = {
            target: sorted(results, key=lambda r: (r["metrics"][target], r["id"]))
            for target in TARGETS
        }
        selected = {target: board[0] for target, board in leaderboards.items()}
        finalists = {c["id"]: c for c in selected.values()}
        for trial in list(finalists.values()):
            config = trial["config"]
            matched = _make_candidate([], config["market"], config["window"], config["profile"],
                                      reg, "特徴追加の寄与を測る同設定対照")
            finalists.setdefault(matched["id"], matched)
        store.write_json("frozen-finalists.json", {
            "selected": {k: v["id"] for k, v in selected.items()},
            "refit": list(finalists.values()),
        })
        replay = _execute(pool, store.root, reg, list(finalists.values()), loop.REPLAY)

    baseline = {
        str(year): _scores(control[year][rank.PREDICTIONS].to_numpy(), _fast_layout(cohort))
        for year, cohort in held.items()
    }
    scored_replay = {}
    for item in replay:
        candidate = pd.read_parquet(Path(item["fit"]) / "predictions.parquet")
        scored_replay[item["id"]] = {
            **item, "comparison": loop._scores(held[loop.REPLAY], control[loop.REPLAY], candidate)
        }
    selection = {target: {"development": trial, "replay": scored_replay[trial["id"]]}
                 for target, trial in selected.items()}
    store.write_json("all-300-results.json", results)
    comparison = {
        "registration_sha": reg["registration_sha"],
        "completed_development_fits": len(results),
        "unique_prediction_outputs": len({r["prediction_values_sha256"] for r in results}),
        "unique_feature_market_sets": len(seen),
        "replay_fits_in_addition_to_300": len(replay),
        "scope": {"history_only": True, "independent_holdout": False},
        "cohorts": {str(year): {"races": int(c.race_id.nunique()), "horses": len(c),
                                "days": int(c.race_date.nunique()), "last": c.race_date.max()}
                    for year, c in held.items()},
        "baseline": baseline,
        "better_than_baseline": {
            target: sum(r["metrics"][target] < baseline[str(loop.DEVELOPMENT)][target] for r in results)
            for target in TARGETS
        },
        "best_by_target": selection,
        "top5_development": {target: board[:5] for target, board in leaderboards.items()},
        "replay": scored_replay,
    }
    store.write_json("report.json", seal(comparison, "report_sha"))
    print(f"COMPLETE {store.root / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ability-inputs", type=Path,
                        default=ART / "ability-ablation-20261130-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.ability_inputs.resolve(), args.output)


if __name__ == "__main__":
    main()
