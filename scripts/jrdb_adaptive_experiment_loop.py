"""Propose and train bounded, reproducible JRDB experiments using development feedback."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179 import runner
from scripts import jrdb_long_10am_incumbent_residual as residual
from scripts import jrdb_registered_experiment_loop as review


C, E, O = residual.C, residual.E, residual.O
OUT = review.ART / "sk-10am-adaptive-experiment-loop-20261127"
META = residual.META
BLOCKS = {
    "market": ("市場と現行の見解差", ("log_market_probability", "anchor_log_share_over_market",
                                     "morning_rank", "field_size")),
    "form": ("過去走力・相手条件", ("career_starts", "days_since_last", "prev_finish_pct",
                                     "jrdb197_s_mean3_idm", "jrdb197_k_idm_rank_frac", "class_change")),
    "readiness": ("調教・出走間隔", ("jrdb179_workout_index", "jrdb179_finish_index",
                                        "days_since_last", "dist_change", "career_starts")),
}
PARAMETERS = {**residual.PARAMETERS, "num_leaves": 5, "max_depth": 2, "min_data_in_leaf": 350}
ROUNDS, WIDTH, TREES = 3, 3, 32
HOURS = 3
DATE_FORMAT = "%Y-%m-%d"


def register(output):
    path = output / "registration.json"
    if not path.exists():
        previous = C.sealed(C.read(residual.INPUTS), "inputs_sha")
        now = datetime.now(UTC)
        source = {
            "weight_free_features": previous["features"], "paired": previous["paired"],
            "previous_input_registration": E.as_ref(residual.INPUTS),
        }
        C.write(path, C.seal({
            "state": "REGISTERED_BEFORE_TRAINING", "starts_at": now.isoformat(),
            "deadline": (now + timedelta(hours=HOURS)).isoformat(),
            "sources": source,
            "code": {name: E.as_ref(p) for name, p in (("loop", __file__), ("runner", runner.__file__),
                     ("objective", O.__file__), ("review", review.__file__),
                     ("bootstrap", review.shared.__file__), ("metrics", review.metrics.__file__))},
            "cohort": review.PERIODS, "target": review.TARGET, "bootstrap": review.BOOTSTRAP,
            "blocks": {key: {"label": title, "columns": list(cols)} for key, (title, cols) in BLOCKS.items()},
            "max_rounds": ROUNDS, "width": WIDTH, "trees": TREES, "params": PARAMETERS,
            "budget": {"max_fits": ROUNDS * (WIDTH * 11 + 3), "max_attempts": 114, "max_worker_seconds": HOURS * 3600},
            "warmup_first_year": 2010, "recent_window": 6,
            "proposal": "Initial full-field univariate feature groups. Later, expand the most stable high-scoring development recipe: "
                        "add one feature group, consider morning-mid-band conditional training, or use the latest six years. "
                        "Skip any fingerprint already tried. Only development scores enter the proposal engine.",
            "deployment_scope": {"all": "全頭の勝率配分", "middle": "朝4〜9番人気の帯内配分"},
            "independent_holdout": False, "price_context": "Frozen historical JRDB 10:00 win odds.",
        }, "registration_sha"), immutable=True)
    registration = C.sealed(C.read(path), "registration_sha")
    for ref in (*registration["sources"].values(), *registration["code"].values()):
        E.verified(ref)
    return registration


def recipe(blocks, scope="all", window=None):
    return {"blocks": sorted(set(blocks)), "scope": scope, "window": window}


def fingerprint(config, reg):
    return C.digest({"config": config, "features": columns(config, reg),
                     "parameters": reg["params"], "trees": reg["trees"]})


def columns(config, reg):
    return list(dict.fromkeys(name for key in config["blocks"] for name in reg["blocks"][key]["columns"]))


def proposals(reg, development):
    """Consume only the explicitly passed development summaries."""
    tested = {item["id"] for item in development}
    if development:
        assert all(item["phase"] == "screen" for item in development)
        parents = sorted(development, key=lambda item: (item["delta_nll"], -item["better_years"], item["id"]))
    else:
        return [new_candidate(recipe([key]), reg, "単独で現行の誤差を学べるかを試す", None)
                for key in sorted(reg["blocks"])][:reg["width"]]

    pending = []
    for parent in parents:
        config = parent["config"]
        for key in sorted(set(reg["blocks"]) - set(config["blocks"])):
            variant = recipe([*config["blocks"], key], config["scope"], config["window"])
            pending.append((variant, f"{reg['blocks'][key]['label']}を足し、一次評価上位案に情報を補う", parent))
        if config["scope"] == "all":
            pending.append((recipe(config["blocks"], "middle", config["window"]),
                            "朝4〜9番人気の配分に絞り、人気帯の合計を固定する", parent))
        if config["window"] is None:
            pending.append((recipe(config["blocks"], config["scope"], reg["recent_window"]),
                            "直近6年に限定し、過去と最近の傾向の違いを検証する", parent))

    selected = []
    for config, hypothesis, parent in pending:
        candidate = new_candidate(config, reg, hypothesis, parent)
        if candidate["id"] in tested:
            continue
        tested.add(candidate["id"])
        selected.append(candidate)
        if len(selected) == reg["width"]:
            break
    return selected


def new_candidate(config, reg, hypothesis, parent):
    source = None if parent is None else {key: parent[key] for key in ("id", "delta_nll", "better_years")}
    return {"config": config, "id": fingerprint(config, reg), "hypothesis": hypothesis, "development_parent": source,
            "title": "＋".join(reg["blocks"][k]["label"] for k in config["blocks"]) + "・"
                     + reg["deployment_scope"][config["scope"]] + ("・直近6年" if config["window"] else "・全履歴")}


def has_time(reg):
    return datetime.now(UTC) < datetime.fromisoformat(reg["deadline"])


def prepare_input(reg, output):
    path = output / "inputs.json"
    if not path.exists():
        cols = list(dict.fromkeys(name for block in reg["blocks"].values() for name in block["columns"]))
        features = pd.read_parquet(E.verified(reg["sources"]["weight_free_features"]),
                                   columns=[*META, "band", "incumbent", *cols])
        paired = pd.read_parquet(E.verified(reg["sources"]["paired"]), columns=review.BASELINE_FIELDS)
        pd.testing.assert_frame_equal(features[META], paired[META], check_exact=True, check_dtype=False)
        np.testing.assert_array_equal(features.incumbent, paired.current)
        assert len(paired) == 525967 and paired.race_id.nunique() == 37605
        assert not paired.duplicated(["race_id", "horse_id"]).any()
        np.testing.assert_array_equal(paired.buy_live_current, paired.current.mul(paired.payout_forecast).gt(paired.threshold))
        cache = output / "common-inputs.parquet"
        paired.assign(band=features.band, **{k: features[k] for k in cols}).to_parquet(cache, index=False)
        C.write(path, C.seal({"registration_sha": reg["registration_sha"], "input": E.as_ref(cache)}, "inputs_sha"), immutable=True)
    inputs = C.sealed(C.read(path), "inputs_sha")
    assert inputs["registration_sha"] == reg["registration_sha"]
    return E.verified(inputs["input"])


def measure(train, test, input_cols, config, reg, out):
    # Every fit uses only the leading folds. Conditional groups are taken from training labels only.
    if config["scope"] == "middle":
        train, _ = residual.winning_groups(train, train.won)
    sizes = O.sizes_from_ids(train.race_id)
    labels = train.won.to_numpy(float)
    offset = np.log(train.current.to_numpy(float))
    objective = O.conditional_objective(sizes, labels)
    checked = False

    def loss(scores, dataset):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(offset, scores)
            checked = True
        return objective(scores, dataset)

    def check_deadline(_state):
        if not has_time(reg):
            raise runner.BudgetExhausted("WALL_CLOCK_LIMIT")

    check_deadline.before_iteration = True
    data = lgb.Dataset(train[input_cols].to_numpy(float), label=labels, init_score=offset, feature_name=input_cols)
    model = lgb.train({**reg["params"], "objective": loss}, data, num_boost_round=reg["trees"], callbacks=[check_deadline])
    assert checked and model.current_iteration() == reg["trees"]
    target = test if config["scope"] == "all" else test.loc[test.band.eq("4–9")]
    out.mkdir()
    path = out / "model.txt"
    model.save_model(str(path))
    xt = target[input_cols].to_numpy(float)
    raw = model.predict(xt, raw_score=True, num_threads=1)
    np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(path)).predict(xt, raw_score=True, num_threads=1))
    p = O.probabilities(np.log(target.current.to_numpy(float)) + raw, O.sizes_from_ids(target.race_id))
    total = target.current.groupby(target.race_id, sort=False).transform("sum")
    output = pd.Series(p * total.to_numpy(), index=target.index)
    invalid = target.loc[~output.between(0, 1), "race_id"].unique()
    final = test.current.copy()
    final.loc[target.index] = output.where(~target.race_id.isin(invalid), target.current)
    np.testing.assert_allclose(final.groupby(test.race_id).sum(), test.current.groupby(test.race_id).sum(), rtol=0, atol=1e-12)
    if config["scope"] == "middle":
        outside = ~test.band.eq("4–9")
        np.testing.assert_array_equal(final.loc[outside], test.loc[outside, "current"])
    test[review.BASELINE_FIELDS].assign(candidate=final).to_parquet(out / "forecast.parquet", index=False)
    return len(sizes), len(invalid)


def run_stage(phase, batch, reg, output, path, budget):
    rules = reg["cohort"][phase]
    jobs = {runner.Job(f"{phase}-{trial['id']}", year=year, seed=1): trial
            for trial in batch for year in range(rules["first"], rules["last"] + 1)}

    def fit(job, destination):
        if not has_time(reg):
            raise runner.BudgetExhausted("WALL_CLOCK_LIMIT")
        trial = jobs[job]
        config = trial["config"]
        first = max(reg["warmup_first_year"], job.year - config["window"]) if config["window"] else reg["warmup_first_year"]
        inputs = columns(config, reg)
        rows = pd.read_parquet(path, columns=[*review.BASELINE_FIELDS, "band", *inputs],
                               filters=[("year", ">=", first), ("year", "<=", job.year)])
        train, test = rows.loc[rows.year.lt(job.year)], rows.loc[rows.year.eq(job.year)]
        assert train.year.min() == first and train.year.max() == job.year - 1 and train.race_date.max() < test.race_date.min()
        assert not set(train.race_id).intersection(test.race_id)
        count, invalid = measure(train, test, inputs, config, reg, destination)
        return {"phase": phase, "candidate": trial["id"], "year": job.year, "training_groups": count,
                "train_first": train.race_date.min(), "train_last": train.race_date.max(),
                "test_first": test.race_date.min(), "fallback_races": invalid}

    task_path = output / "jobs"
    outcome = runner.run_jobs(jobs, trainer=fit, output=task_path, identity=reg["registration_sha"], budget=budget)
    print(f"{phase}: {outcome['completed']}/{outcome['jobs']} fits; reused={outcome['reused']}", flush=True)
    if outcome["status"] != "COMPLETE":
        return outcome["reason"], []
    forecasts = {trial["id"]: [] for trial in batch}
    for item in outcome["outputs"]:
        destination = task_path / item["output"]
        record = C.read(destination.with_name("result.json"))
        assert runner.identity_sha(record) == item["result_sha"]
        forecasts[record["candidate"]].append(pd.read_parquet(destination / "forecast.parquet"))
    base = pd.read_parquet(path, columns=review.BASELINE_FIELDS,
                          filters=[("year", ">=", rules["first"]), ("year", "<=", rules["last"])])
    return None, [evaluate(base, trial, forecasts[trial["id"]], phase, reg) for trial in batch]


def evaluate(base, trial, predictions, phase, reg):
    frame = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(frame[base.columns], base, check_exact=True, check_dtype=False)
    assert frame.race_id.nunique() == reg["cohort"][phase]["races"]
    current, candidate = (review.winner_nll(frame, name) for name in ("current", "candidate"))
    yearly = {str(year): review.winner_nll(rows, "candidate") - review.winner_nll(rows, "current")
              for year, rows in frame.groupby("year")}
    result = {**trial, "phase": phase, "races": int(frame.race_id.nunique()), "current_nll": current,
              "candidate_nll": candidate, "delta_nll": candidate - current, "year_delta_nll": yearly,
              "better_years": sum(x < 0 for x in yearly.values())}
    if phase == "confirm":
        frame["buy_live_candidate"] = frame.candidate.mul(frame.payout_forecast).gt(frame.threshold)
        normalized = frame.assign(**{k: review.race_normalized_probability(frame, k) for k in ("current", "candidate")})
        paired = review.shared.daily_comparison(normalized, "candidate", "current", reg["bootstrap"])
        np.testing.assert_allclose(paired["nll_delta"], result["delta_nll"], rtol=0, atol=1e-12)
        result.update({"paired": paired,
                       "target_met": bool(review.reaches_target(result["delta_nll"], paired["nll_day_bootstrap"][1], reg["target"])),
                       "quality_and_purchase": {k: review.metrics.reproduce_stats(frame, k, frame[f"buy_live_{k}"])
                                                for k in ("current", "candidate")}})
    return result


def run(output, reg):
    path = prepare_input(reg, output)
    budget = runner.ResourceBudget(**reg["budget"])
    development, rounds = [], []
    reason = "MAX_ROUNDS_REACHED"
    for number in range(1, reg["max_rounds"] + 1):
        batch = proposals(reg, development)
        if not batch:
            reason = "NO_NEW_RECIPE"
            break
        protocol = {"registration_sha": reg["registration_sha"], "round": number, "candidates": batch,
                    "development_feedback_sha": C.digest(development)}
        C.write(output / f"round-{number}-proposals.json", C.seal(protocol, "proposal_sha"), immutable=True)
        record = {"round": number, "proposals": batch}
        rounds.append(record)
        print(f"round {number}: " + " / ".join(item["title"] for item in batch), flush=True)
        stop, screen = run_stage("screen", batch, reg, output, path, budget)
        if stop:
            reason = stop
            break
        record["screen"] = screen
        development.extend(screen)
        choice = min(screen, key=lambda x: (x["delta_nll"], -x["better_years"], x["id"]))
        C.write(output / f"round-{number}-selection.json",
                C.seal({"registration_sha": reg["registration_sha"], "round": number, "screen": E.as_ref(
                    C.write(output / f"round-{number}-screen.json", C.seal({"results": screen}, "screen_sha"), immutable=True)
                ), "id": choice["id"]}, "selection_sha"), immutable=True)
        record["selected"] = choice["id"]
        selected = next(trial for trial in batch if trial["id"] == choice["id"])
        stop, final = run_stage("confirm", [selected], reg, output, path, budget)
        if stop:
            reason = stop
            break
        record["confirmation"] = final[0]
        if final[0]["target_met"]:
            reason = "HISTORICAL_TARGET_MET"
            break
    eligible = [item["confirmation"] for item in rounds if "confirmation" in item]
    best = min(eligible, key=lambda item: (item["delta_nll"], item["id"]), default=None)
    normal = reason in {"HISTORICAL_TARGET_MET", "MAX_ROUNDS_REACHED", "NO_NEW_RECIPE", "BUDGET_EXHAUSTED"}
    return {"state": "COMPLETED" if normal else "FAILED", "registration_sha": reg["registration_sha"],
            "rounds": rounds, "stop_reason": reason, "best_confirmed": best,
            "target_met": reason == "HISTORICAL_TARGET_MET", "independent_holdout": reg["independent_holdout"],
            "completed_new_fits": budget.successful_fits}


def main(output=OUT):
    output = Path(output).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.lock(output / ".loop.lock"):
        report = C.seal(run(output, register(output)), "report_sha")
        path = output / ("report.json" if report["state"] == "COMPLETED" else "failed-run.json")
        C.write(path, report, immutable=report["state"] == "COMPLETED")
    print(path, flush=True)
    return 0 if report["state"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
