"""Evaluate coherent, odds-free reliability corrections to deployed obstacle v1."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_obstacle_model as baseline
from . import stable_v7_probability_reliability as adjustment

common, serving, probe, KEYS = baseline.common, baseline.serving, adjustment.probe, baseline.KEYS
ROOT = baseline.ROOT / "artifacts/jrdb-morning-dataset"
RELEASE = ROOT / "stable-obstacle-model-20261202-v1"
DATA = ROOT / "stable-obstacle-dataset-20261202-v1"
FIT_YEARS = tuple(range(2018, 2023))
SELECTION_YEAR = 2023
HOLDOUT_YEARS = (2024, 2025, 2026)
METRICS = baseline.METRICS
FAMILIES = ("rank", "experience", "history_coverage", "recent_jump", "distance",
            "venue", "field_size", "class", "sparse_rivals", "combined")
FOCI = ("runner", "field")
PENALTIES = (0.03, 0.12, 0.48)
MIXES = (0.125, 0.25, 0.50, 0.75)


def _read_input(path, key, pins):
    pins[str(path)] = common.file_sha(path)
    return baseline._read(path, key)


def _paths(pins):
    live_path = serving.obstacle_release_path(baseline.ROOT)
    live = _read_input(live_path, "release_sha", pins)
    deployed = serving.obstacle_activation(baseline.ROOT, now=datetime.now(UTC))
    study = _read_input(RELEASE / "manifest.json", "release_sha", pins)
    dataset = _read_input(DATA / "manifest.json", "manifest_sha", pins)
    choice = _read_input(RELEASE / "selection.json", "selection_sha", pins)
    evidence = _read_input(RELEASE / "evaluation.json", "evaluation_sha", pins)
    common.require(
        live == study and deployed["release_sha"] == live["release_sha"]
        and live["model"] == serving.OBSTACLE_MODEL == deployed["model_version"]
        and live["track_code"] == serving.OBSTACLE_TRACK_CODE
        and live["same_day_win_or_place_odds"] is False
        and live["data_sha"] == dataset["manifest_sha"]
        and live["recipe"] == choice["recipe"]
        and live["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["approved"] is True,
        "OBSTACLE_RELIABILITY_BASELINE_CHANGED",
    )
    for name in ("features.parquet", "labels.parquet", "morning-features.parquet", "morning-labels.parquet"):
        path = baseline._manifest_file(DATA, dataset, name)
        pins[str(path)] = common.file_sha(path)
    for name in baseline.ARTIFACTS:
        path = baseline._manifest_file(live_path.parent, live, name)
        pins[str(path)] = common.file_sha(path)
    return live, live_path.parent, evidence, dataset


def _panel(rows, forecast):
    return probe.Panel(rows.assign(**dict(zip(serving.PROBABILITIES, forecast.T, strict=True))))


def _historical(rows, live, evidence, year):
    fold, frame, values, _ = baseline._stage(rows, year, live["recipe"])
    if str(year) in evidence["holdouts"]:
        expected = evidence["holdouts"][str(year)]
        common.require(
            all(fold[k] == expected[k] for k in ("races", "runners", "train_last", "calibration_last", "eval_first"))
            and all(np.isclose(fold["metrics"]["candidate"][k], expected["metrics"]["candidate"][k], atol=1e-12, rtol=0)
                    for k in METRICS),
            "OBSTACLE_RELIABILITY_VINTAGE_REPRODUCTION_CHANGED",
        )
    return frame, values, fold


def _morning(folder, live, evidence, dataset):
    eligible, original = baseline._dataset_rows(DATA, dataset, morning=True)
    spec = common.read(baseline._manifest_file(folder, live, "model-inputs.json"))
    model = lgb.Booster(model_file=str(baseline._manifest_file(folder, live, "model.txt")))
    values = baseline._probabilities(model, original, spec)
    expected = evidence["morning"]["original_morning"]
    common.require(
        hashlib.sha256(values.tobytes()).hexdigest() == expected["output_sha256"]
        and expected["scored_races"] == eligible.race_id.nunique(),
        "OBSTACLE_RELIABILITY_LIVE_MORNING_CHANGED",
    )
    rows = original[KEYS].assign(**dict(zip(serving.PROBABILITIES, values.T, strict=True)))
    joined = eligible[KEYS].merge(rows, on=KEYS, how="left", validate="one_to_one")
    common.require(joined[list(serving.PROBABILITIES)].notna().all().all(), "OBSTACLE_MORNING_ROSTER_CHANGED")
    return _panel(eligible, joined[list(serving.PROBABILITIES)].to_numpy(float))


def _design(panel):
    rows = panel.rows
    required = ["jump_starts", "jump_days", "flat_starts", "jump_last_distance_delta", "distance", "venue", "open_race"]
    common.require(all(col in rows for col in required), "OBSTACLE_RELIABILITY_DESIGN_INPUT_MISSING")
    selected = {key: rows[key].to_numpy(dtype=float, na_value=np.nan) for key in required}
    size = panel.sizes[panel.races]
    prior = np.nan_to_num(selected["jump_starts"], nan=0)
    novice = (prior == 0).astype(float)
    limited = ((prior >= 1) & (prior <= 2)).astype(float)
    exposed = np.minimum(np.log1p(prior) / 3, 1)
    no_flat = (np.nan_to_num(selected["flat_starts"], nan=0) == 0).astype(float)
    history_gap = np.where(prior > 0, np.clip(np.nan_to_num(selected["jump_days"], nan=45) / 120 - 0.35, -0.35, 1), 0)
    shift = np.where(prior > 0, np.clip(np.abs(np.nan_to_num(selected["jump_last_distance_delta"])) / 700, 0, 1.5), 0)
    trip = np.clip((selected["distance"] - 3000) / 700, -1.5, 1.5)
    venue = selected["venue"].astype(int)
    open_race = selected["open_race"].astype(float)
    share_novice = (np.add.reduceat(novice, panel.starts) / panel.sizes)[panel.races]
    strength = np.log(np.maximum(panel.p[:, 0] * size, 1e-8)).clip(-3, 3)
    middle = np.clip((panel.p[:, 2] - panel.p[:, 0]) * size / 2 - 1, -1, 2)
    entropy = -np.add.reduceat(panel.p[:, 0] * np.log(np.maximum(panel.p[:, 0], 1e-15)), panel.starts) / np.log(panel.sizes)
    entropy = entropy[panel.races] - 0.85
    group = {
        "rank": np.column_stack([strength, middle, strength * entropy, np.maximum(strength, 0)]),
        "experience": np.column_stack([novice, limited, exposed, strength * novice, strength * limited]),
        "history_coverage": np.column_stack([novice * no_flat, strength * no_flat, strength * share_novice, novice * share_novice]),
        "recent_jump": np.column_stack([history_gap, strength * history_gap, middle * history_gap, limited * history_gap]),
        "distance": np.column_stack([strength * trip, middle * trip, novice * trip, shift, strength * shift]),
        "venue": np.column_stack([signal * (venue == at) for at in range(1, 11) for signal in (strength, novice)]),
        "field_size": np.column_stack([signal * ((size - 12) / 5) for signal in (strength, middle, novice)]),
        "class": np.column_stack([signal * open_race for signal in (strength, middle, novice, exposed)]),
        "sparse_rivals": np.column_stack([signal * entropy * (0.5 + share_novice) for signal in (strength, middle, novice, limited)]),
    }
    group["combined"] = np.column_stack(list(group.values()))
    # Remove row-constant terms within each field without erasing the race-level interaction magnitude.
    for name, values in group.items():
        values = np.nan_to_num(values, nan=0.0)
        race_mean = np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None]
        group[name] = np.clip(values - race_mean[panel.races], -4, 4)
    return group


def _trials():
    board = [dict(family=family, focus=focus, penalty=penalty, share=share)
             for family, focus, penalty, share in product(FAMILIES, FOCI, PENALTIES, MIXES)]
    return [{**row, "id": common.digest(row)} for row in board]


def _coverage(panel, values, events, index, slots, place):
    result = {}
    debut = panel.rows.jump_starts.fillna(0).to_numpy(dtype=float) == 0
    win, top2 = panel.labels[1:3]
    for name, mask in (("no_verified_jumps", debut), ("experienced", ~debut)):
        observed = mask[index]
        n, paid = int(mask.sum()), int(observed.sum())
        result[name] = {
            "runners": n, "paid_runners": paid, "wins": int(win[mask].sum()),
            "win_expectation_delta": float((values[mask, 0] - panel.p[mask, 0]).sum()),
            "top2_brier_delta": float((np.square(values[mask, 1] - top2[mask]) - np.square(panel.p[mask, 1] - top2[mask])).mean()) if n else None,
            "paid_place_brier_delta": float((np.square(values[index[observed], slots[observed]] - place[observed])
                 - np.square(panel.p[index[observed], slots[observed]] - place[observed])).mean()) if paid else None,
        }
    trip = panel.rows.distance.to_numpy(float)[panel.starts]
    for name, mask in (("under_3000m", trip < 3000), ("3000m_plus", trip >= 3000)):
        result[name] = {"races": int(mask.sum()), "delta": {
            key: float((events[key][0] - panel.base[key][0])[mask].sum() / panel.base[key][1][mask].sum())
            if panel.base[key][1][mask].sum() else None for key in METRICS}}
    return result


def _score(panel, values, detail=False):
    events = probe.accuracy._events(panel.rows, values, panel.labels)
    base = probe.accuracy._summarize(panel.base)
    metrics = probe.accuracy._summarize(events)
    report = {"delta": {k: metrics[k] - base[k] for k in METRICS},
              "prediction_sha": hashlib.sha256(values.round(12).tobytes()).hexdigest()}
    if detail:
        report["day95"] = {k: v for k, v in probe.accuracy._day_bounds(events, panel.base, panel.days).items() if k in METRICS}
        report["leave_one_day_improves_all_three"] = sum(
            all((events[k][0] - panel.base[k][0])[panel.days != day].sum() < 0 for k in METRICS)
            for day in np.unique(panel.days)
        )
        report["subgroups"] = _coverage(panel, values, events, panel.labels[4], panel.labels[5], panel.labels[3])
    return report


def _evaluate(panel, designs, trials, coefficients, detail=False):
    adjusted, out = {}, {}
    for trial in trials:
        key = tuple(trial[k] for k in ("family", "focus", "penalty"))
        if key not in adjusted:
            adjusted[key] = panel._balanced(designs[key[0]] @ coefficients[key])
        p = panel.p + trial["share"] * (adjusted[key] - panel.p)
        panel.check(p)
        out[trial["id"]] = _score(panel, p, detail)
    return {"races": len(panel.sizes), "runners": len(panel.p), "days": len(np.unique(panel.days)),
            "baseline": {k: v for k, v in probe.accuracy._summarize(panel.base).items() if k in METRICS},
            "trials": out}


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(path): common.file_sha(path) for path in map(Path, (__file__, baseline.__file__, adjustment.__file__, probe.__file__))}
    release, folder, evidence, dataset = _paths(pins)
    rows, _ = baseline._dataset_rows(DATA, dataset)
    trials = _trials()
    registration = common.seal({
        "v1_release_sha": release["release_sha"], "vintage_recipe": release["recipe"],
        "fit_years": list(FIT_YEARS), "selection_year": SELECTION_YEAR,
        "checks": [*HOLDOUT_YEARS, "saved_original_morning"], "source_pins": pins,
        "same_day_odds_used": False, "trials": trials,
        "selection": "One per group and one overall, least worst relative 2023 loss versus v1.",
        "chronology": "Each annual baseline model is trained and temperature-calibrated only on earlier years, with the shipped recipe. Historical inputs are reconstructed; saved original morning uses the exact v1 bytes. Existing data was also used in prior model development.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    fit = [_historical(rows, release, evidence, year) for year in FIT_YEARS]
    frame = pd.concat([p[0] for p in fit], ignore_index=True)
    training = _panel(frame, np.concatenate([p[1] for p in fit]))
    designs = _design(training)
    weights = {"runner": np.ones(len(training.p)), "field": 1 / training.sizes[training.races]}
    coefficients = {(f, w, p): adjustment._fit(training, designs[f], weights[w], p)
                    for f, w, p in product(FAMILIES, FOCI, PENALTIES)}
    store.write_json("coefficients.json", [dict(family=f, focus=w, penalty=p, slopes=x.tolist())
                                           for (f, w, p), x in coefficients.items()])
    print(f"fit {len(coefficients)} residual options on {len(training.sizes)} out-of-year fields", flush=True)
    step, p, _ = _historical(rows, release, evidence, SELECTION_YEAR)
    development = _panel(step, p)
    scores = _evaluate(development, _design(development), trials, coefficients)
    distinct = len({item["prediction_sha"] for item in scores["trials"].values()})
    store.write_json("development.json", scores)

    def order(t):
        change = [scores["trials"][t["id"]]["delta"][k] / scores["baseline"][k] for k in METRICS]
        return max(change), sum(change), t["id"]

    chosen = {f: min((t for t in trials if t["family"] == f), key=order) for f in FAMILIES}
    primary = min(chosen.values(), key=order)
    selection = common.seal({"registration_sha": registration["registration_sha"],
                             "primary": primary, "by_family": chosen}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"2023 field screen {len(trials)} variants ({distinct} distinct), fixed {primary['id'][:12]}", flush=True)
    results, arch = {}, []
    for year in HOLDOUT_YEARS:
        frame, p, _ = _historical(rows, release, evidence, year)
        check = _panel(frame, p)
        arch.append((frame, p))
        results[str(year)] = _evaluate(check, _design(check), chosen.values(), coefficients, detail=True)
        print(year, len(check.sizes), "fields", flush=True)
    old = _panel(pd.concat([x for x, _ in arch], ignore_index=True), np.concatenate([p for _, p in arch]))
    results["pooled_historical"] = _evaluate(old, _design(old), chosen.values(), coefficients, detail=True)
    morning = _morning(folder, release, evidence, dataset)
    results["morning"] = _evaluate(morning, _design(morning), chosen.values(), coefficients, detail=True)
    print("morning", len(morning.sizes), "fields", flush=True)

    def improved(rule, period):
        return max(results[period]["trials"][rule["id"]]["delta"].values()) < 0

    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": selection["selection_sha"],
        "release_sha": release["release_sha"], "fit_races": len(training.sizes), "variants": len(trials),
        "distinct": distinct, "actual_fits": len(coefficients), "primary": primary, "results": results,
        "development_all_three_improve": sum(max(x["delta"].values()) < 0 for x in scores["trials"].values()),
        "all_periods_improve": [t["id"] for t in chosen.values() if all(improved(t, k) for k in results)],
        "pooled_and_morning_improve": [t["id"] for t in chosen.values() if all(improved(t, k) for k in ("pooled_historical", "morning"))],
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
