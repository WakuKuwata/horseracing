"""Compare 300 forecast corrections around the active JRDB stable model."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common
from . import refine_stable_search as refine, stable_forecast as production

ROOT = refine.ROOT
PRIOR = production.REFINEMENT
EARLIER = production.SEARCH
DEV = 2025
YEARS = (2024, 2026)
OFFSETS = (0.0, 0.35, 0.65, 0.90, 1.15)
REGIMES = ("all", "surface", "field", "distance", "age", "debut", "history",
           "early_data", "surface_distance", "reference_concentration")
METHODS = ("shared", "stage", "stage_tight", "late_only", "blend_previous", "stage_blend_place")
MIN_RACES = 75
GUARDS = {"winner_nll": 0.001, "top2_brier": 0.00010, "place_brier": 0.00010}
BASE_OFFSET = 0.65
KEYS = refine.loop.KEYS
TARGETS = refine.prev.TARGETS
LABELS = refine.loop.LABELS
RANK = refine.rank


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _groups(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    surface = rows.track_code.astype(str).to_numpy()[starts]
    distance = np.digitize(rows.distance.to_numpy(float)[starts], [1401, 1801, 2201])
    age_lo = np.minimum.reduceat(rows.age.to_numpy(float, na_value=np.nan), starts)
    age_hi = np.maximum.reduceat(rows.age.to_numpy(float, na_value=np.nan), starts)
    age = np.where(age_lo == age_hi, np.where(age_lo <= 2, "two", np.where(age_lo == 3, "three", "older")), "mixed")
    history = np.add.reduceat(rows.previous_days_ago.isna().to_numpy(int), starts) / sizes
    early_coverage = np.add.reduceat(rows.form_first3f_frac_last.notna().to_numpy(int), starts) / sizes
    reference = np.fmax.reduceat(np.exp(rows.ref_win.to_numpy(float, na_value=np.nan)), starts)
    concentration = np.where(np.isfinite(reference), np.digitize(reference, [.23, .36]).astype(str), "missing")
    return {
        "all": np.repeat("all", len(sizes)), "surface": surface,
        "field": np.digitize(sizes, [8, 12, 16]).astype(str), "distance": distance.astype(str),
        "age": age, "debut": np.where(rows.joken_code.eq("A1").fillna(False).to_numpy()[starts], "debut", "other"),
        "history": np.where(history == 0, "full", np.where(history < .25, "some", "cold")),
        "early_data": np.where(early_coverage >= 1, "full", np.where(early_coverage >= .8, "high",
                     np.where(early_coverage >= .5, "medium", "sparse"))),
        "surface_distance": np.char.add(np.char.add(surface.astype(str), ":"), distance.astype(str)),
        "reference_concentration": concentration,
    }


class Batch:
    def __init__(self, rows, raw, temperatures, previous, alternative):
        self.rows = rows
        self.raw = raw
        self.offset = refine._offset(rows)
        self.temperatures = np.asarray(temperatures)
        self.previous, self.alternative = previous, alternative
        self.sizes = refine.odds.sizes_from_ids(rows.race_id.to_numpy())
        self.groups = _groups(rows, self.sizes)
        self._parts = {}
        self._probs = {}

    def scores(self, coefficient):
        return self.raw + self.offset * (coefficient / BASE_OFFSET)

    def parts(self, regime, *, train):
        key = regime, train
        if key not in self._parts:
            output = {}
            for group in np.unique(self.groups[regime]):
                races = self.groups[regime] == group
                selected = np.flatnonzero(np.repeat(races, self.sizes))
                layout = RANK._stage_layout(self.rows.iloc[selected])[1:] if train else None
                output[group] = selected, self.sizes[races], layout
            self._parts[key] = output
        return self._parts[key]

    def probabilities(self, coefficient, regime, slopes):
        cache_key = (coefficient, regime, tuple((k, tuple(value)) for k, value in sorted(slopes.items())))
        if cache_key not in self._probs:
            raw = self.scores(coefficient)
            out = np.empty((len(raw), 3))
            for group, (indices, sizes, _) in self.parts(regime, train=False).items():
                scale = slopes.get(group, slopes["global"])
                out[indices] = refine._marginals(raw[indices], sizes, self.temperatures / np.asarray(scale))
            self._probs[cache_key] = out
        return self._probs[cache_key]

    def base(self):
        return refine._marginals(self.scores(BASE_OFFSET), self.sizes, self.temperatures)

    def predict_frame(self, values):
        return pd.concat([self.rows[KEYS], pd.DataFrame(values, columns=RANK.PREDICTIONS)], axis=1)


def _stored(path, trial, year):
    model = path / "model.txt"
    shard = path.parents[2]
    job = _sealed_result(shard, trial["id"], year)
    RANK.require(job["result_sha"] == trial["runner_receipt_sha"], "CALIBRATION_FIT_RECEIPT_DIFFERS")
    expected = {a["path"]: a["sha256"] for a in job["artifacts"]}
    for name in ("model.txt", "model-inputs.json"):
        part = path / name
        if name == "model.txt" or part.exists():
            RANK.require(common.file_sha(part) == expected[str(part.relative_to(shard))],
                         "CALIBRATION_MODEL_BYTES_CHANGED")
    return model


def _sealed_result(shard, recipe, year):
    return common.read(shard / f"completed/{recipe}/year={year}/seed={refine.loop.SEED}.json")


def _old_trial_2024():
    for shard in sorted(PRIOR.glob("worker-*")):
        path = shard / f"completed/adopted-profile-control/year=2024/seed={refine.loop.SEED}.json"
        if path.is_file():
            job = common.read(path)
            fit = shard / job["output"]
            value = common.read(fit.parent / "result.json")
            RANK.require(identity_sha(value) == job["result_sha"], "CALIBRATION_2024_CONTROL_CHANGED")
            return {**value, "fit": str(fit), "runner_receipt_sha": job["result_sha"]}
    raise ValueError("CALIBRATION_2024_CONTROL_MISSING")


def _models(data, year, report, previous, active_path):
    years = data.race_date.str[:4].astype(int)
    fit_rows = data.loc[years.le(year - 2)]
    tune = data.loc[years.eq(year - 1)].reset_index(drop=True)
    test = data.loc[years.eq(year)].reset_index(drop=True)
    for value in (fit_rows, tune, test):
        RANK.require(not value.empty, "CALIBRATION_YEAR_MISSING")
    adopted, place = (report["selected"][key] for key in ("winner_nll", "place_brier"))
    base_columns = common.read(active_path.parent / "model-inputs.json")["numeric"]
    old_cols = common.read(refine.RELEASE / "model-inputs.json")["numeric"]
    if year == DEV:
        mapping = _sealed(PRIOR / "registration.json", "registration_sha")["variants"]
        picked = [(adopted, base_columns), (previous["development"], old_cols),
                  (place, mapping[place["config"]["features"]])]
    else:
        replay = report["historical_replays"][str(year)]["candidates"]
        picked = [(replay[adopted["id"]], None), (_old_trial_2024() if year == 2024 else previous["replay"], None),
                  (replay[place["id"]], None)]
    calibration, held, temperatures, sources, specs = [], [], [], {}, []
    for slot, (trial, columns) in enumerate(picked):
        folder = Path(trial["fit"])
        path = _stored(folder, trial, year)
        stored = folder / "model-inputs.json"
        if year == 2026 and slot == 0:
            release = _sealed(active_path, "release_sha")
            path = active_path.with_name("model.txt")
            stored = active_path.with_name("model-inputs.json")
            RANK.require(common.file_sha(path) == release["files"][path.name]
                         and common.file_sha(stored) == release["files"][stored.name],
                         "CALIBRATION_DEPLOYED_BYTES_CHANGED")
        if columns is None:
            spec = common.read(stored)
            sources[str(stored)] = common.file_sha(stored)
        else:
            maps, observed = category_maps(fit_rows, RANK.CATEGORICAL)
            temp = trial.get("temperatures")
            spec = {"numeric": columns, "categorical": RANK.CATEGORICAL,
                    "cat_maps": maps, "observed_categories": observed,
                    "temperatures": temp if temp is not None else [trial["temperature"]]*3,
                    "reference_offset": BASE_OFFSET if slot != 1 else 0}
        model = lgb.Booster(model_file=str(path))
        RANK.require(model.feature_name() == spec["numeric"] + spec["categorical"],
                     "CALIBRATION_SOURCE_FEATURE_ORDER_DIFFERS")
        temps = spec.get("temperatures") or [spec["temperature"]] * 3
        temperatures.append(temps)
        sources[str(path)] = common.file_sha(path)
        specs.append((path, spec))
        for frame, output in ((tune, calibration), (test, held)):
            raw = model.predict(design_matrix(frame, spec), raw_score=True, num_threads=1)
            score = raw + (refine._offset(frame) if spec.get("reference_offset", 0) else 0)
            probs = refine._marginals(score, refine.odds.sizes_from_ids(frame.race_id.to_numpy()), temps)
            if output is held:
                RANK.require(hashlib.sha256(probs.tobytes()).hexdigest() == trial["prediction_values_sha256"],
                             "CALIBRATION_CONTROL_REPLAY_DIFFERS")
            output.append(raw if slot == 0 else probs)
    args = lambda row, pack: Batch(row, pack[0], temperatures[0], pack[1], pack[2])
    return args(tune, calibration), args(test, held), sources, specs


def _fit_slopes(scores, layout, temps, method, center, penalty):
    counts, starts, conditions = layout
    center = np.array(center, dtype=float)
    if method == "shared":
        stages = [tuple(range(3))]
    elif method == "late_only":
        stages = [(1,), (2,)]
    else:
        stages = [(0,), (1,), (2,)]
    output = center.copy()
    for group in stages:
        anchor = float(center[group[0]])
        def loss(value):
            nlls = []
            for stage in group:
                risk, winner = conditions[stage]
                p = RANK._stage_prob(scores * value / temps[stage], risk, counts, starts)
                nlls.append(-np.log(np.maximum(p[winner], 1e-15)).sum())
            return float(np.mean(nlls)) + penalty * (value - anchor)**2 / 2
        fit = minimize_scalar(loss, bounds=(.50, 1.60), method="bounded", options={"xatol": 1e-5})
        RANK.require(fit.success and np.isfinite(fit.fun), "CONDITIONAL_CALIBRATION_FAILED")
        output[list(group)] = fit.x
    return output.tolist()


def _slopes(tune, regime, coefficient, method):
    data = tune.scores(coefficient)
    if method == "blend_previous":
        return {"global": [1., 1., 1.]}
    family = "stage" if method == "stage_blend_place" else method
    penalty = 650 if family == "stage_tight" else 180
    idx, _, layout = tune.parts("all", train=True)["all"]
    global_fit = _fit_slopes(data[idx], layout, tune.temperatures, family, [1., 1., 1.], penalty)
    output = {"global": global_fit}
    if regime != "all":
        for name, (idx, sizes, layout) in tune.parts(regime, train=True).items():
            if len(sizes) >= MIN_RACES:
                output[name] = _fit_slopes(data[idx], layout, tune.temperatures, family, global_fit, penalty)
    return output


def _blend_weight(base, alternative, labels, sizes, anchor, penalty):
    # Per-race Brier for 1/2/3 finish events. HJC belongs only to held-out scoring.
    direction = alternative - base
    weight = np.repeat(10 / sizes, sizes)[:, None]
    numerator = np.sum(weight * direction * (labels - base)) + penalty * anchor
    denominator = np.sum(weight * direction**2) + penalty
    return float(np.clip(numerator / denominator, 0, .75))


def _other(batch, method):
    return batch.previous if method == "blend_previous" else batch.alternative


def _fit(candidate, tune):
    regime, coefficient, method = (candidate[k] for k in ("regime", "reference_coefficient", "method"))
    slopes = _slopes(tune, regime, coefficient, method)
    weights = {}
    if method.startswith("blend") or method == "stage_blend_place":
        probabilities = tune.probabilities(coefficient, regime, slopes)
        other = _other(tune, method)
        labels = tune.rows[["win", "top2", "top3"]].to_numpy(float)
        baseline = _blend_weight(probabilities, other, labels, tune.sizes, 0, 1)
        weights["global"] = baseline
        if regime != "all":
            for name, (idx, sizes, _) in tune.parts(regime, train=False).items():
                if len(sizes) >= MIN_RACES:
                    weights[name] = _blend_weight(probabilities[idx], other[idx], labels[idx], sizes, baseline, 1)
    return {"slopes": slopes, "weights": weights}


def _predict(candidate, parameters, batch):
    regime = candidate["regime"]
    values = batch.probabilities(candidate["reference_coefficient"], regime, parameters["slopes"])
    weights = parameters["weights"]
    if not weights:
        return values
    other = _other(batch, candidate["method"])
    out = values.copy()
    for key, (idx, _, _) in batch.parts(regime, train=False).items():
        fraction = weights.get(key, weights["global"])
        if fraction:
            out[idx] = (1-fraction)*values[idx] + fraction*other[idx]
    return out


def _recipes():
    trials = [{"regime": group, "reference_coefficient": coefficient, "method": method}
              for group, coefficient, method in itertools.product(REGIMES, OFFSETS, METHODS)]
    result = [{**r, "id": identity_sha(r)} for r in trials]
    RANK.require(len({r["id"] for r in result}) == 300, "CALIBRATION_RECIPE_COUNT_INVALID")
    return result


def _morning_batch(specs):
    d = PRIOR / "morning-replay"
    manifest = _sealed(d / "morning-inputs.json", "morning_sha")
    frames = {name: RANK._read(d / "morning-inputs.json", child, None)
              for name, child in manifest["files"].items()}
    rows, target = frames["morning-features.parquet"], frames["morning-targets.parquet"]
    raw, prices = [], []
    sizes = refine.odds.sizes_from_ids(rows.race_id.to_numpy())
    for path, spec in specs:
        booster = lgb.Booster(model_file=str(path))
        scores = booster.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
        raw.append(scores)
        score = scores + (refine._offset(rows) if spec.get("reference_offset", 0) else 0)
        prices.append(refine._marginals(score, sizes, spec.get("temperatures") or [spec["temperature"]]*3))
    active_temps = specs[0][1]["temperatures"]
    return Batch(rows, raw[0], active_temps, prices[1], prices[2]), target


def _select(results, baseline):
    reports = {}
    for k in ("winner_nll", "place_brier", "top2_brier"):
        choices = sorted(results, key=lambda r: (r["metrics"][k], r["recipe"]["id"]))
        eligible = [r for r in choices if r["metrics"][k] < baseline[k]
                    and all(r["metrics"][other] <= baseline[other] + GUARDS[other]
                            for other in GUARDS if other != k)]
        if eligible:
            reports[k] = eligible[0]["recipe"]
    return reports


def _subgroups(batch, prediction):
    incumbent = batch.base()
    metrics = {}
    for regime in ("surface", "field", "debut", "early_data"):
        metrics[regime] = {}
        for name, (indices, sizes, _) in batch.parts(regime, train=False).items():
            labels = refine.prev._fast_layout(batch.rows.iloc[indices])
            metrics[regime][name] = {
                "races": len(sizes), "incumbent": refine.prev._scores(incumbent[indices], labels),
                "candidate": refine.prev._scores(prediction[indices], labels),
            }
    return metrics


def run(output):
    store = ArtifactStore(output.resolve())
    report = _sealed(PRIOR / "report.json", "report_sha")
    original = _sealed(EARLIER / "report.json", "report_sha")
    active = serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    active_path = serving.refined_release_path(ROOT)
    adopted = _sealed(active_path, "release_sha")
    RANK.require(active["release_sha"] == adopted["release_sha"]
                 and adopted["recipe"] == report["selected"]["winner_nll"]["id"]
                 and adopted["search_report_sha"] == report["report_sha"], "CALIBRATION_BASE_IS_NOT_ACTIVE")
    data_path = PRIOR / "features.parquet"
    prior = _sealed(PRIOR / "registration.json", "registration_sha")
    RANK.require(common.file_sha(data_path) == prior["sources"][str(data_path)],
                 "CALIBRATION_HISTORICAL_FEATURES_CHANGED")
    data = pd.read_parquet(data_path)
    previous = original["best_by_target"]["place_brier"]
    tune, test, pinned, _ = _models(data, DEV, report, previous, active_path)
    labels = refine.prev._fast_layout(test.rows)
    baseline = refine.prev._scores(test.base(), labels)
    reg = common.seal({
        "active": active, "baseline": baseline, "development_year": DEV, "replay_years": YEARS,
        "within_race_probabilities": "stage-conditional joint fit; one mixture weight for the whole race",
        "selection": "2025 improvement on primary metric and three-head guards; max one winner per metric",
        "sources": {**pinned, **{str(p): common.file_sha(p) for p in [
            Path(__file__), Path(refine.__file__), PRIOR / "report.json", data_path, active_path,
            EARLIER / "report.json", PRIOR / "morning-replay/morning-inputs.json",
        ]}},
        "reference_coefficients": OFFSETS, "regimes": REGIMES, "methods": METHODS,
        "minimum_condition_races": MIN_RACES, "guards": GUARDS,
        "uses_same_day_jra_odds": False, "new_lightgbm_fits": 0, "payout_data": "held out scoring only",
    }, "registration_sha")
    store.write_json("registration.json", reg)
    trials = _recipes()
    store.write_json("proposals.json", trials)
    print("REGISTERED", len(trials), baseline, flush=True)
    results = []
    for start in range(0, len(trials), 30):
        for recipe in trials[start:start+30]:
            parameters = _fit(recipe, tune)
            forecasts = _predict(recipe, parameters, test)
            results.append({"recipe": recipe, "calibration": parameters,
                            "metrics": refine.prev._scores(forecasts, labels),
                            "prediction_sha": hashlib.sha256(forecasts.tobytes()).hexdigest()})
        store.write_json(f"batches/{start:03d}.json", results[start:])
        print(f"DEVELOPMENT {len(results)}/300", flush=True)
    RANK.require(len(results) == 300, "CALIBRATION_SEARCH_INCOMPLETE")
    chosen = _select(results, baseline)
    store.write_json("all-300-results.json", results)
    store.write_json("frozen-finalists.json", chosen)
    replay, morning_replay = {}, {}
    unique = {r["id"]: r for r in chosen.values()}
    for year in YEARS:
        tune, test, _, specs = _models(data, year, report, previous, active_path)
        selected = {}
        base_frame = test.predict_frame(test.base())
        if year == 2026:
            morning, target = _morning_batch(specs)
            def align(frame):
                joined = target[KEYS].merge(morning.predict_frame(frame), on=KEYS, how="left", validate="one_to_one")
                joined[KEYS] = joined[KEYS].astype(target[KEYS].dtypes.to_dict())
                return joined
            morning_base = align(morning.base())
        for key, recipe in unique.items():
            params = _fit(recipe, tune)
            pred = _predict(recipe, params, test)
            selected[key] = {**refine._summarize(test.rows, base_frame, test.predict_frame(pred)),
                             "parameters": params, "conditions": _subgroups(test, pred)}
            path = store.write_parquet(f"replay/{year}/{key}.parquet", test.predict_frame(pred))
            selected[key]["predictions_sha"] = common.file_sha(path)
            if year == 2026:
                morning_replay[key] = refine._summarize(target, morning_base, align(_predict(recipe, params, morning)))
        replay[str(year)] = {"races": len(test.sizes), "rows": len(test.rows), "candidates": selected}
    result = common.seal({
        "registration_sha": reg["registration_sha"], "completed": len(results),
        "unique_prediction_outputs": len({r["prediction_sha"] for r in results}),
        "new_lightgbm_fits": 0, "development_baseline": baseline,
        "development_races": len(labels[0]), "selected": chosen,
        "better_than_baseline": {k: sum(r["metrics"][k] < baseline[k] for r in results) for k in TARGETS},
        "top_five_development": {k: sorted(results, key=lambda r: r["metrics"][k])[:5] for k in TARGETS},
        "historical_replays": replay, "morning_replay_races": 99, "morning_replay": morning_replay,
        "future_holdout_available": False,
    }, "report_sha")
    print(store.write_json("report.json", result), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args().output)


if __name__ == "__main__":
    main()
