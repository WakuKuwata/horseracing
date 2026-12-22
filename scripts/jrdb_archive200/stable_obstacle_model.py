"""Train and prepare the separate JRDB obstacle Plackett–Luce release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
import hashlib
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import morning_model as ranking
from . import no_current_odds_search as labels
from . import refine_stable_search as v7
from . import stable_accuracy_search as evaluation
from . import stable_obstacle_features as inputs
from .stable_v7_roi import _resample

ROOT = common.ROOT
MODEL = "jrdb-stable-pl-obstacle-v1"
KEYS = ranking.KEYS
ARTIFACTS = ("model.txt", "model-inputs.json", "history.parquet", "evaluation.json")
DEVELOPMENT = (2021, 2022, 2023)
CONFIRMATION = (2024, 2025, 2026)
METRICS = ("winner_nll", "top2_brier", "place_brier")


def _read(path, key):
    return common.sealed(common.read(path), key)


def _manifest_file(folder, manifest, name):
    ref = manifest["files"][name]
    path = Path(folder).resolve() / name
    sha = ref if isinstance(ref, str) else ref["sha256"]
    common.require(
        (isinstance(ref, str) or ref["path"] == name) and common.file_sha(path) == sha,
        "OBSTACLE_DATASET_BYTES_CHANGED",
    )
    return path


def _dataset_rows(folder, manifest, *, morning=False):
    prefix = "morning-" if morning else ""
    x = pd.read_parquet(_manifest_file(folder, manifest, prefix + "features.parquet"))
    y = pd.read_parquet(_manifest_file(folder, manifest, prefix + "labels.parquet"))
    common.require(
        not x.duplicated(KEYS).any()
        and not y.duplicated(KEYS).any()
        and set(inputs.FEATURES).isdisjoint(y.columns),
        "OBSTACLE_DATASET_KEYS_OR_SCHEMA",
    )
    frame = x.merge(y, on=KEYS, how="inner", validate="one_to_one")
    eligible = frame.loc[frame.training_eligible.fillna(False)].sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable"
    ).reset_index(drop=True)
    if not morning:
        common.require(len(frame) == len(x) == len(y), "OBSTACLE_TRAIN_KEYS_DIFFER")
    if len(eligible):
        labels._fast_layout(eligible)
        ranking._stage_layout(eligible)
        fields = frame.groupby("race_id").size()
        common.require(
            eligible.groupby("race_id").size().eq(fields.loc[eligible.race_id.unique()]).all(),
            "OBSTACLE_INCOMPLETE_LABEL_FIELD",
        )
    return eligible, x


def _rules():
    return [
        {"window": window, "leaves": leaves, "trees": trees, "stage_weights": weight}
        for window, (leaves, trees), weight in product(
            ("all", "recent"), ((7, 55), (13, 100)), ((1.0, 1.0, 1.0), (1.5, 1.0, 1.0)),
        )
    ]


def _matrix(rows, columns):
    a = rows[list(columns)].apply(pd.to_numeric, errors="raise").to_numpy(
        dtype=np.float32, na_value=np.nan,
    )
    common.require(not np.isinf(a).any(), "OBSTACLE_FEATURE_NONFINITE")
    return np.asfortranarray(a)


def _probabilities(model, rows, spec):
    group = ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    raw = model.predict(_matrix(rows, spec["numeric"]), raw_score=True, num_threads=1)
    p = v7._marginals(raw, group, spec["temperatures"])
    starts = np.r_[0, group.cumsum()[:-1]]
    common.require(
        np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        and (np.diff(p, axis=1) >= -1e-12).all()
        and np.allclose(np.add.reduceat(p, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0),
        "OBSTACLE_INVALID_PROBABILITY_MASSES",
    )
    return p


def _model(train, tune, recipe, numeric):
    common.require(
        len(train) > 0 and len(tune) > 0 and train.race_date.max() < tune.race_date.min(),
        "OBSTACLE_TRAIN_CALIBRATION_ORDER",
    )
    ranks, sizes, starts, stages = ranking._stage_layout(train)
    weights = np.asarray(recipe["stage_weights"], dtype=float)
    weights /= weights.sum()

    def objective(score, source):
        common.require(np.array_equal(source.get_label(), ranks), "OBSTACLE_PL_LABEL_ORDER")
        g = np.zeros_like(score)
        h = np.zeros_like(score)
        for (risk, observed), weight in zip(stages, weights, strict=True):
            probability = ranking._stage_prob(score, risk, sizes, starts)
            g += weight * (probability - observed)
            h += weight * probability * (1 - probability)
        return g, np.maximum(h, ranking.race.PROFILE["hessian_floor"])

    estimator = lgb.train(
        {
            **ranking.PARAMS,
            "objective": objective, "num_leaves": recipe["leaves"],
            "min_data_in_leaf": 55, "lambda_l2": 10.0,
        },
        lgb.Dataset(_matrix(train, numeric), label=ranks, feature_name=list(numeric)),
        num_boost_round=recipe["trees"],
    )
    score = estimator.predict(_matrix(tune, numeric), raw_score=True, num_threads=1)
    temperatures = v7._temperatures(score, tune, "shared")
    spec = {"numeric": list(numeric), "temperatures": temperatures, "objective": "top-three-plackett-luce"}
    return estimator, spec


def _training(rows, holdout_year, as_of, window):
    before = (as_of - timedelta(days=8)).isoformat()
    bound = rows.race_date.le(before)
    years = rows.race_date.str[:4].astype(int)
    left = holdout_year - 10 if window == "recent" else 2007
    train = rows.loc[bound & years.between(left, holdout_year - 2)].reset_index(drop=True)
    tune = rows.loc[bound & years.eq(holdout_year - 1)].reset_index(drop=True)
    return train, tune


def _control(tune, test):
    # Regularize three past obstacle starts toward observed flat results or a neutral prior.
    def scores(frame):
        exposure = frame.jump_starts.fillna(0).clip(0, 3).astype(float)
        hurdle = frame.jump_top3_rate3.fillna(0.25).astype(float)
        flat = frame.flat_top3_rate3.fillna(0.25).astype(float)
        rate = ((exposure * hurdle + 2 * flat) / (exposure + 2)).clip(0.05, 0.95)
        return np.log(rate / (1 - rate)).to_numpy(dtype=float)

    t, x = scores(tune), scores(test)
    if np.max(np.abs(t), initial=0) <= 1e-12:
        return _uniform(test)
    temp = v7._temperatures(t, tune, "shared")
    return v7._marginals(x, ranking.race.sizes_from_ids(test.race_id.to_numpy()), temp)


def _uniform(rows):
    sizes = ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    return np.arange(1, 4)[None, :] / np.repeat(sizes, sizes)[:, None]


def _quality(rows, candidate, controls):
    layout = labels._fast_layout(rows)
    starts = np.r_[0, layout[0].cumsum()[:-1]]
    days = rows.race_date.to_numpy()[starts]
    events = {
        k: evaluation._events(rows, p, layout)
        for k, p in {"candidate": candidate, **controls}.items()
    }
    metrics = {
        key: {m: float(value.sum() / count.sum()) if count.sum() else None
              for m, (value, count) in field.items()}
        for key, field in events.items()
    }
    _, day_index = np.unique(days, return_inverse=True)
    bounds = {}
    for key in controls:
        bounds[key] = {}
        for metric in METRICS:
            values, count = events["candidate"][metric]
            other, matching = events[key][metric]
            common.require(np.array_equal(count, matching), "OBSTACLE_EVALUATION_ROSTER")
            bounds[key][metric] = _resample(
                np.bincount(day_index, weights=values - other), np.bincount(day_index, weights=count),
            )
    _, win, top2, place, index, slots = layout
    prior = rows.jump_starts.fillna(0).to_numpy(float)
    evaluated = {}
    for scope, take in (("no_verified_jump_history", prior == 0), ("experienced", prior > 0)):
        paid = take[index]
        evaluated[scope] = {
            "runners": int(take.sum()),
            "predicted_wins": float(candidate[take, 0].sum()),
            "observed_wins": int(win[take].sum()),
            "top2_brier": float(np.square(candidate[take, 1] - top2[take]).mean()) if take.any() else None,
            "place_brier": float(np.square(candidate[index[paid], slots[paid]] - place[paid]).mean()) if paid.any() else None,
        }
    return {
        "races": len(starts), "runners": len(rows), "days": len(np.unique(days)),
        "paid_place_runners": len(layout[4]), "metrics": metrics,
        "paired_day95": bounds, "history_groups": evaluated,
    }


def _stage(rows, year, recipe):
    test = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(drop=True)
    train, tune = _training(rows, year, date.fromisoformat(test.race_date.min()), recipe["window"])
    model, spec = _model(train, tune, recipe, inputs.FEATURES)
    prediction = _probabilities(model, test, spec)
    controls = {"uniform": _uniform(test), "simple_history": _control(tune, test)}
    result = _quality(test, prediction, controls)
    result.update({
        "train_last": train.race_date.max(), "calibration_last": tune.race_date.max(),
        "eval_first": test.race_date.min(), "temperatures": spec["temperatures"],
    })
    return result, test, prediction, controls


def _candidate_order(periods):
    delta = [
        results["metrics"]["candidate"][m] / results["metrics"]["simple_history"][m] - 1
        for results in periods.values() for m in METRICS
    ]
    return max(delta), sum(delta)


def _fit_final(rows, effective, recipe):
    # Preserve a complete recent season for calibration, plus the completed current-year archive.
    holdout = effective.year + 1
    train, tune = _training(rows, holdout, effective, recipe["window"])
    model, spec = _model(train, tune, recipe, inputs.FEATURES)
    return model, spec, train, tune


def train(dataset, output, effective):
    recent = datetime.now(UTC).astimezone(serving.JST).date()
    common.require(effective.year >= 2026, "OBSTACLE_EFFECTIVE_YEAR_INVALID")
    manifest = _read(dataset / "manifest.json", "manifest_sha")
    history_path = _manifest_file(dataset, manifest, "history.parquet")
    rows, _ = _dataset_rows(dataset, manifest)
    common.require(len(rows) > 0, "OBSTACLE_NO_TRAINABLE_FIELDS")
    store = ArtifactStore(output.resolve())
    codes = {str(Path(f).relative_to(ROOT)): common.file_sha(Path(f))
             for f in (__file__, inputs.__file__, ranking.__file__, v7.__file__)}
    registration = common.seal({
        "source_manifest_sha": manifest["manifest_sha"], "features": list(inputs.FEATURES),
        "development": list(DEVELOPMENT), "confirmation": list(CONFIRMATION), "rules": _rules(),
        "as_of": "Historical inputs reconstructed; prior states use formal results with lag. Fold model/calibration end at least eight days before the first held-out race.",
        "ranking": "Plackett-Luce top three with uniform and simple jump/flat history baselines, official place depth in reporting.",
        "selection": "Minimize worst relative proper-loss difference against simple baseline on 2021–23, then sum relative losses. Freeze before 2024–26.",
        "release_quality": "Require lower pooled holdout losses than uniform and simple history for win/top2/paid place, plus lower all three losses than uniform in every holdout year.",
        "target_race_odds_feature": False, "code_sha": codes,
    }, "registration_sha")
    store.write_json("registration.json", registration)
    board = {}
    for recipe in _rules():
        board[common.digest(recipe)] = {
            "recipe": recipe, "folds": {str(y): _stage(rows, y, recipe)[0] for y in DEVELOPMENT},
        }
    store.write_json("development.json", board)
    selected = min(board, key=lambda k: (*_candidate_order(board[k]["folds"]), k))
    recipe = board[selected]["recipe"]
    selection = common.seal({
        "registration_sha": registration["registration_sha"], "candidate": selected, "recipe": recipe,
    }, "selection_sha")
    store.write_json("selection.json", selection)
    folds, parts, predictions, controls = {}, [], [], {"uniform": [], "simple_history": []}
    for year in CONFIRMATION:
        print("障害", year, "frozen evaluation", flush=True)
        fold, test, pred, comparison = _stage(rows, year, recipe)
        folds[str(year)] = fold
        parts.append(test)
        predictions.append(pred)
        for key, value in comparison.items():
            controls[key].append(value)
    pooled = _quality(
        pd.concat(parts, ignore_index=True), np.concatenate(predictions),
        {k: np.concatenate(v) for k, v in controls.items()},
    )
    approved = all(
        pooled["metrics"]["candidate"][m] < pooled["metrics"][k][m]
        for k in controls for m in METRICS
    ) and all(v["metrics"]["candidate"][m] < v["metrics"]["uniform"][m] for v in folds.values() for m in METRICS)
    estimator, spec, fit, calibration = _fit_final(rows, effective, recipe)
    observed, original = _dataset_rows(dataset, manifest, morning=True)
    original = original.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    artifact = estimator.model_to_string()
    restored = lgb.Booster(model_str=artifact)
    file_proof = {}
    if len(original):
        common.require(
            calibration.race_date.max() < original.race_date.min()
            and np.array_equal(_probabilities(estimator, original, spec), _probabilities(restored, original, spec)),
            "OBSTACLE_ORIGINAL_MORNING_RELOAD",
        )
        values = _probabilities(restored, original, spec)
        file_proof["original_morning"] = {
            "races": original.race_id.nunique(), "runners": len(original),
            "output_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "scored_races": observed.race_id.nunique(),
        }
        if len(observed):
            file_proof["original_morning"]["scored"] = _quality(
                observed, _probabilities(restored, observed, spec), {"uniform": _uniform(observed)},
            )
    evaluation_report = common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": selection["selection_sha"],
        "training_fit_last_day": fit.race_date.max(), "calibration_last_day": calibration.race_date.max(),
        "training_races": fit.race_id.nunique(), "calibration_races": calibration.race_id.nunique(),
        "approved": bool(approved), "holdouts": folds, "pooled": pooled, "morning": file_proof,
        "deployment_requested_date": effective.isoformat(), "completed_on": recent.isoformat(),
    }, "evaluation_sha")
    store.write_json("evaluation.json", evaluation_report)
    if not approved:
        return store.root / "evaluation.json"
    store.write_bytes("model.txt", artifact.encode())
    store.write_json("model-inputs.json", spec)
    store.write_bytes("history.parquet", history_path.read_bytes())
    return store.write_json("manifest.json", common.seal({
        "model": MODEL, "track_code": 3, "model_year": effective.year, "source": "jrdb",
        "recipe": recipe, "evaluation_sha": evaluation_report["evaluation_sha"],
        "data_sha": manifest["manifest_sha"], "same_day_win_or_place_odds": False,
        "files": {k: common.file_sha(store.root / k) for k in ARTIFACTS},
        "training_cutoff": calibration.race_date.max(),
        "archive_ready_at": manifest["archive_ready_at"],
        "code_sha": codes,
    }, "release_sha"))


def _verified_release(root, manifest):
    path = serving.obstacle_release_path(root)
    common.require(_read(path, "release_sha") == manifest, "OBSTACLE_RELEASE_BYTES_CHANGED")
    common.require(
        manifest["model"] == MODEL and manifest["track_code"] == 3 and manifest["source"] == "jrdb"
        and manifest["same_day_win_or_place_odds"] is False and set(manifest["files"]) == set(ARTIFACTS),
        "OBSTACLE_RELEASE_CONTRACT",
    )
    for name, sha in manifest["code_sha"].items():
        common.require(common.file_sha(ROOT / name) == sha, "OBSTACLE_RELEASE_CODE_CHANGED")
    return path.parent


def predict(root, release, rows, day, cutoff):
    """Return p(win, top-two, top-three) and auditable JRDB source references."""
    folder = _verified_release(root, release)
    common.require(
        cutoff.tzinfo is not None and cutoff.astimezone(serving.JST).date() == day and len(rows) > 0
        and (day - date.fromisoformat(release["training_cutoff"])).days >= 8
        and rows.track_code.eq(3).all() and rows.race_date.eq(day.isoformat()).all(),
        "OBSTACLE_PREDICTION_SCOPE",
    )
    spec = common.read(_manifest_file(folder, release, "model-inputs.json"))
    estimator = lgb.Booster(model_file=str(_manifest_file(folder, release, "model.txt")))
    common.require(
        spec["numeric"] == list(inputs.FEATURES)
        and spec["objective"] == "top-three-plackett-luce"
        and estimator.feature_name() == spec["numeric"]
        and len(spec["temperatures"]) == 3
        and all(np.isfinite(t) and t > 0 for t in spec["temperatures"]),
        "OBSTACLE_MODEL_INPUT_CHANGED",
    )
    path = _manifest_file(folder, release, "history.parquet")
    history, formal = inputs.production_history(
        root, day, cutoff, pd.read_parquet(path),
        archive_ready_at=datetime.fromisoformat(release["archive_ready_at"]),
    )
    feature_rows = inputs.project(rows, history)
    common.require(
        feature_rows[KEYS].equals(rows[KEYS].reset_index(drop=True)),
        "OBSTACLE_PROJECTED_ROSTER_CHANGED",
    )
    return _probabilities(estimator, feature_rows, spec), {
        "previous_runs_sha": release["files"]["history.parquet"],
        "recent_formal_sed": formal,
        "projector_sha": release["code_sha"][str(Path(inputs.__file__).relative_to(ROOT))],
    }


def activate(effective, *, root=ROOT, clock=lambda: datetime.now(UTC)):
    now = clock()
    release = _read(serving.obstacle_release_path(root), "release_sha")
    folder = _verified_release(root, release)
    report = _read(_manifest_file(folder, release, "evaluation.json"), "evaluation_sha")
    common.require(
        report["evaluation_sha"] == release["evaluation_sha"] and report["approved"]
        and report["deployment_requested_date"] == effective.isoformat(),
        "OBSTACLE_ACTIVATION_SCOPE",
    )
    for name in ARTIFACTS:
        _manifest_file(folder, release, name)
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        existing = serving.obstacle_activation(root, now=now)
        if existing is not None:
            common.require(
                existing["effective_date"] == effective.isoformat() and existing["release_sha"] == release["release_sha"],
                "OBSTACLE_EXISTING_RELEASE_DIFFERS",
            )
            return serving.obstacle_activation_path(root)
        common.require(effective > now.astimezone(serving.JST).date(), "OBSTACLE_EFFECTIVE_DATE_IN_PAST")
        active = common.seal({
            "model_version": MODEL, "track_code": 3, "release_sha": release["release_sha"],
            "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }, "active_sha")
        return common.write(serving.obstacle_activation_path(root), active, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--effective-date", type=date.fromisoformat, required=True)
    act = modes.add_parser("activate")
    act.add_argument("--effective-date", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    print(train(args.dataset, args.output, args.effective_date) if args.mode == "train" else activate(args.effective_date))
