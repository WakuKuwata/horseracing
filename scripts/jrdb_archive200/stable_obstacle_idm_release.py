"""Package and apply the frozen JRDB IDM and obstacle-experience release."""

from __future__ import annotations

import argparse
from datetime import date, datetime
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_obstacle_model as v1

ROOT, common, serving = v1.ROOT, v1.common, v1.serving
MODEL = "jrdb-stable-pl-obstacle-idm-v2"
FAMILY = "idm_by_exposure"
C7_SHARE = 0.75
IDM_PENALTY = 0.025
FILES = ("coefficients.json", "evaluation.json", "morning-predictions.parquet")
FEATURES = ("idm", "jump_starts")


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _runtime_files():
    paths = (__file__, v1.__file__, v1.inputs.__file__, v1.ranking.__file__, v1.v7.__file__)
    return {str(Path(f).resolve().relative_to(ROOT)): Path(f) for f in paths}


def _validate_coefficients(c7, idm):
    c7, idm = np.asarray(c7, dtype=float), np.asarray(idm, dtype=float)
    common.require(c7.shape == (5, 4) and idm.shape == (6, 4) and np.isfinite(c7).all()
                   and np.isfinite(idm).all(), "OBSTACLE_IDM_COEFFICIENT_CONTRACT")
    return c7, idm


def verify_release(root, release, *, directory=None):
    """Load coefficients only after checking both manifests and the pinned source."""
    path = Path(directory) / "manifest.json" if directory is not None else release_path(root)
    common.require(v1._read(path, "release_sha") == release, "OBSTACLE_IDM_RELEASE_CHANGED")
    files = _runtime_files()
    common.require(release["model"] == MODEL and release["track_code"] == 3
                   and release["source"] == "jrdb" and release["features"] == list(FEATURES)
                   and release["recipe"] == FAMILY and release["target_market_prices_used"] is False
                   and set(release["files"]) == set(FILES) and set(release["code_sha"]) == set(files),
                   "OBSTACLE_IDM_RELEASE_CONTRACT")
    for name, source in files.items():
        common.require(common.file_sha(source) == release["code_sha"][name], "OBSTACLE_IDM_CODE_CHANGED")
    coefficients = common.read(v1._manifest_file(path.parent, release, "coefficients.json"))
    evidence = v1._read(v1._manifest_file(path.parent, release, "evaluation.json"), "evaluation_sha")
    base = v1._read(serving.obstacle_release_path(root), "release_sha")
    v1._verified_release(root, base)
    common.require(evidence["evaluation_sha"] == release["evaluation_sha"] and evidence["approved"] is True
                   and evidence["base_release_sha"] == release["base_release_sha"] == base["release_sha"]
                   and coefficients["experience_share"] == C7_SHARE and coefficients["recipe"] == FAMILY
                   and release["model_year"] == base["model_year"]
                   and release["training_cutoff"] == base["training_cutoff"],
                   "OBSTACLE_IDM_BASE_RELEASE_CHANGED")
    c7, idm = _validate_coefficients(coefficients["experience"], coefficients["idm"])
    return base, c7, idm


def _valid_forecast(p):
    return (p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all() and (p >= 0).all()
            and (p <= 1).all() and (np.diff(p, axis=1) >= 0).all()
            and np.allclose(p.sum(axis=0), [1, 2, 3], rtol=0, atol=1e-9))


def _balanced(p, shift):
    """Scale the four exclusive rank masses to their field totals."""
    n = 3 if len(p) == 3 else 4
    required = np.array([1, 1, 1, len(p) - 3])[:n]
    mass = np.diff(np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        mass = np.maximum(mass[:, :n], 1e-14) * np.exp(shift[:, :n])
        for _ in range(200):
            mass /= mass.sum(axis=1, keepdims=True)
            mass *= required / mass.sum(axis=0)
            error = np.max(np.abs(mass.sum(axis=1) - 1))
            if not np.isfinite(error):
                return None
            if error < 1e-12:
                break
    if error >= 1e-10:
        return None
    p = np.cumsum(mass, axis=1)[:, :3].clip(0, 1)
    return p if _valid_forecast(p) else None


def _experience_matrix(starts, p):
    novice = starts == 0
    limited = (starts >= 1) & (starts <= 2)
    strength = np.log(np.maximum(p[:, 0] * len(p), 1e-8)).clip(-3, 3)
    x = np.column_stack([novice, limited, np.minimum(np.log1p(starts) / 3, 1),
                         strength * novice, strength * limited])
    return np.clip(x - x.mean(axis=0), -4, 4)


def _idm_matrix(idm, starts):
    relative = np.clip((idm - idm.mean()) / 4, -4, 4)
    rank = pd.Series(idm).rank(pct=True).to_numpy() - 0.5
    x = np.column_stack([relative, rank, np.ones(len(idm))])
    z = np.column_stack([x, x * (starts <= 2)[:, None]])
    return z - z.mean(axis=0)


def _overlays(base, idm, starts, c7_coefficients, idm_coefficients):
    updated = _balanced(base, _experience_matrix(starts, base) @ c7_coefficients)
    if updated is None:
        return None, None
    c7 = base + C7_SHARE * (updated - base)
    if not _valid_forecast(c7):
        return None, None
    return c7, _balanced(c7, _idm_matrix(idm, starts) @ idm_coefficients)


def apply(rows, baseline_p, card_idm, c7_coefficients, idm_coefficients):
    """Return the overlay and identify fields served by the byte-exact v1 fallback."""
    c7_coefficients, idm_coefficients = _validate_coefficients(c7_coefficients, idm_coefficients)
    baseline_p = np.asarray(baseline_p, dtype=float)
    idm = pd.to_numeric(pd.Series(card_idm), errors="coerce").to_numpy(float, na_value=np.nan)
    starts = pd.to_numeric(rows["jump_starts"], errors="coerce").to_numpy(float, na_value=np.nan)
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(baseline_p.shape == (len(rows), 3) and idm.shape == (len(rows),) and (sizes >= 3).all()
                   and not rows[v1.KEYS].duplicated().any()
                   and np.array_equal(rows.field_size.to_numpy(dtype=int), np.repeat(sizes, sizes)),
                   "OBSTACLE_IDM_BAD_ROSTER")
    values, fallback = baseline_p.copy(), {}
    boundaries = np.r_[0, sizes.cumsum()]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        runners = slice(left, right)
        race = str(rows.race_id.iloc[left])
        base, field_idm, field_starts = baseline_p[runners], idm[runners], starts[runners]
        common.require(_valid_forecast(base), "OBSTACLE_IDM_BAD_BASE_PROBABILITY")
        # KYI's unsigned ZZ9.9 is the only accepted source for this index.
        if not (np.isfinite(field_idm) & (field_idm > 0) & (field_idm <= 999.9)).all():
            fallback[race] = "OBSTACLE_IDM_UNAVAILABLE"
            continue
        if not (np.isfinite(field_starts) & (field_starts >= 0)
                & (field_starts == np.floor(field_starts))).all():
            fallback[race] = "OBSTACLE_EXPERIENCE_UNAVAILABLE"
            continue
        _, updated = _overlays(base, field_idm, field_starts, c7_coefficients, idm_coefficients)
        if updated is None:
            fallback[race] = "OBSTACLE_IDM_ADJUSTMENT_INVALID"
        else:
            values[runners] = updated
    return values, fallback


def _base_prediction(root, release, rows, day, cutoff):
    """Use v1's signed projection once and retain the features needed by the overlay."""
    folder = v1._verified_release(root, release)
    common.require(cutoff.tzinfo is not None and cutoff.astimezone(serving.JST).date() == day and len(rows) > 0
                   and (day - date.fromisoformat(release["training_cutoff"])).days >= 8
                   and rows.track_code.eq(3).all() and rows.race_date.eq(day.isoformat()).all(),
                   "OBSTACLE_PREDICTION_SCOPE")
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    estimator = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    common.require(spec["numeric"] == list(v1.inputs.FEATURES)
                   and spec["objective"] == "top-three-plackett-luce"
                   and estimator.feature_name() == spec["numeric"] and len(spec["temperatures"]) == 3
                   and all(np.isfinite(t) and t > 0 for t in spec["temperatures"]),
                   "OBSTACLE_MODEL_INPUT_CHANGED")
    history, formal = v1.inputs.production_history(
        root, day, cutoff, pd.read_parquet(v1._manifest_file(folder, release, "history.parquet")),
        archive_ready_at=datetime.fromisoformat(release["archive_ready_at"]),
    )
    features = v1.inputs.project(rows, history)
    common.require(features[v1.KEYS].equals(rows[v1.KEYS].reset_index(drop=True)),
                   "OBSTACLE_PROJECTED_ROSTER_CHANGED")
    return features, v1._probabilities(estimator, features, spec), {
        "previous_runs_sha": release["files"]["history.parquet"], "recent_formal_sed": formal,
        "projector_sha": release["code_sha"][str(Path(v1.inputs.__file__).relative_to(ROOT))],
    }


def predict(root, release, rows, day, cutoff, *, directory=None, on_base=None):
    base, c7, idm = verify_release(root, release, directory=directory)
    features, baseline_p, proof = _base_prediction(root, base, rows, day, cutoff)
    if on_base is not None:
        on_base(baseline_p.copy(), proof.copy())
    values, fallback = apply(features, baseline_p, rows.get("idm", np.full(len(rows), np.nan)), c7, idm)
    return values, {**proof, "base_release_sha": base["release_sha"], "idm_input": "JRDB_KYI",
                    "fallback_races": fallback, "adjusted_races": int(features.race_id.nunique()) - len(fallback)}


def prepare(output):
    """Rebuild the frozen coefficient matrix and reproduce its recorded validation."""
    from threadpoolctl import threadpool_limits

    from . import stable_obstacle_shared_inputs_attribution as research

    with threadpool_limits(limits=1):
        return _prepare(output, research)


def _prepare(output, research):
    shared, reference, replay = research.shared, research.ref, research.replay
    pins = {}
    base, folder, evidence, dataset = reference._paths(pins)
    v1._verified_release(ROOT, base)
    c7_report, c7, experience = replay._recipe(pins)
    common.require(c7["share"] == C7_SHARE, "OBSTACLE_IDM_C7_SHARE_CHANGED")
    study = reference.ROOT / "stable-obstacle-shared-inputs-attribution-20261202-v1"
    registration = reference._read_input(study / "registration.json", "registration_sha", pins)
    observed = reference._read_input(study / "report.json", "report_sha", pins)
    common.require(registration["registration_sha"] == observed["registration_sha"]
                   and registration["use_current_market_prices"] is False,
                   "OBSTACLE_IDM_RESEARCH_CHANGED")
    for module in (research, shared):
        file = Path(module.__file__)
        replay._hashed(file, registration["source_pins"][str(file)], pins)
    cards, morning = shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(reference.DATA, dataset)
    rows = shared.attach(rows, cards)

    def vintage(year):
        return reference._historical(rows, base, evidence, year)[:2]

    training = [vintage(year) for year in reference.FIT_YEARS]
    train = pd.concat([x for x, _ in training], ignore_index=True)
    panel = reference._panel(train, np.concatenate([p for _, p in training]))
    matrix = research.matrix(panel, np.zeros((len(train), 8)), FAMILY)
    idm = reference.adjustment._fit(panel, matrix, 1 / panel.sizes[panel.races], IDM_PENALTY)
    experience, idm = _validate_coefficients(experience, idm)

    def validate(label, field, baseline):
        started = field.jump_starts.to_numpy(float, na_value=np.nan)
        ky = field.idm.to_numpy(float, na_value=np.nan)
        anchor = replay.apply_frozen_overlay(field, baseline, experience, C7_SHARE, "experience")
        values, fallback = apply(field, baseline, ky, experience, idm)
        common.require(not fallback, "OBSTACLE_IDM_REPLAY_FALLBACK_UNEXPECTED")
        baseline_panel = reference._panel(field, baseline)
        shift = research.matrix(baseline_panel, np.zeros((len(field), 8)), FAMILY) @ idm
        exact = reference.adjustment._anchor(baseline_panel, anchor)._balanced(shift)
        common.require(np.allclose(values, exact, rtol=0, atol=1e-12), "OBSTACLE_IDM_FORECAST_CHANGED")
        metrics = v1._quality(field, values, {"v1": baseline, "c7": anchor})
        saved = observed["reports"][label][FAMILY]["metrics"]
        common.require(all(abs(metrics["metrics"][k][m] - saved[k][m]) <= 1e-12
                           for k in ("v1", "c7", "candidate") for m in v1.METRICS),
                       "OBSTACLE_IDM_RESEARCH_REPLAY_CHANGED")
        common.require((started >= 0).all(), "OBSTACLE_IDM_REPLAY_INVALID_EXPERIENCE")
        return values, metrics

    holdouts = {}
    for year in reference.HOLDOUT_YEARS:
        _, holdouts[str(year)] = validate(str(year), *vintage(year))
    source = pd.read_parquet(v1._manifest_file(reference.DATA, dataset, "morning-features.parquet"))
    source = source.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    actual = shared.attach(source, morning)
    estimator = lgb.Booster(model_file=str(v1._manifest_file(folder, base, "model.txt")))
    spec = common.read(v1._manifest_file(folder, base, "model-inputs.json"))
    baseline = v1._probabilities(estimator, actual, spec)
    common.require(hashlib.sha256(baseline.tobytes()).hexdigest() ==
                   evidence["morning"]["original_morning"]["output_sha256"], "OBSTACLE_IDM_V1_AM_CHANGED")
    outcomes, settlement = replay._outcomes(dataset, pins)
    actual = actual.merge(outcomes, on=v1.KEYS, validate="one_to_one", sort=False)
    values, holdouts["morning"] = validate("morning", actual, baseline)
    without_idm, fallback = apply(actual, baseline, np.full(len(actual), np.nan), experience, idm)
    common.require(np.array_equal(without_idm, baseline) and set(fallback) == set(actual.race_id)
                   and actual.race_id.nunique() == 6 and len(actual) == 65, "OBSTACLE_IDM_AM_FALLBACK_CHANGED")
    common.require(all(item["metrics"]["candidate"][m] < item["metrics"][k][m]
                       for item in holdouts.values() for k in ("v1", "c7") for m in v1.METRICS),
                   "OBSTACLE_IDM_REPLAY_NOT_IMPROVED")
    store = ArtifactStore(Path(output).resolve())
    store.write_json("coefficients.json", {"recipe": FAMILY, "penalty": IDM_PENALTY,
                                           "experience_share": C7_SHARE, "experience": experience.tolist(),
                                           "idm": idm.tolist()})
    forecasts = actual[v1.KEYS].assign(**{
        f"{kind}_{head}": p[:, i]
        for kind, p in (("baseline", baseline), ("candidate", values))
        for i, head in enumerate(serving.PROBABILITIES)
    })
    store.write_parquet("morning-predictions.parquet", forecasts)
    report = common.seal({"approved": True, "base_release_sha": base["release_sha"],
                          "research_sha": observed["report_sha"], "experience_research_sha": c7_report["report_sha"],
                          "settlement_sha": settlement["manifest_sha"], "fit_years": list(reference.FIT_YEARS),
                          "holdouts": holdouts, "registered_research_reproduced": True,
                          "morning_missing_idm_exact_v1_fallback": True, "source_pins": pins}, "evaluation_sha")
    store.write_json("evaluation.json", report)
    return store.write_json("manifest.json", common.seal({
        "model": MODEL, "track_code": 3, "model_year": base["model_year"], "source": "jrdb",
        "recipe": FAMILY, "features": list(FEATURES), "target_market_prices_used": False,
        "base_release_sha": base["release_sha"], "training_cutoff": base["training_cutoff"],
        "evaluation_sha": report["evaluation_sha"],
        "code_sha": {name: common.file_sha(file) for name, file in _runtime_files().items()},
        "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
