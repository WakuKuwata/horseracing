"""Frozen clock inference and a one-time conversion of the research weights."""

from __future__ import annotations

import argparse
from functools import lru_cache
import io
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.special import expit

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.source_exclusive180.production import KEYS
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_race_probe190 import objective as O

BASE = C.ROOT / "artifacts/sk-10am-clock-residual-forward"
RESEARCH = C.ROOT / "artifacts/sk-10am-clock-residual204-20261124"
EXPORT = BASE / "clock-model.json"
WEIGHTS = BASE / "clock-weights.npz"
LAYERS = ("embedding.weight", "encoder.0.weight", "encoder.0.bias",
          "encoder.2.weight", "encoder.2.bias", "clock.weight", "clock.bias")
SEEDS = 1, 2, 3
MAX_CLOCK_ERROR = 1e-6
MAX_WIN_ERROR = 1e-7


def checked(ref):
    path = C.regular(ref["path"])
    C.require(C.file_sha(path) == ref["sha256"], "CLOCK_PIN_CHANGED")
    return path


def ref(path):
    return {"path": str(path), "sha256": C.file_sha(path)}


def load_json(ref):
    return C.read(checked(ref))


def center(values, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    means = np.add.reduceat(values, starts, axis=0) / sizes.reshape((-1,) + (1,) * (values.ndim - 1))
    return values - np.repeat(means, sizes, axis=0)


def encode(rows, profile):
    enc = profile["encoding"]
    matrix = design_matrix(rows, profile["spec"])
    n = len(enc["means"])
    raw = matrix[:, :n]
    present = np.isfinite(raw)
    scaled = (raw - np.asarray(enc["means"], dtype=np.float32)) / np.asarray(enc["scales"], dtype=np.float32)
    numbers = np.column_stack((np.where(present, np.clip(scaled, -6, 6), 0), ~present))
    cats = matrix[:, n:]
    codes = np.where(np.isfinite(cats), cats, -1).astype(np.int64) + 1
    sizes = np.asarray(enc["category_sizes"])
    C.require(((codes >= 0) & (codes < sizes)).all(), "CLOCK_CATEGORY_INVALID")
    return numbers, codes + np.r_[0, sizes.cumsum()[:-1]]


def clock_seed(numbers, codes, weights):
    embedded = weights["embedding.weight"][codes].reshape(len(codes), -1)
    first = np.column_stack((numbers, embedded)) @ weights["encoder.0.weight"].T + weights["encoder.0.bias"]
    second = (first * expit(first)) @ weights["encoder.2.weight"].T + weights["encoder.2.bias"]
    return ((second * expit(second)) @ weights["clock.weight"].T + weights["clock.bias"]).ravel()


def clock_values(rows, profile, weights):
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    numbers, codes = encode(rows, profile)
    scores = np.stack([center(clock_seed(numbers, codes, w).astype(float), sizes) for w in weights])
    C.require(np.isfinite(scores).all(), "CLOCK_SCORE_INVALID")
    return scores


def corrected_parent(rows, parent, clock, params):
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    q = rows.q.to_numpy(float)
    C.require(
        np.isfinite(q).all() and (q > 0).all() and (parent > 0).all()
        and rows.track_type.isin(("芝", "ダ")).all() and rows.race_class_canon.notna().all(),
        "CLOCK_CONTEXT_INVALID",
    )
    np.testing.assert_allclose(np.add.reduceat(q, np.r_[0, sizes.cumsum()[:-1]]), 1, rtol=0, atol=1e-12)
    dirt = rows.track_type.eq("ダ").to_numpy()
    one_win = rows.race_class_canon.eq("C1").to_numpy()
    log_relative = np.clip(center(np.log(q), sizes), -4, 4)
    strength = center(np.column_stack((log_relative, log_relative ** 2, q)), sizes)
    context = (np.ones(len(rows)), dirt, rows.race_class_canon.eq("debut").to_numpy(),
               rows.race_class_canon.eq("maiden").to_numpy(), one_win)
    expectation = np.column_stack([strength * indicator[:, None] for indicator in context])
    residual = center(clock - expectation @ params["expectation"], sizes)
    value = np.clip(residual / params["scale"], -4, 4)
    gap = np.clip(np.log(parent / q), -2, 2)
    design = np.column_stack((value, np.maximum(value, 0), value * gap, value * dirt, value * one_win))
    shift = params["bound"] * np.tanh(design @ params["beta"])
    return O.probabilities(np.log(parent) + shift, sizes)


@lru_cache(maxsize=1)
def load_weights(path, file_sha):
    raw = checked({"path": path, "sha256": file_sha}).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return tuple({name: arrays[f"{seed}/{name}"] for name in LAYERS} for seed in SEEDS)


def export():
    # Torch is needed only for this conversion, outside the live scheduler.
    import torch

    report = C.read(RESEARCH / "report.json")
    plan, selection = load_json(report["registration"]), load_json(report["frozen"])
    clock_reg = load_json(plan["clock_registration"])
    study = load_json(clock_reg["source_clock_registration"])
    fold = load_json(plan["clock_folds"]["2026"])
    fit_refs = fold["clock_fits"]
    C.require(
        report["status"] == "COMPLETED" and report["annual204_exact_replay"]
        and selection["registration"] == report["registration"]
        and selection["selected_scope"] == "all" and selection["expectation_last_year_used_in_outer"] == 2023
        and plan["fixed_fit_last_year"] == 2023 and plan["s_k_logit_bound"] == 0.20
        and tuple(selection["selection_years"]) == (2022, 2023)
        and study["torch_version"] == str(torch.__version__)
        and fold["year"] == 2026 and fold["registration_sha"] == plan["clock_registration"]["sha256"]
        and fold["min_train_date"].startswith("2010") and fold["max_train_date"].startswith("2025")
        and len(fit_refs) == len(SEEDS),
        "CLOCK_RESEARCH_SCOPE_CHANGED",
    )
    fits = [load_json(item) for item in fit_refs]
    spec_ref = fits[0]["feature_spec"]
    profile = load_json(spec_ref)
    arrays = []
    for seed, fit in zip(SEEDS, fits, strict=True):
        C.require(
            (fit["year"], fit["seed"], fit["kind"]) == (2026, seed, "clock")
            and fit["feature_spec"] == spec_ref and fit["saved_replay_equal"]
            and fit["registration_sha"] == fold["registration_sha"],
            "CLOCK_FIT_CHANGED",
        )
        state = torch.load(checked(fit["model"]), map_location="cpu", weights_only=True)
        arrays.append({name: state[name].numpy().copy() for name in LAYERS})

    small = selection["small_models"]["orthogonal_clock"]
    C.require(small["last_date"] < "2024-01-01", "CLOCK_COEFFICIENT_CUTOFF_CHANGED")
    params = {
        "expectation": selection["clock_expectation_coefficients_before_each_year"]["2024"],
        "scale": small["scale"], "beta": small["beta"], "bound": plan["s_k_logit_bound"],
    }
    # Check the live inference against the saved out-of-fold forecasts and the
    # complete saved 2026 clock variant, including market, 112 and calibration.
    early = runpy.run_path(str(checked(study["early_code"])))
    component = early["BASE"]
    all_rows = early["read_rows"](clock_reg, 2024, 2026)
    year = all_rows.year.eq(2026)
    rows = all_rows.loc[year].reset_index(drop=True)
    combined = pd.read_parquet(checked(fold["predictions"]))
    C.require(rows[KEYS].equals(combined[KEYS]), "CLOCK_OOF_KEYS_CHANGED")
    scores = clock_values(rows, profile, arrays)
    max_seed_error = 0.0
    for values, fit in zip(scores, fits, strict=True):
        saved = pd.read_parquet(checked(fit["prediction"]))
        C.require(rows[KEYS].equals(saved[KEYS]), "CLOCK_SEED_KEYS_CHANGED")
        max_seed_error = max(max_seed_error, float(np.max(np.abs(values - saved.score))))
    mean_clock = scores.mean(axis=0)
    max_clock_error = float(np.max(np.abs(mean_clock - combined.oof_clock_relative_speed)))
    C.require(max(max_seed_error, max_clock_error) <= MAX_CLOCK_ERROR, "CLOCK_OOF_REPLAY_FAILED")

    _, _, sizes, bump, c112, _, _ = component["incumbent_inputs"](clock_reg["pins"], all_rows)[2026]
    tree = pd.read_parquet(checked(plan["tree_native_results"])).loc[year].reset_index(drop=True)
    saved = pd.read_parquet(checked(report["predictions"])).loc[year].reset_index(drop=True)
    C.require(rows[KEYS].equals(tree[KEYS]) and rows[KEYS].equals(saved[KEYS]), "CLOCK_REPLAY_KEYS_CHANGED")
    parent = O.probabilities(np.log(tree.annual.to_numpy(float)) + bump, sizes)
    revised = corrected_parent(rows, parent, mean_clock, params)
    probability, _ = component["calibrate"](rows, c112 + component["E"].CONDITIONAL_WEIGHT * revised)
    max_win_error = float(np.max(np.abs(probability - saved.orthogonal_clock)))
    C.require(max_win_error <= MAX_WIN_ERROR, "CLOCK_FINAL_REPLAY_FAILED")

    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with WEIGHTS.open("xb") as out:
        np.savez_compressed(out, **{f"{seed}/{name}": value
                                    for seed, weights in zip(SEEDS, arrays, strict=True)
                                    for name, value in weights.items()})
    WEIGHTS.chmod(0o600)
    C.write(EXPORT, C.seal({
        "implementation": ref(Path(__file__).resolve()),
        "study": ref(RESEARCH / "report.json"), "selection": report["frozen"],
        "feature_spec": spec_ref, "weights": ref(WEIGHTS), "original_fits": fit_refs,
        "training_through": fold["max_train_date"], "coefficient_training_through": small["last_date"],
        "parameters": params, "replay": {
            "rows": len(rows), "races": int(rows.race_id.nunique()),
            "max_seed_error": max_seed_error, "max_clock_error": max_clock_error,
            "max_win_probability_error": max_win_error,
        },
    }, "export_sha"), immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export",))
    parser.parse_args()
    export()
