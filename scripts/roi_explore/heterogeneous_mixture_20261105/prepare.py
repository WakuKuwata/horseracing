"""Fixed 136-U saved-prediction replay; no fitting or annual body reconstruction.

The six old members each retain weight 1/8. All three seeds of each added
branch have weight 1/24. Candidate correction always transfers joint-42's
annual coefficients, as explicitly required by the 136 amendment.
"""
# ruff: noqa: E402 -- old helpers establish thread limits and package paths.
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import pickle
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


REFERENCE = module("heterogeneous_reference", HERE.parent / "member_preweight_calibration_20261104/mixture.py")
M = REFERENCE.M
import numpy as np
import pandas as pd

KEYS, HEADS = ["race_id", "horse_id"], ("win", "top2", "top3")
YEARS, SEEDS = tuple(range(2020, 2027)), (42, 43, 44)
BRANCHES = ("extra_trees_joint", "leaves63_child100_joint")
PRESERVED = ROOT / "artifacts/136-eight-model-candidate/preserved-killtest-2cced7b2"
PRESERVED_MANIFEST = PRESERVED.parent / "preserved-manifest.txt"
CACHE = PRESERVED / "s2/cache/joint125"
CORRECTIONS = ROOT / "artifacts/member-preweight-calibration-20261104/correction-inputs.parquet"
AMENDMENT = ROOT / "specs/136-eight-model-candidate/configuration-rule-amendment.json"
SNAPSHOT_SHA = "58397ba94dc685c6e49b509619fb447106702d869adebc38889b021f3be6859a"
OUT = ROOT / "artifacts/heterogeneous-mixture-20261105"
CONFIG = {
    "candidate": "136-U_all_seeds_registered_allocation",
    "regimes": ["preweight", "full"], "years": list(YEARS), "seeds": list(SEEDS),
    "branches": list(BRANCHES), "old_member_weights": [1/8]*6,
    "added_member_weights": [1/24]*6,
    "formula": ".75*original6_win+.125*mean3(A_corrected_win)+.125*mean3(B_corrected_win)",
    "correction_source": "joint-42 annual coefficients for EVERY added seed; own centered_logp",
    "display": "win mixture first; original132 same-year/regime lambda;131 eps0",
    "new_booster_fits": 0, "new_calibrator_fits": 0, "new_coefficient_fits": 0,
    "annual_candidate_native_bodies_replayed": 0,
    "provenance_limit": "Annual candidate caches save predictions/metadata only; native bodies, preprocessors and calibrators unavailable. Hash/receipt consistency is not retrospective proof of the training run.",
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
}
sha, read, write = REFERENCE.sha, REFERENCE.read, REFERENCE.write


def preserved_bindings():
    result = {}
    for line in PRESERVED_MANIFEST.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (PRESERVED / name).resolve()
        if not path.is_relative_to(PRESERVED) or len(digest) != 64 or path in result:
            raise ValueError("Malformed or escaping original136 preserved manifest")
        result[path] = digest
    if len(result) != 306:
        raise ValueError("Original136 preserved manifest must contain all306 files")
    return result


def source_paths():
    return sorted(set([Path(__file__), AMENDMENT,
        ROOT / "docs/plan/heterogeneous-mixture-20261105.md",
        ROOT / "scripts/tests/test_heterogeneous_mixture_prepare_20261105.py",
        *REFERENCE.source_paths()]))


def input_paths():
    result = [PRESERVED_MANIFEST, *preserved_bindings(), CORRECTIONS,
              CORRECTIONS.with_name("mixture-complete.json"), *REFERENCE.input_paths()]
    for year in YEARS:
        result.extend([M.WALK / "cache" / f"joint-42-{year}.pkl",
                       M.WALK / "receipts" / f"joint-42-{year}.json"])
    return sorted(set(result))


def check_hashes(bindings):
    for name, digest in bindings.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen preparation input/source changed: {name}")


def verify_preserved():
    for path, digest in preserved_bindings().items():
        if sha(path) != digest:
            raise ValueError(f"Original136 preserved file changed: {path.name}")
    amendment = read(AMENDMENT)
    if (amendment["decision"]["selected"] != CONFIG["candidate"].removeprefix("136-")
            or amendment["branch_weight_allocations"]["U_all_seeds_registered_allocation"]
            != {"joint": .375, "anchor": .375, "A": .125, "B": .125, "n_artifacts": 12,
                "member_weights": "joint and anchor seeds at 1/8 each; A and B seeds at 1/24 each"}):
        raise ValueError("Original136 canonical U allocation differs")


def validate_cache(payload, receipt, *, branch, seed, year, frozen, feature_columns):
    for key, expected in (("candidate", branch), ("seed", seed), ("year", year),
                          ("smoke", False), ("branch", "joint125"), ("role", "candidate"),
                          ("snapshot_sha256", SNAPSHOT_SHA)):
        if payload.get(key) != expected or receipt.get(key) != expected:
            raise ValueError(f"Candidate cache/receipt identity differs: {key}")
    if (payload.get("can_adopt") is not False or payload.get("eligible_for_verdict") is not False
            or payload["feature_columns"] != feature_columns or len(feature_columns) != 125
            or receipt["n_feature_columns"] != 125):
        raise ValueError("Candidate cache research eligibility/features differ")
    for key in ("recipe_meta", "params_effective", "source_hash"):
        if payload[key] != receipt[key]:
            raise ValueError(f"Candidate cache/receipt differs: {key}")
    expected_params = {"extra_trees": True} if branch == BRANCHES[0] else {"num_leaves": 63, "min_child_samples": 100}
    recipe = payload["recipe_meta"]
    if (recipe["objective"] != "pl_topk" or recipe["seed"] != seed
            or recipe["target_encode_cols"] != ["jockey_id", "trainer_id"]
            or recipe["te_smoothing"] != 10. or recipe["weight_mask_rate"] != .5
            or recipe["weight_mask_seed"] != 20260810 or recipe["ev_weight"]
            or recipe["market_offset"] or recipe["recency_half_life_days"] is not None
            or recipe["weight_scope"] is not None or recipe["calibration"] != "none"
            or recipe["calib_frac"] != 0. or recipe["calibration_split_unit"] != "race_count_v1"
            or recipe["label"] != ""
            or dict(recipe["params"]) != {**expected_params, "n_estimators": 900}
            or payload["params_requested"] != expected_params):
        raise ValueError("Candidate fixed125 recipe differs")
    effective = ({"extra_trees->extra_trees": "1", "n_estimators->num_trees": 900}
                 if branch == BRANCHES[0] else {"num_leaves->num_leaves": "63",
                     "min_child_samples->min_data_in_leaf": "100", "n_estimators->num_trees": 900})
    if payload["params_effective"] != effective:
        raise ValueError("Candidate effective native parameters differ")
    population = frozen["population"][str(year)]
    if (receipt["fold"] != population or payload["train_hash"] != population["train_hash"]
            or payload["valid_ids_sha256"] != population["valid_ids_sha256"]
            or receipt["n_valid"] != population["n_valid_races"]):
        raise ValueError("Candidate fixed annual train/valid fold differs")
    oof = payload["oof_info"]
    if (not oof["sufficient"] or receipt["oof_sufficient"] is not True
            or oof["method"] != "isotonic" or oof["calibrator_degenerate"]
            or oof["reason"] != "ok" or not oof["oof_pred_from"] < oof["oof_pred_through"] < f"{year}-01-01"
            or set(payload["predictions"]) != set(CONFIG["regimes"])):
        raise ValueError("Candidate cached OOF calibration/time contract differs")


def load_candidates(frozen):
    all_predictions, audits, recipes = {}, {}, {}
    for year in YEARS:
        control_path = M.WALK / "cache" / f"joint-42-{year}.pkl"
        control_receipt = read(M.WALK / "receipts" / f"joint-42-{year}.json")
        if control_receipt["cache_sha256"] != sha(control_path):
            raise ValueError("Original130 column control changed")
        with control_path.open("rb") as handle:
            columns = pickle.load(handle)["feature_cols"]
        for branch in BRANCHES:
            for seed in SEEDS:
                path = CACHE / f"{branch}-s{seed}-{year}.pkl"
                receipt = read(path.with_suffix(".json"))
                if receipt["cache_sha256"] != sha(path):
                    raise ValueError("Candidate cached prediction hash differs")
                with path.open("rb") as handle:
                    payload = pickle.load(handle)
                validate_cache(payload, receipt, branch=branch, seed=seed, year=year,
                               frozen=frozen, feature_columns=columns)
                recipe = {**payload["recipe_meta"], "seed": None}
                if branch in recipes and recipe != recipes[branch]:
                    raise ValueError("Candidate recipe changed across seed/year")
                recipes[branch] = recipe
                all_predictions[(branch, seed, year)] = payload["predictions"]
                audits[f"{branch}-s{seed}-{year}"] = {
                    "cache_sha256": sha(path), "receipt_sha256": sha(path.with_suffix(".json")),
                    "source_hash": payload["source_hash"], "fold": receipt["fold"],
                    "oof_info": payload["oof_info"], "runtime": payload["runtime"],
                    "native_replay": False, "original_fit_seconds_not_current_cost": payload["fit_seconds"],
                }
    return all_predictions, audits


def validate_head_matrix(raw):
    if (raw.ndim != 2 or raw.shape[1] != 3 or not len(raw)
            or not np.isfinite(raw).all() or (raw < 0).any() or (raw > 1+1e-10).any()
            or (raw[:, 0] <= 0).any() or (np.diff(raw, axis=1) < -1e-10).any()
            or not np.allclose(raw.sum(axis=0), np.minimum([1., 2., 3.], len(raw)), atol=1e-8, rtol=0)):
        raise ValueError("Candidate full-field cached probability domain/order/sums differ")


def combine_win(control, added):
    control, added = np.asarray(control, float), np.asarray(added, float)
    if (control.ndim != 1 or added.shape != (2, 3, len(control))
            or not np.isfinite(control).all() or not np.isfinite(added).all()
            or (control <= 0).any() or (added <= 0).any()
            or not np.isclose(control.sum(), 1., atol=1e-8, rtol=0)
            or not np.allclose(added.sum(axis=2), 1., atol=1e-8, rtol=0)):
        raise ValueError("Canonical U requires a full control field and both complete3seed branches")
    return .75*control + .125*added[0].mean(axis=0) + .125*added[1].mean(axis=0)


def apply_candidates(frame, predictions, corrections, coefficients, lambdas, regime):
    if regime not in CONFIG["regimes"] or frame.duplicated(KEYS).any():
        raise ValueError("Explicit valid regime and unique baseline identities required")
    if corrections.duplicated(KEYS).any():
        raise ValueError("Duplicate correction identity")
    result = frame.copy().reset_index(drop=True)
    dates = pd.to_datetime(result.race_date)
    if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Baseline date contract differs")
    year_groups = result.groupby(dates.dt.year, sort=True).race_id.unique().to_dict()
    for year, expected in year_groups.items():
        for branch in BRANCHES:
            for seed in SEEDS:
                if set(predictions[(branch, seed, year)][regime]) != set(expected):
                    raise ValueError("Candidate exact full annual race population differs")
    corr = corrections.set_index(KEYS)
    target_keys = pd.MultiIndex.from_frame(result[KEYS])
    if not target_keys.isin(corr.index).all():
        raise ValueError("Missing full-field correction input")
    corr = corr.loc[target_keys].reset_index()
    if not pd.to_datetime(corr.race_date).eq(dates).all():
        raise ValueError("Correction date differs from baseline")
    new_heads = np.empty((len(result), 3))
    raw_components, corrected_components = np.empty((len(result), 6)), np.empty((len(result), 6))
    max_baseline_error = 0.
    for rid, positions in result.groupby("race_id", sort=False).indices.items():
        group = result.iloc[positions]
        if group.race_date.nunique() != 1 or group.horse_id.duplicated().any():
            raise ValueError("Ambiguous baseline complete field")
        ids, year = group.horse_id.tolist(), int(dates.iloc[positions[0]].year)
        original_components = group[[f"control_member_{j}_win" for j in range(6)]].to_numpy(float)
        saved = group[[f"control_p_{h}" for h in HEADS]].to_numpy(float)
        original_heads = M.native_display(ids, original_components.mean(axis=1), lambdas[year])
        max_baseline_error = max(max_baseline_error, float(np.max(abs(original_heads-saved))))
        if max_baseline_error > 1e-12:
            raise ValueError("Original six-member component/display parity failed")
        inputs = corr.iloc[positions].reset_index(drop=True)
        added = np.empty((2, 3, len(ids)))
        for b, branch in enumerate(BRANCHES):
            for s, seed in enumerate(SEEDS):
                cached = predictions[(branch, seed, year)][regime][rid]
                if set(cached) != set(ids):
                    raise ValueError("Candidate exact full started horse field differs")
                raw = np.asarray([cached[h] for h in ids], dtype=float)
                validate_head_matrix(raw)
                added[b, s] = M.correct_win(raw[:, 0], inputs, coefficients["joint-42"][str(year)], True)
                raw_components[positions, b*3+s] = raw[:, 0]
                corrected_components[positions, b*3+s] = added[b, s]
        win = combine_win(saved[:, 0], added)
        new_heads[positions] = M.native_display(ids, win, lambdas[year])
    for j, h in enumerate(HEADS):
        result[f"candidate_p_{h}"] = new_heads[:, j]
    for j in range(6):
        result[f"added_member_{j}_raw_win"] = raw_components[:, j]
        result[f"added_member_{j}_corrected_win"] = corrected_components[:, j]
    pd.testing.assert_frame_equal(result[frame.columns], frame.reset_index(drop=True), check_exact=True)
    return result, max_baseline_error


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("prepare-protocol.json", "mixture-preweight.parquet", "mixture-full.parquet")):
        raise FileExistsError("Preparation already attempted; preserve before any diagnosed retry")
    started = time.monotonic()
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(source_paths()+input_paths()))}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    verify_preserved()
    frozen = read(M.WALK / "run-freeze.json")
    if frozen["snapshot_sha256"] != SNAPSHOT_SHA:
        raise ValueError("Original130 snapshot identity differs")
    M.verify_coefficients(frozen)
    complete = read(CORRECTIONS.with_name("mixture-complete.json"))
    if complete["status"] != "PASS" or complete["hashes"][CORRECTIONS.name] != sha(CORRECTIONS):
        raise ValueError("Previously audited correction inputs changed")
    corrections = pd.read_parquet(CORRECTIONS)
    predictions, cache_audit = load_candidates(frozen)
    write(out / "candidate-cache-audit.json", {"status": "PASS", "config": CONFIG, "member_years": cache_audit})
    outputs, parity = {}, {}
    topk = read(M.TOPK / "summary.json")
    for regime in CONFIG["regimes"]:
        baseline = REFERENCE.load_baseline(regime)
        result, error = apply_candidates(baseline, predictions, corrections,
                                         frozen["coefficients"], M.stage_fits(topk, regime), regime)
        if len(result) != 316426 or result.race_id.nunique() != 23030:
            raise ValueError("Original full outer cohort changed")
        path = out / f"mixture-{regime}.parquet"
        with path.open("xb") as handle:
            result.to_parquet(handle, index=False)
        outputs[path.name] = sha(path)
        parity[regime] = {"rows": len(result), "races": int(result.race_id.nunique()),
                          "baseline_component_display_max_abs": error}
        print(f"heterogeneous_prepare regime={regime} rows={len(result)} races={result.race_id.nunique()}", flush=True)
    check_hashes(bindings)
    outputs["candidate-cache-audit.json"] = sha(out / "candidate-cache-audit.json")
    outputs["prepare-protocol.json"] = sha(out / "prepare-protocol.json")
    write(out / "prepare-receipt.json", {"status": "PASS", "config": CONFIG, "hashes": outputs,
        "parity": parity, "elapsed_seconds": time.monotonic()-started,
        "preserved_manifest_files": 306, "candidate_member_years": 42})
    write(out / "prepare-output-sha256.json", {**outputs, "prepare-receipt.json": sha(out / "prepare-receipt.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
