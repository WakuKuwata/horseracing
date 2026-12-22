"""Fixed CatBoost family screen:24 main,one smoke,two 2018 repeatability fits."""
# ruff: noqa: E402 -- fix numerical thread pools before imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import importlib.util
from pathlib import Path
import platform
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


M = module("catboost_family_materials_run", HERE / "materials.py")
metrics = module("catboost_family_metrics_run", HERE / "metrics.py")
OUT, V, QA, RUNTIME = M.OUT, M.V, M.QA, M.RUNTIME
sys.path.insert(0, str(RUNTIME / "site"))
import catboost as cb

NUM, CAT, FEATURES = M.NUM, M.CAT, M.FEATURES
YEARS, SEEDS = M.YEARS, M.SEEDS
models143, base = M.models143, M.base
sha, read, write, canonical = M.sha, M.read, M.write, M.canonical
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
LABELS = ["y_win", "y_top2", "y_top3", "complete_results"]
CB_NATIVE = Path(cb._catboost.__file__).resolve()
LGB_NATIVE = Path(lgb.basic._LIB._name).resolve()
CB_SHA = "5b0fffd2f3fd9aa3f9bfbf3b1c7e28bd067c475dd8247adce5cfdc50be60b6ec"
LGB_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
CONFIG = {"candidate": "catboost-family-fixed-v1", "years": list(YEARS), "seeds": list(SEEDS),
    "arms": list(metrics.ARMS), "contrasts": metrics.CONTRASTS, "features": FEATURES,
    "new_features": 0, "new_fits": 24, "total_new_booster_fits": 27, "new_calibrator_fits": 0,
    "smoke_fits": 1, "repeat_aa_fits": 2, "repeat_aa_year": 2018, "rounds": 300,
    "catboost_params": M.CB_PARAMS, "weight_recipe": models143.WEIGHT_RECIPE,
    "catboost_native_sha256": CB_SHA, "baseline_native_sha256": LGB_SHA,
    "probabilities": "expit(native raw margin),mean3 per family first",
    "hybrid": ".5*(mean3(CB p)+mean3(V p)) THEN whole-field normalization",
    "bootstrap": {"b": 4000, "seed": 20261107, "nll_contrast_family": 2, "roi_contrast_policy_family": 4},
    "policies": {"primary": "budget1000", "secondary": "flat100", "strict_ev_gt": 1.2},
    "training_from": 2007, "through": "2026-06-21", "execution_order": list(reversed(YEARS)),
    "workers": 2, "threads_each": 1, "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def assert_native():
    if (cb.__version__ != "1.2.10" or lgb.__version__ != "4.6.0" or sha(CB_NATIVE) != CB_SHA
            or sha(LGB_NATIVE) != LGB_SHA or os.environ.get("HORSERACING_QUERY_BAGGING_LIB")):
        raise ValueError("Frozen CatBoost and original LightGBM native runtimes required")


def runtime():
    assert_native()
    return {"python": platform.python_version(), "catboost": cb.__version__, "catboost_native_path": str(CB_NATIVE),
        "catboost_native_sha256": sha(CB_NATIVE), "lightgbm": lgb.__version__, "lightgbm_native_path": str(LGB_NATIVE),
        "lightgbm_native_sha256": sha(LGB_NATIVE), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "workers": 2, "threads_each": 1}


def member_dir(arm, seed, year, out=OUT):
    if arm == "baseline":
        return V / "fits" / f"year_{year}" / "variant" / f"seed_{seed:02}"
    if arm == "catboost" and year in YEARS and seed in SEEDS:
        return Path(out) / "fits" / f"year_{year}" / "catboost" / f"seed_{seed:02}"
    raise ValueError("Only native baseline/CatBoost members have model directories")


def source_paths():
    helper = HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py"
    dep = module("catboost_family_training_dependencies", helper)
    return sorted(set([Path(__file__), HERE / "materials.py", HERE / "metrics.py", helper, CB_NATIVE, LGB_NATIVE,
        ROOT / "scripts/tests/test_catboost_family_run_20261107.py",
        *dep.local_closure({"catboost_family_run": Path(__file__), "catboost_family_materials": HERE / "materials.py",
            "catboost_family_metrics": HERE / "metrics.py", "catboost_family_143": Path(models143.__file__),
            "catboost_family_142": Path(base.__file__), "catboost_family_legacy": Path(base.legacy.__file__)})]))


def input_paths(out=OUT):
    out = Path(out)
    paths = [WEIGHTS, out / "prepared-input.parquet", out / "annual-reuse-proof.json",
        *[out / f"replay-{c}.parquet" for c in ("judged389", "nearpost21")],
        V / "protocol.json", V / "protocol-sha256.json", V / "fit-complete.json", V / "completion-validation.json",
        V / "prepared-input.parquet", RUNTIME / "runtime.json", RUNTIME / "site-sha256.json"]
    paths += [ROOT / n for n in read(RUNTIME / "site-sha256.json")]
    for year in YEARS:
        for seed in SEEDS:
            paths += [member_dir("baseline", seed, year) / n for n in ("receipt.json", "model.txt", "feature_spec.json", "predictions.parquet")]
    return sorted(set(paths))


def verify(out=OUT):
    return module("catboost_family_protocol_verify", HERE / "protocol.py").verify(Path(out).resolve())


def preflight_evidence(out=OUT):
    return {"source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in input_paths(out)}, "runtime": runtime()}


def verify_preflight_evidence(value):
    M.verify_mapping(value["source_sha256"])
    M.verify_mapping(value["input_sha256"])
    if value["runtime"] != runtime():
        raise ValueError("Preflight runtime changed")


def checked_member(folder):
    folder = Path(folder)
    receipt = read(folder / "receipt.json")
    M.verify_mapping(receipt["hashes"], folder)
    return receipt, read(folder / "feature_spec.json")


def key_sha(frame):
    return hashlib.sha256(frame[M.KEYS].to_csv(index=False).encode()).hexdigest()


def validate_whole_fields(frame):
    if frame.empty or frame[M.KEYS].isna().any().any() or frame.duplicated(M.KEYS).any():
        raise ValueError("Invalid whole-field target identities")
    groups = frame.groupby("race_id", sort=False)
    if not groups.race_date.nunique().eq(1).all() or not groups.field_size.nunique().eq(1).all():
        raise ValueError("Whole-field metadata differs")
    if not np.array_equal(groups.size().to_numpy(float), groups.field_size.first().to_numpy(float)):
        raise ValueError("Original whole field incomplete")
    if groups.horse_number.apply(lambda x: x.duplicated().any()).any():
        raise ValueError("Duplicate horse number")


def model_payload(document):
    names = ("oblivious_trees", "features_info", "scale_and_bias")
    if not all(n in document for n in names):
        raise ValueError("Missing predictive CatBoost payload")
    return {n: document[n] for n in names}


def assert_no_ctr(document, rounds):
    payload = model_payload(document)
    if payload["features_info"].get("ctrs") or len(payload["oblivious_trees"]) != rounds:
        raise ValueError("Unexpected target CTR or native tree count")
    kinds = {}
    for tree in payload["oblivious_trees"]:
        for split in tree.get("splits") or []:
            kind = split["split_type"]
            if kind not in ("FloatFeature", "OneHotFeature"):
                raise ValueError("Target-dependent split forbidden")
            kinds[kind] = kinds.get(kind, 0) + 1
    return {"no_target_ctr": True, "split_types": kinds, "tree_count": rounds}


def pool(frame, maps, label=None, weights=None):
    return cb.Pool(M.catboost_matrix(frame, maps), label=label, weight=weights,
                   cat_features=CAT, feature_names=FEATURES)


def cb_raw(model, data):
    raw = np.asarray(model.predict(data, prediction_type="RawFormulaVal", thread_count=1), dtype=float)
    probabilities = expit(raw)
    native_p = np.asarray(model.predict(data, prediction_type="Probability", thread_count=1), dtype=float)[:, 1]
    np.testing.assert_allclose(native_p, probabilities, atol=1e-14, rtol=0)
    if not np.isfinite(raw).all() or not np.isfinite(probabilities).all():
        raise ValueError("Invalid native predictions")
    return raw, probabilities, float(np.max(abs(native_p - probabilities), initial=0.))


def save_prediction(folder, filename, target, raw):
    data = target[models143.PRED_KEYS].reset_index(drop=True).copy()
    data["raw_score"], data["p"] = raw, expit(raw)
    with (Path(folder) / filename).open("xb") as stream:
        data.to_parquet(stream, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(Path(folder) / filename), data, check_exact=True)
    return data


def matched_baselines(train, target, year, maps, info):
    matched = {}
    for seed in SEEDS:
        folder = member_dir("baseline", seed, year)
        receipt, spec = checked_member(folder)
        if (receipt["year"] != year or receipt["seed"] != seed or receipt["rounds"] != 300
                or receipt["train_rows"] != len(train) or receipt["train_key_sha256"] != key_sha(train)
                or receipt["training_cutoff"] != str(train.race_date.max()) or receipt["weight_info"] != info
                or spec["cat_maps"] != maps or spec["features"] != NUM or spec["cats"] != CAT
                or spec["feature_order"] != FEATURES or spec["weight_vector_sha256"] != info["vector_sha256"]):
            raise ValueError("Shared V84 input/weight/category recipe differs")
        pd.testing.assert_frame_equal(pd.read_parquet(folder / "predictions.parquet")[models143.PRED_KEYS],
            target[models143.PRED_KEYS].reset_index(drop=True), check_exact=True)
        matched[str((folder / "receipt.json").relative_to(ROOT))] = sha(folder / "receipt.json")
    return matched


def train_member(train, target, year, seed, rounds, folder, role, maps, weights, info, matched=None, out=OUT):
    assert_native()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    params = dict(M.CB_PARAMS, iterations=rounds, random_seed=seed)
    started = time.monotonic()
    xtrain, xtarget = pool(train, maps, train.won.to_numpy(float), weights), pool(target, maps)
    model = cb.CatBoostClassifier(**params)
    model.fit(xtrain)
    if model.tree_count_ != rounds or model.feature_names_ != FEATURES or model.get_cat_feature_indices() != list(range(len(NUM), len(FEATURES))):
        raise ValueError("Native feature or iteration contract differs")
    model.save_model(str(folder / "model.cbm"))
    model.save_model(str(folder / "model.json"), format="json")
    loaded = cb.CatBoostClassifier().load_model(str(folder / "model.cbm"))
    raw, p, native_delta = cb_raw(model, xtarget)
    reloaded_raw, reloaded_p, _ = cb_raw(loaded, xtarget)
    np.testing.assert_array_equal(raw, reloaded_raw)
    np.testing.assert_array_equal(p, reloaded_p)
    audit = assert_no_ctr(read(folder / "model.json"), rounds)
    prediction = save_prediction(folder, "predictions.parquet", target, raw)
    resolved = model.get_all_params()
    write(folder / "feature_spec.json", {"framework": "CatBoost", "features": NUM, "cats": CAT,
        "feature_order": FEATURES, "cat_maps": maps, "categorical_encoding": "training code C{k}; missing and unknown M",
        "objective": "binary", "params": params, "resolved_params": resolved,
        "training_cutoff": str(train.race_date.max()), "trained_for_year": year, "target_year": year,
        "train_through": year - 1, "weight_vector_sha256": info["vector_sha256"], "arm": "catboost"})
    receipt = {"status": "PASS", "year": year, "seed": seed, "arm": "catboost", "role": role,
        "smoke": role == "smoke", "rounds": rounds, "train_rows": len(train), "target_rows": len(target),
        "training_cutoff": str(train.race_date.max()), "train_start": str(train.race_date.min()),
        "train_key_sha256": key_sha(train), "target_key_sha256": key_sha(target), "weight_info": info,
        "requested_params": params, "resolved_params": resolved, "no_ctr_audit": audit,
        "roundtrip_raw_bit_equal": True, "roundtrip_p_bit_equal": True, "roundtrip_max_abs_difference": 0.,
        "native_probability_max_abs_difference": native_delta, "runtime": runtime(),
        "native_library_sha256": sha(CB_NATIVE), "protocol_sha256": sha(Path(out) / "protocol.json") if role == "main" else None,
        "matched_baseline_receipts_sha256": matched or {}, "elapsed_s": time.monotonic() - started,
        "hashes": {n: sha(folder / n) for n in ("model.cbm", "model.json", "feature_spec.json", "predictions.parquet")}}
    write(folder / "receipt.json", receipt)
    print(f"catboost_family_fit year={year} seed={seed} role={role} rounds={rounds} seconds={receipt['elapsed_s']:.1f}", flush=True)
    return receipt, prediction


def fit_year(year, out=OUT, smoke=False):
    out = Path(out).resolve()
    if year not in YEARS or (smoke and year != 2026):
        raise ValueError("Unregistered fit year")
    if not smoke:
        verify(out)
    frame = M.read_prepared(out)
    train = M.train_slice(frame, year)
    target = frame.loc[frame.year.eq(year)].reset_index(drop=True)
    validate_whole_fields(target)
    if train.race_date.max() >= f"{year}-01-01" or target.race_date.min() < f"{year}-01-01":
        raise ValueError("Training/target year separation differs")
    weights, info = M.select_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched = matched_baselines(train, target, year, maps, info)
    fits = []
    for seed in (1,) if smoke else SEEDS:
        folder = out / "smoke" / "year_2026" / "catboost" / "seed_01" if smoke else member_dir("catboost", seed, year, out)
        receipt, _ = train_member(train, target, year, seed, 3 if smoke else 300, folder,
            "smoke" if smoke else "main", maps, weights, info, matched, out)
        fits.append(receipt)
    if not smoke:
        verify(out)
    return fits


def repeat_aa(out=OUT):
    out = Path(out).resolve()
    evidence = preflight_evidence(out)
    frame = M.read_prepared(out)
    train, target = M.train_slice(frame, 2018), frame.loc[frame.year.eq(2018)].reset_index(drop=True)
    validate_whole_fields(target)
    weights, info = M.select_weights(train, pd.read_parquet(WEIGHTS))
    if not np.array_equal(weights, np.ones(len(train))):
        raise ValueError("2018 AA weights must all be neutral1")
    maps = base.category_maps(train)
    receipts, predictions, payloads = [], [], []
    for repeat in (1, 2):
        folder = out / "repeat-aa" / f"repeat_{repeat:02}"
        receipt, prediction = train_member(train, target, 2018, 1, 300, folder, "repeat-aa", maps, weights, info, out=out)
        receipts.append(receipt)
        predictions.append(prediction)
        payloads.append(model_payload(read(folder / "model.json")))
    if canonical(payloads[0]) != canonical(payloads[1]):
        raise ValueError("Repeated CatBoost predictive payload differs")
    pd.testing.assert_frame_equal(predictions[0], predictions[1], check_exact=True)
    verify_preflight_evidence(evidence)
    files = [p for p in (out / "repeat-aa").rglob("*") if p.is_file()]
    write(out / "repeat-aa-report.json", {"status": "PASS", "new_booster_fits": 2, "new_lightgbm_fits": 0,
        "rounds": 300, "year": 2018, "seed": 1, "predictive_payload_equal": True,
        "all_target_raw_and_p_bit_equal": True, "predictive_payload_sha256": hashlib.sha256(canonical(payloads[0]).encode()).hexdigest(),
        "fits": receipts, **evidence, "artifacts_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files}})


def expected_receipts(out=OUT):
    return {str((member_dir("catboost", s, y, out) / "receipt.json").relative_to(out)) for y in YEARS for s in SEEDS}


def require_complete(out=OUT):
    out = Path(out)
    result = read(out / "fit-complete.json")
    if result["status"] != "PASS" or result["new_fits"] != 24 or set(result["receipts"]) != expected_receipts(out):
        raise ValueError("All24 CatBoost members are required")
    M.verify_mapping(result["receipts"], out)
    return result


def fit_all(out=OUT):
    out = Path(out).resolve()
    verify(out)
    started, jobs = time.monotonic(), iter(reversed(YEARS))
    with ThreadPoolExecutor(max_workers=2) as executor:
        active = {}
        def submit(year):
            command = [sys.executable, str(Path(__file__).resolve()), "_year", "--out", str(out), "--year", str(year)]
            active[executor.submit(subprocess.run, command, check=True)] = year
        for _ in range(2):
            submit(next(jobs))
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            for future in done:
                del active[future]
            for _ in done:
                year = next(jobs, None)
                if year is not None:
                    submit(year)
    verify(out)
    receipts = {str(p.relative_to(out)): sha(p) for p in out.glob("fits/**/receipt.json")}
    if set(receipts) != expected_receipts(out):
        raise ValueError("Actual member set differs")
    write(out / "fit-complete.json", {"status": "PASS", "new_fits": 24, "new_booster_fits": 24,
        "new_lightgbm_fits": 0, "new_calibrator_fits": 0, "runtime": runtime(),
        "elapsed_s": time.monotonic() - started, "receipts": receipts})


def ensemble_frame(frame, baseline_vectors, catboost_vectors):
    """Keep floating-point operation order fixed:mean3 families,then .5*(CB+V)."""
    bv, cv = np.asarray(baseline_vectors, float), np.asarray(catboost_vectors, float)
    if bv.shape != cv.shape or bv.shape != (3, len(frame)):
        raise ValueError("Exactly three matched vectors per family required")
    b, c = np.mean(bv, axis=0), np.mean(cv, axis=0)
    result = frame.copy().reset_index(drop=True)
    for arm, p in (("baseline", b), ("catboost", c), ("hybrid", .5 * (c + b))):
        result[f"{arm}_p_raw"], result[f"{arm}_p"] = p, metrics.normalize(p, result.race_id)
    return result


def saved_annual(year, out=OUT):
    target = M.read_prepared(out).loc[lambda d: d.year.eq(year)].reset_index(drop=True)
    validate_whole_fields(target)
    vectors = {}
    for arm in ("baseline", "catboost"):
        vectors[arm] = []
        for seed in SEEDS:
            folder = member_dir(arm, seed, year, out)
            checked_member(folder)
            prediction = pd.read_parquet(folder / "predictions.parquet")
            pd.testing.assert_frame_equal(prediction[models143.PRED_KEYS], target[models143.PRED_KEYS], check_exact=True)
            np.testing.assert_array_equal(expit(prediction.raw_score.to_numpy(float)), prediction.p.to_numpy(float))
            vectors[arm].append(prediction.p.to_numpy(float))
    return ensemble_frame(target[models143.PRED_KEYS + LABELS], vectors["baseline"], vectors["catboost"])


def predict_native(frame, folder, arm, year=2026):
    assert_native()
    receipt, spec = checked_member(folder)
    if (arm not in ("baseline", "catboost") or spec["features"] != NUM or spec["cats"] != CAT
            or spec["feature_order"] != FEATURES or spec["objective"] != "binary"
            or spec["trained_for_year"] != year or spec["train_through"] != year - 1
            or spec["training_cutoff"] >= f"{year}-01-01"):
        raise ValueError("Native replay feature/year/cutoff contract differs")
    if arm == "baseline":
        model = lgb.Booster(model_file=str(Path(folder) / "model.txt"))
        if model.current_iteration() != 300 or model.num_trees() != 300 or model.feature_name() != FEATURES:
            raise ValueError("Baseline native shape differs")
        raw = model.predict(models143.design_matrix(frame, spec["cat_maps"], NUM), raw_score=True, num_threads=1)
        return raw, expit(raw)
    model = cb.CatBoostClassifier().load_model(str(Path(folder) / "model.cbm"))
    if model.tree_count_ != 300 or model.feature_names_ != FEATURES or model.get_cat_feature_indices() != list(range(len(NUM), len(FEATURES))):
        raise ValueError("CatBoost native shape differs")
    assert_no_ctr(read(Path(folder) / "model.json"), 300)
    if model.get_all_params() != spec["resolved_params"] or receipt["requested_params"] != dict(M.CB_PARAMS, random_seed=receipt["seed"]):
        raise ValueError("Saved CatBoost parameters differ")
    raw, p, _ = cb_raw(model, pool(frame, spec["cat_maps"]))
    return raw, p


def score(out=OUT):
    out = Path(out).resolve()
    verify(out)
    require_complete(out)
    frame = pd.concat([saved_annual(y, out) for y in YEARS], ignore_index=True)
    if not frame.y_win.eq(frame.won.astype(int)).all():
        raise ValueError("Frozen labels disagree")
    frame["payout_yen"] = 100 * frame.odds * frame.y_win
    metrics.validate(frame)
    report = {"config": CONFIG, "accuracy": metrics.accuracy_pair(frame, 4000),
        "accuracy_by_year": {str(y): metrics.accuracy_pair(g.reset_index(drop=True), 4000) for y, g in frame.groupby("year", sort=True)}, "policies": {}}
    outputs = []
    for policy in metrics.POLICIES:
        report["policies"][policy], records = metrics.paired_policy(frame, policy, 4000)
        for arm, (_, ledger, races, days) in records.items():
            for suffix, data in (("bets", ledger), ("races", races), ("days", days.reset_index())):
                path = out / f"long-{policy}-{arm}-{suffix}.parquet"
                with path.open("xb") as stream:
                    data.to_parquet(stream, index=False)
                outputs.append(path)
    path = out / "long-ensemble.parquet"
    with path.open("xb") as stream:
        frame.to_parquet(stream, index=False)
    outputs.append(path)
    verify(out)
    write(out / "report.json", report)
    write(out / "long-output-sha256.json", {str(p.relative_to(out)): sha(p) for p in [*outputs, out / "report.json"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "repeat-aa", "fit", "_year", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "smoke":
        evidence = preflight_evidence(args.out)
        fits = fit_year(2026, args.out, smoke=True)
        verify_preflight_evidence(evidence)
        write(args.out.resolve() / "smoke-report.json", {"status": "PASS", "new_booster_fits": 1,
            "rounds": 3, "fits": fits, **evidence})
    elif args.command == "repeat-aa":
        repeat_aa(args.out)
    elif args.command == "fit":
        fit_all(args.out)
    elif args.command == "_year":
        fit_year(args.year, args.out)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
