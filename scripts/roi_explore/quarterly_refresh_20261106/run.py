"""Fixed V84 quarterly expanding refresh: 66 main, 3 July replay, 2 preflight fits."""
# ruff: noqa: E402 -- constrain native thread pools before numerical imports.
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

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


M = module("quarterly_refresh_materials_training", HERE / "materials.py")
metrics = module("quarterly_refresh_metrics_training", HERE / "metrics.py")
models143, base = M.models143, M.base
OUT, STATIC_ROOT = M.OUT, M.V
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
CONTROLS = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
YEARS, SEEDS = M.YEARS, M.SEEDS
MAIN_CUTOFFS, REPLAY_CUTOFF, CUTOFFS = M.MAIN_CUTOFFS, M.REPLAY_CUTOFF, M.CUTOFFS
NUM = {"control": base.NUM, "static": M.NUM, "variant": M.NUM}
FEATURES = {"variant": NUM["variant"] + base.CAT}
STATIC_EXTRA = list(M.NUM[len(base.NUM):])
EXTRA = []
NATIVE = Path(lgb.basic._LIB._name).resolve()
NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
LABELS = ["y_win", "y_top2", "y_top3", "complete_results"]
CONFIG = {
    "candidate": "quarterly-refresh-fixed-v84-v1", "years": list(YEARS), "seeds": list(SEEDS),
    "main_cutoffs": list(MAIN_CUTOFFS), "replay_cutoff": REPLAY_CUTOFF,
    "new_fits": 69, "main_new_fits": 66, "replay_new_fits": 3, "total_new_fits_with_preflight": 71,
    "reused_q1_annual_members": 24, "new_features": 0, "new_calibrator_fits": 0,
    "preflight_fits": {"smoke": {"fits": 1, "rounds": 3}, "neutral_aa": {"fits": 1, "rounds": 300}},
    "features": FEATURES, "extra_features": EXTRA, "arms": list(metrics.ARMS), "contrasts": metrics.CONTRASTS,
    "rounds": 300, "base_params": base.BASE_PARAMS, "weight_recipe": models143.WEIGHT_RECIPE,
    "native_sha256": NATIVE_SHA, "training_from": 2007, "through": "2026-06-21",
    "training_window": "expanding original rows strictly before cutoff; category maps and weight normalization refit per cutoff",
    "ensemble": "mean3 sigmoid raw probabilities FIRST, then all starter normalization",
    "q1": "reuse saved annual V84 prediction members", "replay": "fixed July2026 trained through actual2026-06-21; no October refresh",
    "execution_order": sorted(CUTOFFS, reverse=True), "workers": 2, "threads_each": 1,
    "policies": {"primary": "budget1000", "secondary": "flat100", "strict_ev_gt": 1.2},
    "bootstrap": {"b": 4000, "seed": 20261106, "roi_contrast_policy_family": 4, "nll_contrast_family": 2},
    "accuracy": "winner NLL and equal-mass10 ECE; complete-results Harville lambda1 top2/3 diagnostic",
    "initial_screen_only": True, "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False,
}
sha, read, write, canonical = M.sha, M.read, M.write, M.canonical
prepared = M.read_prepared


def assert_native():
    if os.environ.get("HORSERACING_QUERY_BAGGING_LIB") or lgb.__version__ != "4.6.0" or sha(NATIVE) != NATIVE_SHA:
        raise ValueError("Only the original installed native row-bagging library is allowed")


def runtime():
    assert_native()
    return {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "native_path": str(NATIVE),
            "native_sha256": sha(NATIVE), "workers": 2, "threads_each": 1}


def member_dir(cutoff, seed, out=OUT):
    if str(cutoff) not in CUTOFFS or seed not in SEEDS:
        raise ValueError("Unregistered cutoff/seed")
    return Path(out) / "fits" / f"cutoff_{cutoff}" / f"seed_{seed:02}"


def control_dir(seed, year):
    return CONTROLS / f"seed_{seed:02}" / f"year_{year}" / "weighted_baseline"


def old_member_dir(arm, seed, year):
    if arm == "control":
        return control_dir(seed, year)
    if arm == "static":
        return STATIC_ROOT / "fits" / f"year_{year}" / "variant" / f"seed_{seed:02}"
    raise ValueError("Unregistered saved annual arm")


def source_paths():
    helper = HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py"
    dependency = module("quarterly_refresh_dependencies", helper)
    paths = [Path(__file__), HERE / "metrics.py", Path(M.__file__), Path(models143.__file__),
             Path(base.__file__), Path(base.legacy.__file__), NATIVE, helper,
             ROOT / "eval/src/horseracing_eval/baselines.py", ROOT / "eval/src/horseracing_eval/metrics.py",
             ROOT / "scripts/tests/test_quarterly_refresh_run_20261106.py"]
    paths += dependency.local_closure({"quarterly_refresh_run": Path(__file__), "quarterly_refresh_materials": Path(M.__file__),
        "quarterly_refresh_metrics": HERE / "metrics.py", "quarterly143": Path(models143.__file__),
        "quarterly142": Path(base.__file__), "quarterly_legacy": Path(base.legacy.__file__)})
    return sorted(set(paths))


def input_paths(out=OUT):
    paths = [ROWS, WEIGHTS, Path(out) / "prepared-input.parquet", Path(out) / "cutoff-schedule.json",
             STATIC_ROOT / "protocol.json", STATIC_ROOT / "protocol-sha256.json", STATIC_ROOT / "fit-complete.json",
             STATIC_ROOT / "completion-validation.json", STATIC_ROOT / "prepared-input.parquet",
             ROOT / "artifacts/143-existing-feature-roi/protocol.json", ROOT / "artifacts/143-existing-feature-roi/weights_manifest.json"]
    paths += [Path(out) / f"replay-{c}.parquet" for c in ("judged389", "nearpost21")]
    for year in YEARS:
        for seed in SEEDS:
            paths += [old_member_dir(arm, seed, year) / n for arm in ("control", "static")
                      for n in ("model.txt", "feature_spec.json", "receipt.json", "predictions.parquet")]
    return sorted(set(paths))


def verify(out=OUT):
    return module("quarterly_refresh_protocol_verify", HERE / "protocol.py").verify(Path(out).resolve())


def preflight_evidence(out=OUT):
    return {"source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
            "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in input_paths(out)}, "runtime": runtime()}


def verify_preflight_evidence(evidence):
    for field in ("source_sha256", "input_sha256"):
        M.verify_mapping(evidence[field])
    if evidence["runtime"] != runtime():
        raise ValueError("Preflight runtime changed")


def checked_member(folder):
    folder = Path(folder)
    receipt = read(folder / "receipt.json")
    for name, digest in receipt["hashes"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Saved model artifact changed: {folder / name}")
    return receipt, read(folder / "feature_spec.json")


def validate_whole_fields(frame):
    if frame.empty or frame[M.KEYS].isna().any().any() or frame.duplicated(M.KEYS).any():
        raise ValueError("Invalid whole-field starter identities")
    groups = frame.groupby("race_id", sort=False)
    if not groups.race_date.nunique().eq(1).all() or not groups.field_size.nunique().eq(1).all():
        raise ValueError("Inconsistent whole-field date/size")
    if not groups.size().to_numpy().astype(float).tolist() == groups.field_size.first().to_numpy(float).tolist():
        raise ValueError("Incomplete original whole field")
    if frame.groupby("race_id").horse_number.apply(lambda x: x.duplicated().any()).any():
        raise ValueError("Duplicate whole-field horse number")


def _save_prediction(folder, filename, target, raw):
    pred = target[models143.PRED_KEYS].copy().reset_index(drop=True)
    pred["raw_score"], pred["p"] = raw, expit(raw)
    with (folder / filename).open("xb") as stream:
        pred.to_parquet(stream, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(folder / filename), pred, check_exact=True)
    return pred


def _key_sha(frame):
    return hashlib.sha256(frame[M.KEYS].to_csv(index=False).encode()).hexdigest()


def _targets(cutoff, frame, out):
    if cutoff == REPLAY_CUTOFF:
        return {c: pd.read_parquet(Path(out) / f"replay-{c}.parquet") for c in ("judged389", "nearpost21")}
    return {"main": M.quarter_slice(frame, cutoff)}


def fit_cutoff(cutoff, out=OUT, smoke=False):
    out = Path(out).resolve()
    assert_native()
    if cutoff not in CUTOFFS or (smoke and cutoff != "2026-04-01"):
        raise ValueError("Unregistered main/replay/smoke cutoff")
    if not smoke:
        verify(out)
    frame = prepared(out)
    train = M.train_slice(frame, cutoff)
    targets = _targets(cutoff, frame, out)
    for target in targets.values():
        validate_whole_fields(target)
        if train.empty or target.empty or pd.to_datetime(train.race_date).max() >= pd.Timestamp(cutoff) or pd.to_datetime(target.race_date).min() < pd.Timestamp(cutoff):
            raise ValueError("Cutoff training/target temporal separation differs")
    weights, info = M.select_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    nums, order = NUM["variant"], FEATURES["variant"]
    xtr = models143.design_matrix(train, maps, nums)
    matrices = {name: models143.design_matrix(t, maps, nums) for name, t in targets.items()}
    result = []
    for seed in (1,) if smoke else SEEDS:
        folder = out / "smoke" / f"cutoff_{cutoff}" / "seed_01" if smoke else member_dir(cutoff, seed, out)
        folder.mkdir(parents=True, exist_ok=False)
        started, rounds = time.monotonic(), 3 if smoke else 300
        params = dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
        ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights, feature_name=order,
                         categorical_feature=list(range(len(nums), len(order))))
        booster = lgb.train(params, ds, num_boost_round=rounds)
        booster.save_model(str(folder / "model.txt"))
        loaded = lgb.Booster(model_file=str(folder / "model.txt"))
        if booster.current_iteration() != rounds or loaded.current_iteration() != rounds or loaded.num_trees() != rounds:
            raise ValueError("Native actual rounds differ")
        target_info, prediction_files = {}, []
        for name, target in targets.items():
            raw = booster.predict(matrices[name], raw_score=True, num_threads=1)
            np.testing.assert_array_equal(raw, loaded.predict(matrices[name], raw_score=True, num_threads=1))
            filename = "predictions.parquet" if name == "main" else f"predictions-{name}.parquet"
            _save_prediction(folder, filename, target, raw)
            prediction_files.append(filename)
            target_info[name] = {"rows": len(target), "races": int(target.race_id.nunique()),
                "start": str(target.race_date.min()), "end": str(target.race_date.max()),
                "key_sha256": _key_sha(target), "filename": filename}
        write(folder / "feature_spec.json", {"features": nums, "cats": base.CAT, "cat_maps": maps,
            "feature_order": order, "objective": "binary", "params": params, "cutoff": cutoff,
            "training_cutoff": str(train.race_date.max()), "trained_for_year": int(cutoff[:4]),
            "target_year": int(cutoff[:4]), "train_through": int(pd.to_datetime(train.race_date).dt.year.max()),
            "extra_features": STATIC_EXTRA, "arm": "variant", "weight_vector_sha256": info["vector_sha256"]})
        receipt = {"cutoff": cutoff, "role": "replay" if cutoff == REPLAY_CUTOFF else "main", "arm": "variant",
            "seed": seed, "year": int(cutoff[:4]), "smoke": smoke, "train_rows": len(train),
            "training_cutoff": str(train.race_date.max()), "train_start": str(train.race_date.min()),
            "rounds": rounds, "weight_info": info, "train_key_sha256": _key_sha(train), "targets": target_info,
            "roundtrip_raw_bit_equal": True, "roundtrip_max_abs_difference": 0.0,
            "elapsed_s": time.monotonic() - started, "protocol_sha256": None if smoke else sha(out / "protocol.json"),
            "native_library_sha256": sha(NATIVE), "runtime": runtime(),
            "hashes": {n: sha(folder / n) for n in ("model.txt", "feature_spec.json", *prediction_files)}}
        write(folder / "receipt.json", receipt)
        result.append(receipt)
        print(f"quarterly_refresh_fit cutoff={cutoff} seed={seed} smoke={smoke} seconds={receipt['elapsed_s']:.1f}", flush=True)
    if not smoke:
        verify(out)
    return result


def expected_receipts(out=OUT):
    return {str((member_dir(c, s, out) / "receipt.json").relative_to(out)) for c in CUTOFFS for s in SEEDS}


def require_complete(out=OUT):
    out = Path(out)
    complete = read(out / "fit-complete.json")
    if complete["new_fits"] != 69 or complete["main_new_fits"] != 66 or complete["replay_new_fits"] != 3 or set(complete["receipts"]) != expected_receipts(out):
        raise ValueError("Incomplete 66 main and3 July replay fit screen")
    M.verify_mapping(complete["receipts"], out)
    return complete


def fit_all(out=OUT):
    out = Path(out).resolve()
    verify(out)
    started, jobs = time.monotonic(), iter(sorted(CUTOFFS, reverse=True))
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = {}
        def submit(cutoff):
            command = [sys.executable, str(Path(__file__).resolve()), "_cutoff", "--out", str(out), "--cutoff", cutoff]
            active[pool.submit(subprocess.run, command, check=True)] = cutoff
        for _ in range(2):
            submit(next(jobs))
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            for future in done:
                del active[future]
            for _ in done:
                cutoff = next(jobs, None)
                if cutoff is not None:
                    submit(cutoff)
    verify(out)
    receipts = {str(p.relative_to(out)): sha(p) for p in out.glob("fits/**/receipt.json")}
    if set(receipts) != expected_receipts(out):
        raise ValueError("Actual cutoff/seed fit member set differs")
    write(out / "fit-complete.json", {"status": "PASS", "new_fits": 69, "main_new_fits": 66,
        "replay_new_fits": 3, "new_calibrator_fits": 0, "runtime": runtime(),
        "elapsed_s": time.monotonic() - started, "receipts": receipts})


def ensemble(year, arm, out=OUT):
    if year not in YEARS or arm not in metrics.ARMS:
        raise ValueError("Unregistered ensemble year/arm")
    target = prepared(out).loc[lambda f: f.year.eq(year), models143.PRED_KEYS].reset_index(drop=True)
    validate_whole_fields(target)
    vectors = []
    for seed in SEEDS:
        folder = old_member_dir("static" if arm == "variant" else arm, seed, year)
        checked_member(folder)
        annual = pd.read_parquet(folder / "predictions.parquet")
        pd.testing.assert_frame_equal(annual[models143.PRED_KEYS], target, check_exact=True)
        if arm != "variant":
            vectors.append(annual.p.to_numpy(float))
            continue
        p = np.full(len(target), np.nan)
        dates = pd.to_datetime(target.race_date)
        q1 = dates.lt(pd.Timestamp(f"{year}-04-01")).to_numpy()
        p[q1] = annual.p.to_numpy(float)[q1]
        assigned = q1.astype(int)
        for cutoff in MAIN_CUTOFFS:
            if int(cutoff[:4]) != year:
                continue
            folder = member_dir(cutoff, seed, out)
            receipt, _ = checked_member(folder)
            if receipt["cutoff"] != cutoff or receipt["role"] != "main":
                raise ValueError("Quarter prediction member routing differs")
            prediction = pd.read_parquet(folder / "predictions.parquet")
            mask = (dates.ge(pd.Timestamp(cutoff)) & dates.lt(pd.Timestamp(M.next_quarter(cutoff)))).to_numpy()
            expected = target.loc[mask].reset_index(drop=True)
            pd.testing.assert_frame_equal(prediction[models143.PRED_KEYS], expected, check_exact=True)
            p[mask] = prediction.p.to_numpy(float)
            assigned[mask] += 1
        if not np.all(assigned == 1) or not np.isfinite(p).all():
            raise ValueError("Every original annual starter must have exactly one quarter prediction")
        vectors.append(p)
    raw = np.mean(np.vstack(vectors), axis=0)
    target["p_raw"], target["p"] = raw, metrics.normalize(raw, target.race_id)
    return target


def predict_member(frame, folder, arm, cutoff):
    receipt, spec = checked_member(folder)
    expected = NUM[arm]
    if (spec["features"] != expected or spec["cats"] != base.CAT or spec["feature_order"] != expected + base.CAT
            or spec["objective"] != "binary" or spec["trained_for_year"] != 2026
            or pd.Timestamp(spec["training_cutoff"]) >= pd.Timestamp(cutoff)):
        raise ValueError("Replay model feature/temporal contract differs")
    if arm == "variant" and (receipt["cutoff"] != REPLAY_CUTOFF or receipt["role"] != "replay" or spec["cutoff"] != REPLAY_CUTOFF):
        raise ValueError("Replay requires fixed July2026 member")
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    if (model.current_iteration() != 300 or model.num_trees() != 300 or model.feature_name() != expected + base.CAT
            or not model.dump_model(num_iteration=1)["objective"].startswith("binary")):
        raise ValueError("Replay native feature/round/objective contract differs")
    return model.predict(models143.design_matrix(frame, spec["cat_maps"], expected), raw_score=True, num_threads=1)


def predict_replay(cohort, frame, out=OUT):
    if cohort not in ("judged389", "nearpost21"):
        raise ValueError("Unregistered replay cohort")
    assert_native()
    validate_whole_fields(frame)
    if not pd.to_datetime(frame.race_date).ge(pd.Timestamp(REPLAY_CUTOFF)).all():
        raise ValueError("Replay target predates fixed July model cutoff")
    result = frame.copy().reset_index(drop=True)
    for arm in metrics.ARMS:
        vectors = []
        for seed in SEEDS:
            folder = member_dir(REPLAY_CUTOFF, seed, out) if arm == "variant" else old_member_dir(arm, seed, 2026)
            raw = predict_member(frame, folder, arm, REPLAY_CUTOFF if arm == "variant" else "2026-01-01")
            save = Path(out) / "replay-predictions" / cohort / arm
            save.mkdir(parents=True, exist_ok=True)
            name = f"seed_{seed:02}.parquet"
            prediction = _save_prediction(save, name, frame, raw)
            if arm == "variant":
                frozen = pd.read_parquet(folder / f"predictions-{cohort}.parquet")
                pd.testing.assert_frame_equal(prediction, frozen, check_exact=True)
            vectors.append(prediction.p.to_numpy(float))
        p = np.mean(np.vstack(vectors), axis=0)
        result[f"{arm}_p_raw"], result[f"{arm}_p"] = p, metrics.normalize(p, result.race_id)
    return result


def score(out=OUT):
    out = Path(out).resolve()
    verify(out)
    require_complete(out)
    prepared_frame = prepared(out)
    frame = pd.concat([ensemble(y, "control", out) for y in YEARS], ignore_index=True)
    frame["control_p_raw"], frame["control_p"] = frame.pop("p_raw"), frame.pop("p")
    for arm in ("static", "variant"):
        candidate = pd.concat([ensemble(y, arm, out) for y in YEARS], ignore_index=True)
        pd.testing.assert_frame_equal(frame[models143.PRED_KEYS], candidate[models143.PRED_KEYS], check_exact=True)
        frame[f"{arm}_p_raw"], frame[f"{arm}_p"] = candidate.p_raw, candidate.p
    frame = frame.merge(prepared_frame[models143.KEYS + LABELS], on=models143.KEYS, how="left", validate="one_to_one", sort=False)
    if frame.y_win.isna().any() or not frame.y_win.eq(frame.won.astype(int)).all():
        raise ValueError("Frozen labels disagree with training winner")
    frame["payout_yen"] = 100 * frame.odds * frame.y_win
    metrics.validate(frame)
    reports = {"config": CONFIG, "accuracy": metrics.accuracy_pair(frame, 4000),
        "accuracy_by_year": {str(year): metrics.accuracy_pair(g.reset_index(drop=True), 4000) for year, g in frame.groupby("year", sort=True)}, "policies": {}}
    outputs = []
    for policy in metrics.POLICIES:
        reports["policies"][policy], records = metrics.paired_policy(frame, policy, 4000)
        for arm, (_, ledger, races, days) in records.items():
            for suffix, data in (("bets", ledger), ("races", races), ("days", days.reset_index())):
                path = out / f"long-{policy}-{arm}-{suffix}.parquet"
                with path.open("xb") as handle:
                    data.to_parquet(handle, index=False)
                outputs.append(path)
    path = out / "long-ensemble.parquet"
    with path.open("xb") as handle:
        frame.to_parquet(handle, index=False)
    outputs.append(path)
    verify(out)
    write(out / "report.json", reports)
    write(out / "long-output-sha256.json", {p.name: sha(p) for p in [*outputs, out / "report.json"]})


def neutral_aa(out=OUT):
    out = Path(out).resolve()
    evidence = preflight_evidence(out)
    frame = prepared(out)
    train, target = M.train_slice(frame, "2026-01-01"), frame.loc[frame.year.eq(2026)].reset_index(drop=True)
    weights, info = M.select_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    nums, order = NUM["variant"], FEATURES["variant"]
    params = dict(base.BASE_PARAMS, seed=1, objective="binary", metric="binary_logloss")
    previous = old_member_dir("static", 1, 2026)
    receipt, spec = checked_member(previous)
    if (spec["cat_maps"] != maps or spec["features"] != nums or spec["feature_order"] != order
            or canonical(receipt["weight_info"]) != canonical(info) or receipt["train_key_sha256"] != _key_sha(train)):
        raise ValueError("Neutral annual V84 maps/weights/order differ")
    folder = out / "neutral-aa"
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    ds = lgb.Dataset(models143.design_matrix(train, maps, nums), train.won.to_numpy(float), weight=weights,
        feature_name=order, categorical_feature=list(range(len(nums), len(order))))
    model = lgb.train(params, ds, num_boost_round=300)
    model.save_model(str(folder / "model.txt"))
    if model.current_iteration() != 300 or sha(folder / "model.txt") != sha(previous / "model.txt"):
        raise ValueError("Neutral V84 300round native model bytes differ")
    xte = models143.design_matrix(target, maps, nums)
    raw = model.predict(xte, raw_score=True, num_threads=1)
    loaded = lgb.Booster(model_file=str(folder / "model.txt"))
    np.testing.assert_array_equal(raw, loaded.predict(xte, raw_score=True, num_threads=1))
    pred = _save_prediction(folder, "predictions.parquet", target, raw)
    pd.testing.assert_frame_equal(pred, pd.read_parquet(previous / "predictions.parquet"), check_exact=True)
    verify_preflight_evidence(evidence)
    write(out / "neutral-aa-report.json", {"status": "PASS", "new_booster_fits": 1, "rounds": 300,
        "new_calibrator_fits": 0, "cutoff": "2026-01-01", "year": 2026, "seed": 1,
        "native_model_byte_equal": True, "all_target_raw_and_p_bit_equal": True, "elapsed_s": time.monotonic() - started,
        "weight_info": info, **evidence, "artifacts_sha256": {str(p.relative_to(ROOT)): sha(p) for p in folder.iterdir() if p.is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "neutral-aa", "fit", "_cutoff", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cutoff", default="2026-04-01")
    args = parser.parse_args()
    if args.command == "smoke":
        evidence = preflight_evidence(args.out)
        result = fit_cutoff("2026-04-01", args.out, smoke=True)
        verify_preflight_evidence(evidence)
        write(args.out.resolve() / "smoke-report.json", {"status": "PASS", "small_fits": 1, "new_booster_fits": 1,
            "new_calibrator_fits": 0, "rounds": 3, "fits": result, **evidence})
    elif args.command == "neutral-aa":
        neutral_aa(args.out)
    elif args.command == "fit":
        fit_all(args.out)
    elif args.command == "_cutoff":
        fit_cutoff(args.cutoff, args.out)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
