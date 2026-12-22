"""Fixed daily residual speed correction screen:24new fits with48saved matched controls."""

# ruff: noqa: E402 -- thread limits before native imports.
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import importlib.util
import json
import platform
from pathlib import Path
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


models143 = module(
    "track_variant_screen143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py"
)
metrics = module("track_variant_screen_metrics", HERE / "metrics.py")
oldstate = module("track_variant_old_static", HERE.parent / "speed_state_20261104/run.py")
base = models143.base
OUT = ROOT / "artifacts/track-variant-20261104"
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
CONTROLS = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
STATIC_ROOT = ROOT / "artifacts/speed-state-20261104"
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
STATIC_EXTRA = [
    "asof_spdfig_avg",
    "asof_spdfig_best",
    "asof_spdfig_recent3",
    "asof_spdfig_last",
    "asof_spdfig_count",
    "asof_spdfig_sample_sd",
    "asof_spdfig_age_days",
]
VARIANT_EXTRA = [n.replace("asof_", "variant_", 1) for n in STATIC_EXTRA]
EXTRA = VARIANT_EXTRA
NEW_ARMS = ("variant",)
NUM = {"variant": base.NUM + VARIANT_EXTRA}
FEATURES = {arm: nums + base.CAT for arm, nums in NUM.items()}
NATIVE = Path(lgb.basic._LIB._name).resolve()
NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
LABELS = ["y_win", "y_top2", "y_top3", "complete_results"]
CONFIG = {
    "candidate": "track-variant-v1",
    "years": list(YEARS),
    "seeds": list(SEEDS),
    "new_fits": 24,
    "features": FEATURES,
    "extra_features": EXTRA,
    "arms": list(metrics.ARMS),
    "contrasts": metrics.CONTRASTS,
    "rounds": 300,
    "base_params": base.BASE_PARAMS,
    "weight_recipe": models143.WEIGHT_RECIPE,
    "native_sha256": NATIVE_SHA,
    "ensemble": "mean3 raw probabilities FIRST, then all starter normalization",
    "policies": {"primary": "budget1000", "secondary": "flat100", "strict_ev_gt": 1.2},
    "bootstrap": {
        "b": 4000,
        "seed": 20261104,
        "roi_contrast_policy_family": 4,
        "nll_contrast_family": 2,
    },
    "accuracy": "winner NLL and equal-mass10 ECE; complete-results Harville lambda1 top2/3 diagnostic",
    "training_from": 2007,
    "through": "2026-06-26",
    "execution_order": list(reversed(YEARS)),
    "workers": 2,
    "threads_each": 1,
    "initial_screen_only": True,
    "can_adopt": False,
    "eligible_for_verdict": False,
    "untouched_holdout": False,
}
sha = base.sha


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(
            value, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str
        )
        handle.write("\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def assert_native():
    if (
        os.environ.get("HORSERACING_QUERY_BAGGING_LIB")
        or lgb.__version__ != "4.6.0"
        or sha(NATIVE) != NATIVE_SHA
    ):
        raise ValueError(
            "Only the original installed native row-bagging library is allowed"
        )


def control_dir(seed, year):
    return CONTROLS / f"seed_{seed:02}" / f"year_{year}" / "weighted_baseline"


def member_dir(arm, seed, year, out=OUT):
    if arm == "variant":
        return Path(out) / "fits" / f"year_{year}" / arm / f"seed_{seed:02}"
    if arm == "static":
        return STATIC_ROOT / "fits" / f"year_{year}" / arm / f"seed_{seed:02}"
    if arm == "control":
        return control_dir(seed, year)
    raise ValueError("Unregistered model arm")


def source_paths():
    helper = (
        ROOT / "scripts/roi_explore/first3f_scarcity_recheck_20261103/dependencies.py"
    )
    dependency = module("speed_dependency_closure", helper)
    paths = [
        Path(__file__),
        HERE / "metrics.py",
        HERE / "features.py",
        Path(oldstate.__file__),
        Path(models143.__file__),
        Path(base.__file__),
        Path(base.legacy.__file__),
        NATIVE,
        ROOT / "eval/src/horseracing_eval/baselines.py",
        ROOT / "eval/src/horseracing_eval/metrics.py",
        ROOT / "scripts/tests/test_track_variant_run_20261104.py",
        ROOT / "scripts/tests/test_track_variant_metrics_20261104.py",
        helper,
    ]
    paths += dependency.local_closure(
        {
            "speed_run": Path(__file__),
            "speed_metrics": HERE / "metrics.py",
            "speed143": Path(models143.__file__),
            "speed142": Path(base.__file__),
            "speed_legacy": Path(base.legacy.__file__),
        }
    )
    paths += oldstate.source_paths()
    return sorted(set(paths))


def runtime():
    assert_native()
    return {
        "python": platform.python_version(),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "native_path": str(NATIVE),
        "native_sha256": sha(NATIVE),
        "workers": 2,
        "threads_each": 1,
    }


def input_paths():
    paths = [
        ROWS,
        WEIGHTS,
        OUT / "prepared-input.parquet",
        ROOT / "artifacts/143-existing-feature-roi/protocol.json",
        ROOT / "artifacts/143-existing-feature-roi/weights_manifest.json",
        STATIC_ROOT / "protocol.json",
        STATIC_ROOT / "protocol-sha256.json",
        STATIC_ROOT / "completion-validation.json",
        STATIC_ROOT / "prepared-input.parquet",
    ]
    for year in YEARS:
        for seed in SEEDS:
            paths.extend(
                member_dir(arm, seed, year) / n
                for arm in ("control", "static") for n in (
                    "model.txt",
                    "feature_spec.json",
                    "receipt.json",
                    "predictions.parquet",
                )
            )
    return paths


def verify(out=OUT):
    out = Path(out).resolve()
    assert_native()
    document = json.loads((out / "protocol.json").read_text())
    if (
        sha(out / "protocol.json")
        != json.loads((out / "protocol-sha256.json").read_text())["sha256"]
    ):
        raise ValueError("Protocol sidecar differs")
    if canonical(document["config"]["training"]) != canonical(CONFIG):
        raise ValueError("Training configuration differs")
    if document["runtime"] != runtime():
        raise ValueError("Frozen training/scoring runtime differs")
    hashes = document["input_and_source_sha256"]
    for path in source_paths() + input_paths():
        if str(path.relative_to(ROOT)) not in hashes:
            raise ValueError(f"Missing freeze binding: {path}")
    for name, expected in hashes.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Frozen dependency changed: {name}")
    return document


def prepared(out):
    d = pd.read_parquet(Path(out) / "prepared-input.parquet")
    original = base.read_rows(ROWS)
    pd.testing.assert_frame_equal(d[original.columns], original, check_exact=True)
    old = pd.read_parquet(STATIC_ROOT / "prepared-input.parquet")
    pd.testing.assert_frame_equal(d[old.columns], old, check_exact=True)
    if len(d) != 918187 or not set(EXTRA + LABELS).issubset(d):
        raise ValueError("Prepared input/labels do not match the registered population")
    if not np.isfinite(d[EXTRA].to_numpy(float)[d[EXTRA].notna().to_numpy()]).all():
        raise ValueError("Invalid added feature value")
    return d


def matched_controls(train, target, year, maps, info):
    for seed in SEEDS:
        folder = control_dir(seed, year)
        receipt = json.loads((folder / "receipt.json").read_text())
        spec = json.loads((folder / "feature_spec.json").read_text())
        for name, digest in receipt["hashes"].items():
            if sha(folder / name) != digest:
                raise ValueError("Original control changed")
        recipe = receipt["recipe"]
        if (
            canonical(recipe["weights"]) != canonical(info)
            or recipe["weights"]["vector_sha256"] != info["vector_sha256"]
            or recipe["params"]
            != dict(
                base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss"
            )
            or recipe["train_end"] != str(train.race_date.max())
            or recipe["train_rows"] != len(train)
            or spec["features"] != base.NUM
            or spec["cats"] != base.CAT
            or spec["cat_maps"] != maps
        ):
            raise ValueError(
                "Training recipe/weights/category dictionaries differ from matched controls"
            )
        keys = pd.read_parquet(
            folder / "predictions.parquet", columns=models143.PRED_KEYS
        )
        pd.testing.assert_frame_equal(
            keys, target[models143.PRED_KEYS].reset_index(drop=True), check_exact=True
        )
        saved = member_dir("static", seed, year)
        receipt = json.loads((saved / "receipt.json").read_text())
        spec = json.loads((saved / "feature_spec.json").read_text())
        for name, expected in receipt["hashes"].items():
            if sha(saved / name) != expected:
                raise ValueError("Saved static84 control changed")
        if (receipt["year"] != year or receipt["seed"] != seed or receipt["rounds"] != 300
                or receipt["train_rows"] != len(train) or receipt["training_cutoff"] != str(train.race_date.max())
                or canonical(receipt["weight_info"]) != canonical(info)
                or spec["features"] != base.NUM+STATIC_EXTRA or spec["cats"] != base.CAT
                or spec["cat_maps"] != maps or spec["params"] != dict(base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")):
            raise ValueError("Static84 training recipe/weight/order differs")
        pd.testing.assert_frame_equal(pd.read_parquet(saved / "predictions.parquet", columns=models143.PRED_KEYS),
                                      target[models143.PRED_KEYS].reset_index(drop=True), check_exact=True)


def fit_year(year, out=OUT, smoke=False):
    out = Path(out).resolve()
    assert_native()
    if year not in YEARS:
        raise ValueError("Unregistered year")
    if not smoke:
        verify(out)
    d = prepared(out)
    train, target = (
        d.loc[d.year.lt(year)].reset_index(drop=True),
        d.loc[d.year.eq(year)].reset_index(drop=True),
    )
    if train.race_date.max() >= target.race_date.min():
        raise ValueError("Training is not strictly past")
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, year, maps, info)
    result = []
    for arm in NEW_ARMS:
        nums, feature_order = NUM[arm], FEATURES[arm]
        xtr, xte = (
            models143.design_matrix(train, maps, nums),
            models143.design_matrix(target, maps, nums),
        )
        for seed in (1,) if smoke else SEEDS:
            folder = (
                out
                / ("smoke" if smoke else "fits")
                / f"year_{year}"
                / arm
                / f"seed_{seed:02}"
            )
            folder.mkdir(parents=True, exist_ok=False)
            params = dict(
                base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss"
            )
            started = time.monotonic()
            rounds = 3 if smoke else 300
            ds = lgb.Dataset(
                xtr,
                train.won.to_numpy(float),
                weight=weights,
                feature_name=feature_order,
                categorical_feature=list(range(len(nums), len(feature_order))),
            )
            booster = lgb.train(params, ds, num_boost_round=rounds)
            raw = booster.predict(xte, raw_score=True, num_threads=1)
            booster.save_model(str(folder / "model.txt"))
            loaded = lgb.Booster(model_file=str(folder / "model.txt"))
            check = loaded.predict(xte, raw_score=True, num_threads=1)
            np.testing.assert_array_equal(raw, check)
            if booster.current_iteration() != rounds:
                raise ValueError("Native actual rounds differ")
            pred = target[models143.PRED_KEYS].copy()
            pred["raw_score"], pred["p"] = raw, expit(raw)
            with (folder / "predictions.parquet").open("xb") as handle:
                pred.to_parquet(handle, index=False)
            write(
                folder / "feature_spec.json",
                {
                    "features": nums,
                    "cats": base.CAT,
                    "cat_maps": maps,
                    "feature_order": feature_order,
                    "objective": "binary",
                    "params": params,
                    "training_cutoff": str(train.race_date.max()),
                    "trained_for_year": year,
                    "target_year": year,
                    "train_through": year - 1,
                    "extra_features": nums[len(base.NUM) :],
                    "arm": arm,
                    "weight_vector_sha256": info["vector_sha256"],
                },
            )
            receipt = {
                "year": year,
                "arm": arm,
                "seed": seed,
                "smoke": smoke,
                "train_rows": len(train),
                "target_rows": len(target),
                "training_cutoff": str(train.race_date.max()),
                "rounds": int(booster.current_iteration()),
                "weight_info": info,
                "train_key_sha256": hashlib.sha256(
                    train[models143.KEYS].to_csv(index=False).encode()
                ).hexdigest(),
                "roundtrip_raw_bit_equal": True,
                "roundtrip_max_abs_difference": 0.0,
                "elapsed_s": time.monotonic() - started,
                "protocol_sha256": None if smoke else sha(out / "protocol.json"),
                "native_library_sha256": sha(NATIVE),
                "hashes": {
                    n: sha(folder / n)
                    for n in ("model.txt", "feature_spec.json", "predictions.parquet")
                },
            }
            write(folder / "receipt.json", receipt)
            result.append(receipt)
            print(
                f"track_variant_fit year={year} arm={arm} seed={seed} smoke={smoke} seconds={receipt['elapsed_s']:.1f}",
                flush=True,
            )
    if not smoke:
        verify(out)
    return result


def fit_all(out=OUT):
    out = Path(out).resolve()
    verify(out)
    started = time.monotonic()
    jobs = iter(reversed(YEARS))
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = {}

        def submit(year):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "_year",
                "--out",
                str(out),
                "--year",
                str(year),
            ]
            active[pool.submit(subprocess.run, command, check=True)] = year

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
    receipts = {
        str(p.relative_to(out)): sha(p) for p in out.glob("fits/**/receipt.json")
    }
    if len(receipts) != 24:
        raise ValueError("Actual fit count differs")
    write(
        out / "fit-complete.json",
        {"new_fits": 24, "elapsed_s": time.monotonic() - started, "receipts": receipts},
    )


def ensemble(year, arm, out=OUT):
    ref, vectors = None, []
    for seed in SEEDS:
        folder = (
            member_dir(arm, seed, year, out)
        )
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, digest in receipt["hashes"].items():
            if sha(folder / name) != digest:
                raise ValueError("Saved ensemble member changed")
        d = pd.read_parquet(folder / "predictions.parquet")
        if ref is None:
            ref = d[models143.PRED_KEYS].copy()
        else:
            pd.testing.assert_frame_equal(ref, d[models143.PRED_KEYS], check_exact=True)
        vectors.append(d.p.to_numpy(float))
    raw = np.mean(np.vstack(vectors), axis=0)
    ref["p_raw"], ref["p"] = raw, metrics.normalize(raw, ref.race_id)
    return ref


def score(out=OUT):
    out = Path(out).resolve()
    verify(out)
    complete = json.loads((out / "fit-complete.json").read_text())
    if complete["new_fits"] != 24:
        raise ValueError("Incomplete fit screen")
    for name, digest in complete["receipts"].items():
        if sha(out / name) != digest:
            raise ValueError("Fit completion receipt changed")
    prepared_frame = pd.read_parquet(out / "prepared-input.parquet")
    frame = pd.concat([ensemble(y, "control", out) for y in YEARS], ignore_index=True)
    frame["control_p_raw"], frame["control_p"] = frame.pop("p_raw"), frame.pop("p")
    for arm in ("static", "variant"):
        candidate = pd.concat([ensemble(y, arm, out) for y in YEARS], ignore_index=True)
        pd.testing.assert_frame_equal(
            frame[models143.PRED_KEYS], candidate[models143.PRED_KEYS], check_exact=True
        )
        frame[f"{arm}_p_raw"], frame[f"{arm}_p"] = candidate.p_raw, candidate.p
    labels = prepared_frame[models143.KEYS + LABELS]
    frame = frame.merge(
        labels, on=models143.KEYS, how="left", validate="one_to_one", sort=False
    )
    if frame.y_win.isna().any() or not frame.y_win.eq(frame.won.astype(int)).all():
        raise ValueError("Frozen labels disagree with the training winner")
    frame["payout_yen"] = 100 * frame.odds * frame.y_win
    metrics.validate(frame)
    reports = {
        "config": CONFIG,
        "accuracy": metrics.accuracy_pair(frame, 4000),
        "accuracy_by_year": {
            str(year): metrics.accuracy_pair(group.reset_index(drop=True), 4000)
            for year, group in frame.groupby("year", sort=True)
        },
        "policies": {},
    }
    outputs = []
    for policy in metrics.POLICIES:
        reports["policies"][policy], records = metrics.paired_policy(
            frame, policy, 4000
        )
        for arm, (_, ledger, races, days) in records.items():
            for suffix, data in (
                ("bets", ledger),
                ("races", races),
                ("days", days.reset_index()),
            ):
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
    write(
        out / "long-output-sha256.json",
        {p.name: sha(p) for p in [*outputs, out / "report.json"]},
    )


def neutral_aa(out=OUT):
    """One original static84 full fit; compare saved native body and all predictions."""
    out = Path(out).resolve()
    assert_native()
    d = prepared(out)
    train, target = d.loc[d.year.lt(2026)].reset_index(drop=True), d.loc[d.year.eq(2026)].reset_index(drop=True)
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, 2026, maps, info)
    nums, order = base.NUM+STATIC_EXTRA, base.NUM+STATIC_EXTRA+base.CAT
    xtr, xte = models143.design_matrix(train, maps, nums), models143.design_matrix(target, maps, nums)
    folder = out / "neutral-aa"
    folder.mkdir(parents=True, exist_ok=False)
    params = dict(base.BASE_PARAMS, seed=1, objective="binary", metric="binary_logloss")
    started = time.monotonic()
    ds = lgb.Dataset(xtr, train.won.to_numpy(float), weight=weights, feature_name=order,
                     categorical_feature=list(range(len(nums), len(order))))
    model = lgb.train(params, ds, num_boost_round=300)
    model.save_model(str(folder / "model.txt"))
    previous = member_dir("static", 1, 2026)
    if sha(folder / "model.txt") != sha(previous / "model.txt"):
        raise ValueError("Neutral static84 300round model bytes differ")
    loaded = lgb.Booster(model_file=str(folder / "model.txt"))
    old = lgb.Booster(model_file=str(previous / "model.txt"))
    raw = model.predict(xte, raw_score=True, num_threads=1)
    np.testing.assert_array_equal(raw, loaded.predict(xte, raw_score=True, num_threads=1))
    np.testing.assert_array_equal(raw, old.predict(xte, raw_score=True, num_threads=1))
    saved = pd.read_parquet(previous / "predictions.parquet")
    np.testing.assert_array_equal(raw, saved.raw_score)
    np.testing.assert_array_equal(expit(raw), saved.p)
    pred = target[models143.PRED_KEYS].copy()
    pred["raw_score"], pred["p"] = raw, expit(raw)
    with (folder / "predictions.parquet").open("xb") as stream:
        pred.to_parquet(stream, index=False)
    write(out / "neutral-aa-report.json", {"status": "PASS", "new_booster_fits": 1, "rounds": 300,
        "year": 2026, "seed": 1, "native_model_byte_equal": True, "all_target_raw_and_p_bit_equal": True,
        "elapsed_s": time.monotonic()-started, "weight_info": info,
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
        "artifacts_sha256": {str(p.relative_to(ROOT)): sha(p) for p in folder.iterdir() if p.is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "neutral-aa", "fit", "_year", "score"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "smoke":
        result = fit_year(2026, args.out, smoke=True)
        write(
            args.out.resolve() / "smoke-report.json",
            {
                "status": "PASS",
                "small_fits": 1,
                "rounds": 3,
                "fits": result,
                "source_sha256": {
                    str(p.relative_to(ROOT)): sha(p) for p in source_paths()
                },
            },
        )
    elif args.command == "neutral-aa":
        neutral_aa(args.out)
    elif args.command == "fit":
        fit_all(args.out)
    elif args.command == "_year":
        fit_year(args.year, args.out)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
