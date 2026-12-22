"""Fixed V84 plus two prior-observed birth maturity columns:24new fits,48saved controls."""

# ruff: noqa: E402 -- thread limits before native imports.
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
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
    "birth_maturity_screen143",
    ROOT / "scripts/roi_explore/roi_improvement_143/models.py",
)
metrics = module("birth_maturity_screen_metrics", HERE / "metrics.py")
oldvariant = module(
    "birth_maturity_old_v84", HERE.parent / "track_variant_20261104/run.py"
)
base = models143.base
OUT = ROOT / "artifacts/birth-maturity-20261106"
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
WEIGHTS = ROOT / "artifacts/143-existing-feature-roi/weights.parquet"
CONTROLS = ROOT / "artifacts/143-existing-feature-roi/weighted_models"
STATIC_ROOT = ROOT / "artifacts/track-variant-20261104"
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
STATIC_EXTRA = list(oldvariant.VARIANT_EXTRA)
feature_builder = module("birth_maturity_features", HERE / "features.py")
BIRTH_MATURITY_EXTRA = list(feature_builder.EXTRA)
CONDITION_EXTRA = BIRTH_MATURITY_EXTRA  # These are exact age and same-birth-year peer maturity inputs.
EXTRA = BIRTH_MATURITY_EXTRA
PROVENANCE_COLUMN = feature_builder.LAST
NEW_ARMS = ("variant",)
NUM = {
    "control": base.NUM,
    "static": base.NUM + STATIC_EXTRA,
    "variant": base.NUM + STATIC_EXTRA + CONDITION_EXTRA,
}
FEATURES = {arm: NUM[arm] + base.CAT for arm in NEW_ARMS}
NATIVE = Path(lgb.basic._LIB._name).resolve()
NATIVE_SHA = "50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92"
LABELS = ["y_win", "y_top2", "y_top3", "complete_results"]
CONFIG = {
    "candidate": "birth-maturity-v1",
    "years": list(YEARS),
    "seeds": list(SEEDS),
    "new_fits": 24,
    "total_new_fits_with_preflight": 26,
    "new_calibrator_fits": 0,
    "preflight_fits": {
        "smoke": {"fits": 1, "rounds": 3},
        "neutral_aa": {"fits": 1, "rounds": 300},
    },
    "features": FEATURES,
    "extra_features": EXTRA,
    "non_model_provenance_column": PROVENANCE_COLUMN,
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
        "seed": 20261106,
        "roi_contrast_policy_family": 4,
        "nll_contrast_family": 2,
    },
    "accuracy": "winner NLL and equal-mass10 ECE; complete-results Harville lambda1 top2/3 diagnostic",
    "training_from": 2007,
    "through": "2026-06-21",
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
        return STATIC_ROOT / "fits" / f"year_{year}" / "variant" / f"seed_{seed:02}"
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
        Path(oldvariant.__file__),
        Path(models143.__file__),
        Path(base.__file__),
        Path(base.legacy.__file__),
        NATIVE,
        ROOT / "eval/src/horseracing_eval/baselines.py",
        ROOT / "eval/src/horseracing_eval/metrics.py",
        ROOT / "scripts/tests/test_birth_maturity_run_20261106.py",
        ROOT / "scripts/tests/test_birth_maturity_metrics_20261106.py",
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
    paths += oldvariant.source_paths()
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


def input_paths(out=OUT):
    paths = [
        ROWS,
        WEIGHTS,
        Path(out) / "prepared-input.parquet",
        ROOT / "artifacts/143-existing-feature-roi/protocol.json",
        ROOT / "artifacts/143-existing-feature-roi/weights_manifest.json",
        STATIC_ROOT / "protocol.json",
        STATIC_ROOT / "protocol-sha256.json",
        STATIC_ROOT / "completion-validation.json",
        STATIC_ROOT / "fit-complete.json",
        STATIC_ROOT / "prepared-input.parquet",
    ]
    for year in YEARS:
        for seed in SEEDS:
            paths.extend(
                member_dir(arm, seed, year) / n
                for arm in ("control", "static")
                for n in (
                    "model.txt",
                    "feature_spec.json",
                    "receipt.json",
                    "predictions.parquet",
                )
            )
    return paths


def verify(out=OUT):
    # The root protocol verifies CONFIG/runtime/dependency coverage directly.
    # It must not delegate back to this wrapper.
    return module("birth_maturity_protocol_verify", HERE / "protocol.py").verify(
        Path(out).resolve()
    )


def preflight_evidence(out=OUT):
    return {
        "source_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha(Path(p))
            for p in source_paths()
        },
        "input_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha(Path(p))
            for p in input_paths(out)
        },
        "runtime": runtime(),
    }


def verify_preflight_evidence(evidence):
    for field in ("source_sha256", "input_sha256"):
        for name, expected in evidence[field].items():
            if sha(ROOT / name) != expected:
                raise ValueError(f"Preflight dependency changed: {name}")
    if evidence["runtime"] != runtime():
        raise ValueError("Preflight runtime changed")


def prepared(out):
    d = pd.read_parquet(Path(out) / "prepared-input.parquet")
    original = base.read_rows(ROWS)
    pd.testing.assert_frame_equal(d[original.columns], original, check_exact=True)
    old = pd.read_parquet(STATIC_ROOT / "prepared-input.parquet")
    assert_preserved_input(d, old)
    if len(d) != 918187 or not set(EXTRA + LABELS).issubset(d):
        raise ValueError("Prepared input/labels do not match the registered population")
    if not np.isfinite(d[EXTRA].to_numpy(float)[d[EXTRA].notna().to_numpy()]).all():
        raise ValueError("Invalid added feature value")
    return d


def assert_preserved_input(candidate, previous):
    pd.testing.assert_frame_equal(
        candidate[previous.columns], previous, check_exact=True
    )
    for column in previous:
        if (previous[column].dtype.kind in "fc"
                and previous[column].to_numpy().tobytes() != candidate[column].to_numpy().tobytes()):
            raise ValueError(f"Original floating bits changed: {column}")
    if set(candidate.columns) - set(previous.columns) != set(
        CONDITION_EXTRA + [PROVENANCE_COLUMN]
    ):
        raise ValueError(
            "Exactly two model columns plus the fixed provenance column are required"
        )
    if "race_date" in candidate:
        validate_observation_cutoff(candidate)


def validate_observation_cutoff(frame):
    """Prior raw DOB observation must precede the target calendar day."""
    target = pd.to_datetime(frame["race_date"], errors="raise")
    observed = pd.to_datetime(frame[PROVENANCE_COLUMN], errors="raise")
    if target.isna().any() or not target.eq(target.dt.normalize()).all():
        raise ValueError("Nonmissing target calendar days are required")
    present = observed.notna()
    if not observed[present].eq(observed[present].dt.normalize()).all():
        raise ValueError("Raw DOB observation provenance must be a calendar day")
    if not observed[present].lt(target[present]).all():
        raise ValueError("Raw DOB observation date must be strictly before target day")


def matched_controls(train, target, year, maps, info):
    references = {}
    train_key_sha = hashlib.sha256(
        train[models143.KEYS].to_csv(index=False).encode()
    ).hexdigest()
    static_complete = json.loads((STATIC_ROOT / "fit-complete.json").read_text())
    expected_static = {
        str((member_dir("static", s, y) / "receipt.json").relative_to(STATIC_ROOT))
        for y in YEARS
        for s in SEEDS
    }
    if (
        static_complete["new_fits"] != 24
        or set(static_complete["receipts"]) != expected_static
    ):
        raise ValueError("Saved V84 completed member set differs")
    for seed in SEEDS:
        params = dict(
            base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss"
        )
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
            or recipe["params"] != params
            or spec["params"] != params
            or receipt["actual_iterations"] != 300
            or recipe["rounds"] != 300
            or recipe["seed"] != seed
            or recipe["arm"] != "weighted_baseline"
            or recipe["train_start"] != str(train.race_date.min())
            or recipe["train_end"] != str(train.race_date.max())
            or recipe["train_rows"] != len(train)
            or recipe["target_rows"] != len(target)
            or recipe["target_start"] != str(target.race_date.min())
            or recipe["target_end"] != str(target.race_date.max())
            or spec["features"] != base.NUM
            or spec["cats"] != base.CAT
            or spec["cat_maps"] != maps
            or spec["feature_order"] != base.NUM + base.CAT
            or spec["objective"] != "binary"
            or spec["training_cutoff"] != str(train.race_date.max())
            or spec["trained_for_year"] != year
            or spec["train_through"] != year - 1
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
        references[str((folder / "receipt.json").relative_to(ROOT))] = sha(
            folder / "receipt.json"
        )
        saved = member_dir("static", seed, year)
        receipt = json.loads((saved / "receipt.json").read_text())
        spec = json.loads((saved / "feature_spec.json").read_text())
        for name, expected in receipt["hashes"].items():
            if sha(saved / name) != expected:
                raise ValueError("Saved static84 control changed")
        relative = str((saved / "receipt.json").relative_to(STATIC_ROOT))
        if static_complete["new_fits"] != 24 or static_complete["receipts"].get(
            relative
        ) != sha(saved / "receipt.json"):
            raise ValueError("Saved V84 member is not in its completed fit")
        if (
            receipt["year"] != year
            or receipt["seed"] != seed
            or receipt["rounds"] != 300
            or receipt["arm"] != "variant"
            or receipt["smoke"]
            or receipt["train_rows"] != len(train)
            or receipt["training_cutoff"] != str(train.race_date.max())
            or receipt["target_rows"] != len(target)
            or receipt["train_key_sha256"] != train_key_sha
            or receipt["native_library_sha256"] != NATIVE_SHA
            or receipt["protocol_sha256"] != sha(STATIC_ROOT / "protocol.json")
            or not receipt["roundtrip_raw_bit_equal"]
            or receipt["roundtrip_max_abs_difference"] != 0.0
            or canonical(receipt["weight_info"]) != canonical(info)
            or spec["features"] != base.NUM + STATIC_EXTRA
            or spec["cats"] != base.CAT
            or spec["cat_maps"] != maps
            or spec["params"] != params
            or spec["feature_order"] != base.NUM + STATIC_EXTRA + base.CAT
            or spec["objective"] != "binary"
            or spec["training_cutoff"] != str(train.race_date.max())
            or spec["trained_for_year"] != year
            or spec["target_year"] != year
            or spec["train_through"] != year - 1
            or spec["weight_vector_sha256"] != info["vector_sha256"]
        ):
            raise ValueError("Saved V84 training recipe/weights/order/native differs")
        pd.testing.assert_frame_equal(
            pd.read_parquet(saved / "predictions.parquet", columns=models143.PRED_KEYS),
            target[models143.PRED_KEYS].reset_index(drop=True),
            check_exact=True,
        )
        references[str((saved / "receipt.json").relative_to(ROOT))] = sha(
            saved / "receipt.json"
        )
    return references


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
    controls = matched_controls(train, target, year, maps, info)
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
            pd.testing.assert_frame_equal(
                pd.read_parquet(folder / "predictions.parquet"), pred, check_exact=True
            )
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
                "runtime": runtime(),
                "matched_control_receipts_sha256": controls,
                "hashes": {
                    n: sha(folder / n)
                    for n in ("model.txt", "feature_spec.json", "predictions.parquet")
                },
            }
            write(folder / "receipt.json", receipt)
            result.append(receipt)
            print(
                f"birth_maturity_fit year={year} arm={arm} seed={seed} smoke={smoke} seconds={receipt['elapsed_s']:.1f}",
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
    expected = {
        str((member_dir("variant", s, y, out) / "receipt.json").relative_to(out))
        for y in YEARS
        for s in SEEDS
    }
    if set(receipts) != expected:
        raise ValueError("Actual fit count differs")
    write(
        out / "fit-complete.json",
        {
            "status": "PASS",
            "new_fits": 24,
            "new_calibrator_fits": 0,
            "runtime": runtime(),
            "elapsed_s": time.monotonic() - started,
            "receipts": receipts,
        },
    )


def ensemble(year, arm, out=OUT):
    ref, vectors = None, []
    for seed in SEEDS:
        folder = member_dir(arm, seed, year, out)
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
    expected = {
        str((member_dir("variant", s, y, out) / "receipt.json").relative_to(out))
        for y in YEARS
        for s in SEEDS
    }
    if complete["new_fits"] != 24 or set(complete["receipts"]) != expected:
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
    """One saved V84 full fit; no new birth maturity inputs, compare native bytes and raw/p."""
    out = Path(out).resolve()
    assert_native()
    evidence = preflight_evidence(out)
    d = prepared(out)
    train, target = (
        d.loc[d.year.lt(2026)].reset_index(drop=True),
        d.loc[d.year.eq(2026)].reset_index(drop=True),
    )
    weights, info = models143.training_weights(train, pd.read_parquet(WEIGHTS))
    maps = base.category_maps(train)
    matched_controls(train, target, 2026, maps, info)
    nums, order = base.NUM + STATIC_EXTRA, base.NUM + STATIC_EXTRA + base.CAT
    xtr, xte = (
        models143.design_matrix(train, maps, nums),
        models143.design_matrix(target, maps, nums),
    )
    folder = out / "neutral-aa"
    folder.mkdir(parents=True, exist_ok=False)
    params = dict(base.BASE_PARAMS, seed=1, objective="binary", metric="binary_logloss")
    started = time.monotonic()
    ds = lgb.Dataset(
        xtr,
        train.won.to_numpy(float),
        weight=weights,
        feature_name=order,
        categorical_feature=list(range(len(nums), len(order))),
    )
    model = lgb.train(params, ds, num_boost_round=300)
    model.save_model(str(folder / "model.txt"))
    previous = member_dir("static", 1, 2026)
    if sha(folder / "model.txt") != sha(previous / "model.txt"):
        raise ValueError("Neutral static84 300round model bytes differ")
    loaded = lgb.Booster(model_file=str(folder / "model.txt"))
    old = lgb.Booster(model_file=str(previous / "model.txt"))
    raw = model.predict(xte, raw_score=True, num_threads=1)
    np.testing.assert_array_equal(
        raw, loaded.predict(xte, raw_score=True, num_threads=1)
    )
    np.testing.assert_array_equal(raw, old.predict(xte, raw_score=True, num_threads=1))
    saved = pd.read_parquet(previous / "predictions.parquet")
    np.testing.assert_array_equal(raw, saved.raw_score)
    np.testing.assert_array_equal(expit(raw), saved.p)
    pred = target[models143.PRED_KEYS].copy()
    pred["raw_score"], pred["p"] = raw, expit(raw)
    with (folder / "predictions.parquet").open("xb") as stream:
        pred.to_parquet(stream, index=False)
    pd.testing.assert_frame_equal(
        pd.read_parquet(folder / "predictions.parquet"), pred, check_exact=True
    )
    verify_preflight_evidence(evidence)
    write(
        out / "neutral-aa-report.json",
        {
            "status": "PASS",
            "new_booster_fits": 1,
            "rounds": 300,
            "new_calibrator_fits": 0,
            "year": 2026,
            "seed": 1,
            "native_model_byte_equal": True,
            "all_target_raw_and_p_bit_equal": True,
            "elapsed_s": time.monotonic() - started,
            "weight_info": info,
            **evidence,
            "artifacts_sha256": {
                str(p.relative_to(ROOT)): sha(p)
                for p in folder.iterdir()
                if p.is_file()
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["smoke", "neutral-aa", "fit", "_year", "score"]
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "smoke":
        evidence = preflight_evidence(args.out)
        result = fit_year(2026, args.out, smoke=True)
        verify_preflight_evidence(evidence)
        write(
            args.out.resolve() / "smoke-report.json",
            {
                "status": "PASS",
                "small_fits": 1,
                "new_booster_fits": 1,
                "new_calibrator_fits": 0,
                "rounds": 3,
                "fits": result,
                **evidence,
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
