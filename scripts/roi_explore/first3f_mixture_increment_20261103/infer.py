"""File-only preweight replay of the forty-two saved 136C outer predictors."""
# ruff: noqa: E402 -- thread limits must precede native numerical imports.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import importlib.util
import json
import pickle
import platform
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import scipy.interpolate._interpolate as scipy_interpolate
import sklearn
import sklearn._isotonic as sklearn_isotonic_native
import sklearn.isotonic as sklearn_isotonic

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "artifacts/first3f-scarcity-recheck-20261103"
WALK = ROOT / "artifacts/130-mixture-preweight-walkforward"
HELPERS = Path(__file__).resolve().parent.parent / "first3f_scarcity_recheck_20261103"
for _package in ("db", "features", "training", "eval", "probability", "serving"):
    sys.path.insert(0, str(ROOT / _package / "src"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_module("mixture136_saved_serializer", HELPERS / "serialize.py")
D = load_module("mixture136_static_dependencies", HELPERS / "dependencies.py")
from horseracing_features.weight_mask import WEIGHT_MASK_COLUMNS

YEARS, SEEDS, ARMS = tuple(range(2020, 2027)), (42, 43, 44), ("control", "candidate")
KEYS = ["race_id", "horse_id"]
PROBABILITY_COLUMNS = ["p_raw_softmax", "p_isotonic_unscaled", "p_win", "p_top2", "p_top3"]
INFERENCE_CONFIG = {
    "version": 1, "new_fits": 0, "years": list(YEARS), "seeds": list(SEEDS), "arms": list(ARMS),
    "input": "saved natural 125-column yearly frame; unchanged historical first3f missingness",
    "regime": "preweight", "weight_mask_columns": list(WEIGHT_MASK_COLUMNS),
    "previous_weight": "preserved", "base_eps": 1e-6, "stage_discount": None,
    "control_acceptance": "all valid three heads bit equal to same seed/year 130 preweight cache",
    "reload_acceptance": "all valid five probability columns bit equal after a second file load",
    "max_workers": 2, "threads_each": 1, "smoke": {"year": 2026, "seed": 42, "races": 3},
}
sha, write = S.sha, S.write_json


def read_json(path):
    return json.loads(Path(path).read_text())


def runtime():
    if os.environ.get("HORSERACING_QUERY_BAGGING_LIB"):
        raise ValueError("Original installed native library is required")
    native = Path(lgb.basic._LIB._name).resolve()
    old = read_json(PRIOR / "protocol.json")["runtime"]
    if str(native) != old["native_path"] or sha(native) != old["native_sha256"]:
        raise ValueError("Native library differs from the saved recheck")
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "native_path": str(native), "native_sha256": sha(native), "threads": 1,
            "isotonic_runtime_sha256": {str(Path(m.__file__).resolve().relative_to(ROOT)): sha(m.__file__)
                for m in (sklearn_isotonic, sklearn_isotonic_native, scipy_interpolate)}}


def source_paths():
    paths = D.local_closure({"mixture_inference": Path(__file__),
                            "mixture_saved_serializer": HELPERS / "serialize.py"})
    paths += [Path(__file__), HELPERS / "serialize.py", HELPERS / "dependencies.py",
              ROOT / "scripts/tests/test_first3f_mixture_increment_infer_20261103.py",
              Path(lgb.basic._LIB._name).resolve()]
    paths += [Path(m.__file__).resolve() for m in
              (sklearn_isotonic, sklearn_isotonic_native, scipy_interpolate)]
    return sorted(set(paths))


def fit_folder(year, seed, arm):
    return PRIOR / "fits" / f"year_{year}" / f"seed_{seed}" / arm


def job_inputs(year, seed, arm):
    folder = fit_folder(year, seed, arm)
    files = [PRIOR / "protocol.json", PRIOR / "protocol-sha256.json", PRIOR / "fit-complete.json",
             PRIOR / "input-receipt.json", PRIOR / "inputs" / f"{year}-natural.parquet",
             folder / "receipt.json", folder / "predictions-natural.parquet",
             *[folder / "outer" / f for f in ("model.txt", "calibrator.pkl", "preprocessor.pkl", "metadata.json")]]
    if arm == "control":
        files += [WALK / "cache" / f"joint-{seed}-{year}.pkl",
                  WALK / "receipts" / f"joint-{seed}-{year}.json"]
    return files


def input_paths():
    return sorted({p for y in YEARS for s in SEEDS for a in ARMS for p in job_inputs(y, s, a)})


def check_hashes(hashes, paths=None):
    names = list(hashes) if paths is None else [str(Path(p).resolve().relative_to(ROOT)) for p in paths]
    for name in names:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or name not in hashes or sha(path) != hashes[name]:
            raise ValueError(f"Frozen input/source mismatch: {name}")


def verify(out, paths=None):
    out = Path(out)
    document = read_json(out / "protocol.json")
    if document["config"]["inference"] != INFERENCE_CONFIG or document["inference_runtime"] != runtime():
        raise ValueError("Frozen inference configuration/runtime differs")
    sidecar = out / "protocol-sha256.json"
    if sidecar.exists() and read_json(sidecar)["sha256"] != sha(out / "protocol.json"):
        raise ValueError("Protocol sidecar differs")
    hashes = document["input_and_source_sha256"]
    required = source_paths() + input_paths() if paths is None else paths
    for path in required:
        if str(Path(path).resolve().relative_to(ROOT)) not in hashes:
            raise ValueError(f"Missing protocol binding: {path}")
    check_hashes(hashes, paths)
    return document


def verify_saved_job(year, seed, arm):
    """Verify original receipt and model bytes before opening any saved pickle."""
    folder = fit_folder(year, seed, arm)
    receipt = read_json(folder / "receipt.json")
    complete = read_json(PRIOR / "fit-complete.json")
    name = str((folder / "receipt.json").relative_to(PRIOR))
    if (receipt["year"], receipt["seed"], receipt["arm"]) != (year, seed, arm):
        raise ValueError("Source receipt identity differs")
    if complete["receipt_sha256"][name] != sha(folder / "receipt.json"):
        raise ValueError("Source receipt is not the completed fit")
    if receipt["protocol_sha256"] != sha(PRIOR / "protocol.json"):
        raise ValueError("Source model belongs to another protocol")
    for name in ("outer/model.txt", "outer/calibrator.pkl", "outer/preprocessor.pkl", "outer/metadata.json",
                 "predictions-natural.parquet"):
        if sha(folder / name) != receipt["hashes"][name]:
            raise ValueError(f"Source saved model/input changed: {name}")
    input_name = str((PRIOR / "inputs" / f"{year}-natural.parquet").relative_to(ROOT))
    old = read_json(PRIOR / "protocol.json")
    if sha(ROOT / input_name) != old["input_and_source_sha256"][input_name]:
        raise ValueError("Source natural input changed")
    return receipt


def preweight(rows):
    if not set(WEIGHT_MASK_COLUMNS).issubset(rows):
        raise ValueError("Missing registered same-day weight columns")
    result = rows.copy()
    result.loc[:, list(WEIGHT_MASK_COLUMNS)] = np.nan
    pd.testing.assert_frame_equal(rows.drop(columns=list(WEIGHT_MASK_COLUMNS)),
                                  result.drop(columns=list(WEIGHT_MASK_COLUMNS)))
    return result


def predict_frame(model, rows, template):
    if rows.duplicated(KEYS).any() or template.duplicated(KEYS).any():
        raise ValueError("Duplicate prediction identity")
    if set(map(tuple, rows[KEYS].to_numpy())) != set(map(tuple, template[KEYS].to_numpy())):
        raise ValueError("Input/template started field differs")
    output = template.copy()
    groups = {race: g for race, g in rows.groupby("race_id", sort=False, observed=True)}
    for race_id, group in template.groupby("race_id", sort=False, observed=True):
        data = groups[race_id].set_index("horse_id").loc[group.horse_id].reset_index()
        if not data.race_date.astype(str).eq(group.race_date.astype(str).to_numpy()).all():
            raise ValueError("Input/template date differs")
        context = SimpleNamespace(started_horses=[SimpleNamespace(horse_id=h) for h in group.horse_id])
        raw, unscaled, heads = S.predict_loaded(model, context, data)
        output.loc[group.index, PROBABILITY_COLUMNS] = np.column_stack((raw, unscaled, heads))
    pd.testing.assert_frame_equal(template.drop(columns=PROBABILITY_COLUMNS), output.drop(columns=PROBABILITY_COLUMNS))
    if not np.isfinite(output[PROBABILITY_COLUMNS].to_numpy()).all():
        raise ValueError("Nonfinite replay probability")
    return output


def compare_cached(frame, predictions):
    if set(frame.race_id) != set(predictions):
        raise ValueError("Control cache race coverage differs")
    for race, group in frame.groupby("race_id", sort=False, observed=True):
        cache = predictions[race]
        if set(group.horse_id) != set(cache):
            raise ValueError("Control cache started field differs")
    expected = np.asarray([predictions[r][h] for r, h in zip(frame.race_id, frame.horse_id, strict=True)])
    actual = frame[["p_win", "p_top2", "p_top3"]].to_numpy()
    np.testing.assert_array_equal(actual, expected, err_msg="Saved control is not the original 130 member")
    return {"three_heads_bit_equal": True, "maximum_difference": 0., "races": len(predictions), "rows": len(frame)}


def load_cache(year, seed):
    path = WALK / "cache" / f"joint-{seed}-{year}.pkl"
    receipt = read_json(WALK / "receipts" / f"joint-{seed}-{year}.json")
    if receipt["cache_sha256"] != sha(path) or receipt["member"] != f"joint-{seed}" or receipt["year"] != year:
        raise ValueError("Original 130 cache receipt differs")
    with path.open("rb") as stream:
        cache = pickle.load(stream)
    if cache["member"] != f"joint-{seed}" or cache["year"] != year or cache["smoke"]:
        raise ValueError("Original 130 cache identity differs")
    return cache["predictions"]


def infer_job(out, year, seed, arm, smoke=False):
    if year not in YEARS or seed not in SEEDS or arm not in ARMS:
        raise ValueError("Unregistered inference identity")
    active_runtime = runtime()
    out = Path(out)
    checks = source_paths() + job_inputs(year, seed, arm)
    if not smoke:
        verify(out, checks)
    source_receipt = verify_saved_job(year, seed, arm)
    destination = out / ("smoke" if smoke else "member-predictions") / f"year_{year}" / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{arm}-preweight.parquet"
    receipt_path = path.with_suffix(".receipt.json")
    if path.exists() or receipt_path.exists():
        raise FileExistsError("Inference output exists; preserve and diagnose before retry")
    started = time.monotonic()
    rows = pd.read_parquet(PRIOR / "inputs" / f"{year}-natural.parquet")
    template = pd.read_parquet(fit_folder(year, seed, arm) / "predictions-natural.parquet")
    if smoke:
        ids = template.race_id.drop_duplicates().iloc[:INFERENCE_CONFIG["smoke"]["races"]]
        template = template[template.race_id.isin(ids)].reset_index(drop=True)
        rows = rows[rows.race_id.isin(ids)].reset_index(drop=True)
    if len(rows) != len(template):
        raise ValueError("All valid input/template row counts differ")
    masked = preweight(rows)
    model = S.load_saved(fit_folder(year, seed, arm) / "outer")
    result = predict_frame(model, masked, template)
    reloaded = S.load_saved(fit_folder(year, seed, arm) / "outer")
    replay = predict_frame(reloaded, masked, template)
    pd.testing.assert_frame_equal(result, replay, check_exact=True)
    parity = None
    if arm == "control":
        cache = load_cache(year, seed)
        if smoke:
            cache = {reg: {k: v for k, v in races.items() if k in set(template.race_id)}
                     for reg, races in cache.items()}
        parity = {"preweight": compare_cached(result, cache["preweight"]),
                  "full_natural": compare_cached(template, cache["full"])}
    result.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(result, pd.read_parquet(path), check_exact=True)
    roundtrip = {"status": "PASS", "second_model_load_all_five_probability_columns_bit_equal": True,
                 "parquet_exact": True, "metadata_and_teachers_unchanged": True, "control_130": parity}
    roundtrip_path = path.with_suffix(".roundtrip.json")
    write(roundtrip_path, roundtrip)
    if not smoke:
        verify(out, checks)
    write(receipt_path, {"year": year, "seed": seed, "arm": arm, "regime": "preweight", "smoke": smoke,
        "new_fits": 0, "runtime": active_runtime, "config": INFERENCE_CONFIG,
        "protocol_sha256": None if smoke else sha(out / "protocol.json"),
        "source_receipt_sha256": sha(fit_folder(year, seed, arm) / "receipt.json"),
        "source_model_hashes": {k: v for k, v in source_receipt["hashes"].items() if k.startswith("outer/")},
        "source_and_inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in checks},
        "rows": len(result), "races": int(result.race_id.nunique()), "elapsed_seconds": time.monotonic()-started,
        "hashes": {path.name: sha(path), roundtrip_path.name: sha(roundtrip_path)}, "roundtrip": roundtrip})
    print(f"inference_completed year={year} seed={seed} arm={arm} smoke={smoke} rows={len(result)}", flush=True)


def run(out, workers):
    if workers not in (1, 2):
        raise ValueError("At most two single-thread workers")
    verify(out)
    jobs = iter((y, s, a) for y in reversed(YEARS) for s in SEEDS for a in ARMS)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}

        def submit(job):
            y, s, a = job
            command = [sys.executable, str(Path(__file__).resolve()), "_job", "--out", str(Path(out).resolve()),
                       "--year", str(y), "--seed", str(s), "--arm", a]
            active[pool.submit(subprocess.run, command, check=True)] = job

        for _ in range(workers):
            submit(next(jobs))
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            for future in done:
                del active[future]
            for _ in done:
                job = next(jobs, None)
                if job is not None:
                    submit(job)
    verify(out)
    write(Path(out) / "inference-complete.json", {"status": "PASS", "new_fits": 0, "outer_models_replayed": 42,
          "control_130_preweight_full_parity_pairs": 21, "elapsed_seconds": time.monotonic()-started,
          "protocol_sha256": sha(Path(out) / "protocol.json"),
          "receipts": {str(p.relative_to(out)): sha(p) for p in sorted(Path(out).glob("member-predictions/**/*.receipt.json"))}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "infer", "_job"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--year", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.command == "smoke":
        for arm in ARMS:
            infer_job(args.out, 2026, 42, arm, smoke=True)
        write(args.out / "smoke" / "report.json", {"status": "PASS", "new_fits": 0, "runtime": runtime(),
              "config": INFERENCE_CONFIG, "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}})
    elif args.command == "infer":
        run(args.out, args.workers)
    else:
        infer_job(args.out, args.year, args.seed, args.arm)


if __name__ == "__main__":
    main()
