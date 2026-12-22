"""Byte-preserved V84 cohorts, annual inputs and target-free categorical proofs."""
# ruff: noqa: E402 -- materials pins native threads before imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

M = module("catboost_family_prepare_materials", HERE / "materials.py")
D = module("catboost_family_prepare_dependencies", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
import numpy as np
import pandas as pd

V, OUT, PLAN, COHORTS, KEYS = M.V, M.OUT, M.PLAN, M.COHORTS, M.KEYS
CONFIG = {"new_features": 0, "cohorts": COHORTS, "byte_copy": True,
    "target_free_categories": "training map Ccode or missing/unknown M; onehot max255",
    "new_fits": 0, "can_adopt": False, "eligible_for_verdict": False}

sha, read, write, verify_mapping = M.sha, M.read, M.write, M.verify_mapping

def parent_evidence():
    complete, protocol = read(V / "completion-validation.json"), read(V / "protocol.json")
    if (complete["status"] != "PASS" or complete["independent_preflight"] != "PASS"
            or complete["independent_full"] != "PASS" or complete["saved_body_selfcheck"] != "PASS"
            or complete["protocol_sha256"] != sha(V / "protocol.json")
            or complete["can_adopt"] or complete["eligible_for_verdict"]):
        raise ValueError("Original V84 complete/independent provenance differs")
    if read(V / "protocol-sha256.json")["sha256"] != sha(V / "protocol.json"):
        raise ValueError("Original V84 protocol sidecar differs")
    verify_mapping(protocol["input_and_source_sha256"])
    verify_mapping(read(V / "completion-output-sha256.json"))
    verify_mapping(read(V / "frozen-source-sha256.json"), V)
    summary = read(V / "input-summary.json")
    if summary["status"] != "PASS" or summary["observations"] != 747430:
        raise ValueError("Original V observation pool differs")
    verify_mapping(summary["prepared_sha256"], V)
    for cohort, (_, rows, races) in COHORTS.items():
        if summary["cohorts"][cohort]["rows"] != rows or summary["cohorts"][cohort]["races"] != races:
            raise ValueError("Original V cohort receipt differs")
    paths = [V / n for n in ("completion-validation.json", "protocol.json", "protocol-sha256.json",
        "completion-output-sha256.json", "frozen-source-sha256.json", "input-summary.json")]
    paths += [ROOT / n for n in protocol["input_and_source_sha256"]]
    paths += [ROOT / n for n in read(V / "completion-output-sha256.json")]
    paths += [V / n for n in read(V / "frozen-source-sha256.json")]
    paths += [V / n for n in summary["prepared_sha256"]]
    return sorted(set(paths))


def source_paths():
    return sorted(set([Path(__file__), Path(M.__file__), Path(D.__file__), PLAN,
        ROOT / "scripts/tests/test_catboost_family_materials_20261107.py",
        ROOT / "scripts/tests/test_catboost_family_prepare_20261107.py",
        *D.local_closure({"catboost_family_materials": Path(M.__file__), "catboost_family_prepare": Path(__file__)})]))


def runtime_evidence():
    M.assert_native()
    M.base_distributions_unchanged()
    verify_mapping(read(M.RUNTIME / "site-sha256.json"))
    runtime = read(M.RUNTIME / "runtime.json")
    install = read(M.RUNTIME / "install-catboost.json")
    if (runtime["status"] != "PASS" or install["exit_code"]
            or install["log_sha256"] != sha(M.RUNTIME / "install-catboost.log")):
        raise ValueError("Isolated runtime evidence differs")
    return sorted(set([M.RUNTIME / n for n in ("site-sha256.json", "runtime.json", "install-catboost.json",
        "install-catboost.log", "base-distributions-before.json")] + [ROOT / n for n in read(M.RUNTIME / "site-sha256.json")]))


def input_paths():
    return sorted(set([*parent_evidence(), *runtime_evidence(), ROOT / "artifacts/143-existing-feature-roi/weights.parquet",
        *[V / name for name, _, _ in COHORTS.values()]]))


def assert_original_unchanged(original, copied):
    pd.testing.assert_frame_equal(original, copied, check_exact=True)
    for c in original:
        if original[c].dtype.kind in "fc" and original[c].to_numpy().tobytes() != copied[c].to_numpy().tobytes():
            raise ValueError("Copied numeric bits changed")


def annual_proof(frame, oof):
    years = {}
    for year in M.YEARS:
        train = M.train_slice(frame, year)
        original = frame.loc[frame.year.lt(year)].reset_index(drop=True)
        assert_original_unchanged(original, train)
        maps = M.base.category_maps(train)
        weights, info = M.select_weights(train, oof)
        old_weights, old_info = M.models143.training_weights(original, oof)
        if weights.tobytes() != old_weights.tobytes() or info != old_info:
            raise ValueError("Annual training weight recipe/bytes differ")
        cb = M.catboost_matrix(train, maps)
        numeric = train[M.NUM].to_numpy(np.float32, copy=True)
        if numeric.tobytes() != cb[M.NUM].to_numpy(np.float32).tobytes():
            raise ValueError("CatBoost numeric float32 conversion differs")
        members = {}
        for seed in M.SEEDS:
            folder = M.baseline_dir(year, seed)
            receipt, spec = read(folder / "receipt.json"), read(folder / "feature_spec.json")
            verify_mapping(receipt["hashes"], folder)
            if (receipt["weight_info"] != info or receipt["train_rows"] != len(train)
                    or receipt["train_key_sha256"] != M.key_sha(train)
                    or spec["features"] != M.NUM or spec["cats"] != M.CAT or spec["cat_maps"] != maps
                    or spec["weight_vector_sha256"] != info["vector_sha256"]):
                raise ValueError("Original V84 annual inputs differ")
            members[str(seed)] = {"source_dir": str(folder.relative_to(ROOT)),
                "sha256": {n: sha(folder / n) for n in ("model.txt", "feature_spec.json", "receipt.json", "predictions.parquet")}}
        years[str(year)] = {"train_rows": len(train), "train_key_sha256": M.key_sha(train),
            "training_cutoff": str(train.race_date.max()), "maps": maps, "weight_info": info,
            "numeric_float32_sha256": hashlib.sha256(numeric.tobytes()).hexdigest(),
            "cb_categorical_tokens_sha256": hashlib.sha256(cb[M.CAT].to_csv(index=False).encode()).hexdigest(),
            "category_cardinalities_plus_missing": {c: len(maps[c]) + 1 for c in M.CAT}, "members": members}
        print(f"catboost_annual_proof year={year}", flush=True)
    return {"status": "PASS", "years": years, "baseline_members": 24, "new_fits": 0}


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = sorted(set(source_paths() + input_paths()))
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings,
        "prepare_invocations": 1, "runtime": M.runtime()})
    copies = {}
    for p in source_paths():
        dest = out / "prepare-source" / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        copies[str(dest.relative_to(out))] = sha(dest)
    write(out / "prepare-source-sha256.json", copies)
    cohorts = {}
    for cohort, (name, rows, races) in COHORTS.items():
        shutil.copyfile(V / name, out / name)
        if sha(V / name) != sha(out / name):
            raise ValueError("Original parquet copy bytes differ")
        frame = pd.read_parquet(out / name)
        assert_original_unchanged(pd.read_parquet(V / name), frame)
        if len(frame) != rows or frame.race_id.nunique() != races:
            raise ValueError("Original cohort population differs")
        cohorts[cohort] = {"rows": rows, "races": races, "days": int(frame.race_date.nunique()),
            "min_date": str(frame.race_date.min()), "max_date": str(frame.race_date.max()),
            "parquet_byte_equal": True, "original_all_columns_bits_unchanged": True}
    frame = pd.read_parquet(out / "prepared-input.parquet")
    target = frame.loc[frame.year.isin(M.YEARS)]
    if (len(target), target.race_id.nunique(), target.race_date.nunique()) != (343883, 24855, 807):
        raise ValueError("Fixed long score population differs")
    proof = annual_proof(frame, pd.read_parquet(ROOT / "artifacts/143-existing-feature-roi/weights.parquet"))
    write(out / "annual-reuse-proof.json", proof)
    verify_mapping(bindings)
    verify_mapping(copies, out)
    summary = {"status": "PASS", "cohorts": cohorts, "new_features": 0, "prepare_invocations": 1,
        "new_fits": 0, "source_and_inputs_unchanged_after": True, "evaluation": {"rows": 343883, "races": 24855, "days": 807},
        "prepared_sha256": {n: sha(out / n) for n, _, _ in COHORTS.values()},
        "annual_proof_sha256": sha(out / "annual-reuse-proof.json"), "elapsed_seconds": time.monotonic() - started}
    write(out / "input-summary.json", summary)
    outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    write(out / "prepare-receipt.json", {"status": "PASS", "hashes": outputs, "prepare_invocations": 1, "new_fits": 0})
    outputs["prepare-receipt.json"] = sha(out / "prepare-receipt.json")
    write(out / "prepare-output-sha256.json", outputs)
    print(M.canonical({"status": "PASS", "cohorts": cohorts, "elapsed_seconds": time.monotonic() - started}), flush=True)


run = prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)

