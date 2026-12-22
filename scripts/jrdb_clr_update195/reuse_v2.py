"""Prove training equivalence for 54 saved parents, without loading a Booster.

Checks the old physical receipts against the pre-195 preservation snapshot and
rebuilds eligibility, training-only categories, keys and groups independently.
Only declared current prediction cohorts are reused; no fitted state changes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset as D

GUARD = D.BASE / "before-research.json"
GUARD_SHA = "1964964352d69502cbef1428a56b46960a4688c15f235c322e4e01f2f767788d"
SUPPLEMENT = D.BASE / "before-research-additional-inputs.json"
SUPPLEMENT_SHA = "6ef5e5db50ff2bfa75960f4d9e38ace2474aa325f3b0eb5c5df1ff62b5b696a7"
REG_PATHS = {
    "182": D.ROOT / "artifacts/jrdb-feature-probe182/training/registration.json",
    "190": D.ROOT / "artifacts/jrdb-race-probe190/training/registration.json",
    "193": D.ROOT / "artifacts/jrdb-refresh193/training/registration.json",
}
QUAL = [
    "result_status",
    "finish_order",
    "won",
    "complete_results",
    "race_ok",
    "field_size",
]


def seal(value, key):
    D.require(
        value[key] == D.identity({k: v for k, v in value.items() if k != key}),
        "195_REUSE_JSON_SEAL_CHANGED",
    )
    return value


def extended_protection(
    before, supplement, registration, *, parent_guard_file_sha, registration_file_sha
):
    """Add exactly one old-registration-declared dataset, never a generic bypass."""
    seal(before, "guard_sha")
    seal(supplement, "supplement_sha")
    seal(registration, "registration_sha")
    reg_path = str(REG_PATHS["182"])
    dataset = registration["dataset"]["C112"]
    exact_edge = {
        str(
            D.ROOT / "artifacts/jrdb-feature-probe181/dataset/featuresT.parquet"
        ): "5243bfac4c1ead68e136e2a647352e66e4f453925f6d50407fbecc733175d0d6"
    }
    provenance = {
        "dataset_key": "C112",
        "descriptor": dataset,
        "registration_path": reg_path,
        "registration_file_sha": registration_file_sha,
        "registration_sha": registration["registration_sha"],
    }
    D.require(
        parent_guard_file_sha == GUARD_SHA
        and supplement["status"] == "EXACT_REGISTERED_DATASET_EDGE_SUPPLEMENT"
        and supplement["parent_guard_path"] == str(GUARD)
        and supplement["parent_guard_file_sha"] == GUARD_SHA
        and supplement["parent_guard_sha"] == before["guard_sha"]
        and before["protected_files"].get(reg_path) == registration_file_sha
        and supplement["provenance"] == provenance
        and supplement["additional_files"] == exact_edge
        and {dataset["path"]: dataset["file_sha"]} == exact_edge
        and not (set(exact_edge) & set(before["protected_files"]))
        and before["count"] == len(before["protected_files"]) == 17920
        and supplement["old_guard_count"] == 17920
        and supplement["extended_count"] == 17921,
        "195_REUSE_EXACT_ONE_REGISTERED_EDGE_REQUIRED",
    )
    return {**before["protected_files"], **exact_edge}


def eligible(original):
    """Same frozen whole-field criteria, independently implemented here."""
    D.require(
        not original.duplicated(["race_id", "horse_id"]).any()
        and not original.duplicated(["race_id", "horse_number"]).any(),
        "195_REUSE_KEYS_AMBIGUOUS",
    )
    frame = original.copy()
    rank = pd.to_numeric(frame.finish_order, errors="coerce")
    finished = frame.result_status.eq("finished")
    valid_rank = (rank.between(1, 18) & rank.eq(np.floor(rank))).fillna(False)
    ok = frame.result_status.isin(["finished", "stopped", "disqualified"])
    ok &= (~finished) | valid_rank
    ok &= frame.won.isin([0, 1]) & frame.won.eq(finished & rank.eq(1))
    ok &= frame.complete_results.fillna(False).astype(bool)
    ok &= frame.race_ok.fillna(False).astype(bool)
    n = frame.groupby("race_id").horse_id.transform("size")
    ok &= n.eq(frame.field_size) & n.ge(2)
    keep = ok.groupby(frame.race_id).transform("all")
    keep &= frame.won.groupby(frame.race_id).transform("sum").eq(1)
    return (
        frame.loc[keep].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    )


def keys_sha(frame):
    raw = pd.util.hash_pandas_object(frame[D.KEYS], index=False).to_numpy("uint64")
    return hashlib.sha256(raw.tobytes()).hexdigest()


def train_maps(frame, columns):
    maps, observed = {}, {}
    for column in columns:
        D.require(not column.endswith("facility_name"), "195_REUSE_UNAPPROVED_FACILITY")
        vocabulary = {}
        for value in frame[column].array:
            if pd.isna(value):
                continue
            token = str(value)
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
        maps[column] = vocabulary
        observed[column] = {token: token for token in vocabulary}
    return maps, observed


def group_profile(frame):
    race = frame.race_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(frame)]).astype("<i8")
    D.require(
        len(set(race[starts])) == len(starts)
        and (sizes >= 2).all()
        and np.array_equal(np.repeat(sizes, sizes), frame.field_size.to_numpy())
        and np.array_equal(
            np.add.reduceat(frame.won.to_numpy(float), starts), np.ones(len(starts))
        ),
        "195_REUSE_TRAIN_GROUP_INVALID",
    )
    return {
        "races": len(sizes),
        "rows": len(frame),
        "sizes_sha256_int64_le": hashlib.sha256(sizes.tobytes()).hexdigest(),
        "complete_unique_winner_checked": True,
    }


def jobs():
    result = []
    for study, arm in (("182", "C112"), ("190", "CLR")):
        for year, count in ((2025, 3), (2026, 15)):
            for seed in range(1, count + 1):
                job = {"arm": arm, "year": year, "seed": seed}
                result.append((study, f"{arm}/year={year}/seed={seed}", job))
    for cohort, count in (("broad", 3), ("latest", 15)):
        for seed in range(1, count + 1):
            job = {"arm": "CLR", "cohort": cohort, "seed": seed}
            result.append(("193", f"CLR/cohort={cohort}/seed={seed}", job))
    return result


def saved_parents(descriptors):
    def subset(study, arm, scope, count):
        return [
            descriptors[f"{study}:{arm}/{scope}/seed={s}"] for s in range(1, count + 1)
        ]

    result = {}
    for fold, year, count in (
        ("h1_2025", 2025, 3),
        ("h1_2026", 2026, 3),
        ("h2_2026", 2026, 3),
        ("latest", 2026, 15),
    ):
        old = subset("190", "CLR", f"year={year}", count)
        standard = (
            subset("193", "CLR", "cohort=broad", 3)
            if fold == "h2_2026"
            else subset("193", "CLR", "cohort=latest", 15)
            if fold == "latest"
            else old
        )
        result[fold] = {
            "112": subset("182", "C112", f"year={year}", count),
            "business_clr": old,
            "standard_clr": standard,
        }
    return result


def native_header(path, features):
    """Read native text structure, never instantiate or invoke a model."""
    header, trees = {}, 0
    with Path(path).open() as stream:
        for line in stream:
            if line.startswith("Tree="):
                trees += 1
            if not trees and "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                header[key] = value
    D.require(
        trees == 300
        and header.get("num_class") == "1"
        and header.get("num_tree_per_iteration") == "1"
        and header.get("max_feature_idx") == str(len(features) - 1)
        and header.get("feature_names", "").split() == features,
        "195_REUSE_NATIVE_PROFILE_CHANGED",
    )
    return {"trees": trees, "features": len(features), "Booster_loaded": False}


def audit_reused_training(dataset_path, out):
    """dataset_path is the sealed195 manifest, out a new owned JSON proof path."""
    started = dt.datetime.now(dt.UTC).isoformat()
    out = Path(out).resolve()
    D.require(
        out.is_relative_to(D.BASE.resolve()) and not out.exists(),
        "195_REUSE_NEW_OWNED_OUTPUT_REQUIRED",
    )
    D.require(D.file_sha(GUARD) == GUARD_SHA, "195_REUSE_BEFORE_SNAPSHOT_CHANGED")
    before = seal(json.loads(GUARD.read_bytes()), "guard_sha")
    D.require(
        D.file_sha(SUPPLEMENT) == SUPPLEMENT_SHA, "195_REUSE_EDGE_SUPPLEMENT_CHANGED"
    )
    registration_file_sha = D.file_sha(REG_PATHS["182"])
    protected = extended_protection(
        before,
        json.loads(SUPPLEMENT.read_bytes()),
        json.loads(REG_PATHS["182"].read_bytes()),
        parent_guard_file_sha=D.file_sha(GUARD),
        registration_file_sha=registration_file_sha,
    )
    refs = {
        str(GUARD): GUARD_SHA,
        str(SUPPLEMENT): SUPPLEMENT_SHA,
        str(REG_PATHS["182"]): registration_file_sha,
    }

    def pinned(path, expected=None, old=True):
        path = str(Path(path).resolve())
        expected = protected.get(path) if expected is None else expected
        D.require(
            expected is not None and (not old or protected.get(path) == expected),
            "195_REUSE_NOT_IN_OLD_PROTECTION",
        )
        D.require(D.file_sha(path) == expected, "195_REUSE_PHYSICAL_SOURCE_CHANGED")
        if path in refs:
            D.require(refs[path] == expected, "195_REUSE_CONFLICTING_PIN")
        refs[path] = expected
        return Path(path)

    manifest_path = Path(dataset_path).resolve()
    pinned(manifest_path, D.file_sha(manifest_path), old=False)
    data = seal(json.loads(manifest_path.read_bytes()), "manifest_sha")
    D.require(
        data["status"] == "DATA_READY" and data["schema_sha"] == D.SCHEMA_SHA,
        "195_REUSE_CANONICAL_DATASET_REQUIRED",
    )
    for p, h in data["code_hashes"].items():
        pinned(p, h, old=False)
    path = pinned(data["dataset"]["path"], data["dataset"]["file_sha"], old=False)
    current = eligible(pd.read_parquet(path))
    D.require(len(current) == 896500, "195_REUSE_ELIGIBLE_POPULATION_DIFFERS")
    descriptors, equivalence = {}, []
    for study in ("182", "190", "193"):
        reg_path = pinned(REG_PATHS[study])
        reg = seal(json.loads(reg_path.read_bytes()), "registration_sha")
        arm = "C112" if study == "182" else "CLR"
        parent_data = reg["dataset"][arm]
        source = pinned(parent_data["path"], parent_data["file_sha"])
        old = eligible(pd.read_parquet(source))
        training_cache = {}
        for job_study, rid, job in jobs():
            if job_study != study:
                continue
            receipt_path = pinned(
                Path(reg["artifact_root"]) / "completed" / (rid + ".json")
            )
            receipt = seal(json.loads(receipt_path.read_bytes()), "receipt_sha")
            D.require(
                receipt["status"] == "COMPLETED"
                and receipt["job"] == job
                and receipt["registration_sha"] == reg["registration_sha"],
                "195_REUSE_COMPLETED_JOB_CHANGED",
            )
            directory = Path(reg["artifact_root"]) / receipt["output"]
            for relative, digest in receipt["files"].items():
                pinned(Path(reg["artifact_root"]) / relative, digest)
            model_path = pinned(directory / "model.txt")
            model_manifest_path = pinned(directory / "manifest.json")
            model = seal(json.loads(model_manifest_path.read_bytes()), "manifest_sha")
            num, cat = model["numeric"], model["categorical"]
            D.require(
                model["job"] == job
                and model["registration_sha"] == reg["registration_sha"]
                and model["model_sha"] == refs[str(model_path)]
                and model["features"] == num + cat
                and len(num + cat) == (112 if study == "182" else 146)
                and len(cat) == 26
                and model["rows_file_sha"] == parent_data["file_sha"]
                and model["rounds"] == model["actual_iterations"] == 300,
                "195_REUSE_MODEL_BINDING_CHANGED",
            )
            spec_path = pinned(
                directory / "feature_spec.json", model["feature_spec_sha"]
            )
            spec = json.loads(spec_path.read_bytes())
            D.require(
                all(model.get(k) == v for k, v in spec.items()),
                "195_REUSE_FEATURE_SPEC_CHANGED",
            )
            cutoff = model["training_cutoff"]
            expected_cutoff = (
                f"{job['year'] - 1}-12-31"
                if study != "193"
                else "2026-06-30"
                if job["cohort"] == "broad"
                else "2026-11-01"
            )
            D.require(
                cutoff == expected_cutoff and model["train_from"] == "2007-01-01",
                "195_REUSE_TRAINING_WINDOW_CHANGED",
            )
            cache_key = cutoff, tuple(num), tuple(cat)
            if cache_key not in training_cache:
                selected = list(dict.fromkeys(D.KEYS + num + cat + QUAL))
                old_days, new_days = (
                    pd.to_datetime(old.race_date),
                    pd.to_datetime(current.race_date),
                )
                a = old.loc[
                    old_days.between("2007-01-01", cutoff), selected
                ].reset_index(drop=True)
                b = current.loc[
                    new_days.between("2007-01-01", cutoff), selected
                ].reset_index(drop=True)
                pd.testing.assert_frame_equal(a, b, check_exact=True)
                maps, observed = train_maps(b, cat)
                training_cache[cache_key] = {
                    "cutoff": cutoff,
                    "rows": len(b),
                    "keys_sha": keys_sha(b),
                    "group_profile": group_profile(b),
                    "cat_maps": maps,
                    "observed_categories": observed,
                    "all_keys_feature_cells_dtypes_labels_exact": True,
                    "feature_dtypes": {c: str(b[c].dtype) for c in num + cat},
                    "labels_sha_float64_le": hashlib.sha256(
                        b.won.to_numpy(dtype="<f8").tobytes()
                    ).hexdigest(),
                    "study": study,
                    "source_dataset": {
                        "path": str(source),
                        "file_sha": parent_data["file_sha"],
                    },
                }
                equivalence.append(training_cache[cache_key])
            proof = training_cache[cache_key]
            D.require(
                model["training_rows"] == proof["rows"]
                and model["train_keys_sha"] == proof["keys_sha"]
                and model["cat_maps"] == proof["cat_maps"]
                and model["observed_categories"] == proof["observed_categories"],
                "195_REUSE_TRAINING_IDENTITY_CHANGED",
            )
            params = (
                reg["params"] if study == "182" else reg["recipes"]["CLR"]["params"]
            )
            D.require(
                model["params"] == {**params, "seed": job["seed"]},
                "195_REUSE_PARAMS_CHANGED",
            )
            if study != "182":
                D.require(
                    model["training_group_profile"] == proof["group_profile"]
                    and model["training_weights"]
                    == {
                        "definition": "uniform",
                        "cutoff": cutoff,
                        "rows": proof["rows"],
                        "sha256_float64_le": hashlib.sha256(
                            np.ones(proof["rows"], dtype="<f8").tobytes()
                        ).hexdigest(),
                        "min": 1.0,
                        "max": 1.0,
                        "mean": 1.0,
                        "applied_to_dataset": False,
                    },
                    "195_REUSE_GROUP_OR_WEIGHT_CHANGED",
                )
                D.require(
                    model["objective_profile"] == reg["conditional_objective_profile"]
                    and model["recipe"] == reg["recipes"]["CLR"],
                    "195_REUSE_OBJECTIVE_RECIPE_CHANGED",
                )
            native = native_header(model_path, num + cat)
            descriptors[f"{study}:{rid}"] = {
                "study": study,
                "job": job,
                "seed": job["seed"],
                "model_path": str(model_path),
                "model_file_sha": refs[str(model_path)],
                "manifest_path": str(model_manifest_path),
                "manifest_file_sha": refs[str(model_manifest_path)],
                "manifest_sha": model["manifest_sha"],
                "receipt_path": str(receipt_path),
                "receipt_file_sha": refs[str(receipt_path)],
                "receipt_sha": receipt["receipt_sha"],
                "registration_path": str(reg_path),
                "registration_file_sha": refs[str(reg_path)],
                "registration_sha": reg["registration_sha"],
                "source_dataset_path": str(source),
                "source_dataset_file_sha": parent_data["file_sha"],
                "training_cutoff": cutoff,
                "training_rows": proof["rows"],
                "training_keys_sha": proof["keys_sha"],
                "features": num + cat,
                "numeric": num,
                "categorical": cat,
                "params": model["params"],
                "rounds": 300,
                "native_text_profile": native,
            }
        del old
    D.require(len(descriptors) == 54, "195_REUSE_EXACT54_REQUIRED")
    pins = {
        str(Path(__file__).resolve()): D.file_sha(__file__),
        **{p: D.file_sha(p) for p in D.required_code_paths()},
    }
    refs.update(pins)
    D.require(
        all(D.file_sha(p) == h for p, h in refs.items()),
        "195_REUSE_INPUT_CHANGED_DURING_AUDIT",
    )
    value = {
        "status": "PASS",
        "kind": "EXACT_SAVED_PARENT_TRAINING_REUSE_195",
        "dataset_manifest_path": str(manifest_path),
        "dataset_manifest_file_sha": refs[str(manifest_path)],
        "dataset_file_sha": data["dataset"]["file_sha"],
        "before_research_path": str(GUARD),
        "before_research_file_sha": GUARD_SHA,
        "additional_input_supplement_path": str(SUPPLEMENT),
        "additional_input_supplement_file_sha": SUPPLEMENT_SHA,
        "extended_protection_count": len(protected),
        "descriptor_map": descriptors,
        "saved_parents": saved_parents(descriptors),
        "distinct_parents": 54,
        "training_equivalence": equivalence,
        "code_hashes": pins,
        "physical_references": refs,
        "started_at": started,
        "ended_at": dt.datetime.now(dt.UTC).isoformat(),
        "fits": 0,
        "native_inference": 0,
        "Booster_loads": 0,
        "HTTP": 0,
        "database_connections": 0,
        "old_artifact_writes": 0,
        "all_old_parent_training_data_exact": True,
    }
    value["reuse_sha"] = D.identity(value)
    out.parent.mkdir(parents=True, exist_ok=True)
    D._write_json(out, value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit_reused_training(args.dataset_manifest, args.out)
    print(
        json.dumps(
            {
                "status": result["status"],
                "parents": result["distinct_parents"],
                "reuse_sha": result["reuse_sha"],
            }
        )
    )


if __name__ == "__main__":
    main()
