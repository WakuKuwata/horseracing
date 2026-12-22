"""Current-source preservation and exact three-fit reuse proof; never fit a model.

Historical195 receipts remain source receipts. No196 START/END is manufactured
for reused weights, and no historical runtime exception is introduced here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

OLD_BASE = C.ROOT / "artifacts/jrdb-clr-update195"
ROOT_PROOFS = {
    str(
        OLD_BASE / "reviews/scientific-terminal.json"
    ): "bfd7ed6fb7ad03e314b704471ef12097c4e43b1929639c7989e2e83b55d76a08",
    str(
        OLD_BASE / "acceptance.json"
    ): "e12ddab0cf62c1fc7fdc85291433857ad04084b53266bcd3f5997b6766694477",
    str(
        OLD_BASE / "reviews/result-document.json"
    ): "b79c53f298bc7f169854e61dfcf71d093c8fe20e5744b6c1a09ccc996dbc0783",
}
OLD_REG_SHA = "b877aa9f3ce5e9783fb217120810cfeb65bcf65f60cd3c28217ef1ab1c2c0cd5"
DATA_MANIFEST = OLD_BASE / "dataset/manifest.json"
DATA_MANIFEST_SHA = "c8c0ab1893bb27073171bad32d35741ff5e7f3894ceb70e721d4452b66e3024b"
DATA_SHA = "fa17c7a4dcbae3a68cb119a10c4fae2522a1460aa30f830b4323d4c30af6dbc1"
NATIVE_PROOF = OLD_BASE / "reviews/independent-native-all-v2.json"
NATIVE_PROOF_SHA = "32842ffb3123012a6483cfbb5d3bb2b70aa958cd0da3b011b748ce8f78d37bba"
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
LABELS = [
    "won",
    "finish_order",
    "result_status",
    "field_size",
    "complete_results",
    "race_ok",
]


def required_code_paths():
    return tuple(
        sorted(
            {
                str(Path(__file__).resolve()),
                str(Path(C.__file__).resolve()),
                str(Path(C.OLD.__file__).resolve()),
                str(
                    C.ROOT
                    / "training/src/horseracing_training/jrdb_feature_cycle179/model.py"
                ),
            }
        )
    )


def merge_references(documents):
    """Pure union; an old/current conflicting digest is refused, never resolved."""
    result = {}
    for refs in documents:
        for path, digest in refs.items():
            C.require(
                path not in result or result[path] == digest,
                "196_CONFLICTING_CURRENT_SOURCE",
            )
            result[path] = digest
    return result


def current_references():
    refs, roots = [], []
    for path, expected in ROOT_PROOFS.items():
        C.require(C.sha(path) == expected, "196_PARENT_TERMINAL_CHANGED")
        value = C.read(path)
        C.sealed(
            value,
            "acceptance_sha" if path.endswith("acceptance.json") else "review_sha",
        )
        refs += [value["physical_references"], {path: expected}]
        roots.append({"path": path, "file_sha": expected})
    current = merge_references(refs)
    C.require(len(current) == 18543, "196_CURRENT_PRESERVATION_SCOPE_CHANGED")
    for path, expected in current.items():
        C.require(C.sha(path) == expected, "196_CURRENT_SOURCE_CHANGED")
    return current, roots


def first_seen_maps(frame):
    maps, observed = {}, {}
    for column in C.CATEGORICAL:
        values = {}
        for raw in frame[column].array:
            if pd.isna(raw):
                continue
            token = str(raw)
            if token not in values:
                values[token] = len(values)
        maps[column] = values
        observed[column] = {token: token for token in values}
    return maps, observed


def own_matrix(frame, maps):
    output = np.empty((len(frame), len(C.FEATURES)), dtype=np.float32)
    for i, column in enumerate(C.NUMERIC):
        C.require(
            pd.api.types.is_numeric_dtype(frame[column]), "196_NONNUMERIC_FEATURE"
        )
        output[:, i] = frame[column].to_numpy(dtype=np.float32, na_value=np.nan)
    for i, column in enumerate(C.CATEGORICAL, len(C.NUMERIC)):
        output[:, i] = [
            np.nan if pd.isna(x) else maps[column].get(str(x), np.nan)
            for x in frame[column].array
        ]
    C.require(not np.isinf(output).any(), "196_INFINITE_MATRIX")
    return output


def matrix_sha(matrix):
    value = np.array(matrix, dtype="<f4", order="C", copy=True)
    value[np.isnan(value)] = np.nan
    return hashlib.sha256(value.tobytes()).hexdigest()


def raw_profile(frame, columns):
    selected = frame[columns].reset_index(drop=True)
    values = pd.util.hash_pandas_object(selected, index=False).to_numpy("uint64")
    return {
        "rows": len(selected),
        "columns": columns,
        "dtypes": {c: str(selected[c].dtype) for c in columns},
        "row_values_sha_uint64": hashlib.sha256(values.tobytes()).hexdigest(),
        "keys_sha": C.keys_sha(selected),
        "labels_sha_float64_le": hashlib.sha256(
            selected.won.to_numpy(dtype="<f8").tobytes()
        ).hexdigest(),
    }


def verify_profile(manifest, job, train, target, maps, observed, old_reg):
    C.require(
        manifest["job"] == job
        and manifest["config"] == "FULL_SMALL"
        and manifest["fold"] == "h2_2026"
        and manifest["seed"] == job["seed"]
        and manifest["fit_role"] == "outer"
        and manifest["registration_sha"] == old_reg["registration_sha"],
        "196_REUSE_SOURCE_JOB_CHANGED",
    )
    C.require(
        manifest["numeric"] == list(C.NUMERIC)
        and manifest["categorical"] == list(C.CATEGORICAL)
        and manifest["features"] == list(C.FEATURES)
        and manifest["recipe"] == C.RECIPE
        and manifest["params"] == {**C.RECIPE["params"], "seed": job["seed"]}
        and manifest["objective_profile"] == C.O.PROFILE,
        "196_REUSE_FEATURE_OR_PARAMETER_CHANGED",
    )
    window = C.job_window(job)
    C.require(
        pd.to_datetime(train.race_date)
        .between(window["train_from"], window["training_cutoff"])
        .all()
        and pd.to_datetime(target.race_date)
        .between(window["target_start"], window["target_end"])
        .all()
        and not set(train.race_id).intersection(target.race_id),
        "196_REUSE_DATE_SCOPE_CHANGED",
    )
    C.require(
        all(manifest[k] == v for k, v in window.items())
        and manifest["rounds"] == manifest["actual_iterations"] == C.ROUNDS == 300
        and manifest["checkpoint_rounds"] == [300],
        "196_REUSE_WINDOW_OR_ROUNDS_CHANGED",
    )
    C.require(
        manifest["training_rows"] == len(train)
        and manifest["target_rows"] == len(target)
        and manifest["train_keys_sha"] == C.keys_sha(train)
        and manifest["target_keys_sha"] == C.keys_sha(target)
        and manifest["training_group_profile"] == C.O.group_profile(train)
        and manifest["target_group_profile"] == C.O.group_profile(target)
        and manifest["training_weights"]
        == C.uniform_profile(train, window["training_cutoff"]),
        "196_REUSE_KEYS_GROUPS_OR_WEIGHTS_CHANGED",
    )
    C.require(
        manifest["cat_maps"] == maps and manifest["observed_categories"] == observed,
        "196_REUSE_TRAIN_ONLY_MAP_CHANGED",
    )
    expected = {
        "registration_sha": old_reg["registration_sha"],
        "job": job,
        "rows_file_sha": DATA_SHA,
        "numeric": list(C.NUMERIC),
        "categorical": list(C.CATEGORICAL),
        "train_start_year": 2007,
        **window,
        "weight_definition": "uniform",
        "recipe": C.RECIPE,
        "objective_profile": C.O.PROFILE,
        "selection_binding": manifest["selection_binding"],
        "selection_policy": old_reg["selection_policy"],
        "requested_rounds": 300,
    }
    C.require(
        manifest["fit_identity"] == C.identity_sha(expected)
        and manifest["rows_file_sha"] == DATA_SHA,
        "196_OLD_FIT_IDENTITY_CHANGED",
    )


def prepare(out=None):
    destination = Path(out or C.BASE).resolve()
    C.require(
        destination == C.BASE.resolve(), "196_CANONICAL_PROOF_DESTINATION_REQUIRED"
    )
    C.require(
        not (destination / "before-research.json").exists()
        and not (destination / "input-proof.json").exists(),
        "196_INPUT_PROOF_ALREADY_EXISTS",
    )
    begun = dt.datetime.now(dt.UTC).isoformat()
    pins = {p: C.sha(p) for p in required_code_paths()}
    refs, source_roots = current_references()
    C.require(C.sha(C.OLD_REG) == OLD_REG_SHA, "196_OLD_REGISTRATION_CHANGED")
    old_reg = C.sealed(C.read(C.OLD_REG), "registration_sha")
    C.require(C.sha(DATA_MANIFEST) == DATA_MANIFEST_SHA, "196_DATA_MANIFEST_CHANGED")
    data_manifest = C.sealed(C.read(DATA_MANIFEST), "manifest_sha")
    source = data_manifest["dataset"]
    C.require(
        source["file_sha"] == DATA_SHA
        and C.sha(source["path"]) == DATA_SHA
        and (source["rows"], source["columns"]) == (938460, 210),
        "196_CANONICAL_DATASET_CHANGED",
    )
    dataset = {
        "path": source["path"],
        "file_sha": DATA_SHA,
        "numeric": list(C.NUMERIC),
        "categorical": list(C.CATEGORICAL),
    }
    C.require(
        len(C.NUMERIC) == 120 and len(C.CATEGORICAL) == 26, "196_FEATURE_COUNT_CHANGED"
    )
    C.require(
        C.sha(NATIVE_PROOF) == NATIVE_PROOF_SHA, "196_NATIVE_SOURCE_PROOF_CHANGED"
    )
    native = C.sealed(C.read(NATIVE_PROOF), "review_sha")
    C.require(
        native["status"] == "INDEPENDENT_NATIVE195_REPLAY_PASS",
        "196_NATIVE_SOURCE_NOT_PASSED",
    )
    mini_reg = {"dataset": dataset}
    selected = list(dict.fromkeys(KEYS + list(C.FEATURES) + LABELS))
    C.require(
        C.design_matrix is C.OLD.design_matrix, "196_MATRIX_IMPLEMENTATION_CHANGED"
    )
    reused, audits = [], []
    matrix_cache = {}
    for seed in (1, 2, 3):
        job = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": seed}
        receipt_path = (
            Path(old_reg["artifact_root"]) / f"completed/{C.job_id(job)}.json"
        )
        receipt = C.sealed(C.read(receipt_path), "receipt_sha")
        C.require(
            receipt["status"] == "COMPLETED"
            and receipt["job"] == job
            and receipt["registration_sha"] == old_reg["registration_sha"],
            "196_OLD_RECEIPT_CHANGED",
        )
        fit = Path(old_reg["artifact_root"]) / receipt["output"]
        files = {
            "registration": C.OLD_REG,
            "receipt": receipt_path,
            "manifest": fit / "manifest.json",
            "feature_spec": fit / "feature_spec.json",
            "predictions": fit / "predictions.parquet",
            "model": fit / "model.txt",
            "start": fit.parent / "start.json",
            "end": fit.parent / "end.json",
            "result": fit.parent / "result.json",
        }
        for path in files.values():
            C.require(
                str(path) in refs and C.sha(path) == refs[str(path)],
                "196_REUSE_NOT_IN_TERMINAL_PROTECTION",
            )
        for relative, expected in receipt["files"].items():
            p = str(Path(old_reg["artifact_root"]) / relative)
            C.require(
                refs.get(p) == expected and C.sha(p) == expected,
                "196_OLD_FIT_FILE_CHANGED",
            )
        manifest = C.sealed(C.read(files["manifest"]), "manifest_sha")
        start = C.sealed(C.read(files["start"]), "start_sha")
        end = C.sealed(C.read(files["end"]), "end_sha")
        result = C.sealed(C.read(files["result"]), "result_sha")
        C.require(
            start["job"] == end["job"] == result["job"] == job
            and start["status"] == "STARTED"
            and end["status"] == "COMPLETED"
            and result["status"] == "FIT_COMPLETED"
            and result["manifest_sha"] == manifest["manifest_sha"]
            and C.sha(files["start"])
            == receipt["start_file_sha"]
            == end["start_file_sha"]
            and C.sha(files["end"]) == receipt["end_file_sha"]
            and C.sha(files["result"]) == receipt["worker_result_file_sha"],
            "196_OLD_PROCESS_CLOSURE_CHANGED",
        )
        spec = C.read(files["feature_spec"])
        C.require(
            all(manifest[k] == v for k, v in spec.items())
            and C.sha(files["model"]) == manifest["model_sha"],
            "196_OLD_MODEL_SPEC_CHANGED",
        )
        old_train, old_target, numeric, categorical, _ = C.OLD.fit_inputs(old_reg, job)
        train, target = C.fit_inputs(mini_reg, job)
        C.require(
            numeric == list(C.NUMERIC) and categorical == list(C.CATEGORICAL),
            "196_OLD_INPUT_SCHEMA_CHANGED",
        )
        pd.testing.assert_frame_equal(
            old_train[selected].reset_index(drop=True),
            train[selected].reset_index(drop=True),
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            old_target[selected].reset_index(drop=True),
            target[selected].reset_index(drop=True),
            check_exact=True,
        )
        train_profile, target_profile = (
            raw_profile(train, selected),
            raw_profile(target, selected),
        )
        cache_key = C.identity_sha({"train": train_profile, "target": target_profile})
        if cache_key not in matrix_cache:
            maps, observed = first_seen_maps(train)
            shared_maps, shared_observed = C.category_maps(train, list(C.CATEGORICAL))
            C.require(
                (maps, observed) == (shared_maps, shared_observed),
                "196_SHARED_CATEGORY_ENCODING_DIFFERS",
            )
            matrices = {}
            for name, old_frame, new_frame in (
                ("train", old_train, train),
                ("target", old_target, target),
            ):
                old_matrix = C.OLD.design_matrix(old_frame, manifest)
                new_matrix = own_matrix(new_frame, maps)
                C.require(
                    old_matrix.dtype == new_matrix.dtype == np.float32
                    and np.array_equal(old_matrix, new_matrix, equal_nan=True),
                    "196_FLOAT32_CELLS_DIFFER",
                )
                matrices[name] = {
                    "rows": len(new_frame),
                    "features": 146,
                    "dtype": "float32",
                    "matrix_sha_float32_le": matrix_sha(new_matrix),
                }
                del old_matrix, new_matrix
            matrix_cache[cache_key] = {
                "maps": maps,
                "observed": observed,
                "matrices": matrices,
                "train": train_profile,
                "target": target_profile,
            }
        evidence = matrix_cache[cache_key]
        verify_profile(
            manifest,
            job,
            train,
            target,
            evidence["maps"],
            evidence["observed"],
            old_reg,
        )
        saved_native = next(x for x in native["new_details"] if x["job"] == job)
        C.require(
            saved_native["model_sha"] == manifest["model_sha"]
            and saved_native["manifest_sha"] == manifest["manifest_sha"]
            and saved_native["native_parameter_profile"]["actual_trees"] == 300
            and saved_native["native_parameter_profile"]["maximum_tree_leaves"] <= 31,
            "196_ACTUAL_NATIVE_SOURCE_PROFILE_CHANGED",
        )
        reused.append({"job": job, **{k: C.descriptor(p) for k, p in files.items()}})
        audits.append(
            {
                "job": job,
                "source_fit_identity": manifest["fit_identity"],
                "train": evidence["train"],
                "target": evidence["target"],
                "matrices": evidence["matrices"],
                "cat_maps_sha": C.identity_sha(evidence["maps"]),
                "observed_categories_sha": C.identity_sha(evidence["observed"]),
                "training_group_profile": manifest["training_group_profile"],
                "target_group_profile": manifest["target_group_profile"],
                "uniform_weights": manifest["training_weights"],
                "actual_native_parameter_profile": saved_native[
                    "native_parameter_profile"
                ],
                "all_raw_feature_cells_dtypes_order_labels_exact": True,
                "all_float32_train_and_target_cells_exact": True,
            }
        )
        del old_train, old_target, train, target
    fixed = {
        fold: {
            kind: old_reg["saved_parents"][fold][kind]
            for kind in ("112", "business_clr")
        }
        for fold in C.FOLDS
    }
    for fold, roles in fixed.items():
        for kind, parents in roles.items():
            C.require(
                len(parents) == 15
                and [x["seed"] for x in parents] == list(range(1, 16))
                and all(x["training_cutoff"] == "2025-12-31" for x in parents),
                "196_FIXED_PARENT_SCOPE_CHANGED",
            )
            for item in parents:
                for name in ("model", "manifest", "receipt", "registration"):
                    C.require(
                        refs.get(item[name + "_path"]) == item[name + "_file_sha"],
                        "196_FIXED_PARENT_NOT_PRESERVED",
                    )
    for path, expected in refs.items():
        C.require(C.sha(path) == expected, "196_INPUT_CHANGED_DURING_PREPARATION")
    C.require(
        all(C.sha(p) == h for p, h in pins.items()), "196_PREPARATION_CODE_CHANGED"
    )
    store = C.ArtifactStore(destination)
    guard = C.write_sealed(
        store,
        "before-research.json",
        {
            "status": "SOURCE_CURRENT_BEFORE_STUDY196",
            "protected_files": refs,
            "count": len(refs),
            "source_roots": source_roots,
            "new_historical_runtime_exceptions": 0,
            "old_historical_CAS_tracked_as_ordinary_current_files": True,
            "new_fits_started": 0,
            "observed_at": dt.datetime.now(dt.UTC).isoformat(),
        },
        "guard_sha",
    )
    guard_ref = {
        **C.descriptor(destination / "before-research.json"),
        "guard_sha": guard["guard_sha"],
    }
    physical = {**refs, **pins, guard_ref["path"]: guard_ref["file_sha"]}
    value = {
        "status": "PASS",
        "dataset": dataset,
        "dataset_manifest": C.descriptor(DATA_MANIFEST),
        "parent_registration": C.descriptor(C.OLD_REG),
        "reused_small": reused,
        "fixed_parents": fixed,
        "guard": guard_ref,
        "reuse_audits": audits,
        "native_source_proof": C.descriptor(NATIVE_PROOF),
        "physical_references": physical,
        "code_hashes": pins,
        "old_receipts_and_fit_identities_preserved": True,
        "new_fit_start_records_created": 0,
        "reused_small_count": 3,
        "planned_new_fits": 27,
        "begun_at": begun,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(),
        "fits": 0,
        "Booster_loads": 0,
        "native_predictions": 0,
        "HTTP": 0,
        "DB": 0,
        "old_artifact_writes": 0,
    }
    return C.write_sealed(store, "input-proof.json", value, "input_sha")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(C.BASE))
    args = parser.parse_args()
    value = prepare(args.out)
    print(
        {
            "status": value["status"],
            "input_sha": value["input_sha"],
            "reused_small": len(value["reused_small"]),
            "fits": 0,
        }
    )


if __name__ == "__main__":
    main()
