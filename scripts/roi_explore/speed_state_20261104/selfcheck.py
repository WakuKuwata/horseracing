"""Saved-contract self-check; independent raw-feature/accounting audit is separate."""

# ruff: noqa: E402 -- run configures native thread limits before numerical imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "speed_state_selfcheck_training", HERE / "run.py"
)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
_spec = importlib.util.spec_from_file_location(
    "speed_state_selfcheck_replay", HERE / "replay.py"
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit


def read(path):
    return json.loads(Path(path).read_text())


def same_keys(actual, expected):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected.reset_index(drop=True), check_exact=True
    )


def verify_manifest(out, name):
    manifest = read(out / name)
    for relative, expected in manifest.items():
        if T.sha(out / relative) != expected:
            raise ValueError(f"Saved scoring output changed: {relative}")
    return manifest


def check_body(
    folder, arm, year, seed, train, target, maps, info, protocol_sha, train_key_sha
):
    receipt, spec = read(folder / "receipt.json"), read(folder / "feature_spec.json")
    for name, expected in receipt["hashes"].items():
        if T.sha(folder / name) != expected:
            raise ValueError("Body/spec/prediction receipt mismatch")
    nums = T.base.NUM if arm == "control" else T.NUM[arm]
    params = dict(
        T.base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss"
    )
    if (
        spec["features"] != nums
        or spec["cats"] != T.base.CAT
        or spec["cat_maps"] != maps
        or spec["objective"] != "binary"
        or spec["training_cutoff"] != str(train.race_date.max())
    ):
        raise ValueError("Saved model feature/category/time contract differs")
    if arm == "control":
        recipe = receipt["recipe"]
        if (
            recipe["params"] != params
            or T.canonical(recipe["weights"]) != T.canonical(info)
            or recipe["train_rows"] != len(train)
            or recipe["train_end"] != str(train.race_date.max())
            or receipt["actual_iterations"] != 300
        ):
            raise ValueError("Original control recipe differs")
    elif (
        receipt["arm"] != arm
        or receipt["year"] != year
        or receipt["seed"] != seed
        or receipt["rounds"] != 300
        or receipt["train_rows"] != len(train)
        or receipt["target_rows"] != len(target)
        or receipt["train_key_sha256"] != train_key_sha
        or T.canonical(receipt["weight_info"]) != T.canonical(info)
        or receipt["native_library_sha256"] != T.NATIVE_SHA
        or receipt["protocol_sha256"] != protocol_sha
        or not receipt["roundtrip_raw_bit_equal"]
        or receipt["roundtrip_max_abs_difference"] != 0.0
        or spec["params"] != params
        or spec["feature_order"] != nums + T.base.CAT
        or spec["trained_for_year"] != year
        or spec["target_year"] != year
        or spec["train_through"] != year - 1
        or spec["weight_vector_sha256"] != info["vector_sha256"]
    ):
        raise ValueError("New body recipe/weight/key/native/protocol contract differs")
    pred = pd.read_parquet(folder / "predictions.parquet")
    same_keys(pred[T.models143.PRED_KEYS], target[T.models143.PRED_KEYS])
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    if (
        booster.current_iteration() != 300
        or booster.feature_name() != nums + T.base.CAT
        or not booster.dump_model(num_iteration=1)["objective"].startswith("binary")
    ):
        raise ValueError("Native model iterations/features/objective differ")
    matrix = T.models143.design_matrix(target, maps, nums)
    margin = booster.predict(matrix, raw_score=True, num_threads=1)
    p = expit(margin)
    np.testing.assert_array_equal(p, pred.p.to_numpy(float))
    if arm != "control":
        np.testing.assert_array_equal(margin, pred.raw_score.to_numpy(float))
    return {
        "year": year,
        "seed": seed,
        "arm": arm,
        "rounds": 300,
        "rows": len(pred),
        "probability_bit_equal": True,
        "new_margin_bit_equal": arm != "control",
        "weight_vector_sha256": info["vector_sha256"],
        "train_key_sha256": train_key_sha,
        "receipt_sha256": T.sha(folder / "receipt.json"),
        "model_sha256": T.sha(folder / "model.txt"),
    }


def check_long(out, prepared):
    stored = pd.read_parquet(out / "long-ensemble.parquet")
    for arm in T.metrics.ARMS:
        expected = pd.concat(
            [T.ensemble(y, arm, out) for y in T.YEARS], ignore_index=True
        )
        same_keys(stored[T.models143.PRED_KEYS], expected[T.models143.PRED_KEYS])
        np.testing.assert_array_equal(stored[f"{arm}_p_raw"], expected.p_raw)
        np.testing.assert_array_equal(stored[f"{arm}_p"], expected.p)
    expected = pd.concat(
        [
            prepared.loc[prepared.year.eq(y), T.models143.KEYS + T.LABELS]
            for y in T.YEARS
        ],
        ignore_index=True,
    )
    same_keys(stored[T.models143.KEYS + T.LABELS], expected)
    np.testing.assert_array_equal(stored.payout_yen, 100 * stored.odds * stored.y_win)
    T.metrics.validate(stored)
    return {
        "rows": len(stored),
        "races": stored.race_id.nunique(),
        "arms": 3,
        "all_vectors_and_labels_bit_equal": True,
    }


def check_replays(out):
    result = {}
    for cohort in R.COHORTS:
        original = pd.read_parquet(out / f"replay-{cohort}.parquet")
        stored = pd.read_parquet(out / f"{cohort}-ensemble.parquet")
        expected = R.score_frame(original, out)
        same_keys(stored, expected)
        result[cohort] = {
            "rows": len(stored),
            "races": stored.race_id.nunique(),
            "arms": 3,
            "all_vectors_and_official_labels_bit_equal": True,
        }
    return result


def check(out):
    out = Path(out).resolve()
    started = time.monotonic()
    protocol = T.verify(out)
    T.assert_native()
    manifests = {
        name: verify_manifest(out, name)
        for name in ("long-output-sha256.json", "replay-output-sha256.json")
    }
    completed = read(out / "fit-complete.json")
    if completed["new_fits"] != 48 or len(completed["receipts"]) != 48:
        raise ValueError("Expected 48 completed new bodies")
    for name, expected in completed["receipts"].items():
        if T.sha(out / name) != expected:
            raise ValueError("Fit completion binding differs")
    d = T.prepared(out)
    raw_weights = pd.read_parquet(T.WEIGHTS)
    bodies = []
    for year in T.YEARS:
        train, target = (
            d.loc[d.year.lt(year)].reset_index(drop=True),
            d.loc[d.year.eq(year)].reset_index(drop=True),
        )
        weights, info = T.models143.training_weights(train, raw_weights)
        if not np.isfinite(weights).all():
            raise ValueError("Nonfinite original training weights")
        maps = T.base.category_maps(train)
        T.matched_controls(train, target, year, maps, info)
        train_key_sha = hashlib.sha256(
            train[T.models143.KEYS].to_csv(index=False).encode()
        ).hexdigest()
        for arm in T.metrics.ARMS:
            for seed in T.SEEDS:
                folder = (
                    T.control_dir(seed, year)
                    if arm == "control"
                    else out / "fits" / f"year_{year}" / arm / f"seed_{seed:02}"
                )
                bodies.append(
                    check_body(
                        folder,
                        arm,
                        year,
                        seed,
                        train,
                        target,
                        maps,
                        info,
                        T.sha(out / "protocol.json"),
                        train_key_sha,
                    )
                )
        print(
            f"speed_state_selfcheck year={year} saved_bodies={len(bodies)}", flush=True
        )
    long = check_long(out, d)
    replay = check_replays(out)
    T.verify(out)
    result = {
        "status": "PASS",
        "scope": "Saved-body/recipe/serialization contract self-check; independent feature/math audit separate",
        "new_full_fits": 48,
        "saved_controls": 24,
        "bodies_checked": len(bodies),
        "new_fits_by_this_check": 0,
        "new_inference_only": True,
        "runtime": T.runtime(),
        "bodies": bodies,
        "long": long,
        "replays": replay,
        "elapsed_s": time.monotonic() - started,
        "source_sha256": {
            str(Path(__file__).resolve().relative_to(T.ROOT)): T.sha(Path(__file__))
        },
        "protocol_sha256": T.sha(out / "protocol.json"),
        "protocol_binding_count": len(protocol["input_and_source_sha256"]),
        "scoring_manifests_sha256": {n: T.sha(out / n) for n in manifests},
    }
    T.write(out / "selfcheck-report.json", result)
    T.write(
        out / "selfcheck-output-sha256.json",
        {
            str((out / "selfcheck-report.json").relative_to(T.ROOT)): T.sha(
                out / "selfcheck-report.json"
            ),
            str(Path(__file__).resolve().relative_to(T.ROOT)): T.sha(Path(__file__)),
        },
    )
    print(f"Saved-contract selfcheck PASS bodies={len(bodies)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=T.OUT)
    check(parser.parse_args().out)
