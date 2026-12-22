"""Saved-contract audit only; independent feature/math/accounting audit is separate.

Run once after main outputs are ready, with stdout redirected to selfcheck.log.
After that process exits, --finalize-evidence binds the closed log and source copy.
"""
# ruff: noqa: E402 -- run configures numerical/native thread limits first.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


T = module("track_variant_selfcheck_training", HERE / "run.py")
R = module("track_variant_selfcheck_replay", HERE / "replay.py")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = T.ROOT


def sha(path):
    return T.sha(Path(path))


def read(path):
    return json.loads(Path(path).read_text())


def same_frame(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True), check_exact=True)


def numeric(arm):
    return T.base.NUM + ({"control": [], "static": T.STATIC_EXTRA, "variant": T.VARIANT_EXTRA}[arm])


def vector_sha(values):
    return hashlib.sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


def hash_map(paths):
    return {str(Path(p).resolve().relative_to(ROOT)): sha(p) for p in paths}


def verify_hashes(folder, mapping):
    folder = Path(folder).resolve()
    for relative, expected in mapping.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or sha(path) != expected:
            raise ValueError(f"Artifact binding changed: {relative}")


def verify_scoring_manifests(out):
    names = {}
    for cohort in ("long", *R.COHORTS):
        names[cohort] = {
            f"{cohort}-{policy}-{arm}-{suffix}.parquet"
            for policy in T.metrics.POLICIES for arm in T.metrics.ARMS
            for suffix in ("bets", "races", "days")
        } | {f"{cohort}-ensemble.parquet"}
    expected = {
        "long-output-sha256.json": names["long"] | {"report.json"},
        "replay-output-sha256.json": names["judged389"] | names["nearpost21"] | {"replay-report.json"},
    }
    for filename, paths in expected.items():
        actual = read(out / filename)
        if set(actual) != paths:
            raise ValueError("Scoring manifest leaf set differs")
        verify_hashes(out, actual)
    return {name: sha(out / name) for name in expected}


def check_body(folder, arm, year, seed, train, target, maps, info, protocol_sha, train_key_sha):
    receipt, spec = read(folder / "receipt.json"), read(folder / "feature_spec.json")
    verify_hashes(folder, receipt["hashes"])
    nums = numeric(arm)
    params = dict(T.base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss")
    if (spec["features"] != nums or spec["cats"] != T.base.CAT
            or spec["cat_maps"] != maps or spec["objective"] != "binary"
            or spec["feature_order"] != nums + T.base.CAT or spec["params"] != params
            or spec["training_cutoff"] != str(train.race_date.max())
            or spec["trained_for_year"] != year or spec["train_through"] != year - 1):
        raise ValueError("Saved feature/category/params/time contract differs")
    if arm == "control":
        recipe = receipt["recipe"]
        versions = recipe["identity"]
        runtime = T.runtime()
        if (recipe["params"] != params or T.canonical(recipe["weights"]) != T.canonical(info)
                or recipe["train_rows"] != len(train) or recipe["target_rows"] != len(target)
                or recipe["train_end"] != str(train.race_date.max())
                or recipe["train_start"] != str(train.race_date.min())
                or recipe["target_start"] != str(target.race_date.min())
                or recipe["target_end"] != str(target.race_date.max())
                or receipt["actual_iterations"] != 300
                or any(versions[k] != runtime[k] for k in ("python", "numpy", "pandas", "lightgbm"))):
            raise ValueError("Original77 recipe/runtime differs")
    else:
        expected_protocol = protocol_sha if arm == "variant" else sha(T.STATIC_ROOT / "protocol.json")
        if (receipt["arm"] != arm or receipt["year"] != year or receipt["seed"] != seed
                or receipt["smoke"] or receipt["rounds"] != 300
                or receipt["train_rows"] != len(train) or receipt["target_rows"] != len(target)
                or receipt["training_cutoff"] != str(train.race_date.max())
                or receipt["train_key_sha256"] != train_key_sha
                or T.canonical(receipt["weight_info"]) != T.canonical(info)
                or receipt["native_library_sha256"] != T.NATIVE_SHA
                or receipt["protocol_sha256"] != expected_protocol
                or not receipt["roundtrip_raw_bit_equal"]
                or receipt["roundtrip_max_abs_difference"] != 0.
                or spec["weight_vector_sha256"] != info["vector_sha256"]):
            raise ValueError("Static/variant receipt differs from saved training contract")
    saved = pd.read_parquet(folder / "predictions.parquet")
    same_frame(saved[T.models143.PRED_KEYS], target[T.models143.PRED_KEYS])
    booster = lgb.Booster(model_file=str(folder / "model.txt"))
    if (booster.current_iteration() != 300 or booster.num_trees() != 300
            or booster.num_feature() != len(nums + T.base.CAT)
            or booster.feature_name() != nums + T.base.CAT
            or booster.params.get("num_threads") != 1
            or not booster.dump_model(num_iteration=1)["objective"].startswith("binary")):
        raise ValueError("Native rounds/features/objective/threads differ")
    matrix = T.models143.design_matrix(target, maps, nums)
    margin = booster.predict(matrix, raw_score=True, num_threads=1)
    p = expit(margin)
    np.testing.assert_array_equal(p, saved.p.to_numpy(float))
    if arm != "control":
        np.testing.assert_array_equal(margin, saved.raw_score.to_numpy(float))
    return {"arm": arm, "year": year, "seed": seed, "rounds": 300, "rows": len(saved),
            "probability_bit_equal": True, "saved_margin_bit_equal": arm != "control",
            "raw_margin_sha256": vector_sha(margin), "probability_sha256": vector_sha(p),
            "model_sha256": sha(folder / "model.txt"), "receipt_sha256": sha(folder / "receipt.json"),
            "weight_vector_sha256": info["vector_sha256"], "train_key_sha256": train_key_sha}


def check_long(out, prepared):
    stored = pd.read_parquet(out / "long-ensemble.parquet")
    for arm in T.metrics.ARMS:
        expected = pd.concat([T.ensemble(y, arm, out) for y in T.YEARS], ignore_index=True)
        same_frame(stored[T.models143.PRED_KEYS], expected[T.models143.PRED_KEYS])
        np.testing.assert_array_equal(stored[f"{arm}_p_raw"], expected.p_raw)
        np.testing.assert_array_equal(stored[f"{arm}_p"], expected.p)
    teachers = pd.concat([prepared.loc[prepared.year.eq(y), T.models143.KEYS + T.LABELS] for y in T.YEARS], ignore_index=True)
    same_frame(stored[T.models143.KEYS + T.LABELS], teachers)
    np.testing.assert_array_equal(stored.payout_yen, 100 * stored.odds * stored.y_win)
    T.metrics.validate(stored)
    return stored, {"rows": len(stored), "races": int(stored.race_id.nunique()),
                    "days": int(stored.race_date.nunique()), "mean3_then_field_normalization_bit_equal": True}


def check_replay(out, cohort):
    original = pd.read_parquet(out / f"replay-{cohort}.parquet")
    stored = pd.read_parquet(out / f"{cohort}-ensemble.parquet")
    same_frame(stored[original.columns], original)
    if not original.y_win.eq(original.payout_yen.gt(0).astype(int)).all():
        raise ValueError("Replay must use official winner rather than placeholder won")
    member_folder = out / "selfcheck-replay-members"
    members, outputs = [], []
    for arm in T.metrics.ARMS:
        vectors = []
        for seed in T.SEEDS:
            folder = T.member_dir(arm, seed, 2026, out)
            spec = read(folder / "feature_spec.json")
            booster = lgb.Booster(model_file=str(folder / "model.txt"))
            matrix = T.models143.design_matrix(original, spec["cat_maps"], numeric(arm))
            margin = booster.predict(matrix, raw_score=True, num_threads=1)
            p = expit(margin)
            np.testing.assert_array_equal(p, R.predict_model(original, folder, arm))
            data = original[T.models143.KEYS].copy()
            data["raw_margin"], data["p"] = margin, p
            path = member_folder / f"{cohort}-{arm}-seed_{seed:02}.parquet"
            with path.open("xb") as stream:
                data.to_parquet(stream, index=False)
            same_frame(pd.read_parquet(path), data)
            outputs.append(path)
            members.append({"arm": arm, "seed": seed, "rows": len(p), "native_probability_path_bit_equal": True,
                            "raw_margin_sha256": vector_sha(margin), "probability_sha256": vector_sha(p),
                            "model_sha256": sha(folder / "model.txt"), "path": str(path.relative_to(ROOT))})
            vectors.append(p)
        mean = np.mean(np.vstack(vectors), axis=0)
        np.testing.assert_array_equal(mean, stored[f"{arm}_p_raw"].to_numpy(float))
        np.testing.assert_array_equal(T.metrics.normalize(mean, original.race_id), stored[f"{arm}_p"].to_numpy(float))
    T.metrics.validate(stored)
    return stored, {"rows": len(stored), "races": int(stored.race_id.nunique()),
                    "days": int(stored.race_date.nunique()), "members": members,
                    "official_winner_and_saved_all_columns_equal": True,
                    "mean3_then_field_normalization_bit_equal": True}, outputs


def check_accounts(out, cohort, frame, report):
    records = []
    for policy in T.metrics.POLICIES:
        for arm in T.metrics.ARMS:
            point, ledger, races, days = T.metrics.account(frame, frame[f"{arm}_p"].to_numpy(float), policy)
            expected = {"bets": ledger, "races": races, "days": days.reset_index()}
            paths = {suffix: out / f"{cohort}-{policy}-{arm}-{suffix}.parquet" for suffix in expected}
            for suffix, path in paths.items():
                same_frame(pd.read_parquet(path), expected[suffix])
            if T.canonical(point) != T.canonical(report["policies"][policy]["arms"][arm]):
                raise ValueError("Saved policy point/denominator differs")
            if len(ledger) != len(frame) or len(races) != frame.race_id.nunique() or len(days) != frame.race_date.nunique():
                raise ValueError("Purchase/race/day population differs")
            records.append({"cohort": cohort, "policy": policy, "arm": arm, "head_rows": len(ledger),
                            "race_rows": len(races), "day_rows": len(days), "point": point,
                            "paths_sha256": hash_map(paths.values()), "original_account_function_replay_equal": True})
    return records


def check(out=T.OUT):
    out = Path(out).resolve()
    started = time.monotonic()
    source = Path(__file__).resolve()
    source_before = sha(source)
    archive = out / "selfcheck-source"
    archive.mkdir(exist_ok=False)
    shutil.copy2(source, archive / "selfcheck.py")
    T.write(archive / "source-sha256.json", hash_map([source, archive / "selfcheck.py"]))
    protocol = T.verify(out)
    T.assert_native()
    if read(T.STATIC_ROOT / "protocol.json")["runtime"] != T.runtime():
        raise ValueError("Original static runtime differs from candidate runtime")
    manifests = verify_scoring_manifests(out)
    complete = read(out / "fit-complete.json")
    expected = {str((T.member_dir("variant", s, y, out) / "receipt.json").relative_to(out)) for y in T.YEARS for s in T.SEEDS}
    if complete["new_fits"] != 24 or set(complete["receipts"]) != expected:
        raise ValueError("Expected24 completed candidate fits")
    verify_hashes(out, complete["receipts"])
    d = T.prepared(out)
    raw_weights = pd.read_parquet(T.WEIGHTS)
    bodies = []
    for year in T.YEARS:
        train = d.loc[d.year.lt(year)].reset_index(drop=True)
        target = d.loc[d.year.eq(year)].reset_index(drop=True)
        weights, info = T.models143.training_weights(train, raw_weights)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Original training weights invalid")
        maps = T.base.category_maps(train)
        T.matched_controls(train, target, year, maps, info)
        key_sha = hashlib.sha256(train[T.models143.KEYS].to_csv(index=False).encode()).hexdigest()
        for arm in T.metrics.ARMS:
            for seed in T.SEEDS:
                bodies.append(check_body(T.member_dir(arm, seed, year, out), arm, year, seed, train, target, maps, info, sha(out / "protocol.json"), key_sha))
        print(f"track_variant_selfcheck year={year} bodies={len(bodies)}", flush=True)
    frames = {}
    frames["long"], long_result = check_long(out, d)
    (out / "selfcheck-replay-members").mkdir(exist_ok=False)
    replay_results, outputs = {}, []
    for cohort in R.COHORTS:
        frames[cohort], replay_results[cohort], paths = check_replay(out, cohort)
        outputs.extend(paths)
    long_report, replay_report = read(out / "report.json"), read(out / "replay-report.json")
    account_records = check_accounts(out, "long", frames["long"], long_report)
    for cohort in R.COHORTS:
        account_records += check_accounts(out, cohort, frames[cohort], replay_report["cohorts"][cohort])
    if len(bodies) != 72 or len(account_records) != 18 or len(outputs) != 18:
        raise ValueError("72body/18purchase/18replaymember contract differs")
    T.verify(out)
    if sha(source) != source_before:
        raise ValueError("Selfcheck source changed during execution")
    result = {"status": "PASS", "scope": "Saved-body/recipe/whole-vector/serialization/account-output contract; independent raw-feature/math/CI audit separate",
              "new_fits_by_this_check": 0, "new_full_fits": 24, "saved_controls": 48,
              "bodies_checked": 72, "replay_members_checked": 18, "purchase_ledgers_checked": 18,
              "race_day_ledgers_checked": 36, "runtime": T.runtime(), "bodies": bodies,
              "long": long_result, "replays": replay_results, "accounts": account_records,
              "elapsed_s": time.monotonic()-started, "source_sha256": {str(source.relative_to(ROOT)): source_before},
              "source_unchanged_during_check": True, "protocol_sha256": sha(out / "protocol.json"),
              "protocol_binding_count": len(protocol["input_and_source_sha256"]), "scoring_manifests_sha256": manifests}
    T.write(out / "selfcheck-report.json", result)
    T.write(out / "selfcheck-output-sha256.json", hash_map([source, out / "selfcheck-report.json", out / "fit-complete.json", *outputs]))
    print("Saved-contract selfcheck PASS bodies72/purchases18/race-day36 zero fits", flush=True)


def finalize_evidence(out=T.OUT):
    """Light finalization after the check process/log has closed; never predicts."""
    out = Path(out).resolve()
    source = Path(__file__).resolve()
    report = read(out / "selfcheck-report.json")
    if report["status"] != "PASS" or report["source_sha256"] != {str(source.relative_to(ROOT)): sha(source)}:
        raise ValueError("Cannot finalize changed or unsuccessful selfcheck")
    verify_hashes(ROOT, read(out / "selfcheck-output-sha256.json"))
    verify_hashes(ROOT, read(out / "selfcheck-source/source-sha256.json"))
    paths = [*sorted((out / "selfcheck-source").glob("*")), out / "selfcheck.log",
             out / "selfcheck-output-sha256.json", out / "long-output-sha256.json", out / "replay-output-sha256.json"]
    T.write(out / "selfcheck-evidence-sha256.json", hash_map(paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=T.OUT)
    parser.add_argument("--finalize-evidence", action="store_true")
    args = parser.parse_args()
    if args.finalize_evidence:
        finalize_evidence(args.out)
    else:
        check(args.out)
