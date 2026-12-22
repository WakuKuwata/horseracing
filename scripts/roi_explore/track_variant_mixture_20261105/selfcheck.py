"""Auxiliary saved-contract checks; no fitting or independent feature/math/ROI arithmetic.

Run after all main jobs finish, redirect stdout to selfcheck.log. After that
process exits, --finalize-evidence binds the closed log and copied source."""

# ruff: noqa: E402 -- training module sets numerical threads first.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import shutil
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "track_variant_mix_saved_check_training", HERE / "run.py"
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
ROOT, OUT = R.ROOT, R.OUT
TE_COLUMNS = ("jockey_id", "trainer_id")


def read_frame(path, columns=None):
    return pd.read_parquet(Path(path), columns=columns, use_threads=False)


def hashes(folder, mapping):
    folder = Path(folder).resolve()
    for name, expected in mapping.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or R.sha(path) != expected:
            raise ValueError(f"Saved artifact changed: {name}")


def hash_map(paths):
    return {str(Path(path).resolve().relative_to(ROOT)): R.sha(path) for path in paths}


def footer(path):
    with pq.ParquetFile(Path(path)) as handle:
        return {
            "rows": handle.metadata.num_rows,
            "row_groups": handle.metadata.num_row_groups,
            "columns": handle.schema_arrow.names,
        }


def digest(values, dtype=None):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def same_frame(left, right):
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True), right.reset_index(drop=True), check_exact=True
    )


def load_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def check_role(job, entry, old_entry, year, seed, model_keys):
    role = entry["role"]
    body = job / role
    meta = R.read(body / "metadata.json")
    original = R.B.fit_folder(year, seed) / role
    old = R.read(original / "metadata.json")
    for key in [
        "role",
        "train_race_ids",
        "train_ids_sha256",
        "train_from",
        "train_through",
        "prediction_from",
        "prediction_through",
        "actual_rounds",
    ]:
        if entry[key] != old_entry[key]:
            raise ValueError(f"Original training trace differs: {role}/{key}")
    if (
        entry["actual_rounds"] != 900
        or entry["actual_trees"] != 900
        or entry["training_te_policy"] != "original_oof"
        or meta["actual_rounds"] != 900
        or meta["actual_trees"] != 900
        or meta["objective"] != "pl_topk"
        or meta["postprocess"] != "group_softmax"
        or meta["training_te_policy"] != "original_oof"
        or meta["identity"]["year"] != year
        or meta["identity"]["seed"] != seed
        or meta["identity"]["role"] != role
        or meta["identity"]["te_policy"] != "original_oof"
        or meta["identity"]["arm"] != "candidate"
        or meta["identity"]["feature_mode"] != "candidate"
        or meta["identity"]["smoke"]
        or meta["artifact_kind"] != "track_variant_mixture_predictor"
    ):
        raise ValueError("Saved body role/round/objective/TE policy differs")
    for key in [
        "params",
        "feature_cols",
        "categorical_cols",
        "objective",
        "postprocess",
        "weight_mask",
        "target_encode_cols",
        "te_smoothing",
        "n_train_rows",
        "n_model_rows",
        "train_through",
        "model_fit_through",
    ]:
        if R.S.clean(meta["fit_info"][key]) != R.S.clean(old["fit_info"][key]):
            raise ValueError(f"Original body recipe differs: {key}")
    if (
        meta["feature_cols"] != old["feature_cols"]
        or meta["categorical_vocab"] != old["categorical_vocab"]
        or len(meta["feature_cols"]) != 125
    ):
        raise ValueError("Original feature/category schema changed")
    if entry["train_through"] >= f"{year}-01-01":
        raise ValueError("Body learned from target year")
    if (
        entry["prediction_from"] is not None
        and entry["train_through"] >= entry["prediction_from"]
    ):
        raise ValueError("Inner learned from its OOF block")
    prep = load_pickle(body / "preprocessor.pkl")
    old_prep = load_pickle(original / "preprocessor.pkl")
    if (
        prep["training_te_policy"] != "original_oof"
        or prep["feature_cols"] != old_prep["feature_cols"]
        or prep["categorical_cols"] != old_prep["categorical_cols"]
        or set(prep["encoders"]) != set(TE_COLUMNS)
        or set(old_prep["encoders"]) != set(TE_COLUMNS)
    ):
        raise ValueError("Saved prediction preprocessor differs")
    for key in ("target_encode_cols", "te_smoothing", "feature_version", "feature_hash",
                "race_class_representation", "model_degenerate", "objective", "postprocess"):
        if R.S.clean(prep[key]) != R.S.clean(old_prep[key]):
            raise ValueError(f"Original preprocessor contract differs: {key}")
    for col in TE_COLUMNS:
        if R.encoder_identity(prep["encoders"][col]) != R.encoder_identity(
            old_prep["encoders"][col]
        ):
            raise ValueError("Final prediction encoder changed")
    source = model_keys.loc[
        model_keys.race_id.isin(entry["train_race_ids"])
    ].reset_index(drop=True)
    source_sha = R.frame_hash(source)
    if len(source) != meta["fit_info"]["n_model_rows"]:
        raise ValueError("Fit input row count differs")
    return {
        "role": role,
        "model_sha256": R.sha(body / "model.txt"),
        "rows": len(source),
        "input_keys_sha256": source_sha,
        "final_encoders_exact": True,
        "metadata_and_old_recipe_exact": True,
    }


def probability_domain(frame):
    values = frame[["p_win", "p_top2", "p_top3"]].to_numpy(float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1 + 1e-10).any()
        or (np.diff(values, axis=1) < -1e-10).any()
    ):
        raise ValueError("Saved probability domain/head order differs")
    ids = frame.race_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(frame)])
    if len(starts) != frame.race_id.nunique():
        raise ValueError("Outer fields not contiguous")
    total = np.add.reduceat(values, starts, axis=0)
    np.testing.assert_allclose(
        total, np.minimum(counts[:, None], [1, 2, 3]), atol=1e-8, rtol=0
    )
    return starts, counts


def check_outer(job, year, seed, matrix, index):
    model = R.S.load_saved(job / "outer")
    if (
        model.booster.current_iteration() != 900
        or model.booster.num_trees() != 900
        or model.booster.num_feature() != 125
    ):
        raise ValueError("Reloaded native outer dimensions/rounds differ")
    expected = read_frame(R.B.fit_folder(year, seed) / "predictions-natural.parquet")
    frames = {
        regime: read_frame(job / f"predictions-{regime}.parquet")
        for regime in ["full", "preweight"]
    }
    excluded = set(R.B.PROBABILITY_COLUMNS + ["p_raw_margin"])
    for values in frames.values():
        same_frame(
            values[[c for c in values if c not in excluded]],
            expected[[c for c in expected if c not in excluded]],
        )
    take = index.get_indexer(pd.MultiIndex.from_frame(expected[R.B.KEYS]))
    if (take < 0).any():
        raise ValueError("Outer input field missing from frozen matrix")
    rows = matrix.frame.iloc[take].reset_index(drop=True)
    np.testing.assert_array_equal(
        rows[R.B.KEYS].to_numpy(), expected[R.B.KEYS].to_numpy()
    )
    result = {}
    for regime, data in [("full", rows), ("preweight", R.B.F.preweight(rows))]:
        saved = frames[regime]
        starts, counts = probability_domain(saved)
        margin, raw = R.B.batch_raw(model, data, counts.tolist())
        iso = np.asarray(model.calibrator.transform(raw), float)
        np.testing.assert_array_equal(margin, saved.p_raw_margin.to_numpy(float))
        np.testing.assert_array_equal(raw, saved.p_raw_softmax.to_numpy(float))
        np.testing.assert_array_equal(iso, saved.p_isotonic_unscaled.to_numpy(float))
        win = np.empty_like(iso)
        for start, n in zip(starts, counts, strict=True):
            clipped = np.clip(iso[start : start + n], 1e-6, 1 - 1e-6)
            win[start : start + n] = clipped / float(clipped.sum())
        np.testing.assert_array_equal(win, saved.p_win.to_numpy(float))
        # Two deterministic representative complete fields per model/regime; full heads are audited independently.
        chosen = sorted(set([0, len(starts) - 1]))
        for k in chosen:
            start, n = int(starts[k]), int(counts[k])
            local = data.iloc[start : start + n]
            ctx = R.B.SimpleNamespace(
                started_horses=[R.B.SimpleNamespace(horse_id=h) for h in local.horse_id]
            )
            p, u, heads = R.S.predict_loaded(model, ctx, local)
            np.testing.assert_array_equal(p, raw[start : start + n])
            np.testing.assert_array_equal(u, iso[start : start + n])
            np.testing.assert_array_equal(
                heads,
                saved.iloc[start : start + n][["p_win", "p_top2", "p_top3"]].to_numpy(
                    float
                ),
            )
        result[regime] = {
            "rows": len(saved),
            "races": len(starts),
            "native_margin_raw_iso_win_all_bit_equal": True,
            "all_stored_heads_domain_and_sum_pass": True,
            "sample_full_head_races": len(chosen),
        }
    return result


def check_oof(job, year, trace, outcomes):
    """Check the saved new OOF material and map identity; never fit an isotonic."""
    info = R.read(job / "oof_info.json")
    path = job / "oof-samples.parquet"
    columns = ["race_id", "horse_id", "day", "y_win", "block", "train_through", "margin", "raw"]
    foot = footer(path)
    if (foot["rows"] != info["n_oof_rows"] or not set(columns).issubset(foot["columns"])
            or not info["sufficient"] or info["calibrator_degenerate"]
            or info["method"] != "isotonic" or info["reason"] != "ok"):
        raise ValueError("New OOF footer/sufficiency contract differs")
    samples = read_frame(path, columns)
    if samples.empty or samples.duplicated(R.B.KEYS).any():
        raise ValueError("OOF keys empty or duplicate")
    samples["day"] = pd.to_datetime(samples.day).dt.strftime("%Y-%m-%d")
    samples["train_through"] = pd.to_datetime(samples.train_through).dt.strftime("%Y-%m-%d")
    raw = samples.raw.to_numpy(float)
    if (not np.isfinite(samples[["margin", "raw"]].to_numpy(float)).all()
            or (raw < 0).any() or (raw > 1).any() or not samples.y_win.isin([0, 1]).all()
            or not samples.train_through.lt(samples.day).all()
            or not samples.day.lt(f"{year}-01-01").all()
            or samples.race_id.nunique() != info["n_oof_races"]
            or int(samples.y_win.sum()) != info["n_positives"]
            or samples.day.min() != info["oof_pred_from"]
            or samples.day.max() != info["oof_pred_through"]
            or len(np.unique(raw)) != info["n_distinct_scores"]
            or float(raw.min()) != info["score_min"] or float(raw.max()) != info["score_max"]):
        raise ValueError("OOF keys/labels/date/raw material differs")
    sums = samples.groupby("race_id", sort=False).raw.sum().to_numpy(float)
    np.testing.assert_allclose(sums, 1., atol=1e-8, rtol=0)
    if (len(trace) != 8 or trace[0]["role"] != "outer"
            or [entry["role"] for entry in trace[1:]] != [f"inner_{k:02}" for k in range(1, 8)]
            or set(samples.block) != set(range(1, 8))):
        raise ValueError("OOF must use exactly the original seven prior blocks")
    training = [outcomes[rid] for rid in trace[0]["train_race_ids"]]
    training.sort(key=lambda value: (value.context.race_date, value.context.race_id))
    dead = incomplete = 0
    for block, entry in enumerate(trace[1:], 1):
        targets = [race for race in training
                   if entry["prediction_from"] <= str(race.context.race_date) <= entry["prediction_through"]]
        kept, ni, nd = R.B.eligible_targets(targets)
        incomplete += ni
        dead += nd
        expected = pd.DataFrame([{"race_id": race.context.race_id, "horse_id": horse,
                                  "day": str(race.context.race_date), "y_win": int(horse in winners),
                                  "block": block, "train_through": entry["train_through"]}
                                 for race, ids, winners in kept for horse in ids])
        actual = samples.loc[samples.block.eq(block), list(expected.columns)]
        same_frame(actual, expected)
    if dead != info["n_dead_heat_races"] or incomplete != info["n_incomplete_races"]:
        raise ValueError("OOF original complete/dead-heat population changed")
    meta = R.read(job / "outer/metadata.json")
    calibrator = load_pickle(job / "outer/calibrator.pkl")
    params = R.S.clean(calibrator.params_dict())
    protocol = meta["fit_info"]["calibration_protocol"]
    checksum = hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    if (params != meta["calibrator_params"] or params["method"] != "isotonic" or calibrator.identity
            or meta["fit_info"]["calibration"] != "isotonic_strict_past_oof"
            or meta["fit_info"]["calibrator_degenerate"]
            or meta["fit_info"]["n_calib_rows"] != len(samples)
            or protocol["protocol"] != "strict_past_oof_isotonic_v1"
            or protocol["booster_calib_frac"] != 0. or protocol["n_oof_blocks"] != 8
            or protocol["score_space"] != "raw_race_softmax" or protocol["threshold_checksum"] != checksum):
        raise ValueError("New outer isotonic source/threshold receipt differs")
    for key in ("n_oof_rows", "n_oof_races", "n_positives", "n_distinct_scores", "oof_pred_from", "oof_pred_through"):
        if protocol[key] != info[key]:
            raise ValueError(f"New outer isotonic material identity differs: {key}")
    transformed = np.asarray(calibrator.transform(raw), float)
    if transformed.shape != raw.shape or not np.isfinite(transformed).all() or ((transformed < 0) | (transformed > 1)).any():
        raise ValueError("New isotonic OOF transform is invalid")
    return {"rows": len(samples), "races": int(samples.race_id.nunique()), "blocks": 7,
            "parquet_sha256": R.sha(path), "native_margin_sha256": digest(samples.margin.to_numpy(float)),
            "raw_sha256": digest(raw), "isotonic_transform_sha256": digest(transformed),
            "threshold_checksum": checksum, "original_keys_labels_and_cutoffs_exact": True,
            "new_outer_isotonic_material_receipt_exact": True, "independent_isotonic_fit_math": False}


def check(out=OUT):
    out = Path(out).resolve()
    start = time.monotonic()
    source = Path(__file__).resolve()
    source_before = R.sha(source)
    archive = out / "selfcheck-source"
    archive.mkdir(exist_ok=False)
    shutil.copy2(source, archive / "selfcheck.py")
    R.write(archive / "source-sha256.json", hash_map([source, archive / "selfcheck.py"]))
    frozen = R.verify(out)
    complete = R.read(out / "fit-complete.json")
    if (
        complete["status"] != "PASS"
        or complete["outer_jobs"] != 21
        or complete["actual_booster_fits"] != 168
        or complete["new_isotonic_fits"] != 21
        or len(complete["receipts"]) != 21
        or complete["runtime"] != R.runtime()
    ):
        raise ValueError("Expected21 outer168 native and21 isotonic main fits")
    hashes(out, complete["receipts"])
    expected = {
        str((R.folder(y, s, out) / "receipt.json").relative_to(out))
        for y in R.YEARS
        for s in R.SEEDS
    }
    if set(complete["receipts"]) != expected:
        raise ValueError("Wrong completed year/seed set")
    inputs = R.B.common.load_frozen_inputs()
    matrix = R.P.load_candidate_matrix(inputs.matrix)
    model_keys = matrix.frame[["race_id", "horse_id", "race_date"]]
    index = pd.MultiIndex.from_frame(matrix.frame[R.B.KEYS])
    outcomes = {race.context.race_id: race for race in inputs.races}
    jobs = []
    body_count = 0
    for year in R.YEARS:
        for seed in R.SEEDS:
            job = R.folder(year, seed, out)
            receipt = R.read(job / "receipt.json")
            hashes(job, receipt["hashes"])
            R.B.verify_old(year, seed)
            if (
                receipt["year"] != year
                or receipt["seed"] != seed
                or receipt["arm"] != "candidate"
                or receipt["te_policy"] != "original_oof"
                or receipt["feature_mode"] != "candidate"
                or not receipt["batch_oof"] or not receipt["full_ooof_isotonic_original_contract"]
                or receipt["smoke"]
                or receipt["actual_booster_fits"] != 8
                or receipt["outer_rounds"] != 900
                or receipt["protocol_sha256"] != R.sha(out / "protocol.json")
                or receipt["runtime"] != R.runtime()
                or receipt["snapshot_sha256"] != R.B.common.SNAPSHOT_SHA256
                or R.S.clean(receipt["recipe"])
                != R.S.clean(R.R.original.recipe(seed=seed).meta())
            ):
                raise ValueError("Candidate receipt recipe/runtime/protocol differs")
            trace = R.read(job / "fit_trace.json")
            old = R.read(R.B.fit_folder(year, seed) / "fit_trace.json")
            if trace["actual_booster_fits"] != 8 or len(trace["fits"]) != 8:
                raise ValueError("Eight native roles required")
            roles = [
                check_role(job, e, o, year, seed, model_keys)
                for e, o in zip(trace["fits"], old["fits"], strict=True)
            ]
            body_count += len(roles)
            oof = R.read(job / "oof_info.json")
            original_oof = R.read(R.B.fit_folder(year, seed) / "oof_info.json")
            for key in [
                "n_oof_races",
                "n_oof_rows",
                "n_positives",
                "n_dead_heat_races",
                "n_incomplete_races",
                "oof_pred_from",
                "oof_pred_through",
            ]:
                if oof[key] != original_oof[key]:
                    raise ValueError("Original OOF teacher population changed")
            oof_contract = check_oof(job, year, trace["fits"], outcomes)
            outer = check_outer(job, year, seed, matrix, index)
            jobs.append(
                {
                    "year": year,
                    "seed": seed,
                    "roles": roles,
                    "outer": outer,
                    "oof_rows": oof_contract["rows"],
                    "oof_contract": oof_contract,
                    "receipt_sha256": R.sha(job / "receipt.json"),
                }
            )
        print(
            f"track_variant_mix_selfcheck year={year} jobs={len(jobs)} bodies={body_count}",
            flush=True,
        )
    if body_count != 168:
        raise ValueError("Main native role count differs")
    R.verify(out)
    source = Path(__file__).resolve()
    if R.sha(source) != source_before:
        raise ValueError("Selfcheck source changed during execution")
    result = {
        "status": "PASS",
        "scope": "saved body/original-TE encoder/schema/OOF cutoff/recipe and outer native-vector contract; independent feature/isotonic math and full Harville/metrics/accounting audit separate",
        "outer_reloaded": 21,
        "native_metadata_and_hashes": body_count,
        "original_te_encoder_contracts": body_count * len(TE_COLUMNS),
        "new_booster_fits_by_selfcheck": 0,
        "new_calibrator_fits_by_selfcheck": 0,
        "jobs": jobs,
        "runtime": dict(R.runtime(), pyarrow=pa.__version__),
        "source_sha256": {str(source.relative_to(ROOT)): source_before},
        "source_unchanged_during_check": True,
        "protocol_sha256": R.sha(out / "protocol.json"),
        "fit_complete_sha256": R.sha(out / "fit-complete.json"),
        "frozen_binding_count": len(frozen["input_and_source_sha256"]),
        "elapsed_seconds": time.monotonic() - start,
    }
    R.write(out / "selfcheck-report.json", result)
    R.write(
        out / "selfcheck-output-sha256.json",
        hash_map([source, out / "selfcheck-report.json", out / "fit-complete.json", out / "protocol.json",
                  archive / "selfcheck.py", archive / "source-sha256.json"]),
    )
    print("Track-variant mixture saved-contract selfcheck PASS zero fits", flush=True)


def finalize_evidence(out=OUT):
    """Hash only after the selfcheck process exits; stdout must use a separate log."""
    out = Path(out).resolve()
    source = Path(__file__).resolve()
    report = R.read(out / "selfcheck-report.json")
    if (report["status"] != "PASS" or report["source_sha256"] != {str(source.relative_to(ROOT)): R.sha(source)}
            or report["protocol_sha256"] != R.sha(out / "protocol.json")):
        raise ValueError("Cannot finalize unsuccessful, stale or changed selfcheck")
    hashes(ROOT, R.read(out / "selfcheck-output-sha256.json"))
    hashes(ROOT, R.read(out / "selfcheck-source/source-sha256.json"))
    log = out / "selfcheck.log"
    before = log.stat()
    for fd in (1, 2):
        current = os.fstat(fd)
        if (current.st_dev, current.st_ino) == (before.st_dev, before.st_ino):
            raise ValueError("Finalize only after closing selfcheck.log; use a separate finalization log")
    with log.open("rb") as stream:
        stream.seek(max(0, before.st_size - 4096))
        if b"Track-variant mixture saved-contract selfcheck PASS zero fits" not in stream.read():
            raise ValueError("Closed selfcheck log lacks the completion marker")
    paths = [source, *sorted((out / "selfcheck-source").glob("*")), log,
             out / "selfcheck-report.json", out / "selfcheck-output-sha256.json",
             out / "protocol.json", out / "fit-complete.json"]
    evidence = hash_map(paths)
    after = log.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Selfcheck log changed while binding evidence")
    R.write(out / "selfcheck-evidence-sha256.json", evidence)
    print("Track-variant mixture selfcheck closed-log evidence PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--finalize-evidence", action="store_true")
    arguments = parser.parse_args()
    (finalize_evidence if arguments.finalize_evidence else check)(arguments.out)
