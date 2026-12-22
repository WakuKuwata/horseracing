"""Auxiliary saved-contract checks; no fit, ROI scoring or independent TE arithmetic."""

# ruff: noqa: E402 -- training module sets numerical threads first.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import pickle
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "strict_te_saved_check_training", HERE / "run.py"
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


def read_frame(path, columns=None):
    return pd.read_parquet(Path(path), columns=columns, use_threads=False)


def hashes(folder, mapping):
    for name, expected in mapping.items():
        if R.sha(Path(folder) / name) != expected:
            raise ValueError(f"Saved artifact changed: {name}")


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
        or entry["training_te_policy"] != "candidate"
        or meta["actual_rounds"] != 900
        or meta["actual_trees"] != 900
        or meta["objective"] != "pl_topk"
        or meta["postprocess"] != "group_softmax"
        or meta["training_te_policy"] != "candidate"
        or meta["identity"]["year"] != year
        or meta["identity"]["seed"] != seed
        or meta["identity"]["role"] != role
        or meta["identity"]["te_policy"] != "candidate"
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
        prep["training_te_policy"] != "candidate"
        or prep["feature_cols"] != old_prep["feature_cols"]
        or prep["categorical_cols"] != old_prep["categorical_cols"]
        or set(prep["encoders"]) != set(R.E.COLUMNS)
    ):
        raise ValueError("Saved prediction preprocessor differs")
    for col in R.E.COLUMNS:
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
    required = {
        "race_id",
        "horse_id",
        "day",
        "y_win",
        "row_position",
        "global_wins_before",
        "global_starts_before",
        "global_prior_before",
        "global_last_source_day",
        "category_wins_before",
        "category_starts_before",
        "category_last_source_day",
        "category_missing",
        "te",
        "source_index",
        "role",
    }
    audits = []
    if set(entry["te_audit"]) != set(R.E.COLUMNS):
        raise ValueError("Two TE audits per fit required")
    for col in R.E.COLUMNS:
        record = entry["te_audit"][col]
        path = job / record["path"]
        info = footer(path)
        if (
            R.sha(path) != record["sha256"]
            or record["input_keys_sha256"] != source_sha
            or record["rows"] != len(source)
            or info["rows"] != len(source)
            or not required.issubset(info["columns"])
        ):
            raise ValueError("TE audit footer/input/hash differs")
        # Column-only reads bound encoded/index bytes without materializing the audit table.
        encoded = pq.read_table(path, columns=["te", "source_index"], use_threads=False)
        if (
            digest(encoded["te"].to_numpy(), np.float64) != record["encoded_sha256"]
            or digest(encoded["source_index"].to_numpy(), np.int64)
            != record["source_index_sha256"]
        ):
            raise ValueError("Saved TE/index vector bytes differ")
        audits.append({"col": col, "rows": info["rows"], "sha256": record["sha256"]})
    return {
        "role": role,
        "model_sha256": R.sha(body / "model.txt"),
        "rows": len(source),
        "audits": audits,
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


def check(out=OUT):
    out = Path(out).resolve()
    start = time.monotonic()
    source = Path(__file__).resolve()
    source_before = R.sha(source)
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
    model_keys = inputs.matrix.frame[["race_id", "horse_id", "race_date"]]
    index = pd.MultiIndex.from_frame(inputs.matrix.frame[R.B.KEYS])
    jobs = []
    audit_count = body_count = 0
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
                or receipt["te_policy"] != "candidate"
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
            audit_count += sum(len(r["audits"]) for r in roles)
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
            info = footer(job / "oof-samples.parquet")
            if info["rows"] != oof["n_oof_rows"] or not {
                "race_id",
                "horse_id",
                "day",
                "y_win",
                "block",
                "train_through",
                "margin",
                "raw",
            }.issubset(info["columns"]):
                raise ValueError("Saved OOF footer differs")
            outer = check_outer(job, year, seed, inputs.matrix, index)
            jobs.append(
                {
                    "year": year,
                    "seed": seed,
                    "roles": roles,
                    "outer": outer,
                    "oof_rows": info["rows"],
                    "receipt_sha256": R.sha(job / "receipt.json"),
                }
            )
        print(
            f"strict_te_selfcheck year={year} jobs={len(jobs)} bodies={body_count} audits={audit_count}",
            flush=True,
        )
    if body_count != 168 or audit_count != 336:
        raise ValueError("Main native/TE audit counts differ")
    R.verify(out)
    source = Path(__file__).resolve()
    if R.sha(source) != source_before:
        raise ValueError("Selfcheck source changed during execution")
    result = {
        "status": "PASS",
        "scope": "saved body/TE vector byte/index/footer/recipe contract; independent prefix arithmetic and full Harville/metrics/accounting audit separate",
        "outer_reloaded": 21,
        "native_metadata_and_hashes": body_count,
        "te_audit_tables": audit_count,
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
        {
            str(p.relative_to(ROOT)): R.sha(p)
            for p in [source, out / "selfcheck-report.json", out / "fit-complete.json"]
        },
    )
    print("Strict-past TE saved-contract selfcheck PASS zero fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    check(parser.parse_args().out)
