"""Auxiliary saved-contract inspection; zero calibration/booster fitting."""

# ruff: noqa: E402 -- OOF module sets numerical thread limits.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import pickle
import time

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


T = module("member_saved_check_oof", HERE / "oof.py")
M = module("member_saved_check_mixture", HERE / "mixture.py")
P = module("member_saved_check_protocol", HERE / "protocol.py")
Q = module("member_saved_check_quote", HERE / "quote151.py")
import numpy as np
import pandas as pd

ROOT, OUT = T.ROOT, T.OUT


def digest_array(values):
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def check_hashes(folder, hashes):
    for name, expected in hashes.items():
        if T.sha(Path(folder) / name) != expected:
            raise ValueError(f"Saved artifact changed: {name}")


def exact(left, right):
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True), right.reset_index(drop=True), check_exact=True
    )


def load_calibrator(path):
    # The caller checks the containing receipt and frozen source hashes first.
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def same_softmax(samples, name):
    raw = np.empty(len(samples), dtype=float)
    for positions in samples.groupby(
        "race_id", sort=False, observed=True
    ).indices.values():
        p = T.race_softmax(
            samples.iloc[positions][f"{name}_margin"].to_numpy(float), [len(positions)]
        )
        raw[positions] = p
    np.testing.assert_array_equal(raw, samples[f"{name}_raw"].to_numpy(float))


def inspect_job(out, year, seed, inputs, positions, index):
    T.verify_old(year, seed)
    folder = T.job_folder(out, year, seed)
    receipt = T.read(folder / "receipt.json")
    check_hashes(folder, receipt["hashes"])
    if (
        receipt["year"] != year
        or receipt["seed"] != seed
        or receipt["new_booster_fits"] != 0
        or receipt["new_isotonic_fits"] != 1
        or receipt["aa_isotonic_refits"] != 1
        or receipt["scope"] != T.CONFIG["routing"]
        or receipt["runtime"] != T.runtime()
        or receipt["protocol_sha256"] != T.sha(out / "protocol.json")
        or receipt["source_models_receipt_sha256"]
        != T.sha(T.fit_folder(year, seed) / "receipt.json")
        or receipt["source_outer_raw_sha256"] != T.sha(T.member_path(year, seed))
    ):
        raise ValueError("OOF job receipt identity/count/source differs")
    samples = pd.read_parquet(folder / "samples.parquet")
    if (
        samples.duplicated(T.KEYS).any()
        or not samples.y_win.isin([0, 1]).all()
        or set(samples.block) != set(range(1, 8))
    ):
        raise ValueError("OOF sample identity/teacher/block differs")
    if not (pd.to_datetime(samples.train_through) < pd.to_datetime(samples.day)).all():
        raise ValueError("OOF row violates strict train-before-target day")
    old_info = T.read(T.fit_folder(year, seed) / "oof_info.json")
    observed = receipt["original_full_oof"]
    if any(observed[k] != old_info[k] for k in observed):
        raise ValueError(
            "OOF observed counts differ from original saved calibration sample"
        )
    for k, value in {
        "n_oof_rows": len(samples),
        "n_oof_races": samples.race_id.nunique(),
        "n_positives": int(samples.y_win.sum()),
        "n_distinct_scores": samples.full_raw.nunique(),
        "score_min": float(samples.full_raw.min()),
        "score_max": float(samples.full_raw.max()),
        "oof_pred_from": str(samples.day.min()),
        "oof_pred_through": str(samples.day.max()),
    }.items():
        if observed[k] != value:
            raise ValueError(f"OOF sample statistic differs: {k}")
    trace = T.read(T.fit_folder(year, seed) / "fit_trace.json")["fits"]
    plans = T.plan_blocks(inputs.races, year, trace)
    if len(receipt["blocks"]) != 7:
        raise ValueError("Seven inner block attestations required")
    for (block, entry, targets), attest in zip(plans, receipt["blocks"], strict=True):
        kept, _, _ = T.eligible_targets(targets)
        rows, counts, meta = T.block_rows(inputs.matrix.frame, positions, kept)
        saved = samples.loc[samples.block.eq(block)].reset_index(drop=True)
        exact(saved[["race_id", "horse_id", "day", "y_win"]], meta)
        if (
            attest["block"] != block
            or attest["inner_role"] != entry["role"]
            or attest["train_through"] != entry["train_through"]
            or attest["prediction_from"] != entry["prediction_from"]
            or attest["prediction_through"] != entry["prediction_through"]
            or not saved.train_through.eq(entry["train_through"]).all()
            or attest["races"] != len(counts)
            or attest["rows"] != len(rows)
            or attest["counts_sha256"]
            != digest_array(np.asarray(counts, dtype=np.int64))
            or attest["input_frame_sha256"]
            != digest_array(pd.util.hash_pandas_object(rows, index=True).to_numpy())
            or attest["keys_labels_sha256"]
            != hashlib.sha256(saved.to_csv(index=False).encode()).hexdigest()
        ):
            raise ValueError("Inner input/key/label/count/cutoff attestation differs")
    for regime in ["full", "preweight"]:
        same_softmax(samples, regime)
    aa = T.read(folder / "original-aa.json")
    if (
        aa != receipt["original_aa"]
        or aa["status"] != "PASS"
        or aa["aa_isotonic_refits"] != 1
        or not aa["params_dict_exact"]
        or not aa["transform_bit_equal"]
        or not aa["outer_preweight_five_columns_bit_equal"]
        or aa["original_calibrator_replaced"]
    ):
        raise ValueError("Original AA status differs")
    original = load_calibrator(T.fit_folder(year, seed) / "outer/calibrator.pkl")
    meta = T.read(T.fit_folder(year, seed) / "outer/metadata.json")
    if (
        T.stable(original.params_dict()) != aa["threshold_checksum"]
        or aa["threshold_checksum"]
        != meta["fit_info"]["calibration_protocol"]["threshold_checksum"]
    ):
        raise ValueError("Original calibrator thresholds changed")
    calibrator = load_calibrator(folder / "calibrator.pkl")
    loaded = load_calibrator(folder / "calibrator.pkl")
    if (
        calibrator.identity
        or T.canonical(calibrator.params_dict())
        != T.canonical(T.read(folder / "params.json"))
        or T.stable(calibrator.params_dict()) != receipt["calibrator_checksum"]
    ):
        raise ValueError("New saved calibrator params/checksum differs")
    np.testing.assert_array_equal(
        calibrator.transform(samples.preweight_raw),
        loaded.transform(samples.preweight_raw),
    )
    template = pd.read_parquet(T.member_path(year, seed))
    candidate = pd.read_parquet(folder / "candidate-preweight.parquet")
    indices = index.get_indexer(pd.MultiIndex.from_frame(template[T.KEYS]))
    if (indices < 0).any():
        raise ValueError("Outer field missing in frozen full history")
    rows = inputs.matrix.frame.iloc[indices].reset_index(drop=True)
    np.testing.assert_array_equal(rows[T.KEYS], template[T.KEYS])
    model = T.S.load_saved(T.fit_folder(year, seed) / "outer")
    counts = template.groupby("race_id", sort=False, observed=True).size().tolist()
    _, raw = T.batch_raw(model, T.F.preweight(rows), counts)
    np.testing.assert_array_equal(raw, template.p_raw_softmax.to_numpy(float))
    old = T.assemble_frame(template, original)
    np.testing.assert_array_equal(
        old[T.PROBABILITY_COLUMNS], template[T.PROBABILITY_COLUMNS]
    )
    new = T.assemble_frame(template, loaded)
    exact(candidate, new)
    if (
        len(candidate) != receipt["candidate_rows"]
        or candidate.race_id.nunique() != receipt["candidate_races"]
    ):
        raise ValueError("Outer candidate population differs")
    return {
        "year": year,
        "seed": seed,
        "old_models_hashed": 8,
        "original_AA_exact": True,
        "new_calibrator_reload_exact": True,
        "outer_native_raw_and_five_columns_exact": True,
        "oof_rows": len(samples),
        "oof_races": samples.race_id.nunique(),
        "receipt_sha256": T.sha(folder / "receipt.json"),
    }


def inspect_mixtures(out):
    complete = T.read(out / "mixture-complete.json")
    if complete["status"] != "PASS" or complete["protocol_sha256"] != T.sha(
        out / "protocol.json"
    ):
        raise ValueError("Mixture completion identity differs")
    check_hashes(out, complete["hashes"])
    corrections = pd.read_parquet(out / "correction-inputs.parquet")
    frozen = T.read(M.M.WALK / "run-freeze.json")
    M.M.verify_coefficients(frozen)
    topk = T.read(M.M.TOPK / "summary.json")
    candidates = []
    for seed in T.SEEDS:
        candidates.append(
            pd.concat(
                [
                    pd.read_parquet(
                        T.job_folder(out, y, seed) / "candidate-preweight.parquet"
                    )
                    for y in T.YEARS
                ],
                ignore_index=True,
            )
        )
    result = {}
    for regime in ["preweight", "full"]:
        stored = pd.read_parquet(out / f"mixture-{regime}.parquet")
        baseline = M.load_baseline(regime)
        exact(stored[baseline.columns], baseline)
        replay, error = M.apply_components(
            baseline,
            candidates,
            corrections,
            frozen["coefficients"],
            M.M.stage_fits(topk, regime),
            regime,
        )
        exact(stored, replay)
        for j in range(3, 6):
            np.testing.assert_array_equal(
                stored[f"control_member_{j}_win"], stored[f"candidate_member_{j}_win"]
            )
        if regime == "full":
            for head in ["win", "top2", "top3"]:
                np.testing.assert_array_equal(
                    stored[f"control_p_{head}"], stored[f"candidate_p_{head}"]
                )
            for j in range(6):
                np.testing.assert_array_equal(
                    stored[f"control_member_{j}_win"],
                    stored[f"candidate_member_{j}_win"],
                )
        result[regime] = {
            "rows": len(stored),
            "races": stored.race_id.nunique(),
            "six_components_and_display_bit_equal": True,
            "metadata_and_anchor_components_bit_equal": True,
            "full_original_calibrator_routing": regime == "full",
            "baseline_component_display_maximum_difference": error,
        }
    return result


def inspect_quote(out):
    paths = Q.model_paths()
    quote = pd.read_parquet(out / "quote151-input.parquet")
    predicted, audit = Q.predict_quote_rows(set(quote.race_id))
    exact(quote, predicted)
    if T.canonical(T.read(out / "quote151-parity.json")) != T.canonical(audit):
        raise ValueError("Quote15115body parity receipt differs")
    return {
        "native_bodies": 15,
        "manifest_and_specs_checked": True,
        "complete_quote_input_bit_equal": True,
        "rows": len(quote),
        "races": quote.race_id.nunique(),
        "manifest_sha256": audit["manifest_sha256"],
        "model_bindings": {str(p.relative_to(ROOT)): T.sha(p) for p in paths},
    }


def completed_jobs(out):
    completed = T.read(out / "oof-complete.json")
    if (
        completed["status"] != "PASS"
        or completed["additional_booster_fits"] != 0
        or completed["new_isotonic_fits"] != 21
        or completed["aa_isotonic_refits"] != 21
        or len(completed["receipts"]) != 21
        or completed["runtime"] != T.runtime()
    ):
        raise ValueError(
            "Expected21 complete OOF jobs,21AA+21new iso and zero boosters"
        )
    check_hashes(out, completed["receipts"])
    return completed


def jobs_phase(out):
    out = Path(out).resolve()
    started = time.monotonic()
    protocol = P.verify(out)
    completed_jobs(out)
    inputs = T.common.load_frozen_inputs()
    positions = inputs.matrix.frame.groupby("race_id", sort=False).indices
    index = pd.MultiIndex.from_frame(inputs.matrix.frame[T.KEYS])
    jobs = []
    for year in T.YEARS:
        for seed in T.SEEDS:
            jobs.append(inspect_job(out, year, seed, inputs, positions, index))
        print(f"member_preweight_selfcheck year={year} jobs={len(jobs)}", flush=True)
    P.verify(out)
    source = Path(__file__).resolve()
    phase = {
        "status": "PASS",
        "phase": "jobs",
        "jobs_checked": 21,
        "old_models_hashed": 168,
        "jobs": jobs,
        "runtime": T.runtime(),
        "new_booster_fits": 0,
        "new_isotonic_fits_by_selfcheck": 0,
        "protocol_sha256": T.sha(out / "protocol.json"),
        "oof_complete_sha256": T.sha(out / "oof-complete.json"),
        "selfcheck_source_sha256": T.sha(source),
        "main_binding_count": len(protocol["input_and_source_sha256"]),
        "elapsed_seconds": time.monotonic() - started,
    }
    T.write(out / "checked-jobs.json", phase)
    T.write(
        out / "checked-jobs-sha256.json", {"sha256": T.sha(out / "checked-jobs.json")}
    )
    print("Saved-contract jobs phase PASS zero fits", flush=True)


def check_outputs(out):
    out = Path(out).resolve()
    started = time.monotonic()
    protocol = P.verify(out)
    source = Path(__file__).resolve()
    phase = T.read(out / "checked-jobs.json")
    if (
        T.sha(out / "checked-jobs.json")
        != T.read(out / "checked-jobs-sha256.json")["sha256"]
        or phase["status"] != "PASS"
        or phase["phase"] != "jobs"
        or phase["jobs_checked"] != 21
        or phase["old_models_hashed"] != 168
        or phase["new_booster_fits"] != 0
        or phase["new_isotonic_fits_by_selfcheck"] != 0
        or phase["runtime"] != T.runtime()
        or phase["selfcheck_source_sha256"] != T.sha(source)
        or phase["protocol_sha256"] != T.sha(out / "protocol.json")
        or phase["oof_complete_sha256"] != T.sha(out / "oof-complete.json")
    ):
        raise ValueError("Phase-one evidence/source/runtime/OOF completion changed")
    completed = completed_jobs(out)
    expected = {(y, s) for y in T.YEARS for s in T.SEEDS}
    jobs = phase["jobs"]
    if len(jobs) != 21 or {(j["year"], j["seed"]) for j in jobs} != expected:
        raise ValueError("Phase-one job identities differ")
    for job in jobs:
        folder = T.job_folder(out, job["year"], job["seed"])
        relative = str((folder / "receipt.json").relative_to(out))
        if job["receipt_sha256"] != completed["receipts"][relative]:
            raise ValueError("Phase-one job receipt binding changed")
        check_hashes(folder, T.read(folder / "receipt.json")["hashes"])
    scoring = T.read(out / "score-output-sha256.json")
    check_hashes(out, scoring)
    report = T.read(out / "score-report.json")
    for relative, digest in report["input_output_sha256"].items():
        if T.sha(ROOT / relative) != digest:
            raise ValueError("Score input/output binding differs")
    mixtures = inspect_mixtures(out)
    quote = inspect_quote(out)
    P.verify(out)
    source = Path(__file__).resolve()
    result = {
        "status": "PASS",
        "scope": "saved specification/serialization consistency; independent native/PAVA/math/accounting audit separate",
        "new_booster_fits": 0,
        "new_isotonic_fits_by_selfcheck": 0,
        "jobs_checked": 21,
        "old_models_hashed": 168,
        "jobs": jobs,
        "mixtures": mixtures,
        "quote151": quote,
        "runtime": T.runtime(),
        "elapsed_seconds": phase["elapsed_seconds"] + time.monotonic() - started,
        "checked_jobs_sha256": T.sha(out / "checked-jobs.json"),
        "source_sha256": {str(source.relative_to(ROOT)): T.sha(source)},
        "protocol_sha256": T.sha(out / "protocol.json"),
        "main_binding_count": len(protocol["input_and_source_sha256"]),
    }
    T.write(out / "selfcheck-report.json", result)
    T.write(
        out / "selfcheck-output-sha256.json",
        {
            str(p.relative_to(ROOT)): T.sha(p)
            for p in [
                source,
                out / "selfcheck-report.json",
                out / "checked-jobs.json",
                out / "checked-jobs-sha256.json",
            ]
        },
    )
    print("Saved-contract selfcheck PASS zero fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["jobs", "check-outputs", "finish"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (jobs_phase if args.phase == "jobs" else check_outputs)(args.out)
