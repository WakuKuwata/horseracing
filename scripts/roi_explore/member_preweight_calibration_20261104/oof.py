"""Frozen-inner replay and regime-aligned member isotonic; zero booster fitting."""

# ruff: noqa: E402 -- native thread settings before numerical imports.
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "preweight_calibration_reference",
    HERE.parent / "first3f_mixture_increment_20261103/infer.py",
)
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
S, D = F.S, F.D

import numpy as np
import pandas as pd
import accuracy_batch_common as common
from horseracing_training.calibration import DEFAULT_CLIP, fit_calibrator
from horseracing_training.calib_split import (
    day_block_partition,
    MIN_OOF_RACES,
    MIN_OOF_ROWS,
    MIN_OOF_POSITIVES,
    MIN_OOF_DISTINCT_SCORES,
)
from horseracing_training.cond_logit import race_softmax
from horseracing_training.predictor import assemble_predictions
from horseracing_training.target_encoding import apply_encoded_columns

OUT = ROOT / "artifacts/member-preweight-calibration-20261104"
PRIOR = ROOT / "artifacts/first3f-scarcity-recheck-20261103"
PREWEIGHT = ROOT / "artifacts/first3f-mixture-increment-20261103"
YEARS, SEEDS = tuple(range(2020, 2027)), (42, 43, 44)
KEYS = ["race_id", "horse_id"]
PROBABILITY_COLUMNS = F.PROBABILITY_COLUMNS
CONFIG = {
    "version": 1,
    "years": list(YEARS),
    "seeds": list(SEEDS),
    "source_arm": "control",
    "additional_booster_fits": 0,
    "new_isotonic_fits": 21,
    "aa_isotonic_refits": 21,
    "oof_blocks": 8,
    "inner_models": 147,
    "features": 125,
    "first3f": "natural unchanged",
    "prediction_mask_columns": list(F.WEIGHT_MASK_COLUMNS),
    "prev_weight": "preserved",
    "routing": {
        "preweight": "new member calibrator",
        "full": "original member calibrator unchanged",
    },
    "calibration": "strict-past raw race-softmax, complete started outcomes incl dead heats, equal horse weights",
    "clip": DEFAULT_CLIP,
    "assembly_eps": 1e-6,
    "stage_discount": None,
    "aa": "full-OOF params_dict/threshold checksum and transforms exact; stop if mismatch",
    "batch": "native raw margins only; canonical per-race softmax; original inner TE/vocab",
    "smoke": {"year": 2026, "seed": 42, "inner": 1, "races": 32, "isotonic_fits": 0},
    "max_workers": 2,
    "threads_each": 1,
    "can_adopt": False,
    "eligible_for_verdict": False,
}
sha, write = S.sha, S.write_json


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(
        S.clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def stable(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def runtime():
    return F.runtime()


def fit_folder(year, seed):
    return PRIOR / "fits" / f"year_{year}" / f"seed_{seed}" / "control"


def member_path(year, seed):
    return (
        PREWEIGHT
        / "member-predictions"
        / f"year_{year}"
        / f"seed_{seed}"
        / "control-preweight.parquet"
    )


def job_folder(out, year, seed):
    return Path(out) / "oof" / str(year) / f"seed_{seed}"


def source_paths():
    paths = D.local_closure(
        {
            "member_preweight_oof": Path(__file__),
            "accuracy_batch_common": Path(common.__file__),
            "member_preweight_reference": Path(F.__file__),
            "member_serializer": Path(S.__file__),
        }
    )
    paths += F.source_paths() + [
        Path(__file__),
        Path(common.__file__),
        ROOT / "scripts/tests/test_member_preweight_calibration_oof_20261104.py",
    ]
    return sorted(set(paths))


def job_inputs(year, seed):
    folder = fit_folder(year, seed)
    files = [folder / n for n in ("receipt.json", "fit_trace.json", "oof_info.json")]
    files += [
        folder / role / n
        for role in ["outer"] + [f"inner_{k:02}" for k in range(1, 8)]
        for n in ("model.txt", "preprocessor.pkl", "calibrator.pkl", "metadata.json")
    ]
    template = member_path(year, seed)
    files += [
        template,
        template.with_suffix(".receipt.json"),
        template.with_suffix(".roundtrip.json"),
    ]
    return files


def input_paths():
    paths = [
        common.SNAPSHOT,
        common.SNAPSHOT.with_suffix(".json"),
        common.SOURCE / "run-freeze.json",
        PRIOR / "protocol.json",
        PRIOR / "protocol-sha256.json",
        PRIOR / "fit-complete.json",
        PRIOR / "input-receipt.json",
        PRIOR / "inputs/folds.json",
        PREWEIGHT / "protocol.json",
        PREWEIGHT / "inference-complete.json",
    ]
    paths += [p for y in YEARS for s in SEEDS for p in job_inputs(y, s)]
    return sorted(set(paths))


def verify(out):
    out = Path(out).resolve()
    document = read(out / "protocol.json")
    if sha(out / "protocol.json") != read(out / "protocol-sha256.json")["sha256"]:
        raise ValueError("Protocol SHA sidecar differs")
    if (
        canonical(document["config"]["oof"]) != canonical(CONFIG)
        or document["oof_runtime"] != runtime()
    ):
        raise ValueError("Frozen OOF config/runtime differs")
    hashes = document["input_and_source_sha256"]
    for p in source_paths() + input_paths():
        if str(p.resolve().relative_to(ROOT)) not in hashes:
            raise ValueError(f"Missing OOF binding {p}")
    F.check_hashes(hashes)
    return document


def verify_old(year, seed):
    folder = fit_folder(year, seed)
    receipt = read(folder / "receipt.json")
    if (
        receipt["year"] != year
        or receipt["seed"] != seed
        or receipt["arm"] != "control"
        or receipt["smoke"]
        or receipt["actual_booster_fits"] != 8
        or receipt["outer_rounds"] != 900
        or receipt["snapshot_sha256"] != common.SNAPSHOT_SHA256
        or receipt["runtime"] != read(PRIOR / "protocol.json")["runtime"]
    ):
        raise ValueError("Original model receipt identity differs")
    for name, digest in receipt["hashes"].items():
        if sha(folder / name) != digest:
            raise ValueError("Original inner/outer artifact differs before loading")
    template = member_path(year, seed)
    r = read(template.with_suffix(".receipt.json"))
    if (
        r["year"] != year
        or r["seed"] != seed
        or r["arm"] != "control"
        or r["regime"] != "preweight"
        or sha(template) != r["hashes"][template.name]
    ):
        raise ValueError("Frozen outer preweight member differs")
    return receipt


def plan_blocks(races, year, trace):
    train = sorted(
        [r for r in races if r.context.race_date.year < year],
        key=lambda r: (r.context.race_date, r.context.race_id),
    )
    if (
        not train
        or len(trace) != 8
        or [x["role"] for x in trace]
        != ["outer"] + [f"inner_{k:02}" for k in range(1, 8)]
    ):
        raise ValueError("Unexpected original OOF roles/train population")
    if set(trace[0]["train_race_ids"]) != {r.context.race_id for r in train}:
        raise ValueError("Outer train race set differs")
    days = sorted({r.context.race_date for r in train})
    plans = []
    for k, (earlier, block) in enumerate(day_block_partition(days, 8), 1):
        es, bs = set(earlier), set(block)
        before = [r.context for r in train if r.context.race_date in es]
        targets = [r for r in train if r.context.race_date in bs]
        entry = trace[k]
        ids = [r.race_id for r in before]
        if (
            ids != entry["train_race_ids"]
            or stable(ids) != entry["train_ids_sha256"]
            or str(max(earlier)) != entry["train_through"]
            or str(min(earlier)) != entry["train_from"]
            or str(min(block)) != entry["prediction_from"]
            or str(max(block)) != entry["prediction_through"]
            or max(earlier) >= min(block)
        ):
            raise ValueError("Strict-past day partition differs from saved fit trace")
        plans.append((k, entry, targets))
    return plans


def eligible_targets(targets):
    kept = []
    incomplete = dead = 0
    for er in targets:
        ids = [h.horse_id for h in er.context.started_horses]
        winners = {label.horse_id for label in er.labels if label.win == 1}
        if not winners.issubset(ids):
            raise ValueError("Winner outside started field")
        if (
            not ids
            or er.n_result_rows is None
            or er.n_result_rows < len(ids)
            or not winners
        ):
            incomplete += 1
            continue
        if len(winners) > 1:
            dead += 1
        kept.append((er, ids, winners))
    return kept, incomplete, dead


def block_rows(frame, positions, kept):
    take, counts, meta = [], [], []
    all_ids = frame.horse_id.to_numpy()
    for er, ids, winners in kept:
        source = positions[er.context.race_id]
        source_ids = all_ids[source].tolist()
        if len(source_ids) != len(set(source_ids)) or set(source_ids) != set(ids):
            raise ValueError("Snapshot complete started field differs")
        mapping = dict(zip(source_ids, source, strict=True))
        take.extend(mapping[hid] for hid in ids)
        counts.append(len(ids))
        meta.extend(
            {
                "race_id": er.context.race_id,
                "horse_id": hid,
                "day": er.context.race_date,
                "y_win": int(hid in winners),
            }
            for hid in ids
        )
    if not kept:
        raise ValueError("Unexpected empty OOF block")
    rows = frame.iloc[take].reset_index(drop=True)
    meta = pd.DataFrame(meta)
    np.testing.assert_array_equal(rows[KEYS].to_numpy(), meta[KEYS].to_numpy())
    np.testing.assert_array_equal(
        pd.to_datetime(rows.race_date).to_numpy(dtype="datetime64[ns]"),
        pd.to_datetime(meta.day).to_numpy(dtype="datetime64[ns]"),
    )
    return rows, counts, meta


def model_matrix(model, rows):
    x = rows[model.feature_cols].copy()
    encoded = {
        name: encoder.transform(rows[name]) for name, encoder in model.encoders.items()
    }
    return apply_encoded_columns(x, encoded, model.feature_cols)


def batch_raw(model, rows, counts):
    if (
        not counts
        or min(counts) < 1
        or sum(counts) != len(rows)
        or rows.duplicated(KEYS).any()
        or rows.groupby("race_id", sort=False, observed=True).size().tolist() != counts
        or not np.array_equal(
            pd.factorize(rows.race_id, sort=False)[0],
            np.repeat(np.arange(len(counts)), counts),
        )
    ):
        raise ValueError("Invalid complete contiguous raw-margin batch")
    x = model_matrix(model, rows)
    margins = np.asarray(
        model.booster.predict(x, raw_score=True, num_threads=1), dtype=float
    )
    if margins.shape != (len(rows),) or not np.isfinite(margins).all():
        raise ValueError("Invalid native raw margins")
    probabilities = np.empty_like(margins)
    cursor = 0
    for count in counts:
        probabilities[cursor : cursor + count] = race_softmax(
            margins[cursor : cursor + count], [count]
        )
        cursor += count
    if not np.isfinite(probabilities).all() or (probabilities <= 0).any():
        raise ValueError("Invalid raw group softmax")
    return margins, probabilities


def same_perrace(model, rows, counts, margins, probabilities):
    start = 0
    for n in counts:
        data = rows.iloc[start : start + n]
        context = SimpleNamespace(
            started_horses=[SimpleNamespace(horse_id=h) for h in data.horse_id]
        )
        reference_margin = model.booster.predict(
            model_matrix(model, data), raw_score=True, num_threads=1
        )
        np.testing.assert_array_equal(reference_margin, margins[start : start + n])
        reference, _, _ = S.predict_loaded(model, context, data)
        np.testing.assert_array_equal(reference, probabilities[start : start + n])
        start += n


def sufficiency(samples, column):
    scores = samples[column].to_numpy(float)
    labels = samples.y_win.to_numpy(int)
    if (
        samples.race_id.nunique() < MIN_OOF_RACES
        or len(samples) < MIN_OOF_ROWS
        or labels.sum() < MIN_OOF_POSITIVES
        or len(np.unique(scores)) < MIN_OOF_DISTINCT_SCORES
        or len(np.unique(labels)) < 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Original OOF isotonic sufficiency floors not met")


def assemble_frame(template, calibrator):
    result = template.copy()
    raw = result.p_raw_softmax.to_numpy(float)
    unscaled = np.asarray(calibrator.transform(raw), float)
    result["p_isotonic_unscaled"] = unscaled
    for positions in result.groupby(
        "race_id", sort=False, observed=True
    ).indices.values():
        ids = result.iloc[positions].horse_id.tolist()
        heads = S.prediction_array(
            ids,
            assemble_predictions(
                ids, unscaled[positions], eps=1e-6, stage_discount=None
            ),
        )
        result.loc[result.index[positions], ["p_win", "p_top2", "p_top3"]] = heads
    pd.testing.assert_frame_equal(
        template.drop(columns=PROBABILITY_COLUMNS),
        result.drop(columns=PROBABILITY_COLUMNS),
        check_exact=True,
    )
    np.testing.assert_array_equal(result.p_raw_softmax, template.p_raw_softmax)
    return result


def reproduce_original(samples, original, metadata, template):
    sufficiency(samples, "full_raw")
    fitted = fit_calibrator(
        samples.full_raw.to_numpy(float),
        samples.y_win.to_numpy(int),
        method="isotonic",
        clip=DEFAULT_CLIP,
    )
    if fitted.identity or canonical(fitted.params_dict()) != canonical(
        original.params_dict()
    ):
        raise ValueError("Full OOF isotonic threshold/clip AA mismatch")
    checksum = stable(fitted.params_dict())
    if checksum != metadata["fit_info"]["calibration_protocol"]["threshold_checksum"]:
        raise ValueError("Original isotonic checksum differs")
    for values in (
        samples.full_raw.to_numpy(float),
        template.p_raw_softmax.to_numpy(float),
    ):
        np.testing.assert_array_equal(
            fitted.transform(values), original.transform(values)
        )
    reference = assemble_frame(template, original)
    np.testing.assert_array_equal(
        reference[PROBABILITY_COLUMNS].to_numpy(float),
        template[PROBABILITY_COLUMNS].to_numpy(float),
    )
    return {
        "status": "PASS",
        "params_dict_exact": True,
        "threshold_checksum": checksum,
        "transform_bit_equal": True,
        "outer_preweight_five_columns_bit_equal": True,
        "aa_isotonic_refits": 1,
        "original_calibrator_replaced": False,
    }


def smoke(out):
    out = Path(out).resolve()
    runtime()
    verify_old(2026, 42)
    inputs = common.load_frozen_inputs()
    trace = read(fit_folder(2026, 42) / "fit_trace.json")["fits"]
    k, entry, targets = plan_blocks(inputs.races, 2026, trace)[0]
    kept, _, _ = eligible_targets(targets)
    kept = kept[:32]
    if len(kept) != 32:
        raise ValueError("Exactly32 original OOF races required")
    rows, counts, _ = block_rows(
        inputs.matrix.frame,
        inputs.matrix.frame.groupby("race_id", sort=False).indices,
        kept,
    )
    model = S.load_saved(fit_folder(2026, 42) / "inner_01")
    result = {}
    for regime, frame in [("full", rows), ("preweight", F.preweight(rows))]:
        margins, p = batch_raw(model, frame, counts)
        same_perrace(model, frame, counts, margins, p)
        result[regime] = {
            "rows": len(frame),
            "races": len(counts),
            "raw_softmax_bit_equal": True,
            "raw_margin_bit_equal": True,
            "margins_sha256": hashlib.sha256(margins.tobytes()).hexdigest(),
            "raw_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
        }
    write(
        out / "smoke-report.json",
        {
            "status": "PASS",
            "year": 2026,
            "seed": 42,
            "inner": k,
            "train_through": entry["train_through"],
            "regimes": result,
            "new_booster_fits": 0,
            "isotonic_fits": 0,
            "runtime": runtime(),
            "source_sha256": {
                str(p.resolve().relative_to(ROOT)): sha(p) for p in source_paths()
            },
            "input_sha256": {
                str(p.resolve().relative_to(ROOT)): sha(p)
                for p in [
                    common.SNAPSHOT,
                    common.SNAPSHOT.with_suffix(".json"),
                    *job_inputs(2026, 42),
                ]
            },
        },
    )


def job(year, seed, out):
    out = Path(out).resolve()
    verify(out)
    if year not in YEARS or seed not in SEEDS:
        raise ValueError("Unregistered year/seed")
    verify_old(year, seed)
    destination = job_folder(out, year, seed)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    inputs = common.load_frozen_inputs()
    frame = inputs.matrix.frame
    trace = read(fit_folder(year, seed) / "fit_trace.json")["fits"]
    plans = plan_blocks(inputs.races, year, trace)
    positions = frame.groupby("race_id", sort=False).indices
    samples = []
    attest = []
    n_incomplete = n_dead = 0
    for k, entry, targets in plans:
        kept, incomplete, dead = eligible_targets(targets)
        n_incomplete += incomplete
        n_dead += dead
        if len(kept) != entry["prediction_projection"]["n_calls"]:
            raise ValueError("Original OOF block population differs")
        rows, counts, meta = block_rows(frame, positions, kept)
        model = S.load_saved(fit_folder(year, seed) / f"inner_{k:02}")
        metadata = model.metadata
        if (
            metadata["identity"]["year"] != year
            or metadata["identity"]["seed"] != seed
            or metadata["identity"]["arm"] != "control"
            or metadata["identity"]["role"] != entry["role"]
            or metadata["actual_rounds"] != 900
            or metadata["fit_info"]["train_through"] != entry["train_through"]
            or len(model.feature_cols) != 125
        ):
            raise ValueError("Inner-specific artifact identity/TE/time differs")
        meta["block"] = k
        meta["train_through"] = entry["train_through"]
        for regime, data in [("full", rows), ("preweight", F.preweight(rows))]:
            margins, p = batch_raw(model, data, counts)
            meta[f"{regime}_margin"] = margins
            meta[f"{regime}_raw"] = p
        samples.append(meta)
        attest.append(
            {
                "block": k,
                "inner_role": entry["role"],
                "train_through": entry["train_through"],
                "prediction_from": entry["prediction_from"],
                "prediction_through": entry["prediction_through"],
                "rows": len(rows),
                "races": len(counts),
                "counts_sha256": hashlib.sha256(
                    np.asarray(counts, dtype=np.int64).tobytes()
                ).hexdigest(),
                "input_frame_sha256": hashlib.sha256(
                    pd.util.hash_pandas_object(rows, index=True).to_numpy().tobytes()
                ).hexdigest(),
                "keys_labels_sha256": hashlib.sha256(
                    meta.to_csv(index=False).encode()
                ).hexdigest(),
            }
        )
        print(
            f"oof_replayed year={year} seed={seed} block={k} rows={len(rows)}",
            flush=True,
        )
    samples = pd.concat(samples, ignore_index=True)
    saved = read(fit_folder(year, seed) / "oof_info.json")
    full = samples.full_raw.to_numpy(float)
    observed = {
        "n_oof_rows": len(samples),
        "n_oof_races": samples.race_id.nunique(),
        "n_positives": int(samples.y_win.sum()),
        "n_distinct_scores": len(np.unique(full)),
        "n_dead_heat_races": n_dead,
        "n_incomplete_races": n_incomplete,
        "score_min": float(full.min()),
        "score_max": float(full.max()),
        "oof_pred_from": str(samples.day.min()),
        "oof_pred_through": str(samples.day.max()),
    }
    if any(observed[key] != saved[key] for key in observed):
        raise ValueError("Replayed full OOF metadata differs")
    with (destination / "samples.parquet").open("xb") as handle:
        samples.to_parquet(handle, index=False)
    template = pd.read_parquet(member_path(year, seed))
    outermeta = read(fit_folder(year, seed) / "outer/metadata.json")
    with (fit_folder(year, seed) / "outer/calibrator.pkl").open("rb") as handle:
        original = pickle.load(handle)
    aa = reproduce_original(samples, original, outermeta, template)
    write(destination / "original-aa.json", aa)
    sufficiency(samples, "preweight_raw")
    calibrated = fit_calibrator(
        samples.preweight_raw.to_numpy(float),
        samples.y_win.to_numpy(int),
        method="isotonic",
        clip=DEFAULT_CLIP,
    )
    if calibrated.identity:
        raise ValueError("New preweight calibration became identity")
    with (destination / "calibrator.pkl").open("xb") as handle:
        pickle.dump(calibrated, handle, protocol=5)
    write(destination / "params.json", calibrated.params_dict())
    with (destination / "calibrator.pkl").open("rb") as handle:
        loaded = pickle.load(handle)
    np.testing.assert_array_equal(
        loaded.transform(samples.preweight_raw),
        calibrated.transform(samples.preweight_raw),
    )
    result = assemble_frame(template, loaded)
    with (destination / "candidate-preweight.parquet").open("xb") as handle:
        result.to_parquet(handle, index=False)
    np.testing.assert_array_equal(
        pd.read_parquet(destination / "candidate-preweight.parquet")[
            PROBABILITY_COLUMNS
        ],
        result[PROBABILITY_COLUMNS],
    )
    verify(out)
    receipt = {
        "year": year,
        "seed": seed,
        "new_booster_fits": 0,
        "new_isotonic_fits": 1,
        "aa_isotonic_refits": 1,
        "scope": CONFIG["routing"],
        "original_full_oof": observed,
        "blocks": attest,
        "original_aa": aa,
        "runtime": runtime(),
        "protocol_sha256": sha(out / "protocol.json"),
        "source_models_receipt_sha256": sha(fit_folder(year, seed) / "receipt.json"),
        "source_outer_raw_sha256": sha(member_path(year, seed)),
        "calibrator_checksum": stable(calibrated.params_dict()),
        "candidate_rows": len(result),
        "candidate_races": result.race_id.nunique(),
        "elapsed_seconds": time.monotonic() - started,
        "hashes": {p.name: sha(p) for p in destination.iterdir() if p.is_file()},
    }
    write(destination / "receipt.json", receipt)
    print(
        f"oof_completed year={year} seed={seed} seconds={receipt['elapsed_seconds']:.1f}",
        flush=True,
    )


def run(out, workers=2):
    out = Path(out).resolve()
    verify(out)
    if workers not in (1, 2):
        raise ValueError("Maximum two single-thread workers")
    jobs = iter((y, s) for y in reversed(YEARS) for s in SEEDS)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}

        def submit(pair):
            y, s = pair
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "_job",
                "--out",
                str(out),
                "--year",
                str(y),
                "--seed",
                str(s),
            ]
            active[pool.submit(subprocess.run, cmd, check=True)] = pair

        for _ in range(workers):
            submit(next(jobs))
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            for future in done:
                del active[future]
            for _ in done:
                pair = next(jobs, None)
                if pair is not None:
                    submit(pair)
    verify(out)
    receipts = {
        str(p.relative_to(out)): sha(p) for p in out.glob("oof/*/seed_*/receipt.json")
    }
    if len(receipts) != 21:
        raise ValueError("Expected all21 complete calibration jobs")
    write(
        out / "oof-complete.json",
        {
            "status": "PASS",
            "additional_booster_fits": 0,
            "new_isotonic_fits": 21,
            "aa_isotonic_refits": 21,
            "receipts": receipts,
            "elapsed_seconds": time.monotonic() - started,
            "runtime": runtime(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "run", "_job"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--year", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args.out)
    elif args.command == "run":
        run(args.out, args.workers)
    else:
        job(args.year, args.seed, args.out)
