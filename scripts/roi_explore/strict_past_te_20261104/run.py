"""One strict-past training-TE candidate, preserving the original joint125 recipe."""

# ruff: noqa: E402 -- one native thread before numerical imports.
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
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import pickle
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


R = module(
    "strict_te_old_runner", HERE.parent / "first3f_scarcity_recheck_20261103/run.py"
)
B = module(
    "strict_te_batch", HERE.parent / "member_preweight_calibration_20261104/oof.py"
)
S = module("strict_te_serializer", HERE / "serialize.py")
E = module("strict_te_encoding", HERE / "encoding.py")
import numpy as np
import pandas as pd
import horseracing_training.predictor as predictor_module
from horseracing_training.calib_split import day_block_partition

OUT = ROOT / "artifacts/strict-past-te-20261104"
YEARS, SEEDS = tuple(range(2020, 2027)), (42, 43, 44)
ORIGINAL_TE = predictor_module.oof_target_encode
CONFIG = {
    "experiment": "strict_past_training_te_v1",
    "years": list(YEARS),
    "seeds": list(SEEDS),
    "main_outer_fits": 21,
    "main_booster_fits": 168,
    "inner_fits_per_outer": 7,
    "rounds": 900,
    "scope": 125,
    "recipe": "original first3f-recheck/control, natural first3f, colsample_bytree1.0, PLtop3, TE10, weightmask.5",
    "encoding": E.CONFIG,
    "calibration": "original full-information strict-past OOF8 isotonic",
    "regimes": ["full", "preweight"],
    "workers": 2,
    "threads_each": 1,
    "smoke": {
        "year": 2026,
        "seed": 42,
        "through": "2008-12-31",
        "rounds": 5,
        "oof_blocks": 2,
        "outer_jobs": 3,
        "booster_fits": 6,
    },
    "neutral_aa": {
        "year": 2026,
        "seed": 42,
        "rounds": 900,
        "booster_fits": 1,
        "isotonic_fits": 0,
    },
    "can_adopt": False,
    "eligible_for_verdict": False,
}
sha, read, write, stable = B.sha, B.read, B.write, B.stable


def folder(year, seed, out=OUT):
    return Path(out) / "fits" / f"year_{year}" / f"seed_{seed}" / "candidate"


def runtime():
    return R.runtime()


def source_paths():
    roots = {
        "strict_te_run": Path(__file__),
        "strict_te_encoding": HERE / "encoding.py",
        "strict_te_serialize": HERE / "serialize.py",
        "strict_te_old_runner": Path(R.__file__),
        "strict_te_batch": Path(B.__file__),
    }
    return sorted(
        set(
            R.D.local_closure(roots)
            + [
                Path(__file__),
                HERE / "encoding.py",
                HERE / "serialize.py",
                Path(R.__file__),
                Path(B.__file__),
                ROOT / "scripts/tests/test_strict_past_te_encoding_20261104.py",
                ROOT / "scripts/tests/test_strict_past_te_fit_20261104.py",
                *[
                    Path(m.__file__).resolve()
                    for m in (
                        R.sklearn_isotonic,
                        R.sklearn_isotonic_native,
                        R.scipy_interpolate,
                    )
                ],
                R.NATIVE,
            ]
        )
    )


def input_paths():
    paths = [
        B.common.SNAPSHOT,
        B.common.SNAPSHOT.with_suffix(".json"),
        B.common.SOURCE / "run-freeze.json",
        B.PRIOR / "protocol.json",
        B.PRIOR / "protocol-sha256.json",
        B.PRIOR / "fit-complete.json",
        B.PRIOR / "input-receipt.json",
        B.PRIOR / "inputs/folds.json",
    ]
    for y in YEARS:
        for s in SEEDS:
            paths.extend(B.job_inputs(y, s))
            paths.append(B.fit_folder(y, s) / "predictions-natural.parquet")
    return sorted(set(paths))


def verify(out=OUT):
    return module("strict_te_protocol_verify", HERE / "protocol.py").verify(
        Path(out).resolve()
    )


def write_parquet(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)


def frame_hash(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    ).hexdigest()


def encoder_identity(encoder):
    return {
        "col": encoder.col,
        "prior": encoder.prior,
        "smoothing": encoder.smoothing,
        "mapping": encoder.mapping,
    }


def check_final_encoders(base, reference_folder, *, check_recipe=True):
    with (Path(reference_folder) / "preprocessor.pkl").open("rb") as handle:
        old = pickle.load(handle)
    if check_recipe:
        metadata = read(Path(reference_folder) / "metadata.json")
        current = base.fit_info_
        for key in [
            "params",
            "feature_cols",
            "categorical_cols",
            "objective",
            "postprocess",
            "weight_mask",
            "te_smoothing",
            "target_encode_cols",
            "n_train_rows",
            "n_model_rows",
            "model_fit_through",
            "train_through",
        ]:
            if S.clean(current[key]) != S.clean(metadata["fit_info"][key]):
                raise ValueError(f"Original model recipe/data contract differs: {key}")
        vocab = S.categorical_vocab_from_booster(
            base.win_model_.booster_,
            current["feature_cols"],
            current["categorical_cols"],
        )
        if vocab != metadata["categorical_vocab"]:
            raise ValueError("Original non-TE categorical vocabulary changed")
    if set(base.encoders_) != set(old["encoders"]):
        raise ValueError("Final encoder columns changed")
    for col, encoder in base.encoders_.items():
        if encoder_identity(encoder) != encoder_identity(old["encoders"][col]):
            raise ValueError("Predict-time final TE encoder changed")
    return True


@contextmanager
def te_context(record, policy):
    """Only process-local training TE is replaced; all module bindings restore on exit."""
    if policy not in ("plain", "neutral", "candidate"):
        raise ValueError("Unknown TE policy")

    def captured(df, col, **kwargs):
        if record.active_role is None:
            raise ValueError("TE outside a recorded fit")
        if policy == "candidate":
            values, audit = E.encode_with_audit(df, col, **kwargs)
        else:
            values = ORIGINAL_TE(df, col, **kwargs)
            audit = (
                df[["race_id", "race_date", "horse_id", kwargs["label_col"]]]
                .reset_index(drop=True)
                .copy()
            )
            audit["row_position"] = np.arange(len(df))
            audit["te"] = values.to_numpy(float)
        if not values.index.equals(df.index):
            raise ValueError("TE returned a changed index")
        audit = audit.reset_index(drop=True)
        audit["horse_id"] = df.horse_id.to_numpy()
        audit["source_index"] = df.index.to_numpy()
        audit["role"] = record.active_role
        path = record.record_output / "te-audit" / record.active_role / f"{col}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(path, audit)
        if col in record.te_records.setdefault(record.active_role, {}):
            raise ValueError("Repeated training-TE call")
        record.te_records[record.active_role][col] = {
            "rows": len(df),
            "input_keys_sha256": frame_hash(df[["race_id", "horse_id", "race_date"]]),
            "encoded_sha256": hashlib.sha256(
                values.to_numpy(float).tobytes()
            ).hexdigest(),
            "source_index_sha256": hashlib.sha256(
                df.index.to_numpy().tobytes()
            ).hexdigest(),
            "path": str(path.relative_to(record.record_output)),
            "sha256": sha(path),
        }
        return values

    with patch.object(R, "S", S):
        if policy == "plain":
            yield
        else:
            with patch.object(
                predictor_module, "oof_target_encode", side_effect=captured
            ):
                yield
    if predictor_module.oof_target_encode is not ORIGINAL_TE:
        raise ValueError("Training TE patch did not restore")


class ResearchPredictor(R.RecordingPredictor):
    def setup(
        self,
        output,
        train,
        identity,
        feature_version,
        rounds,
        batch=True,
        full_checks=False,
    ):
        self.configure_recording(output, train, identity, feature_version, rounds)
        self.te_records = {}
        self.active_role = None
        self.batch = batch
        self.full_checks = full_checks
        self.oof_frames = []
        self.batch_checks = []
        self.outcome_races = {r.context.race_id: r for r in train}

    def _make_base(self):
        base = super()._make_base()
        observed_fit = base.fit

        def fit(contexts):
            role = "outer" if not self.trace else f"inner_{len(self.trace):02}"
            self.active_role = role
            try:
                value = observed_fit(contexts)
                self.trace[-1]["te_audit"] = self.te_records.get(role, {})
                self.trace[-1]["training_te_policy"] = self.record_identity["te_policy"]
                if self.record_identity["te_policy"] != "plain" and set(
                    self.te_records.get(role, {})
                ) != set(E.COLUMNS):
                    raise ValueError("Not every fit encoded both human ID columns")
                if not self.record_identity["smoke"]:
                    check_final_encoders(
                        base,
                        B.fit_folder(
                            self.record_identity["year"], self.record_identity["seed"]
                        )
                        / role,
                    )
                return value
            finally:
                self.active_role = None

        base.fit = fit
        return base

    def _oof_isotonic_rows(self, train_races):
        if not self.batch:
            return super()._oof_isotonic_rows(train_races)
        races = sorted(train_races, key=lambda r: (r.race_date, r.race_id))
        days = sorted({r.race_date for r in races})
        info = {
            "n_oof_races": 0,
            "n_oof_rows": 0,
            "n_dead_heat_races": 0,
            "n_incomplete_races": 0,
            "oof_pred_from": None,
            "oof_pred_through": None,
        }
        if len(days) < self.n_oof * 2:
            return np.empty(0), np.empty(0), info
        frames = []
        for k, (earlier, block) in enumerate(day_block_partition(days, self.n_oof), 1):
            eset, bset = set(earlier), set(block)
            before = [r for r in races if r.race_date in eset]
            contexts = [r for r in races if r.race_date in bset]
            pred = self._make_base()
            pred.fit(before)
            kept, incomplete, dead = B.eligible_targets(
                [self.outcome_races[r.race_id] for r in contexts]
            )
            info["n_incomplete_races"] += incomplete
            info["n_dead_heat_races"] += dead
            rows, counts, meta = B.block_rows(self._shared.frame, self.positions, kept)
            loaded = S.load_saved(self.record_output / f"inner_{k:02}")
            margins, raw = B.batch_raw(loaded, rows, counts)
            checks = len(kept) if self.full_checks else min(3, len(kept))
            cursor = 0
            for er, ids, _ in kept[:checks]:
                expected_ids, expected = pred.raw_win_probs(er.context)
                if expected_ids != ids:
                    raise ValueError("Batch original raw order differs")
                np.testing.assert_array_equal(raw[cursor : cursor + len(ids)], expected)
                cursor += len(ids)
            meta["block"] = k
            meta["train_through"] = str(max(earlier))
            meta["margin"] = margins
            meta["raw"] = raw
            frames.append(meta)
            info["n_oof_races"] += len(kept)
            self.batch_checks.append(
                {
                    "block": k,
                    "races": len(kept),
                    "rows": len(rows),
                    "perrace_raw_bit_checks": checks,
                    "input_frame_sha256": frame_hash(rows),
                    "counts_sha256": hashlib.sha256(
                        np.asarray(counts, dtype=np.int64).tobytes()
                    ).hexdigest(),
                }
            )
        samples = pd.concat(frames, ignore_index=True)
        self.oof_frames = [samples]
        info["n_oof_rows"] = len(samples)
        info["oof_pred_from"] = str(samples.day.min())
        info["oof_pred_through"] = str(samples.day.max())
        return samples.raw.to_numpy(float), samples.y_win.to_numpy(int), info


def load_inputs(year):
    inputs = B.common.load_frozen_inputs()
    folds = {f.valid_year: f for f in R.expanding_folds(inputs.races, 2020)}
    if year not in folds:
        raise ValueError("Unregistered eval year")
    return inputs, list(folds[year].train), list(folds[year].valid)


def predict_all(base, loaded, matrix, template):
    index = pd.MultiIndex.from_frame(matrix.frame[B.KEYS])
    take = index.get_indexer(pd.MultiIndex.from_frame(template[B.KEYS]))
    if (take < 0).any():
        raise ValueError("Outer input field not complete")
    rows = matrix.frame.iloc[take].reset_index(drop=True)
    counts = template.groupby("race_id", sort=False, observed=True).size().tolist()
    memory = replace(loaded, booster=base.win_model_.booster_)
    outputs = {}
    checks = {}
    for regime, data in [("full", rows), ("preweight", B.F.preweight(rows))]:
        margins, raw = B.batch_raw(loaded, data, counts)
        memory_margin, memory_raw = B.batch_raw(memory, data, counts)
        np.testing.assert_array_equal(margins, memory_margin)
        np.testing.assert_array_equal(raw, memory_raw)
        np.testing.assert_array_equal(
            base.calibrator_.transform(raw), loaded.calibrator.transform(raw)
        )
        target = template.copy()
        target["p_raw_softmax"] = raw
        target["p_raw_margin"] = margins
        result = B.assemble_frame(target, loaded.calibrator)
        outputs[regime] = result
        checks[regime] = {
            "rows": len(result),
            "races": len(counts),
            "margin_reload_bit_equal": True,
            "raw_reload_bit_equal": True,
            "calibrator_reload_bit_equal": True,
            "raw_margin_sha256": hashlib.sha256(margins.tobytes()).hexdigest(),
        }
    return outputs, checks


def fit_one(
    year,
    seed,
    output,
    *,
    policy="candidate",
    rounds=900,
    n_oof=8,
    small=False,
    batch=True,
    protocol_sha256=None,
):
    runtime()
    B.verify_old(year, seed)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs, train, valid = load_inputs(year)
    if small:
        train = [r for r in train if r.context.race_date.year <= 2008]
        valid = valid[:24]
    if max(r.context.race_date for r in train) >= min(
        r.context.race_date for r in valid
    ):
        raise ValueError("Outer train is not past")
    recipe = R.original.recipe(smoke=small, seed=seed)
    if dict(recipe.params).get("n_estimators") != rounds:
        raise ValueError("Original rounds differ")
    identity = {
        "year": year,
        "seed": seed,
        "arm": "candidate",
        "smoke": small,
        "te_policy": policy,
        "snapshot_sha256": B.common.SNAPSHOT_SHA256,
    }
    version = read(B.PRIOR / "input-receipt.json")["source_feature_version"]
    pred = ResearchPredictor(
        None,
        recipe,
        shared_data=inputs.matrix,
        n_oof_blocks=n_oof,
        method="isotonic",
        require_sufficient=True,
    )
    pred.setup(output, train, identity, version, rounds, batch=batch, full_checks=small)
    started = time.monotonic()
    with te_context(pred, policy), R.original.common_frozen_outcomes(train):
        pred.fit([r.context for r in train], num_threads=1)
    if len(pred.trace) != n_oof or any(
        t["actual_rounds"] != rounds for t in pred.trace
    ):
        raise ValueError("Observed full/inner fit count differs")
    if not small:
        original_trace = read(B.fit_folder(year, seed) / "fit_trace.json")["fits"]
        for actual, reference in zip(pred.trace, original_trace, strict=True):
            for key in [
                "role",
                "train_ids_sha256",
                "train_from",
                "train_through",
                "prediction_from",
                "prediction_through",
                "actual_rounds",
            ]:
                if actual[key] != reference[key]:
                    raise ValueError(f"Original fit trace differs: {key}")
        original_oof = read(B.fit_folder(year, seed) / "oof_info.json")
        for key in [
            "n_oof_races",
            "n_oof_rows",
            "n_positives",
            "n_dead_heat_races",
            "n_incomplete_races",
            "oof_pred_from",
            "oof_pred_through",
        ]:
            if pred.oof_info_[key] != original_oof[key]:
                raise ValueError(f"Original OOF teacher population differs: {key}")
    base = pred.to_servable()
    S.save_fitted(base, output / "outer", dict(identity, role="outer"), version)
    loaded = S.load_saved(output / "outer")
    template = pd.read_parquet(B.fit_folder(year, seed) / "predictions-natural.parquet")
    if small:
        template = template.loc[
            template.race_id.isin([r.context.race_id for r in valid])
        ].reset_index(drop=True)
    predictions, checks = predict_all(base, loaded, inputs.matrix, template)
    for regime, result in predictions.items():
        path = output / f"predictions-{regime}.parquet"
        write_parquet(path, result)
        pd.testing.assert_frame_equal(result, pd.read_parquet(path), check_exact=True)
    if pred.oof_frames:
        write_parquet(
            output / "oof-samples.parquet",
            pd.concat(pred.oof_frames, ignore_index=True),
        )
    write(
        output / "fit_trace.json",
        {
            "fits": pred.trace,
            "actual_booster_fits": len(pred.trace),
            "batch_checks": pred.batch_checks,
        },
    )
    write(output / "oof_info.json", pred.oof_info_)
    write(output / "roundtrip.json", checks)
    result = {
        "year": year,
        "seed": seed,
        "arm": "candidate",
        "te_policy": policy,
        "smoke": small,
        "actual_booster_fits": len(pred.trace),
        "outer_rounds": rounds,
        "recipe": R.clean(recipe.meta()),
        "protocol_sha256": protocol_sha256,
        "runtime": runtime(),
        "snapshot_sha256": B.common.SNAPSHOT_SHA256,
        "train_through": str(max(r.context.race_date for r in train)),
        "train_race_ids_sha256": stable([r.context.race_id for r in train]),
        "full_ooof_isotonic_original_contract": True,
        "batch_oof": batch,
        "roundtrip": checks,
        "fit_seconds": time.monotonic() - started,
        "hashes": {
            str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()
        },
    }
    write(output / "receipt.json", result)
    return result


def evidence():
    return {
        "source_sha256": {
            str(p.resolve().relative_to(ROOT)): sha(p) for p in source_paths()
        },
        "input_sha256": {
            str(p.resolve().relative_to(ROOT)): sha(p) for p in input_paths()
        },
    }


def smoke(out=OUT):
    out = Path(out).resolve()
    reports = {}
    for policy, batch in [("plain", False), ("neutral", True), ("candidate", True)]:
        reports[policy] = fit_one(
            2026,
            42,
            out / "smoke" / policy,
            policy=policy,
            rounds=5,
            n_oof=2,
            small=True,
            batch=batch,
        )
    for role in ["outer", "inner_01"]:
        plain = out / "smoke/plain" / role
        neutral = out / "smoke/neutral" / role
        if sha(plain / "model.txt") != sha(neutral / "model.txt"):
            raise ValueError("Neutral smoke native model differs from plain")
        a, b = S.load_saved(plain), S.load_saved(neutral)
        if S.clean(a.calibrator.params_dict()) != S.clean(b.calibrator.params_dict()):
            raise ValueError("Neutral smoke isotonic differs")
    for regime in ["full", "preweight"]:
        pd.testing.assert_frame_equal(
            pd.read_parquet(out / f"smoke/plain/predictions-{regime}.parquet"),
            pd.read_parquet(out / f"smoke/neutral/predictions-{regime}.parquet"),
            check_exact=True,
        )
    difference = 0
    for role in ["outer", "inner_01"]:
        for col in E.COLUMNS:
            a = pd.read_parquet(
                out / f"smoke/neutral/te-audit/{role}/{col}.parquet"
            ).te.to_numpy(float)
            b = pd.read_parquet(
                out / f"smoke/candidate/te-audit/{role}/{col}.parquet"
            ).te.to_numpy(float)
            difference += int(np.count_nonzero(a != b))
    if not difference:
        raise ValueError("Candidate TE did not change any training row")
    write(
        out / "smoke-report.json",
        {
            "status": "PASS",
            "new_small_booster_fits": 6,
            "outer_jobs": 3,
            "rounds": 5,
            "plain_neutral_native_and_heads_bit_equal": True,
            "candidate_training_te_changed_cells": difference,
            "fits": reports,
            **evidence(),
        },
    )


def neutral_aa(out=OUT):
    out = Path(out).resolve()
    year, seed = 2026, 42
    runtime()
    B.verify_old(year, seed)
    destination = out / "neutral-aa"
    destination.mkdir(parents=True, exist_ok=False)
    inputs, train, valid = load_inputs(year)
    recipe = R.original.recipe(seed=seed)
    identity = {
        "year": year,
        "seed": seed,
        "arm": "candidate",
        "smoke": False,
        "te_policy": "neutral",
        "snapshot_sha256": B.common.SNAPSHOT_SHA256,
    }
    version = read(B.PRIOR / "input-receipt.json")["source_feature_version"]
    pred = ResearchPredictor(
        None,
        recipe,
        shared_data=inputs.matrix,
        n_oof_blocks=8,
        method="isotonic",
        require_sufficient=True,
    )
    pred.setup(destination, train, identity, version, 900, batch=False)
    with te_context(pred, "neutral"):
        base = pred._make_base()
        base.fit([r.context for r in train])
    if len(pred.trace) != 1:
        raise ValueError("Neutral900 AA must fit exactly one outer")
    S.save_fitted(base, destination / "outer", dict(identity, role="outer"), version)
    reference = B.fit_folder(year, seed) / "outer"
    if sha(destination / "outer/model.txt") != sha(reference / "model.txt"):
        raise ValueError("Neutral900 model bytes differ from original control")
    check_final_encoders(base, reference)
    with (reference / "calibrator.pkl").open("rb") as handle:
        base.calibrator_ = pickle.load(handle)
    loaded = S.load_saved(destination / "outer")
    loaded = replace(loaded, calibrator=base.calibrator_)
    template = pd.read_parquet(B.fit_folder(year, seed) / "predictions-natural.parquet")
    predictions, checks = predict_all(base, loaded, inputs.matrix, template)
    np.testing.assert_array_equal(
        predictions["full"][B.PROBABILITY_COLUMNS], template[B.PROBABILITY_COLUMNS]
    )
    pre = pd.read_parquet(B.member_path(year, seed))
    np.testing.assert_array_equal(
        predictions["preweight"][B.PROBABILITY_COLUMNS], pre[B.PROBABILITY_COLUMNS]
    )
    write(
        destination / "fit_trace.json", {"fits": pred.trace, "actual_booster_fits": 1}
    )
    write(
        out / "neutral-aa-report.json",
        {
            "status": "PASS",
            "new_booster_fits": 1,
            "isotonic_fits": 0,
            "native_model_byte_equal": True,
            "final_encoders_exact": True,
            "all_outer_regime_five_columns_bit_equal": True,
            "roundtrip": checks,
            "artifacts_sha256": {
                str(p.relative_to(ROOT)): sha(p)
                for p in destination.rglob("*")
                if p.is_file()
            },
            **evidence(),
        },
    )


def fit_job(year, seed, out=OUT):
    out = Path(out).resolve()
    verify(out)
    if year not in YEARS or seed not in SEEDS:
        raise ValueError("Unregistered main job")
    fit_one(
        year, seed, folder(year, seed, out), protocol_sha256=sha(out / "protocol.json")
    )
    verify(out)
    print(f"strict_te_job_completed year={year} seed={seed}", flush=True)


def fit_all(out=OUT):
    out = Path(out).resolve()
    verify(out)
    started = time.monotonic()
    jobs = iter((y, s) for y in reversed(YEARS) for s in SEEDS)
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = {}

        def submit(pair):
            y, s = pair
            command = [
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
            active[pool.submit(subprocess.run, command, check=True)] = pair

        for _ in range(2):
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
        str(p.relative_to(out)): sha(p)
        for p in out.glob("fits/year_*/seed_*/candidate/receipt.json")
    }
    if len(receipts) != 21:
        raise ValueError("Expected21 complete candidate outer jobs")
    write(
        out / "fit-complete.json",
        {
            "status": "PASS",
            "outer_jobs": 21,
            "actual_booster_fits": 168,
            "receipts": receipts,
            "elapsed_seconds": time.monotonic() - started,
            "new_isotonic_fits": 21,
            "runtime": runtime(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "neutral-aa", "fit", "_job"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--year", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args.out)
    elif args.command == "neutral-aa":
        neutral_aa(args.out)
    elif args.command == "fit":
        fit_all(args.out)
    else:
        fit_job(args.year, args.seed, args.out)
