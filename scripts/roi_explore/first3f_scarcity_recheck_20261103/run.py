"""Save and replay all forty-two original 136C outer predictors, with observed OOF fits."""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import gc
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
import weakref
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import scipy.interpolate._interpolate as scipy_interpolate
import sklearn
import sklearn._isotonic as sklearn_isotonic_native
import sklearn.isotonic as sklearn_isotonic

ROOT = Path(__file__).resolve().parents[3]
for _package in ("db", "features", "training", "eval", "probability", "serving"):
    sys.path.insert(0, str(ROOT / _package / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import first3f_scarcity_136 as original
from horseracing_eval.dataset import population_masks
from horseracing_eval.splits import expanding_folds
from horseracing_training.calib_split import OofCalibratedPredictor, day_block_partition

_spec = importlib.util.spec_from_file_location("first3f_recheck_serialize", Path(__file__).with_name("serialize.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
_dep_spec = importlib.util.spec_from_file_location("first3f_recheck_dependencies", Path(__file__).with_name("dependencies.py"))
D = importlib.util.module_from_spec(_dep_spec)
_dep_spec.loader.exec_module(D)
OUT = ROOT / "artifacts/first3f-scarcity-recheck-20261103"
SMOKE_ORIGINAL = ROOT / "artifacts/first3f-scarcity-recheck-20261103-smoke"
SMOKE = ROOT / "artifacts/first3f-scarcity-recheck-20261103-smoke-attempt02"
OLD = ROOT / "artifacts/136-first3f-scarcity"
NATIVE = Path(lgb.basic._LIB._name).resolve()
ARMS = ("control", "candidate")
CONFIG = {"experiment": "first3f_scarcity_saved_recheck_v1", "years": list(original.YEARS),
          "seeds": list(original.SEEDS), "arms": list(ARMS), "outer_fits": 42, "nominal_booster_fits": 336,
          "rounds": 900, "features": 125, "oof_blocks": 8, "inner_fits_per_outer": 7,
          "method": "isotonic", "mask_target": original.TARGET_RATE, "mask_seed": original.MASK_SEED,
          "snapshot_sha256": original.common.SNAPSHOT_SHA256, "workers": 2, "threads_each": 1,
          "preflight": {"year": 2026, "seed": 42, "arms": list(ARMS), "legacy_atol": 1e-10},
          "remaining_order": "years descending, seeds 42/43/44, control then candidate",
          "inner_prediction": "same scoped race rows via cached positions, original raw method, finally restore",
          "smoke": {"year": 2026, "seed": 42, "train_through": "2008-12-31", "valid_first": 24,
                    "rounds": 5, "oof_blocks": 2, "observed_outer_fits": 2, "plain_outer_fits": 2,
                    "nominal_booster_fits": 8},
          "can_adopt": False, "eligible_for_verdict": False, "db_registration": False}
sha, write, clean = S.sha, S.write_json, S.clean


def stable(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def folder(year, seed, arm, smoke=False):
    root = SMOKE if smoke else OUT
    return root / "fits" / f"year_{year}" / f"seed_{seed}" / arm


def runtime():
    if os.environ.get("HORSERACING_QUERY_BAGGING_LIB"):
        raise ValueError("This reconstruction uses the original installed native library")
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "lightgbm": lgb.__version__, "native_path": str(NATIVE), "native_sha256": sha(NATIVE),
            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "isotonic_runtime_sha256": {str(Path(module.__file__).resolve().relative_to(ROOT)): sha(module.__file__)
                  for module in (sklearn_isotonic, sklearn_isotonic_native, scipy_interpolate)},
            "threads": 1}


def load_inputs():
    inputs = original.common.load_frozen_inputs()
    masked, mask = original.apply_scarcity(inputs.matrix.frame)
    assert inputs.matrix.frame[["race_id", "horse_id"]].equals(masked[["race_id", "horse_id"]])
    assert inputs.matrix.frame.index.equals(masked.index)
    expected = json.loads((OLD / "full-2026-s42.json").read_text())["mask"]
    if clean(mask) != expected:
        raise ValueError("Original deterministic mask differs from saved 136C mask")
    folds = {f.valid_year: f for f in expanding_folds(inputs.races, 2020)}
    return inputs, replace(inputs.matrix, frame=masked), mask, folds


def source_paths():
    paths = [Path(__file__), Path(__file__).with_name("serialize.py"), Path(__file__).with_name("score.py"),
             ROOT / "scripts/tests/test_first3f_scarcity_recheck_20261103.py",
             ROOT / "scripts/tests/test_first3f_scarcity_recheck_score_20261103.py",
             ROOT / "docs/plan/first3f-scarcity-recheck-20261103.md", Path(original.__file__),
             Path(original.common.__file__), ROOT / "specs/136-eight-model-candidate/research-c-extension-preregistration.json",
             ROOT / "artifacts/129-candidate-mixture-serving/members/joint-42/metadata.json",
             original.common.SNAPSHOT, original.common.SNAPSHOT.with_suffix(".json"),
             original.common.SOURCE / "run-freeze.json", NATIVE]
    paths.extend(Path(m.__file__).resolve() for m in (sklearn_isotonic, sklearn_isotonic_native, scipy_interpolate))
    paths.extend(D.local_closure({"first3f_scarcity_136": Path(original.__file__),
        "recheck_run": Path(__file__), "recheck_serialize": Path(__file__).with_name("serialize.py"),
        "recheck_score": Path(__file__).with_name("score.py")}))
    paths.append(Path(__file__).with_name("dependencies.py"))
    paths.extend(sorted(OLD.glob("full-*.json")))
    paths.extend(sorted((OUT / "inputs").glob("*")))
    paths.extend([OUT / "input-receipt.json", SMOKE / "report.json"])
    paths.extend([SMOKE_ORIGINAL / "report.json", SMOKE_ORIGINAL / "preserved-source-manifest.json"])
    paths.extend((SMOKE_ORIGINAL / "preserved-source").glob("*"))
    return sorted(set(paths))


def projected_inner_raw(base, positions, all_checks, order_hash):
    """No bound method/base capture: the wrapper owns only a weak reference to its instance."""
    reference = weakref.ref(base)
    implementation = base.raw_win_probs.__func__
    stats = {"n_calls": 0, "n_full_bit_checks": 0, "checked_race_ids": [], "maximum_difference": 0.,
             "source_key_order_sha256": order_hash, "projected_seconds": 0., "full_check_seconds": 0.}

    def raw(context):
        current = reference()
        if current is None:
            raise RuntimeError("Inner predictor has already been released")
        original_data = current._data
        rows = original_data.frame.iloc[positions[context.race_id]]
        started = [h.horse_id for h in context.started_horses]
        if rows.horse_id.duplicated().any() or set(rows.horse_id) != set(started):
            raise ValueError("Inner projection changed the complete started field")
        begin = time.monotonic()
        try:
            current._data = replace(original_data, frame=rows)
            result = implementation(current, context)
        finally:
            current._data = original_data
        stats["projected_seconds"] += time.monotonic() - begin
        if all_checks or stats["n_full_bit_checks"] < 3:
            begin = time.monotonic()
            full = implementation(current, context)
            stats["full_check_seconds"] += time.monotonic() - begin
            if full[0] != result[0]:
                raise ValueError("Inner raw horse order differs")
            np.testing.assert_array_equal(full[1], result[1])
            stats["n_full_bit_checks"] += 1
            stats["checked_race_ids"].append(context.race_id)
        stats["n_calls"] += 1
        return result

    return raw, stats


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "inputs").mkdir()
    inputs, masked, mask, folds = load_inputs()
    scope = original.recipe().drop_features
    features = [c for c in inputs.matrix.feature_cols if c not in scope]
    if len(features) != 125:
        raise ValueError("Original feature scope is no longer 125")
    details = {}
    for year, fold in folds.items():
        ids = [r.context.race_id for r in fold.valid]
        details[str(year)] = {"train_ids": [r.context.race_id for r in fold.train], "valid_ids": ids,
            "train_from": str(min(r.context.race_date for r in fold.train)),
            "train_through": str(max(r.context.race_date for r in fold.train)),
            "valid_from": str(min(r.context.race_date for r in fold.valid)),
            "valid_through": str(max(r.context.race_date for r in fold.valid))}
        for regime, matrix in (("scarce", masked), ("natural", inputs.matrix)):
            frame = matrix.frame.loc[matrix.frame.race_id.isin(ids), ["race_id", "horse_id", "race_date"] + features].copy()
            path = OUT / "inputs" / f"{year}-{regime}.parquet"
            frame.to_parquet(path, index=False)
            pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_parquet(path))
    write(OUT / "inputs/folds.json", details)
    write(OUT / "inputs/mask.json", mask)
    write(OUT / "input-receipt.json", {"snapshot": inputs.provenance, "features": features,
          "source_feature_version": json.loads((ROOT / "artifacts/129-candidate-mixture-serving/members/joint-42/metadata.json").read_text())["feature_version"],
          "matrix_rows": len(inputs.matrix.frame), "races": len(inputs.races), "runtime": runtime(),
          "inputs_sha256": {p.name: sha(p) for p in (OUT / "inputs").iterdir()}})
    print("Inputs prepared; zero full outer fits", flush=True)


class RecordingPredictor(OofCalibratedPredictor):
    """Observe each original fit; do not change its arguments, return, or fitted values."""
    def configure_recording(self, output, train, identity, feature_version, rounds):
        self.record_output, self.record_identity = Path(output), identity
        self.record_feature_version, self.record_rounds = feature_version, rounds
        frame = self._shared.frame
        self.positions = frame.groupby("race_id", sort=False).indices
        self.order_hash = hashlib.sha256(pd.util.hash_pandas_object(frame[["race_id", "horse_id"]], index=True).to_numpy().tobytes()).hexdigest()
        days = sorted({r.context.race_date for r in train})
        contexts = [r.context for r in train]
        self.expected = [(contexts, None)]
        for earlier, block in day_block_partition(days, self.n_oof):
            ids = set(earlier)
            self.expected.append(([r for r in contexts if r.race_date in ids], block))
        self.trace = []

    def _make_base(self):
        base = super()._make_base()
        if not base._data.frame[["race_id", "horse_id"]].equals(self._shared.frame[["race_id", "horse_id"]]):
            raise ValueError("Scoped data changed row identity/order")
        projection = None
        if self.trace:
            base.raw_win_probs, projection = projected_inner_raw(base, self.positions,
                self.record_identity["smoke"], self.order_hash)
        original_fit = base.fit

        def fit_and_record(contexts):
            index = len(self.trace)
            expected, block = self.expected[index]
            if [r.race_id for r in contexts] != [r.race_id for r in expected]:
                # OOF source sorts contexts by day/race before constructing its blocks.
                if [r.race_id for r in contexts] != [r.race_id for r in sorted(expected, key=lambda r: (r.race_date, r.race_id))]:
                    raise ValueError("Actual full/inner training context differs from expected partition")
            started = time.monotonic()
            result = original_fit(contexts)
            role = "outer" if index == 0 else f"inner_{index:02}"
            booster = base.win_model_.booster_
            if booster is None or booster.current_iteration() != self.record_rounds or len(base.feature_cols_) != 125:
                raise ValueError("Actual model rounds/scope/degeneracy differs")
            train_from, train_through = min(r.race_date for r in contexts), max(r.race_date for r in contexts)
            if block and train_through >= min(block):
                raise ValueError("OOF training includes its prediction day")
            entry = {"role": role, "train_race_ids": [r.race_id for r in contexts],
                     "train_ids_sha256": stable([r.race_id for r in contexts]), "train_from": str(train_from),
                     "train_through": str(train_through), "prediction_from": str(min(block)) if block else None,
                     "prediction_through": str(max(block)) if block else None,
                     "fit_info": clean(base.fit_info_), "actual_rounds": int(booster.current_iteration()),
                     "actual_trees": int(booster.num_trees()), "fit_seconds": time.monotonic() - started,
                     "artifact_dir": role, "prediction_projection": projection}
            if index:
                S.save_fitted(base, self.record_output / role,
                              dict(self.record_identity, role=role), self.record_feature_version)
            self.trace.append(entry)
            print(f"fit_completed year={self.record_identity['year']} seed={self.record_identity['seed']} "
                  f"arm={self.record_identity['arm']} role={role} rows={base.fit_info_['n_train_rows']} "
                  f"rounds={entry['actual_rounds']} seconds={entry['fit_seconds']:.1f}", flush=True)
            # Restore the class descriptor; assigning original_fit back would retain a self-cycle.
            delattr(base, "fit")
            return result

        base.fit = fit_and_record
        return base


def prediction_frame(predictor, loaded, matrix, valid, original_full_checks=3):
    original_shared, original_data = predictor._shared, predictor._base._data
    scoped = predictor._base._scope_columns(matrix)
    if scoped.feature_cols != original_data.feature_cols or len(scoped.feature_cols) != 125:
        raise ValueError("Regime scope changed")
    ids = {r.context.race_id for r in valid}
    groups = {rid: group.copy() for rid, group in scoped.frame.loc[scoped.frame.race_id.isin(ids)].groupby("race_id", sort=False)}
    records, checked = [], []
    try:
        predictor._shared = matrix
        for i, er in enumerate(valid):
            ctx = er.context
            rows = groups[ctx.race_id]
            started = [h.horse_id for h in ctx.started_horses]
            predictor._base._data = replace(scoped, frame=rows)
            before = S.prediction_array(started, predictor.predict_race(ctx))
            raw_ids, raw = predictor._base.raw_win_probs(ctx)
            assert raw_ids == started
            unscaled = np.asarray(predictor.calibrator_.transform(raw), dtype=float)
            after_raw, after_unscaled, after = S.predict_loaded(loaded, ctx, rows)
            np.testing.assert_array_equal(raw, after_raw)
            np.testing.assert_array_equal(unscaled, after_unscaled)
            np.testing.assert_array_equal(before, after)
            if i < original_full_checks:
                predictor._base._data = scoped
                full = S.prediction_array(started, predictor.predict_race(ctx))
                np.testing.assert_array_equal(before, full)
                checked.append(ctx.race_id)
            pop = population_masks(er)
            by_horse = rows.set_index("horse_id")
            reason = "eligible" if pop.eligible else "incomplete_results" if not pop.complete_results else "nonunique_winner"
            for j, horse in enumerate(started):
                records.append({"race_id": ctx.race_id, "race_date": str(ctx.race_date), "horse_id": horse,
                    "horse_number": int(by_horse.loc[horse, "horse_number"]), "eligible": bool(pop.eligible),
                    "complete_results": bool(pop.complete_results), "y_win": int(pop.started_win[horse]),
                    "y_top2": int(pop.started_top2[horse]), "y_top3": int(pop.started_top3[horse]),
                    "p_win": before[j, 0], "p_top2": before[j, 1], "p_top3": before[j, 2],
                    "p_raw_softmax": raw[j], "p_isotonic_unscaled": unscaled[j],
                    "winner_horse_id": pop.winner_horse_id, "exclusion_reason": reason})
    finally:
        predictor._shared, predictor._base._data = original_shared, original_data
    return pd.DataFrame(records), {"status": "pass", "all_valid_three_head_bit_equal": True,
          "n_races": len(valid), "n_rows": len(records), "maximum_difference": 0.,
          "original_full_matrix_projection_checks": checked}


def check_outer(predictor, features, rounds, n_oof):
    info, oof = predictor._base.fit_info_, predictor.oof_info_
    if (info["feature_cols"] != features or len(features) != 125 or info["objective"] != "pl_topk"
            or info["postprocess"] != "group_softmax" or info["race_class_representation"] != "raw"
            or not oof["sufficient"] or oof.get("calibrator_degenerate")
            or predictor.calibrator_ is None or predictor.calibrator_.identity
            or predictor.calibrator_.method != "isotonic" or predictor.n_oof != n_oof
            or predictor._base.win_model_.booster_.current_iteration() != rounds
            or set(predictor._base.encoders_) != {"jockey_id", "trainer_id"}
            or any(encoder.col != col or encoder.smoothing != 10.
                   for col, encoder in predictor._base.encoders_.items())):
        raise ValueError("Actual scope/recipe/OOF/encoder/rounds differs")


def legacy_means(year, seed, arm, predictions):
    doc = json.loads((OLD / f"full-{year}-s{seed}.json").read_text())
    compared = {}
    for regime, frame in predictions.items():
        selected = frame.loc[frame.eligible & frame.y_win.eq(1)]
        actual = float(-np.log(selected.p_win.to_numpy()).mean())
        expected = doc["regimes"][regime][f"{arm}_winner_nll"]
        compared[regime] = {"actual_winner_nll": actual, "old_winner_nll": expected,
                            "absolute_difference": abs(actual - expected), "n_eligible": len(selected)}
    return {"status": "pass" if all(d["absolute_difference"] <= 1e-10 for d in compared.values()) else "mismatch",
            "tolerance": 1e-10, "regimes": compared}


def check_completed(path):
    receipt = path / "receipt.json"
    if not receipt.exists():
        if path.exists():
            raise ValueError(f"Partial output exists; preserve and diagnose before retry: {path}")
        return False
    d = json.loads(receipt.read_text())
    if d.get("protocol_sha256") != sha(OUT / "protocol.json"):
        raise ValueError("Completed fit belongs to another protocol")
    for name, digest in d["hashes"].items():
        if sha(path / name) != digest:
            raise ValueError("Completed artifact changed")
    return True


def fit_one(year, seed, arm, smoke=False):
    if year not in original.YEARS or seed not in original.SEEDS or arm not in ARMS:
        raise ValueError("Unregistered fit identity")
    if not smoke:
        verify()
    destination = folder(year, seed, arm, smoke)
    if not smoke and check_completed(destination):
        return
    destination.mkdir(parents=True, exist_ok=False)
    inputs, masked, _, folds = load_inputs()
    train, valid = list(folds[year].train), list(folds[year].valid)
    if smoke:
        train = [r for r in train if r.context.race_date.year <= 2008]
        valid = valid[:24]
    if max(r.context.race_date for r in train) >= min(r.context.race_date for r in valid):
        raise ValueError("Outer fit is not strictly past")
    rounds, n_oof = (5, 2) if smoke else (900, 8)
    input_receipt = json.loads((OUT / "input-receipt.json").read_text())
    features = input_receipt["features"]
    protocol_sha = None if smoke else sha(OUT / "protocol.json")
    identity = {"year": year, "seed": seed, "arm": arm, "smoke": smoke,
                "protocol_sha256": protocol_sha, "runtime": runtime(), "snapshot_sha256": original.common.SNAPSHOT_SHA256}
    fit_matrix = inputs.matrix if arm == "control" else masked
    predictor = RecordingPredictor(None, original.recipe(smoke, seed), shared_data=fit_matrix,
                                  n_oof_blocks=n_oof, method="isotonic", require_sufficient=not smoke)
    predictor.configure_recording(destination, train, identity, input_receipt["source_feature_version"], rounds)
    started = time.monotonic()
    with original.common_frozen_outcomes(train):
        predictor.fit([r.context for r in train], num_threads=1)
    fit_seconds = time.monotonic() - started
    check_outer(predictor, features, rounds, n_oof)
    if len(predictor.trace) != n_oof:
        raise ValueError("Observed full/inner fit count differs")
    if sum(t["prediction_projection"]["n_calls"] for t in predictor.trace[1:]) != predictor.oof_info_["n_oof_races"]:
        raise ValueError("Inner projected prediction count differs from OOF samples")
    base = predictor.to_servable()
    S.save_fitted(base, destination / "outer", dict(identity, role="outer"), input_receipt["source_feature_version"])
    loaded = S.load_saved(destination / "outer")
    predictions, parity = {}, {}
    for regime, matrix in (("scarce", masked), ("natural", inputs.matrix)):
        predictions[regime], parity[regime] = prediction_frame(predictor, loaded, matrix, valid,
                                                             original_full_checks=len(valid) if smoke else 3)
        predictions[regime].to_parquet(destination / f"predictions-{regime}.parquet", index=False)
    if smoke:
        plain = OofCalibratedPredictor(None, original.recipe(True, seed), shared_data=fit_matrix,
                                      n_oof_blocks=2, method="isotonic", require_sufficient=False)
        with original.common_frozen_outcomes(train):
            plain.fit([r.context for r in train], num_threads=1)
        for regime, matrix in (("scarce", masked), ("natural", inputs.matrix)):
            plain_frame, _ = prediction_frame(plain, loaded, matrix, valid, original_full_checks=len(valid))
            pd.testing.assert_frame_equal(predictions[regime], plain_frame)
        del plain
        comparison = {"status": "smoke_not_legacy_full", "unobserved_wrapper_three_head_bit_equal": True}
    else:
        comparison = legacy_means(year, seed, arm, predictions)
    write(destination / "fit_trace.json", {"fits": predictor.trace, "actual_booster_fits": len(predictor.trace)})
    write(destination / "oof_info.json", predictor.oof_info_)
    write(destination / "legacy-comparison.json", comparison)
    write(destination / "roundtrip.json", parity)
    if not smoke and comparison["status"] != "pass":
        raise ValueError("Legacy NLL mean mismatch; preserve artifacts and diagnose")
    receipt = {**identity, "actual_booster_fits": len(predictor.trace), "outer_rounds": rounds,
               "fit_trace_sha256": sha(destination / "fit_trace.json"), "fit_seconds": fit_seconds,
               "elapsed_seconds": time.monotonic() - started,
               "train_from": str(min(r.context.race_date for r in train)),
               "train_through": str(max(r.context.race_date for r in train)),
               "valid_from": str(min(r.context.race_date for r in valid)),
               "valid_through": str(max(r.context.race_date for r in valid)),
               "n_valid_races": len(valid), "full_started_3head_roundtrip": parity,
               "legacy_comparison": comparison, "recipe": clean(original.recipe(smoke, seed).meta()),
               "hashes": {str(p.relative_to(destination)): sha(p) for p in destination.rglob("*") if p.is_file()}}
    if not smoke:
        verify()
    write(destination / "receipt.json", receipt)
    print(f"completed year={year} seed={seed} arm={arm} smoke={smoke} fit_seconds={fit_seconds:.1f} actual_boosters={len(predictor.trace)}", flush=True)
    del loaded, predictor, base, masked, inputs, fit_matrix
    gc.collect()


def smoke():
    SMOKE.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        fit_one(2026, 42, arm, smoke=True)
    write(SMOKE / "report.json", {"status": "pass", "observed_outer_fits": 2, "plain_outer_fits": 2,
          "nominal_booster_fits": 8, "unobserved_wrapper_bit_parity": True,
          "scope_projection_bit_parity": True, "all_valid_loaded_three_head_bit_parity": True,
          "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                              [Path(__file__), Path(__file__).with_name("serialize.py")]}})


def freeze():
    report = json.loads((SMOKE / "report.json").read_text())
    assert report["status"] == "pass"
    for path, digest in report["source_sha256"].items():
        assert sha(ROOT / path) == digest
    write(OUT / "protocol.json", {"config": CONFIG, "runtime": runtime(),
          "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    print("Full 42-outer source/input/recipe/runtime freeze completed", flush=True)


def verify():
    doc = json.loads((OUT / "protocol.json").read_text())
    if sha(OUT / "protocol.json") != json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]:
        raise ValueError("Protocol changed")
    if doc["config"] != clean(CONFIG) or doc["runtime"] != runtime():
        raise ValueError("Recipe/runtime changed")
    for path, digest in doc["input_and_source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Frozen dependency changed: {path}")
    return doc


def pair_legacy_check(year, seed):
    old = json.loads((OLD / f"full-{year}-s{seed}.json").read_text())
    results = {}
    for regime in ("scarce", "natural"):
        values = []
        for arm in ARMS:
            path = folder(year, seed, arm)
            assert check_completed(path)
            d = pd.read_parquet(path / f"predictions-{regime}.parquet")
            selected = d.loc[d.eligible & d.y_win.eq(1), ["race_id", "race_date", "p_win"]].copy()
            selected["loss"] = -np.log(selected.p_win.to_numpy())
            values.append(selected.sort_values("race_id").reset_index(drop=True))
        assert values[0][["race_id", "race_date"]].equals(values[1][["race_id", "race_date"]])
        expected = pd.DataFrame(old["regimes"][regime]["per_race"]).sort_values("race_id").reset_index(drop=True)
        assert values[0].race_id.equals(expected.race_id) and values[0].race_date.equals(expected.race_day)
        difference = values[1].loss.to_numpy() - values[0].loss.to_numpy()
        delta = np.abs(difference - expected["diff"].to_numpy())
        results[regime] = {"n_races": len(delta), "maximum_per_race_difference": float(delta.max()),
                           "mean_difference": float(difference.mean()), "old_mean_difference": old["regimes"][regime]["winner_nll_diff"]}
        if delta.max() > 1e-10 or abs(difference.mean() - old["regimes"][regime]["winner_nll_diff"]) > 1e-10:
            write(OUT / f"legacy-mismatch-{year}-s{seed}.json", results)
            raise ValueError("Legacy per-race NLL difference mismatch; stop and diagnose")
    return results


def run_jobs(jobs):
    """Fresh single-thread subprocess per outer; submit at most two, stop scheduling on failure."""
    iterator = iter(jobs)
    logdir = Path("/tmp/horseracing-first3f-scarcity-recheck-20261103")
    logdir.mkdir(exist_ok=True)

    def launch(job):
        year, seed, arm = job
        if check_completed(folder(year, seed, arm)):
            return job
        log = logdir / f"{year}-s{seed}-{arm}.log"
        with log.open("x") as stream:
            subprocess.run([sys.executable, str(Path(__file__)), "worker", "--year", str(year),
                            "--seed", str(seed), "--arm", arm], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return job

    with ThreadPoolExecutor(max_workers=2) as pool:
        active = {}
        for _ in range(2):
            job = next(iterator, None)
            if job:
                active[pool.submit(launch, job)] = job
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            # Diagnose every completion before any new job is scheduled.
            for future in done:
                future.result()
            for future in done:
                job = active.pop(future)
                print(f"completed_outer {job}", flush=True)
                follow = next(iterator, None)
                if follow:
                    active[pool.submit(launch, follow)] = follow


def run_all():
    verify()
    started = time.monotonic()
    run_jobs([(2026, 42, arm) for arm in ARMS])
    comparison = pair_legacy_check(2026, 42)
    marker = OUT / "full-preflight.json"
    if not marker.exists():
        write(marker, {"status": "pass", "fits_are_part_of_42": True, "year": 2026, "seed": 42,
                       "legacy": comparison})
    print("Full preflight 2026 seed42 both arms PASS; starting remaining forty outer fits", flush=True)
    jobs = [(year, seed, arm) for year in reversed(original.YEARS) for seed in original.SEEDS for arm in ARMS
            if (year, seed) != (2026, 42)]
    run_jobs(jobs)
    comparisons = {f"{year}-s{seed}": pair_legacy_check(year, seed) for year in original.YEARS for seed in original.SEEDS}
    verify()
    receipts = [json.loads((folder(y, s, a) / "receipt.json").read_text())
                for y in original.YEARS for s in original.SEEDS for a in ARMS]
    write(OUT / "fit-complete.json", {"outer_fits": len(receipts),
          "actual_booster_fits": sum(r["actual_booster_fits"] for r in receipts),
          "elapsed_seconds": time.monotonic() - started, "legacy_comparisons": comparisons,
          "receipt_sha256": {str((folder(y, s, a) / "receipt.json").relative_to(OUT)): sha(folder(y, s, a) / "receipt.json")
                            for y in original.YEARS for s in original.SEEDS for a in ARMS}})
    print("All42 outer fits, 336 actual booster fits, legacy comparisons PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "freeze", "verify", "run", "worker"])
    parser.add_argument("--year", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.command == "worker":
        fit_one(args.year, args.seed, args.arm)
    else:
        {"prepare": prepare, "smoke": smoke, "freeze": freeze, "verify": verify, "run": run_all}[args.command]()
