"""One frozen exploratory pass. No formal verdict, adoption or goal completion.

CLI: training/.venv/bin/python -B run.py --protocol frozen.json --out NEW_DIR
Protocol has exactly recipe/files_sha256/runtime/lineage_evidence_paths/
formal_evidence_paths/bootstrap/limits. Every path is ROOT-relative except the
runtime's absolute executable and runtime file keys. No source discovers a DB.
Execution is authorized separately from source authoring and synthetic checks.
"""
# ruff: noqa: E402 -- one-thread limits must precede numerical imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


data = module("highhit_exploratory_data", HERE / "data.py")
evaluation = module("highhit_exploratory_evaluation", HERE / "evaluation.py")
old = module("highhit_exploratory_legacy_pure", ROOT / "scripts/roi_explore/highhit_place_return_20261107/run.py")
subset = old.subset
require = data.require
RECIPE = "highhit_place_return_exploratory_v1"
BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": .05 / 108, "family": 108}
LIMITS = {"study_workers": 1, "maximum_global_heavy_workers": 2, "threads_per_worker": 1,
          "new_real_fits": 6, "new_booster_fits": 0, "new_mixture_fits": 0, "new_lambda_fits": 0}
PLAN = "docs/plan/highhit-place-return-exploratory-pass-20261108.md"
FORMAL_PLAN = "docs/plan/highhit-place-return-temporal-extension-20261108.md"
REVIEW = "artifacts/highhit-place-return-exploratory-20261108/design-independent-review.json"
INVENTORY = "artifacts/highhit-next-roi-readiness-20261108/inventory.json"
OLD_PROTOCOL = "artifacts/highhit-place-subset-20261107/protocol.json"
OLD_BINDINGS = "artifacts/highhit-place-return-20261107/input-bindings.json"
OLD_MANIFEST = "artifacts/highhit-place-return-20261107/score/files-sha256.json"
SUBSET_MANIFEST = "artifacts/highhit-place-subset-20261107/score/files-sha256.json"
OLD_AUDIT = "artifacts/highhit-place-subset-independent-20261107/audit.json"
FORMAL_AUDIT = "artifacts/highhit-pdf-qualified-labels-independent-20261108/public/audit-retry01.json"
FORMAL_PROTOCOL = "artifacts/highhit-pdf-qualified-labels-independent-20261108/protocol-retry01.json"
FORMAL_PRODUCER_PROTOCOL = "artifacts/highhit-pdf-qualified-labels-20261108/protocol-pipeline-retry01.json"
FROZEN_EVIDENCE = {
    data.SOURCE_CATEGORY_INVENTORY: data.SOURCE_CATEGORY_SHA,
    INVENTORY: "be483e8dd5c92c75157a42372805e24c508eefcd3acc3ce452b0135c43907d34",
    REVIEW: "a90d9c6f2ace6f83d303b1d1360f994fb61814812d7999eea5516d22942b9bb0",
    FORMAL_AUDIT: "b189d70aaf1796c6490dfecde61e2dc6b020dd090fc8fee2370013145caea7f1",
    FORMAL_PROTOCOL: "8df7e6a76301d52d2931cf7acaaf3c7de2d369fbf3fe93c885f7bb02ce6381be",
    data.FORMAL: "36a53527e4fd08a4fd69b618366ec9d432a87c472d8fd233c30236f9e8683221",
}
LINEAGE = [INVENTORY, OLD_PROTOCOL, OLD_BINDINGS, OLD_MANIFEST, SUBSET_MANIFEST, OLD_AUDIT,
           data.SOURCE_CATEGORY_INVENTORY]
FORMAL_EVIDENCE = [FORMAL_AUDIT, FORMAL_PROTOCOL, FORMAL_PRODUCER_PROTOCOL]


def load_json(relative):
    return json.loads((ROOT / relative).read_text())


def root_path(relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Binding must be ROOT-relative")
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT), "Binding leaves ROOT")
    return resolved


def require_bound(mapping, path, expected=None):
    require(path in mapping and (expected is None or mapping[path] == expected), "Missing frozen evidence binding")


def verify_source_category(mapping):
    require_bound(mapping, data.SOURCE_CATEGORY_INVENTORY, data.SOURCE_CATEGORY_SHA)
    inventory = load_json(data.SOURCE_CATEGORY_INVENTORY)
    scope = inventory["fixed_target_scope"]
    expected = {"2025": 797, "2026": 2198}
    require(inventory["status"] == "SOURCE_CATEGORY_METADATA_INVENTORY_NOT_FORMAL_SETTLEMENT_AUTHENTICATION" and
            scope["races"] == 2995 and scope["matched_races"] == 2995 and scope["missing_races"] == 0 and
            set(scope["year_counts"]) == set(expected) and all(scope["year_counts"][year]["target_races"] == count and
                scope["year_counts"][year]["matched_races"] == count for year, count in expected.items()),
            "Legacy source classification target scope differs")
    classes = inventory["source_category_counts"]
    coverage = inventory["source_coverage_row_counts"]
    require(set(classes) == {"netkeiba"} and classes["netkeiba"]["unique_races"] == 2995 and
            classes["netkeiba"]["races_by_year"] == expected and
            len(coverage) == 1 and coverage[0]["source_class"] == "netkeiba" and
            coverage[0]["coverage_class"] == "partial" and coverage[0]["rows"] == scope["rows"] and
            classes["netkeiba"]["rows"] == scope["rows"] and scope["rows"] > 0 and
            inventory["mixed_source_races"] == 0 and inventory["input_SHA_before_after_projection_equal"] is True,
            "Legacy netkeiba/partial classification differs")
    return data.teacher_provenance(data.WEAK)


def verify_runtime(runtime, source_files):
    require(set(runtime) == {"python_executable", "files_sha256", "native_files_sha256"}, "Runtime schema differs")
    require(Path(sys.executable).resolve() == Path(runtime["python_executable"]).resolve(), "Runtime executable differs")
    require(runtime["files_sha256"] and runtime["native_files_sha256"], "Runtime file/native closure missing")
    for mapping in (runtime["files_sha256"], runtime["native_files_sha256"]):
        for filename, expected in mapping.items():
            require(Path(filename).is_absolute() and data.sha(filename) == expected, "Runtime closure SHA differs")
    bound = set(runtime["files_sha256"]) | set(runtime["native_files_sha256"])
    require(str(Path(sys.executable).resolve()) in {str(Path(x).resolve()) for x in bound}, "Executable absent from closure")
    for imported in list(sys.modules.values()):
        filename = getattr(imported, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix == ".pyc":
            source = Path(importlib.util.source_from_cache(str(path)))
            if source.exists():
                path = source.resolve()
        if path.is_file():
            is_bound_source = path.is_relative_to(ROOT) and str(path.relative_to(ROOT)) in source_files
            require(str(path) in bound or is_bound_source, "Loaded runtime origin not declared")
    if sys.platform == "darwin":
        library = ctypes.CDLL(None)
        library._dyld_image_count.restype = ctypes.c_uint32
        library._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        library._dyld_get_image_name.restype = ctypes.c_char_p
        for index in range(library._dyld_image_count()):
            raw = library._dyld_get_image_name(index)
            if not raw:
                continue
            image = Path(os.fsdecode(raw)).resolve()
            if str(image).startswith(("/System/Library/", "/usr/lib/")):
                continue
            require(str(image) in bound, "Loaded non-system native image not declared")
    # This manifest is collected from the actual scientific runtime, not inherited
    # PDF-only591 or original booster bytes. Native hashes are never substituted.


def verify_protocol(protocol):
    require(set(protocol) == {"recipe", "files_sha256", "runtime", "lineage_evidence_paths",
        "formal_evidence_paths", "bootstrap", "limits"}, "Protocol keys differ")
    require(protocol["recipe"] == RECIPE and protocol["bootstrap"] == BOOTSTRAP and
            protocol["limits"] == LIMITS and protocol["lineage_evidence_paths"] == LINEAGE and
            protocol["formal_evidence_paths"] == FORMAL_EVIDENCE, "Fixed recipe differs")
    mapping = protocol["files_sha256"]
    for name, expected in mapping.items():
        require(data.sha(root_path(name)) == expected, "Frozen source/input SHA differs")
    own_files = [str(path.relative_to(ROOT)) for path in HERE.glob("*.py")]
    for path in own_files + [PLAN, FORMAL_PLAN, REVIEW, data.PREPARED, data.SAVED, data.FORMAL,
                            *data.LEGACY.values(), *LINEAGE, *FORMAL_EVIDENCE]:
        require_bound(mapping, path)
    for path, expected in FROZEN_EVIDENCE.items():
        require_bound(mapping, path, expected)
    verify_source_category(mapping)
    review = load_json(REVIEW)
    require(review["status"] == "PASS_EXPLORATORY_DESIGN_ONLY_NO_EXECUTION_AUTHORIZATION", "Design review missing")
    inventory = load_json(INVENTORY)
    for path, expected in inventory["source_and_file_bindings_sha256"].items():
        require_bound(mapping, path, expected)
    cache = inventory["year2024_cache_receipt_metadata_and_current_SHA_verified"]
    require(len(cache) == 6 and len({x["member"] for x in cache}) == 6 and
            all(x["year"] == 2024 and x["sufficient"] is True and x["oof_pred_through"] < "2024-01-01" for x in cache),
            "Six 2024 cache cutoff evidence differs")
    for record in cache:
        receipt_path = f"artifacts/130-mixture-preweight-walkforward/receipts/{record['member']}-2024.json"
        receipt = load_json(receipt_path)
        require_bound(mapping, receipt_path, record["receipt_sha256"])
        require(receipt["year"] == 2024 and receipt["member"] == record["member"] and
                receipt["cache_sha256"] == record["cache_sha256"] and not receipt["smoke"], "Cache receipt differs")
    cutoffs = inventory["prior_year_topk_cutoff_metadata_only"]
    require({x["year"] for x in cutoffs} == {2021, 2022, 2023, 2024} and
            all(x["fit_through"] < f"{x['year']}-01-01" and not x["fallback"] for x in cutoffs), "Prior lambda cutoff differs")
    for document in [load_json(OLD_PROTOCOL), load_json(FORMAL_PROTOCOL), load_json(FORMAL_PRODUCER_PROTOCOL)]:
        for path, expected in document["inputs_and_source_sha256"].items():
            require_bound(mapping, path, expected)
    for path, record in load_json(OLD_BINDINGS)["bindings"].items():
        require_bound(mapping, path, record["sha256"])
    old_audit = load_json(OLD_AUDIT)
    require(old_audit["status"] == "PASS" and old_audit["pre_post_bindings_equal"] is True,
            "Inherited phase5 independent audit missing")
    for manifest_path, directory in [(SUBSET_MANIFEST, Path(data.SAVED).parent), (OLD_MANIFEST, Path(data.LEGACY[2025]).parent)]:
        manifest = load_json(manifest_path)
        needed = [data.PREPARED, data.SAVED] if manifest_path == SUBSET_MANIFEST else list(data.LEGACY.values())
        if manifest_path == SUBSET_MANIFEST:
            needed += [f"{directory}/models/year_{year}/{arm}.json" for year in (2025, 2026) for arm in subset.MODELS]
        for path in needed:
            require_bound(mapping, path, manifest[str(Path(path).relative_to(directory))])
    audit = load_json(FORMAL_AUDIT)
    require(audit["status"] == "PASS_INDEPENDENT_QUALIFIED_SETTLEMENT_LABEL_RECOMPUTATION" and
            audit["all_columns_exact"] is True and audit["parquet_sha256"] == mapping[data.FORMAL] and
            audit["protocol_sha256"] == mapping[FORMAL_PROTOCOL], "Formal independent evidence differs")
    verify_runtime(protocol["runtime"], mapping)


def validate_model_frame(frame, years, apply_year, training):
    require(set(frame.columns) == set(data.MODEL), "Mean frame contains teachers/payout/availability")
    data.validate_field(frame, years)
    require(np.isfinite(frame[["a", "b", "c"]].to_numpy(float)).all(), "Nonfinite mean features")
    if training:
        require(max(years) < apply_year and frame.race_date.max() < f"{apply_year}-01-01", "Future mean training/statistic")
    else:
        require(set(years) == {apply_year} and
                frame.race_date.max() <= ("2026-08-23" if apply_year == 2026 else f"{apply_year}-12-31"), "Mean application scope differs")


def statistics(train, years, apply_year):
    validate_model_frame(train, years, apply_year, True)
    values = train[["a", "b", "c"]].to_numpy(float)
    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=0)
    zero = sd == 0
    sd[zero] = 1
    return {"feature_order": ["a", "b", "c"], "mean": mean.tolist(), "std": sd.tolist(),
            "zero_std": zero.tolist(), "ddof": 0, "train_years": sorted(years), "apply_year": apply_year,
            "train_identity_sha256": subset.frame_digest(train, data.IDENTITY)}


def fit_mean(train, target, arm, stats, years, apply_year, teacher_bases):
    validate_model_frame(train, years, apply_year, True)
    require(stats == statistics(train, years, apply_year), "Statistics not from this shared training frame")
    y = np.asarray(target, float)
    require(y.shape == (len(train),) and np.isfinite(y).all() and (y >= 0).all(), "Separate gross teacher invalid")
    names = old.MODELS[arm]
    size = len(names)
    mean, sd = stats["mean"][:size], stats["std"][:size]
    x = old.matrix(train, names, mean, sd)
    weights = 1 / train.n.to_numpy(float) / train.race_id.nunique()
    require(np.isclose(weights.sum(), 1, atol=1e-12, rtol=0), "Race-balanced weight differs")
    started = time.monotonic()
    result = minimize(old.objective, np.zeros(size + 1), args=(x, y, weights), method="L-BFGS-B",
                      jac=True, bounds=[old.BOUNDS] * (size + 1), options=old.OPTIONS)
    require(result.success and np.isfinite(result.x).all(), "Fixed mean optimizer failure; no automatic refit")
    loss, gradient = old.objective(result.x, x, y, weights)
    require(np.isfinite(loss) and np.isfinite(gradient).all() and
            np.isclose(loss, result.fun, atol=1e-12, rtol=0) and
            np.allclose(gradient, result.jac, atol=1e-12, rtol=0), "Mean objective/jacobian mismatch")
    projected = result.x - np.clip(result.x - gradient, *old.BOUNDS)
    return {"model": arm, "feature_order": ["intercept", *names], "theta": result.x.tolist(),
        "mean": mean, "std": sd, "zero_std": stats["zero_std"][:size], "shared_statistics": stats,
        "ddof": 0, "l2_slopes_only": .01, "intercept_penalty": 0.0, "initial": [0.0] * (size + 1),
        "bounds": [list(old.BOUNDS)] * (size + 1), "options": old.OPTIONS,
        "train_years": sorted(years), "apply_year": apply_year, "train_from": str(train.race_date.min()),
        "train_through": str(train.race_date.max()), "train_rows": len(train),
        "train_races": int(train.race_id.nunique()), "teacher_bases": sorted(teacher_bases),
        "teacher_provenance": [data.teacher_provenance(basis) for basis in sorted(teacher_bases)],
        "train_features_teacher_sha256": subset.frame_digest(train.assign(gross_teacher=y), data.MODEL + ["gross_teacher"]),
        "optimizer": {"success": bool(result.success), "status": int(result.status), "message": str(result.message),
            "iterations": int(result.nit), "evaluations": int(result.nfev), "objective": loss,
            "gradient": gradient.tolist(), "projected_gradient_inf": float(np.abs(projected).max()),
            "elapsed_seconds": time.monotonic() - started}, **evaluation.FALSE_FLAGS}


def predict_mean(frame, record):
    year = record["apply_year"]
    validate_model_frame(frame, {year}, year, False)
    require(record["train_through"] < f"{year}-01-01" and max(record["train_years"]) < year,
            "Future coefficients")
    mu = np.exp(old.matrix(frame, record["feature_order"][1:], record["mean"], record["std"]) @ np.asarray(record["theta"]))
    require(np.isfinite(mu).all() and (mu > 0).all(), "Unmodified mu invalid")
    return mu


def validate_calibrator(record, arm, year, frame):
    size = len(subset.MODELS[arm])
    require(record["model"] == arm and record["feature_order"] == list(subset.MODELS[arm]) and
            record["ddof"] == 0 and record["logit_eps_features_only"] == 1e-12 and record["l2"] == .01 and
            record["initial"] == [0.0] * size and record["bounds"] == [[-5.0, 5.0]] * size and
            record["options"] == subset.OPTIONS and record["offset"] == "fixed log(q)" and
            record["year"] == year and record["train_from"] >= "2021-01-01" and
            record["train_through"] < f"{year}-01-01" and record["optimizer"]["success"] is True and
            record["apply_from"] == str(frame.race_date.min()) and record["apply_through"] == str(frame.race_date.max()) and
            record["apply_rows"] == len(frame) and record["apply_races"] == frame.race_id.nunique(), "Calibrator recipe/scope differs")
    require(np.isfinite(np.asarray(record["theta"])).all() and
            np.isfinite(np.asarray(record["mean"])).all() and np.all(np.asarray(record["std"]) > 0), "Calibrator coefficients invalid")


def parity_reuse(forecasts, year):
    records = []
    for arm in subset.MODELS:
        relative = f"artifacts/highhit-place-subset-20261107/score/models/year_{year}/{arm}.json"
        record = load_json(relative)
        validate_calibrator(record, arm, year, forecasts)
        p, score, logz = subset.apply_calibrator(forecasts[data.TRAIN], record)
        for name, value in [(f"p_{arm}", p), (f"score_{arm}", score), (f"logz_{arm}", logz)]:
            require(np.allclose(forecasts[name], value, atol=1e-12, rtol=0), "Saved calibrator prediction parity differs")
        records.append({"year": year, "arm": arm, "path": relative, "sha256": data.sha(ROOT / relative),
                        "predictor_only_recomputation_parity": True, "refits": 0,
                        "teacher_provenance": [data.teacher_provenance(f"old_research_labels_before{year}")],
                        **evaluation.FALSE_FLAGS})
    return records


class FitLedger:
    """Each attempt is durable before optimizer entry; no retry/overwrite path."""
    def __init__(self, out):
        self.out = Path(out)
        self.completed = []
        self.planned = [("calibration", 2024, x) for x in subset.MODELS] + [
            ("mean", year, x) for year in (2025, 2026) for x in old.MODELS]
        data.write_json(self.out / "fit-plan.json", {"slots": self.planned, "limits": LIMITS,
                        "synthetic_calls_in_this_execution": 0, **evaluation.FALSE_FLAGS})

    def call(self, kind, year, arm, function, *args):
        index = len(self.completed)
        require(index < 6 and (kind, year, arm) == self.planned[index], "Fit count/order differs")
        prefix = self.out / f"fit-{index + 1:02d}-{kind}-{year}-{arm}"
        data.write_json(Path(str(prefix) + "-attempt.json"), {"slot": index + 1, "kind": kind,
            "apply_year": year, "arm": arm, "attempt": 1, "state": "ENTERING_OPTIMIZER", **evaluation.FALSE_FLAGS})
        try:
            result = function(*args)
        except Exception as error:
            data.write_json(Path(str(prefix) + "-failure.json"), {"slot": index + 1,
                "exception_class": type(error).__name__, "exception_message": str(error),
                "original_traceback": traceback.format_exc(), "automatic_retry": False, **evaluation.FALSE_FLAGS})
            raise
        result.update(evaluation.FALSE_FLAGS)
        if kind == "calibration":
            result["teacher_provenance"] = [data.teacher_provenance("old_research_labels_2021_2023")]
        data.write_json(Path(str(prefix) + "-model.json"), result)
        reread = json.loads(Path(str(prefix) + "-model.json").read_text())
        require(reread == result, "Model JSON readback differs")
        self.completed.append({"kind": kind, "year": year, "arm": arm,
            "model_path": str(Path(str(prefix) + "-model.json").relative_to(self.out)),
            "model_sha256": data.sha(Path(str(prefix) + "-model.json"))})
        return result


def calibrate_2024(ledger):
    train = data.read_predictors(ROOT / data.PREPARED, {2021, 2022, 2023})
    require(train.race_date.max() < "2024-01-01", "Calibration future feature cutoff")
    labels = data.research_labels(train, {2021, 2022, 2023})
    test = data.read_predictors(ROOT / data.PREPARED, {2024})
    validate_reference(train)
    validate_reference(test)
    stats = subset.feature_statistics(train[data.TRAIN])
    for arm in subset.MODELS:
        record = ledger.call("calibration", 2024, arm, subset.fit_calibrator,
                             train[data.TRAIN], labels, arm, stats)
        # Train-only record above is immutable. Applicability is a separate receipt.
        record = {**record, "year": 2024, "apply_from": str(test.race_date.min()),
            "apply_through": str(test.race_date.max()), "apply_rows": len(test),
            "apply_races": int(test.race_id.nunique())}
        validate_calibrator(record, arm, 2024, test)
        p, score, logz = subset.apply_calibrator(test[data.TRAIN], record)
        test[f"p_{arm}"], test[f"score_{arm}"], test[f"logz_{arm}"] = p, score, logz
        data.write_json(ledger.out / f"calibration-2024-{arm}-application.json", record)
    require(np.allclose(test.groupby("race_id").p_plus_ability.sum(), test.groupby("race_id").k.first(), atol=1e-10, rtol=0),
            "New2024 calibrated sum differs")
    return test


def validate_reference(frame):
    reference, _, _ = subset.predict_arrays(np.empty(0), np.empty((len(frame), 0)),
        np.log(frame.q.to_numpy(float)), subset.structure(frame[data.TRAIN]))
    require(np.allclose(frame.r0, reference, atol=1e-12, rtol=0), "Frozen research r0 DP recipe differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    protocol_sha = data.sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    args.out.mkdir(parents=True, exist_ok=False)
    data.write_json(args.out / "execution-contract.json", {"recipe": RECIPE,
        "protocol_sha256": protocol_sha, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "limits": LIMITS, "bootstrap": BOOTSTRAP, **evaluation.FALSE_FLAGS})
    ledger = FitLedger(args.out)
    try:
        f2024 = calibrate_2024(ledger)
        seal2024 = data.seal_phase(args.out, 2024, data.flags(f2024, "old_research_labels_through2023"))
        training2024, formal_coverage = data.load_formal(f2024, seal2024)
        data.save_frame(args.out / "formal2024-intersection.parquet", training2024)
        data.save_frame(args.out / "formal2024-coverage.parquet", formal_coverage)
        training = training2024.loc[training2024.settled].copy()
        parity, all_forecasts, all_selections = [], [], []
        for year in (2025, 2026):
            years = {2024} if year == 2025 else {2024, 2025}
            forecasts = data.read_predictors(ROOT / data.SAVED, {year}, calibrated=True)
            if year == 2026:
                require(forecasts.race_date.max() <= "2026-08-23", "Application cutoff differs")
            validate_reference(forecasts)
            parity.extend(parity_reuse(forecasts, year))
            train = training[data.MODEL].sort_values(data.ORDER).reset_index(drop=True)
            teachers = training[data.IDENTITY + ["return_yen", "settlement_teacher_basis"]]
            aligned = train[data.IDENTITY].merge(teachers, on=data.IDENTITY, validate="one_to_one", how="left")
            require(aligned.return_yen.notna().all(), "Missing separate training settlement")
            stats = statistics(train, years, year)
            data.write_json(args.out / f"mean-{year}-shared-statistics.json", stats)
            for arm in old.MODELS:
                record = ledger.call("mean", year, arm, fit_mean, train,
                    aligned.return_yen.to_numpy(float) / 100, arm, stats, years, year,
                    set(aligned.settlement_teacher_basis))
                forecasts[f"mu_{arm}"] = predict_mean(forecasts[data.MODEL], record)
            # Exact whitelist: selector receives neither teachers nor source/availability flags.
            selected = old.select_keys(forecasts[data.SELECT])
            seal = data.seal_phase(args.out, year, data.flags(forecasts, data.WEAK), data.flags(selected, data.WEAK))
            enriched, coverage = data.load_legacy(forecasts, year, seal, protocol["files_sha256"][data.LEGACY[year]])
            data.save_frame(args.out / f"legacy-{year}-coverage.parquet", coverage)
            data.save_frame(args.out / f"legacy-{year}-settlement-status.parquet", enriched)
            all_forecasts.append(enriched)
            all_selections.append(selected)
            if year == 2025:
                training = pd.concat([training, enriched.loc[enriched.settled]], ignore_index=True)
        data.write_json(args.out / "reused-calibrator-parity.json", {"records": parity, "refits": 0, **evaluation.FALSE_FLAGS})
        summary, daily, accounting = evaluation.evaluate(pd.concat(all_forecasts, ignore_index=True),
            pd.concat(all_selections, ignore_index=True), old, data.teacher_provenance(data.WEAK))
        data.save_frame(args.out / "policy-days.parquet", daily)
        data.save_frame(args.out / "policy-settlement-status.parquet", data.flags(accounting, data.WEAK))
        summary["protocol_sha256"] = protocol_sha
        summary["interpretation"] = "exploratory candidates only; no formal completeness certification or usable purchase odds"
        data.write_json(args.out / "summary.json", summary)
        require(len(ledger.completed) == 6, "Six real fit completion contract differs")
        data.write_json(args.out / "fit-ledger.json", {"completed": ledger.completed,
            "new_real_set_calibrator_fits": 2, "new_real_mean_fits": 4,
            "new_booster_fits": 0, "new_mixture_fits": 0, "new_lambda_fits": 0, **evaluation.FALSE_FLAGS})
        verify_protocol(protocol)
        require(data.sha(args.protocol) == protocol_sha, "Protocol changed during execution")
        data.write_json(args.out / "files-sha256.json", {str(p.relative_to(args.out)): data.sha(p)
            for p in sorted(args.out.rglob("*")) if p.is_file()})
        print(json.dumps({"status": "PASS_EXPLORATORY_EXECUTION_ONLY", "real_fits": 6,
            "policies": 18, "exploratory_candidates": sum(x["exploratory_candidate"] for x in summary["decisions"]),
            **evaluation.FALSE_FLAGS}))
    except Exception as error:
        data.write_json(args.out / "execution-failure.json", {"status": "STOP_FIRST_FAILURE",
            "exception_class": type(error).__name__, "completed_fit_slots": len(ledger.completed),
            "exception_message": str(error), "original_traceback": traceback.format_exc(),
            "automatic_retry": False, **evaluation.FALSE_FLAGS})
        raise


if __name__ == "__main__":
    main()
