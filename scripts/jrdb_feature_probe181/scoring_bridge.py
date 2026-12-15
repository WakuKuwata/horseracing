"""Evaluation-only correction: normalize expected dates without changing the 181 fits.

The baseline function below is identical to the registered function plus exactly
one date-representation assignment. The original registration, source and models
remain immutable. A separately reviewed bridge receipt binds this correction.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import evaluate as E
from . import runner as R
from .evaluate import FIELDS, KEYS, ensemble, fields, incumbent, read, require

def baseline_predictions(reg, year, *, head="win77", seeds=3):
    info = reg["baseline"]
    require(incumbent.file_sha(info["registration_path"]) == info["registration_file_sha"], "BASELINE_REGISTRATION_CHANGED")
    old = incumbent.validate_registration(info["registration_path"])
    require(old["registration_sha"] == info["registration_sha"], "BASELINE_REGISTRATION_DIFFERS")
    root = Path(old["artifact_root"])
    base = incumbent._eligible(pd.read_parquet(old["rows_path"]))
    target = base.loc[pd.to_datetime(base.race_date).dt.year.eq(year)].reset_index(drop=True)
    parts, audits = [], []
    for seed in range(1, seeds + 1):
        key = f"{head}/year={year}/seed={seed}"
        path = root / ("completed/" + key + ".json")
        require(incumbent.file_sha(path) == info["receipts"][key], "BASELINE_RECEIPT_CHANGED")
        done = read(path)
        require(done["receipt_sha"] == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"}) and done["status"] == "COMPLETED" and done["registration_sha"] == old["registration_sha"] and done["job"] == {"head": head, "year": year, "seed": seed}, "BASELINE_JOB_INVALID")
        prefix = Path(done["output"])
        require(not prefix.is_absolute() and len(prefix.parts) == 3 and prefix.parts[0] == "attempts" and prefix.parts[1].isdigit() and prefix.parts[2] == "fit", "BASELINE_OUTPUT_PATH_INVALID")
        require(set(done["files"]) == {str(prefix / p) for p in incumbent.FIT_FILES}, "BASELINE_FILES_INVALID")
        for name, sha in done["files"].items():
            require(incumbent.file_sha(root / name) == sha, "BASELINE_ARTIFACT_CHANGED")
        directory = root / prefix
        manifest = read(directory / "manifest.json")
        numeric, categorical = incumbent.features_for(head)
        require(manifest["manifest_sha"] == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"}) and manifest["registration_sha"] == old["registration_sha"] and manifest["job"] == done["job"] and manifest["features"] == numeric + categorical and manifest["params"] == {**incumbent.FIXED_PARAMS, "seed": seed} and manifest["rounds"] == 300 and manifest["training_cutoff"] == f"{year-1}-12-31", "BASELINE_MODEL_INVALID")
        saved = fields(pd.read_parquet(directory / "predictions.parquet"))
        expected = target.sort_values(KEYS).reset_index(drop=True)
        expected["race_date"] = pd.to_datetime(expected.race_date)
        require(saved[FIELDS].equals(expected[FIELDS]), "BASELINE_TARGET_CHANGED")
        booster = lgb.Booster(model_file=str(directory / "model.txt"))
        require(booster.feature_name() == numeric + categorical and booster.current_iteration() == manifest["actual_iterations"], "BASELINE_BOOSTER_CHANGED")
        prediction = booster.predict(design_matrix(expected, manifest), num_threads=1)
        maximum = float(np.max(np.abs(prediction - saved.p_raw.to_numpy(float))))
        require(maximum <= 1e-12, "BASELINE_REPLAY_FAILED")
        parts.append(saved)
        audits.append({"job": done["job"], "receipt_sha": done["receipt_sha"], "native_max_abs_diff": maximum})
    return ensemble(parts, list(range(1, seeds + 1))), audits


def resume(registration_path, review_path):
    reg = R.validate_registration(registration_path)
    review = read(review_path)
    require(
        review.get("status") == "PASS"
        and review.get("registration_sha") == reg["registration_sha"]
        and review.get("bridge_file_sha") == R.file_sha(__file__)
        and review.get("original_evaluator_file_sha") == R.file_sha(E.__file__)
        and reg["evaluation_gate"] == E.GATE,
        "EVALUATION_BRIDGE_REVIEW_REQUIRED",
    )
    store = ArtifactStore(reg["artifact_root"])
    require(not store.path("cycle-complete.json").exists(), "CYCLE_ALREADY_COMPLETE")
    require(not store.path("selection.json").exists(), "BRIDGE_REQUIRES_UNSCORED_SCREEN")
    screen = read(store.path("stages/screen.json"))
    require(
        screen.get("stage_sha") == identity_sha({k: v for k, v in screen.items() if k != "stage_sha"})
        and screen.get("registration_sha") == reg["registration_sha"]
        and screen.get("jobs") == 27 and R.budget(store, reg)["failed_starts"] == 0,
        "BRIDGE_SCREEN_CLOSURE_REQUIRED",
    )
    receipts = []
    for job in R.stage_jobs(reg, "screen"):
        done = R.completed_job(reg, job, replay=False)
        require(done is not None, "BRIDGE_SCREEN_FIT_MISSING")
        receipts.append(done["receipt_sha"])
    require(receipts == screen["receipts"], "BRIDGE_SCREEN_RECEIPTS_DIFFER")
    amendment = {
        "status": "APPROVED_EVALUATION_DATE_CORRECTION",
        "registration_sha": reg["registration_sha"],
        "registration_file_sha": R.file_sha(registration_path),
        "original_evaluator_file_sha": R.file_sha(E.__file__),
        "bridge_file_sha": R.file_sha(__file__),
        "independent_review_file_sha": R.file_sha(review_path),
        "change": "comparison-only expected race_date str to pandas datetime; values unchanged",
        "gate_unchanged": True, "model_input_unchanged": True,
        "training_source_unchanged": True, "previous_completed_fits_reused": 27,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
    }
    amendment["amendment_sha"] = identity_sha(amendment)
    store.write_json("evaluation-amendment.json", amendment)
    original_baseline = E.baseline_predictions
    E.baseline_predictions = baseline_predictions
    started = time.monotonic()
    phases = {}
    try:
        for stage in ("screen", "confirm", "final"):
            selection = None if stage == "screen" else store.path("selection.json")
            trained = screen if stage == "screen" else R.run_stage(registration_path, stage, selection)
            scored = E.evaluate_stage(registration_path, stage, selection)
            report_path = store.path(f"evaluation/{stage}/report.json")
            phases[stage] = {
                "stage_sha": trained["stage_sha"], "report_sha": scored["report_sha"],
                "jobs": trained["jobs"], "budget": R.budget(store, reg),
            }
            store.write_json(f"evaluation/{stage}/evaluation-runtime.json", {
                "registration_sha": reg["registration_sha"], "amendment_sha": amendment["amendment_sha"],
                "bridge_file_sha": R.file_sha(__file__), "report_file_sha": R.file_sha(report_path),
                "old_evaluator_file_sha": R.file_sha(E.__file__),
                "model_fit_source_and_gate_unchanged": True,
            })
            print(json.dumps({"status": "PHASE_SCORED", "stage": stage,
                              "jobs": trained["jobs"], "selected_arm": scored.get("selected_arm")}), flush=True)
        R.validate_registration(registration_path)
        require(R.file_sha(__file__) == review["bridge_file_sha"], "BRIDGE_SOURCE_CHANGED")
        budget = R.budget(store, reg)
        require(budget["charged_starts"] <= R.LIMITS["max_starts"] and budget["charged_worker_seconds"] <= R.LIMITS["worker_seconds"] and budget["failed_starts"] == 0, "CYCLE_BUDGET_INVALID")
        snapshot = reg["production_snapshot"]
        unchanged = (
            R.file_sha(snapshot["config_path"]) == snapshot["config_file_sha"]
            and R.file_sha(snapshot["policy_path"]) == snapshot["policy_file_sha"]
            and all(R.file_sha(p) == h for p, h in snapshot["code_hashes"].items())
        )
        final = read(store.path("evaluation/final/report.json"))
        result = {
            "status": "RESEARCH_CYCLE_COMPLETE", "registration_sha": reg["registration_sha"],
            "finished_at": dt.datetime.now(dt.UTC).isoformat(),
            "resume_elapsed_seconds": time.monotonic() - started, "phases": phases,
            "budget": budget, "production_snapshot_matches": bool(unchanged),
            "overall_conclusion": final["overall_conclusion"],
            "evaluation_amendment_sha": amendment["amendment_sha"],
            "initial_fits_reused": 27, "automatic_adoption": False,
            "HTTP": 0, "database_connections": 0, "database_writes": 0,
        }
        result["complete_sha"] = identity_sha(result)
        store.write_json("cycle-complete.json", result)
        return result
    except Exception as error:
        store.write_json("evaluation-resume-failure.json", {
            "status": "STOPPED_REQUIRES_REVIEW", "registration_sha": reg["registration_sha"],
            "error_type": type(error).__name__, "automatic_retry": False,
        })
        raise
    finally:
        E.baseline_predictions = original_baseline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = resume(args.registration, args.review)
        print(json.dumps({"status": result["status"], "budget": result["budget"],
                          "overall_conclusion": result["overall_conclusion"]}), flush=True)
        return 0
    except Exception as error:
        print(json.dumps({"status": "STOPPED_REQUIRES_REVIEW", "error_type": type(error).__name__}), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
