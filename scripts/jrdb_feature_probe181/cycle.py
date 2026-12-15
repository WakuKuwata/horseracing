"""Run the fixed 181 sequence to completion, retaining every completed fit."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import time

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import evaluate, runner


def run(registration_path):
    reg = runner.validate_registration(registration_path)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("cycle.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("CYCLE_ALREADY_ACTIVE") from None
        started = time.monotonic()
        store.write_json("cycle-start.json", {
            "registration_sha": reg["registration_sha"], "pid": os.getpid(),
            "started_at": dt.datetime.now(dt.UTC).isoformat(),
            "automatic_adoption": False,
        })
        try:
            phases = {}
            for stage in ("screen", "confirm", "final"):
                selection = None if stage == "screen" else store.path("selection.json")
                trained = runner.run_stage(registration_path, stage, selection)
                scored = evaluate.evaluate_stage(registration_path, stage, selection)
                phases[stage] = {
                    "stage_sha": trained["stage_sha"], "report_sha": scored["report_sha"],
                    "jobs": trained["jobs"], "budget": trained["budget"],
                }
                print(json.dumps({"status": "PHASE_SCORED", "stage": stage,
                                  "jobs": trained["jobs"], "selected_arm": scored.get("selected_arm")}), flush=True)
            budget = runner.budget(store, reg)
            require_budget = (
                budget["charged_starts"] <= runner.LIMITS["max_starts"]
                and budget["charged_worker_seconds"] <= runner.LIMITS["worker_seconds"]
                and budget["failed_starts"] == 0
            )
            if not require_budget:
                raise ValueError("CYCLE_BUDGET_INVALID")
            runner.validate_registration(registration_path)
            snapshot = reg["production_snapshot"]
            unchanged = (
                runner.file_sha(snapshot["config_path"]) == snapshot["config_file_sha"]
                and runner.file_sha(snapshot["policy_path"]) == snapshot["policy_file_sha"]
                and all(runner.file_sha(p) == h for p, h in snapshot["code_hashes"].items())
            )
            final = evaluate.read(store.path("evaluation/final/report.json"))
            result = {
                "status": "RESEARCH_CYCLE_COMPLETE", "registration_sha": reg["registration_sha"],
                "finished_at": dt.datetime.now(dt.UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - started, "phases": phases,
                "budget": budget, "production_snapshot_matches": bool(unchanged),
                "overall_conclusion": final["overall_conclusion"],
                "automatic_adoption": False, "HTTP": 0, "database_connections": 0,
                "database_writes": 0,
            }
            result["complete_sha"] = identity_sha(result)
            store.write_json("cycle-complete.json", result)
            return result
        except Exception as error:
            # The stage/fit files remain immutable for an explicit audited resume.
            store.write_json("cycle-failure.json", {
                "status": "STOPPED_REQUIRES_REVIEW", "registration_sha": reg["registration_sha"],
                "error_type": type(error).__name__, "stopped_at": dt.datetime.now(dt.UTC).isoformat(),
                "automatic_retry": False,
            })
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    try:
        value = run(args.registration)
        print(json.dumps({"status": value["status"], "budget": value["budget"],
                          "overall_conclusion": value["overall_conclusion"]}), flush=True)
        return 0
    except Exception as error:
        print(json.dumps({"status": "STOPPED_REQUIRES_REVIEW", "error_type": type(error).__name__}), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
