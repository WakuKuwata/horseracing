"""Run bounded development, select once, then confirmation and final diagnosis."""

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


def run(registration_path, review_path):
    reg = runner.validate_registration(registration_path)
    review = runner.sealed(runner.read(review_path), "review_sha")
    runner.require(
        review["status"] == "PASS"
        and review["registration_sha"] == reg["registration_sha"]
        and review["dataset_manifest_file_sha"] == reg["dataset_manifest_file_sha"],
        "INDEPENDENT_PREFIT_REVIEW_REQUIRED",
    )
    store = ArtifactStore(reg["artifact_root"])
    with store.path("cycle.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.require(
            not store.path("cycle-complete.json").exists(), "CYCLE_ALREADY_COMPLETE"
        )
        launch = len(list(store.root.glob("cycle-launches/*.json"))) + 1
        started = time.monotonic()
        store.write_json(
            f"cycle-launches/{launch:06d}.json",
            {
                "registration_sha": reg["registration_sha"],
                "pid": os.getpid(),
                "started_at": dt.datetime.now(dt.UTC).isoformat(),
                "prefit_review_file_sha": runner.file_sha(review_path),
                "automatic_adoption": False,
            },
        )
        try:
            phases = {}
            for stage in ("screen", "confirm", "final"):
                selected = None if stage == "screen" else store.path("selection.json")
                trained = runner.run_stage(
                    registration_path, stage, selection_path=selected
                )
                scored = evaluate.evaluate_stage(registration_path, stage)
                phases[stage] = {
                    "stage_sha": trained["stage_sha"],
                    "report_sha": scored["report_sha"],
                    "jobs": trained["jobs"],
                    "budget": trained["budget"],
                }
                print(
                    json.dumps(
                        {
                            "status": "PHASE_SCORED",
                            "stage": stage,
                            "jobs": trained["jobs"],
                        }
                    ),
                    flush=True,
                )
                if stage == "screen":
                    choice = (
                        evaluate.selection(reg)
                        if store.path("selection.json").exists()
                        else evaluate.select_screen(reg, scored)
                    )
                    print(
                        json.dumps(
                            {
                                "status": choice["status"],
                                "selected_arm": choice["selected_arm"],
                            }
                        ),
                        flush=True,
                    )
                    if choice["status"] == "NO_SELECTION":
                        conclusion = {
                            "status": "NOT_SUPPORTED",
                            "reason": "NO_DEVELOPMENT_CANDIDATE",
                            "improvement_supported": False,
                            "automatic_adoption": False,
                        }
                        break
                if stage == "final":
                    conclusion = scored["overall_conclusion"]
            budget = runner.budget(store, reg)
            runner.require(
                budget["charged_starts"] <= runner.LIMITS["max_starts"]
                and budget["charged_worker_seconds"] <= runner.LIMITS["worker_seconds"]
                and budget["failed_starts"] == 0,
                "CYCLE_BUDGET_INVALID",
            )
            runner.validate_registration(registration_path)
            snapshot = reg["production_snapshot"]
            unchanged = (
                runner.file_sha(snapshot["config_path"]) == snapshot["config_file_sha"]
                and runner.file_sha(snapshot["policy_path"])
                == snapshot["policy_file_sha"]
                and all(
                    runner.file_sha(p) == h for p, h in snapshot["code_hashes"].items()
                )
            )
            auto = reg["morning_snapshot"]
            auto_unchanged = runner.file_sha(auto["settings_path"]) == auto[
                "settings_file_sha"
            ] and all(runner.file_sha(p) == h for p, h in auto["code_hashes"].items())
            runner.require(unchanged and auto_unchanged, "PRODUCTION_SNAPSHOT_CHANGED")
            result = {
                "status": "RESEARCH_CYCLE_COMPLETE",
                "registration_sha": reg["registration_sha"],
                "finished_at": dt.datetime.now(dt.UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - started,
                "phases": phases,
                "budget": budget,
                "overall_conclusion": conclusion,
                "production_snapshot_matches": unchanged,
                "morning_automation_snapshot_matches": auto_unchanged,
                "automatic_adoption": False,
                "HTTP": 0,
                "database_connections": 0,
                "database_writes": 0,
            }
            result["complete_sha"] = identity_sha(result)
            store.write_json("cycle-complete.json", result)
            return result
        except Exception as error:
            store.write_json(
                f"cycle-failures/{launch:06d}.json",
                {
                    "status": "STOPPED_REQUIRES_REVIEW",
                    "error_type": type(error).__name__,
                    "stopped_at": dt.datetime.now(dt.UTC).isoformat(),
                    "automatic_retry": False,
                },
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.registration, args.review)
    print(
        json.dumps(
            {
                "status": result["status"],
                "budget": result["budget"],
                "overall_conclusion": result["overall_conclusion"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
