"""Run the fixed fifteen-seed follow-up without selection or production changes."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import time
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import common as C
from . import runner as R


def run(registration_path, review_path):
    from . import evaluate as E

    reg = C.validate_registration(registration_path)
    review = C.sealed(C.read(review_path), "review_sha")
    R.require(
        review.get("status") == "PASS"
        and review.get("registration_sha") == reg["registration_sha"]
        and review.get("registration_file_sha") == C.sha(registration_path)
        and review.get("input_proof_file_sha") == reg["input_proof"]["file_sha"],
        "INDEPENDENT_PREFIT_REQUIRED",
    )
    C.check_guard(reg)
    C.production_matches(reg)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("cycle.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise R.ProbeRefused("CYCLE_ALREADY_ACTIVE") from None
        R.require(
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
                "prefit_review_file_sha": C.sha(review_path),
                "automatic_adoption": False,
            },
        )
        try:
            phases, conclusion = {}, {}
            for stage in C.STAGES:
                trained = R.run_stage(registration_path, stage)
                scored = E.evaluate_stage(registration_path, stage)
                phases[stage] = {
                    "stage_sha": trained["stage_sha"],
                    "report_sha": scored["report_sha"],
                    "jobs": trained["jobs"],
                    "budget": trained["budget"],
                }
                conclusion[stage] = scored["overall_conclusion"]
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
            b = R.budget(store, reg)
            R.require(
                b["actual_starts"] == b["charged_starts"] == 27
                and b["h2_starts"] == 12
                and b["latest_starts"] == 15
                and b["failed_starts"] == 0
                and b["smoke_reserved_starts"] == 0
                and b["actual_synthetic_starts"] == 0
                and b["charged_worker_seconds"] <= R.LIMITS["worker_seconds"],
                "CYCLE_BUDGET_INVALID",
            )
            C.validate_registration(registration_path)
            C.check_guard(reg)
            C.production_matches(reg)
            result = {
                "status": "RESEARCH_CYCLE_COMPLETE",
                "registration_sha": reg["registration_sha"],
                "finished_at": dt.datetime.now(dt.UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - started,
                "phases": phases,
                "budget": b,
                "logical_candidate_parents": 30,
                "foreign_reused_candidate_parents": 3,
                "new_candidate_parent_fits": 27,
                "comparison_profile": reg["comparison_profile"],
                "overall_conclusion": conclusion,
                "selection_performed": False,
                "production_snapshot_matches": True,
                "morning_automation_snapshot_matches": True,
                "automatic_adoption": False,
                "HTTP": 0,
                "database_connections": 0,
                "database_writes": 0,
            }
            result["complete_sha"] = identity_sha(result)
            store.write_json("cycle-complete.json", result)
            return result
        except BaseException as error:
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
