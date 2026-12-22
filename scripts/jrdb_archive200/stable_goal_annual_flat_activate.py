"""Schedule the preflight-approved flat model while preserving today's published cards."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_flat_rollout as rollout
from . import stable_goal_annual_hurdle_activate as transaction

c, ROOT, SETTINGS = rollout.c, rollout.ROOT, rollout.SETTINGS


def _read_routes(effective, expiry):
    source = """
from datetime import UTC, date, datetime
from pathlib import Path
import json
import sys
from horseracing_eval import stable_forecast as r
now = datetime.now(UTC)
root = Path.cwd()
today = now.astimezone(r.JST).date()
future, end = map(date.fromisoformat, sys.argv[1:])
print(json.dumps({
    "today": r.release_for(root, today, now=now)["release_sha"],
    "effective": r.release_for(root, future, now=now)["release_sha"],
    "expiry": r.release_for(root, end, now=now)["release_sha"],
    "hurdle_effective": r.obstacle_release_for(root, future, now=now)["release_sha"],
}))
"""
    return json.loads(subprocess.check_output(
        [str(transaction.PYTHON), "-c", source, effective.isoformat(), expiry.isoformat()],
        cwd=ROOT, encoding="utf-8", timeout=10,
    ))


def activate(
    output, effective, *, peer=False, connections=False, history=False, ukc_age=False, turn_specialist=False,
    exposure_specialist=False, wait_seconds=55,
):
    from horseracing_eval import stable_forecast as routes

    from . import stable_draw_idm_deploy as deployment

    store = ArtifactStore(output.resolve())
    preflight = c.sealed(c.read(store.path("publisher-preflight.json")), "preflight_sha")
    location = routes.artifact_root(ROOT)
    if exposure_specialist:
        candidate = "jrdb-stable-pl-flat-annual-exposure-specialist-v24"
        marker_name = "flat-exposure-specialist-active.json"
        runtime_files = rollout.EXPOSURE_SPECIALIST_RUNTIME_FILES
    elif turn_specialist:
        candidate = "jrdb-stable-pl-flat-annual-turn-specialist-v23"
        marker_name = "flat-turn-specialist-active.json"
        runtime_files = rollout.TURN_SPECIALIST_RUNTIME_FILES
    elif ukc_age:
        candidate = "jrdb-stable-pl-flat-annual-ukc-age-v21"
        marker_name = "flat-ukc-age-active.json"
        runtime_files = rollout.UKC_AGE_RUNTIME_FILES
    elif history:
        candidate = "jrdb-stable-pl-flat-annual-connection-history-v20"
        marker_name = "flat-connection-history-active.json"
        runtime_files = rollout.HISTORY_RUNTIME_FILES
    elif connections:
        candidate = "jrdb-stable-pl-flat-annual-connections-v19"
        marker_name = "flat-connection-active.json"
        runtime_files = rollout.CONNECTION_RUNTIME_FILES
    elif peer:
        candidate = "jrdb-stable-pl-flat-annual-peer-v18"
        marker_name = "flat-peer-active.json"
        runtime_files = rollout.PEER_RUNTIME_FILES
    else:
        candidate = "jrdb-stable-pl-flat-annual-adopted-v17"
        marker_name = "flat-annual-active.json"
        runtime_files = rollout.RUNTIME_FILES
    current_marker = location / marker_name
    bundle = location / "releases" / candidate / "manifest.json"
    release = c.sealed(c.read(bundle), "release_sha")
    gate_sha = None
    annual_recheck_sha = None
    if exposure_specialist:
        gate = c.sealed(c.read(store.path("publisher-gate-identity.json")), "gate_proof_sha")
        dirt = release["dirt_foundation"]
        changed, unchanged = map(set, (gate["changed_dirt_fields"], gate["bitwise_unchanged_fields"]))
        technical_fields = {race for group in preflight["race_ids_by_surface"].values() for race in group}
        c.require(
            gate["candidate_release_sha"] == release["release_sha"]
            and gate["parent_release_sha"] == preflight["parent_release_sha"] == release["parent_release_sha"]
            and gate["independent_native_sha"] == dirt["native_technical_sha"]
            and gate["operating_day"] == preflight["operating_entry_day"]
            and changed == set(dirt["verified_native_gated_fields"])
            and changed <= set(preflight["race_ids_by_surface"]["dirt"])
            and bool(changed)
            and not changed.intersection(unchanged)
            and changed.union(unchanged) == technical_fields,
            "STABLE_FLAT_EXPOSURE_SPECIALIST_PUBLISHER_GATE_CHANGED",
        )
        gate_sha = gate["gate_proof_sha"]
        annual_recheck_sha = dirt["independent_annual_recheck_sha"]
    elif turn_specialist:
        gate = c.sealed(c.read(store.path("publisher-gate-identity.json")), "gate_identity_sha")
        changed = set(gate["changed_race_ids"])
        technical_fields = {race for group in preflight["race_ids_by_surface"].values() for race in group}
        c.require(
            gate["candidate_release_sha"] == release["release_sha"]
            and gate["parent_release_sha"] == preflight["parent_release_sha"] == release["parent_release_sha"]
            and gate["July_model_bundle_report_sha"] == release["dirt_foundation"]["july_fit_sha"]
            and gate["tested_day"] == preflight["operating_entry_day"]
            and changed == set(gate["exact_gated_race_ids"])
            and changed <= set(preflight["race_ids_by_surface"]["dirt"])
            and bool(changed)
            and set(gate["records"]) == technical_fields
            and all(
                (record["max_absolute_probability_difference"] > 0) == record["in_native_dirt_gate"] == (race in changed)
                for race, record in gate["records"].items()
            ),
            "STABLE_FLAT_TURN_SPECIALIST_PUBLISHER_GATE_CHANGED",
        )
        gate_sha = gate["gate_identity_sha"]
        recheck_dir = ROOT / "artifacts/jrdb-morning-dataset/stable-goal-annual-dirt-v21-turn-specialist-latest-20261205-v1"
        recheck = c.sealed(c.read(recheck_dir / "report.json"), "report_sha")
        registration = c.sealed(c.read(recheck_dir / "registration.json"), "registration_sha")
        c.require(
            recheck["registration_sha"] == registration["registration_sha"]
            and recheck["july_fit_receipt"] == release["dirt_foundation"]["july_fit_sha"]
            and recheck["official_archive_coverage"]["matched_complete_fields"]["races"] == 1517
            and recheck["passes_both_pooled_3_head_point_gates"] is True
            and recheck["stock_v12_v13_bitwise"] is True
            and recheck["same_day_quote_mutation_bitwise_raw_and_all_corrected_stages"] is True
            and recheck["saved_morning_scores_used"] is False,
            "STABLE_FLAT_TURN_SPECIALIST_ANNUAL_RECHECK_CHANGED",
        )
        annual_recheck_sha = recheck["report_sha"]
    settings, _, policy = c.load_settings(SETTINGS)
    scheduler_root = Path(settings["artifact_root"])
    c.require(
        preflight["candidate_release_sha"] == release["release_sha"]
        and preflight["effective_date"] == effective.isoformat()
        and effective.isoformat() in policy["capture_only_dates"]
        and preflight["stock_parent_vectors_identical"]
        and preflight["odds_invariance_verified"]
        and preflight["selector_today_effective_expiry_rollback_verified"]
        and (
            not (peer or connections or history or ukc_age or turn_specialist or exposure_specialist)
            or preflight["turf_vectors_identical"] is True
        )
        and preflight["api_and_timing_slot_verified_races"]
        == sum(map(len, preflight["race_ids_by_surface"].values())),
        "STABLE_FLAT_ANNUAL_PREFLIGHT_CHANGED",
    )
    with (
        transaction._wait_for_scheduler(scheduler_root / "scheduler.lock", wait_seconds=wait_seconds),
        c.lock(location / "activation.lock"),
    ):
        now = datetime.now(UTC)
        today = now.astimezone(routes.JST).date()
        c.require(
            not current_marker.exists()
            and preflight["operating_entry_day"] == today.isoformat()
            and c.load_settings(SETTINGS)[0]["settings_sha"] == settings["settings_sha"],
            "STABLE_FLAT_ANNUAL_BASELINE_CHANGED",
        )
        present = routes.release_for(ROOT, today, now=now)
        parent = routes.release_for(ROOT, effective, now=now)
        expiry = date.fromisoformat(release["period"]["next_anchor"])
        reversion = routes.release_for(ROOT, expiry, now=now)
        hurdle = routes.obstacle_release_for(ROOT, effective, now=now)
        c.require(
            parent["release_sha"] == preflight["parent_release_sha"] == release["parent_release_sha"]
            and hurdle["model_version"] == routes.OBSTACLE_HALFYEAR_MODEL,
            "STABLE_FLAT_ANNUAL_PARENT_OR_HURDLE_BINDING",
        )
        record = rollout.marker(routes, release, parent, effective, now)
        probes = [ids[0] for ids in preflight["race_ids_by_surface"].values()]
        before = {
            race: transaction._confirmed_live_snapshot(race, present["model_version"])
            for race in probes
        }
        pid = transaction._api_pid()
        c.require(pid is not None, "STABLE_FLAT_ANNUAL_LIVE_API_MISSING")
        transaction._api_command(pid)
        saved_settings = SETTINGS.read_bytes()
        state_path = scheduler_root / today.isoformat() / "scheduler-state.json"
        saved_state = state_path.read_bytes()
        state = c.sealed(json.loads(saved_state), "state_sha")
        c.require(
            state["day"] == today.isoformat() and state["settings_sha"] == settings["settings_sha"],
            "STABLE_FLAT_ANNUAL_SCHEDULER_STATE_CHANGED",
        )
        c.require(
            set(preflight["staged_code"]) == set(deployment.UPDATED)
            and set(preflight["runtime_code"]) == set(runtime_files),
            "STABLE_FLAT_ANNUAL_WRONG_INSTALL_SCOPE",
        )
        documents = {}
        for relative, hashes in preflight["staged_code"].items():
            original, staged = (
                store.path(f"{directory}/{relative}") for directory in ("original-code", "staged-code")
            )
            target = ROOT / relative
            c.require(
                c.file_sha(target) == c.file_sha(original) == hashes["before"]
                and c.file_sha(staged) == hashes["after"],
                "STABLE_FLAT_ANNUAL_INSTALL_FILE_CHANGED",
            )
            documents[target] = original.read_bytes(), staged.read_bytes()
        c.require(
            all(c.file_sha(ROOT / path) == digest for path, digest in preflight["runtime_code"].items()),
            "STABLE_FLAT_ANNUAL_RUNTIME_CODE_CHANGED",
        )
        attempt = ArtifactStore(store.path(f"attempts/{now:%Y%m%dT%H%M%S%fZ}"))
        attempt.write_bytes("scheduler-state-before.json", saved_state)
        replacements = []
        published = stopped = False
        try:
            for target, (_, staged) in documents.items():
                transaction._atomic_bytes(target, staged)
                replacements.append(target)
            deployment.repin(attempt, added=runtime_files)
            updated, _, _ = c.load_settings(SETTINGS)
            pins = {"code_hashes", "settings_sha"}
            c.require(
                {k: v for k, v in settings.items() if k not in pins}
                == {k: v for k, v in updated.items() if k not in pins},
                "STABLE_FLAT_ANNUAL_NON_CODE_SETTINGS_CHANGED",
            )
            new_state = c.seal({**state, "settings_sha": updated["settings_sha"]}, "state_sha")
            c.write(state_path, new_state)
            c.require(
                c.sealed(c.read(state_path), "state_sha") == new_state
                and new_state["events"] == state["events"],
                "STABLE_FLAT_ANNUAL_EVENTS_CHANGED",
            )
            transaction._stop(pid)
            stopped = True
            new_pid = transaction._start(attempt.root, "api-active")
            c.write(current_marker, record, immutable=True)
            published = True
            routing = _read_routes(effective, expiry)
            c.require(
                routing == {
                    "today": present["release_sha"],
                    "effective": release["release_sha"],
                    "expiry": reversion["release_sha"],
                    "hurdle_effective": hurdle["release_sha"],
                }
                and before == {
                    race: transaction._confirmed_live_snapshot(race, present["model_version"])
                    for race in probes
                },
                "STABLE_FLAT_ANNUAL_LIVE_CHECK_FAILED",
            )
            return store.write_json(
                "activation-receipt.json",
                c.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "preflight_sha": preflight["preflight_sha"],
                        "marker_sha": record["active_sha"],
                        "marker_file_sha": c.file_sha(current_marker),
                        "scheduler_state_before": state["state_sha"],
                        "scheduler_state_after": new_state["state_sha"],
                        "scheduler_preserved_all_existing_events": True,
                        "api_before_pid": pid,
                        "api_after_pid": new_pid,
                        "today_api_forecasts_identical": probes,
                        "routing": routing,
                        "same_day_odds_expected_return_only": True,
                        **({"publisher_gate_proof_sha": gate_sha, "annual_recheck_sha": annual_recheck_sha} if gate_sha else {}),
                    },
                    "receipt_sha",
                ),
            )
        except BaseException:
            if published:
                current_marker.unlink()
            for target in reversed(replacements):
                transaction._atomic_bytes(target, documents[target][0])
            if SETTINGS.read_bytes() != saved_settings:
                transaction._atomic_bytes(SETTINGS, saved_settings)
            if state_path.read_bytes() != saved_state:
                transaction._atomic_bytes(state_path, saved_state)
            listener = transaction._api_pid()
            if stopped or listener != pid:
                transaction._stop(listener)
                transaction._start(attempt.root, "api-restored")
            c.require(
                before == {
                    race: transaction._confirmed_live_snapshot(race, present["model_version"])
                    for race in probes
                },
                "STABLE_FLAT_ANNUAL_ROLLBACK_CHECK_FAILED",
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--effective-date", type=date.fromisoformat, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--peer", action="store_true")
    variants.add_argument("--connections", action="store_true")
    variants.add_argument("--history", action="store_true")
    variants.add_argument("--ukc-age", action="store_true")
    variants.add_argument("--turn-specialist", action="store_true")
    variants.add_argument("--exposure-specialist", action="store_true")
    parser.add_argument("--scheduler-wait-seconds", type=int, default=55)
    arguments = parser.parse_args()
    directory = rollout.OUT
    if arguments.peer:
        directory = rollout.PEER_OUT
    elif arguments.connections:
        directory = rollout.CONNECTION_OUT
    elif arguments.history:
        directory = rollout.HISTORY_OUT
    elif arguments.ukc_age:
        directory = rollout.UKC_AGE_OUT
    elif arguments.turn_specialist:
        directory = rollout.TURN_SPECIALIST_OUT
    elif arguments.exposure_specialist:
        directory = rollout.EXPOSURE_SPECIALIST_OUT
    print(activate(
        arguments.output or directory,
        arguments.effective_date,
        peer=arguments.peer,
        connections=arguments.connections,
        history=arguments.history,
        ukc_age=arguments.ukc_age,
        turn_specialist=arguments.turn_specialist,
        exposure_specialist=arguments.exposure_specialist,
        wait_seconds=arguments.scheduler_wait_seconds,
    ), flush=True)


if __name__ == "__main__":
    main()
