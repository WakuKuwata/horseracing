"""Schedule the preflight-approved hurdle release and verify the live API stays healthy."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from urllib.request import urlopen

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import stable_goal_annual_hurdle_rollout as verification

ROOT, SETTINGS = c.ROOT, verification.SETTINGS
POLICY = ROOT / "config/source-operations.json"
API = ROOT / "scripts/source_operations_172.py"
STACK = ROOT / "scripts/stack.sh"
PYTHON = ROOT / "api/.venv/bin/python"
URL = "http://127.0.0.1:8000/api/v1"


def _request(path):
    with urlopen(f"{URL}/{path}", timeout=4) as response:
        return json.load(response)


def _api_pid():
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-iTCP:8000", "-sTCP:LISTEN", "-Fp"],
        capture_output=True,
        encoding="utf-8",
        timeout=5,
        check=False,
    )
    ports = {
        int(line[1:]) for line in result.stdout.splitlines() if line.startswith("p")
    }
    c.require(len(ports) <= 1, "HALFYEAR_LIVE_API_LISTENER_NOT_UNIQUE")
    return next(iter(ports), None)


def _api_command(pid):
    cmd = subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "command="], encoding="utf-8", timeout=5
    )
    c.require(
        f"{PYTHON} {API} api --policy {POLICY} --report " in cmd
        and "--policy-loaded" in cmd,
        "HALFYEAR_LIVE_API_NOT_OWNER_PROCESS",
    )


def _stop(pid):
    if pid is None:
        return
    _api_command(pid)
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if _api_pid() is None:
            return
        time.sleep(0.1)
    raise ValueError("HALFYEAR_OLD_API_DID_NOT_STOP")


def _start(attempt, name):
    # The stack supplies the DB profile and all API artifact paths. The
    # standalone source-policy CLI intentionally inherits those settings.
    subprocess.run(
        [str(STACK), "start", "api"],
        cwd=ROOT,
        check=True,
        timeout=22,
        capture_output=True,
        env={
            key: value for key, value in os.environ.items()
            if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
        },
    )
    pid = int((ROOT / "logs/api.pid").read_text())
    for _ in range(40):
        if _api_pid() == pid:
            try:
                status = _request("health")
                c.require(
                    status["status"] == "ok"
                    and status["db"]
                    and status["schema_in_sync"],
                    "HALFYEAR_API_HEALTH_RESPONSE",
                )
                _api_command(pid)
                ArtifactStore(attempt).write_json(
                    f"{name}.json",
                    {"pid": pid, "launcher": "scripts/stack.sh start api", "healthy": True},
                )
                return pid
            except OSError:
                pass
        time.sleep(0.2)
    raise ValueError("HALFYEAR_NEW_API_DID_NOT_BECOME_HEALTHY")


def _atomic_bytes(path, content):
    c.regular(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".hurdle-release-", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            mode = path.stat().st_mode & 0o777
            os.chmod(temporary, mode)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _confirmed_live_snapshot(rid, expected):
    response = _request(f"races/{rid}/stable-forecast")
    c.require(
        response["status"] == "ready"
        and response["model_version"] == expected
        and len(response["horses"]) >= 3,
        "HALFYEAR_CURRENT_LIVE_FORECAST_CHANGED",
    )
    return [
        (
            row["horse_id"],
            row["horse_number"],
            row["win_probability"],
            row["top2_probability"],
            row["top3_probability"],
        )
        for row in response["horses"]
    ]


@contextmanager
def _wait_for_scheduler(path, *, wait_seconds=55):
    c.require(0 < wait_seconds <= 1200, "ANNUAL_DEPLOY_LOCK_WAIT_LIMIT")
    deadline = time.monotonic() + wait_seconds
    with ExitStack() as lease:
        while True:
            try:
                lease.enter_context(c.lock(path))
            except c.AutomationNotReady as error:
                if (
                    str(error) != "AUTOMATION_ALREADY_ACTIVE"
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.5)
            else:
                break
        yield


def activate(output, effective, *, wait_seconds=55):
    from horseracing_eval import stable_forecast as routes

    from . import stable_draw_idm_deploy as deployment
    from . import stable_obstacle_halfyear_release as engine

    store = ArtifactStore(output.resolve())
    preflight = c.sealed(
        c.read(store.path("publisher-preflight.json")), "preflight_sha"
    )
    release = c.sealed(c.read(engine.release_path(ROOT)), "release_sha")
    engine.verify_release(ROOT, release)
    settings, _, policy = c.load_settings(SETTINGS)
    scheduler_root = Path(settings["artifact_root"])
    marker = routes.artifact_root(ROOT) / "obstacle-halfyear-active.json"
    names = list(preflight["staged_code"])
    c.require(
        set(names) == set(deployment.UPDATED)
        and preflight["candidate_release_sha"] == release["release_sha"]
        and preflight["effective_date"] == effective.isoformat()
        and effective.isoformat() in policy["capture_only_dates"]
        and preflight["selector_today_effective_expiry_rollback_verified"]
        and preflight["odds_invariance_verified"]
        and preflight["missing_idm_field_fallback_verified"],
        "HALFYEAR_DEPLOY_PREFLIGHT_CHANGED",
    )
    with (
        _wait_for_scheduler(scheduler_root / "scheduler.lock", wait_seconds=wait_seconds),
        c.lock(marker.parent / "activation.lock"),
    ):
        now = datetime.now(UTC)
        today = now.astimezone(routes.JST).date()
        c.require(
            not marker.exists()
            and preflight["operating_entry_day"] == today.isoformat()
            and preflight["scheduler_settings_file_sha_before"] == c.file_sha(SETTINGS)
            and preflight["scheduler_settings_sha_before"] == settings["settings_sha"],
            "HALFYEAR_DEPLOY_LIVE_BASELINE_CHANGED",
        )
        parent = routes.obstacle_release_for(ROOT, today, now=now)
        c.require(
            parent["release_sha"] == preflight["parent_release_sha"]
            and parent["model_version"] == routes.OBSTACLE_COLLATERAL_MODEL,
            "HALFYEAR_DEPLOY_PARENT_CHANGED",
        )
        flat = routes.release_for(ROOT, effective, now=now)
        record = verification._marker(routes, release, parent, effective, now)
        rid = preflight["technical_race_ids"][0]
        before = _confirmed_live_snapshot(rid, parent["model_version"])
        pid = _api_pid()
        c.require(pid is not None, "HALFYEAR_LIVE_API_MISSING")
        _api_command(pid)
        saved_settings = SETTINGS.read_bytes()
        state_path = scheduler_root / today.isoformat() / "scheduler-state.json"
        previous_state = c.sealed(c.read(state_path), "state_sha")
        c.require(
            previous_state["settings_sha"] == settings["settings_sha"]
            and previous_state["day"] == today.isoformat(),
            "HALFYEAR_SCHEDULER_DAILY_BASELINE_CHANGED",
        )
        saved_state = state_path.read_bytes()
        settings_fields = {"code_hashes", "settings_sha"}
        code = {}
        for relative in names:
            expected = preflight["staged_code"][relative]
            destination = ROOT / relative
            staged = store.path(f"staged-code/{relative}")
            original = store.path(f"original-code/{relative}")
            c.require(
                c.file_sha(destination) == c.file_sha(original) == expected["before"]
                and c.file_sha(staged) == expected["after"],
                "HALFYEAR_DEPLOY_REPOSITORY_FILES_CHANGED",
            )
            code[destination] = (original.read_bytes(), staged.read_bytes())
        attempt = store.root / "attempts" / now.strftime("%Y%m%dT%H%M%S%fZ")
        attempt.mkdir(parents=True, mode=0o700)
        attempts = ArtifactStore(attempt)
        attempts.write_bytes("scheduler-state-before.json", saved_state)
        replaced = []
        created, api_stopped = False, False
        try:
            for destination, (_, staged) in code.items():
                _atomic_bytes(destination, staged)
                replaced.append(destination)
            settings_hash = deployment.repin(
                attempts, added=tuple(sorted(release["code_sha"]))
            )
            revised, _, _ = c.load_settings(SETTINGS)
            c.require(
                {k: v for k, v in revised.items() if k not in settings_fields}
                == {k: v for k, v in settings.items() if k not in settings_fields},
                "HALFYEAR_DEPLOY_SETTINGS_CHANGED_OUTSIDE_CODE_PINS",
            )
            new_state = c.seal(
                {**previous_state, "settings_sha": revised["settings_sha"]}, "state_sha"
            )
            c.write(state_path, new_state)
            c.require(
                c.sealed(c.read(state_path), "state_sha") == new_state
                and new_state["events"] == previous_state["events"],
                "HALFYEAR_DEPLOY_SCHEDULER_EVENTS_CHANGED",
            )
            _stop(pid)
            api_stopped = True
            new_pid = _start(attempt, "api-active")
            c.require(
                before == _confirmed_live_snapshot(rid, parent["model_version"]),
                "HALFYEAR_TODAY_LIVE_PROBABILITIES_CHANGED",
            )
            c.write(marker, record, immutable=True)
            created = True
            # A new process imports the just-installed selector, unlike this
            # activation process which still has the incumbent imports.
            routing = _new_process_routes(
                effective, date.fromisoformat(record["valid_until"])
            )
            c.require(
                routing
                == {
                    "today": parent["release_sha"],
                    "effective": record["release_sha"],
                    "expiry": parent["release_sha"],
                    "flat": flat["release_sha"],
                }
                and before == _confirmed_live_snapshot(rid, parent["model_version"]),
                "HALFYEAR_DEPLOY_ROUTES_OR_CURRENT_API_CHANGED",
            )
            return store.write_json(
                "activation-receipt.json",
                c.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "candidate_release_sha": release["release_sha"],
                        "parent_release_sha": parent["release_sha"],
                        "preflight_sha": preflight["preflight_sha"],
                        "marker_sha": record["active_sha"],
                        "marker_file_sha": c.file_sha(marker),
                        "scheduler_settings_file_sha": settings_hash,
                        "scheduler_state_before_sha": previous_state["state_sha"],
                        "scheduler_state_after_sha": new_state["state_sha"],
                        "scheduler_preserved_all_existing_events": True,
                        "routing": routing,
                        "api_before_pid": pid,
                        "api_after_pid": new_pid,
                        "today_api_forecast_identical": True,
                        "prior_api_qualified_race_id": rid,
                        "new_release_sandbox_api_verified": True,
                        "odds_for_expected_return_only": True,
                    },
                    "receipt_sha",
                ),
            )
        except BaseException:
            if created:
                marker.unlink()
            for destination in reversed(replaced):
                _atomic_bytes(destination, code[destination][0])
            if SETTINGS.read_bytes() != saved_settings:
                _atomic_bytes(SETTINGS, saved_settings)
            if state_path.read_bytes() != saved_state:
                _atomic_bytes(state_path, saved_state)
            listener = _api_pid()
            if api_stopped or listener != pid:
                _stop(listener)
                _start(attempt, "api-restored")
            c.require(
                before == _confirmed_live_snapshot(rid, parent["model_version"]),
                "HALFYEAR_ROLLBACK_LIVE_API_CHANGED",
            )
            raise


def _new_process_routes(effective, expiry):
    check = """
from datetime import UTC, date, datetime
import json, sys
from pathlib import Path
from horseracing_eval import stable_forecast as r
root = Path.cwd()
now = datetime.now(UTC)
today = now.astimezone(r.JST).date()
future, end = map(date.fromisoformat, sys.argv[1:])
print(json.dumps({
    "today": r.obstacle_release_for(root, today, now=now)["release_sha"],
    "effective": r.obstacle_release_for(root, future, now=now)["release_sha"],
    "expiry": r.obstacle_release_for(root, end, now=now)["release_sha"],
    "flat": r.release_for(root, future, now=now)["release_sha"],
}))
"""
    result = subprocess.check_output(
        [str(PYTHON), "-c", check, effective.isoformat(), expiry.isoformat()],
        cwd=ROOT,
        encoding="utf-8",
        timeout=10,
    )
    return json.loads(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=verification.OUT)
    parser.add_argument("--effective-date", type=date.fromisoformat, required=True)
    parser.add_argument("--scheduler-wait-seconds", type=int, default=55)
    arguments = parser.parse_args()
    print(
        activate(
            arguments.output,
            arguments.effective_date,
            wait_seconds=arguments.scheduler_wait_seconds,
        ),
        flush=True,
    )
