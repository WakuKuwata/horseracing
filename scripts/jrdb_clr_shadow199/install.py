"""Reviewable seven-path shadow cutover; apply requires a separate explicit GO.

Only the owned184 LaunchAgent is controlled. No fetching, business database,
prediction writes, API/worker restart, model adoption or training occurs here.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-shadow199"
ACTIVATION = ROOT / "config/source-exclusive-model180.json"
SETTINGS = ROOT / "config/jrdb-morning184.json"
SHADOW_CONFIG = ROOT / "config/jrdb-clr-shadow199.json"
LABEL = "jp.horseracing.jrdb-morning184"
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
SOURCES = (
    "training/src/horseracing_training/source_exclusive180/production.py",
    "scripts/source_exclusive180/service.py",
    "scripts/jrdb_morning184/pipeline.py",
    "scripts/jrdb_morning184/scheduler.py",
    "scripts/jrdb_morning184/history.py",
)
RUNTIME = tuple(
    ROOT / f"scripts/jrdb_clr_shadow199/{name}.py"
    for name in ("build", "capture", "score")
)
TARGETS = tuple(ROOT / p for p in SOURCES) + (ACTIVATION, SETTINGS)
TESTS = (
    "scripts/tests/test_jrdb_clr_shadow199_integration.py",
    "scripts/tests/test_source_exclusive180_service.py",
    "scripts/tests/test_jrdb_morning184_scheduler.py",
    "scripts/tests/test_jrdb_morning184_pipeline.py",
)
JST = ZoneInfo("Asia/Tokyo")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def seal(value, key):
    body = {k: v for k, v in value.items() if k != key}
    return {**body, key: digest(body)}


def read(path, key=None):
    def unique(pairs):
        result = {}
        for k, value in pairs:
            require(k not in result, "SHADOW199_DUPLICATE_JSON_KEY")
            result[k] = value
        return result

    value = json.loads(
        Path(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "SHADOW199_NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "SHADOW199_JSON_OBJECT_REQUIRED")
    if key:
        require(
            value[key] == digest({k: v for k, v in value.items() if k != key}),
            "SHADOW199_SEAL_CHANGED",
        )
    return value


def sha(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "SHADOW199_REGULAR_FILE_REQUIRED",
    )
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def descriptor(path):
    return {"path": str(Path(path).absolute()), "file_sha": sha(path)}


def private_bytes(path, raw):
    path = Path(path).absolute()
    require(
        path.is_relative_to(BASE)
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "SHADOW199_OWNED_NEW_OUTPUT_REQUIRED",
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def new_json(path, value):
    return private_bytes(
        path,
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        ).encode()
        + b"\n",
    )


def compose(activation, settings, changed, runtime, shadow):
    """Pure pin update: model metadata/weights and all clock schedules stay exact."""
    require(
        activation["activation_sha"]
        == seal(activation, "activation_sha")["activation_sha"]
        and settings["settings_sha"] == seal(settings, "settings_sha")["settings_sha"],
        "SHADOW199_BASE_SEAL_CHANGED",
    )
    require(
        activation["deployment_release"] == "source-adoption191"
        and settings["inference_code_hashes"] == activation["code_hashes"],
        "SHADOW199_CURRENT191_REQUIRED",
    )
    require(
        set(changed) == {str(ROOT / p) for p in SOURCES},
        "SHADOW199_EXACT_FIVE_SOURCE_CHANGES_REQUIRED",
    )
    require(
        set(runtime) == {str(p) for p in RUNTIME},
        "SHADOW199_EXACT_THREE_RUNTIME_PINS_REQUIRED",
    )
    new, automatic = copy.deepcopy(activation), copy.deepcopy(settings)
    for path, value in changed.items():
        require(
            path in new["code_hashes"] or path in automatic["code_hashes"],
            "SHADOW199_UNOWNED_SOURCE_PIN",
        )
        if path in new["code_hashes"]:
            new["code_hashes"][path] = value
        if path in automatic["code_hashes"]:
            automatic["code_hashes"][path] = value
    automatic["code_hashes"].update(runtime)
    automatic["inference_code_hashes"] = copy.deepcopy(new["code_hashes"])
    automatic["clr_shadow199"] = copy.deepcopy(shadow)
    new, automatic = seal(new, "activation_sha"), seal(automatic, "settings_sha")
    require(
        {k: v for k, v in new.items() if k not in ("activation_sha", "code_hashes")}
        == {
            k: v
            for k, v in activation.items()
            if k not in ("activation_sha", "code_hashes")
        },
        "SHADOW199_MODEL_ADOPTION_CHANGED",
    )
    excluded = ("settings_sha", "code_hashes", "inference_code_hashes", "clr_shadow199")
    require(
        {k: v for k, v in automatic.items() if k not in excluded}
        == {k: v for k, v in settings.items() if k not in excluded},
        "SHADOW199_SCHEDULE_OR_POLICY_CHANGED",
    )
    require(
        set(new["code_hashes"]) == set(activation["code_hashes"])
        and set(automatic["code_hashes"])
        == set(settings["code_hashes"]) | set(runtime),
        "SHADOW199_PIN_SCOPE_CHANGED",
    )
    return new, automatic


def prepare(shadow_config_path=SHADOW_CONFIG, *, out=None, staging_root=None):
    out = Path(out or BASE / "deployment/release-v1").absolute()
    staged = Path(staging_root or BASE / "deployment/staged").absolute()
    require(
        out.is_relative_to(BASE) and not out.exists(), "SHADOW199_NEW_RELEASE_REQUIRED"
    )
    require(
        staged.is_relative_to(BASE) and staged.is_dir(), "SHADOW199_STAGING_REQUIRED"
    )
    original, settings = (
        read(ACTIVATION, "activation_sha"),
        read(SETTINGS, "settings_sha"),
    )
    config = read(shadow_config_path, "config_sha")
    require(
        config["condition"] == "YEAR_END_RATE25"
        and config["automatic_adoption"] is False,
        "SHADOW199_CONFIG_SCOPE_CHANGED",
    )
    plist = plistlib.loads(PLIST.read_bytes())
    require(
        plist["Label"] == LABEL
        and plist["StartInterval"] == 60
        and plist["ProgramArguments"]
        == [
            str(ROOT / "live/.venv/bin/python"),
            "-m",
            "scripts.jrdb_morning184.scheduler",
            "--settings",
            str(SETTINGS),
            "--send",
        ],
        "SHADOW199_OWNED_PLIST_CHANGED",
    )
    before, after, changed = {}, {}, {}
    for path in TARGETS:
        backup = private_bytes(
            out / "before" / path.relative_to(ROOT), path.read_bytes()
        )
        before[str(path)] = {**descriptor(backup), "mode": path.stat().st_mode & 0o777}
    for relative in SOURCES:
        source = ROOT / relative
        candidate = staged / relative
        after_path = private_bytes(out / "after" / relative, candidate.read_bytes())
        changed[str(source)] = sha(after_path)
        after[str(source)] = {
            **descriptor(after_path),
            "mode": before[str(source)]["mode"],
        }
    runtime = {str(p): sha(p) for p in RUNTIME}
    shadow = {
        "config_path": str(Path(shadow_config_path).absolute()),
        "config_file_sha": sha(shadow_config_path),
    }
    new, automatic = compose(original, settings, changed, runtime, shadow)
    for path, value in ((ACTIVATION, new), (SETTINGS, automatic)):
        p = new_json(out / "after" / path.relative_to(ROOT), value)
        after[str(path)] = {**descriptor(p), "mode": before[str(path)]["mode"]}
    plist_copy = private_bytes(out / "original-agent.plist", PLIST.read_bytes())
    refs = {
        str(p): h
        for p, h in {**original["code_hashes"], **settings["code_hashes"]}.items()
    }
    require(all(sha(p) == h for p, h in refs.items()), "SHADOW199_OLD_RUNTIME_CHANGED")
    for path, item in before.items():
        require(
            sha(path) == item["file_sha"],
            "SHADOW199_BASELINE_CHANGED_DURING_PREPARATION",
        )
    plan = seal(
        {
            "status": "STAGED_NOT_INSTALLED",
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "release_root": str(out),
            "expected_next_meeting": next_meeting(original, dt.datetime.now(dt.UTC)),
            "targets": {p: {"before": before[p], "after": after[p]} for p in before},
            "original_plist": {
                **descriptor(plist_copy),
                "installed_path": str(PLIST),
                "installed_file_sha": sha(PLIST),
            },
            "runtime_files": runtime,
            "shadow_config": shadow,
            "scheduler_root": settings["artifact_root"],
            "policy": descriptor(settings["policy_path"]),
            "old_code_references": refs,
            "inference_pins": len(new["code_hashes"]),
            "automation_pins": len(automatic["code_hashes"]),
            "unchanged_model_weights_promotions_quality": True,
            "plist_bytes_unchanged": True,
            "owner_label": LABEL,
            "new_fits": 0,
            "HTTP": 0,
            "DB": 0,
            "helper": descriptor(__file__),
            "install_requires_explicit_ROOT_GO": True,
        },
        "plan_sha",
    )
    new_json(out / "deployment-plan.json", plan)
    return plan


def load_plan(path):
    plan = read(path, "plan_sha")
    require(
        plan["owner_label"] == LABEL
        and set(plan["targets"]) == {str(p) for p in TARGETS},
        "SHADOW199_PLAN_SCOPE_CHANGED",
    )
    require(
        sha(plan["helper"]["path"]) == plan["helper"]["file_sha"],
        "SHADOW199_HELPER_CHANGED",
    )
    for item in plan["targets"].values():
        for ref in item.values():
            require(
                sha(ref["path"]) == ref["file_sha"], "SHADOW199_RELEASE_BYTES_CHANGED"
            )
    require(
        sha(plan["original_plist"]["path"])
        == plan["original_plist"]["file_sha"]
        == sha(PLIST)
        == plan["original_plist"]["installed_file_sha"],
        "SHADOW199_ORIGINAL_PLIST_CHANGED",
    )
    require(
        all(sha(p) == h for p, h in plan["runtime_files"].items()),
        "SHADOW199_NEW_RUNTIME_CHANGED",
    )
    require(
        sha(plan["shadow_config"]["config_path"])
        == plan["shadow_config"]["config_file_sha"],
        "SHADOW199_CONFIG_CHANGED",
    )
    return plan


def off_meeting(plan, now):
    require(now.tzinfo is not None, "SHADOW199_AWARE_CLOCK_REQUIRED")
    old = read(plan["targets"][str(ACTIVATION)]["before"]["path"], "activation_sha")
    day = now.astimezone(JST).date().isoformat()
    calendar = old["official_calendar"]
    require(
        calendar["coverage_from"] <= day <= calendar["coverage_through"]
        and day not in calendar["venues_by_day"],
        "SHADOW199_OFF_MEETING_REQUIRED",
    )
    require(
        sha(plan["policy"]["path"]) == plan["policy"]["file_sha"],
        "SHADOW199_POLICY_CHANGED",
    )
    require(
        next_meeting(old, now) == plan["expected_next_meeting"],
        "SHADOW199_CALENDAR_ADVANCED_REPREPARE_REQUIRED",
    )
    return day


def next_meeting(activation, now):
    require(now.tzinfo is not None, "SHADOW199_AWARE_CLOCK_REQUIRED")
    day = now.astimezone(JST).date().isoformat()
    calendar = activation["official_calendar"]
    require(
        calendar["coverage_from"] <= day <= calendar["coverage_through"],
        "SHADOW199_CALENDAR_COVERAGE_REQUIRED",
    )
    days = sorted(x for x in calendar["venues_by_day"] if x > day)
    require(bool(days), "SHADOW199_NO_NEXT_VERIFIED_MEETING")
    return days[0]


def no_live_service_children():
    result = subprocess.run(
        ["/bin/ps", "-axo", "pid=,command="], capture_output=True, text=True, check=True
    )
    found = []
    for row in result.stdout.splitlines():
        if " -m scripts.source_exclusive180.service " in row:
            found.append(int(row.strip().split(None, 1)[0]))
    require(not found, "SHADOW199_NATIVE_SERVICE_CHILD_ACTIVE")


def owned_launchctl(action):
    require(action in {"bootout", "bootstrap"}, "SHADOW199_OWNED_ACTION_REQUIRED")
    domain = f"gui/{os.getuid()}"
    target = (
        ["/bin/launchctl", action, domain + "/" + LABEL]
        if action == "bootout"
        else ["/bin/launchctl", action, domain, str(PLIST)]
    )
    result = subprocess.run(target, capture_output=True, text=True, timeout=20)
    require(
        result.returncode == 0,
        "SHADOW199_OWNED_LAUNCHCTL_" + action.upper() + "_FAILED",
    )


def owned_loaded():
    result = subprocess.run(
        ["/bin/launchctl", "print", f"gui/{os.getuid()}/{LABEL}"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result.returncode == 0


def atomic_replace(path, source, mode):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".shadow199-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(Path(source).read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if Path(name).exists():
            Path(name).unlink()


def fresh_python(code, *, timeout=180, log_path=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join(
        str(ROOT / p)
        for p in (
            ".",
            "live/src",
            "training/src",
            "scrape/src",
            "features/src",
            "db/src",
            "eval/src",
            "probability/src",
            "betting/src",
            "serving/src",
            "ops/src",
            "api/src",
            "ingest/src",
        )
    )
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [str(ROOT / "live/.venv/bin/python"), "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if log_path is not None:
        private_bytes(log_path, (result.stdout + "\n" + result.stderr).encode())
    require(result.returncode == 0, "SHADOW199_OFFLINE_VALIDATION_FAILED")
    return json.loads(result.stdout.strip().splitlines()[-1])


def default_validation(plan, *, run_tests=True):
    if run_tests:
        # Same scripts/tests package: no mixed-project conftest collision.
        test_code = (
            "import pytest,json; code=pytest.main("
            + repr(list(TESTS) + ["-q"])
            + "); assert code==0; print(json.dumps({'targeted_tests':'PASS'}))"
        )
        tests = fresh_python(
            test_code, log_path=Path(plan["release_root"]) / "targeted-tests.log"
        )
    else:
        tests = {"targeted_tests": "SKIPPED_BY_EXPLICIT_CALLER"}
    code = """import json,datetime as dt
from pathlib import Path
from scripts.jrdb_morning184 import common as C,pipeline,history
from scripts.jrdb_clr_shadow199.build import load_config
from horseracing_training.source_exclusive180.production import load_native_production
s,c,p=C.load_settings(Path('config/jrdb-morning184.json'))
shadow=load_config(s['clr_shadow199']['config_path'])
zone=dt.timezone(dt.timedelta(hours=9))
today=dt.datetime.now(zone).date()
nextday=min(dt.date.fromisoformat(x) for x in c['official_calendar']['venues_by_day'] if dt.date.fromisoformat(x)>today)
sim=dt.datetime.combine(nextday,dt.time(7),zone)
pipeline.NativeBackend().preflight(s,nextday,lambda:sim)
context=history._context(s,nextday)
assert not context[-1]
def forbidden(*args,**kwargs): raise AssertionError('OFFLINE_RESULTS_CALL_FORBIDDEN')
h=history.ensure_history(s,nextday,Path(s['artifact_root'])/'offline-history199-check',lambda:sim,results_runner=forbidden)
assert h['status']=='UNCHANGED' and h['requests_sent']==0 and h['config_changed'] is False
prod=load_native_production(c['registration_path'],expected_registration_file_sha=c['registration_file_sha'],quality_path=c['quality_path'],expected_quality_file_sha=c['quality_file_sha'],activation=c,expected_activation_sha=C.digest(c))
assert len(prod.heads['winCLR'])==len(prod.heads['win112'])==15
print(json.dumps({'status':'OFFLINE_VALIDATION_PASS','model_objects':sum(len(x) for x in prod.heads.values()),'history_status':h['status'],'history_requests_sent':h['requests_sent'],'next_meeting_preflight_simulated_day':nextday.isoformat(),'actual_future_prediction_observed':False,'inference_pins':len(c['code_hashes']),'automation_pins':len(s['code_hashes']),'shadow_condition':shadow['condition'],'HTTP':0,'DB':0}))
"""
    result = {
        **tests,
        **fresh_python(
            code, log_path=Path(plan["release_root"]) / "offline-validation.log"
        ),
    }
    result["logs"] = [
        descriptor(p)
        for p in (
            Path(plan["release_root"]) / "targeted-tests.log",
            Path(plan["release_root"]) / "offline-validation.log",
        )
        if p.exists()
    ]
    return result


def verify_waiting(plan, *, timeout=70, not_before=None):
    path = Path(plan["scheduler_root"]) / "latest.json"
    begun = time.time() if not_before is None else not_before
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and path.stat().st_mtime >= begun:
            value = read(path, "status_sha")
            if value.get("status") == "WAITING_NEXT_MEETING":
                require(
                    value.get("requests_sent_by_tick") == 0,
                    "SHADOW199_OFFDAY_REQUESTS_OBSERVED",
                )
                require(
                    not value.get("actual_liveCLR_prediction_observed", False),
                    "SHADOW199_UNEXPECTED_PREDICTION",
                )
                require(
                    value["next_meeting"] == plan["expected_next_meeting"],
                    "SHADOW199_NEXT_MEETING_DIFFERS",
                )
                result = subprocess.run(
                    ["/bin/launchctl", "print", f"gui/{os.getuid()}/{LABEL}"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                require(result.returncode == 0, "SHADOW199_AGENT_NOT_LOADED")
                lines = [line.strip() for line in result.stdout.splitlines()]
                state = next(
                    (line for line in lines if line.startswith("state = ")), None
                )
                exit_line = next(
                    (line for line in lines if line.startswith("last exit code = ")),
                    None,
                )
                # latest.json is written before the scheduler returns. A fresh
                # summary proves the tick ran, while only launchd's stopped
                # state and explicit zero exit prove that it finished cleanly.
                if state == "state = not running" and exit_line is not None:
                    require(
                        exit_line == "last exit code = 0",
                        "SHADOW199_AGENT_EXIT_NOT_ZERO",
                    )
                    return {
                        "status": "WAITING_NEXT_MEETING",
                        "next_meeting": value["next_meeting"],
                        "requests_sent": 0,
                        "status_file_sha": sha(path),
                        "shadow_prediction_observed": False,
                        "owned_agent_loaded": True,
                        "last_exit_code": 0,
                        "fresh_summary_after_bootstrap": True,
                        "owned_agent_state": "not running",
                    }
        time.sleep(0.25)
    raise ValueError("SHADOW199_BOOTSTRAP_STATUS_NOT_OBSERVED")


def _restore(plan):
    for path, item in plan["targets"].items():
        require(
            sha(path) in {item["before"]["file_sha"], item["after"]["file_sha"]},
            "SHADOW199_UNKNOWN_BYTES_REFUSE_ROLLBACK",
        )
    for path, item in plan["targets"].items():
        atomic_replace(path, item["before"]["path"], item["before"]["mode"])
    require(
        all(sha(p) == x["before"]["file_sha"] for p, x in plan["targets"].items()),
        "SHADOW199_ROLLBACK_BYTES_DIFFER",
    )


def apply(
    plan_path, *, validator=None, run_tests=True, clock=lambda: dt.datetime.now(dt.UTC)
):
    """Concrete install, only after review and explicit ROOT GO; automatic rollback."""
    plan = load_plan(plan_path)
    out = Path(plan_path).absolute().parent
    require(
        not (out / "apply-result.json").exists(), "SHADOW199_APPLY_ALREADY_RECORDED"
    )
    day = off_meeting(plan, clock())
    no_live_service_children()
    require(
        all(sha(p) == x["before"]["file_sha"] for p, x in plan["targets"].items()),
        "SHADOW199_PREINSTALL_BYTES_CHANGED",
    )
    require(
        all(sha(p) == h for p, h in plan["old_code_references"].items()),
        "SHADOW199_PREINSTALL_RUNTIME_CHANGED",
    )
    lockpath = Path(plan["scheduler_root"]) / "scheduler.lock"
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    stopped = False
    installed = False
    try:
        with lockpath.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owned_launchctl("bootout")
            stopped = True
            no_live_service_children()
            for path, item in plan["targets"].items():
                atomic_replace(path, item["after"]["path"], item["after"]["mode"])
            installed = True
            validation = (
                validator(plan)
                if validator
                else default_validation(plan, run_tests=run_tests)
            )
            require(
                isinstance(validation, dict)
                and validation.get("status") in {"PASS", "OFFLINE_VALIDATION_PASS"},
                "SHADOW199_VALIDATION_NOT_PASS",
            )
            require(
                all(
                    sha(p) == x["after"]["file_sha"] for p, x in plan["targets"].items()
                ),
                "SHADOW199_INSTALLED_BYTES_CHANGED",
            )
            require(
                sha(PLIST) == plan["original_plist"]["installed_file_sha"],
                "SHADOW199_PLIST_CHANGED",
            )
        bootstrap_at = time.time()
        owned_launchctl("bootstrap")
        stopped = False
        waiting = verify_waiting(plan, not_before=bootstrap_at)
        result = seal(
            {
                "status": "INSTALLED_SHADOW_ONLY",
                "day": day,
                "validation": validation,
                "runtime": waiting,
                "plan": descriptor(plan_path),
                "helper": descriptor(__file__),
                "existing_path_mutations": len(TARGETS),
                "model_weights_changed": False,
                "plist_bytes_changed": False,
                "API_or_worker_restarted": False,
                "HTTP": 0,
                "DB": 0,
                "new_fits": 0,
            },
            "install_sha",
        )
        new_json(out / "apply-result.json", result)
        return result
    except BaseException as error:
        rollback_state = "NOT_NEEDED"
        try:
            if installed or stopped:
                # Stop only this label, including a partially successful bootstrap.
                if owned_loaded():
                    owned_launchctl("bootout")
                    stopped = True
                with lockpath.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    _restore(plan)
                owned_launchctl("bootstrap")
                stopped = False
                rollback_state = "ORIGINAL_SEVEN_PATHS_RESTORED"
        except BaseException:
            rollback_state = "FAILED_REQUIRES_ROOT_REVIEW"
        result = seal(
            {
                "status": "FAILED_ROLLBACK_RECORDED",
                "error_type": type(error).__name__,
                "rollback": rollback_state,
                "plan": descriptor(plan_path),
                "new_fits": 0,
                "HTTP": 0,
                "DB": 0,
                "automatic_retry": False,
            },
            "install_sha",
        )
        new_json(out / "apply-result.json", result)
        raise


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_cli = sub.add_parser("prepare")
    prepare_cli.add_argument("--shadow-config", type=Path, default=SHADOW_CONFIG)
    prepare_cli.add_argument("--out", type=Path)
    apply_cli = sub.add_parser("apply")
    apply_cli.add_argument("--plan", type=Path, required=True)
    apply_cli.add_argument("--root-deployment-go", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.shadow_config, out=args.out)
    else:
        require(args.root_deployment_go, "SHADOW199_EXPLICIT_GO_REQUIRED")
        result = apply(args.plan)
    print(json.dumps({"status": result["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
