"""Prepare and install the native morning LaunchAgent, with exact rollback.

Only the two named horseracing labels are ever queried or changed. Credentials
are read by the native runtime later; they are never placed in a plist or audit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import plistlib
import re
import stat
import subprocess
import tempfile
from pathlib import Path

from . import common as C

LABEL = "jp.horseracing.jrdb-morning184"
OLD_LABEL = "jp.horseracing.forecast-adoption-20261107"
LEGACY_MODULE = "scripts.roi_explore.forecast_adoption_20261107.scheduler"
SCHEDULER_MODULE = "scripts.jrdb_morning184.scheduler"
THREAD_ENV = {
    key: "1"
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
}
ANCHOR_RELATIVE = "artifacts/jrdb-feature-cycle179/operations/forward-preparation-20261115/index-evidence/approval-anchor.json"
ANCHOR_SHA = "33ca0862f3ae40e3eb9ed16c2a4f3d0b47f3759c96d2236f0aa35397fe9c4304"


def _atomic(path, raw, mode):
    path = Path(path).absolute()
    C.require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "LAUNCH_AGENT_OUTPUT_SYMLINK",
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=".morning184-agent-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def _raw_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _record(out, filename, value):
    path = C.write(Path(out).absolute() / filename, C.seal(value, "audit_sha"), immutable=True)
    return C.read(path), path


def prepare(settings_path, *, out, root=None, clock=lambda: dt.datetime.now(dt.UTC)):
    """Write new sealed settings and a reviewable plist plan; no launchctl call."""
    from horseracing_eval import source_exclusive180 as native

    root = Path(root or C.ROOT).absolute()
    C.require(root == C.ROOT, "AUTOMATION_OWNER_ROOT_DIFFERS")
    settings_path = Path(settings_path).absolute()
    C.require(
        settings_path.is_relative_to(root / "config"),
        "AUTOMATION_SETTINGS_PATH_INVALID",
    )
    config_path, policy_path = (
        root / "config/source-exclusive-model180.json",
        root / "config/source-operations.json",
    )
    config = C.sealed(C.read(config_path), "activation_sha")
    policy = native.load_policy(policy_path)
    C.require(
        native.source_only_mode(policy)
        and len(config.get("code_hashes", {})) >= 48
        and config.get("status") == "ACTIVE"
        and config.get("deployment_release") in {"source-adoption183", "source-adoption187", "source-adoption191"},
        "AUTOMATION_NATIVE183_RELEASE_REQUIRED",
    )
    source_paths = set((root / "scripts/jrdb_morning184").glob("*.py"))
    required = {
        "common.py",
        "collector.py",
        "history.py",
        "pipeline.py",
        "scheduler.py",
        "install.py",
    }
    C.require(
        required <= {p.name for p in source_paths},
        "AUTOMATION_COMPONENT_SOURCE_MISSING",
    )
    source_paths.update(
        root / name
        for name in (
            "scrape/src/horseracing_scrape/jrdb/request_gate.py",
            "scrape/src/horseracing_scrape/jrdb/fetch.py",
            "scrape/src/horseracing_scrape/jrdb/research179/collector.py",
            "scripts/jrdb179_forward/capture.py",
            "scripts/source_exclusive180/history.py",
            "scripts/source_exclusive180/calendar.py",
            "scrape/src/horseracing_scrape/jra/fetch.py",
            "scrape/src/horseracing_scrape/jra/policy.py",
            "scrape/src/horseracing_scrape/jra/navigate.py",
            "scrape/src/horseracing_scrape/jra/parse/changes.py",
            "scrape/src/horseracing_scrape/jra/parse/results.py",
            "scrape/src/horseracing_scrape/robots_cache.py",
        )
    )
    if config.get("jrdb_b50_adoption") is not None:
        from scripts.jrdb_production187.past import required_code_paths

        source_paths.update(Path(p) for p in required_code_paths())
        source_paths.update((root / "scripts/jrdb_production187").glob("*.py"))
        source_paths.add(root / "eval/src/horseracing_eval/jrdb_production187.py")
    if config.get("jrdb_clr_adoption") is not None:
        from scripts.jrdb_production191.relative import required_code_paths

        source_paths.update(Path(p) for p in required_code_paths())
        source_paths.update((root / "scripts/jrdb_production191").glob("*.py"))
        source_paths.add(root / "eval/src/horseracing_eval/jrdb_production191.py")
    anchor = root / ANCHOR_RELATIVE
    C.require(C.file_sha(anchor) == ANCHOR_SHA, "AUTOMATION_PUBLIC_ANCHOR_CHANGED")
    previous = C.sealed(C.read(settings_path), "settings_sha") if settings_path.exists() else None
    offsets = [60, 30, 15, 5]
    if config.get("jrdb_sk_adoption") is not None and config.get("sk_time_blend_policy") is not None:
        offsets.insert(0, C.EARLY_PREDICTION_OFFSET)
    value = {
        "schema_version": C.VERSION,
        "owner_root": str(root),
        "enabled": True,
        "authorization": C.CLR_AUTHORIZATION if config.get("jrdb_clr_adoption") is not None
        else C.B50_AUTHORIZATION if config.get("jrdb_b50_adoption") is not None
        else C.AUTHORIZATION,
        "year": 2026,
        "expires": "2026-12-31",
        "prepared_at": previous["prepared_at"] if previous else clock().isoformat(),
        "policy_path": str(policy_path),
        "policy_file_sha": C.file_sha(policy_path),
        "model_config_path": str(config_path),
        "database_profile": str(root / "artifacts/source-exclusive180/private/operations.env"),
        "artifact_root": str(root / "artifacts/jrdb-morning184/runs"),
        "anchor_path": str(anchor),
        "anchor_file_sha": ANCHOR_SHA,
        "public_cas_root": str(root / "artifacts/jrdb-feature-cycle179"),
        "inference_code_hashes": config["code_hashes"],
        "model_registration_sha": config["registration_sha"],
        "promotion_file_sha": config["jrdb112_adoption"]["promotion_file_sha"],
        "quality_file_sha": config["quality_file_sha"],
        "calendar_file_sha": config["official_calendar_file_sha"],
        "source_contract_version": config["source_contract_version"],
        "source_contract_sha": config["source_contract_sha"],
        "code_hashes": {str(p): C.file_sha(p) for p in sorted(source_paths)},
        "capture_slots": ["07:30", "08:00", "08:30", "08:45"],
        "capture_deadline": "08:55",
        "prediction_offsets_minutes": offsets,
        "results_offsets_minutes": [15, 45],
    }
    if config.get("jrdb_b50_adoption") is not None:
        value.update(
            b50_enabled=True,
            b50_promotion_file_sha=config["jrdb_b50_adoption"]["promotion_file_sha"],
            past_base_bundle_file_sha=config["past_base_bundle"]["file_sha"],
        )
    if config.get("jrdb_clr_adoption") is not None:
        from scripts.jrdb_production191 import relative

        C.require(config.get("relative_schema_sha") == relative.SCHEMA_SHA, "AUTOMATION_CLR_SCHEMA_CHANGED")
        value.update(clr_enabled=True,
                     clr_promotion_file_sha=config["jrdb_clr_adoption"]["promotion_file_sha"],
                     relative_schema_sha=relative.SCHEMA_SHA)
    value = C.seal(value, "settings_sha")
    C.write(settings_path, value, immutable=True)
    C.load_settings(settings_path)
    document = plist_document(value, settings_path)
    planned = _atomic(
        Path(out) / "planned-agent.plist",
        plistlib.dumps(document, sort_keys=True),
        0o600,
    )
    result, audit_path = _record(
        out,
        "prepare.json",
        {
            "status": "PREPARED",
            "settings_path": str(settings_path),
            "settings_file_sha": C.file_sha(settings_path),
            "planned_plist_path": str(planned),
            "planned_plist_file_sha": C.file_sha(planned),
            "label": LABEL,
            "replaces_label": OLD_LABEL,
            "launchctl_calls": 0,
            "credentials_stored": False,
        },
    )
    return result, audit_path


def plist_document(settings, settings_path):
    root = Path(settings["owner_root"])
    logs = root / "artifacts/jrdb-morning184/launchd"
    return {
        "Label": LABEL,
        "ProgramArguments": [
            str(root / "live/.venv/bin/python"),
            "-m",
            SCHEDULER_MODULE,
            "--settings",
            str(Path(settings_path).absolute()),
            "--send",
        ],
        "WorkingDirectory": str(root),
        "StartInterval": 60,
        "RunAtLoad": True,
        "Umask": 0o077,
        "EnvironmentVariables": dict(THREAD_ENV),
        "StandardOutPath": str(logs / "stdout.log"),
        "StandardErrorPath": str(logs / "stderr.log"),
    }


def _runner(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=20)


def _invoke(runner, args):
    try:
        return runner(["/bin/launchctl", *args])
    except Exception:
        raise C.AutomationNotReady("LAUNCHCTL_EXECUTION_UNCONFIRMED") from None


def _loaded(label, runner, uid):
    response = _invoke(runner, ["print", f"gui/{uid}/{label}"])
    text = response.stdout or ""
    if response.returncode:
        absent = (text + (response.stderr or "")).lower()
        C.require(
            any(
                fragment in absent
                for fragment in (
                    "could not find service",
                    "could not find specified service",
                    "service not found",
                )
            ),
            "LAUNCHCTL_STATUS_UNCONFIRMED",
        )
        return {"loaded": False, "label": label}
    C.require(
        text.lstrip().startswith(f"gui/{uid}/{label} = {{"),
        "LAUNCHCTL_DOMAIN_OR_LABEL_DIFFERS",
    )
    args = re.search(r"^\s*arguments = \{\s*\n(.*?)^\s*\}", text, flags=re.M | re.S)
    path = re.search(r"^\s*path = (.+)$", text, flags=re.M)
    program = re.search(r"^\s*program = (.+)$", text, flags=re.M)
    C.require(
        args is not None and path is not None and program is not None,
        "LAUNCHCTL_PROGRAM_NOT_VERIFIED",
    )
    last = re.search(r"^\s*last exit code = (-?[0-9]+)$", text, flags=re.M)
    return {
        "loaded": True,
        "label": label,
        "path": path.group(1).strip(),
        "program": program.group(1).strip(),
        "arguments": [line.strip() for line in args.group(1).splitlines() if line.strip()],
        "last_exit_code": int(last.group(1)) if last else None,
    }


def _owned(state, path, arguments):
    if state["loaded"]:
        C.require(
            state.get("path") == str(path)
            and state.get("arguments") == arguments
            and state.get("program") == arguments[0],
            "LAUNCH_AGENT_LOADED_CONFIG_DIFFERS",
        )


def _target_directory(launch_agents_dir):
    path = Path(launch_agents_dir or Path.home() / "Library/LaunchAgents").absolute()
    C.require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "LAUNCH_AGENT_DIRECTORY_SYMLINK",
    )
    return path


def _backup(path, destination, state):
    result = {**state, "original_path": str(path), "had_file": path.exists()}
    if path.exists():
        info = path.lstat()
        C.require(
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid(),
            "LAUNCH_AGENT_FILE_NOT_OWNED",
        )
        raw = path.read_bytes()
        _atomic(destination, raw, 0o600)
        result.update(
            backup_path=str(destination),
            file_sha=_raw_sha(raw),
            mode=stat.S_IMODE(info.st_mode),
        )
    return result


def _check_old(path, root):
    expected = [str(root / "training/.venv/bin/python"), "-m", LEGACY_MODULE]
    if path.exists():
        C.regular(path)
        value = plistlib.loads(path.read_bytes())
        C.require(
            value.get("Label") == OLD_LABEL and value.get("ProgramArguments") == expected,
            "OLD_LAUNCH_AGENT_NOT_RECOGNIZED",
        )
    return expected


def _command(runner, args):
    C.require(_invoke(runner, args).returncode == 0, "LAUNCHCTL_MUTATION_FAILED")


def _restore(before, runner):
    uid = before["uid"]
    for key in ("new", "old"):
        item = before[key]
        if item["had_file"]:
            C.require(
                C.file_sha(item["backup_path"]) == item["file_sha"]
                and type(item["mode"]) is int
                and 0 <= item["mode"] <= 0o777,
                "LAUNCH_AGENT_BACKUP_CHANGED",
            )
        path = Path(item["original_path"])
        C.require(not path.is_symlink(), "LAUNCH_AGENT_CONCURRENT_FILE_CHANGE")
        if path.exists():
            allowed = {item.get("file_sha")}
            if key == "new":
                allowed.add(before["new_plist_file_sha"])
            C.require(C.file_sha(path) in allowed, "LAUNCH_AGENT_CONCURRENT_FILE_CHANGE")
    # Exact approved arguments protect unrelated labels and replacement configurations.
    for key in ("new", "old"):
        item = before[key]
        path = Path(item["original_path"])
        current = _loaded(item["label"], runner, uid)
        _owned(current, path, item["expected_arguments"])
        if current["loaded"]:
            _command(runner, ["bootout", f"gui/{uid}/{item['label']}"])
        if path.exists():
            C.regular(path)
            allowed = (
                {item.get("file_sha"), before["new_plist_file_sha"]}
                if key == "new"
                else {item.get("file_sha")}
            )
            C.require(C.file_sha(path) in allowed, "LAUNCH_AGENT_CONCURRENT_FILE_CHANGE")
        if item["had_file"]:
            raw = C.regular(item["backup_path"]).read_bytes()
            C.require(_raw_sha(raw) == item["file_sha"], "LAUNCH_AGENT_BACKUP_CHANGED")
            _atomic(path, raw, item["mode"])
        elif path.exists():
            path.unlink()
        if item["loaded"]:
            C.require(path.is_file(), "LAUNCH_AGENT_ROLLBACK_FILE_REQUIRED")
            _command(runner, ["bootstrap", f"gui/{uid}", str(path)])
        restored = _loaded(item["label"], runner, uid)
        C.require(restored["loaded"] == item["loaded"], "LAUNCH_AGENT_ROLLBACK_STATE_DIFFERS")
        _owned(restored, path, item["expected_arguments"])
        C.require(path.exists() == item["had_file"], "LAUNCH_AGENT_ROLLBACK_FILE_DIFFERS")
        if path.exists():
            C.require(
                C.file_sha(path) == item["file_sha"]
                and stat.S_IMODE(path.stat().st_mode) == item["mode"],
                "LAUNCH_AGENT_ROLLBACK_BYTES_OR_MODE_DIFFERS",
            )


def install(settings_path, *, out, apply=False, launch_agents_dir=None, command_runner=_runner):
    settings, _, _ = C.load_settings(settings_path)
    root = Path(settings["owner_root"])
    C.require(
        Path(settings_path).absolute().is_relative_to(root / "config"),
        "AUTOMATION_SETTINGS_PATH_INVALID",
    )
    folder = _target_directory(launch_agents_dir)
    new_path, old_path = folder / (LABEL + ".plist"), folder / (OLD_LABEL + ".plist")
    C.require(
        not new_path.is_symlink() and not old_path.is_symlink(),
        "LAUNCH_AGENT_FILE_SYMLINK",
    )
    desired = plist_document(settings, settings_path)
    raw = plistlib.dumps(desired, sort_keys=True)
    uid = os.getuid()
    new, old = (
        _loaded(LABEL, command_runner, uid),
        _loaded(OLD_LABEL, command_runner, uid),
    )
    _owned(new, new_path, desired["ProgramArguments"])
    old_arguments = _check_old(old_path, root)
    _owned(old, old_path, old_arguments)
    C.require(not old["loaded"] or old_path.exists(), "OLD_AGENT_FILE_REQUIRED_FOR_ROLLBACK")
    C.require(not new["loaded"] or new_path.exists(), "NEW_AGENT_FILE_REQUIRED_FOR_ROLLBACK")
    if new_path.exists():
        C.require(
            C.regular(new_path).read_bytes() == raw,
            "NEW_LAUNCH_AGENT_PREEXISTING_FILE_DIFFERS",
        )
    plan = {
        "status": "PLAN_ONLY",
        "label": LABEL,
        "old_label": OLD_LABEL,
        "settings_path": str(Path(settings_path).absolute()),
        "settings_file_sha": C.file_sha(settings_path),
        "new_plist_path": str(new_path),
        "new_plist_file_sha": _raw_sha(raw),
        "old_loaded": old["loaded"],
        "new_loaded": new["loaded"],
        "credentials_stored": False,
    }
    if not apply:
        return _record(out, "plan.json", plan)
    out = Path(out).absolute()
    with C.lock(root / "artifacts/jrdb-morning184/installation.lock"):
        new, old = (
            _loaded(LABEL, command_runner, uid),
            _loaded(OLD_LABEL, command_runner, uid),
        )
        _owned(new, new_path, desired["ProgramArguments"])
        old_arguments = _check_old(old_path, root)
        _owned(old, old_path, old_arguments)
        C.require(
            not old["loaded"] or old_path.exists(),
            "OLD_AGENT_FILE_REQUIRED_FOR_ROLLBACK",
        )
        C.require(
            not new["loaded"] or new_path.exists(),
            "NEW_AGENT_FILE_REQUIRED_FOR_ROLLBACK",
        )
        if new_path.exists():
            C.require(
                C.regular(new_path).read_bytes() == raw,
                "NEW_LAUNCH_AGENT_PREEXISTING_FILE_DIFFERS",
            )
        if new["loaded"] and not old["loaded"] and not old_path.exists():
            existing_audit = out / "install.json"
            if existing_audit.exists():
                previous = C.sealed(C.read(existing_audit), "audit_sha")
                C.require(
                    previous.get("new_plist_file_sha") == _raw_sha(raw)
                    and previous.get("settings_file_sha") == C.file_sha(settings_path),
                    "LAUNCH_AGENT_EXISTING_AUDIT_DIFFERS",
                )
                return previous, existing_audit
            return _record(out, "install.json", {**plan, "status": "ALREADY_INSTALLED"})
        before = {
            "uid": uid,
            "settings_path": str(Path(settings_path).absolute()),
            "owner_root": str(root),
            "launch_agents_dir": str(folder),
            "settings_file_sha": C.file_sha(settings_path),
            "new_plist_file_sha": _raw_sha(raw),
        }
        before["new"] = {
            **_backup(new_path, out / "backup/new.plist", new),
            "expected_arguments": desired["ProgramArguments"],
        }
        before["old"] = {
            **_backup(old_path, out / "backup/old.plist", old),
            "expected_arguments": old_arguments,
        }
        before_path = C.write(out / "before.json", C.seal(before, "before_sha"), immutable=True)
        try:
            if old["loaded"]:
                _command(command_runner, ["bootout", f"gui/{uid}/{OLD_LABEL}"])
                C.require(
                    not _loaded(OLD_LABEL, command_runner, uid)["loaded"],
                    "OLD_AGENT_STILL_LOADED",
                )
            if old_path.exists():
                C.require(
                    C.file_sha(old_path) == before["old"]["file_sha"],
                    "OLD_AGENT_CHANGED_BEFORE_REMOVE",
                )
                old_path.unlink()
            for key in ("StandardOutPath", "StandardErrorPath"):
                log = Path(desired[key])
                log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                C.require(not log.is_symlink(), "LAUNCH_AGENT_LOG_SYMLINK")
                descriptor = os.open(
                    log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
                )
                os.close(descriptor)
                os.chmod(log, 0o600)
            C.require(
                new_path.exists() == before["new"]["had_file"],
                "NEW_AGENT_CHANGED_BEFORE_INSTALL",
            )
            if new_path.exists():
                C.require(
                    C.file_sha(new_path) == before["new"]["file_sha"],
                    "NEW_AGENT_CHANGED_BEFORE_INSTALL",
                )
            _atomic(new_path, raw, 0o600)
            C.load_settings(settings_path)
            if not new["loaded"]:
                _command(command_runner, ["bootstrap", f"gui/{uid}", str(new_path)])
            installed = _loaded(LABEL, command_runner, uid)
            C.require(installed["loaded"], "NEW_AGENT_NOT_LOADED")
            _owned(installed, new_path, desired["ProgramArguments"])
            C.require(
                installed.get("last_exit_code") in (None, 0),
                "NEW_AGENT_LAST_EXIT_NOT_ZERO",
            )
            C.require(
                not _loaded(OLD_LABEL, command_runner, uid)["loaded"],
                "OLD_AGENT_STILL_LOADED",
            )
        except Exception as error:
            try:
                _restore(before, command_runner)
            except Exception:
                _record(
                    out,
                    "failure.json",
                    {
                        "status": "INSTALL_FAILED_ROLLBACK_INCOMPLETE",
                        "before_path": str(before_path),
                        "reason": C.safe_reason(error),
                    },
                )
                raise C.AutomationNotReady("LAUNCH_AGENT_INSTALL_ROLLBACK_FAILED") from None
            _record(
                out,
                "failure.json",
                {
                    "status": "INSTALL_FAILED_ROLLED_BACK",
                    "before_path": str(before_path),
                    "reason": C.safe_reason(error),
                },
            )
            raise C.AutomationNotReady("LAUNCH_AGENT_INSTALL_FAILED_ROLLED_BACK") from None
        return _record(
            out,
            "install.json",
            {
                **plan,
                "status": "INSTALLED",
                "before_path": str(before_path),
                "before_file_sha": C.file_sha(before_path),
                "new_loaded": True,
                "old_loaded": False,
            },
        )


def rollback(audit_path, *, out, apply=False, launch_agents_dir=None, command_runner=_runner):
    audit = C.sealed(C.read(audit_path), "audit_sha")
    C.require(audit.get("status") == "INSTALLED", "LAUNCH_AGENT_INSTALLED_AUDIT_REQUIRED")
    before_path = C.regular(audit["before_path"])
    C.require(
        C.file_sha(before_path) == audit["before_file_sha"],
        "LAUNCH_AGENT_BEFORE_RECORD_CHANGED",
    )
    before = C.sealed(C.read(before_path), "before_sha")
    C.require(before["uid"] == os.getuid(), "LAUNCH_AGENT_ROLLBACK_OWNER_DIFFERS")
    folder = _target_directory(launch_agents_dir)
    root = C.ROOT
    C.require(
        before.get("owner_root") == str(root)
        and before.get("launch_agents_dir") == str(folder)
        and before["new"]["label"] == LABEL
        and before["old"]["label"] == OLD_LABEL
        and before["new"]["original_path"] == str(folder / (LABEL + ".plist"))
        and before["old"]["original_path"] == str(folder / (OLD_LABEL + ".plist"))
        and Path(before["settings_path"]).is_relative_to(root / "config"),
        "LAUNCH_AGENT_ROLLBACK_SCOPE_DIFFERS",
    )
    expected_new = [
        str(root / "live/.venv/bin/python"),
        "-m",
        SCHEDULER_MODULE,
        "--settings",
        before["settings_path"],
        "--send",
    ]
    C.require(
        before["new"]["expected_arguments"] == expected_new
        and before["old"]["expected_arguments"]
        == [str(root / "training/.venv/bin/python"), "-m", LEGACY_MODULE],
        "LAUNCH_AGENT_ROLLBACK_ARGUMENTS_DIFFERS",
    )
    if apply:
        with C.lock(C.ROOT / "artifacts/jrdb-morning184/installation.lock"):
            _restore(before, command_runner)
    return _record(
        out,
        "rollback.json",
        {
            "status": "ROLLED_BACK" if apply else "ROLLBACK_PLAN",
            "installed_audit_path": str(Path(audit_path).absolute()),
            "new_loaded": before["new"]["loaded"],
            "old_loaded": before["old"]["loaded"],
        },
    )


def status(settings_path, *, launch_agents_dir=None, command_runner=_runner):
    settings, _, _ = C.load_settings(settings_path)
    folder, uid = _target_directory(launch_agents_dir), os.getuid()
    value = plist_document(settings, settings_path)
    new = _loaded(LABEL, command_runner, uid)
    old = _loaded(OLD_LABEL, command_runner, uid)
    _owned(new, folder / (LABEL + ".plist"), value["ProgramArguments"])
    path = folder / (LABEL + ".plist")
    matches = path.is_file() and C.regular(path).read_bytes() == plistlib.dumps(
        value, sort_keys=True
    )
    return {
        "status": "INSTALLED"
        if new["loaded"]
        and not old["loaded"]
        and matches
        and not (folder / (OLD_LABEL + ".plist")).exists()
        else "NOT_INSTALLED",
        "label": LABEL,
        "new_loaded": new["loaded"],
        "old_loaded": old["loaded"],
        "configuration_matches": matches,
        "last_exit_code": new.get("last_exit_code"),
        "credentials_stored": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "install", "status", "rollback"))
    parser.add_argument("--settings", type=Path, default=C.ROOT / "config/jrdb-morning184.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "status":
            result = status(args.settings)
        else:
            C.require(args.out is not None, "LAUNCH_AGENT_AUDIT_OUTPUT_REQUIRED")
            if args.action == "prepare":
                result, _ = prepare(args.settings, out=args.out)
            elif args.action == "install":
                result, _ = install(args.settings, out=args.out, apply=args.apply)
            else:
                C.require(args.audit is not None, "LAUNCH_AGENT_AUDIT_REQUIRED")
                result, _ = rollback(args.audit, out=args.out, apply=args.apply)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as error:
        print(json.dumps({"status": "NOT_READY", "reason": C.safe_reason(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
