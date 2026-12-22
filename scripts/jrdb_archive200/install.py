"""Install the private JRDB raw archive worker on macOS."""

import argparse
import json
import os
import plistlib
from pathlib import Path
import subprocess

from . import runner

LABEL = "jp.horseracing.jrdb-archive200"
API_LABEL = "jp.horseracing.jrdb-api200"
CANDIDATE_LABEL = "jp.horseracing.jrdb-candidates"


def install(*, api=False, candidates=False):
    if candidates:
        from .candidates import BASE

        if not (BASE / "inputs.sqlite3").is_file():
            raise RuntimeError("CANDIDATE_BACKFILL_REQUIRED")
        label, module, action = CANDIDATE_LABEL, "candidates", "sync"
        log_prefix, base = "", BASE
    elif api:
        from . import api_runner

        api_runner.tick()
        label, module, action = API_LABEL, "api_runner", "--send"
        log_prefix, base = "api-", runner.BASE
    else:
        runner.tick()
        label, module, action = LABEL, "runner", "--send"
        log_prefix, base = "", runner.BASE
    root = runner.ROOT
    agents = Path.home() / "Library/LaunchAgents"
    agents.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = agents / f"{label}.plist"
    if path.is_symlink():
        raise RuntimeError("ARCHIVE_UNSAFE_PLIST_PATH")
    value = {
        "Label": label,
        "ProgramArguments": [
            str(root / "live/.venv/bin/python"),
            "-m",
            f"scripts.jrdb_archive200.{module}",
            action,
        ],
        "WorkingDirectory": str(root),
        "EnvironmentVariables": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        },
        "RunAtLoad": True,
        "StartInterval": 60,
        "StandardOutPath": str(base / f"{log_prefix}stdout.log"),
        "StandardErrorPath": str(base / f"{log_prefix}stderr.log"),
    }
    expected = plistlib.dumps(value)
    domain = f"gui/{os.getuid()}"
    if path.exists() and path.read_bytes() != expected:
        raise RuntimeError("ARCHIVE_EXISTING_PLIST_DIFFERS")
    created = False
    if not path.exists():
        with path.open("xb") as out:
            out.write(expected)
            out.flush()
            os.fsync(out.fileno())
        created = True
    existing = subprocess.run(
        ["/bin/launchctl", "print", f"{domain}/{label}"], capture_output=True
    )
    if existing.returncode:
        started = subprocess.run(
            ["/bin/launchctl", "bootstrap", domain, str(path)], capture_output=True
        )
        if started.returncode:
            if created:
                path.unlink()
            raise RuntimeError("ARCHIVE_LAUNCHCTL_BOOTSTRAP_FAILED")
    return {"status": "ARCHIVE_WORKER_INSTALLED", "label": label, "plist": str(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--api", action="store_true")
    choice.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    print(json.dumps(install(api=args.api, candidates=args.candidates)))
