"""Local service preservation and read-only business snapshots for the 180 cutover."""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .manual import read_profile

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ("worker", "ops-api", "api")
TABLES = (
    "market_ev_predictions",
    "prediction_runs",
    "race_predictions",
    "recommendations",
    "decision_quotes",
    "purchase_records",
    "attention_picks",
    "attention_race_scans",
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def private_json(path, value):
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "PRIVATE_PATH_SYMLINK"
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")


def read_private_json(path):
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "PRIVATE_PATH_SYMLINK"
    )
    stat = path.stat()
    require(
        path.is_file()
        and stat.st_uid == os.getuid()
        and stat.st_nlink == 1
        and stat.st_mode & 0o777 == 0o600,
        "PRIVATE_SNAPSHOT_PERMISSIONS_INVALID",
    )
    return json.loads(path.read_bytes())


def process_identity(pid):
    raw = (
        subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "uid=", "-o", "lstart="],
            stderr=subprocess.DEVNULL,
            text=True,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        .strip()
        .split(maxsplit=1)
    )
    require(
        len(raw) == 2 and raw[0].isdigit() and int(raw[0]) == os.getuid(),
        "SERVICE_OWNER_DIFFERS",
    )
    return {"uid": int(raw[0]), "started_at": raw[1]}


def validate_records(value):
    records = value.get("processes", [])
    require(
        value.get("status") == "PRIVATE_SERVICE_ENVIRONMENT_SNAPSHOT"
        and len(records) == 3
        and {r.get("component") for r in records} == set(COMPONENTS)
        and len({r.get("pid") for r in records}) == 3,
        "EXACT_SERVICE_SET_REQUIRED",
    )
    for record in records:
        argv = record.get("argv", [])
        require(
            type(record.get("pid")) is int
            and record["pid"] > 0
            and len(argv) >= 3
            and all(isinstance(a, str) for a in argv)
            and argv[1] == str(ROOT / "scripts/source_operations_172.py")
            and argv[2] == record["component"]
            and record.get("uid") == os.getuid()
            and isinstance(record.get("started_at"), str)
            and bool(record["started_at"])
            and isinstance(record.get("environment"), dict)
            and all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in record["environment"].items()
            ),
            "SERVICE_SNAPSHOT_IDENTITY_INVALID",
        )
    return records


def require_same_process(record):
    current = process_record(record["pid"])
    require(
        all(
            current.get(k) == record.get(k)
            for k in ("component", "argv", "uid", "started_at")
        ),
        "SERVICE_PID_CHANGED",
    )


def process_record(pid):
    """Read this user's known local service environment; never print its contents."""
    libc = ctypes.CDLL(None, use_errno=True)
    mib = (ctypes.c_int * 3)(1, 49, pid)  # Darwin KERN_PROCARGS2
    size = ctypes.c_size_t()
    require(
        libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) == 0,
        "SERVICE_ENVIRONMENT_UNAVAILABLE",
    )
    buffer = ctypes.create_string_buffer(size.value)
    require(
        libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) == 0,
        "SERVICE_ENVIRONMENT_UNAVAILABLE",
    )
    data = buffer.raw[: size.value]
    count = int.from_bytes(data[:4], byteorder="little")
    position = data.index(b"\0", 4) + 1
    while data[position] == 0:
        position += 1
    argv = []
    for _ in range(count):
        end = data.index(b"\0", position)
        argv.append(data[position:end].decode())
        position = end + 1
    require(
        len(argv) > 2 and argv[1] == str(ROOT / "scripts/source_operations_172.py"),
        "UNKNOWN_SERVICE_PROCESS",
    )
    component = argv[2]
    require(component in COMPONENTS, "UNKNOWN_SERVICE_COMPONENT")
    environment = {}
    for item in data[position:].split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.decode().split("=", 1)
        if key.startswith(
            (
                "DATABASE_",
                "OPS_",
                "HORSERACING_",
                "JRDB_",
                "UV_",
                "OMP_",
                "OPENBLAS_",
                "MKL_",
                "NUMEXPR_",
                "VECLIB_",
            )
        ) or key in {
            "PATH",
            "HOME",
            "PYTHONPATH",
            "LANG",
            "LC_ALL",
            "TZ",
            "VIRTUAL_ENV",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "PYTHONHOME",
            "PYTHONUTF8",
            "PYTHONUNBUFFERED",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
        }:
            environment[key] = value
    return {
        "pid": pid,
        "component": component,
        "argv": argv,
        "environment": environment,
        **process_identity(pid),
    }


def snapshot_database(profile_path, output):
    from sqlalchemy import create_engine, text

    profile = read_profile(profile_path)
    engine = create_engine(profile.url)
    try:
        with engine.connect() as connection:
            connection.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            )
            require(
                tuple(
                    connection.execute(
                        text("SELECT current_database(),current_user")
                    ).one()
                )
                == (profile.database, profile.role),
                "DATABASE_BINDING_DIFFERS",
            )
            active = [
                dict(row)
                for row in connection.execute(
                    text(
                        "SELECT job_type,status,count(*) AS count FROM ingestion_jobs WHERE status IN ('running','queued') GROUP BY job_type,status ORDER BY job_type,status"
                    )
                ).mappings()
            ]
            counts = {}
            for table in TABLES:
                if (
                    connection.execute(
                        text("SELECT to_regclass(:name)"), {"name": table}
                    ).scalar_one()
                    is None
                ):
                    continue
                digest, count = hashlib.sha256(), 0
                for row in connection.execute(
                    text(
                        f"SELECT row_to_json(t)::text AS value FROM {table} t ORDER BY 1"
                    )
                ):
                    digest.update(row.value.encode())
                    digest.update(b"\n")
                    count += 1
                counts[table] = {"rows": count, "sha256": digest.hexdigest()}
            connection.rollback()
        result = {
            "status": "READ_ONLY_SNAPSHOT",
            "at": dt.datetime.now(dt.UTC).isoformat(),
            "database": profile.database,
            "role": profile.role,
            "active_jobs": active,
            "tables": counts,
        }
        private_json(output, result)
        return result
    finally:
        engine.dispose()


def save_processes(pids, output):
    records = [process_record(pid) for pid in pids]
    value = {
        "status": "PRIVATE_SERVICE_ENVIRONMENT_SNAPSHOT",
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "processes": records,
    }
    validate_records(value)
    private_json(output, value)
    return [{"pid": r["pid"], "component": r["component"]} for r in records]


def _wait_stopped(pids):
    end = time.monotonic() + 15
    pending = set(pids)
    while pending and time.monotonic() < end:
        for pid in tuple(pending):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pending.remove(pid)
        if pending:
            time.sleep(0.2)
    require(not pending, "SERVICE_STOP_NOT_CONFIRMED")


def stop_services(snapshot_path, *, profile_path=None, evidence_root=None):
    records = validate_records(read_private_json(snapshot_path))
    for item in records:
        require_same_process(item)
    profile_path = (
        profile_path or ROOT / "artifacts/source-exclusive180/private/operations.env"
    )
    evidence_root = Path(
        evidence_root or Path(snapshot_path).with_suffix(".stop-evidence")
    ).absolute()

    def gate(stage):
        snapshot = snapshot_database(profile_path, evidence_root / (stage + ".json"))
        require(snapshot.get("active_jobs") == [], "ACTIVE_JOBS_PREVENT_CUTOVER")

    gate("before-stop")
    for component in COMPONENTS:
        item = next(r for r in records if r["component"] == component)
        require_same_process(item)
        os.kill(item["pid"], signal.SIGTERM)
        _wait_stopped([item["pid"]])
        if component == "worker":
            gate("after-worker-stop")
    gate("after-all-stop")


def start_services(snapshot_path, output, *, native):
    folder = Path(output).absolute()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(
        not any(p.is_symlink() for p in (folder, *folder.parents)),
        "PRIVATE_PATH_SYMLINK",
    )
    folder.chmod(0o700)
    records = validate_records(read_private_json(snapshot_path))
    result = []
    started = []
    private_json(
        folder / "launch-plan.json",
        {"native": native, "components": [r["component"] for r in records]},
    )
    try:
        for item in records:
            # Rollback reproduces the original environment; caller env is never inherited.
            env = dict(item["environment"])
            if native:
                env.update(
                    HORSERACING_SOURCE_CONTRACT="jrdb-jra-native180-v1",
                    HORSERACING_SOURCE_POLICY_PATH=str(
                        ROOT / "config/source-operations.json"
                    ),
                    HORSERACING_SOURCE180_DATABASE_PROFILE=str(
                        ROOT / "artifacts/source-exclusive180/private/operations.env"
                    ),
                    HORSERACING_SOURCE180_MODEL_CONFIG=str(
                        ROOT / "config/source-exclusive-model180.json"
                    ),
                )
            argv = [
                item["argv"][0],
                str(ROOT / "scripts/source_operations_172.py"),
                item["component"],
                "--policy",
                str(ROOT / "config/source-operations.json"),
                "--report",
                str(folder / (item["component"] + "-policy.json")),
                "--policy-loaded",
            ]
            fd = os.open(
                folder / (item["component"] + ".log"),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            with os.fdopen(fd, "wb") as stream:
                process = subprocess.Popen(
                    argv,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            started.append(process)
            result.append({"component": item["component"], "pid": process.pid})
            private_json(
                folder / (item["component"] + "-launch.json"),
                {"native": native, **result[-1]},
            )
        private_json(
            folder / "launch.json",
            {"native": native, "status": "LAUNCHED", "processes": result},
        )
    except Exception:
        cleanup = []
        for process in reversed(started):
            try:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                cleanup.append({"pid": process.pid, "status": "STOPPED"})
            except Exception:
                cleanup.append({"pid": process.pid, "status": "STOP_NOT_CONFIRMED"})
        private_json(
            folder / "launch-failure.json",
            {
                "native": native,
                "status": "START_FAILED",
                "processes": result,
                "cleanup": cleanup,
            },
        )
        require(
            all(r["status"] == "STOPPED" for r in cleanup),
            "START_ROLLBACK_NOT_CONFIRMED",
        )
        raise ValueError("SERVICE_START_FAILED_ROLLED_BACK") from None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "snapshot-db",
            "snapshot-processes",
            "stop",
            "start-native",
            "start-legacy",
        ),
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--pids", nargs="+", type=int)
    args = parser.parse_args()
    if args.action == "snapshot-db":
        value = snapshot_database(args.profile, args.out)
        print(
            json.dumps(
                {
                    "status": value["status"],
                    "active_jobs": value["active_jobs"],
                    "table_counts": {k: v["rows"] for k, v in value["tables"].items()},
                }
            )
        )
    elif args.action == "snapshot-processes":
        print(json.dumps(save_processes(args.pids, args.out)))
    elif args.action == "stop":
        stop_services(args.snapshot, profile_path=args.profile)
        print("STOPPED")
    else:
        print(
            json.dumps(
                start_services(
                    args.snapshot, args.out, native=args.action == "start-native"
                )
            )
        )


if __name__ == "__main__":
    main()
