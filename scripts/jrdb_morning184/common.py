"""Private, sealed controls for the explicitly requested native morning automation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "jrdb-morning184-v1"
AUTHORIZATION = "USER_REQUESTED_AUTOMATED_ORIGINALS_AND_NATIVE112"
B50_AUTHORIZATION = "USER_REQUESTED_AUTOMATED_ORIGINALS_AND_NATIVE_B50"
CLR_AUTHORIZATION = "USER_REQUESTED_AUTOMATED_ORIGINALS_AND_NATIVE_CLR"
EARLY_PREDICTION_OFFSET = 90
SHA = re.compile(r"[0-9a-f]{64}")


class AutomationNotReady(ValueError):
    """Only fixed reason codes are exposed by the unattended runner."""


def require(value, reason):
    if not value:
        raise AutomationNotReady(reason)


def regular(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "AUTOMATION_REGULAR_FILE_REQUIRED",
    )
    return path


def file_sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "AUTOMATION_DUPLICATE_JSON_KEY")
            value[key] = item
        return value

    result = json.loads(regular(path).read_bytes(), object_pairs_hook=unique)
    require(isinstance(result, dict), "AUTOMATION_JSON_OBJECT_REQUIRED")
    return result


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sealed(value, key):
    require(
        value.get(key) == digest({k: v for k, v in value.items() if k != key}),
        "AUTOMATION_SEAL_CHANGED",
    )
    return value


def seal(value, key):
    result = {k: v for k, v in value.items() if k != key}
    return {**result, key: digest(result)}


def write(path, value, *, immutable=False):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), "AUTOMATION_OUTPUT_SYMLINK")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = canonical(value) + b"\n"
    fd, temporary = tempfile.mkstemp(prefix=".morning184-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                require(path.read_bytes() == raw, "AUTOMATION_IMMUTABLE_RECORD_CONFLICT")
        else:
            os.replace(temporary, path)
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


@contextmanager
def lock(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), "AUTOMATION_LOCK_SYMLINK")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    acquired = False
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "AUTOMATION_LOCK_INVALID",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            raise AutomationNotReady("AUTOMATION_ALREADY_ACTIVE") from None
        yield
    finally:
        if acquired:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def safe_reason(error):
    value = str(error)
    trusted = type(error).__module__.startswith(
        (
            "scripts.jrdb_morning184.",
            "scripts.source_exclusive180.",
            "horseracing_eval.",
            "horseracing_training.source_exclusive180.",
        )
    )
    return (
        value
        if trusted and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", value)
        else "AUTOMATION_COMPONENT_FAILED"
    )


def load_settings(path):
    """Allow daily input pointers to change, while keeping the model and source fixed."""
    from horseracing_eval import source_exclusive180 as C

    value = sealed(read(path), "settings_sha")
    require(
        value.get("schema_version") == VERSION
        and value.get("authorization") in {AUTHORIZATION, B50_AUTHORIZATION, CLR_AUTHORIZATION}
        and value.get("owner_root") == str(ROOT)
        and type(value.get("enabled")) is bool,
        "AUTOMATION_SETTINGS_NOT_AUTHORIZED",
    )
    for field in (
        "artifact_root",
        "model_config_path",
        "policy_path",
        "database_profile",
        "anchor_path",
        "public_cas_root",
    ):
        target = Path(value[field])
        require(
            target.is_absolute()
            and ".." not in target.parts
            and target.is_relative_to(ROOT)
            and not any(p.is_symlink() for p in (target, *target.parents)),
            "AUTOMATION_PATH_OUTSIDE_OWNER",
        )
    require(
        Path(value["artifact_root"]).is_relative_to(ROOT / "artifacts/jrdb-morning184"),
        "AUTOMATION_OUTPUT_ROOT_INVALID",
    )
    require(
        value.get("capture_slots") == ["07:30", "08:00", "08:30", "08:45"]
        and value.get("capture_deadline") == "08:55"
        and value.get("prediction_offsets_minutes") in (
            [15, 5],
            [EARLY_PREDICTION_OFFSET, 15, 5],
            [60, 30, 15, 5],
            [EARLY_PREDICTION_OFFSET, 60, 30, 15, 5],
        )
        and value.get("results_offsets_minutes") == [15, 45],
        "AUTOMATION_SCHEDULE_CHANGED",
    )
    required = {str(p.resolve()) for p in Path(__file__).parent.glob("*.py")}
    pins = value.get("code_hashes", {})
    require(required <= set(pins), "AUTOMATION_SOURCE_PINS_MISSING")
    require(
        all(SHA.fullmatch(str(h)) and file_sha(p) == h for p, h in pins.items()),
        "AUTOMATION_SOURCE_CHANGED",
    )
    require(file_sha(value["policy_path"]) == value["policy_file_sha"], "AUTOMATION_POLICY_CHANGED")
    policy = C.load_policy(value["policy_path"])
    require(C.source_only_mode(policy), "AUTOMATION_SOURCE_MODE_REQUIRED")
    config = sealed(read(value["model_config_path"]), "activation_sha")
    if EARLY_PREDICTION_OFFSET in value["prediction_offsets_minutes"]:
        require(
            config.get("jrdb_sk_adoption") is not None
            and config.get("sk_time_blend_policy") is not None,
            "AUTOMATION_EARLY_SK_NOT_CONFIGURED",
        )
    require(
        config.get("status") == "ACTIVE"
        and config.get("deployment_release") in {"source-adoption183", "source-adoption187", "source-adoption191"}
        and config.get("source_contract_sha") == C.CONTRACT_SHA
        and config.get("source_contract_version") == C.VERSION
        and config.get("registration_sha") == value["model_registration_sha"]
        and config.get("quality_file_sha") == value["quality_file_sha"]
        and config.get("jrdb112_adoption", {}).get("promotion_file_sha")
        == value["promotion_file_sha"]
        and config.get("official_calendar_file_sha") == value["calendar_file_sha"]
        and config.get("code_hashes") == value["inference_code_hashes"],
        "AUTOMATION_MODEL_BINDING_CHANGED",
    )
    blend = config.get("jrdb_b50_adoption")
    if config.get("deployment_release") in {"source-adoption187", "source-adoption191"}:
        require(
            isinstance(blend, dict)
            and value.get("authorization") == (CLR_AUTHORIZATION if config.get("deployment_release") == "source-adoption191" else B50_AUTHORIZATION)
            and value.get("b50_enabled") is True
            and value.get("b50_promotion_file_sha") == blend.get("promotion_file_sha")
            and file_sha(blend["promotion_path"]) == value["b50_promotion_file_sha"]
            and value.get("past_base_bundle_file_sha")
            == config.get("past_base_bundle", {}).get("file_sha"),
            "AUTOMATION_B50_BINDING_CHANGED",
        )
    else:
        require(not blend and not value.get("b50_enabled"), "AUTOMATION_B50_RELEASE_REQUIRED")
    clr = config.get("jrdb_clr_adoption")
    if config.get("deployment_release") == "source-adoption191":
        from scripts.jrdb_production191 import relative

        require(
            isinstance(clr, dict) and value.get("authorization") == CLR_AUTHORIZATION
            and value.get("clr_enabled") is True
            and value.get("clr_promotion_file_sha") == clr.get("promotion_file_sha")
            and file_sha(clr["promotion_path"]) == value["clr_promotion_file_sha"]
            and value.get("relative_schema_sha") == config.get("relative_schema_sha") == relative.SCHEMA_SHA,
            "AUTOMATION_CLR_BINDING_CHANGED",
        )
    else:
        require(not clr and not value.get("clr_enabled"), "AUTOMATION_CLR_RELEASE_REQUIRED")
    require(
        all(file_sha(p) == h for p, h in config["code_hashes"].items()),
        "AUTOMATION_INFERENCE_SOURCE_CHANGED",
    )
    require(
        file_sha(config["quality_path"]) == config["quality_file_sha"]
        and file_sha(config["jrdb112_adoption"]["promotion_path"]) == value["promotion_file_sha"]
        and file_sha(config["official_calendar_path"]) == value["calendar_file_sha"]
        and file_sha(value["anchor_path"]) == value["anchor_file_sha"],
        "AUTOMATION_EVIDENCE_CHANGED",
    )
    calendar = read(config["official_calendar_path"])
    require(
        calendar == config["official_calendar"]
        and calendar.get("status") == "OFFICIAL_CALENDAR_VERIFIED"
        and calendar.get("source") == "jra_official",
        "AUTOMATION_OFFICIAL_CALENDAR_REQUIRED",
    )
    return value, config, policy
