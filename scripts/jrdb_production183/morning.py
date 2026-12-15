"""Original CHA morning inputs for the promoted 112-column head.

No network, database, fit, alias table or historical derived feature is read.
Every load reconstructs the T1 frame from the pinned daily CHA/KYI originals.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile

import numpy as np
import pandas as pd

from horseracing_live.jrdb_shadow_index179 import _daily_source
from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single
from horseracing_scrape.jrdb.errors import JrdbError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.research179.collector import member_identity
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import make_binding
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff
from horseracing_training.jrdb_feature_cycle179.features import (
    CATEGORICAL_FEATURES,
    GROUP_FEATURES,
    build_features,
)
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import native_frame_sha

JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
T_FEATURES = tuple(GROUP_FEATURES["T1"])
UNVERIFIED = ("jrdb179_course", "jrdb179_work_state", "jrdb179_paired_class")
SCHEMA_SHA = identity_sha({
    "version": "jrdb183-original-cha-t1-v1", "features": T_FEATURES,
    "groups": ["T1"], "unverified_all_na": UNVERIFIED,
    "future_workout_date": "exclude whole observation; keep horse with 12 missing values",
    "source": ["original daily CHA", "same selected original daily KYI"],
    "cutoff": "09:00 Asia/Tokyo", "derived_feature_recipe": "179 T1 point_in_time",
    "padding_or_code_inference": False,
})
SHA = re.compile(r"[a-f0-9]{64}")
PROOF_KEYS = ("cha_member", "cha_archive", "kyi_member", "kyi_archive")


class WorkoutNotReady(ValueError):
    """Only fixed first-party reason codes leave the adapter."""


def require(value, reason):
    if not value:
        raise WorkoutNotReady(reason)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    p = Path(path).absolute()
    require(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), "WORKOUT_REGULAR_FILE_REQUIRED")
    return p


def read(path):
    value = json.loads(regular(path).read_bytes())
    require(isinstance(value, dict), "WORKOUT_JSON_OBJECT_REQUIRED")
    return value


def _now(clock, day, *, creating=False):
    now = aware_utc(clock())
    require(now.astimezone(JST).date() == day, "WORKOUT_CURRENT_DAY_REQUIRED")
    if creating:
        require(now <= morning_cutoff(day), "WORKOUT_CREATION_AFTER_0900")
    return now


def _contract(activation):
    require(activation.get("source_contract_version") == VERSION
            and activation.get("source_contract_sha") == CONTRACT_SHA
            and activation.get("workout_schema_sha") == SCHEMA_SHA,
            "WORKOUT_REGISTERED_CONTRACT_REQUIRED")


def _base(entry, expected):
    require(isinstance(entry, dict) and identity_sha(entry) == expected
            and entry.get("source_contract_version") == VERSION
            and entry.get("source_contract_sha") == CONTRACT_SHA
            and entry.get("decode_profile") == "jrdb_canonical"
            and entry.get("legacy_mapping_dependency") is False
            and entry.get("status") in {"STAGED", "COMMITTED"}, "WORKOUT_NATIVE_ENTRY_REQUIRED")
    day = dt.date.fromisoformat(entry["day"])
    require(aware_utc(entry["observed_at"]) <= morning_cutoff(day), "WORKOUT_ENTRY_AFTER_0900")
    rows = pd.DataFrame(entry["native_rows"])
    require(set(KEYS + ["entry_status"]) <= set(rows) and len(rows) == entry.get("entries")
            and rows.race_id.nunique() == entry.get("races"), "WORKOUT_ENTRY_FIELD_INCOMPLETE")
    require(not rows.duplicated(["race_id", "horse_id"]).any()
            and not rows.duplicated(["race_id", "horse_number"]).any()
            and rows.entry_status.isin(["started", "cancelled", "excluded"]).all()
            and pd.to_datetime(rows.race_date).dt.date.eq(day).all(), "WORKOUT_ENTRY_FIELD_AMBIGUOUS")
    require(rows.race_id.map(lambda x: isinstance(x, str) and re.fullmatch(r"[0-9]{12}", x) is not None).all()
            and rows.horse_id.map(lambda x: isinstance(x, str) and re.fullmatch(r"[0-9]{10}", x) is not None).all()
            and rows.horse_number.map(lambda x: type(x) is int and 1 <= x <= 18).all(), "WORKOUT_NATIVE_KEYS_REQUIRED")
    require(set(entry.get("raw_sha256", {})) == {"BAC", "KYI", "UKC"}
            and all(SHA.fullmatch(str(x)) for x in entry["raw_sha256"].values()), "WORKOUT_ENTRY_RAW_PINS_REQUIRED")
    result = rows.loc[rows.entry_status.eq("started"), KEYS].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    require(not result.empty, "WORKOUT_ACTIVE_FIELD_EMPTY")
    result["race_date"] = day.isoformat()
    return day, result


def _raw(inputs, kind, day):
    member, archive = inputs[kind.lower() + "_member"], inputs[kind.lower() + "_archive"]
    require(archive.get("status") == "CAPTURED"
            and archive.get("source_url_sha256") == source_url_sha256(url_single(kind, day))
            and member.get("requested_kind") == kind
            and member.get("requested_date") == day.isoformat()
            and member.get("requested_year") is None
            and member_identity(member.get("member_name", ""), day.year) == (kind, day), "WORKOUT_DAILY_SOURCE_REQUIRED")
    try:
        raw, _fetched, processed = _daily_source(member, archive, inputs["blobs"], kind, day)
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile):
        raise WorkoutNotReady("WORKOUT_DAILY_RAW_PROOF_INVALID") from None
    # A daily target cannot hide an additional textual edition in the same ZIP.
    packed = inputs["blobs"][archive["archive_sha256"]]
    with zipfile.ZipFile(io.BytesIO(packed)) as source:
        names = source.namelist()
        require(len(names) == len(set(names)) and all("/" not in n and "\\" not in n for n in names)
                and [n for n in names if n.lower().endswith(".txt")] == [member["member_name"]], "WORKOUT_DAILY_ARCHIVE_CLOSURE_INVALID")
    return raw, processed


def _build(entry, expected, inputs, ready):
    day, base = _base(entry, expected)
    kyi_raw, kyi_ready = _raw(inputs, "KYI", day)
    cha_raw, cha_ready = _raw(inputs, "CHA", day)
    require(max(kyi_ready, cha_ready) <= ready <= morning_cutoff(day), "WORKOUT_DECODE_PRECEDES_SOURCE_READY")
    require(inputs["kyi_member"]["member_sha256"] == entry["raw_sha256"]["KYI"], "WORKOUT_SELECTED_KYI_CHANGED")
    kyi = decode_research_bytes(kyi_raw, "KYI", data_date=day)
    cha = decode_research_bytes(cha_raw, "CHA", data_date=day)
    require(not kyi.rejected_rows and not cha.rejected_rows, "WORKOUT_RAW_ROWS_REJECTED")
    mapping = {}
    for row in kyi.rows:
        key = row["race_id"], row["horse_number"]
        require(key not in mapping, "WORKOUT_KYI_AMBIGUOUS")
        mapping[key] = horse_id_from_blood_no(row["validated_values"].get("blood_reg_no") or "", race_year=day.year)
    for row in entry["native_rows"]:
        require(mapping.get((row["race_id"], row["horse_number"])) == row["horse_id"], "WORKOUT_KYI_NATIVE_ID_DIFFERS")
    wanted = {(r.race_id, r.horse_number): r.horse_id for r in base.itertuples()}
    seen, obs, future = set(), [], 0
    for row in cha.rows:
        key = row["race_id"], row["horse_number"]
        require(key not in seen, "WORKOUT_CHA_AMBIGUOUS")
        seen.add(key)
        require(key in mapping, "WORKOUT_CHA_WITHOUT_KYI")
        if key not in wanted:
            continue
        workout = row["validated_values"].get("workout_date")
        workout = dt.date.fromisoformat(workout) if isinstance(workout, str) else workout
        if workout is not None and workout > day:
            future += 1
            continue
        obs.append(make_binding(inputs["cha_member"], row, selected_kyi_member_sha=inputs["kyi_member"]["member_sha256"],
                                horse_id=wanted[key], evidence_class="ORIGINAL_OBSERVED", ready_at=ready))
    if obs:
        built = build_features(base, pd.DataFrame(obs), groups=("T1",), mode="point_in_time")
        frame = built.frame[KEYS + list(T_FEATURES)]
        audit = {k: v for k, v in built.audit.items() if k != "used_observation_ids"}
    else:
        frame = base.copy()
        for column in T_FEATURES:
            frame[column] = pd.Series(np.nan, index=frame.index, dtype=object if column in CATEGORICAL_FEATURES else float)
        audit = {"base_rows": len(base), "observations": 0, "missing_horses": len(base)}
    require(frame[KEYS].equals(base) and len(frame) == len(base)
            and frame[list(UNVERIFIED)].isna().all().all(), "WORKOUT_FEATURE_CONTRACT_DIFFERS")
    return frame, {**audit, "future_workout_observations_excluded": future, "cha_rows": len(cha.rows), "kyi_rows": len(kyi.rows)}


def _needed(inputs):
    return {inputs[f"{kind}_{part}"]["member_sha256" if part == "member" else "archive_sha256"]
            for kind in ("cha", "kyi") for part in ("member", "archive")}


def create_workout(*, entry_receipt, expected_entry_receipt_sha, proof_inputs, activation, out, clock=lambda: dt.datetime.now(dt.UTC)):
    """Seal durable files only on the actual target day and before 09:00 JST."""
    _contract(activation)
    day, _base_rows = _base(entry_receipt, expected_entry_receipt_sha)
    started = _now(clock, day, creating=True)
    store = ArtifactStore(Path(out).absolute())
    require(not any(store.root.iterdir()), "WORKOUT_OUTPUT_ALREADY_USED")
    _build(entry_receipt, expected_entry_receipt_sha, proof_inputs, started)
    ready = _now(clock, day, creating=True)
    frame, audit = _build(entry_receipt, expected_entry_receipt_sha, proof_inputs, ready)
    for sha in sorted(_needed(proof_inputs)):
        require(store.put_blob(proof_inputs["blobs"][sha]) == sha, "WORKOUT_BLOB_CHANGED")
    proof = {k: proof_inputs[k] for k in PROOF_KEYS}
    proof["blob_shas"] = sorted(_needed(proof_inputs))
    proof_path = store.write_json("raw-proof-bundle.json", proof)
    frame_path = store.write_parquet("workout-frame.parquet", frame)
    completed = _now(clock, day, creating=True)
    env = {"kind": "SOURCE_ADOPTION183_WORKOUT_V1", "status": "SEALED_ORIGINAL_NATIVE_INPUT",
           "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
           "schema_sha": SCHEMA_SHA, "builder_sha": file_sha(__file__), "day": day.isoformat(),
           "entry_receipt_sha": expected_entry_receipt_sha, "entry_kyi_sha": entry_receipt["raw_sha256"]["KYI"],
           "started_at": started, "decode_completed_at": ready, "inputs_durable_at": completed,
           "proof_path": "raw-proof-bundle.json", "proof_file_sha": file_sha(proof_path),
           "frame_path": "workout-frame.parquet", "frame_file_sha": file_sha(frame_path),
           "frame_sha": native_frame_sha(frame), "field": frame[KEYS].to_dict("records"), "audit": audit,
           "legacy_mapping_reads": 0, "database_reads": 0, "http_requests": 0, "new_fits": 0}
    env["receipt_sha"] = identity_sha(env)
    path = store.write_json("workout-input.json", env)
    try:
        _now(clock, day, creating=True)
    except ValueError:
        store.write_json("unusable.json", {"usable": False, "reason": "WORKOUT_PUBLICATION_AFTER_0900"})
        raise
    return store.read_json(path), path


def _load_workout(metadata, *, entry_receipt, expected_entry_receipt_sha, activation, clock):
    _contract(activation)
    path = regular(metadata["manifest_path"])
    require(file_sha(path) == metadata["file_sha"], "WORKOUT_MANIFEST_CHANGED")
    store = ArtifactStore(path.parent)
    require(not store.path("unusable.json").exists(), "WORKOUT_PUBLICATION_UNUSABLE")
    env = read(path)
    require(env.get("receipt_sha") == identity_sha({k: v for k, v in env.items() if k != "receipt_sha"})
            and env.get("kind") == "SOURCE_ADOPTION183_WORKOUT_V1"
            and env.get("status") == "SEALED_ORIGINAL_NATIVE_INPUT"
            and env.get("source_contract_version") == VERSION and env.get("source_contract_sha") == CONTRACT_SHA
            and env.get("schema_sha") == SCHEMA_SHA and env.get("builder_sha") == file_sha(__file__), "WORKOUT_ENVELOPE_INVALID")
    day, _base_rows = _base(entry_receipt, expected_entry_receipt_sha)
    now = _now(clock, day)
    require(activation.get("workout_inputs", {}).get(day.isoformat()) == metadata, "WORKOUT_INPUT_NOT_REGISTERED")
    require(env["day"] == day.isoformat() and env["entry_receipt_sha"] == expected_entry_receipt_sha
            and env["entry_kyi_sha"] == entry_receipt["raw_sha256"]["KYI"], "WORKOUT_NATIVE_CONTEXT_CHANGED")
    times = [aware_utc(env[k]) for k in ("started_at", "decode_completed_at", "inputs_durable_at")]
    require(times == sorted(times) and times[0].astimezone(JST).date() == day
            and times[-1] <= morning_cutoff(day) and times[-1] <= now, "WORKOUT_TIMING_PROOF_INVALID")
    for key, pin in (("proof_path", "proof_file_sha"), ("frame_path", "frame_file_sha")):
        require(file_sha(regular(store.path(env[key]))) == env[pin], "WORKOUT_INPUT_FILE_CHANGED")
    proof = store.read_json(env["proof_path"])
    inputs = {k: proof[k] for k in PROOF_KEYS}
    require(set(proof["blob_shas"]) == _needed(inputs), "WORKOUT_BLOB_SET_CHANGED")
    inputs["blobs"] = {s: store.get_blob(s) for s in proof["blob_shas"]}
    frame, audit = _build(entry_receipt, expected_entry_receipt_sha, inputs, times[1])
    saved = store.read_parquet(env["frame_path"])
    # pandas 3 reads object string columns as StringDtype. Restore only the
    # verified categorical representation for this comparison copy; values,
    # missing masks, numeric/key dtypes and the saved-byte/hash checks stay exact.
    comparable = saved.copy()
    for column in T_FEATURES:
        if column in CATEGORICAL_FEATURES and frame[column].dtype == object:
            comparable[column] = comparable[column].astype(object)
    require(frame[KEYS].to_dict("records") == env["field"] and native_frame_sha(frame) == env["frame_sha"]
            and native_frame_sha(saved) == env["frame_sha"] and frame.equals(comparable) and audit == env["audit"], "WORKOUT_RAW_REPLAY_DIFFERS")
    return {"frame": frame, "seal": env, "metadata": copy.deepcopy(metadata),
            "entry_receipt": copy.deepcopy(entry_receipt), "expected_entry_receipt_sha": expected_entry_receipt_sha}


def load_workout(metadata, *, entry_receipt, expected_entry_receipt_sha, activation, clock=lambda: dt.datetime.now(dt.UTC)):
    try:
        return _load_workout(metadata, entry_receipt=entry_receipt, expected_entry_receipt_sha=expected_entry_receipt_sha, activation=activation, clock=clock)
    except WorkoutNotReady:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OSError, JrdbError):
        raise WorkoutNotReady("WORKOUT_INPUT_INVALID") from None


def validate_workout(projection, workout, activation):
    """Re-read raw bytes, then require the same selected KYI and active horse IDs."""
    try:
        now = aware_utc(projection.audit["cutoff"])
        loaded = load_workout(workout["metadata"], entry_receipt=workout["entry_receipt"],
                              expected_entry_receipt_sha=workout["expected_entry_receipt_sha"], activation=activation, clock=lambda: now)
        require(loaded["seal"] == workout["seal"] and loaded["frame"].equals(workout["frame"]), "WORKOUT_LOADED_INPUT_CHANGED")
        require(loaded["seal"]["day"] == projection.audit["day"]
                and loaded["seal"]["entry_receipt_sha"] == projection.audit["entry_receipt_sha"]
                and loaded["seal"]["entry_kyi_sha"] == projection.audit["entry_raw_sha256"]["KYI"], "WORKOUT_PROJECTION_KYI_DIFFERS")
        frame = loaded["frame"]
        expected = set(map(tuple, projection.current_rows[KEYS[:3]].itertuples(index=False, name=None)))
        actual = set(map(tuple, frame[KEYS[:3]].itertuples(index=False, name=None)))
        require(expected <= actual, "WORKOUT_CURRENT_FIELD_MISSING")
        return frame[KEYS[:3] + list(T_FEATURES)].copy()
    except WorkoutNotReady:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OSError, JrdbError):
        raise WorkoutNotReady("WORKOUT_PROJECTION_INVALID") from None


def _register_workout(config_path, manifest_path, *, clock):
    """Atomically register an already durable original; never invent missing raw input."""
    path = regular(config_path)
    before = path.read_bytes()
    activation = read(path)
    _contract(activation)
    require(activation.get("status") == "ACTIVE" and activation.get("jrdb112_adoption")
            and activation.get("activation_sha") == identity_sha({k: v for k, v in activation.items() if k != "activation_sha"}), "WORKOUT_ACTIVE_ADOPTION_REQUIRED")
    env = read(manifest_path)
    day = env["day"]
    entry_meta = activation.get("entry_receipts", {}).get(day, {})
    require(set(entry_meta) >= {"path", "file_sha", "semantic_sha"}, "WORKOUT_REGISTERED_ENTRY_REQUIRED")
    require(file_sha(regular(entry_meta["path"])) == entry_meta["file_sha"], "WORKOUT_REGISTERED_ENTRY_CHANGED")
    metadata = {"manifest_path": str(regular(manifest_path)), "file_sha": file_sha(manifest_path)}
    existing = activation.setdefault("workout_inputs", {}).get(day)
    require(existing is None or existing == metadata, "WORKOUT_REGISTERED_INPUT_CONFLICT")
    activation["workout_inputs"][day] = metadata
    load_workout(metadata, entry_receipt=read(entry_meta["path"]), expected_entry_receipt_sha=entry_meta["semantic_sha"], activation=activation, clock=clock)
    activation["activation_sha"] = identity_sha({k: v for k, v in activation.items() if k != "activation_sha"})
    require(path.read_bytes() == before, "WORKOUT_CONFIG_CONCURRENTLY_CHANGED")
    descriptor, temporary = tempfile.mkstemp(prefix=".workout-register-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(json.dumps(activation, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        require(path.read_bytes() == before, "WORKOUT_CONFIG_CONCURRENTLY_CHANGED")
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return metadata


def register_workout(config_path, manifest_path, *, clock=lambda: dt.datetime.now(dt.UTC)):
    """Share the 180 morning lock so either group's registration preserves the other."""
    path = regular(config_path)
    lock = path.with_name(path.name + ".morning180.lock")
    require(not lock.is_symlink(), "WORKOUT_CONFIG_LOCK_SYMLINK")
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600,
                "WORKOUT_CONFIG_LOCK_INVALID")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkoutNotReady("WORKOUT_CONFIG_REGISTRATION_BUSY") from None
        return _register_workout(path, manifest_path, clock=clock)
    finally:
        os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("create")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--entry-receipt", type=Path, required=True)
    create.add_argument("--proof-file", type=Path, required=True, help="Receipt objects and blob_paths {sha:absolute path}; never historical-only imports")
    create.add_argument("--out", type=Path, required=True)
    register = commands.add_parser("register")
    register.add_argument("--config", type=Path, required=True)
    register.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "create":
            proof = read(args.proof_file)
            inputs = {k: proof[k] for k in PROOF_KEYS}
            inputs["blobs"] = {sha: regular(p).read_bytes() for sha, p in proof["blob_paths"].items()}
            entry = read(args.entry_receipt)
            env, path = create_workout(entry_receipt=entry, expected_entry_receipt_sha=identity_sha(entry), proof_inputs=inputs, activation=read(args.config), out=args.out)
            print(json.dumps({"status": "SEALED", "manifest_path": str(path), "file_sha": file_sha(path), "receipt_sha": env["receipt_sha"]}))
        else:
            metadata = register_workout(args.config, args.manifest)
            print(json.dumps({"status": "REGISTERED", **metadata}))
        return 0
    except Exception as error:
        print(json.dumps({"status": "NOT_READY", "reason": str(error) if isinstance(error, WorkoutNotReady) else "WORKOUT_OPERATION_FAILED"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
