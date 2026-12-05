"""Spec 206 phase 0: apply the patch and re-pin the scheduler and the native activation, as one step.

Run only on a day without a meeting. Under the scheduler lock and the activation registration lock
it (1) checks every patched file against ``phase0.base-sha256.txt``, (2) applies ``phase0.patch``
and checks ``phase0.after-sha256.txt``, (3) refuses unless every stale pin belongs to the patch,
(4) backs up the policy, the activation and the scheduler settings byte for byte, (5) sets
``jra_official_interval_seconds`` to 5, re-pins and re-seals the activation and the settings, and
(6) verifies with ``load_settings``. Any failure restores the three files and reverses the patch
before the locks are released. ``rollback`` does the reverse, only while all three files are still
exactly what ``apply`` wrote (so a later entry registration is never overwritten).

    python -m scripts.native_refresh206.release check
    python -m scripts.native_refresh206.release apply --out artifacts/native-refresh206/<id>
    python -m scripts.native_refresh206.release rollback --out artifacts/native-refresh206/<id>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from horseracing_eval import source_exclusive180 as contract

from scripts.jrdb_morning184 import common as C

ROOT = C.ROOT
SPEC = ROOT / "specs/206-native-refresh-throughput"
PATCH = SPEC / "phase0.patch"
BASE_SHAS = SPEC / "phase0.base-sha256.txt"
AFTER_SHAS = SPEC / "phase0.after-sha256.txt"
POLICY = ROOT / "config/source-operations.json"
MODEL = ROOT / "config/source-exclusive-model180.json"
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
MODEL_LOCK = MODEL.with_name(MODEL.name + ".morning180.lock")
SERVING_POLICY = ROOT / "scripts/source_exclusive180/serving_policy.py"
INTERVAL_KEY = "jra_official_interval_seconds"
BEFORE_INTERVAL, AFTER_INTERVAL = 10, 5
JST = dt.timezone(dt.timedelta(hours=9))


def files():
    return {"policy": POLICY, "model": MODEL, "settings": SETTINGS}


def _write_bytes(path, raw, *, immutable=False):
    """Atomic like ``common.write`` but byte-preserving (the policy file is pretty-printed)."""
    path = Path(path).absolute()
    C.require(not any(p.is_symlink() for p in (path, *path.parents)), "RELEASE206_SYMLINK")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".release206-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def _shas(listing):
    result = {}
    for line in Path(listing).read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        result[ROOT / name] = sha
    C.require(result, "RELEASE206_SHA_LIST_EMPTY")
    return result


def _matches(listing):
    return all(p.is_file() and C.file_sha(p) == sha for p, sha in _shas(listing).items())


def _git_apply(*extra, patch=None):
    subprocess.run(
        ["git", "apply", *extra, str(patch or PATCH)], cwd=ROOT, check=True, capture_output=True
    )


def _stale(pins):
    return {p for p, sha in pins.items() if not Path(p).is_file() or C.file_sha(p) != sha}


def _no_meeting(today, policy, model):
    C.require(today.isoformat() not in model["official_calendar"]["venues_by_day"], "RELEASE206_MEETING_DAY")
    C.require(today.isoformat() not in policy.get("capture_only_dates", []), "RELEASE206_CAPTURE_DAY")


def _today(today):
    return today or dt.datetime.now(JST).date()


def _day_state(settings, today):
    return Path(settings["artifact_root"]) / today.isoformat() / "scheduler-state.json"


def _move_day_state(path, old_sha, new_sha):
    """A same-day release keeps the day's events: only the settings binding moves."""
    if not path.exists():
        return
    state = C.sealed(C.read(path), "state_sha")
    C.require(state["settings_sha"] == old_sha, "RELEASE206_DAY_STATE_BINDING_DIFFERS")
    C.write(path, C.seal({**state, "settings_sha": new_sha}, "state_sha"))


def check(*, today=None, allow_meeting_day=False):
    """Read-only. Says which state the tree is in; raises on anything that must stop a release."""
    today = _today(today)
    policy = C.read(POLICY)
    model = C.sealed(C.read(MODEL), "activation_sha")
    settings = C.sealed(C.read(SETTINGS), "settings_sha")
    if not allow_meeting_day:
        _no_meeting(today, policy, model)
    C.require(settings["inference_code_hashes"] == model["code_hashes"], "RELEASE206_BINDING_DIFFERS")
    base, after = _matches(BASE_SHAS), _matches(AFTER_SHAS)
    C.require(base or after, "RELEASE206_PATCHED_FILES_UNEXPECTED")
    stale = _stale(model["code_hashes"]) | _stale(settings["code_hashes"])
    C.require(stale <= set(map(str, _shas(AFTER_SHAS))), "RELEASE206_UNRELATED_PINNED_CODE_CHANGED")
    return {
        "today": today.isoformat(),
        "tree": "base" if base else "patched",
        "stale_pins": sorted(stale),
        "policy_interval": policy[INTERVAL_KEY],
        "model_activation_sha": model["activation_sha"],
        "settings_sha": settings["settings_sha"],
    }


def _last_served_day(model, today):
    """The re-pin must keep the activation valid for the last day it actually served."""
    days = [d for d in map(dt.date.fromisoformat, model.get("entry_receipts", {})) if d <= today]
    C.require(days, "RELEASE206_NO_SERVED_DAY")
    return max(days)


def verify(today):
    """The checks every consumer runs at startup, against the files on disk."""
    policy = contract.load_policy(POLICY)
    C.require(policy[INTERVAL_KEY] == AFTER_INTERVAL, "RELEASE206_POLICY_NOT_UPDATED")
    _validate_serving(policy)
    model = C.sealed(C.read(MODEL), "activation_sha")
    contract.validate_activation(
        model,
        policy=policy,
        quality=C.read(model["quality_path"]),
        quality_file_sha=model["quality_file_sha"],
        day=_last_served_day(model, today),
    )
    # Serving's own load: the training registration pins its own sources (training contract.py
    # among them) and the activation pins inference code. 2026-12-05 v1 broke here unnoticed.
    _load_production(model)
    C.load_settings(SETTINGS)
    return {"status": "VERIFIED"}


def _validate_serving(policy):
    from scripts.source_exclusive180.serving_policy import validate_serving_policy

    validate_serving_policy(policy)


def _load_production(model):
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.source_exclusive180.production import load_native_production

    load_native_production(
        model["registration_path"],
        expected_registration_file_sha=model["registration_file_sha"],
        quality_path=model["quality_path"],
        expected_quality_file_sha=model["quality_file_sha"],
        activation=model,
        expected_activation_sha=identity_sha(model),
    )


def _verify_fresh(today):
    done = subprocess.run(
        [sys.executable, "-m", "scripts.native_refresh206.release", "verify", "--day", today.isoformat()],
        cwd=ROOT, capture_output=True, text=True,
    )
    C.require(done.returncode == 0, "RELEASE206_FRESH_VERIFY_FAILED")


def _locks(stack):
    settings = C.sealed(C.read(SETTINGS), "settings_sha")
    stack.enter_context(C.lock(Path(settings["artifact_root"]) / "scheduler.lock"))
    stack.enter_context(C.lock(MODEL_LOCK))


def apply(out, *, today=None, allow_meeting_day=False):
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
    today = _today(today)
    with ExitStack() as stack:
        _locks(stack)
        plan = check(today=today, allow_meeting_day=allow_meeting_day)
        day_state = _day_state(C.read(SETTINGS), today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        C.require(plan["tree"] == "base" and plan["policy_interval"] == BEFORE_INTERVAL, "RELEASE206_NOT_AT_BASE")
        before = {name: path.read_bytes() for name, path in files().items()}
        for name, raw in before.items():
            _write_bytes(out / f"{name}.before.json", raw, immutable=True)
        if day_state_before is not None:
            _write_bytes(out / "day-state.before.json", day_state_before, immutable=True)
        patched = False
        try:
            _git_apply("--check")
            _git_apply()
            patched = True
            C.require(_matches(AFTER_SHAS), "RELEASE206_PATCH_RESULT_DIFFERS")
            text = POLICY.read_text(encoding="utf-8")
            old = f'"{INTERVAL_KEY}": {BEFORE_INTERVAL},'
            C.require(text.count(old) == 1, "RELEASE206_POLICY_TEXT_UNEXPECTED")
            _write_bytes(POLICY, text.replace(old, f'"{INTERVAL_KEY}": {AFTER_INTERVAL},').encode())

            model = C.read(MODEL)
            # New in the patch: serving owns the JRA floor; pin it with the rest of inference.
            pinned = [*model["code_hashes"], str(SERVING_POLICY)]
            model["code_hashes"] = {p: C.file_sha(p) for p in dict.fromkeys(pinned)}
            model = C.seal(model, "activation_sha")
            C.write(MODEL, model)

            settings = C.read(SETTINGS)
            settings.update(
                code_hashes={p: C.file_sha(p) for p in settings["code_hashes"]},
                inference_code_hashes=model["code_hashes"],
                policy_file_sha=C.file_sha(POLICY),
            )
            settings = C.seal(settings, "settings_sha")
            C.write(SETTINGS, settings)
            # This process imported the pre-patch validators; judge the new files with fresh code.
            _verify_fresh(today)
            _move_day_state(day_state, plan["settings_sha"], settings["settings_sha"])
            C.require(
                not check(today=today, allow_meeting_day=allow_meeting_day)["stale_pins"],
                "RELEASE206_PINS_STILL_STALE",
            )
            result = {
                **plan,
                "kind": "NATIVE_REFRESH206_RELEASE_V1",
                "after_file_shas": {name: C.file_sha(path) for name, path in files().items()},
                "settings_sha_after": settings["settings_sha"],
                "day_state_moved": str(day_state) if day_state_before is not None else None,
                "policy_interval_after": AFTER_INTERVAL,
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            # Inside the try: without this record rollback is impossible, so it must not survive alone.
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            for name, path in files().items():
                _write_bytes(path, before[name])
            if day_state_before is not None:
                _write_bytes(day_state, day_state_before)
            if patched:
                _git_apply("-R")
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


AMEND = SPEC / "phase0-amend1.patch"
AMEND_BASE = SPEC / "phase0-amend1.base-sha256.txt"
AMEND_AFTER = SPEC / "phase0-amend1.after-sha256.txt"


def _repin(model_extra=()):
    """Re-pin the activation and the settings to the files on disk; returns the new settings."""
    model = C.read(MODEL)
    pinned = [*model["code_hashes"], *map(str, model_extra)]
    model["code_hashes"] = {p: C.file_sha(p) for p in dict.fromkeys(pinned)}
    C.write(MODEL, C.seal(model, "activation_sha"))
    settings = C.read(SETTINGS)
    settings.update(
        code_hashes={p: C.file_sha(p) for p in settings["code_hashes"]},
        inference_code_hashes=C.read(MODEL)["code_hashes"],
        policy_file_sha=C.file_sha(POLICY),
    )
    settings = C.seal(settings, "settings_sha")
    C.write(SETTINGS, settings)
    return settings


def amend(out, *, today=None):
    """Phase 0 amendment 1 (2026-12-05): serving paths phase 0 missed (live projection, db CLI gate).

    Runs only on a phase-0 tree; same all-or-nothing discipline as ``apply``.
    """
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
    today = _today(today)
    with ExitStack() as stack:
        _locks(stack)
        plan = check(today=today, allow_meeting_day=True)
        C.require(plan["tree"] == "patched" and plan["policy_interval"] == AFTER_INTERVAL, "RELEASE206_NOT_PATCHED")
        C.require(_matches(AMEND_BASE), "RELEASE206_AMEND_BASE_DIFFERS")
        day_state = _day_state(C.read(SETTINGS), today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        before = {name: path.read_bytes() for name, path in files().items()}
        for name, raw in before.items():
            _write_bytes(out / f"{name}.before.json", raw, immutable=True)
        if day_state_before is not None:
            _write_bytes(out / "day-state.before.json", day_state_before, immutable=True)
        patched = False
        try:
            _git_apply("--check", patch=AMEND)
            _git_apply(patch=AMEND)
            patched = True
            C.require(_matches(AMEND_AFTER), "RELEASE206_AMEND_RESULT_DIFFERS")
            settings = _repin()
            _verify_fresh(today)
            _move_day_state(day_state, plan["settings_sha"], settings["settings_sha"])
            stale = _stale(C.read(MODEL)["code_hashes"]) | _stale(C.read(SETTINGS)["code_hashes"])
            C.require(not stale, "RELEASE206_PINS_STILL_STALE")
            result = {
                **plan,
                "kind": "NATIVE_REFRESH206_AMEND1_V1",
                "after_file_shas": {name: C.file_sha(path) for name, path in files().items()},
                "settings_sha_after": settings["settings_sha"],
                "day_state_moved": str(day_state) if day_state_before is not None else None,
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            for name, path in files().items():
                _write_bytes(path, before[name])
            if day_state_before is not None:
                _write_bytes(day_state, day_state_before)
            if patched:
                _git_apply("-R", patch=AMEND)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def rollback(out, *, today=None, allow_meeting_day=False):
    out = Path(out).absolute()
    release = C.sealed(C.read(out / "release.json"), "release_sha")
    backups = {name: (out / f"{name}.before.json").read_bytes() for name in files()}
    with ExitStack() as stack:
        _locks(stack)
        if not allow_meeting_day:
            _no_meeting(_today(today), C.read(POLICY), C.read(MODEL))
        C.require(
            all(C.file_sha(path) == release["after_file_shas"][name] for name, path in files().items()),
            "RELEASE206_CHANGED_SINCE_APPLY",
        )
        C.require(_matches(AFTER_SHAS), "RELEASE206_PATCHED_FILES_CHANGED")
        _git_apply("-R", "--check")
        for name, path in files().items():
            _write_bytes(path, backups[name])
        _git_apply("-R")
        for moved in filter(None, [release.get("day_state_moved"), str(_day_state(C.read(SETTINGS), _today(today)))]):
            path = Path(moved)
            if path.exists() and C.read(path).get("settings_sha") == release["settings_sha_after"]:
                _move_day_state(path, release["settings_sha_after"], release["settings_sha"])
        C.require(_matches(BASE_SHAS), "RELEASE206_ROLLBACK_NOT_AT_BASE")
        C.load_settings(SETTINGS)
    return {"status": "ROLLED_BACK"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "apply", "rollback", "verify", "amend"))
    parser.add_argument("--day", type=dt.date.fromisoformat)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--allow-meeting-day", action="store_true",
        help="same-day release/rollback: moves today's scheduler state to the new settings binding",
    )
    args = parser.parse_args(argv)
    if args.action == "verify":
        result = verify(args.day or _today(None))
    elif args.action == "amend":
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = amend(args.out)
    elif args.action == "check":
        result = check(allow_meeting_day=args.allow_meeting_day)
    else:
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = (
            apply(args.out, allow_meeting_day=args.allow_meeting_day)
            if args.action == "apply"
            else rollback(args.out, allow_meeting_day=args.allow_meeting_day)
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
