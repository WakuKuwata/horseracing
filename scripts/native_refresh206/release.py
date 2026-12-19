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

Phase 1 (``phase1``, then ``launchd --mode resident``) patches ``service.py`` with the opt-in
history-proof memo, pins ``resident.py`` in the settings, and switches the per-minute launchd job to
the resident loop between two ticks. ``launchd --mode interval --source <resident --out>`` puts the
old plist back; ``rollback --out <phase1 --out>`` then reverses the patch (stop the resident first).

Phase 1b (``server --mode install --worker-pid <pid>``, then ``phase1b``, then restart the ops
worker) starts the resident native service server with the worker's effective environment and
patches ``worker.py`` to hand manual race clicks to it. Undo: ``rollback --out <phase1b --out>``,
restart the worker, ``server --mode remove``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import plistlib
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
    phase0_after = _phase0_after_now()
    base = _matches(BASE_SHAS)
    after = all(p.is_file() and C.file_sha(p) == sha for p, sha in phase0_after.items())
    C.require(base or after, "RELEASE206_PATCHED_FILES_UNEXPECTED")
    stale = _stale(model["code_hashes"]) | _stale(settings["code_hashes"])
    C.require(stale <= set(map(str, phase0_after)), "RELEASE206_UNRELATED_PINNED_CODE_CHANGED")
    return {
        "today": today.isoformat(),
        "tree": "base" if base else "patched",
        "stale_pins": sorted(stale),
        "policy_interval": policy[INTERVAL_KEY],
        "model_activation_sha": model["activation_sha"],
        "settings_sha": settings["settings_sha"],
        "ten_am_policy_pin": _ten_am_pin(),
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


def _repin(model_extra=(), settings_extra=()):
    """Re-pin the activation and the settings to the files on disk; returns the new settings."""
    model = C.read(MODEL)
    pinned = [*model["code_hashes"], *map(str, model_extra)]
    model["code_hashes"] = {p: C.file_sha(p) for p in dict.fromkeys(pinned)}
    C.write(MODEL, C.seal(model, "activation_sha"))
    settings = C.read(SETTINGS)
    pinned = [*settings["code_hashes"], *map(str, settings_extra)]
    settings.update(
        code_hashes={p: C.file_sha(p) for p in dict.fromkeys(pinned)},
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
    return _patch_release(
        out, today=today, kind="NATIVE_REFRESH206_AMEND1_V1", allow_meeting_day=True,
    )


PHASE1 = SPEC / "phase1.patch"
PHASE1_BASE = SPEC / "phase1.base-sha256.txt"
PHASE1_AFTER = SPEC / "phase1.after-sha256.txt"
RESIDENT = ROOT / "scripts/native_refresh206/resident.py"


def phase1(out, *, today=None, allow_meeting_day=False):
    """Phase 1: ``service.py``'s opt-in history-proof memo, and ``resident.py`` pinned in the
    scheduler settings. Changes nothing a per-minute run does; ``launchd`` switches the job."""
    return _patch_release(
        out, today=today, kind="NATIVE_REFRESH206_PHASE1_V1", allow_meeting_day=allow_meeting_day,
        settings_extra=(RESIDENT,),
    )


PHASE1B = SPEC / "phase1b.patch"
PHASE1B_BASE = SPEC / "phase1b.base-sha256.txt"
PHASE1B_AFTER = SPEC / "phase1b.after-sha256.txt"
SERVER = ROOT / "scripts/native_refresh206/server.py"
SPOOL_CLIENT = ROOT / "ops/src/horseracing_ops/native_spool206.py"


def phase1b(out, *, today=None, allow_meeting_day=False):
    """Phase 1b: the ops worker hands manual race clicks to the resident server. Pins the server,
    the shared resident module and the ops client with the inference code. Restart the worker after."""
    C.require(_matches(PHASE1_AFTER), "RELEASE206_PHASE1_NOT_RELEASED")
    return _patch_release(
        out, today=today, kind="NATIVE_REFRESH206_PHASE1B_V1", allow_meeting_day=allow_meeting_day,
        model_extra=(SERVER, RESIDENT, SPOOL_CLIENT),
    )


AMEND2 = SPEC / "amend2.patch"
AMEND2_BASE = SPEC / "amend2.base-sha256.txt"
AMEND2_AFTER = SPEC / "amend2.after-sha256.txt"


def amend2(out, *, today=None, allow_meeting_day=False):
    """Amendment 2 (2026-12-05): ``jrdb_morning184/history.py`` finds a day's entry manifest from
    its registered receipt, so the eve forecast (its own artifact root) finds the morning
    scheduler's collector manifest. ``history.py`` is pinned in the scheduler settings."""
    return _patch_release(
        out, today=today, kind="NATIVE_REFRESH206_AMEND2_V1", allow_meeting_day=allow_meeting_day,
    )


PHASE2 = SPEC / "phase2.patch"
PHASE2_BASE = SPEC / "phase2.base-sha256.txt"
PHASE2_AFTER = SPEC / "phase2.after-sha256.txt"


def phase2(out, *, today=None, allow_meeting_day=False):
    """Phase 2: the live quote is posted from the D day list's 単複 link (8 → 6 requests).
    ``official.py`` is pinned in the model activation, ``navigate.py`` in the scheduler settings;
    the resident scheduler and server restart themselves on the source change."""
    return _patch_release(
        out, today=today, kind="NATIVE_REFRESH206_PHASE2_V1", allow_meeting_day=allow_meeting_day,
    )


#: Later releases that change files phase 0 also changed (phase 2: official.py).
SUPERSEDING_KINDS = ("NATIVE_REFRESH206_PHASE2_V1",)


#: The same for releases kept outside this module (219: the 2027 extension changes scheduler.py and
#: the activation contract; its input-crossing patch and the annual-model code are supersets of that
#: list, each of the one before). In release order.
SUPERSEDING_LISTS = (
    "scripts/rollover219/extension.after-sha256.txt",
    "scripts/rollover219/crossing.after-sha256.txt",
    "scripts/rollover219/annual.after-sha256.txt",
    "specs/206-native-refresh-throughput/quote-window.after-sha256.txt",
    "specs/206-native-refresh-throughput/jockey-change.after-sha256.txt",
    "specs/206-native-refresh-throughput/race-scoped-changes.after-sha256.txt",
    "specs/206-native-refresh-throughput/t30-manual-refresh.after-sha256.txt",
    "specs/206-native-refresh-throughput/jockey-without-jra-id.after-sha256.txt",
)


def _phase0_after_now():
    """Phase 0's after list, where a later release that is fully applied (its whole after list
    matches) supplies the expected bytes of the files it changed."""
    shas = dict(_shas(AFTER_SHAS))
    for kind in SUPERSEDING_KINDS:
        _patch, _base, later = _patch_set(kind)
        if Path(later).is_file() and _matches(later):
            shas.update(_shas(later))
    for name in SUPERSEDING_LISTS:
        # Only the bytes expected of phase 0's own files move: 219's other files stay outside
        # what a later release may find stale and re-pin.
        if (ROOT / name).is_file() and _matches(ROOT / name):
            shas.update({path: sha for path, sha in _shas(ROOT / name).items() if path in shas})
    return shas


def _patch_set(kind):
    """(patch, base list, after list) of a release kind, read late so tests can redirect them."""
    return {
        "NATIVE_REFRESH206_RELEASE_V1": (PATCH, BASE_SHAS, AFTER_SHAS),
        "NATIVE_REFRESH206_AMEND1_V1": (AMEND, AMEND_BASE, AMEND_AFTER),
        "NATIVE_REFRESH206_PHASE1_V1": (PHASE1, PHASE1_BASE, PHASE1_AFTER),
        "NATIVE_REFRESH206_PHASE1B_V1": (PHASE1B, PHASE1B_BASE, PHASE1B_AFTER),
        "NATIVE_REFRESH206_AMEND2_V1": (AMEND2, AMEND2_BASE, AMEND2_AFTER),
        "NATIVE_REFRESH206_PHASE2_V1": (PHASE2, PHASE2_BASE, PHASE2_AFTER),
    }[kind]


def _patch_release(out, *, today, kind, allow_meeting_day, settings_extra=(), model_extra=()):
    """A code patch on a phase-0 tree, re-pinned; all or nothing under both locks."""
    patch, base, after = _patch_set(kind)
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
    today = _today(today)
    with ExitStack() as stack:
        _locks(stack)
        plan = check(today=today, allow_meeting_day=allow_meeting_day)
        C.require(plan["tree"] == "patched" and plan["policy_interval"] == AFTER_INTERVAL, "RELEASE206_NOT_PATCHED")
        C.require(_matches(base), "RELEASE206_AMEND_BASE_DIFFERS")
        day_state = _day_state(C.read(SETTINGS), today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        before = {name: path.read_bytes() for name, path in files().items()}
        for name, raw in before.items():
            _write_bytes(out / f"{name}.before.json", raw, immutable=True)
        if day_state_before is not None:
            _write_bytes(out / "day-state.before.json", day_state_before, immutable=True)
        patched = False
        try:
            _git_apply("--check", patch=patch)
            _git_apply(patch=patch)
            patched = True
            C.require(_matches(after), "RELEASE206_AMEND_RESULT_DIFFERS")
            settings = _repin(model_extra=model_extra, settings_extra=settings_extra)
            _verify_fresh(today)
            _move_day_state(day_state, plan["settings_sha"], settings["settings_sha"])
            stale = _stale(C.read(MODEL)["code_hashes"]) | _stale(C.read(SETTINGS)["code_hashes"])
            C.require(not stale, "RELEASE206_PINS_STILL_STALE")
            result = {
                **plan,
                "kind": kind,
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
                _git_apply("-R", patch=patch)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def rollback(out, *, today=None, allow_meeting_day=False):
    out = Path(out).absolute()
    release = C.sealed(C.read(out / "release.json"), "release_sha")
    backups = {name: (out / f"{name}.before.json").read_bytes() for name in files()}
    patch, base, after = _patch_set(release.get("kind", "NATIVE_REFRESH206_RELEASE_V1"))
    with ExitStack() as stack:
        _locks(stack)
        if not allow_meeting_day:
            _no_meeting(_today(today), C.read(POLICY), C.read(MODEL))
        # The resident loop calls the memo this rollback removes: switch launchd back first.
        C.require(
            release.get("kind") != "NATIVE_REFRESH206_PHASE1_V1"
            or not PLIST.exists() or not _runs_resident(PLIST.read_bytes()),
            "RELEASE206_RESIDENT_STILL_INSTALLED",
        )
        C.require(
            all(C.file_sha(path) == release["after_file_shas"][name] for name, path in files().items()),
            "RELEASE206_CHANGED_SINCE_APPLY",
        )
        C.require(_matches(after), "RELEASE206_PATCHED_FILES_CHANGED")
        _git_apply("-R", "--check", patch=patch)
        for name, path in files().items():
            _write_bytes(path, backups[name])
        _git_apply("-R", patch=patch)
        for moved in filter(None, [release.get("day_state_moved"), str(_day_state(C.read(SETTINGS), _today(today)))]):
            path = Path(moved)
            if path.exists() and C.read(path).get("settings_sha") == release["settings_sha_after"]:
                _move_day_state(path, release["settings_sha_after"], release["settings_sha"])
        C.require(_matches(base), "RELEASE206_ROLLBACK_NOT_AT_BASE")
        C.load_settings(SETTINGS)
    # A phase-0 rollback puts the 10 s policy back: the 10 o'clock pin then needs `tenam --mode remove`
    # (`check` reports it as ten_am_policy_pin).
    return {"status": "ROLLED_BACK"}


#: The 10 o'clock purchase job pins the source policy's sha in its sealed release and stops with
#: TEN_AM_SOURCE_POLICY_CHANGED once phase 0 rewrote the policy (12/06 lost its 10 o'clock run).
TEN_AM_RELEASE = ROOT / "artifacts/sk-10am-purchase-live/release.json"
RELEASE206_OUT = ROOT / "artifacts/native-refresh206"
#: launchd starts the job at 09:57 every day and it reads the release before any lock of its own:
#: a re-pin stays outside this window and holds the lock the winner-release updater holds.
TEN_AM_QUIET = (dt.time(9, 40), dt.time(10, 45))
TEN_AM_KIND = "NATIVE_REFRESH206_TEN_AM_REPIN_V1"


def _ten_am_lock():
    return TEN_AM_RELEASE.parent / "winner-release.lock"


def _ten_am_pin():
    """'current' / 'stale' / 'absent': whether the 10 o'clock release pins today's policy bytes."""
    if not TEN_AM_RELEASE.is_file():
        return "absent"
    pinned = C.read(TEN_AM_RELEASE).get("source_policy", {})
    return "current" if pinned == {"path": str(POLICY), "sha256": C.file_sha(POLICY)} else "stale"


def _phase0_policy_before(pinned_sha, current_sha):
    """The policy a sealed phase-0 release replaced (its before copy is the 10 o'clock pin) and
    left in place (its after sha is today's policy). A before copy without its record is not proof."""
    for record_path in sorted(RELEASE206_OUT.glob("*/release.json"), reverse=True):
        try:
            record = C.sealed(C.read(record_path), "release_sha")
        except (C.AutomationNotReady, OSError, ValueError):
            continue
        before = record_path.parent / "policy.before.json"
        if (record.get("kind") == "NATIVE_REFRESH206_RELEASE_V1" and before.is_file()
                and C.file_sha(before) == pinned_sha
                and record.get("after_file_shas", {}).get("policy") == current_sha):
            return C.read(before), record_path
    C.require(False, "RELEASE206_TEN_AM_POLICY_NOT_FROM_206")


def _ten_am_guard(today, now):
    _no_meeting(today, C.read(POLICY), C.read(MODEL))
    clock = (now or dt.datetime.now(JST)).astimezone(JST).time()
    C.require(not TEN_AM_QUIET[0] <= clock < TEN_AM_QUIET[1], "RELEASE206_TEN_AM_JOB_WINDOW")


def _put(path, raw):
    """Write once, or accept an earlier complete write of the same bytes (a retried archive)."""
    if path.exists():
        C.require(path.read_bytes() == raw, "RELEASE206_TEN_AM_ARCHIVE_DIFFERS")
    else:
        _write_bytes(path, raw, immutable=True)


def ten_am(out, *, mode, today=None, now=None):
    """Re-pin (install) or restore (remove) the 10 o'clock release's source policy pin.

    Non-meeting days only, outside the job's 09:40-10:45 window, under the winner-release lock.
    install moves only a pin a sealed phase-0 release broke (the pinned bytes are its before copy,
    today's policy is its after sha, and the two differ in the JRA interval alone). The plan with
    both release bytes is fixed in ``out`` before the switch, so a re-run with the same ``out``
    finishes an interrupted one. remove only restores once the policy is back at the old pin."""
    out = Path(out).absolute()
    today = _today(today)
    _ten_am_guard(today, now)
    with C.lock(_ten_am_lock()):
        if mode == "remove":
            return _ten_am_remove(out)
        return _ten_am_install(out, today)


def _ten_am_install(out, today):
    plan_path = out / "plan.json"
    if plan_path.exists():
        plan = C.sealed(C.read(plan_path), "plan_sha")
        before_raw = (out / "ten-am-release.before.json").read_bytes()
        after_raw = (out / "ten-am-release.after.json").read_bytes()
        C.require(C.file_sha(out / "ten-am-release.before.json") == plan["before_file_sha"]
                  and C.file_sha(out / "ten-am-release.after.json") == plan["after_file_sha"],
                  "RELEASE206_TEN_AM_PLAN_DIFFERS")
    else:
        C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
        before_raw = TEN_AM_RELEASE.read_bytes()
        release = C.sealed(C.read(TEN_AM_RELEASE), "release_sha")
        pinned = release["source_policy"]
        C.require(release["status"] == "ACTIVE" and pinned["path"] == str(POLICY),
                  "RELEASE206_TEN_AM_RELEASE_UNEXPECTED")
        C.require(_ten_am_pin() == "stale", "RELEASE206_TEN_AM_PIN_ALREADY_CURRENT")
        settings = C.sealed(C.read(SETTINGS), "settings_sha")
        policy_sha = C.file_sha(POLICY)
        C.require(settings["policy_file_sha"] == policy_sha
                  and settings.get("policy_path", str(POLICY)) == str(POLICY), "RELEASE206_POLICY_NOT_RELEASED")
        before, evidence = _phase0_policy_before(pinned["sha256"], policy_sha)
        now_policy = C.read(POLICY)
        C.require(
            {k: v for k, v in before.items() if k != INTERVAL_KEY}
            == {k: v for k, v in now_policy.items() if k != INTERVAL_KEY}
            and before.get(INTERVAL_KEY) == BEFORE_INTERVAL and now_policy.get(INTERVAL_KEY) == AFTER_INTERVAL,
            "RELEASE206_TEN_AM_POLICY_DIFFERS_BEYOND_INTERVAL",
        )
        code = Path(release["implementation"]["path"])
        C.require(C.file_sha(code) == release["implementation"]["sha256"], "RELEASE206_TEN_AM_CODE_CHANGED")
        archive = TEN_AM_RELEASE.parent / "revisions" / release["release_sha"]
        _put(archive / "release.json", before_raw)
        _put(archive / code.name, code.read_bytes())
        body = {k: v for k, v in release.items() if k != "release_sha"}
        body.update(
            source_policy={"path": str(POLICY), "sha256": policy_sha},
            previous_release={"path": str(archive / "release.json"), "sha256": C.file_sha(archive / "release.json")},
            previous_implementation={"path": str(archive / code.name), "sha256": C.file_sha(archive / code.name)},
        )
        after_raw = C.canonical(C.seal(body, "release_sha")) + b"\n"
        _write_bytes(out / "ten-am-release.before.json", before_raw, immutable=True)
        _write_bytes(out / "ten-am-release.after.json", after_raw, immutable=True)
        plan = C.seal({
            "kind": TEN_AM_KIND, "today": today.isoformat(), "evidence": str(evidence),
            "before_file_sha": C.file_sha(out / "ten-am-release.before.json"),
            "after_file_sha": C.file_sha(out / "ten-am-release.after.json"),
            "release_sha_before": release["release_sha"],
            "release_sha_after": json.loads(after_raw)["release_sha"],
            "policy_sha_before": pinned["sha256"], "policy_sha_after": policy_sha,
        }, "plan_sha")
        C.write(plan_path, plan, immutable=True)
    current = C.file_sha(TEN_AM_RELEASE)
    C.require(current in {plan["before_file_sha"], plan["after_file_sha"]}, "RELEASE206_TEN_AM_RELEASE_MOVED")
    if current == plan["before_file_sha"]:
        _write_bytes(TEN_AM_RELEASE, after_raw)
    C.sealed(C.read(TEN_AM_RELEASE), "release_sha")
    C.require(_ten_am_pin() == "current", "RELEASE206_TEN_AM_PIN_STILL_STALE")
    record = {k: v for k, v in plan.items() if k != "plan_sha"}
    record["applied_at"] = dt.datetime.now(dt.UTC).isoformat()
    if not (out / "release.json").exists():
        C.write(out / "release.json", C.seal(record, "release_sha"), immutable=True)
    return record


def _ten_am_remove(out):
    record = C.sealed(C.read(out / "release.json"), "release_sha")
    C.require(record["kind"] == TEN_AM_KIND, "RELEASE206_NOT_A_TEN_AM_REPIN")
    backup = out / "ten-am-release.before.json"
    C.require(C.file_sha(backup) == record["before_file_sha"], "RELEASE206_TEN_AM_BACKUP_DIFFERS")
    old = C.sealed(C.read(backup), "release_sha")
    C.require(old["release_sha"] == record["release_sha_before"], "RELEASE206_TEN_AM_BACKUP_DIFFERS")
    C.require(C.file_sha(TEN_AM_RELEASE) == record["after_file_sha"], "RELEASE206_CHANGED_SINCE_APPLY")
    # Restoring the old pin while the policy is still at 5 s would break the job again.
    C.require(C.file_sha(POLICY) == old["source_policy"]["sha256"], "RELEASE206_TEN_AM_POLICY_NOT_RESTORED")
    _write_bytes(TEN_AM_RELEASE, backup.read_bytes())
    C.require(C.file_sha(TEN_AM_RELEASE) == record["before_file_sha"], "RELEASE206_ROLLBACK_DIFFERS")
    return {"status": "ROLLED_BACK", "ten_am_pin": _ten_am_pin()}


LAUNCHD_LABEL = "jp.horseracing.jrdb-morning184"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
SCHEDULER_MODULE, RESIDENT_MODULE = "scripts.jrdb_morning184.scheduler", "scripts.native_refresh206.resident"


NO_PYC = ROOT / "artifacts/native-refresh206/no-pyc"  # never created: imports compile from source


def resident_plist(old):
    """The per-minute job's plist, turned into the KeepAlive resident loop with the same arguments."""
    args = old.get("ProgramArguments", [])
    C.require(
        old.get("Label") == LAUNCHD_LABEL and args[1:3] == ["-m", SCHEDULER_MODULE] and "--send" in args
        and old.get("StartInterval") == 60 and "KeepAlive" not in old,
        "RELEASE206_PLIST_UNEXPECTED",
    )
    new = {k: v for k, v in old.items() if k != "StartInterval"}
    new.update(
        ProgramArguments=[args[0], "-m", RESIDENT_MODULE, *args[3:]],
        KeepAlive=True,
        ThrottleInterval=30,
        # SIGTERM inside a tick is deferred to its end; the race deadline is 590 s.
        ExitTimeOut=660,
        EnvironmentVariables={
            **old.get("EnvironmentVariables", {}),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(NO_PYC),
        },
    )
    return new


def _plist_settings(raw):
    args = plistlib.loads(raw).get("ProgramArguments", [])
    return Path(args[args.index("--settings") + 1]) if "--settings" in args else None


def _runs_resident(raw):
    return RESIDENT_MODULE in plistlib.loads(raw).get("ProgramArguments", [])


def _launchctl(*args):
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _wait_lock(stack, *, attempts=450, pause=2.0, sleep=None):
    """The scheduler lock is free only between ticks; switching then never kills a running tick."""
    import time

    settings = C.sealed(C.read(SETTINGS), "settings_sha")
    for _ in range(attempts):
        try:
            stack.enter_context(C.lock(Path(settings["artifact_root"]) / "scheduler.lock"))
            return
        except C.AutomationNotReady as error:
            if str(error) != "AUTOMATION_ALREADY_ACTIVE":
                raise
            (sleep or time.sleep)(pause)
    raise C.AutomationNotReady("RELEASE206_SCHEDULER_LOCK_BUSY")


def _switch_plan(mode, source, old):
    """Every precondition, judged again once the lock is held (a rollback may have run meanwhile)."""
    C.require(_plist_settings(old) == SETTINGS, "RELEASE206_PLIST_SETTINGS_DIFFER")
    if mode == "resident":
        C.require(_matches(PHASE1_AFTER), "RELEASE206_PHASE1_NOT_RELEASED")
        C.require(
            C.read(SETTINGS)["code_hashes"].get(str(RESIDENT)) == C.file_sha(RESIDENT),
            "RELEASE206_RESIDENT_NOT_PINNED",
        )
        return plistlib.dumps(resident_plist(plistlib.loads(old)))
    C.require(mode == "interval" and source is not None, "RELEASE206_LAUNCHD_MODE_INVALID")
    record = C.sealed(C.read(Path(source) / "launchd.json"), "launchd_sha")
    C.require(record["mode"] == "resident" and C.file_sha(PLIST) == record["plist_after_sha"],
              "RELEASE206_PLIST_CHANGED_SINCE_SWITCH")
    return (Path(source) / "plist.before").read_bytes()


def launchd(out, *, mode, source=None, today=None, allow_meeting_day=False, launchctl=_launchctl,
            sleep=None):
    """``resident``: switch the job to the resident loop (phase 1 must be released). ``interval``:
    put back the plist bytes a ``resident`` switch saved under ``source``."""
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
    today = _today(today)
    if not allow_meeting_day:
        _no_meeting(today, C.read(POLICY), C.read(MODEL))
    _switch_plan(mode, source, PLIST.read_bytes())  # fail early, before waiting for the lock
    target, job = f"gui/{os.getuid()}", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"

    def load(raw):
        _write_bytes(PLIST, raw)
        launchctl("bootout", job)  # a job that is not loaded is fine; checked just below
        C.require(launchctl("print", job).returncode != 0, "RELEASE206_LAUNCHD_BOOTOUT_FAILED")
        C.require(launchctl("bootstrap", target, str(PLIST)).returncode == 0,
                  "RELEASE206_LAUNCHD_BOOTSTRAP_FAILED")

    with ExitStack() as stack:
        _wait_lock(stack, sleep=sleep)
        old = PLIST.read_bytes()
        new = _switch_plan(mode, source, old)
        _write_bytes(out / "plist.before", old, immutable=True)
        try:
            load(new)
            record = {
                "mode": mode,
                "plist": str(PLIST),
                "plist_before_sha": C.file_sha(out / "plist.before"),
                "plist_after_sha": C.file_sha(PLIST),
                "switched_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "launchd.json", C.seal(record, "launchd_sha"), immutable=True)
        except BaseException as error:
            (out / "launchd.json").unlink(missing_ok=True)
            try:
                load(old)
            except BaseException:
                raise C.AutomationNotReady("RELEASE206_LAUNCHD_RECOVERY_FAILED") from error
            raise
    return record


SERVER_LABEL = "jp.horseracing.native-refresh206-server"
SERVER_PLIST = Path.home() / "Library/LaunchAgents" / f"{SERVER_LABEL}.plist"
SERVER_MODULE = "scripts.native_refresh206.server"
THREAD_LIMITS = {name: "1" for name in (
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)}
APPLY_POLICY = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "import scripts.source_operations_172 as W\n"
    "W.apply_policy(W.load_policy(Path(sys.argv[1])))\n"
    "keys = set(sys.argv[2].split(','))\n"
    "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('HORSERACING_') or k in keys}))\n"
)


def worker_environment(pid, *, run=subprocess.run):
    """The ``HORSERACING_*`` environment the ops worker hands its service children: its start
    environment (``ps eww``) with the 172 wrapper's ``apply_policy`` applied, as the wrapper does
    in-process (those writes are not visible to ``ps``). The server must run with exactly this."""
    shown = run(["ps", "eww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    C.require(shown.returncode == 0 and "source_operations_172.py worker" in shown.stdout,
              "RELEASE206_NOT_THE_OPS_WORKER")
    from scripts.native_refresh206.server import NETWORK_KEYS

    initial = dict(
        token.split("=", 1) for token in shown.stdout.split()
        if "=" in token and (token.startswith("HORSERACING_") or token.split("=", 1)[0] in NETWORK_KEYS)
    )
    applied = run(
        [str(ROOT / "ops/.venv/bin/python"), "-c", APPLY_POLICY, str(POLICY), ",".join(NETWORK_KEYS)],
        cwd=ROOT, env={**initial, "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
    )
    C.require(applied.returncode == 0, "RELEASE206_WORKER_POLICY_REPLAY_FAILED")
    environment = json.loads(applied.stdout.strip().splitlines()[-1])
    C.require(
        environment.get("HORSERACING_SOURCE_POLICY_PATH") == str(POLICY)
        and environment.get("HORSERACING_SOURCE180_DATABASE_PROFILE")
        and environment.get("HORSERACING_SOURCE180_MODEL_CONFIG", str(MODEL)) == str(MODEL),
        "RELEASE206_WORKER_ENVIRONMENT_UNEXPECTED",
    )
    return environment


def server_plist(environment, python):
    return {
        "Label": SERVER_LABEL,
        "ProgramArguments": [
            python, "-m", SERVER_MODULE,
            "--database-profile", environment["HORSERACING_SOURCE180_DATABASE_PROFILE"],
            "--policy", str(POLICY),
            "--model-config", environment.get("HORSERACING_SOURCE180_MODEL_CONFIG", str(MODEL)),
        ],
        "EnvironmentVariables": {
            **THREAD_LIMITS, **environment,
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPYCACHEPREFIX": str(NO_PYC),
        },
        "KeepAlive": True,
        "RunAtLoad": True,
        "ThrottleInterval": 30,
        "ExitTimeOut": 660,
        "Umask": 63,
        "WorkingDirectory": str(ROOT),
        "StandardOutPath": str(ROOT / "artifacts/native-refresh206/server/stdout.log"),
        "StandardErrorPath": str(ROOT / "artifacts/native-refresh206/server/stderr.log"),
    }


def server(out, *, mode, worker_pid=None, launchctl=_launchctl, environment=None):
    """``install``: start the resident server with the worker's effective environment (phase 1
    must be released; until ``phase1b`` the worker never calls it). ``remove``: stop and delete it."""
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE206_OUTPUT_EXISTS")
    target, job = f"gui/{os.getuid()}", f"gui/{os.getuid()}/{SERVER_LABEL}"
    if mode == "install":
        C.require(_matches(PHASE1_AFTER), "RELEASE206_PHASE1_NOT_RELEASED")
        C.require(not SERVER_PLIST.exists(), "RELEASE206_SERVER_ALREADY_INSTALLED")
        environment = environment or worker_environment(worker_pid)
        raw = plistlib.dumps(server_plist(environment, str(ROOT / "live/.venv/bin/python")))
        (ROOT / "artifacts/native-refresh206/server").mkdir(parents=True, exist_ok=True, mode=0o700)
        _write_bytes(SERVER_PLIST, raw)
        try:
            launchctl("bootout", job)
            C.require(launchctl("bootstrap", target, str(SERVER_PLIST)).returncode == 0,
                      "RELEASE206_LAUNCHD_BOOTSTRAP_FAILED")
        except BaseException:
            launchctl("bootout", job)
            SERVER_PLIST.unlink(missing_ok=True)
            raise
        record = {"mode": mode, "plist_sha": C.file_sha(SERVER_PLIST),
                  "environment_keys": sorted(environment)}
    else:
        C.require(mode == "remove" and SERVER_PLIST.exists(), "RELEASE206_SERVER_NOT_INSTALLED")
        _write_bytes(out / "server.plist.before", SERVER_PLIST.read_bytes(), immutable=True)
        launchctl("bootout", job)
        C.require(launchctl("print", job).returncode != 0, "RELEASE206_LAUNCHD_BOOTOUT_FAILED")
        SERVER_PLIST.unlink()
        record = {"mode": mode}
    record["switched_at"] = dt.datetime.now(dt.UTC).isoformat()
    C.write(out / "server.json", C.seal(record, "server_sha"), immutable=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("check", "apply", "rollback", "verify", "amend", "amend2", "phase1", "launchd", "phase1b", "server", "phase2", "tenam")
    )
    parser.add_argument("--day", type=dt.date.fromisoformat)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("resident", "interval", "install", "remove"))
    parser.add_argument("--worker-pid", type=int, help="server --mode install: the running ops worker")
    parser.add_argument("--source", type=Path, help="launchd --mode interval: the resident switch's --out")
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
    elif args.action == "amend2":
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = amend2(args.out, allow_meeting_day=args.allow_meeting_day)
    elif args.action == "phase2":
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = phase2(args.out, allow_meeting_day=args.allow_meeting_day)
    elif args.action == "tenam":
        C.require(args.out is not None and args.mode in {"install", "remove"}, "RELEASE206_OUT_REQUIRED")
        C.require(not args.allow_meeting_day, "RELEASE206_TEN_AM_NEVER_ON_A_MEETING_DAY")
        result = ten_am(args.out, mode=args.mode)
    elif args.action == "phase1":
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = phase1(args.out, allow_meeting_day=args.allow_meeting_day)
    elif args.action == "phase1b":
        C.require(args.out is not None, "RELEASE206_OUT_REQUIRED")
        result = phase1b(args.out, allow_meeting_day=args.allow_meeting_day)
    elif args.action == "server":
        C.require(args.out is not None and args.mode in {"install", "remove"}, "RELEASE206_OUT_REQUIRED")
        C.require(args.mode == "remove" or args.worker_pid is not None, "RELEASE206_WORKER_PID_REQUIRED")
        result = server(args.out, mode=args.mode, worker_pid=args.worker_pid)
    elif args.action == "launchd":
        C.require(args.out is not None and args.mode is not None, "RELEASE206_OUT_REQUIRED")
        result = launchd(args.out, mode=args.mode, source=args.source, allow_meeting_day=args.allow_meeting_day)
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
