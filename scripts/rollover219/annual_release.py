"""219 stage 2b, code only: the code that can serve the 2027 models, with none of them chosen yet.

Stage 1 (``release.py``) keeps the 2026 models serving after 2026-12-31 under a sealed extension;
stage 2a (``crossing.py``) lets their past/relative inputs cross the year. Stage 2b retrains the
same procedure as a 2027 model year (``scripts/rollover219/annual``) and serves it from a day a
sealed annual record names (``horseracing_eval.annual_vintage219``).

This tool applies only the code: ``annual.patch`` teaches the loader, the service, the eve
forecast and the receipt checks to read an annual record. The activation gets none here: with no
record every day serves exactly what it served before (the 2026 extension and its last day), and
the served 2026 day must predict bit for bit as before (stage 1's replay probe). Sealing the
record is a later, separately approved step, after G3 and the manifest is COMPLETE.

    status     read-only: which state the tree is in
    verify     fresh process on an annual-code tree: pins, the model year per day with no record,
               the last day unchanged, and the served 2026 day predicted again
    rehearse   everything apply does up to the fresh verification, then a deliberate stop: 206
               restores every byte under the same locks (only on a stage-2a tree)
    apply      the patch and the re-pin, all or nothing (only on a stage-2a tree, 10:45-18:30
               JST, not on a meeting day)
    rollback   206's exact restore; possible only until the activation next changes
    unapply    later than that: reverse the patch and drop the pin; refused while the activation
               holds an annual record (withdraw that first)

The record (after G3, on an annual-code tree; each run needs the user's approval on the day):

    register   seal the annual record (a COMPLETE manifest, the approval day, the first day) into the
               activation, approve the calendar's meeting days after the extension's expiry for
               capture (like stage 1 did for its days), pin the annual loader and the manifest
               check, and move the settings' expiry to 2027-12-31; all or nothing, then a fresh
               check that loads the 2027 models and replays the served 2026 day
    rehearse-register   the same up to the fresh check, then every byte restored
    withdraw   drop the record and those pins; the expiry returns to the extension's. The capture
               days stay (as stage 1's revoke leaves its own). Days from the first day on serve the
               2026 models again while the extension covers them, and nothing after it.

Rewriting the policy leaves the 10 o'clock release's pin of the policy stale, as stage 1 did: the
record keeps the policy's bytes before (``policy.before.json``) and the days it added, which is
what a 223-style re-pin of the 10 o'clock release needs, on the same day.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.jrdb_morning184 import common as C
from scripts.rollover219 import crossing as Y
from scripts.rollover219 import release as Z

R = Z.R
KIND = "ROLLOVER219_ANNUAL_CODE_V1"
UNAPPLY_KIND = "ROLLOVER219_ANNUAL_CODE_UNAPPLY_V1"
REHEARSAL_KIND = "ROLLOVER219_ANNUAL_CODE_REHEARSAL_V1"
HERE = Path(__file__).resolve().parent
PATCH = HERE / "annual.patch"
#: Stage 2a's whole after list, the seven files this patch touches and the two it reads unchanged.
BASE_SHAS = HERE / "annual.base-sha256.txt"
AFTER_SHAS = HERE / "annual.after-sha256.txt"
RECORD = "eval/src/horseracing_eval/annual_vintage219.py"
RECORD_KEY = "annual_vintage"
REGISTER_KIND = "ROLLOVER219_ANNUAL_RECORD_V1"
REGISTER_REHEARSAL_KIND = "ROLLOVER219_ANNUAL_RECORD_REHEARSAL_V1"
WITHDRAW_KIND = "ROLLOVER219_ANNUAL_RECORD_WITHDRAW_V1"
#: Pinned only while a record is sealed: the 2027 loader and the manifest check it runs.
RECORD_CODE = (
    "training/src/horseracing_training/annual219/serving.py",
    "scripts/rollover219/annual/manifest.py",
)
MANIFEST_ROOT = R.ROOT / "artifacts/rollover219"

_previous_patch_set = R._patch_set


def _patch_set(kind):
    if kind == KIND:
        return PATCH, BASE_SHAS, AFTER_SHAS
    return _previous_patch_set(kind)


R._patch_set = _patch_set


def _record_module():
    return (R.ROOT / RECORD).resolve()


def _tree():
    if R._matches(AFTER_SHAS):
        return "annual"
    return "crossing" if R._matches(BASE_SHAS) else "other"


def _file_shas():
    return {name: C.file_sha(path) for name, path in R.files().items()}


# --- verification -----------------------------------------------------------------------------------


def verify():
    """Fresh process, annual-code tree, no annual record. Nothing is written; no HTTP; no database."""
    from horseracing_eval import annual_vintage219 as A
    from horseracing_training.source_exclusive180 import production

    V = Z._contract()
    C.require(_tree() == "annual", "ROLLOVER219_ANNUAL_CODE_NOT_APPLIED")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings, _, _policy = C.load_settings(R.SETTINGS)
    C.require(RECORD_KEY not in model, "ROLLOVER219_ANNUAL_RECORD_ALREADY_SEALED")
    value = V.validate(model, check_evidence=True)
    C.require(value is not None, "ROLLOVER219_NOT_EXTENDED")
    record = str(_record_module())
    C.require(record in model["code_hashes"] and record in settings["code_hashes"], "ROLLOVER219_ANNUAL_NOT_PINNED")
    production._code_pins(model)
    expires = dt.date.fromisoformat(value["expires"])
    replay_day = Z._replay_day(model)
    days = [replay_day, V.REGISTERED_THROUGH, V.FIRST_DAY, expires]
    vintages = {d.isoformat(): A.vintage_for_day(model, d) for d in days}
    C.require(
        list(vintages.values()) == [A.REGISTERED, A.REGISTERED, A.EXTENDED, A.EXTENDED]
        and V.last_day(model) == V.extension_last_day(model) == A.last_day(model) == expires
        and A.validate(model) is None,
        "ROLLOVER219_ANNUAL_CODE_CHANGES_A_DAY",
    )
    try:
        A.vintage_for_day(model, expires + dt.timedelta(days=1))
        refused = False
    except ValueError:
        refused = True
    C.require(refused, "ROLLOVER219_ANNUAL_CODE_SERVES_PAST_EXPIRY")
    return {
        "status": "VERIFIED",
        "vintages": vintages,
        "last_day": expires.isoformat(),
        "replay": Z.probe(),
    }


def _fresh(action):
    done = subprocess.run(
        [sys.executable, "-m", "scripts.rollover219.annual_release", action],
        cwd=R.ROOT, capture_output=True, text=True,
    )
    C.require(done.returncode == 0, f"ROLLOVER219_FRESH_{action.upper()}_FAILED: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout)


def status():
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    record = str(_record_module())
    tree = _tree()
    pinned = record in model["code_hashes"] and record in settings["code_hashes"]
    return {
        "tree": tree,
        "extended": "vintage_extension" in model,
        "crossing_pinned": str(Y._selector()) in model["code_hashes"],
        "annual_code_pinned": pinned,
        "annual_record_sealed": RECORD_KEY in model,
        "consistent": (tree == "annual") == pinned,
        "stale_pins": sorted(R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"])),
    }


# --- the release ------------------------------------------------------------------------------------


@contextmanager
def _verifying(out, before_probe, record, rehearsal):
    """Inside R._patch_release, after the re-pin: 206's fresh check, then this release's own."""
    fresh = R._verify_fresh

    def verify_all(day):
        fresh(day)
        after = _fresh("verify")
        C.require(after["status"] == "VERIFIED", "ROLLOVER219_FRESH_VERIFY_FAILED")
        # The served 2026 day reads and predicts exactly as it did before the patch.
        C.require(after["replay"] == before_probe, "ROLLOVER219_2026_REPLAY_DIFFERS")
        record["verification"] = after
        stale = R._stale(C.read(R.MODEL)["code_hashes"]) | R._stale(C.read(R.SETTINGS)["code_hashes"])
        C.require(not stale, "RELEASE206_PINS_STILL_STALE")
        record["applied_file_shas"] = _file_shas()
        if rehearsal:
            raise Z._Rehearsed
        C.write(out / "annual-code.json", C.seal({**record, "kind": KIND}, "record_sha"), immutable=True)

    R._verify_fresh = verify_all
    try:
        yield
    finally:
        R._verify_fresh = fresh


def _apply(out, *, today, rehearsal, record):
    today = R._today(today)
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    C.require("vintage_extension" in model, "ROLLOVER219_STAGE1_REQUIRED")
    C.require(str(Y._selector()) in model["code_hashes"], "ROLLOVER219_STAGE2A_REQUIRED")
    C.require(_tree() == "crossing", "ROLLOVER219_TREE_NOT_AT_STAGE2A")
    C.require(str(_record_module()) not in model["code_hashes"], "ROLLOVER219_ANNUAL_ALREADY_PINNED")
    before_probe = Z._fresh("probe")
    record["before_replay"] = before_probe
    try:
        with _verifying(out, before_probe, record, rehearsal):
            result = R._patch_release(
                out, today=today, kind=KIND, allow_meeting_day=False,
                model_extra=[_record_module()], settings_extra=[_record_module()],
            )
    except BaseException:
        (out / "annual-code.json").unlink(missing_ok=True)
        raise
    return result


def _state(before):
    try:
        same = _file_shas() == before and _tree() == "crossing"
    except Exception as error:  # the state itself could not be read
        return f"UNKNOWN ({type(error).__name__})"
    return "RESTORED" if same else "NOT_RESTORED"


def apply(out, *, today=None):
    before = _file_shas()
    try:
        return _apply(out, today=today, rehearsal=False, record={})
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_state(before)}")
        raise


def rehearse(out, *, today=None):
    out = Path(out).absolute()
    before = _file_shas()
    started, record = dt.datetime.now(dt.UTC), {}
    try:
        try:
            _apply(out, today=today, rehearsal=True, record=record)
            C.require(False, "ROLLOVER219_REHEARSAL_DID_NOT_STOP")
        except Z._Rehearsed:
            pass
        after = _file_shas()
        C.require(
            after == before and _tree() == "crossing" and after != record["applied_file_shas"]
            and not (out / "release.json").exists() and not (out / "annual-code.json").exists(),
            "ROLLOVER219_REHEARSAL_DID_NOT_RESTORE",
        )
        C.require(Z._fresh("probe") == record["before_replay"], "ROLLOVER219_REHEARSAL_REPLAY_DIFFERS")
        result = {
            "kind": REHEARSAL_KIND,
            "status": "REHEARSED_AND_RESTORED",
            "applied_file_shas": record["applied_file_shas"],
            "restored_file_shas": after,
            "verification": record["verification"],
            "seconds": round((dt.datetime.now(dt.UTC) - started).total_seconds(), 1),
            "not_exercised": ["R.rollback", "unapply", "day-state move", "release.json", "an annual record"],
        }
        C.write(out / "rehearsal.json", C.seal(result, "rehearsal_sha"), immutable=True)
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_state(before)}")
        raise
    return result


def unapply(out, *, today=None, allow_meeting_day=False):
    """Take the annual code out after the activation has moved on (where ``rollback`` refuses)."""
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    today = R._today(today)
    record = str(_record_module())
    with ExitStack() as stack:
        R._locks(stack)
        if not allow_meeting_day:
            R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        C.require(_tree() == "annual", "ROLLOVER219_ANNUAL_CODE_NOT_APPLIED")
        model, settings = C.read(R.MODEL), C.read(R.SETTINGS)
        # The 2027 models stop only by withdrawing their record, never by pulling the code under it.
        C.require(RECORD_KEY not in model, "ROLLOVER219_ANNUAL_RECORD_STILL_SEALED")
        C.require(
            not R._stale(model["code_hashes"]) and not R._stale(settings["code_hashes"])
            and settings["inference_code_hashes"] == model["code_hashes"]
            and record in model["code_hashes"] and record in settings["code_hashes"],
            "ROLLOVER219_PINS_NOT_CURRENT",
        )
        touched = {str(path) for path in R._shas(AFTER_SHAS)}
        day_state = R._day_state(settings, today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        before = {name: path.read_bytes() for name, path in R.files().items()}
        for name, raw in before.items():
            R._write_bytes(out / f"{name}.before.json", raw, immutable=True)
        reversed_ = False
        try:
            R._git_apply("-R", "--check", patch=PATCH)
            R._git_apply("-R", patch=PATCH)
            reversed_ = True
            C.require(_tree() == "crossing", "ROLLOVER219_UNAPPLY_RESULT_DIFFERS")
            stale = R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"])
            C.require(stale <= touched, "ROLLOVER219_UNRELATED_PINNED_CODE_CHANGED")
            del model["code_hashes"][record], settings["code_hashes"][record]
            C.write(R.MODEL, C.seal(model, "activation_sha"))
            C.write(R.SETTINGS, C.seal(settings, "settings_sha"))
            repinned = R._repin()
            R._verify_fresh(today)
            R._move_day_state(day_state, settings["settings_sha"], repinned["settings_sha"])
            stale = R._stale(C.read(R.MODEL)["code_hashes"]) | R._stale(C.read(R.SETTINGS)["code_hashes"])
            C.require(not stale, "RELEASE206_PINS_STILL_STALE")
            result = {
                "kind": UNAPPLY_KIND,
                "today": today.isoformat(),
                "settings_sha": settings["settings_sha"],
                "settings_sha_after": repinned["settings_sha"],
                "after_file_shas": _file_shas(),
                "status_after": status(),
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            for name, path in R.files().items():
                R._write_bytes(path, before[name])
            if day_state_before is not None:
                R._write_bytes(day_state, day_state_before)
            if reversed_:
                R._git_apply(patch=PATCH)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


# --- the record -------------------------------------------------------------------------------------


def _record_code():
    return [(R.ROOT / name).resolve() for name in RECORD_CODE]


def _complete_manifest(path):
    """A COMPLETE manifest under artifacts/rollover219, whole: its files, the pending one, G3's result."""
    from scripts.rollover219.annual import complete

    path = Path(path).absolute()
    C.require(
        path.is_file() and path.is_relative_to(MANIFEST_ROOT)
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "ROLLOVER219_ANNUAL_MANIFEST_REQUIRED",
    )
    doc, problems = complete.check_complete(path)
    C.require(not problems and doc.get("status") == "COMPLETE", "ROLLOVER219_ANNUAL_MANIFEST_NOT_COMPLETE")
    return path, doc


def _capture_days(model, after):
    """Scheduled days after ``after`` through the annual record's last day, from the sealed calendar."""
    from horseracing_eval import annual_vintage219 as A

    calendar = model["official_calendar"]
    C.require(calendar["coverage_through"] >= A.SERVING_THROUGH.isoformat(), "ROLLOVER219_CALENDAR_TOO_SHORT")
    return sorted(d for d in calendar["venues_by_day"] if after.isoformat() < d <= A.SERVING_THROUGH.isoformat())


def _policy_with(raw, days, through):
    """The policy file with ``days`` approved for capture; byte-identical when nothing is added."""
    policy = json.loads(raw)
    text = lambda value: (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()  # noqa: E731
    C.require(text(policy) == raw, "ROLLOVER219_POLICY_TEXT_UNEXPECTED")
    dates = policy["capture_only_dates"]
    C.require(dates == sorted(dates) and max(dates) <= through.isoformat(), "ROLLOVER219_POLICY_DATES_UNEXPECTED")
    policy["capture_only_dates"] = [*dates, *days]
    return text(policy)


def _expiry(settings, value):
    settings = {k: v for k, v in settings.items() if k != "settings_sha"}
    return C.seal({**settings, "expires": value.isoformat()}, "settings_sha")


def verify_registered():
    """Fresh process, after ``register``: the record, the pins, the model year per day, the 2027
    models loaded from the manifest, the served 2026 day replayed. Nothing written; no HTTP."""
    from horseracing_eval import annual_vintage219 as A
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.source_exclusive180 import production

    C.require(_tree() == "annual", "ROLLOVER219_ANNUAL_CODE_NOT_APPLIED")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    record = A.validate(model, check_evidence=True)
    C.require(record is not None, "ROLLOVER219_ANNUAL_RECORD_MISSING")
    _path, manifest = _complete_manifest(record["manifest"]["path"])
    C.require(manifest["annual_sha"] == record["manifest"]["annual_sha"], "ROLLOVER219_ANNUAL_MANIFEST_DIFFERS")
    production._code_pins(model)
    pinned = {str(p) for p in _record_code()}
    C.require(
        pinned <= set(model["code_hashes"]) and pinned <= set(settings["code_hashes"])
        and settings["inference_code_hashes"] == model["code_hashes"]
        and settings["expires"] == A.SERVING_THROUGH.isoformat() == A.last_day(model).isoformat(),
        "ROLLOVER219_ANNUAL_RECORD_NOT_PINNED",
    )
    first = dt.date.fromisoformat(record["effective_from"])
    days = [first - dt.timedelta(days=1), first, A.SERVING_THROUGH]
    vintages = {d.isoformat(): A.vintage_for_day(model, d) for d in days}
    C.require(
        vintages[days[0].isoformat()] != A.ANNUAL and vintages[first.isoformat()] == A.ANNUAL
        and vintages[A.SERVING_THROUGH.isoformat()] == A.ANNUAL,
        "ROLLOVER219_ANNUAL_DAYS_DIFFER",
    )
    try:
        A.vintage_for_day(model, A.SERVING_THROUGH + dt.timedelta(days=1))
        refused = False
    except ValueError:
        refused = True
    C.require(refused, "ROLLOVER219_ANNUAL_SERVES_PAST_ITS_YEAR")
    loaded = production.load_annual_production(
        model["registration_path"],
        expected_registration_file_sha=model["registration_file_sha"],
        quality_path=model["quality_path"],
        expected_quality_file_sha=model["quality_file_sha"],
        activation=model,
        expected_activation_sha=identity_sha(model),
    )
    C.require(
        loaded.binding["annual_sha"] == manifest["annual_sha"] and loaded.binding["model_vintage"] == A.MODEL_VINTAGE,
        "ROLLOVER219_ANNUAL_MODELS_DIFFER",
    )
    return {
        "status": "VERIFIED",
        "vintages": vintages,
        "annual_sha": manifest["annual_sha"],
        "heads": {head: len(seeds) for head, seeds in sorted(loaded.heads.items())},
        "binding_sha": loaded.binding["binding_sha"],
        "replay": Z.probe(),
    }


def verify_withdrawn():
    """Fresh process, after ``withdraw``: no record, the extension's last day, the 2026 day replayed."""
    from horseracing_eval import annual_vintage219 as A

    V = Z._contract()
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    C.require(RECORD_KEY not in model and A.validate(model) is None, "ROLLOVER219_ANNUAL_RECORD_STILL_SEALED")
    last = V.extension_last_day(model)
    C.require(
        A.last_day(model) == V.last_day(model) == last and settings["expires"] == last.isoformat()
        and not {str(p) for p in _record_code()} & set(model["code_hashes"]),
        "ROLLOVER219_WITHDRAW_INCOMPLETE",
    )
    return {"status": "WITHDRAWN_AND_VERIFIED", "last_day": last.isoformat(), "replay": Z.probe()}


def _register(out, *, manifest, evidence, authorized_on, effective_from, today, rehearsal):
    from horseracing_eval import annual_vintage219 as A

    V = Z._contract()
    today = R._today(today)
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    evidence = Z._evidence(evidence)
    manifest_path, manifest_doc = _complete_manifest(manifest)
    C.require(
        type(authorized_on) is dt.date and type(effective_from) is dt.date
        and authorized_on <= today < effective_from,
        "ROLLOVER219_DATES_INVALID",
    )
    C.require(_tree() == "annual", "ROLLOVER219_ANNUAL_CODE_NOT_APPLIED")
    before_probe = Z._fresh("probe")
    with ExitStack() as stack:
        R._locks(stack)
        R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
        C.require(V.validate(model) is not None, "ROLLOVER219_NOT_EXTENDED")
        C.require(RECORD_KEY not in model, "ROLLOVER219_ANNUAL_RECORD_ALREADY_SEALED")
        C.require(
            not R._stale(model["code_hashes"]) and not R._stale(settings["code_hashes"])
            and settings["inference_code_hashes"] == model["code_hashes"]
            and str(_record_module()) in model["code_hashes"],
            "ROLLOVER219_PINS_NOT_CURRENT",
        )
        expiry = V.extension_last_day(model)
        days = _capture_days(model, expiry)
        day_state = R._day_state(settings, today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        before = {name: path.read_bytes() for name, path in R.files().items()}
        for name, raw in before.items():
            R._write_bytes(out / f"{name}.before.json", raw, immutable=True)
        try:
            model[RECORD_KEY] = A.build(
                model, authorized_on=authorized_on, effective_from=effective_from,
                manifest_path=manifest_path, manifest_doc=manifest_doc, evidence_path=evidence,
            )
            C.write(R.MODEL, C.seal(model, "activation_sha"))
            R._write_bytes(R.POLICY, _policy_with(before["policy"], days, expiry))
            R._repin(model_extra=_record_code(), settings_extra=_record_code())
            settings_after = _expiry(C.read(R.SETTINGS), A.SERVING_THROUGH)
            C.write(R.SETTINGS, settings_after)
            R._verify_fresh(today)
            verification = _fresh("verify-registered")
            C.require(verification["status"] == "VERIFIED", "ROLLOVER219_FRESH_VERIFY_FAILED")
            C.require(verification["replay"] == before_probe, "ROLLOVER219_2026_REPLAY_DIFFERS")
            stale = R._stale(C.read(R.MODEL)["code_hashes"]) | R._stale(C.read(R.SETTINGS)["code_hashes"])
            C.require(not stale, "RELEASE206_PINS_STILL_STALE")
            R._move_day_state(day_state, settings["settings_sha"], settings_after["settings_sha"])
            result = {
                "kind": REGISTER_KIND,
                "today": today.isoformat(),
                "vintage_sha": model[RECORD_KEY]["vintage_sha"],
                "effective_from": effective_from.isoformat(),
                "annual_sha": manifest_doc["annual_sha"],
                "capture_days_added": days,
                "capture_days_basis": {"evidence_file_sha": C.file_sha(evidence), "vintage_sha": model[RECORD_KEY]["vintage_sha"]},
                "policy_before_file_sha": hashlib.sha256(before["policy"]).hexdigest(),
                "settings_sha": settings["settings_sha"],
                "settings_sha_after": settings_after["settings_sha"],
                "before_replay": before_probe,
                "verification": verification,
                "applied_file_shas": _file_shas(),
                "ten_am_policy_pin_after": R._ten_am_pin(),
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            if rehearsal:
                raise Z._Rehearsed(result)
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            for name, path in R.files().items():
                R._write_bytes(path, before[name])
            if day_state_before is not None:
                R._write_bytes(day_state, day_state_before)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def register(out, *, manifest, evidence, authorized_on, effective_from, today=None):
    before = _file_shas()
    try:
        return _register(
            out, manifest=manifest, evidence=evidence, authorized_on=authorized_on,
            effective_from=effective_from, today=today, rehearsal=False,
        )
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_record_state(before)}")
        raise


def rehearse_register(out, *, manifest, evidence, authorized_on, effective_from, today=None):
    out = Path(out).absolute()
    before = _file_shas()
    started = dt.datetime.now(dt.UTC)
    try:
        try:
            _register(
                out, manifest=manifest, evidence=evidence, authorized_on=authorized_on,
                effective_from=effective_from, today=today, rehearsal=True,
            )
            C.require(False, "ROLLOVER219_REHEARSAL_DID_NOT_STOP")
        except Z._Rehearsed as stopped:
            applied = stopped.args[0]
        after = _file_shas()
        C.require(
            after == before and _tree() == "annual" and after != applied["applied_file_shas"]
            and not (out / "release.json").exists(),
            "ROLLOVER219_REHEARSAL_DID_NOT_RESTORE",
        )
        C.require(Z._fresh("probe") == applied["before_replay"], "ROLLOVER219_REHEARSAL_REPLAY_DIFFERS")
        result = {
            **{k: applied[k] for k in ("vintage_sha", "effective_from", "annual_sha", "capture_days_added", "verification")},
            "kind": REGISTER_REHEARSAL_KIND,
            "status": "REHEARSED_AND_RESTORED",
            "applied_file_shas": applied["applied_file_shas"],
            "restored_file_shas": after,
            "seconds": round((dt.datetime.now(dt.UTC) - started).total_seconds(), 1),
            "not_exercised": ["withdraw", "day-state move", "release.json", "a real 2027 day"],
        }
        C.write(out / "rehearsal.json", C.seal(result, "rehearsal_sha"), immutable=True)
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_record_state(before)}")
        raise
    return result


def _record_state(before):
    try:
        same = _file_shas() == before
    except Exception as error:  # the state itself could not be read
        return f"UNKNOWN ({type(error).__name__})"
    return "RESTORED" if same else "NOT_RESTORED"


def withdraw(out, *, today=None, allow_meeting_day=False):
    """Drop the record (and its pins); the expiry returns to the extension's. Capture days stay."""
    from horseracing_eval import annual_vintage219 as A

    V = Z._contract()
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    today = R._today(today)
    with ExitStack() as stack:
        R._locks(stack)
        if not allow_meeting_day:
            R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
        C.require(RECORD_KEY in model, "ROLLOVER219_ANNUAL_RECORD_MISSING")
        C.require(
            not R._stale(model["code_hashes"]) and not R._stale(settings["code_hashes"])
            and settings["inference_code_hashes"] == model["code_hashes"],
            "ROLLOVER219_PINS_NOT_CURRENT",
        )
        day_state = R._day_state(settings, today)
        day_state_before = day_state.read_bytes() if day_state.exists() else None
        before = {name: path.read_bytes() for name, path in R.files().items()}
        for name, raw in before.items():
            R._write_bytes(out / f"{name}.before.json", raw, immutable=True)
        try:
            withdrawn = model.pop(RECORD_KEY)
            for path in map(str, _record_code()):
                model["code_hashes"].pop(path, None)
            C.write(R.MODEL, C.seal(model, "activation_sha"))
            plain = C.read(R.SETTINGS)
            for path in map(str, _record_code()):
                plain["code_hashes"].pop(path, None)
            C.write(R.SETTINGS, C.seal({k: v for k, v in plain.items() if k != "settings_sha"}, "settings_sha"))
            R._repin()
            settings_after = _expiry(C.read(R.SETTINGS), V.extension_last_day(C.read(R.MODEL)))
            C.write(R.SETTINGS, settings_after)
            R._verify_fresh(today)
            verification = _fresh("verify-withdrawn")
            C.require(verification["status"] == "WITHDRAWN_AND_VERIFIED", "ROLLOVER219_WITHDRAW_INCOMPLETE")
            C.require(A.validate(C.read(R.MODEL)) is None, "ROLLOVER219_WITHDRAW_INCOMPLETE")
            R._move_day_state(day_state, settings["settings_sha"], settings_after["settings_sha"])
            result = {
                "kind": WITHDRAW_KIND,
                "today": today.isoformat(),
                "withdrawn_vintage_sha": withdrawn.get("vintage_sha"),
                "withdrawn_effective_from": withdrawn.get("effective_from"),
                "settings_sha": settings["settings_sha"],
                "settings_sha_after": settings_after["settings_sha"],
                "verification": verification,
                "left_in_place": ["annual code", "capture days"],
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            for name, path in R.files().items():
                R._write_bytes(path, before[name])
            if day_state_before is not None:
                R._write_bytes(day_state, day_state_before)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "action",
        choices=(
            "status", "verify", "rehearse", "apply", "rollback", "unapply",
            "register", "rehearse-register", "verify-registered", "withdraw", "verify-withdrawn",
        ),
    )
    parser.add_argument("--allow-meeting-day", action="store_true", help="unapply and withdraw only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifest", type=Path, help="register: the COMPLETE annual manifest")
    parser.add_argument("--evidence", type=Path, help="register: the approval evidence")
    parser.add_argument("--authorized-on", type=dt.date.fromisoformat)
    parser.add_argument("--effective-from", type=dt.date.fromisoformat)
    args = parser.parse_args(argv)
    if args.action == "status":
        result = status()
    elif args.action == "verify":
        result = verify()
    elif args.action == "verify-registered":
        result = verify_registered()
    elif args.action == "verify-withdrawn":
        result = verify_withdrawn()
    elif args.action in ("register", "rehearse-register"):
        C.require(
            None not in (args.out, args.manifest, args.evidence, args.authorized_on, args.effective_from),
            "ROLLOVER219_ARGUMENTS_REQUIRED",
        )
        run = register if args.action == "register" else rehearse_register
        result = run(
            args.out, manifest=args.manifest, evidence=args.evidence,
            authorized_on=args.authorized_on, effective_from=args.effective_from,
        )
    elif args.action == "withdraw":
        C.require(args.out is not None, "ROLLOVER219_OUT_REQUIRED")
        result = withdraw(args.out, allow_meeting_day=args.allow_meeting_day)
    else:
        C.require(args.out is not None, "ROLLOVER219_OUT_REQUIRED")
        if args.action == "apply":
            result = apply(args.out)
        elif args.action == "rehearse":
            result = rehearse(args.out)
        elif args.action == "rollback":
            result = R.rollback(args.out)
        else:
            result = unapply(args.out, allow_meeting_day=args.allow_meeting_day)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
