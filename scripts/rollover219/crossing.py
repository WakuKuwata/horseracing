"""219 stage 2a release: formal results of 2026 reach the past/relative inputs of 2027 days.

Stage 1 (``release.py``) keeps the 2026 models serving in January and February 2027 under a
sealed extension, but the past-run inputs (P16) stop at the year boundary: ``past.py`` asks for a
formal result of the target's own year, and its bytes are pinned by the frozen base, every sealed
day input and the CLR research registration. January would fall back to the 112-column head.

Stage 2a leaves ``past.py`` and ``relative.py`` byte-identical and adds one file,
``scripts/source_exclusive180/input_generation.py``: for a day the sealed extension covers, the
same two source files (verified by sha256) run a second time with two year-bound checks replaced.
Building, registering, loading and re-validating all ask that one file which generation serves a
day. No model is fitted and no probability of a 2026 day changes.

    status     read-only: which state the tree is in
    verify     fresh process on a crossing tree: pins, the choice per day, the last 2026 day input
               rebuilt bit for bit by the crossing code, every captured 2026 result as a source of
               the first 2027 meeting, and the served 2026 predictions predicted again
    rehearse   everything apply does up to the fresh verification, then a deliberate stop: 206
               restores every byte under the same locks (only on a stage-1 tree)
    apply      the patch and the re-pin, all or nothing (only on a stage-1 tree, 10:45-18:30 JST,
               not on a meeting day)
    rollback   206's exact restore; possible only until the activation next changes
    unapply    later than that: reverse the patch, drop the pin, and withdraw by name the day
               inputs the crossing code sealed (listed in the release record). Those days then
               have no past input and keep the 112-column head, as stage 1 alone would have.

Stage 1's ``revoke`` still stops all 2027 serving with this release in place.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.jrdb_morning184 import common as C
from scripts.rollover219 import release as Z

R = Z.R
KIND = "ROLLOVER219_INPUT_CROSSING_V1"
UNAPPLY_KIND = "ROLLOVER219_INPUT_CROSSING_UNAPPLY_V1"
REHEARSAL_KIND = "ROLLOVER219_INPUT_CROSSING_REHEARSAL_V1"
HERE = Path(__file__).resolve().parent
PATCH = HERE / "crossing.patch"
#: Stage 1's whole after list plus the two files only this patch touches.
BASE_SHAS = HERE / "crossing.base-sha256.txt"
AFTER_SHAS = HERE / "crossing.after-sha256.txt"
SELECTOR = "scripts/source_exclusive180/input_generation.py"
NEW_FILES = (SELECTOR, "scripts/tests/test_input_generation219.py")

_previous_patch_set = R._patch_set


def _patch_set(kind):
    if kind == KIND:
        return PATCH, BASE_SHAS, AFTER_SHAS
    return _previous_patch_set(kind)


R._patch_set = _patch_set


def _selector():
    return (R.ROOT / SELECTOR).resolve()


def _tree():
    present = [name for name in NEW_FILES if (R.ROOT / name).exists()]
    if R._matches(AFTER_SHAS):
        return "crossing"
    return "stage1" if R._matches(BASE_SHAS) and not present else "other"


def _file_shas():
    return {name: C.file_sha(path) for name, path in R.files().items()}


# --- verification -----------------------------------------------------------------------------------


def _rebuilt_2026_day(model, registered, crossing, day):
    """The sealed past input of a served 2026 day against the crossing code's own build."""
    import pandas as pd
    from horseracing_training.jrdb_feature_cycle179.records import aware_utc

    P = registered.past
    history = P._load_native_history(model)
    raw = history.raw_rows
    doc = P.sealed(P.read(model["past_inputs"][day.isoformat()]["manifest_path"]), "receipt_sha")
    entry = P._entry_from_config(model, day)
    at = aware_utc(doc["inputs_durable_at"])
    earlier = raw.loc[pd.to_datetime(raw.race_date).dt.date.lt(day)]
    scope = history if len(earlier) == len(raw) else earlier
    sources = doc["audit"]["source_metadata"]
    frame, _audit = crossing.past._build_day(model, scope, entry, sources, lambda: at)
    C.require(
        frame.equals(pd.read_parquet(doc["frame_path"])) and P.native_frame_sha(frame) == doc["frame_sha"],
        "ROLLOVER219_CROSSING_2026_P16_DIFFERS",
    )
    # The relative builder's only crossing-dependent part: formal history for every declared horse.
    from scripts.source_exclusive180 import morning

    inputs, _refs = registered.relative._proof(model["morning_inputs"][day.isoformat()])
    kyi = morning._blob(inputs["blobs"], inputs["kyi_member"]["member_sha256"])
    races = set(pd.DataFrame(entry["native_rows"]).race_id)
    roster = registered.relative.declared_roster(kyi, day, race_ids=races)
    arguments = (roster, scope, model, sources, lambda: at, day)
    ours, our_refs = crossing.relative._all_past(*arguments)
    theirs, their_refs = registered.relative._all_past(*arguments)
    C.require(ours.equals(theirs) and our_refs == their_refs, "ROLLOVER219_CROSSING_2026_RELATIVE_DIFFERS")
    return {
        "day": day.isoformat(),
        "p16_rows": len(frame),
        "p16_frame_sha": doc["frame_sha"],
        "formal_sources": len(sources),
        "declared_roster": len(roster),
        "identical_to_sealed": True,
    }


REGISTERED_REFUSALS = (": PAST_FORMAL_AVAILABILITY_INVALID", ": PAST_HISTORY_SCOPE_INVALID")


def _next_meeting(model, raw):
    """The first extended meeting the code has yet to serve: after the history and every card."""
    import pandas as pd

    V = Z._contract()
    seen = max(
        V.REGISTERED_THROUGH,
        pd.to_datetime(raw.race_date).dt.date.max(),
        *map(dt.date.fromisoformat, model.get("entry_receipts", {})),
    )
    meetings = sorted(d for d in map(dt.date.fromisoformat, model["official_calendar"]["venues_by_day"]) if d > seen)
    C.require(meetings, "ROLLOVER219_NO_EXTENSION_DAY")
    return meetings[0]


def _utc_now():
    return dt.datetime.now(dt.UTC)


def _sources_across_the_year(model, settings, registered, crossing, now=_utc_now):
    """Every captured formal result after the frozen base, as a source of the next extended meeting."""
    P = registered.past
    raw = P._load_native_history(model).raw_rows
    target = _next_meeting(model, raw)

    accepted = []
    cache = P._source_cache(settings)
    for path in sorted(cache.glob("*/source.json")):
        day = dt.date.fromisoformat(path.parent.name)
        if not P.BASE_THROUGH < day <= target - dt.timedelta(days=7):
            continue
        if day.year != target.year:
            # The registered code's own refusal of a result from the year before, unchanged.
            refusal = Z._reason(lambda path=path: P._source_replay(path, raw, now, target)).get("refused", "")
            C.require(refusal.endswith(REGISTERED_REFUSALS[0]), "ROLLOVER219_REGISTERED_CODE_CROSSES")
        document, facts = crossing.past._source_replay(path, raw, now, target)
        C.require(document["data_date"] == day.isoformat() and len(facts) > 0, "ROLLOVER219_CROSSING_SOURCE_EMPTY")
        accepted.append(day.isoformat())
    C.require([d for d in accepted if d[:4] != str(target.year)], "ROLLOVER219_NO_CAPTURED_SOURCE")
    needed = [d.isoformat() for d in crossing.past.required_days(model, target)]
    missing = sorted(set(needed) - set(accepted))
    # A formal result is captured on the first meeting morning at least seven days after it. What
    # the last morning that sealed a past input was already due to hold must be here; the rest is
    # a later morning's own capture, which this check cannot see.
    held = (max(map(dt.date.fromisoformat, model["past_inputs"])) - dt.timedelta(days=7)).isoformat()
    C.require(not [d for d in missing if d <= held], "ROLLOVER219_CAPTURED_SOURCE_MISSING")
    return {
        "target": target.isoformat(),
        "accepted": accepted,
        "required_not_yet_captured": missing,
    }


def _first_meeting_built(model, settings, registered, crossing, accepted, now=_utc_now):
    """The next extended meeting's past input, built in memory by the crossing code from every
    captured source. The card is the last sealed one under the new date (the real one does not
    exist yet), so only the builder is exercised: the morning files and the model heads are not.

    When that card's own day used exactly these sources over exactly this history, the result
    must be its sealed frame with nothing but the day count moved, by the number of days between.
    """
    import copy

    import pandas as pd
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha

    P, X = registered.past, crossing.past
    target = dt.date.fromisoformat(accepted["target"])
    card_day = max(map(dt.date.fromisoformat, model["past_inputs"]))
    card = copy.deepcopy(P._entry_from_config(model, card_day))
    card["day"] = target.isoformat()
    card["observed_at"] = dt.datetime.combine(target, dt.time(7), P.JST).isoformat()
    for row in card["native_rows"]:
        row["race_date"] = target.isoformat()
    pretend = copy.deepcopy(model)
    pretend["entry_receipts"][target.isoformat()] = {"semantic_sha": identity_sha(card)}
    # Only what is captured can be asked for: the calendar is cut down to those days.
    pretend["official_calendar"] = dict(
        model["official_calendar"],
        venues_by_day={
            day: venues
            for day, venues in model["official_calendar"]["venues_by_day"].items()
            if day in accepted["accepted"] or day == target.isoformat() or day <= P.BASE_THROUGH.isoformat()
        },
    )
    cache = P._source_cache(settings)
    sources = {
        day: P._metadata(cache / day / "source.json", P.sealed(P.read(cache / day / "source.json"), "receipt_sha"))
        for day in accepted["accepted"]
    }
    history = P._load_native_history(model)
    raw = history.raw_rows
    dates = pd.to_datetime(raw.race_date).dt.date
    C.require(dates.lt(target).all(), "ROLLOVER219_HISTORY_REACHES_THE_TARGET")
    refusal = Z._reason(lambda: P._build_day(pretend, history, card, sources, now)).get("refused", "")
    C.require(refusal.endswith(REGISTERED_REFUSALS), "ROLLOVER219_REGISTERED_CODE_CROSSES")
    frame, audit = X._build_day(pretend, history, card, sources, now)
    seal = P.sealed(P.read(model["past_inputs"][card_day.isoformat()]["manifest_path"]), "receipt_sha")
    sealed = pd.read_parquet(seal["frame_path"])
    days = "jrdb181_p_days_since_source_race"
    known = frame[days].notna()
    C.require(
        len(frame) == len(sealed) and list(frame.columns) == list(sealed.columns)
        and known.any() and frame.loc[known, days].min() >= 7
        and not [c for c in P.P_FEATURES if frame[c].isna().all()],
        "ROLLOVER219_FIRST_MEETING_NOT_BUILT",
    )
    # Same sources, same history: then the card day's sealed values are the expected ones.
    comparable = (
        set(accepted["accepted"]) == set(seal["audit"]["required_formal_days"]) and dates.lt(card_day).all()
    )
    if comparable:
        rest = [c for c in P.P_FEATURES if c != days]  # the keys carry the new date
        moved = frame[days].reset_index(drop=True) - sealed[days].reset_index(drop=True)
        C.require(
            frame[rest].reset_index(drop=True).equals(sealed[rest].reset_index(drop=True))
            and known.reset_index(drop=True).equals(sealed[days].notna().reset_index(drop=True))
            and moved.dropna().eq((target - card_day).days).all(),
            "ROLLOVER219_FIRST_MEETING_VALUES_DIFFER",
        )
    return {
        "target": target.isoformat(),
        "card_of": card_day.isoformat(),
        "rows": len(frame),
        "rows_with_a_past_race": int(known.sum()),
        "formal_sources": len(sources),
        "formal_cutoff": audit["formal_cutoff"],
        "registered_code": refusal.rsplit(": ", 1)[-1],
        "against_the_card_day": "identical but for the day count" if comparable else "not comparable",
    }


def chosen(model, days):
    """Which generation serves each day, and that it is the module that name says."""
    from scripts.jrdb_production187 import past
    from scripts.jrdb_production191 import relative
    from scripts.source_exclusive180 import input_generation as G

    result = {}
    for day in days:
        generation = G.for_day(model, day)
        original = generation.past is past and generation.relative is relative
        separate = generation.past is not past and generation.relative.past is generation.past
        C.require(
            (generation.name == G.REGISTERED and original) or (generation.name == G.CROSSING and separate),
            "ROLLOVER219_CHOICE_DIFFERS",
        )
        result[day.isoformat()] = generation.name
    return result


def verify():
    """Fresh process, crossing tree. Nothing is written; no HTTP; no database."""
    from horseracing_training.source_exclusive180 import production
    from scripts.source_exclusive180 import input_generation as G

    V = Z._contract()
    C.require(_tree() == "crossing", "ROLLOVER219_CROSSING_NOT_APPLIED")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings, _, _policy = C.load_settings(R.SETTINGS)
    value = V.validate(model, check_evidence=True)
    C.require(value is not None, "ROLLOVER219_NOT_EXTENDED")
    expires = dt.date.fromisoformat(value["expires"])
    own = G.own_code_paths()
    C.require(
        str(_selector()) in own and own <= set(model["code_hashes"]) and own <= set(settings["code_hashes"]),
        "ROLLOVER219_CHOICE_NOT_PINNED",
    )
    production._code_pins(model)
    replay_day = Z._replay_day(model)
    choice = chosen(model, [replay_day, V.REGISTERED_THROUGH, V.FIRST_DAY, expires, expires + dt.timedelta(days=1)])
    C.require(
        list(choice.values()) == [G.REGISTERED, G.REGISTERED, G.CROSSING, G.CROSSING, G.REGISTERED],
        "ROLLOVER219_CHOICE_DIFFERS",
    )
    registered, crossing = G.for_day(model, V.REGISTERED_THROUGH), G.for_day(model, V.FIRST_DAY)
    C.require(
        crossing.past.required_code_paths() == registered.past.required_code_paths() | own
        and crossing.relative.required_code_paths() == registered.relative.required_code_paths() | own
        and not own & registered.relative.required_code_paths(),
        "ROLLOVER219_CROSSING_PINS_DIFFER",
    )
    accepted = _sources_across_the_year(model, settings, registered, crossing)
    return {
        "status": "VERIFIED",
        "choice": choice,
        "source_file_shas": {"past": G.PAST_SHA, "relative": G.RELATIVE_SHA},
        "rebuilt_2026_day": _rebuilt_2026_day(model, registered, crossing, replay_day),
        "sources_across_the_year": accepted,
        "first_meeting_built": _first_meeting_built(model, settings, registered, crossing, accepted),
        "replay": Z.probe(),
    }


def _fresh(action):
    done = subprocess.run(
        [sys.executable, "-m", "scripts.rollover219.crossing", action],
        cwd=R.ROOT, capture_output=True, text=True,
    )
    C.require(done.returncode == 0, f"ROLLOVER219_FRESH_{action.upper()}_FAILED: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout)


def status():
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    selector = str(_selector())
    tree = _tree()
    pinned = selector in model["code_hashes"] and selector in settings["code_hashes"]
    return {
        "tree": tree,
        "extended": "vintage_extension" in model,
        "selector_pinned": pinned,
        "consistent": (tree == "crossing") == pinned,
        "stale_pins": sorted(R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"])),
        "january_inputs_sealed": sorted(d for d in model.get("past_inputs", {}) if d > "2026-12-31"),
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
        # Still under the locks and inside the all-or-nothing block.
        C.write(out / "crossing.json", C.seal({**record, "kind": KIND}, "record_sha"), immutable=True)

    R._verify_fresh = verify_all
    try:
        yield
    finally:
        R._verify_fresh = fresh


def _apply(out, *, today, rehearsal, record):
    today = R._today(today)
    out = Path(out).absolute()
    # Nothing in an existing directory is this run's: refuse before the cleanup below can touch it.
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    C.require("vintage_extension" in model, "ROLLOVER219_STAGE1_REQUIRED")
    C.require(_tree() == "stage1", "ROLLOVER219_TREE_NOT_AT_STAGE1")
    C.require(str(_selector()) not in model["code_hashes"], "ROLLOVER219_CROSSING_ALREADY_PINNED")
    before_probe = Z._fresh("probe")
    record["before_replay"] = before_probe
    try:
        with _verifying(out, before_probe, record, rehearsal):
            # The model's calendar is stage 1's merged one: 206 sees the 2027 meeting days.
            result = R._patch_release(
                out, today=today, kind=KIND, allow_meeting_day=False,
                model_extra=[_selector()], settings_extra=[_selector()],
            )
    except BaseException:
        (out / "crossing.json").unlink(missing_ok=True)
        raise
    return result


def _state(before):
    try:
        same = _file_shas() == before and _tree() == "stage1"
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
            after == before and _tree() == "stage1" and after != record["applied_file_shas"]
            and not (out / "release.json").exists() and not (out / "crossing.json").exists(),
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
            "not_exercised": ["R.rollback", "unapply", "day-state move", "release.json", "a real 2027 morning"],
        }
        C.write(out / "rehearsal.json", C.seal(result, "rehearsal_sha"), immutable=True)
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_state(before)}")
        raise
    return result


def _crossing_sealed(model):
    """Day inputs the crossing generation sealed: {"past_inputs": [days], "relative_inputs": [days]}."""
    from scripts.source_exclusive180 import input_generation as G

    found = {}
    for kind, key in (("past", "past_inputs"), ("relative", "relative_inputs")):
        ours = G._code_sets(kind)[G.CROSSING]
        found[key] = sorted(
            day
            for day, metadata in (model.get(key) or {}).items()
            if set((G.seal_of(metadata) or {}).get("code_hashes") or ()) == ours
        )
    return found


def unapply(out, *, today=None, allow_meeting_day=False):
    """Take the crossing code out after the activation has moved on (where ``rollback`` refuses).

    The activation keeps everything else registered since. The day inputs the crossing code
    sealed are withdrawn by name (their pointers leave the activation and are listed in the
    release record): the registered code never meets a seal it did not make, and those days say
    outright that they have no verified past input. Stage 1's extension, calendar and capture
    days are untouched.
    """
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    C.require(Z.WORK_HOURS[0] <= Z._now().time() < Z.WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    today = R._today(today)
    selector = str(_selector())
    with ExitStack() as stack:
        R._locks(stack)
        if not allow_meeting_day:
            R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        C.require(_tree() == "crossing", "ROLLOVER219_CROSSING_NOT_APPLIED")
        model, settings = C.read(R.MODEL), C.read(R.SETTINGS)
        # The re-pin below hashes every pinned file again: nothing else may have moved.
        C.require(
            not R._stale(model["code_hashes"]) and not R._stale(settings["code_hashes"])
            and settings["inference_code_hashes"] == model["code_hashes"]
            and selector in model["code_hashes"] and selector in settings["code_hashes"],
            "ROLLOVER219_PINS_NOT_CURRENT",
        )
        withdrawn = _crossing_sealed(model)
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
            C.require(_tree() == "stage1", "ROLLOVER219_UNAPPLY_RESULT_DIFFERS")
            stale = R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"])
            C.require(stale <= touched, "ROLLOVER219_UNRELATED_PINNED_CODE_CHANGED")
            del model["code_hashes"][selector], settings["code_hashes"][selector]
            for key, days in withdrawn.items():
                for day in days:
                    del model[key][day]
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
                "withdrawn_day_inputs": withdrawn,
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "verify", "rehearse", "apply", "rollback", "unapply"))
    parser.add_argument("--allow-meeting-day", action="store_true", help="unapply only")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.action == "status":
        result = status()
    elif args.action == "verify":
        result = verify()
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
