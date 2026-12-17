"""223: carry the 10 o'clock purchase release into 2027, after 219 stage 1.

Since 2026-11-30 the 10 o'clock job publishes stable-slot decisions only (the stable forecast's
win probability x the official 10:00 win odds, rule 1.20 / 1.40 from the 10th favourite). Its
2026 winner, payout and pedigree models are no longer on that path. What stops it on 2027-01-04
is its sealed release (``artifacts/sk-10am-purchase-live/release.json``):

* ``last_day`` is 2026-12-31 (``register`` caps it there and cannot register 2027), and
* ``source_policy`` pins the policy bytes, which 219 stage 1 rewrites when it approves the
  2027 capture days (206's ``tenam`` re-pins an interval-only change and refuses this one).

``apply`` rewrites only those two fields (plus the record of what was replaced) and only on proof
that the policy changed by exactly the days 219 stage 1 added: the policy copy 219's release kept
(``policy.before.json``) is the bytes the 10 o'clock release pins, and 219's own ``_policy_bytes``
rebuilds today's policy from it and the recorded days. ``last_day`` becomes the extension's
expiry, the last day the morning collection, the calendar and the native models serve.
The job's code, the purchase rule and every other field stay as they are.

    plan      read-only: today's pin and window; with --stage1, the proof and the release apply writes
    apply     non-meeting day, outside 09:40-10:45, under the winner-release lock; resumable with the same out
    verify    read-only: for each extension meeting day, the job's and the API's gates and the stable route
    remove    restore the 2026 release bytes (only while the release is still the one apply wrote)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as R  # noqa: N812
from scripts.rollover219 import release as Z  # noqa: N812

KIND = "TEN_AM_ROLLOVER2027_V1"
RELEASE = R.TEN_AM_RELEASE
POLICY, MODEL, SETTINGS = R.POLICY, R.MODEL, R.SETTINGS
JST = R.JST
QUIET = R.TEN_AM_QUIET
REGISTERED_LAST_DAY = "2026-12-31"
EXTENSION_KEY = "vintage_extension"
PURCHASE_RULE = {
    "default_threshold": 1.20,
    "longshot_rank_inclusive": 10,
    "longshot_threshold": 1.40,
    "popularity": "official_10am_win_odds_ascending_minimum_rank_on_ties",
    "comparison": "strictly_greater_than",
}


def _lock():
    return RELEASE.parent / "winner-release.lock"


def _pin():
    """'current' / 'stale': whether the release pins today's policy bytes."""
    pinned = C.read(RELEASE).get("source_policy", {})
    return "current" if pinned == {"path": str(POLICY), "sha256": C.file_sha(POLICY)} else "stale"


def _guard(today, now):
    R._no_meeting(today, C.read(POLICY), C.read(MODEL))
    clock = (now or dt.datetime.now(JST)).astimezone(JST).time()
    C.require(not QUIET[0] <= clock < QUIET[1], "TEN_AM2027_JOB_WINDOW")


def _put(path, raw):
    if path.exists():
        C.require(path.read_bytes() == raw, "TEN_AM2027_ARCHIVE_DIFFERS")
    else:
        R._write_bytes(path, raw, immutable=True)


def _extension(model):
    """The 219 extension in force: (expires, extension_sha). Not extended -> refuse."""
    value = model.get(EXTENSION_KEY)
    C.require(isinstance(value, dict) and isinstance(value.get("expires"), str)
              and isinstance(value.get("extension_sha"), str), "TEN_AM2027_STAGE1_NOT_APPLIED")
    expires = dt.date.fromisoformat(value["expires"]).isoformat()
    C.require(expires > REGISTERED_LAST_DAY, "TEN_AM2027_EXTENSION_EXPIRY_INVALID")
    return expires, value["extension_sha"]


def stage1_proof(stage1, release):
    """Prove today's policy is the 10 o'clock pin plus exactly the days 219 stage 1 added."""
    stage1 = Path(stage1).absolute()
    extension = C.sealed(C.read(stage1 / "extension.json"), "record_sha")
    applied = C.sealed(C.read(stage1 / "release.json"), "release_sha")
    before = stage1 / "policy.before.json"
    C.require(extension.get("kind") == Z.KIND and applied.get("kind") == Z.KIND, "TEN_AM2027_NOT_A_STAGE1_RECORD")
    days = extension["capture_days_added"]
    C.require(isinstance(days, list) and days and days == sorted(set(days))
              and all(isinstance(d, str) and d > REGISTERED_LAST_DAY for d in days), "TEN_AM2027_STAGE1_DAYS_INVALID")
    pinned = release["source_policy"]
    C.require(pinned["path"] == str(POLICY) and C.file_sha(before) == pinned["sha256"],
              "TEN_AM2027_PIN_IS_NOT_THE_POLICY_BEFORE_STAGE1")
    rebuilt = Z._policy_bytes(before.read_bytes(), days)
    current = POLICY.read_bytes()
    C.require(rebuilt == current, "TEN_AM2027_POLICY_DIFFERS_BEYOND_STAGE1_DAYS")
    C.require(applied["after_file_shas"]["policy"] == C.file_sha(POLICY), "TEN_AM2027_POLICY_CHANGED_SINCE_STAGE1")
    model = C.sealed(C.read(MODEL), "activation_sha")
    settings = C.sealed(C.read(SETTINGS), "settings_sha")
    expires, extension_sha = _extension(model)
    C.require(extension_sha == extension["extension_sha"] and settings["expires"] == expires
              and settings["policy_file_sha"] == C.file_sha(POLICY)
              and settings.get("policy_path", str(POLICY)) == str(POLICY), "TEN_AM2027_STAGE1_STATE_DIFFERS")
    return {
        "stage1_extension": {"path": str(stage1 / "extension.json"), "sha256": C.file_sha(stage1 / "extension.json")},
        "stage1_policy_before": {"path": str(before), "sha256": C.file_sha(before)},
        "extension_sha": extension_sha, "expires": expires, "capture_days_added": days,
    }


def _after(release, proof, archive_release, archive_code):
    body = {k: v for k, v in release.items() if k != "release_sha"}
    body.update(
        last_day=proof["expires"],
        source_policy={"path": str(POLICY), "sha256": C.file_sha(POLICY)},
        previous_release={"path": str(archive_release), "sha256": C.file_sha(archive_release)},
        previous_implementation={"path": str(archive_code), "sha256": C.file_sha(archive_code)},
        year_extension={"kind": KIND, **proof},
    )
    return C.canonical(C.seal(body, "release_sha")) + b"\n"


def _check_release(release):
    C.require(release["status"] == "ACTIVE" and release["purchase_rule"] == PURCHASE_RULE
              and release["last_day"] == REGISTERED_LAST_DAY and release["first_day"] <= REGISTERED_LAST_DAY
              and "year_extension" not in release, "TEN_AM2027_RELEASE_UNEXPECTED")
    code = Path(release["implementation"]["path"])
    C.require(C.file_sha(code) == release["implementation"]["sha256"], "TEN_AM2027_CODE_CHANGED")
    return code


def plan(*, stage1=None, today=None):
    today = R._today(today)
    release = C.sealed(C.read(RELEASE), "release_sha")
    model = C.read(MODEL)
    out = {
        "today": today.isoformat(), "release_sha": release["release_sha"],
        "first_day": release["first_day"], "last_day": release["last_day"], "pin": _pin(),
        "stage1_applied": EXTENSION_KEY in model, "already_extended": "year_extension" in release,
    }
    if stage1 is not None:
        _check_release(release)
        proof = stage1_proof(stage1, release)
        out["proof"] = proof
        out["after"] = {"last_day": proof["expires"], "source_policy_sha": C.file_sha(POLICY)}
    return out


def apply(out, *, stage1, today=None, now=None):
    out = Path(out).absolute()
    today = R._today(today)
    _guard(today, now)
    with C.lock(_lock()):
        plan_path = out / "plan.json"
        if plan_path.exists():
            record = C.sealed(C.read(plan_path), "plan_sha")
            before_raw = (out / "ten-am-release.before.json").read_bytes()
            after_raw = (out / "ten-am-release.after.json").read_bytes()
            C.require(C.file_sha(out / "ten-am-release.before.json") == record["before_file_sha"]
                      and C.file_sha(out / "ten-am-release.after.json") == record["after_file_sha"],
                      "TEN_AM2027_PLAN_DIFFERS")
        else:
            C.require(not out.exists(), "TEN_AM2027_OUTPUT_EXISTS")
            before_raw = RELEASE.read_bytes()
            release = C.sealed(C.read(RELEASE), "release_sha")
            code = _check_release(release)
            C.require(_pin() == "stale", "TEN_AM2027_PIN_ALREADY_CURRENT")
            proof = stage1_proof(stage1, release)
            archive = RELEASE.parent / "revisions" / release["release_sha"]
            _put(archive / "release.json", before_raw)
            _put(archive / code.name, code.read_bytes())
            after_raw = _after(release, proof, archive / "release.json", archive / code.name)
            R._write_bytes(out / "ten-am-release.before.json", before_raw, immutable=True)
            R._write_bytes(out / "ten-am-release.after.json", after_raw, immutable=True)
            record = C.seal({
                "kind": KIND, "today": today.isoformat(),
                "before_file_sha": C.file_sha(out / "ten-am-release.before.json"),
                "after_file_sha": C.file_sha(out / "ten-am-release.after.json"),
                "release_sha_before": release["release_sha"], "release_sha_after": json.loads(after_raw)["release_sha"],
                "last_day_before": release["last_day"], "last_day_after": proof["expires"],
                "policy_sha_before": release["source_policy"]["sha256"], "policy_sha_after": C.file_sha(POLICY),
                "proof": proof,
            }, "plan_sha")
            C.write(plan_path, record, immutable=True)
        current = C.file_sha(RELEASE)
        C.require(current in {record["before_file_sha"], record["after_file_sha"]}, "TEN_AM2027_RELEASE_MOVED")
        if current == record["before_file_sha"]:
            R._write_bytes(RELEASE, after_raw)
        written = C.sealed(C.read(RELEASE), "release_sha")
        C.require(_pin() == "current" and written["last_day"] == record["last_day_after"]
                  and C.file_sha(RELEASE) == record["after_file_sha"], "TEN_AM2027_NOT_IN_FORCE")
        result = {k: v for k, v in record.items() if k != "plan_sha"}
        if not (out / "release.json").exists():
            result["applied_at"] = dt.datetime.now(dt.UTC).isoformat()
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        return C.sealed(C.read(out / "release.json"), "release_sha")


def remove(out, *, today=None, now=None):
    out = Path(out).absolute()
    today = R._today(today)
    _guard(today, now)
    with C.lock(_lock()):
        record = C.sealed(C.read(out / "release.json"), "release_sha")
        C.require(record["kind"] == KIND, "TEN_AM2027_NOT_THIS_KIND")
        backup = out / "ten-am-release.before.json"
        C.require(C.file_sha(backup) == record["before_file_sha"], "TEN_AM2027_BACKUP_DIFFERS")
        C.require(C.file_sha(RELEASE) == record["after_file_sha"], "TEN_AM2027_CHANGED_SINCE_APPLY")
        R._write_bytes(RELEASE, backup.read_bytes())
        C.require(C.file_sha(RELEASE) == record["before_file_sha"], "TEN_AM2027_REMOVE_DIFFERS")
    # The 2026 release pins the policy before 219: 2026 days are over, 2027 days read "not configured".
    return {"status": "REMOVED", "pin": _pin(), "last_day": C.read(RELEASE)["last_day"]}


def verify(*, now=None):
    """Read-only: what the job and the API would decide on each extension meeting day."""
    from horseracing_eval import stable_forecast as stable

    now = now or dt.datetime.now(dt.UTC)
    release = C.sealed(C.read(RELEASE), "release_sha")
    settings = C.sealed(C.read(SETTINGS), "settings_sha")
    model = C.sealed(C.read(MODEL), "activation_sha")
    policy = C.read(POLICY)
    meetings = sorted(set(model["official_calendar"]["venues_by_day"]) & set(policy["capture_only_dates"]))
    days = [d for d in meetings if REGISTERED_LAST_DAY < d <= release["last_day"]]
    rows = {}
    for day in days:
        date = dt.date.fromisoformat(day)
        job = (settings["enabled"] and not policy.get("collection_paused")
               and release["first_day"] <= day <= release["last_day"] and release["status"] == "ACTIVE")
        api = release["status"] == "ACTIVE" and release["first_day"] <= day <= release["last_day"]
        before = dt.datetime.combine(date - dt.timedelta(days=1), dt.time(12), JST)
        active = stable.release_for(C.ROOT, date, now=before)
        rows[day] = {"job_gate": bool(job), "api_gate": bool(api),
                     "stable_route": None if active is None else active["model_version"]}
    ok = (bool(days) and _pin() == "current" and release.get("year_extension", {}).get("kind") == KIND
          and all(r["job_gate"] and r["api_gate"] and r["stable_route"] for r in rows.values()))
    return {"status": "VERIFIED" if ok else "NOT_VERIFIED", "pin": _pin(), "last_day": release["last_day"],
            "settings_expires": settings["expires"], "days": rows, "checked_at": now.isoformat()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("plan", "apply", "verify", "remove"))
    p.add_argument("--stage1", type=Path, help="the out folder of 219 stage 1's apply")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.action == "plan":
        result = plan(stage1=args.stage1)
    elif args.action == "verify":
        result = verify()
    elif args.action == "apply":
        C.require(args.out is not None and args.stage1 is not None, "TEN_AM2027_ARGUMENTS_REQUIRED")
        result = apply(args.out, stage1=args.stage1)
    else:
        C.require(args.out is not None, "TEN_AM2027_ARGUMENTS_REQUIRED")
        result = remove(args.out)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
