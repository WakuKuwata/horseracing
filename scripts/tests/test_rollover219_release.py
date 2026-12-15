"""219 extension release: all or nothing; a rehearsal leaves every byte as it was. No real config."""

import datetime as dt
import hashlib
import json
import subprocess

import pytest

V = pytest.importorskip("horseracing_eval.vintage_extension219")  # exists once the patch is applied

from horseracing_eval.source_exclusive180 import SourceNotReady  # noqa: E402

from scripts.jrdb_morning184 import common as C  # noqa: E402
from scripts.native_refresh206 import release as X  # noqa: E402
from scripts.rollover219 import release as Z  # noqa: E402

TUESDAY, SATURDAY, AFTER_SEASON = dt.date(2026, 12, 15), dt.date(2026, 12, 19), dt.date(2026, 12, 28)
NEW_YEAR, JANUARY_WEEKDAY = dt.date(2027, 1, 4), dt.date(2027, 1, 5)
AFTERNOON = dt.datetime(2026, 12, 15, 14, 0, tzinfo=Z.JST)
AUTHORIZED, EXPIRES = dt.date(2026, 12, 15), dt.date(2027, 2, 28)
REPLAY = {"day": "2026-12-13", "statuses": {"past_input_status": "VERIFIED"}, "gates": {"winCLR": {"ok": True}}}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calendar(first, last, days, **extra):
    cells = [{"day": d, "state": "scheduled", "venues": ["06"]} for d in days]
    body = {
        "status": "OFFICIAL_CALENDAR_VERIFIED",
        "source": "jra_official",
        "source_contract_sha": "s" * 64,
        "coverage_from": first,
        "coverage_through": last,
        "venues_by_day": {d: ["06"] for d in days},
        "raw_files": [{"sha256": hashlib.sha256(first.encode()).hexdigest()}],
        "calendar_day_proof": {"status": "COMPLETE", "days": cells},
        **extra,
    }
    return C.seal(body, "receipt_sha")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "artifacts/rollover219").mkdir(parents=True)
    monkeypatch.setattr(X, "PLIST", tmp_path / "absent.plist")
    monkeypatch.setattr(X, "SERVER_PLIST", tmp_path / "absent-server.plist")
    code, created = root / "code.py", root / "created.py"
    code.write_text("LAST_YEAR = 2026\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "code.py"], cwd=root, check=True)
    base = sha(code)
    code.write_text("LAST_YEAR = 2027\n")
    created.write_text("RECORD = 'extension'\n")
    subprocess.run(["git", "add", "-N", "created.py"], cwd=root, check=True)
    patch = subprocess.run(["git", "diff"], cwd=root, check=True, capture_output=True).stdout
    after = {p.name: sha(p) for p in (code, created)}
    code.write_text("LAST_YEAR = 2026\n")
    created.unlink()
    subprocess.run(["git", "reset", "-q", "--", "created.py"], cwd=root, check=True)
    (root / "extension.patch").write_bytes(patch)
    (root / "base.txt").write_text(f"{base}  code.py\n")
    (root / "after.txt").write_text("".join(f"{s}  {n}\n" for n, s in after.items()))
    phase0 = root / "phase0.py"
    phase0.write_text("FLOOR = 5\n")
    (root / "phase0.txt").write_text(f"{sha(phase0)}  phase0.py\n")

    policy = root / "config/policy.json"
    policy.write_text(
        json.dumps(
            {
                "jra_official_interval_seconds": 5,
                "capture_only_dates": ["2026-12-19", "2026-12-27"],
                "capture_only_approved_by": "someone",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    old_calendar = calendar("2026-11-01", "2026-12-31", ["2026-12-19", "2026-12-27"])
    old_calendar_path = C.write(root / "artifacts/calendar/old/calendar-receipt.json", old_calendar)
    forecast = calendar(
        "2027-01-01", "2027-12-31", ["2027-01-04", "2027-02-28", "2027-03-06"], source_year=2027
    )
    forecast_path = C.write(root / "artifacts/forecast-2027.json", forecast)
    quality = root / "artifacts/quality.json"
    quality.write_text('{"heads": {"top2": "FAIL", "top3": "PASS"}}\n')
    evidence = root / "artifacts/rollover219/evidence.json"
    evidence.write_text('{"decision": "extend"}\n')
    model = C.seal(
        {
            "model_year": 2026,
            "serving_from": "2026-11-09",
            "serving_through": "2026-12-31",
            "registration_sha": "a" * 64,
            "quality_path": str(quality),
            "quality_file_sha": sha(quality),
            "completed_receipt_shas": {"top2": ["c" * 64]},
            "code_hashes": {str(code): base},
            "official_calendar": old_calendar,
            "official_calendar_path": str(old_calendar_path),
            "official_calendar_file_sha": sha(old_calendar_path),
            "entry_receipts": {"2026-12-13": {}},
        },
        "activation_sha",
    )
    model_path = C.write(root / "config/model.json", model)
    settings_path = C.write(
        root / "config/settings.json",
        C.seal(
            {
                "artifact_root": str(root / "runs"),
                "code_hashes": {str(code): base},
                "inference_code_hashes": model["code_hashes"],
                "policy_file_sha": sha(policy),
                "calendar_file_sha": model["official_calendar_file_sha"],
                "expires": "2026-12-31",
            },
            "settings_sha",
        ),
    )
    for name, value in {
        "ROOT": root, "BASE_SHAS": root / "absent.txt", "AFTER_SHAS": root / "phase0.txt",
        "POLICY": policy, "MODEL": model_path, "SETTINGS": settings_path,
        "MODEL_LOCK": root / "config/model.lock", "TEN_AM_RELEASE": root / "tenam/release.json",
        "RELEASE206_OUT": root, "SUPERSEDING_KINDS": (),
    }.items():
        monkeypatch.setattr(X, name, value)
    monkeypatch.setattr(X, "_matches", lambda listing: listing.is_file() and all(
        p.is_file() and C.file_sha(p) == s for p, s in X._shas(listing).items()))
    for name, value in {
        "PATCH": root / "extension.patch", "BASE_SHAS": root / "base.txt", "AFTER_SHAS": root / "after.txt",
        "NEW_FILES": ("created.py",), "FORECAST": forecast_path,
        "CALENDAR_OUT": root / "artifacts/calendar/extended/calendar-receipt.json",
        "EVIDENCE_ROOT": root / "artifacts/rollover219",
    }.items():
        monkeypatch.setattr(Z, name, value)
    monkeypatch.setattr("horseracing_eval.source_calendar180.validate_official_calendar_receipt", lambda r: None)
    monkeypatch.setattr(X.contract, "load_policy", lambda p: json.loads(p.read_text()))

    def gate(model, *, policy, quality, quality_file_sha, day):
        if not dt.date(2026, 11, 9) <= day <= V.last_day(model):
            raise SourceNotReady(Z.YEAR_UNSUPPORTED)
        return model

    monkeypatch.setattr(X.contract, "validate_activation", gate)
    monkeypatch.setattr(X.C, "load_settings", lambda p: C.sealed(C.read(p), "settings_sha"))
    monkeypatch.setattr(X, "_load_production", lambda model: None)
    monkeypatch.setattr(X, "_validate_serving", lambda policy: None)
    monkeypatch.setattr(X, "_verify_fresh", lambda today: X.verify(today))
    fresh = {"probe": dict(REPLAY), "verify": {"status": "VERIFIED", "replay": dict(REPLAY)}}
    monkeypatch.setattr(
        Z, "_fresh", lambda action, *extra: Z.verify_revoked() if action == "verify-revoked" else fresh[action]
    )
    monkeypatch.setattr(Z, "_now", lambda: AFTERNOON)
    watched = (code, policy, model_path, settings_path, old_calendar_path, forecast_path, evidence, quality)
    return root, fresh, {p: p.read_bytes() for p in watched}


def unchanged(snapshot):
    return all(path.read_bytes() == raw for path, raw in snapshot.items())


def arguments(root, **changes):
    return {
        "evidence": root / "artifacts/rollover219/evidence.json",
        "authorized_on": AUTHORIZED,
        "expires": EXPIRES,
        "today": AFTER_SEASON,
        **changes,
    }


def test_apply_installs_code_record_calendar_capture_days_and_settings_as_one_step(tree):
    root, _, snapshot = tree
    repin, fresh = X._repin, X._verify_fresh
    result = Z.apply(root / "out", **arguments(root))
    assert (X._repin, X._verify_fresh) == (repin, fresh)
    assert (root / "code.py").read_text() == "LAST_YEAR = 2027\n" and (root / "created.py").is_file()
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    policy = json.loads(X.POLICY.read_text())
    record = V.validate(model, check_evidence=True)
    assert record["expires"] == "2027-02-28" and record["authorized_on"] == "2026-12-15"
    assert V.last_day(model) == EXPIRES and result["extension_sha"] == record["extension_sha"]
    # The registration's own window is not rewritten.
    assert model["model_year"] == 2026 and model["serving_through"] == "2026-12-31"
    # One calendar, in a new place; the old receipt stays for the documents that pin it.
    new = C.read(Z.CALENDAR_OUT)
    assert model["official_calendar"] == new and model["official_calendar_path"] == str(Z.CALENDAR_OUT)
    assert model["official_calendar_file_sha"] == sha(Z.CALENDAR_OUT) == settings["calendar_file_sha"]
    assert (new["coverage_from"], new["coverage_through"]) == ("2026-11-01", "2027-12-31")
    assert list(new["venues_by_day"]) == ["2026-12-19", "2026-12-27", "2027-01-04", "2027-02-28", "2027-03-06"]
    assert [d["day"] for d in new["calendar_day_proof"]["days"]] == list(new["venues_by_day"])
    # Only the days the extension can serve are approved for capture.
    assert result["capture_days_added"] == ["2027-01-04", "2027-02-28"]
    assert policy["capture_only_dates"] == ["2026-12-19", "2026-12-27", "2027-01-04", "2027-02-28"]
    assert policy["capture_only_approved_by"] == "someone"
    assert settings["expires"] == "2027-02-28" and settings["policy_file_sha"] == sha(X.POLICY)
    pinned = str(Z.Path(V.__file__).resolve())
    assert model["code_hashes"] == {str(root / "code.py"): sha(root / "code.py"), pinned: sha(Z.Path(pinned))}
    assert settings["inference_code_hashes"] == model["code_hashes"] and pinned in settings["code_hashes"]
    assert result["kind"] == Z.KIND and result["after_file_shas"]["settings"] == sha(X.SETTINGS)
    assert result["settings_sha_after"] == settings["settings_sha"]
    extension = C.sealed(C.read(root / "out/extension.json"), "record_sha")
    assert extension["before_replay"] == REPLAY and extension["verification"]["status"] == "VERIFIED"
    assert extension["capture_days_basis"] == {
        "evidence_file_sha": sha(root / "artifacts/rollover219/evidence.json"),
        "extension_sha": record["extension_sha"],
    }
    old = root / "artifacts/calendar/old/calendar-receipt.json"
    assert extension["calendar"]["old_receipt_sha"] == C.read(old)["receipt_sha"]
    for path in (old, Z.FORECAST, root / "artifacts/rollover219/evidence.json", root / "artifacts/quality.json"):
        assert path.read_bytes() == snapshot[path]


def test_rollback_restores_every_byte_and_removes_the_created_file(tree):
    root, _, snapshot = tree
    Z.apply(root / "out", **arguments(root))
    assert not unchanged(snapshot)
    assert X.rollback(root / "out", today=AFTER_SEASON) == {"status": "ROLLED_BACK"}
    assert unchanged(snapshot) and not (root / "created.py").exists()
    assert Z.CALENDAR_OUT.is_file()  # immutable, unreferenced, the same receipt next time


def test_rehearsal_runs_while_the_season_is_on_and_leaves_nothing_changed(tree, monkeypatch):
    root, _, snapshot = tree
    seen = {}
    locks = X._locks

    def held(stack):
        locks(stack)
        stack.callback(lambda: seen.update(at_unlock=unchanged(snapshot) and not (root / "created.py").exists()))

    monkeypatch.setattr(X, "_locks", held)
    result = Z.rehearse(root / "rehearsal", **arguments(root, today=TUESDAY))
    # Every byte was back before the locks were let go: no moment with the release applied and unlocked.
    assert seen == {"at_unlock": True}
    assert result["status"] == "REHEARSED_AND_RESTORED" and result["capture_days_added"] == ["2027-01-04", "2027-02-28"]
    assert result["verification"]["status"] == "VERIFIED"
    assert unchanged(snapshot) and not (root / "created.py").exists()
    stored = C.sealed(C.read(root / "rehearsal/rehearsal.json"), "rehearsal_sha")
    assert stored["restored_file_shas"] == {
        "policy": sha(X.POLICY), "model": sha(X.MODEL), "settings": sha(X.SETTINGS)}
    assert all(stored["applied_file_shas"][k] != stored["restored_file_shas"][k] for k in stored["restored_file_shas"])
    assert not (root / "rehearsal/release.json").exists() and not (root / "rehearsal/extension.json").exists()
    # The real release afterwards finds the rehearsal's calendar file and accepts the same receipt.
    Z.apply(root / "out", **arguments(root))
    assert V.last_day(C.read(X.MODEL)) == EXPIRES


def test_a_rehearsal_that_fails_says_whether_the_tree_was_restored(tree):
    root, fresh, snapshot = tree
    fresh["verify"] = {"status": "NOT_VERIFIED", "replay": dict(REPLAY)}
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_FRESH_VERIFY_FAILED") as caught:
        Z.rehearse(root / "rehearsal", **arguments(root, today=TUESDAY))
    assert caught.value.__notes__ == ["ROLLOVER219_STATE_AFTER_FAILURE: RESTORED"]
    assert unchanged(snapshot) and not (root / "rehearsal/rehearsal.json").exists()


def test_a_rehearsal_whose_replay_differs_afterwards_is_not_recorded_as_done(tree):
    root, fresh, snapshot = tree
    calls = iter([dict(REPLAY), {**REPLAY, "day": "2026-12-12"}])
    fresh_call = Z._fresh
    Z._fresh = lambda action, *extra: next(calls) if action == "probe" else fresh_call(action, *extra)
    try:
        with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_REHEARSAL_REPLAY_DIFFERS") as caught:
            Z.rehearse(root / "rehearsal", **arguments(root, today=TUESDAY))
        assert caught.value.__notes__ == ["ROLLOVER219_STATE_AFTER_FAILURE: RESTORED"]
    finally:
        Z._fresh = fresh_call
    assert unchanged(snapshot) and not (root / "rehearsal/rehearsal.json").exists()


@pytest.mark.parametrize("hour", [(6, 0), (9, 57), (10, 44), (18, 30), (19, 0), (23, 59)])
def test_the_scheduled_jobs_hours_are_refused_untouched(tree, monkeypatch, hour):
    root, _, snapshot = tree
    monkeypatch.setattr(Z, "_now", lambda: dt.datetime(2026, 12, 28, *hour, tzinfo=Z.JST))
    for run in (Z.apply, Z.rehearse):
        with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_OUTSIDE_WORK_HOURS"):
            run(root / "out", **arguments(root))
    assert unchanged(snapshot) and not (root / "out").exists()


def test_a_2027_meeting_day_is_refused_though_the_calendar_on_disk_does_not_know_it(tree):
    root, _, snapshot = tree
    for run in (Z.apply, Z.rehearse):
        with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_MEETING_DAY"):
            run(root / "out", **arguments(root, today=NEW_YEAR))
    assert unchanged(snapshot) and not (root / "out").exists()


def test_a_different_calendar_file_already_in_place_stops_the_release(tree):
    root, _, snapshot = tree
    C.write(Z.CALENDAR_OUT, calendar("2026-11-01", "2027-12-31", ["2027-01-04"]))
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_CALENDAR_FILE_DIFFERS"):
        Z.apply(root / "out", **arguments(root))
    assert unchanged(snapshot) and not (root / "created.py").exists()


def test_apply_waits_for_the_last_meeting_of_the_year(tree):
    root, _, snapshot = tree
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_2026_MEETINGS_REMAIN"):
        Z.apply(root / "out", **arguments(root, today=TUESDAY))
    assert unchanged(snapshot) and not (root / "out").exists()


def test_a_meeting_day_is_refused_untouched(tree):
    root, _, snapshot = tree
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_MEETING_DAY"):
        Z.rehearse(root / "out", **arguments(root, today=SATURDAY))
    assert unchanged(snapshot) and not (root / "out").exists()


@pytest.mark.parametrize("broken", ["extension", "pins", "replay", "policy", "forecast"])
def test_a_failure_anywhere_leaves_nothing_behind(tree, monkeypatch, broken):
    root, fresh, snapshot = tree
    reason = "FAILED"
    if broken == "extension":
        fresh["verify"] = {"status": "NOT_VERIFIED", "replay": dict(REPLAY)}
        reason = "ROLLOVER219_FRESH_VERIFY_FAILED"
    elif broken == "pins":
        monkeypatch.setattr(X, "_verify_fresh", lambda day: C.require(False, "RELEASE206_FRESH_VERIFY_FAILED"))
        reason = "RELEASE206_FRESH_VERIFY_FAILED"
    elif broken == "replay":  # the served 2026 day no longer reads as it did
        fresh["verify"] = {"status": "VERIFIED", "replay": {**REPLAY, "gates": {"winCLR": {"ok": False}}}}
        reason = "ROLLOVER219_2026_REPLAY_DIFFERS"
    elif broken == "policy":
        X.POLICY.write_text(X.POLICY.read_text().replace("\n  ", "\n    "))
        settings = C.read(X.SETTINGS)
        C.write(X.SETTINGS, C.seal({**settings, "policy_file_sha": sha(X.POLICY)}, "settings_sha"))
        snapshot.update({p: p.read_bytes() for p in (X.POLICY, X.SETTINGS)})
        reason = "ROLLOVER219_POLICY_TEXT_UNEXPECTED"
    else:
        C.write(Z.FORECAST, calendar("2027-01-01", "2027-12-31", ["2026-12-27", "2027-01-04"], source_year=2027))
        snapshot[Z.FORECAST] = Z.FORECAST.read_bytes()
        reason = "ROLLOVER219_CALENDARS_DO_NOT_JOIN"
    with pytest.raises(C.AutomationNotReady, match=reason):
        Z.apply(root / "out", **arguments(root))
    assert unchanged(snapshot) and not (root / "created.py").exists()
    assert not (root / "out/release.json").exists() and not (root / "out/extension.json").exists()
    assert "vintage_extension" not in C.read(X.MODEL)


def test_refused_inputs_leave_everything_untouched(tree, tmp_path):
    root, _, snapshot = tree
    outside = tmp_path / "evidence.json"
    outside.write_text("{}")
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_EVIDENCE_REQUIRED"):
        Z.apply(root / "out", **arguments(root, evidence=outside))
    for dates in ({"authorized_on": AFTER_SEASON + dt.timedelta(days=1)}, {"expires": AFTER_SEASON}):
        with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_DATES_INVALID"):
            Z.apply(root / "out", **arguments(root, **dates))
    assert unchanged(snapshot) and not (root / "out").exists()


def test_an_expiry_past_the_decided_limit_is_refused_and_restored(tree):
    root, _, snapshot = tree
    with pytest.raises(SourceNotReady, match="VINTAGE_EXTENSION_INVALID"):
        Z.apply(root / "out", **arguments(root, expires=dt.date(2027, 3, 31)))
    assert unchanged(snapshot) and not (root / "created.py").exists()


def test_an_existing_output_directory_is_refused_and_its_records_are_kept(tree):
    root, _, _ = tree
    Z.apply(root / "out", **arguments(root))
    kept = (root / "out/extension.json").read_bytes()
    assert X.rollback(root / "out", today=AFTER_SEASON) == {"status": "ROLLED_BACK"}
    for run in (Z.apply, Z.rehearse):
        with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_OUTPUT_EXISTS"):
            run(root / "out", **arguments(root))
    assert (root / "out/extension.json").read_bytes() == kept and (root / "out/release.json").is_file()


def test_the_replay_picks_the_last_committed_prediction_of_each_head(tmp_path, monkeypatch):
    monkeypatch.setattr(Z, "SERVICE_ROOT", tmp_path)
    day = dt.date(2026, 12, 13)

    def receipt(name, head, completed, committed=True):
        folder = tmp_path / day.isoformat() / "automatic184" / name
        folder.mkdir(parents=True)
        body = {"prediction_audit": {"head": head, "completed_at": completed}}
        (folder / "compute-receipt.json").write_text(json.dumps(body))
        if committed:
            (folder / "compute-receipt.committed.json").write_text("{}")

    receipt("prediction-r12-aa-60", "winSK", "2026-12-13T06:27:37+00:00")
    receipt("prediction-r12-aa-5", "winSK", "2026-12-13T07:21:53+00:00")  # later, sorts earlier
    receipt("prediction-r12-aa-3", "winSK", "2026-12-13T07:25:00+00:00", committed=False)
    receipt("prediction-r12-aa-90", "winSK204", "2026-12-13T05:56:08+00:00")
    assert [(p.parent.name, r["prediction_audit"]["head"]) for p, r in Z._served_receipts(day)] == [
        ("prediction-r12-aa-5", "winSK"), ("prediction-r12-aa-90", "winSK204")]


def test_a_second_extension_is_refused(tree):
    root, _, _ = tree
    Z.apply(root / "out", **arguments(root))
    after = {p: p.read_bytes() for p in (X.MODEL, X.SETTINGS, X.POLICY)}
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_ALREADY_EXTENDED"):
        Z.apply(root / "again", **arguments(root))
    assert unchanged(after)


def test_rollback_refuses_after_a_later_registration_and_revoke_still_stops_it(tree):
    root, _, _ = tree
    Z.apply(root / "out", **arguments(root))
    model = C.read(X.MODEL)
    model["entry_receipts"]["2027-01-04"] = {}
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out", today=AFTER_SEASON)
    others = {p: p.read_bytes() for p in (X.SETTINGS, X.POLICY, root / "code.py")}
    # The stop works after a 2027 day was registered and served: that day is now refused, as wanted.
    result = Z.revoke(root / "revoke", today=JANUARY_WEEKDAY)
    after = C.sealed(C.read(X.MODEL), "activation_sha")
    assert result["kind"] == Z.REVOKE_KIND and "vintage_extension" not in after
    assert result["verification"] == {
        "status": "REVOKED_AND_VERIFIED", "last_2026_day": {"day": "2026-12-13", "serving": {"ok": True}}}
    assert V.last_day(after) == dt.date(2026, 12, 31) and "2027-01-04" in after["entry_receipts"]
    assert unchanged(others)
    with pytest.raises(C.AutomationNotReady, match="ROLLOVER219_NOT_EXTENDED"):
        Z.revoke(root / "revoke-again", today=JANUARY_WEEKDAY)


def test_revoke_on_a_meeting_day_needs_the_explicit_flag(tree):
    root, _, _ = tree
    Z.apply(root / "out", **arguments(root))
    applied = X.MODEL.read_bytes()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        Z.revoke(root / "revoke", today=NEW_YEAR)
    assert X.MODEL.read_bytes() == applied
    Z.revoke(root / "revoke-now", today=NEW_YEAR, allow_meeting_day=True)
    assert "vintage_extension" not in C.read(X.MODEL)


def test_a_revoke_that_does_not_verify_puts_the_record_back(tree, monkeypatch):
    root, _, _ = tree
    Z.apply(root / "out", **arguments(root))
    applied = X.MODEL.read_bytes()
    monkeypatch.setattr(X, "_load_production", lambda model: C.require(False, "MODELS_DO_NOT_LOAD"))
    with pytest.raises(C.AutomationNotReady, match="MODELS_DO_NOT_LOAD"):
        Z.revoke(root / "revoke", today=AFTER_SEASON)
    assert X.MODEL.read_bytes() == applied and not (root / "revoke/release.json").exists()


def test_status_and_plan_name_the_state_without_writing(tree, monkeypatch):
    root, _, snapshot = tree
    monkeypatch.setattr(X, "_today", lambda today: today or AFTER_SEASON)
    assert {k: Z.status()[k] for k in ("tree", "extended", "consistent")} == {
        "tree": "base", "extended": False, "consistent": True}
    plan = Z.plan(expires=EXPIRES)
    assert plan["capture_days_added"] == ["2027-01-04", "2027-02-28"] and plan["apply_allowed_from"] == "2026-12-28"
    assert unchanged(snapshot) and not Z.CALENDAR_OUT.exists()
    Z.apply(root / "out", **arguments(root))
    assert {k: Z.status()[k] for k in ("tree", "extended", "expires", "consistent")} == {
        "tree": "patched", "extended": True, "expires": "2027-02-28", "consistent": True}
    (root / "code.py").write_text("LAST_YEAR = 2026\n")  # the code went back, the record and pins did not
    half = Z.status()
    assert half["consistent"] is False and half["stale_pins"] == [str(root / "code.py")]
