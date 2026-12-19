"""219 stage 2b code release: only on a stage-2a tree, all or nothing, and removable later. No real config."""

import datetime as dt
import subprocess

import pytest

pytest.importorskip("horseracing_eval.vintage_extension219")  # exists once stage 1 is applied

from scripts.jrdb_morning184 import common as C  # noqa: E402
from scripts.native_refresh206 import release as X  # noqa: E402
from scripts.rollover219 import annual_release as N  # noqa: E402
from scripts.rollover219 import crossing as K  # noqa: E402
from scripts.rollover219 import release as Z  # noqa: E402
from scripts.tests.test_rollover219_crossing import stage1  # noqa: E402, F401
from scripts.tests.test_rollover219_release import (  # noqa: E402, F401
    AFTER_SEASON,
    REPLAY,
    sha,
    tree,
)


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


@pytest.fixture
def stage2a(stage1, monkeypatch):  # noqa: F811
    """The sandbox after stages 1 and 2a, with a third patch (two changed files) on top of it."""
    root, fresh, verified, _ = stage1
    K.apply(root / "crossing-out", today=AFTER_SEASON)
    code, record, selector = root / "code.py", root / "record.py", root / "selector.py"
    record.write_text("ANNUAL = None\n")
    git(root, "add", "code.py", "selector.py", "record.py")
    git(root, "commit", "-qm", "stage 2a")
    base = {p.name: sha(p) for p in (code, record, selector)}
    code.write_text(code.read_text() + "ANNUAL_CODE = True\n")
    record.write_text("ANNUAL = 'read a sealed record'\n")
    (root / "annual.patch").write_bytes(git(root, "diff"))
    after = {**base, "code.py": sha(code), "record.py": sha(record)}
    git(root, "checkout", "-q", "--", "code.py", "record.py")
    (root / "annual-base.txt").write_text("".join(f"{s}  {n}\n" for n, s in base.items()))
    (root / "annual-after.txt").write_text("".join(f"{s}  {n}\n" for n, s in after.items()))
    for name, value in {
        "PATCH": root / "annual.patch", "BASE_SHAS": root / "annual-base.txt",
        "AFTER_SHAS": root / "annual-after.txt", "RECORD": "record.py",
    }.items():
        monkeypatch.setattr(N, name, value)
    monkeypatch.setattr(N, "_fresh", lambda action: verified)
    watched = (code, record, selector, X.POLICY, X.MODEL, X.SETTINGS)
    return root, fresh, verified, {p: p.read_bytes() for p in watched}


def same(snapshot):
    return all(path.read_bytes() == raw for path, raw in snapshot.items())


def test_apply_adds_the_code_and_pins_the_record_module_without_sealing_a_record(stage2a):
    root, _, _, snapshot = stage2a
    before = C.read(X.MODEL)
    assert N.status() == {
        "tree": "crossing", "extended": True, "crossing_pinned": True, "annual_code_pinned": False,
        "annual_record_sealed": False, "consistent": True, "stale_pins": [],
    }
    fresh = X._verify_fresh
    result = N.apply(root / "out", today=AFTER_SEASON)
    assert X._verify_fresh == fresh and result["kind"] == N.KIND
    assert (root / "code.py").read_text().endswith("ANNUAL_CODE = True\n")
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    record = str((root / "record.py").resolve())
    assert model["code_hashes"][record] == sha(root / "record.py") == settings["code_hashes"][record]
    assert model["code_hashes"][str(root / "code.py")] == sha(root / "code.py")
    assert settings["inference_code_hashes"] == model["code_hashes"]
    unpinned = lambda m: {k: v for k, v in m.items() if k not in ("code_hashes", "activation_sha")}  # noqa: E731
    assert unpinned(model) == unpinned(before) and "annual_vintage" not in model
    assert X.POLICY.read_bytes() == snapshot[X.POLICY]
    sealed = C.sealed(C.read(root / "out/annual-code.json"), "record_sha")
    assert sealed["before_replay"] == REPLAY and sealed["verification"]["status"] == "VERIFIED"
    status = N.status()
    assert status["tree"] == "annual" and status["annual_code_pinned"] and status["consistent"]


def test_rollback_restores_every_byte_while_nothing_else_has_changed(stage2a):
    root, _, _, snapshot = stage2a
    N.apply(root / "out", today=AFTER_SEASON)
    assert not same(snapshot)
    assert X.rollback(root / "out", today=AFTER_SEASON) == {"status": "ROLLED_BACK"}
    assert same(snapshot) and N._tree() == "crossing"


def test_rehearsal_stops_after_the_checks_and_leaves_stage_2a_as_it_was(stage2a):
    root, _, _, snapshot = stage2a
    result = N.rehearse(root / "rehearsal", today=AFTER_SEASON)
    assert result["status"] == "REHEARSED_AND_RESTORED" and same(snapshot) and N._tree() == "crossing"
    assert not (root / "rehearsal/release.json").exists() and not (root / "rehearsal/annual-code.json").exists()
    assert result["applied_file_shas"] != result["restored_file_shas"]
    with pytest.raises(ValueError, match="ROLLOVER219_OUTPUT_EXISTS"):
        N.apply(root / "rehearsal", today=AFTER_SEASON)
    N.apply(root / "out", today=AFTER_SEASON)


@pytest.mark.parametrize("broken", ["verify", "replay", "pins"])
def test_a_failed_check_leaves_stage_2a_untouched_and_says_so(stage2a, monkeypatch, broken):
    root, _, verified, snapshot = stage2a
    if broken == "verify":
        verified["status"] = "NOT_VERIFIED"
    elif broken == "replay":
        verified["replay"] = {**REPLAY, "day": "2026-12-12"}
    else:
        monkeypatch.setattr(X, "_stale", lambda pins: {"something.py"})
    with pytest.raises(ValueError) as failure:
        N.apply(root / "out", today=AFTER_SEASON)
    assert "ROLLOVER219_STATE_AFTER_FAILURE: RESTORED" in failure.value.__notes__
    assert same(snapshot) and not (root / "out/annual-code.json").exists()


def test_it_needs_stage_2a(stage1):  # noqa: F811
    root, _, _, _ = stage1
    with pytest.raises(ValueError, match="ROLLOVER219_STAGE2A_REQUIRED"):
        N.apply(root / "out", today=AFTER_SEASON)


def test_a_second_apply_is_refused(stage2a):
    root, _, _, _ = stage2a
    N.apply(root / "out", today=AFTER_SEASON)
    with pytest.raises(ValueError, match="ROLLOVER219_TREE_NOT_AT_STAGE2A"):
        N.apply(root / "again", today=AFTER_SEASON)


@pytest.mark.parametrize("hour", [(9, 57), (10, 44), (18, 30), (23, 59)])
def test_the_scheduled_jobs_hours_are_refused(stage2a, monkeypatch, hour):
    root, _, _, snapshot = stage2a
    monkeypatch.setattr(Z, "_now", lambda: dt.datetime(2026, 12, 28, *hour, tzinfo=Z.JST))
    with pytest.raises(ValueError, match="ROLLOVER219_OUTSIDE_WORK_HOURS"):
        N.apply(root / "out", today=AFTER_SEASON)
    assert same(snapshot)


def test_unapply_takes_the_code_out_and_restores_the_stage_2a_bytes(stage2a):
    root, _, _, snapshot = stage2a
    N.apply(root / "out", today=AFTER_SEASON)
    # The activation moves on (another day's input is registered), so rollback is no longer possible.
    model = C.read(X.MODEL)
    model["moved_on"] = True
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    with pytest.raises(ValueError, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out", today=AFTER_SEASON)
    result = N.unapply(root / "undo", today=AFTER_SEASON)
    assert result["kind"] == N.UNAPPLY_KIND and N._tree() == "crossing"
    code_files = [p for p in snapshot if p.suffix == ".py"]
    assert all(p.read_bytes() == snapshot[p] for p in code_files)
    after = C.sealed(C.read(X.MODEL), "activation_sha")
    assert str((root / "record.py").resolve()) not in after["code_hashes"] and after["moved_on"] is True


def test_unapply_is_refused_while_a_record_is_sealed(stage2a):
    root, _, _, _ = stage2a
    N.apply(root / "out", today=AFTER_SEASON)
    model = C.read(X.MODEL)
    model["annual_vintage"] = {"kind": "sealed elsewhere"}
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    with pytest.raises(ValueError, match="ROLLOVER219_ANNUAL_RECORD_STILL_SEALED"):
        N.unapply(root / "undo", today=AFTER_SEASON)
    assert N._tree() == "annual"


def test_the_real_lists_keep_every_file_of_stage_2a_in_the_annual_list():
    """So that 206 finds the expected bytes of stage 1's files in whichever list matches."""
    import scripts.native_refresh206.release as real
    import scripts.rollover219.annual_release as annual
    import scripts.rollover219.crossing as crossing

    previous, base, after = (real._shas(p) for p in (crossing.AFTER_SHAS, annual.BASE_SHAS, annual.AFTER_SHAS))
    assert set(previous) <= set(base) == set(after)
    assert all(base[p] == previous[p] for p in previous)
    changed = {p.name for p in base if base[p] != after[p]}
    assert changed == {
        "annual_vintage219.py", "jrdb_production204.py", "vintage_extension219.py",
        "test_annual_vintage219.py", "eve_prediction.py", "service.py", "production.py",
    }
    releases = list(real.SUPERSEDING_LISTS)
    assert releases.index(str(crossing.AFTER_SHAS.relative_to(real.ROOT))) < releases.index(
        str(annual.AFTER_SHAS.relative_to(real.ROOT))
    )


# --- the record ---------------------------------------------------------------------------------------

FIRST = dt.date(2027, 2, 6)


@pytest.fixture
def annual(stage2a, monkeypatch):
    """Stage 2b's code applied in the sandbox, with a COMPLETE manifest and the approval evidence."""
    import json

    root, fresh, verified, _ = stage2a
    N.apply(root / "annual-code-out", today=AFTER_SEASON)
    for name in ("serving.py", "manifest.py"):
        (root / name).write_text(f"# {name}\n")
    monkeypatch.setattr(N, "RECORD_CODE", ("serving.py", "manifest.py"))
    model = C.read(X.MODEL)
    manifest = root / "artifacts/rollover219/annual-2027.complete.json"
    doc = {
        "schema_version": "annual219-manifest-v1", "serving_year": 2027, "data_through": "2026-11-08",
        "reused_from_activation": {"quality_file_sha": model["quality_file_sha"]}, "status": "COMPLETE",
    }
    doc["annual_sha"] = sha_text(json.dumps(doc, sort_keys=True))
    manifest.write_text(json.dumps(doc))
    monkeypatch.setattr(N, "_complete_manifest", lambda path: (manifest, doc))
    evidence = root / "artifacts/rollover219/annual-evidence.json"
    evidence.write_text('{"decision": "serve the 2027 models"}\n')
    answers = {
        "verify-registered": {"status": "VERIFIED", "replay": dict(REPLAY)},
        "verify-withdrawn": {"status": "WITHDRAWN_AND_VERIFIED", "replay": dict(REPLAY)},
    }
    monkeypatch.setattr(N, "_fresh", lambda action: answers.get(action, verified))
    watched = (root / "code.py", root / "record.py", X.POLICY, X.MODEL, X.SETTINGS)
    arguments = dict(manifest=manifest, evidence=evidence, authorized_on=AFTER_SEASON, effective_from=FIRST,
                     today=AFTER_SEASON)
    return root, answers, arguments, {p: p.read_bytes() for p in watched}


def sha_text(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_register_seals_the_record_the_pins_the_expiry_and_the_later_capture_days(annual):
    import json

    from horseracing_eval import annual_vintage219 as A

    root, _, arguments, snapshot = annual
    result = N.register(root / "out", **arguments)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert A.validate(model)["vintage_sha"] == result["vintage_sha"] == model["annual_vintage"]["vintage_sha"]
    assert A.vintage_for_day(model, FIRST - dt.timedelta(days=1)) == A.EXTENDED
    assert A.vintage_for_day(model, FIRST) == A.ANNUAL == A.vintage_for_day(model, dt.date(2027, 3, 6))
    for name in ("serving.py", "manifest.py"):
        path = str((root / name).resolve())
        assert model["code_hashes"][path] == sha(root / name) == settings["code_hashes"][path]
    assert settings["inference_code_hashes"] == model["code_hashes"] and settings["expires"] == "2027-12-31"
    assert result["capture_days_added"] == ["2027-03-06"]
    policy = json.loads(X.POLICY.read_text())
    assert policy["capture_only_dates"][-2:] == ["2027-02-28", "2027-03-06"]
    assert (root / "out/policy.before.json").read_bytes() == snapshot[X.POLICY]
    assert C.sealed(C.read(root / "out/release.json"), "release_sha")["kind"] == N.REGISTER_KIND
    assert N.status()["annual_record_sealed"] is True


def test_rehearse_register_restores_every_byte(annual):
    root, _, arguments, snapshot = annual
    result = N.rehearse_register(root / "rehearsal", **arguments)
    assert result["status"] == "REHEARSED_AND_RESTORED" and result["capture_days_added"] == ["2027-03-06"]
    assert same(snapshot) and not (root / "rehearsal/release.json").exists()
    N.register(root / "out", **arguments)


@pytest.mark.parametrize("broken", ["verify", "replay"])
def test_a_failed_register_check_restores_every_byte_and_says_so(annual, broken):
    root, answers, arguments, snapshot = annual
    if broken == "verify":
        answers["verify-registered"]["status"] = "NOT_VERIFIED"
    else:
        answers["verify-registered"]["replay"] = {**REPLAY, "day": "2026-12-12"}
    with pytest.raises(ValueError) as failure:
        N.register(root / "out", **arguments)
    assert "ROLLOVER219_STATE_AFTER_FAILURE: RESTORED" in failure.value.__notes__
    assert same(snapshot) and not (root / "out/release.json").exists()


@pytest.mark.parametrize("dates", [
    {"effective_from": AFTER_SEASON}, {"authorized_on": AFTER_SEASON + dt.timedelta(days=1)},
])
def test_register_needs_approval_before_a_future_first_day(annual, dates):
    root, _, arguments, snapshot = annual
    with pytest.raises(ValueError, match="ROLLOVER219_DATES_INVALID"):
        N.register(root / "out", **{**arguments, **dates})
    assert same(snapshot)


def test_a_first_day_after_the_extension_leaves_a_gap_and_is_refused(annual):
    root, _, arguments, snapshot = annual
    with pytest.raises(ValueError, match="ANNUAL_VINTAGE_LEAVES_A_GAP"):
        N.register(root / "out", **{**arguments, "effective_from": dt.date(2027, 3, 2)})
    assert same(snapshot)


def test_register_needs_the_annual_code_and_only_runs_once(stage2a, annual):
    root, _, arguments, _ = annual
    N.register(root / "out", **arguments)
    with pytest.raises(ValueError, match="ROLLOVER219_ANNUAL_RECORD_ALREADY_SEALED"):
        N.register(root / "again", **arguments)
    with pytest.raises(ValueError, match="ROLLOVER219_ANNUAL_RECORD_STILL_SEALED"):
        N.unapply(root / "undo", today=AFTER_SEASON)


def test_withdraw_drops_the_record_and_its_pins_and_keeps_the_capture_days(annual):
    import json

    from horseracing_eval import annual_vintage219 as A

    root, _, arguments, snapshot = annual
    N.register(root / "out", **arguments)
    result = N.withdraw(root / "withdraw", today=AFTER_SEASON)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert result["kind"] == N.WITHDRAW_KIND and "annual_vintage" not in model
    assert A.vintage_for_day(model, FIRST) == A.EXTENDED and settings["expires"] == "2027-02-28"
    assert not {str((root / n).resolve()) for n in ("serving.py", "manifest.py")} & set(model["code_hashes"])
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert json.loads(X.POLICY.read_text())["capture_only_dates"][-1] == "2027-03-06"
    N.unapply(root / "undo", today=AFTER_SEASON)
    assert N._tree() == "crossing"


def test_a_failed_withdraw_restores_every_byte(annual):
    root, answers, arguments, _ = annual
    N.register(root / "out", **arguments)
    registered = {p: p.read_bytes() for p in (X.POLICY, X.MODEL, X.SETTINGS)}
    answers["verify-withdrawn"]["status"] = "NOT_VERIFIED"
    with pytest.raises(ValueError, match="ROLLOVER219_WITHDRAW_INCOMPLETE"):
        N.withdraw(root / "withdraw", today=AFTER_SEASON)
    assert same(registered)


def test_the_fresh_checks_read_what_register_and_withdraw_left(annual, monkeypatch):
    from types import SimpleNamespace

    from horseracing_training.source_exclusive180 import production as P

    root, _, arguments, _ = annual
    N.register(root / "out", **arguments)
    model = C.read(X.MODEL)  # the sandbox activation names no registration: the loader is replaced below
    model.update(registration_path="r", registration_file_sha="1" * 64)
    C.write(X.MODEL, C.seal({k: v for k, v in model.items() if k != "activation_sha"}, "activation_sha"))
    monkeypatch.setattr(P, "_code_pins", lambda activation: None)
    loaded = SimpleNamespace(heads={"win77": [1] * 15}, binding={"annual_sha": None, "model_vintage": 2027, "binding_sha": "b"})
    monkeypatch.setattr(P, "load_annual_production", lambda *a, **k: loaded)
    monkeypatch.setattr(Z, "probe", lambda: dict(REPLAY))
    _, doc = N._complete_manifest(None)
    loaded.binding["annual_sha"] = doc["annual_sha"]
    checked = N.verify_registered()
    assert checked["status"] == "VERIFIED" and checked["vintages"]["2027-02-06"] == "annual2027"
    loaded.binding["annual_sha"] = "0" * 64
    with pytest.raises(ValueError, match="ROLLOVER219_ANNUAL_MODELS_DIFFER"):
        N.verify_registered()
    loaded.binding["annual_sha"] = doc["annual_sha"]
    N.withdraw(root / "withdraw", today=AFTER_SEASON)
    assert N.verify_withdrawn() == {"status": "WITHDRAWN_AND_VERIFIED", "last_day": "2027-02-28", "replay": REPLAY}
