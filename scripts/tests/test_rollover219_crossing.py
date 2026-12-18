"""219 stage 2a release: only on a stage-1 tree, all or nothing, and removable later. No real config."""

import datetime as dt
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("horseracing_eval.vintage_extension219")  # exists once stage 1 is applied

from scripts.jrdb_morning184 import common as C  # noqa: E402
from scripts.native_refresh206 import release as X  # noqa: E402
from scripts.rollover219 import crossing as K  # noqa: E402
from scripts.rollover219 import release as Z  # noqa: E402
from scripts.tests.test_rollover219_release import (  # noqa: E402, F401
    AFTER_SEASON,
    REPLAY,
    arguments,
    sha,
    tree,
)

NEW_YEAR_EVE, NEW_YEAR = dt.date(2027, 1, 2), dt.date(2027, 1, 4)


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


@pytest.fixture
def stage1(tree, monkeypatch):  # noqa: F811
    """The sandbox after stage 1, with a second patch (one changed file, one new) on top of it."""
    root, fresh, _ = tree
    Z.apply(root / "stage1-out", **arguments(root))
    code, created, selector = root / "code.py", root / "created.py", root / "selector.py"
    git(root, "add", "code.py", "created.py")
    stage1_shas = {p.name: sha(p) for p in (code, created)}
    code.write_text("LAST_YEAR = 2027\nCROSSING = True\n")
    selector.write_text("CHOICE = 'one place'\n")
    git(root, "add", "-N", "selector.py")
    (root / "crossing.patch").write_bytes(git(root, "diff"))
    after = {**stage1_shas, "code.py": sha(code), "selector.py": sha(selector)}
    code.write_text("LAST_YEAR = 2027\n")
    selector.unlink()
    git(root, "reset", "-q", "--", "selector.py")
    (root / "crossing-base.txt").write_text("".join(f"{s}  {n}\n" for n, s in stage1_shas.items()))
    (root / "crossing-after.txt").write_text("".join(f"{s}  {n}\n" for n, s in after.items()))
    for name, value in {
        "PATCH": root / "crossing.patch", "BASE_SHAS": root / "crossing-base.txt",
        "AFTER_SHAS": root / "crossing-after.txt", "SELECTOR": "selector.py", "NEW_FILES": ("selector.py",),
    }.items():
        monkeypatch.setattr(K, name, value)
    verified = {"status": "VERIFIED", "replay": dict(REPLAY)}
    monkeypatch.setattr(K, "_fresh", lambda action: verified)
    watched = (code, created, X.POLICY, X.MODEL, X.SETTINGS)
    return root, fresh, verified, {p: p.read_bytes() for p in watched}


def same(snapshot):
    return all(path.read_bytes() == raw for path, raw in snapshot.items())


def test_apply_adds_the_code_and_pins_the_choice_without_touching_the_record(stage1):
    root, _, _, snapshot = stage1
    before = C.read(X.MODEL)
    assert K.status() == {
        "tree": "stage1", "extended": True, "selector_pinned": False, "consistent": True,
        "stale_pins": [], "january_inputs_sealed": [],
    }
    fresh = X._verify_fresh
    result = K.apply(root / "out", today=AFTER_SEASON)
    assert X._verify_fresh == fresh and result["kind"] == K.KIND
    assert (root / "code.py").read_text().endswith("CROSSING = True\n") and (root / "selector.py").is_file()
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    selector = str((root / "selector.py").resolve())
    assert model["code_hashes"][selector] == sha(root / "selector.py") == settings["code_hashes"][selector]
    assert model["code_hashes"][str(root / "code.py")] == sha(root / "code.py")
    assert settings["inference_code_hashes"] == model["code_hashes"]
    unpinned = lambda m: {k: v for k, v in m.items() if k not in ("code_hashes", "activation_sha")}  # noqa: E731
    assert unpinned(model) == unpinned(before)  # the extension, the calendar: as stage 1 left them
    assert X.POLICY.read_bytes() == snapshot[X.POLICY]
    record = C.sealed(C.read(root / "out/crossing.json"), "record_sha")
    assert record["before_replay"] == REPLAY and record["verification"]["status"] == "VERIFIED"
    assert K.status()["tree"] == "crossing" and K.status()["selector_pinned"] and K.status()["consistent"]


def test_rollback_restores_every_byte_while_nothing_else_has_changed(stage1):
    root, _, _, snapshot = stage1
    K.apply(root / "out", today=AFTER_SEASON)
    assert not same(snapshot)
    assert X.rollback(root / "out", today=AFTER_SEASON) == {"status": "ROLLED_BACK"}
    assert same(snapshot) and not (root / "selector.py").exists() and K._tree() == "stage1"


def test_rehearsal_stops_after_the_checks_and_leaves_stage_one_as_it_was(stage1):
    root, _, _, snapshot = stage1
    result = K.rehearse(root / "rehearsal", today=AFTER_SEASON)
    assert result["status"] == "REHEARSED_AND_RESTORED" and same(snapshot)
    assert not (root / "selector.py").exists() and K._tree() == "stage1"
    assert not (root / "rehearsal/release.json").exists() and not (root / "rehearsal/crossing.json").exists()
    assert result["applied_file_shas"] != result["restored_file_shas"]
    # The same output directory cannot be used again, by a rehearsal or by the release.
    with pytest.raises(ValueError, match="ROLLOVER219_OUTPUT_EXISTS"):
        K.apply(root / "rehearsal", today=AFTER_SEASON)
    K.apply(root / "out", today=AFTER_SEASON)


@pytest.mark.parametrize("broken", ["verify", "replay", "pins"])
def test_a_failed_check_leaves_stage_one_untouched_and_says_so(stage1, monkeypatch, broken):
    root, _, verified, snapshot = stage1
    if broken == "verify":
        verified["status"] = "NOT_VERIFIED"
    elif broken == "replay":
        verified["replay"] = {**REPLAY, "day": "2026-12-12"}
    else:
        monkeypatch.setattr(X, "_stale", lambda pins: {"something.py"})
    with pytest.raises(ValueError) as failure:
        K.apply(root / "out", today=AFTER_SEASON)
    assert "ROLLOVER219_STATE_AFTER_FAILURE: RESTORED" in failure.value.__notes__
    assert same(snapshot) and not (root / "selector.py").exists()
    assert not (root / "out/release.json").exists() and not (root / "out/crossing.json").exists()


def test_it_needs_stage_one_and_only_runs_once(tree):  # noqa: F811
    root, _, _ = tree
    with pytest.raises(ValueError, match="ROLLOVER219_STAGE1_REQUIRED"):
        K.apply(root / "out", today=AFTER_SEASON)


def test_a_second_apply_is_refused(stage1):
    root, _, _, _ = stage1
    K.apply(root / "out", today=AFTER_SEASON)
    with pytest.raises(ValueError, match="ROLLOVER219_TREE_NOT_AT_STAGE1"):
        K.apply(root / "again", today=AFTER_SEASON)


@pytest.mark.parametrize("hour", [(9, 57), (10, 44), (18, 30), (23, 59)])
def test_the_scheduled_jobs_hours_are_refused(stage1, monkeypatch, hour):
    root, _, _, snapshot = stage1
    monkeypatch.setattr(Z, "_now", lambda: dt.datetime(2026, 12, 28, *hour, tzinfo=Z.JST))
    with pytest.raises(ValueError, match="ROLLOVER219_OUTSIDE_WORK_HOURS"):
        K.apply(root / "out", today=AFTER_SEASON)
    assert same(snapshot)


def test_a_2027_meeting_day_is_refused(stage1):
    root, _, _, snapshot = stage1
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY") as failure:
        K.apply(root / "out", today=NEW_YEAR)
    assert "ROLLOVER219_STATE_AFTER_FAILURE: RESTORED" in failure.value.__notes__ and same(snapshot)
    K.apply(root / "out2", today=NEW_YEAR_EVE)


@pytest.fixture
def january(stage1, monkeypatch):
    """Applied, then the first January morning: the activation moves on, with crossing-sealed inputs."""
    import json

    from scripts.jrdb_race_probe190 import features

    # The selector arrives with the patch itself: before it is applied there is nothing to ask.
    G = pytest.importorskip("scripts.source_exclusive180.input_generation")

    # The research registration behind the relative code set is an artifact, absent from a sandbox.
    monkeypatch.setattr(features, "required_code_paths", lambda: {"/research190.py"})
    root = stage1[0]
    K.apply(root / "out", today=AFTER_SEASON)
    model = C.read(X.MODEL)
    pointers = {}
    for kind, generation in (("past", G.CROSSING), ("relative", G.CROSSING), ("past-2026", G.REGISTERED)):
        seal = root / f"artifacts/{kind}-seal.json"
        pins = dict.fromkeys(G._code_sets(kind.split("-")[0])[generation], "0" * 64)
        seal.write_text(json.dumps({"code_hashes": pins}))
        pointers[kind] = {"manifest_path": str(seal)}
    model["past_inputs"] = {"2026-12-27": pointers["past-2026"], "2027-01-04": pointers["past"]}
    model["relative_inputs"] = {"2027-01-04": pointers["relative"]}
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    return root, stage1[3], pointers


def test_unapply_takes_the_code_out_and_withdraws_the_crossing_inputs_by_name(january):
    root, snapshot, pointers = january
    assert K.status()["january_inputs_sealed"] == ["2027-01-04"]
    with pytest.raises(ValueError, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out", today=dt.date(2027, 1, 6))
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        K.unapply(root / "undo", today=NEW_YEAR)
    result = K.unapply(root / "undo", today=dt.date(2027, 1, 6))
    assert result["kind"] == K.UNAPPLY_KIND and K._tree() == "stage1"
    assert (root / "code.py").read_bytes() == snapshot[root / "code.py"] and not (root / "selector.py").exists()
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    selector = str((root / "selector.py").resolve())
    assert selector not in model["code_hashes"] and selector not in settings["code_hashes"]
    assert settings["inference_code_hashes"] == model["code_hashes"] and not X._stale(model["code_hashes"])
    # The registered code is never left facing a seal it did not make: those pointers go, by name.
    assert result["withdrawn_day_inputs"] == {"past_inputs": ["2027-01-04"], "relative_inputs": ["2027-01-04"]}
    assert model["past_inputs"] == {"2026-12-27": pointers["past-2026"]} and model["relative_inputs"] == {}
    assert "vintage_extension" in model  # the extension is stage 1's to revoke
    assert result["status_after"] == {
        "tree": "stage1", "extended": True, "selector_pinned": False, "consistent": True,
        "stale_pins": [], "january_inputs_sealed": [],
    }
    released = C.sealed(C.read(root / "undo/release.json"), "release_sha")
    assert released["withdrawn_day_inputs"] == result["withdrawn_day_inputs"]
    # ...and the release can be put back.
    K.apply(root / "again", today=dt.date(2027, 1, 6))


def test_an_unapply_that_does_not_verify_puts_everything_back(january, monkeypatch):
    root, _, _ = january
    applied = {p: p.read_bytes() for p in (root / "code.py", root / "selector.py", X.MODEL, X.SETTINGS)}

    def refuse(today):
        raise ValueError("RELEASE206_FRESH_VERIFY_FAILED")

    monkeypatch.setattr(X, "_verify_fresh", refuse)
    with pytest.raises(ValueError, match="RELEASE206_FRESH_VERIFY_FAILED"):
        K.unapply(root / "undo", today=dt.date(2027, 1, 6))
    assert all(p.read_bytes() == raw for p, raw in applied.items()) and K._tree() == "crossing"
    assert not (root / "undo/release.json").exists()


def test_unapply_carries_the_days_scheduler_state_to_the_new_settings(january):
    root, _, _ = january
    today = dt.date(2027, 1, 6)
    settings = C.read(X.SETTINGS)
    state = X._day_state(settings, today)
    state.parent.mkdir(parents=True)
    C.write(state, C.seal({"settings_sha": settings["settings_sha"], "events": ["kept"]}, "state_sha"))
    result = K.unapply(root / "undo", today=today)
    moved = C.sealed(C.read(state), "state_sha")
    assert moved["settings_sha"] == result["settings_sha_after"] == C.read(X.SETTINGS)["settings_sha"]
    assert moved["events"] == ["kept"] and result["settings_sha_after"] != settings["settings_sha"]


def test_a_failed_unapply_restores_the_days_scheduler_state_too(january, monkeypatch):
    root, _, _ = january
    today = dt.date(2027, 1, 6)
    settings = C.read(X.SETTINGS)
    state = X._day_state(settings, today)
    state.parent.mkdir(parents=True)
    C.write(state, C.seal({"settings_sha": settings["settings_sha"], "events": ["kept"]}, "state_sha"))
    before = state.read_bytes()

    def refuse(out, document, **kwargs):
        if Path(out).name == "release.json":
            raise OSError("disk full")
        return write(out, document, **kwargs)

    write = C.write
    monkeypatch.setattr(C, "write", refuse)
    with pytest.raises(OSError, match="disk full"):
        K.unapply(root / "undo", today=today)
    assert state.read_bytes() == before and K._tree() == "crossing"


def test_unapply_never_reseals_a_pinned_file_that_changed_for_another_reason(january):
    root, _, _ = january
    other = root / "other.py"
    other.write_text("ONE = 1\n")
    for path, key in ((X.MODEL, "activation_sha"), (X.SETTINGS, "settings_sha")):
        document = C.read(path)
        document["code_hashes"][str(other)] = sha(other)
        if "inference_code_hashes" in document:
            document["inference_code_hashes"] = C.read(X.MODEL)["code_hashes"]
        C.write(path, C.seal(document, key))
    other.write_text("ONE = 2\n")
    before = {p: p.read_bytes() for p in (root / "code.py", root / "selector.py", X.MODEL, X.SETTINGS)}
    with pytest.raises(ValueError, match="ROLLOVER219_PINS_NOT_CURRENT"):
        K.unapply(root / "undo", today=dt.date(2027, 1, 6))
    assert all(p.read_bytes() == raw for p, raw in before.items()) and K._tree() == "crossing"


@pytest.mark.parametrize("hour", [(9, 57), (18, 30)])
def test_unapply_keeps_the_same_hours(january, monkeypatch, hour):
    root, _, _ = january
    monkeypatch.setattr(Z, "_now", lambda: dt.datetime(2027, 1, 6, *hour, tzinfo=Z.JST))
    with pytest.raises(ValueError, match="ROLLOVER219_OUTSIDE_WORK_HOURS"):
        K.unapply(root / "undo", today=dt.date(2027, 1, 6))
    assert K._tree() == "crossing"


def test_stage_one_rollback_is_refused_while_the_crossing_code_is_in_place(stage1):
    root, _, _, _ = stage1
    K.apply(root / "out", today=AFTER_SEASON)
    with pytest.raises(ValueError, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "stage1-out", today=AFTER_SEASON)
    assert K._tree() == "crossing"


def test_stage_one_revoke_still_stops_2027_with_the_crossing_code_in_place(stage1):
    root, _, _, _ = stage1
    K.apply(root / "out", today=AFTER_SEASON)
    result = Z.revoke(root / "revoke", today=AFTER_SEASON)
    assert result["verification"]["status"] == "REVOKED_AND_VERIFIED"
    assert "vintage_extension" not in C.read(X.MODEL) and K._tree() == "crossing"


def test_the_206_check_knows_both_219_states_of_a_phase0_file(stage1, monkeypatch):
    """In production stage 1 rewrites two files of 206's own phase-0 list: the sandbox's code.py."""
    root, _, _, _ = stage1
    before_stage1 = X._shas(Z.BASE_SHAS)[root / "code.py"]
    with (root / "phase0.txt").open("a") as listing:
        listing.write(f"{before_stage1}  code.py\n")
    monkeypatch.setattr(X, "SUPERSEDING_LISTS", ())
    with pytest.raises(ValueError, match="RELEASE206_PATCHED_FILES_UNEXPECTED"):
        K.apply(root / "refused", today=AFTER_SEASON)
    assert K._tree() == "stage1" and K.status()["selector_pinned"] is False
    # The two lists 206 is told about, in release order (the sandbox's names for them).
    monkeypatch.setattr(X, "SUPERSEDING_LISTS", ("after.txt", "crossing-after.txt"))
    assert X.check(today=AFTER_SEASON)["tree"] == "patched"
    K.apply(root / "out", today=AFTER_SEASON)
    assert X.check(today=AFTER_SEASON)["stale_pins"] == [] and K._tree() == "crossing"
    X.rollback(root / "out", today=AFTER_SEASON)
    assert X.check(today=AFTER_SEASON)["stale_pins"] == [] and K._tree() == "stage1"


def test_the_real_lists_keep_every_file_of_stage_one_in_the_crossing_list():
    """So that 206 finds the expected bytes of stage 1's files in whichever list matches."""
    import scripts.native_refresh206.release as real
    import scripts.rollover219.crossing as crossing
    import scripts.rollover219.release as stage_one

    extension, after, base = (real._shas(p) for p in (stage_one.AFTER_SHAS, crossing.AFTER_SHAS, crossing.BASE_SHAS))
    assert set(extension) <= set(base) <= set(after)
    assert all(base[p] == extension[p] for p in extension)
    lists = [str(p.relative_to(real.ROOT)) for p in (stage_one.AFTER_SHAS, crossing.AFTER_SHAS)]
    assert list(real.SUPERSEDING_LISTS)[:2] == lists  # 219 stage 2b's list follows (its own test)
