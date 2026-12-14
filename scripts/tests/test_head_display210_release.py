"""Top2 display authorization release: all or nothing, the verdict untouched. No real config."""

import datetime as dt
import hashlib
import json
import subprocess

import pytest
from horseracing_eval import head_display210 as D

from scripts.head_display210 import release as H
from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as X

MONDAY, SATURDAY = dt.date(2026, 12, 14), dt.date(2026, 12, 19)
REGISTRATION = "a" * 64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "artifacts/evidence").mkdir(parents=True)
    monkeypatch.setattr(X, "PLIST", tmp_path / "absent.plist")
    monkeypatch.setattr(X, "SERVER_PLIST", tmp_path / "absent-server.plist")
    code = root / "code.py"
    code.write_text("HIDES = 'top2'\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "code.py"], cwd=root, check=True)
    base = sha(code)
    code.write_text("HIDES = None\n")
    patch = subprocess.run(["git", "diff"], cwd=root, check=True, capture_output=True).stdout
    after = sha(code)
    code.write_text("HIDES = 'top2'\n")
    (root / "top2.patch").write_bytes(patch)
    (root / "base.txt").write_text(f"{base}  code.py\n")
    (root / "after.txt").write_text(f"{after}  code.py\n")
    phase0 = root / "phase0.py"
    phase0.write_text("FLOOR = 5\n")
    (root / "phase0.txt").write_text(f"{sha(phase0)}  phase0.py\n")

    policy = root / "config/policy.json"
    policy.write_text('{\n  "jra_official_interval_seconds": 5,\n  "capture_only_dates": []\n}\n')
    quality = root / "artifacts/quality.json"
    quality.write_text(json.dumps({"heads": {"top2": "FAIL", "top3": "PASS"}, "registration_sha": REGISTRATION}))
    evidence = root / "artifacts/evidence/evidence.json"
    evidence.write_text('{"decision": "show top2"}\n')
    model = C.seal(
        {
            "code_hashes": {str(code): base},
            "official_calendar": {"venues_by_day": {SATURDAY.isoformat(): ["06"]}},
            "entry_receipts": {"2026-12-13": {}},
            "quality_path": str(quality),
            "quality_file_sha": sha(quality),
            "registration_sha": REGISTRATION,
            "completed_receipt_shas": {"top2": ["b" * 64], "top3": ["c" * 64]},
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
    for name, value in {"PATCH": root / "top2.patch", "BASE_SHAS": root / "base.txt", "AFTER_SHAS": root / "after.txt"}.items():
        monkeypatch.setattr(H, name, value)
    monkeypatch.setattr(X.contract, "load_policy", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(X.contract, "validate_activation", lambda *a, **k: None)
    monkeypatch.setattr(X.C, "load_settings", lambda p: C.sealed(C.read(p), "settings_sha"))
    monkeypatch.setattr(X, "_load_production", lambda model: None)
    monkeypatch.setattr(X, "_validate_serving", lambda policy: None)
    monkeypatch.setattr(X, "_verify_fresh", lambda today: X.verify(today))
    monkeypatch.setattr(H, "_verify_fresh", lambda day: H.verify(day))
    watched = (code, policy, model_path, settings_path, quality, evidence)
    return root, code, evidence, {p: p.read_bytes() for p in watched}


def unchanged(snapshot):
    return all(path.read_bytes() == raw for path, raw in snapshot.items())


def release(root, evidence, **changes):
    return H.apply(root / "out", **{"evidence": evidence, "effective_from": MONDAY, "today": MONDAY, **changes})


def test_apply_patches_authorizes_and_repins_as_one_step(tree):
    root, code, evidence, snapshot = tree
    repin, fresh = X._repin, X._verify_fresh
    result = release(root, evidence)
    assert (X._repin, X._verify_fresh) == (repin, fresh)
    assert code.read_text() == "HIDES = None\n"
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    quality = C.read(model["quality_path"])
    value = D.validate(model, quality, check_evidence=True)
    assert value["authorized_on"] == value["effective_from"] == MONDAY.isoformat()
    assert value["evidence"] == {"path": str(evidence), "file_sha": sha(evidence)}
    assert model["code_hashes"] == {str(code): sha(code), D.__file__: sha(X.Path(D.__file__))}
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert D.head_state(model, quality, "top2", day=MONDAY)[0] is True
    assert result["kind"] == H.KIND and result["stale_pins"] == []
    # The verdict, its file and the evidence are not this release's to change.
    quality_path = X.Path(model["quality_path"])
    assert quality_path.read_bytes() == snapshot[quality_path] and quality["heads"]["top2"] == "FAIL"
    assert model["quality_file_sha"] == sha(quality_path)
    assert evidence.read_bytes() == snapshot[evidence]


def test_rollback_restores_every_byte(tree):
    root, _, evidence, snapshot = tree
    release(root, evidence)
    assert not unchanged(snapshot)
    assert X.rollback(root / "out", today=MONDAY) == {"status": "ROLLED_BACK"}
    assert unchanged(snapshot)


def test_status_names_each_state_and_flags_a_half_applied_one(tree, monkeypatch):
    root, code, evidence, _ = tree
    monkeypatch.setattr(X, "_today", lambda today: today or MONDAY)
    assert {k: H.status()[k] for k in ("tree", "authorized", "consistent")} == {
        "tree": "base", "authorized": False, "consistent": True}
    release(root, evidence)
    assert {k: H.status()[k] for k in ("tree", "authorized", "consistent")} == {
        "tree": "patched", "authorized": True, "consistent": True}
    patched = code.read_bytes()
    code.write_text("HIDES = 'top2'\n")  # the code went back, the authorization and pins did not
    half = H.status()
    assert half["consistent"] is False and half["stale_pins"] == [str(code)]
    code.write_bytes(patched)
    H.revoke(root / "revoke", today=MONDAY)
    assert {k: H.status()[k] for k in ("tree", "authorized", "consistent")} == {
        "tree": "patched", "authorized": False, "consistent": True}


def test_rollback_refuses_after_a_later_registration(tree):
    root, _, evidence, _ = tree
    release(root, evidence)
    model = C.read(X.MODEL)
    model["entry_receipts"]["2026-12-19"] = {}
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out", today=MONDAY)


@pytest.mark.parametrize("broken", ["authorization", "pins"])
def test_a_failed_verification_leaves_nothing_behind(tree, monkeypatch, broken):
    root, _, evidence, snapshot = tree
    if broken == "authorization":
        monkeypatch.setattr(H, "_verify_fresh", lambda day: C.require(False, "RELEASE210_FRESH_VERIFY_FAILED"))
    else:
        monkeypatch.setattr(X, "_verify_fresh", lambda day: C.require(False, "RELEASE206_FRESH_VERIFY_FAILED"))
    with pytest.raises(C.AutomationNotReady, match="FRESH_VERIFY_FAILED"):
        release(root, evidence)
    assert unchanged(snapshot) and not (root / "out/release.json").exists()


def test_a_meeting_day_is_refused_untouched(tree):
    root, _, evidence, snapshot = tree
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        release(root, evidence, today=SATURDAY, effective_from=SATURDAY)
    assert unchanged(snapshot) and not (root / "out").exists()


def test_refused_inputs_leave_everything_untouched(tree, tmp_path):
    root, _, evidence, snapshot = tree
    outside = tmp_path / "evidence.json"
    outside.write_text("{}")
    with pytest.raises(C.AutomationNotReady, match="RELEASE210_EVIDENCE_REQUIRED"):
        release(root, outside)
    with pytest.raises(C.AutomationNotReady, match="RELEASE210_EFFECTIVE_DAY_IN_THE_PAST"):
        release(root, evidence, effective_from=MONDAY - dt.timedelta(days=1))
    assert unchanged(snapshot) and not (root / "out").exists()


def test_a_passing_head_cannot_be_authorized(tree):
    """Nothing to authorize once the gate says PASS: the contract refuses and all is restored."""
    root, _, evidence, snapshot = tree
    model = C.read(X.MODEL)
    quality = X.Path(model["quality_path"])
    quality.write_text(json.dumps({"heads": {"top2": "PASS", "top3": "PASS"}, "registration_sha": REGISTRATION}))
    C.write(X.MODEL, C.seal({**model, "quality_file_sha": sha(quality)}, "activation_sha"))
    before = {p: p.read_bytes() for p in snapshot}
    with pytest.raises(D.SourceNotReady, match="HEAD_DISPLAY_AUTHORIZATION_TARGET_DIFFERS"):
        release(root, evidence)
    assert unchanged(before)


def test_a_second_authorization_is_refused(tree):
    root, _, evidence, _ = tree
    release(root, evidence)
    after = {p: p.read_bytes() for p in (X.MODEL, X.SETTINGS)}
    with pytest.raises(C.AutomationNotReady, match="RELEASE210_ALREADY_AUTHORIZED"):
        H.apply(root / "again", evidence=evidence, effective_from=MONDAY, today=MONDAY)
    assert unchanged(after)


def test_revoke_drops_only_the_authorization_even_after_later_registrations(tree):
    root, code, evidence, _ = tree
    release(root, evidence)
    model = C.read(X.MODEL)
    model["entry_receipts"]["2026-12-19"] = {}
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    settings = X.SETTINGS.read_bytes()
    result = H.revoke(root / "revoke", today=MONDAY)
    after = C.sealed(C.read(X.MODEL), "activation_sha")
    assert D.KEY not in after and "2026-12-19" in after["entry_receipts"]
    assert {k: v for k, v in after.items() if k != "activation_sha"} == {
        k: v for k, v in model.items() if k not in ("activation_sha", D.KEY)
    }
    assert D.head_state(after, C.read(after["quality_path"]), "top2", day=MONDAY) == (False, None)
    assert X.SETTINGS.read_bytes() == settings and code.read_text() == "HIDES = None\n"
    assert result["kind"] == H.REVOKE_KIND
    assert result["revoked_authorization_sha"] == model[D.KEY]["authorization_sha"]
    with pytest.raises(C.AutomationNotReady, match="RELEASE210_NOT_AUTHORIZED"):
        H.revoke(root / "revoke2", today=MONDAY)


def test_a_failed_revoke_restores_the_activation(tree, monkeypatch):
    root, _, evidence, _ = tree
    release(root, evidence)
    before = X.MODEL.read_bytes()
    monkeypatch.setattr(X, "_verify_fresh", lambda day: C.require(False, "RELEASE206_FRESH_VERIFY_FAILED"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_FRESH_VERIFY_FAILED"):
        H.revoke(root / "revoke", today=MONDAY)
    assert X.MODEL.read_bytes() == before and not (root / "revoke/release.json").exists()


def test_revoke_refuses_a_meeting_day(tree):
    root, _, evidence, _ = tree
    release(root, evidence)
    before = X.MODEL.read_bytes()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        H.revoke(root / "revoke", today=SATURDAY)
    assert X.MODEL.read_bytes() == before
