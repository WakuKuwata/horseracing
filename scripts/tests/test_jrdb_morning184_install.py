"""LaunchAgent transitions in a temporary owner tree and fake launchctl only."""

import copy
import datetime as dt
import json
import os
import plistlib
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.jrdb_morning184 import common as C
from scripts.jrdb_morning184 import install as I


class FakeLaunchctl:
    def __init__(self):
        self.loaded = {}
        self.calls = []
        self.fail_bootstrap = set()
        self.print_error = False

    def __call__(self, argv):
        assert argv[0] == "/bin/launchctl"
        self.calls.append(tuple(argv))
        action = argv[1]
        if action == "print":
            if self.print_error:
                return SimpleNamespace(returncode=1, stdout="", stderr="Permission denied")
            label = argv[2].split("/", 2)[2]
            if label not in self.loaded:
                return SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
            value = self.loaded[label]
            args = "\n".join("\t\t" + a for a in value["plist"]["ProgramArguments"])
            text = (
                f"gui/{os.getuid()}/{label} = {{\n\tpath = {value['path']}\n"
                f"\tprogram = {value['plist']['ProgramArguments'][0]}\n\targuments = {{\n{args}\n\t}}\n"
                "\tenvironment = {\n\t\tSYNTHETIC_CREDENTIAL => should-never-be-recorded\n\t}\n"
                "\tlast exit code = 0\n}\n"
            )
            return SimpleNamespace(returncode=0, stdout=text, stderr="")
        if action == "bootout":
            label = argv[2].split("/", 2)[2]
            assert label in (I.LABEL, I.OLD_LABEL)
            if label not in self.loaded:
                return SimpleNamespace(returncode=1, stdout="", stderr="Could not find service")
            del self.loaded[label]
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert action == "bootstrap"
        path = Path(argv[3])
        value = plistlib.loads(path.read_bytes())
        label = value["Label"]
        assert label in (I.LABEL, I.OLD_LABEL)
        if label in self.fail_bootstrap:
            return SimpleNamespace(
                returncode=1, stdout="", stderr="SYNTHETIC_CREDENTIAL not public"
            )
        assert label not in self.loaded
        self.loaded[label] = {"path": str(path), "plist": value}
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def mutations(self):
        return [call for call in self.calls if call[1] != "print"]


@pytest.fixture
def installation(tmp_path, monkeypatch):
    root = tmp_path / "owner"
    root.mkdir()
    monkeypatch.setattr(C, "ROOT", root)
    settings = {"owner_root": str(root)}
    path = root / "config/jrdb-morning184.json"
    C.write(path, C.seal(settings, "settings_sha"))
    monkeypatch.setattr(C, "load_settings", lambda p: (settings, {}, {}))
    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    old = agents / (I.OLD_LABEL + ".plist")
    value = {
        "Label": I.OLD_LABEL,
        "ProgramArguments": [
            str(root / "training/.venv/bin/python"),
            "-m",
            I.LEGACY_MODULE,
        ],
        "EnvironmentVariables": {"OLD_MARKER": "private-original"},
        "StartInterval": 900,
    }
    old.write_bytes(plistlib.dumps(value))
    old.chmod(0o640)
    other = agents / "jp.kyotei.unrelated.plist"
    other.write_bytes(b"untouched other application")
    ctl = FakeLaunchctl()
    ctl.loaded[I.OLD_LABEL] = {"path": str(old), "plist": copy.deepcopy(value)}
    return SimpleNamespace(
        root=root,
        settings=settings,
        path=path,
        agents=agents,
        old=old,
        old_bytes=old.read_bytes(),
        ctl=ctl,
        other=other,
        out=root / "artifacts/jrdb-morning184/installation-one",
    )


def install(e, **kwargs):
    return I.install(e.path, out=e.out, launch_agents_dir=e.agents, command_runner=e.ctl, **kwargs)


def test_plan_never_mutates_launchd_or_the_existing_agent(installation):
    e = installation
    result, _ = install(e)
    assert result["status"] == "PLAN_ONLY" and e.ctl.mutations() == []
    assert e.old.read_bytes() == e.old_bytes
    assert I.LABEL not in e.ctl.loaded


def test_install_stops_only_obsolete_label_and_loads_private_native_agent(installation):
    e = installation
    result, path = install(e, apply=True)
    assert result["status"] == "INSTALLED" and I.LABEL in e.ctl.loaded
    assert I.OLD_LABEL not in e.ctl.loaded and not e.old.exists()
    new = e.agents / (I.LABEL + ".plist")
    value = plistlib.loads(new.read_bytes())
    assert value["StartInterval"] == 60 and value["RunAtLoad"] is True
    assert value["WorkingDirectory"] == str(e.root)
    assert value["ProgramArguments"] == [
        str(e.root / "live/.venv/bin/python"),
        "-m",
        I.SCHEDULER_MODULE,
        "--settings",
        str(e.path),
        "--send",
    ]
    assert value["EnvironmentVariables"] == I.THREAD_ENV
    assert stat.S_IMODE(new.stat().st_mode) == 0o600
    assert Path(result["before_path"]).stat().st_mode & 0o777 == 0o600
    assert (e.out / "backup/old.plist").read_bytes() == e.old_bytes
    assert e.other.read_bytes() == b"untouched other application"
    assert "SYNTHETIC_CREDENTIAL" not in path.read_text()
    assert (
        I.status(e.path, launch_agents_dir=e.agents, command_runner=e.ctl)["status"] == "INSTALLED"
    )


def test_same_configuration_is_idempotent_without_rebootstrapping(installation):
    e = installation
    first, path = install(e, apply=True)
    mutations = list(e.ctl.mutations())
    second, second_path = install(e, apply=True)
    assert second == first and second_path == path
    assert e.ctl.mutations() == mutations


def test_broken_destination_symlink_refuses_before_stopping_old_agent(installation):
    e = installation
    (e.agents / (I.LABEL + ".plist")).symlink_to(e.agents / "missing")
    with pytest.raises(C.AutomationNotReady, match="FILE_SYMLINK"):
        install(e, apply=True)
    assert e.ctl.mutations() == [] and e.old.read_bytes() == e.old_bytes


@pytest.mark.parametrize("which", ["file", "loaded", "oldfile", "statuserror"])
def test_unknown_configuration_is_refused_before_any_mutation(installation, which):
    e = installation
    new = e.agents / (I.LABEL + ".plist")
    value = I.plist_document(e.settings, e.path)
    if which == "file":
        value["StartInterval"] = 1
        new.write_bytes(plistlib.dumps(value))
    elif which == "loaded":
        new.write_bytes(plistlib.dumps(value))
        value["ProgramArguments"][2] = "unknown.module"
        e.ctl.loaded[I.LABEL] = {"path": str(new), "plist": value}
    elif which == "oldfile":
        e.old.write_bytes(plistlib.dumps({"Label": I.OLD_LABEL, "ProgramArguments": ["unknown"]}))
    else:
        e.ctl.print_error = True
    with pytest.raises(C.AutomationNotReady):
        install(e, apply=True)
    assert e.ctl.mutations() == []


def test_bootstrap_failure_restores_exact_old_bytes_mode_and_loaded_state(installation):
    e = installation
    e.ctl.fail_bootstrap.add(I.LABEL)
    with pytest.raises(C.AutomationNotReady, match="INSTALL_FAILED_ROLLED_BACK"):
        install(e, apply=True)
    assert e.old.read_bytes() == e.old_bytes and stat.S_IMODE(e.old.stat().st_mode) == 0o640
    assert I.OLD_LABEL in e.ctl.loaded and I.LABEL not in e.ctl.loaded
    assert not (e.agents / (I.LABEL + ".plist")).exists()
    failure = C.read(e.out / "failure.json")
    assert failure["status"] == "INSTALL_FAILED_ROLLED_BACK"
    assert "SYNTHETIC_CREDENTIAL" not in json.dumps(failure)
    assert e.other.read_bytes() == b"untouched other application"


@pytest.mark.parametrize("previously_loaded", [True, False])
def test_explicit_rollback_reproduces_loaded_and_unloaded_old_states(
    installation, previously_loaded
):
    e = installation
    if not previously_loaded:
        e.ctl.loaded.clear()
    _, path = install(e, apply=True)
    result, _ = I.rollback(
        path,
        out=e.out.parent / "rollback",
        apply=True,
        launch_agents_dir=e.agents,
        command_runner=e.ctl,
    )
    assert result["status"] == "ROLLED_BACK"
    assert (I.OLD_LABEL in e.ctl.loaded) == previously_loaded
    assert I.LABEL not in e.ctl.loaded and e.old.read_bytes() == e.old_bytes
    assert stat.S_IMODE(e.old.stat().st_mode) == 0o640


def test_rollback_plan_does_not_stop_native_agent(installation):
    e = installation
    _, path = install(e, apply=True)
    before = list(e.ctl.mutations())
    result, _ = I.rollback(
        path,
        out=e.out.parent / "rollback",
        apply=False,
        launch_agents_dir=e.agents,
        command_runner=e.ctl,
    )
    assert result["status"] == "ROLLBACK_PLAN" and e.ctl.mutations() == before


def test_tampered_backup_is_rejected_before_stopping_any_agent(installation):
    e = installation
    _, path = install(e, apply=True)
    (e.out / "backup/old.plist").write_bytes(b"changed")
    before = list(e.ctl.mutations())
    with pytest.raises(C.AutomationNotReady, match="BACKUP_CHANGED"):
        I.rollback(
            path,
            out=e.out.parent / "rollback",
            apply=True,
            launch_agents_dir=e.agents,
            command_runner=e.ctl,
        )
    assert e.ctl.mutations() == before and I.LABEL in e.ctl.loaded


def test_changed_current_plist_is_never_overwritten_or_stopped_during_rollback(
    installation,
):
    e = installation
    _, path = install(e, apply=True)
    new = e.agents / (I.LABEL + ".plist")
    new.write_bytes(b"changed independently after install")
    before = list(e.ctl.mutations())
    with pytest.raises(C.AutomationNotReady, match="CONCURRENT_FILE_CHANGE"):
        I.rollback(
            path,
            out=e.out.parent / "rollback",
            apply=True,
            launch_agents_dir=e.agents,
            command_runner=e.ctl,
        )
    assert (
        e.ctl.mutations() == before and new.read_bytes() == b"changed independently after install"
    )


def test_failed_restoration_is_not_reported_as_a_success(installation):
    e = installation
    e.ctl.fail_bootstrap.update((I.LABEL, I.OLD_LABEL))
    with pytest.raises(C.AutomationNotReady, match="INSTALL_ROLLBACK_FAILED"):
        install(e, apply=True)
    assert C.read(e.out / "failure.json")["status"] == "INSTALL_FAILED_ROLLBACK_INCOMPLETE"


def test_loaded_agent_without_its_original_file_cannot_be_changed(installation):
    e = installation
    e.old.unlink()
    with pytest.raises(C.AutomationNotReady, match="FILE_REQUIRED_FOR_ROLLBACK"):
        install(e, apply=True)
    assert e.ctl.mutations() == []


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    from horseracing_eval import source_exclusive180 as native

    root = tmp_path / "owner"
    root.mkdir()
    monkeypatch.setattr(C, "ROOT", root)
    source = Path(__file__).resolve().parents[2]
    code = {}
    for n in range(48):
        path = root / f"runtime/code{n}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"# native runtime {n}\n")
        code[str(path)] = C.file_sha(path)
    for name in ("common", "collector", "history", "pipeline", "scheduler", "install", "t15_audit"):
        path = root / f"scripts/jrdb_morning184/{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# frozen automation\n")
    monkeypatch.setattr(C, "__file__", str(root / "scripts/jrdb_morning184/common.py"))
    for name in (
        "scrape/src/horseracing_scrape/jrdb/request_gate.py",
        "scrape/src/horseracing_scrape/jrdb/fetch.py",
        "scrape/src/horseracing_scrape/jrdb/research179/collector.py",
        "scripts/jrdb179_forward/capture.py",
        "scripts/source_exclusive180/history.py",
        "scripts/source_exclusive180/calendar.py",
        "scrape/src/horseracing_scrape/jra/fetch.py",
        "scrape/src/horseracing_scrape/jra/policy.py",
        "scrape/src/horseracing_scrape/jra/navigate.py",
        "scrape/src/horseracing_scrape/jra/parse/changes.py",
        "scrape/src/horseracing_scrape/jra/parse/results.py",
        "scrape/src/horseracing_scrape/robots_cache.py",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# public reused raw collector\n")
    policy = root / "config/source-operations.json"
    C.write(policy, C.read(source / "config/source-operations.json"))
    quality = C.write(root / "artifacts/quality.json", {"status": "PASS"})
    promotion = C.write(root / "artifacts/promotion.json", {"status": "PROMOTED"})
    calendar = {"status": "OFFICIAL_CALENDAR_VERIFIED", "source": "jra_official"}
    calendar_path = C.write(root / "artifacts/calendar.json", calendar)
    anchor = C.write(root / I.ANCHOR_RELATIVE, {"trusted": "fake-public-anchor"})
    monkeypatch.setattr(I, "ANCHOR_SHA", C.file_sha(anchor))
    config = {
        "status": "ACTIVE",
        "deployment_release": "source-adoption183",
        "code_hashes": code,
        "registration_sha": "registered-native-model",
        "quality_path": str(quality),
        "quality_file_sha": C.file_sha(quality),
        "jrdb112_adoption": {
            "promotion_path": str(promotion),
            "promotion_file_sha": C.file_sha(promotion),
        },
        "official_calendar_path": str(calendar_path),
        "official_calendar_file_sha": C.file_sha(calendar_path),
        "official_calendar": calendar,
        "source_contract_sha": native.CONTRACT_SHA,
        "source_contract_version": native.VERSION,
    }
    config_path = C.write(
        root / "config/source-exclusive-model180.json", C.seal(config, "activation_sha")
    )
    secret = root / "config/.env.jrdb"
    secret.write_text("SYNTHETIC_CREDENTIAL=never-serialize-this")
    secret.chmod(0)
    return SimpleNamespace(
        root=root,
        path=root / "config/jrdb-morning184.json",
        out=root / "artifacts/jrdb-morning184/prepared",
        config=config_path,
    )


def test_prepare_seals_actual_dependency_pins_without_reading_credentials(preparation):
    e = preparation
    before = e.config.read_bytes()
    result, _ = I.prepare(e.path, out=e.out, clock=lambda: dt.datetime(2026, 11, 16, tzinfo=dt.UTC))
    settings, _, _ = C.load_settings(e.path)
    assert result["status"] == "PREPARED" and result["launchctl_calls"] == 0
    assert e.config.read_bytes() == before and stat.S_IMODE(e.path.stat().st_mode) == 0o600
    assert settings["capture_slots"] == ["07:30", "08:00", "08:30", "08:45"]
    assert settings["capture_deadline"] == "08:55"
    assert len(settings["inference_code_hashes"]) == 48
    assert len(settings["code_hashes"]) == 19
    for name in (
        "scripts/jrdb_morning184/t15_audit.py",
        "scrape/src/horseracing_scrape/jra/parse/changes.py",
    ):
        path = e.root / name
        assert settings["code_hashes"][str(path)] == C.file_sha(path)
    assert "SYNTHETIC_CREDENTIAL" not in e.path.read_text()
    second, _ = I.prepare(e.path, out=e.out, clock=lambda: dt.datetime(2026, 11, 17, tzinfo=dt.UTC))
    assert second == result


def test_prepare_refuses_an_unreviewed_public_anchor(preparation, monkeypatch):
    e = preparation
    monkeypatch.setattr(I, "ANCHOR_SHA", "a" * 64)
    with pytest.raises(C.AutomationNotReady, match="PUBLIC_ANCHOR_CHANGED"):
        I.prepare(e.path, out=e.out)
    assert not e.path.exists()
