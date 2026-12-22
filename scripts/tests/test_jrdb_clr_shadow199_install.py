import copy
import datetime as dt
from types import SimpleNamespace

import pytest

from scripts.jrdb_clr_shadow199 import install as I


def fixture_configs():
    changed = {str(I.ROOT / p): str(n) for n, p in enumerate(I.SOURCES)}
    runtime = {str(p): "new" for p in I.RUNTIME}
    activation = I.seal(
        {
            "deployment_release": "source-adoption191",
            "code_hashes": {p: "old" for p in list(changed)[:2]},
            "weights": [0.5, 0.5],
        },
        "activation_sha",
    )
    settings = I.seal(
        {
            "code_hashes": {p: "old" for p in list(changed)[2:]},
            "inference_code_hashes": activation["code_hashes"],
            "schedule": [7, 9],
        },
        "settings_sha",
    )
    return activation, settings, changed, runtime


def test_compose_exact_pin_scope_preserves_models_and_schedule():
    args = fixture_configs()
    original = copy.deepcopy(args)
    activation, settings = I.compose(
        *args, {"config_path": "/shadow", "config_file_sha": "sha"}
    )
    assert args == original
    assert activation["weights"] == [0.5, 0.5]
    assert "clr_shadow199" not in activation
    assert settings["schedule"] == [7, 9]
    assert settings["inference_code_hashes"] == activation["code_hashes"]
    assert len(settings["code_hashes"]) == 6
    assert len(I.TARGETS) == 7


@pytest.mark.parametrize("which", ["missing_source", "extra_runtime", "bad_base_seal"])
def test_compose_rejects_unregistered_changes(which):
    activation, settings, changed, runtime = fixture_configs()
    if which == "missing_source":
        changed.pop(next(iter(changed)))
    elif which == "extra_runtime":
        runtime["/unexpected"] = "bad"
    else:
        activation["weights"] = [1, 0]
    with pytest.raises(ValueError):
        I.compose(activation, settings, changed, runtime, {})


def test_next_day_from_verified_calendar_and_coverage():
    activation = {
        "official_calendar": {
            "coverage_from": "2026-11-01",
            "coverage_through": "2026-12-31",
            "venues_by_day": {"2026-11-22": ["05"], "2026-11-21": ["03"]},
        }
    }
    now = dt.datetime(2026, 11, 18, tzinfo=dt.UTC)
    assert I.next_meeting(activation, now) == "2026-11-21"
    with pytest.raises(ValueError, match="AWARE"):
        I.next_meeting(activation, now.replace(tzinfo=None))
    with pytest.raises(ValueError, match="COVERAGE"):
        I.next_meeting(activation, dt.datetime(2027, 1, 1, tzinfo=dt.UTC))


def test_owned_launchctl_exact_scope(monkeypatch):
    commands = []
    monkeypatch.setattr(
        I.subprocess,
        "run",
        lambda args, **kw: commands.append(args) or SimpleNamespace(returncode=0),
    )
    I.owned_launchctl("bootout")
    I.owned_launchctl("bootstrap")
    assert commands == [
        ["/bin/launchctl", "bootout", f"gui/{I.os.getuid()}/{I.LABEL}"],
        ["/bin/launchctl", "bootstrap", f"gui/{I.os.getuid()}", str(I.PLIST)],
    ]


def test_restore_only_known_two_states(tmp_path):
    target, before, after = (tmp_path / p for p in ("target", "before", "after"))
    before.write_bytes(b"before")
    after.write_bytes(b"after")
    target.write_bytes(b"after")
    plan = {
        "targets": {
            str(target): {
                "before": {**I.descriptor(before), "mode": 0o640},
                "after": {**I.descriptor(after), "mode": 0o640},
            }
        }
    }
    I._restore(plan)
    assert target.read_bytes() == b"before" and target.stat().st_mode & 0o777 == 0o640
    target.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="UNKNOWN_BYTES"):
        I._restore(plan)
    assert target.read_bytes() == b"unknown"


def test_validation_failure_restores_without_touching_real_runtime(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(I, "BASE", tmp_path)
    target, before, after, plist = (
        tmp_path / p for p in ("target", "before", "after", "agent.plist")
    )
    for p, raw in (
        (target, b"old"),
        (before, b"old"),
        (after, b"new"),
        (plist, b"plist"),
    ):
        p.write_bytes(raw)
    monkeypatch.setattr(I, "PLIST", plist)
    plan_path = tmp_path / "deployment-plan.json"
    plan_path.write_text("{}")
    plan = {
        "targets": {
            str(target): {
                "before": {**I.descriptor(before), "mode": 0o600},
                "after": {**I.descriptor(after), "mode": 0o600},
            }
        },
        "scheduler_root": str(tmp_path / "scheduler"),
        "old_code_references": {str(target): I.sha(target)},
        "original_plist": {"installed_file_sha": I.sha(plist)},
    }
    monkeypatch.setattr(I, "load_plan", lambda _: plan)
    monkeypatch.setattr(I, "off_meeting", lambda *_: "2026-11-18")
    monkeypatch.setattr(I, "no_live_service_children", lambda: None)
    monkeypatch.setattr(I, "owned_loaded", lambda: False)
    actions = []
    monkeypatch.setattr(I, "owned_launchctl", actions.append)

    def reject(_):
        assert target.read_bytes() == b"new"
        raise ValueError("synthetic validation failure")

    with pytest.raises(ValueError, match="synthetic"):
        I.apply(plan_path, validator=reject)
    assert target.read_bytes() == b"old"
    assert actions == ["bootout", "bootstrap"]
    result = I.read(tmp_path / "apply-result.json", "install_sha")
    assert result["rollback"] == "ORIGINAL_SEVEN_PATHS_RESTORED"
    assert result["automatic_retry"] is False


@pytest.mark.parametrize("running_exit", ["", "last exit code = 0\n"])
def test_waits_for_process_exit_after_fresh_summary(
    tmp_path, monkeypatch, running_exit
):
    monkeypatch.setattr(I, "BASE", tmp_path)
    status = tmp_path / "latest.json"
    I.new_json(
        status,
        I.seal(
            {
                "status": "WAITING_NEXT_MEETING",
                "next_meeting": "2026-11-21",
                "requests_sent_by_tick": 0,
            },
            "status_sha",
        ),
    )
    results = iter(
        [
            SimpleNamespace(returncode=0, stdout="state = running\n" + running_exit),
            SimpleNamespace(
                returncode=0, stdout="state = not running\nlast exit code = 0\n"
            ),
        ]
    )
    calls = []

    def launchctl(*args, **kwargs):
        calls.append(args)
        return next(results)

    monkeypatch.setattr(I.subprocess, "run", launchctl)
    monkeypatch.setattr(I.time, "sleep", lambda _: None)
    result = I.verify_waiting(
        {"scheduler_root": str(tmp_path), "expected_next_meeting": "2026-11-21"},
        not_before=status.stat().st_mtime,
    )
    assert len(calls) == 2 and result["last_exit_code"] == 0
    assert result["fresh_summary_after_bootstrap"] is True
    assert result["owned_agent_state"] == "not running"


def test_waiting_refuses_stale_summary_even_within_previous_one_second(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(I, "BASE", tmp_path)
    status = tmp_path / "latest.json"
    I.new_json(
        status,
        I.seal(
            {
                "status": "WAITING_NEXT_MEETING",
                "next_meeting": "2026-11-21",
                "requests_sent_by_tick": 0,
            },
            "status_sha",
        ),
    )
    times = iter([0, 0, 2])
    monkeypatch.setattr(I.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(I.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        I.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail(
            "stale summary must not reach exit acceptance"
        ),
    )
    with pytest.raises(ValueError, match="NOT_OBSERVED"):
        I.verify_waiting(
            {"scheduler_root": str(tmp_path), "expected_next_meeting": "2026-11-21"},
            not_before=status.stat().st_mtime + 0.5,
            timeout=1,
        )


def test_waiting_refuses_definitive_nonzero_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "BASE", tmp_path)
    status = tmp_path / "latest.json"
    I.new_json(
        status,
        I.seal(
            {
                "status": "WAITING_NEXT_MEETING",
                "next_meeting": "2026-11-21",
                "requests_sent_by_tick": 0,
            },
            "status_sha",
        ),
    )
    monkeypatch.setattr(
        I.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="state = not running\nlast exit code = 1\n"
        ),
    )
    with pytest.raises(ValueError, match="EXIT_NOT_ZERO"):
        I.verify_waiting(
            {"scheduler_root": str(tmp_path), "expected_next_meeting": "2026-11-21"},
            not_before=status.stat().st_mtime,
        )
