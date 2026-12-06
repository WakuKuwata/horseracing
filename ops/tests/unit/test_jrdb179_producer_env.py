"""The activated producer uses the registered environment without importing ML in ops."""

import json
from types import SimpleNamespace

import pytest

from horseracing_ops import runner

REAL_LAUNCH = runner._training_market_ev


@pytest.mark.parametrize("active", [False, True])
def test_market_update_chooses_dependency_complete_project(monkeypatch, tmp_path, active):
    observed = {}
    training = tmp_path / "training"
    training.mkdir()
    config = tmp_path / "config"
    config.mkdir()
    (config / "jrdb-production179.json").write_text(json.dumps({"enabled": active, "version": "mev-ens15-jrdb179-t2m1-v1"}))
    monkeypatch.setattr(runner, "_TRAINING_DIR", training)
    monkeypatch.setattr(runner, "owner_database_url", lambda: "synthetic-private-test")
    monkeypatch.setenv("VIRTUAL_ENV", "synthetic-inherited-ops-env")

    def launch(command, **kwargs):
        observed.update(command=command, **kwargs)
        return SimpleNamespace(returncode=0, communicate=lambda **_: ("SKIPPED: test", ""))

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    # The autouse fixture guards this name; this unit stubs Popen itself and
    # intentionally exercises the original launcher, without any child process.
    result = REAL_LAUNCH("2026-11-21")
    project = observed["command"][observed["command"].index("--project") + 1]
    assert project == str(runner._LIVE_DIR if active else runner._TRAINING_DIR)
    assert observed["cwd"] == str(runner._TRAINING_DIR)
    assert "VIRTUAL_ENV" not in observed["env"]
    assert observed["start_new_session"] is True and result.returncode == 0
