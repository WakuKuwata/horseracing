"""Execute staged191 morning controls without installing or sending requests."""

import datetime as dt
import importlib.util
from pathlib import Path
import sys
import types

import pytest

from scripts.jrdb_production191 import relative
from scripts.tests import test_jrdb_morning184_pipeline as invented

STAGE = Path(__file__).resolve().parents[2] / "artifacts/source-adoption191/staging/scripts/jrdb_morning184"


@pytest.fixture
def staged(monkeypatch):
    package = types.ModuleType("_staged191_morning")
    package.__path__ = [str(STAGE)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    loaded = {}
    for name in ("common", "pipeline", "scheduler"):
        module_name = package.__name__ + "." + name
        spec = importlib.util.spec_from_file_location(module_name, STAGE / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


class Backend(invented.FakeBackend):
    def past(self, *args):
        self.calls.append("past")
        return {"status": "READY_B50_INPUTS", "reasons": [], "requests_sent": 0}

    def relative(self, *args):
        if self.failures.get("relative"):
            self.calls.append("relative")
            raise relative.RelativeNotReady("RELATIVE_WHOLE_DECLARED_CYB_REQUIRED")
        return {"status": "READY_CLR_INPUTS", "reasons": [], "requests_sent": 0,
                **self._stage("relative")}

    def verify(self, *args):
        self.calls.append("verify")
        ready = "relative" in self.done
        return {"status": "READY_CLR" if ready else "READY_B50", "head": "winCLR" if ready else "winB50",
                "actual_prediction": False}


def test_staged_pipeline_seals_relative_after_past_before_verification(staged, tmp_path, monkeypatch):
    pipeline = staged["pipeline"]
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    settings = {"artifact_root": str(tmp_path / "runs"), "request_cutoff": "08:55", "max_morning_attempts": 4,
                "b50_enabled": True, "clr_enabled": True}
    backend = Backend()
    result = pipeline.run_morning(settings, invented.DAY, clock=invented.Clock(), backend=backend)
    assert result["status"] == "READY_CLR"
    assert backend.calls[-3:] == ["past", "relative", "verify"]
    assert result["requests_sent_this_attempt"] == 5
    assert result["actual_prediction"] is False


def test_staged_partial_relative_input_retains_ready_b50(staged, tmp_path, monkeypatch):
    pipeline = staged["pipeline"]
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    settings = {"artifact_root": str(tmp_path / "runs"), "b50_enabled": True, "clr_enabled": True}
    backend = Backend(failures={"relative": True})
    result = pipeline.run_morning(settings, invented.DAY, clock=invented.Clock(), backend=backend)
    assert result["status"] == "READY_B50"
    assert "RELATIVE_WHOLE_DECLARED_CYB_REQUIRED" in result["reasons"]
    assert result["actual_prediction"] is False


def test_staged_after09_only_verifies_never_creates_new_relative(staged, tmp_path):
    pipeline = staged["pipeline"]
    settings = {"artifact_root": str(tmp_path / "runs"), "b50_enabled": True, "clr_enabled": True}
    backend = Backend()
    def clock():
        return dt.datetime(2026, 11, 21, 10, 0, tzinfo=pipeline.JST)
    result = pipeline.run_morning(settings, invented.DAY, clock=clock, backend=backend)
    assert backend.calls == ["preflight", "verify"]
    assert result["requests_sent_this_attempt"] == 0


def test_staged_summary_distinguishes_actual_clr_prediction_from_readiness(staged):
    scheduler = staged["scheduler"]
    state = {"morning_status": "READY_CLR", "events": {}}
    assert scheduler._daily_summary(state)["actual_liveCLR_prediction_observed"] is False
    state["events"]["prediction"] = {"verified_committed": True, "observed_head": "winCLR", "race_id": "r1"}
    summary = scheduler._daily_summary(state)
    assert summary["actual_liveCLR_prediction_observed"] is True
    assert summary["committed_prediction_races_by_head"]["winCLR"] == ["r1"]


def test_staged_common_requires_clr_specific_settings_and_keeps_b50_binding(staged, tmp_path, monkeypatch):
    from scripts.tests import test_jrdb_morning184_common as old
    path, value, config, program = old.settings.__wrapped__(tmp_path, monkeypatch)
    common = staged["common"]
    monkeypatch.setattr(common, "ROOT", tmp_path)
    clr = tmp_path / "artifacts/clr.json"
    b50 = tmp_path / "artifacts/b50.json"
    common.write(clr, {"status": "PROMOTED191"})
    common.write(b50, {"status": "PROMOTED187"})
    config.update(deployment_release="source-adoption191", relative_schema_sha=relative.SCHEMA_SHA,
                  jrdb_clr_adoption={"promotion_path": str(clr), "promotion_file_sha": common.file_sha(clr)},
                  jrdb_b50_adoption={"promotion_path": str(b50), "promotion_file_sha": common.file_sha(b50)},
                  past_base_bundle={"file_sha": "b" * 64})
    value.update(authorization=common.CLR_AUTHORIZATION, clr_enabled=True, b50_enabled=True,
                 clr_promotion_file_sha=common.file_sha(clr), b50_promotion_file_sha=common.file_sha(b50),
                 relative_schema_sha=relative.SCHEMA_SHA, past_base_bundle_file_sha="b" * 64,
                 code_hashes={str(p): common.file_sha(p) for p in STAGE.glob("*.py")})
    common.write(value["model_config_path"], common.seal(config, "activation_sha"))
    common.write(path, common.seal(value, "settings_sha"))
    actual, _, _ = common.load_settings(path)
    assert actual["authorization"] == common.CLR_AUTHORIZATION
    value["clr_promotion_file_sha"] = "0" * 64
    common.write(path, common.seal(value, "settings_sha"))
    with pytest.raises(common.AutomationNotReady, match="CLR_BINDING"):
        common.load_settings(path)
