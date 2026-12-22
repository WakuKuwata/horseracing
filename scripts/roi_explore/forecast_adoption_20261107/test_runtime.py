from types import SimpleNamespace
from pathlib import Path
import sys

import pytest

from . import contract as C


def registration():
    bindings = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if name.startswith("horseracing_") and filename:
            path = Path(filename).resolve()
            if path.is_relative_to(C.ROOT):
                bindings[str(path.relative_to(C.ROOT))] = "fixture"
    return {
        "workspace_root": str(C.ROOT),
        "frozen_source_root": ".",
        "runtime_versions": {"example": "unchanged"},
        "source_and_artifact_sha256": bindings,
    }


def test_modified_workspace_cannot_run_sealed_runtime(monkeypatch):
    reg = registration()
    reg["frozen_source_root"] = "artifacts/forecast-adoption-20261107/runtime"
    with pytest.raises(ValueError, match="frozen_runtime_required"):
        C.assert_runtime(reg)


def test_dependency_version_change_stops_before_inference(monkeypatch):
    reg = registration()
    monkeypatch.setattr(C, "runtime_versions", lambda: {"example": "changed"})
    with pytest.raises(ValueError, match="runtime_versions_changed"):
        C.assert_runtime(reg)


def test_nonfrozen_import_cannot_sneak_through_source_hashes(tmp_path, monkeypatch):
    reg = registration()
    monkeypatch.setattr(C, "runtime_versions", lambda: reg["runtime_versions"])
    monkeypatch.setitem(
        sys.modules,
        "horseracing_foreign_test",
        SimpleNamespace(__file__=str(tmp_path / "outside.py")),
    )
    with pytest.raises(ValueError, match="nonfrozen_package_imported"):
        C.assert_runtime(reg)
