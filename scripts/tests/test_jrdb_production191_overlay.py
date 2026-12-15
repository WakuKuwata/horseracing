"""Preinstall validation cannot accidentally reuse cached active modules."""
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_overlay_refuses_late_install_with_any_cached_target(monkeypatch):
    value = runpy.run_path(str(ROOT / "artifacts/source-adoption191/overlay.py"))
    name = next(iter(value["MODULES"]))
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    with pytest.raises(ValueError, match="STAGED_OVERLAY_MUST_PRECEDE_TARGET_IMPORTS"):
        value["install"]()


def test_planned_substitution_is_only_for_declared_runtime_paths():
    value = runpy.run_path(str(ROOT / "artifacts/source-adoption191/overlay.py"))
    research = ROOT / "scripts/jrdb_race_probe190/objective.py"
    assert value["planned_path"](research) == research
    path = ROOT / "training/src/horseracing_training/source_exclusive180/production.py"
    assert value["planned_path"](path) == value["STAGE"] / path.relative_to(ROOT)
