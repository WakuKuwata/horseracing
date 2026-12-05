"""pytest plugin: until phase2.patch is applied, test the patched navigate.py / official.py.

    PYTHONPATH=.:specs/206-native-refresh-throughput live/.venv/bin/python -m pytest \\
        -p phase2_pytest_plugin scripts/tests/test_native_refresh206_phase2_odds.py

Copies the two files to a temporary folder, applies the patch there and loads them in place of the
tree's modules. The tree is never written. Once the patch is applied the plugin does nothing."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("phase2.patch")
MODULES = {
    "horseracing_scrape.jra.navigate": "scrape/src/horseracing_scrape/jra/navigate.py",
    "scripts.source_exclusive180.official": "scripts/source_exclusive180/official.py",
}


def _load():
    work = Path(tempfile.mkdtemp(prefix="phase2-"))
    for relative in MODULES.values():
        (work / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, work / relative)
    applied = subprocess.run(["git", "apply", str(PATCH)], cwd=work, capture_output=True)
    if applied.returncode != 0:
        return  # already applied in the tree (or the tree moved on): test the tree as it is
    for name, relative in MODULES.items():
        spec = importlib.util.spec_from_file_location(name, work / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        package, _, attribute = name.rpartition(".")
        setattr(importlib.import_module(package), attribute, module)


_load()
