import json
from pathlib import Path

import pytest

from scripts.source_operations_172 import load_policy


def test_launcher_accepts_staged_source_only_policy():
    root = Path(__file__).resolve().parents[2]
    assert (
        load_policy(root / "config/source-exclusive180.json")["netkeiba_enabled"]
        is False
    )


@pytest.mark.parametrize(
    "key",
    [
        "netkeiba_enabled",
        "allowed_sources",
        "source_contract_version",
        "near_post_source",
    ],
)
def test_partial_source_mode_never_silently_uses_legacy(tmp_path, key):
    root = Path(__file__).resolve().parents[2]
    value = json.loads((root / "config/source-exclusive180.json").read_bytes())
    value.pop(key)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_policy(path)
