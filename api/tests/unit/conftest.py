"""Keep unit tests independent of the machine's production activation files."""

import json

import pytest
from horseracing_eval import jrdb_adoption179


@pytest.fixture(autouse=True)
def isolated_jrdb_activation(tmp_path, monkeypatch):
    # Feature fixtures may explicitly replace this with their own signed activation.
    # Existing tests must never read or depend on the live adoption decision.
    monkeypatch.setattr(
        jrdb_adoption179, "DEFAULT_ACTIVATION", tmp_path / "missing-jrdb-activation.json"
    )
    policy = tmp_path / "source-policy.json"
    policy.write_text(json.dumps({
        "schema_version": "172-v1", "collection_paused": False,
        "shared_limiter_enabled": True, "netkeiba_enabled": True,
    }))
    monkeypatch.setenv("HORSERACING_SOURCE_POLICY_PATH", str(policy))
    monkeypatch.setenv("HORSERACING_SOURCE180_MODEL_CONFIG", str(tmp_path / "missing180.json"))
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
