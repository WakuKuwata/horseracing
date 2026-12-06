"""Legacy CLI boundaries are pure policy checks and preserve raw/historical helpers."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from horseracing_db import source_guard180 as G


def native_policy():
    return {
        "source_contract_version": G.VERSION,
        "allowed_sources": ["jrdb", "jra_official"],
        "netkeiba_enabled": False,
        "jrdb_enabled": True,
        "near_post_source": "jra_official",
        "shared_limiter_enabled": True,
        "jrdb_interval_seconds": 5,
        "jra_official_interval_seconds": 10,
    }


@pytest.fixture
def env(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(native_policy()))
    return {G.POLICY_ENV: str(path)}


@pytest.mark.parametrize(
    "layer,command",
    [
        ("scrape", "scrape-entries"),
        ("scrape", "complete-profiles"),
        ("scrape", "list-races"),
        ("jrdb", "jrdb-entries"),
        ("jrdb", "jrdb-persons"),
        ("jrdb", "jrdb-rebuild"),
        ("jrdb", "jrdb-vocab-repair"),
        ("jra", "jra-entries"),
        ("jra", "jra-results"),
        ("training", "market-ev"),
        ("training", "train-evaluate"),
        ("training179", "run"),
        ("live", "near-post-capture"),
        ("live", "source-trial"),
        ("serving", "predict"),
        ("betting", "recommend"),
        ("features", "materialize"),
    ],
)
def test_legacy_projections_refuse_with_fixed_native_guidance(env, capsys, layer, command):
    assert G.cli_gate(layer, SimpleNamespace(command=command), argv=[], env=env) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "REFUSED"
    assert result["reason"] == "LEGACY_ROUTE_NOT_SOURCE_EXCLUSIVE"
    assert "source_exclusive_ops.sh" in result["replacement"]
    assert result["http_requests"] == result["database_writes"] == result["new_fits"] == 0


@pytest.mark.parametrize(
    "layer,command",
    [
        ("scrape", "exotic-quote-coverage"),
        ("jrdb", "jrdb-fetch"),
        ("jrdb", "jrdb-audit"),
        ("jrdb", "jrdb-parity"),
        ("jrdb", "jrdb-show-held"),
        ("jra", "jra-fetch"),
        ("jra", "jra-audit"),
        ("training", "verify-manifest"),
        ("training", "coverage-audit"),
        ("training", "accuracy-readout"),
        ("live", "list-pending"),
        ("live", "source-probe"),
        ("training179", "decode"),
        ("training179", "inventory"),
        ("training179", "verify"),
        ("betting", "backtest"),
        ("features", "build-features"),
    ],
)
def test_raw_fetch_and_historical_readonly_commands_are_unchanged(env, capsys, layer, command):
    assert G.cli_gate(layer, SimpleNamespace(command=command), argv=[], env=env) is None
    assert capsys.readouterr().out == ""


def test_readonly_variants_are_explicit_not_blanket_fit_bypasses(env):
    assert (
        G.cli_gate(
            "training",
            SimpleNamespace(command="attention-checkpoints", dry_run=True),
            argv=[],
            env=env,
        )
        is None
    )
    assert (
        G.cli_gate(
            "training",
            SimpleNamespace(command="dispersion-pcal", inspect_manifest="/saved/manifest"),
            argv=[],
            env=env,
        )
        is None
    )
    assert (
        G.cli_gate(
            "training",
            SimpleNamespace(command="chaos-bands", chaos_bands_command="coverage"),
            argv=[],
            env=env,
        )
        is None
    )
    assert (
        G.cli_gate(
            "features",
            SimpleNamespace(command="build-features", out="/new/features.parquet"),
            argv=[],
            env=env,
        )
        == 2
    )
    assert (
        G.cli_gate(
            "training",
            SimpleNamespace(command="chaos-bands", chaos_bands_command="fit"),
            argv=[],
            env=env,
        )
        == 2
    )


@pytest.mark.parametrize(
    "change",
    [
        {"source_contract_version": None},
        {"allowed_sources": ["jrdb", "netkeiba"]},
        {"netkeiba_enabled": True},
        {"shared_limiter_enabled": False},
        {"jrdb_interval_seconds": True},
        {"jra_official_interval_seconds": 4.99},
    ],
)
def test_malformed_positive_contract_never_falls_through_to_legacy(env, change):
    value = native_policy()
    value.update(change)
    Path(env[G.POLICY_ENV]).write_text(json.dumps(value))
    assert G.cli_gate("training", SimpleNamespace(command="train-evaluate"), argv=[], env=env) == 2


def test_legacy_mode_is_unchanged_and_env_cannot_mislabel_it_native(env):
    Path(env[G.POLICY_ENV]).write_text(json.dumps({"netkeiba_enabled": True}))
    assert (
        G.cli_gate("training", SimpleNamespace(command="train-evaluate"), argv=[], env=env) is None
    )
    env["HORSERACING_SOURCE_CONTRACT"] = G.VERSION
    assert G.cli_gate("training", SimpleNamespace(command="train-evaluate"), argv=[], env=env) == 2


def test_native_policy_cannot_be_overridden_by_legacy_per_command_file(env, tmp_path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text("{}")
    assert (
        G.cli_gate(
            "jra", SimpleNamespace(command="jra-fetch", policy=str(legacy)), argv=[], env=env
        )
        == 2
    )


def test_help_is_side_effect_free_and_private_bad_policy_text_is_not_echoed(tmp_path, capsys):
    path = tmp_path / "policy.json"
    path.write_text("postgresql://do-not-print-secret")
    env = {G.POLICY_ENV: str(path)}
    assert G.cli_gate("live", argv=["--help"], env=env) is None
    assert G.cli_gate("live", argv=["near-post-capture", "--date", "2026-11-21"], env=env) == 2
    assert "do-not-print-secret" not in capsys.readouterr().out


def test_guard_has_only_standard_library_imports():
    tree = ast.parse(Path(G.__file__).read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert names <= {"__future__", "json", "math", "os", "pathlib", "sys"}
