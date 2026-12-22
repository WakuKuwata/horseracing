"""Real CLI dispatch under the native policy refuses before any legacy effect."""

import importlib
import json
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture(autouse=True)
def native_policy(tmp_path, monkeypatch):
    path = tmp_path / "native-policy.json"
    path.write_text(
        json.dumps(
            {
                "source_contract_version": "jrdb-jra-native180-v1",
                "allowed_sources": ["jrdb", "jra_official"],
                "netkeiba_enabled": False,
                "jrdb_enabled": True,
                "near_post_source": "jra_official",
                "shared_limiter_enabled": True,
                "jrdb_interval_seconds": 5,
                "jra_official_interval_seconds": 10,
            }
        )
    )
    monkeypatch.setenv("HORSERACING_SOURCE_POLICY_PATH", str(path))
    monkeypatch.delenv("HORSERACING_SOURCE_CONTRACT", raising=False)
    return path


@pytest.mark.parametrize(
    "module,method,command,spy",
    [
        ("horseracing_scrape.cli", "_dispatch", "scrape-entries", "_fetcher_for"),
        ("horseracing_scrape.jrdb.cli", "run_jrdb", "jrdb-persons", "run_persons"),
        ("horseracing_scrape.jra.cli", "run_jra", "jra-results", "validate_startup"),
    ],
)
def test_scrape_dispatch_refuses_before_fetch_mapping_or_upsert(
    monkeypatch, module, method, command, spy
):
    target = importlib.import_module(module)
    forbidden = Mock(side_effect=AssertionError("legacy effect invoked"))
    monkeypatch.setattr(target, spy, forbidden)
    assert getattr(target, method)(SimpleNamespace(command=command)) == 2
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "module,arguments",
    [
        ("horseracing_training.cli", ["train-evaluate"]),
        (
            "horseracing_training.cli",
            [
                "market-ev",
                "--date",
                "2026-11-21",
                "--model-dir",
                "/synthetic/private-model",
            ],
        ),
        ("horseracing_serving.cli", ["predict", "--race-id", "202605050701"]),
        ("horseracing_betting.cli", ["recommend", "--race-id", "202605050701"]),
        ("horseracing_features.cli", ["materialize"]),
    ],
)
def test_model_cli_refuses_before_database_or_fit(monkeypatch, module, arguments):
    target = importlib.import_module(module)
    database = Mock(side_effect=AssertionError("database created"))
    monkeypatch.setattr(target, "create_db_engine", database)
    assert target.main(arguments) == 2
    database.assert_not_called()


def test_standard_live_package_entry_does_not_call_the_pinned_legacy_main(monkeypatch):
    from horseracing_live import cli

    forbidden = Mock(side_effect=AssertionError("legacy main called"))
    monkeypatch.setattr(cli, "main", forbidden)
    monkeypatch.setattr(
        "sys.argv", ["horseracing_live", "near-post-capture", "--date", "2026-11-21"]
    )
    with pytest.raises(SystemExit) as outcome:
        runpy.run_module("horseracing_live", run_name="__main__")
    assert outcome.value.code == 2
    forbidden.assert_not_called()


def test_raw_official_fetch_dispatch_remains_available(monkeypatch):
    from horseracing_scrape import cli
    from horseracing_scrape.jra import cli as jra

    raw = Mock(return_value=17)
    monkeypatch.setattr(jra, "run_jra", raw)
    args = SimpleNamespace(command="jra-fetch")
    assert cli._dispatch(args) == 17
    raw.assert_called_once_with(args)


def test_legacy_mode_keeps_the_original_training_dispatch(native_policy, monkeypatch):
    from horseracing_training import cli

    native_policy.write_text(json.dumps({"netkeiba_enabled": True}))
    old = Mock(return_value=19)
    monkeypatch.setattr(cli, "_market_ev", old)
    assert (
        cli.main(
            ["market-ev", "--date", "2026-11-21", "--model-dir", "/synthetic/model"]
        )
        == 19
    )
    old.assert_called_once()
