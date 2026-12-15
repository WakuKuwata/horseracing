"""Strict manual routing uses explicit private bindings and no forbidden fallback."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pytest

from scripts.source_exclusive180 import manual as M

DAY = dt.date(2026, 11, 21)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    policy = tmp_path / "policy.json"
    value = {
        "source_contract_version": M.VERSION,
        "allowed_sources": ["jrdb", "jra_official"],
        "netkeiba_enabled": False,
        "jrdb_enabled": True,
        "near_post_source": "jra_official",
        "shared_limiter_enabled": True,
        "jrdb_interval_seconds": 5,
        "jra_official_interval_seconds": 10,
    }
    policy.write_text(json.dumps(value))
    profile = tmp_path / "private.env"
    profile.write_text(
        "DATABASE_URL=postgresql+psycopg://synthetic:never-real@127.0.0.1:15432/source_test\n"
        "HORSERACING_EXPECTED_DATABASE=source_test\nHORSERACING_EXPECTED_ROLE=synthetic\n"
        "HORSERACING_ENDPOINT_CONFIRMED=true\n"
    )
    profile.chmod(0o600)
    return SimpleNamespace(root=tmp_path, policy=policy, value=value, profile=profile)


class FakeBackend:
    def __init__(self, ready=True):
        self.calls = []
        self.ready = ready
        self.requests_sent = 0

    def probe(self, profile, day):
        self.calls.append("probe")
        assert profile.database == "source_test" and day == DAY
        return {
            "exclusive_entry_scope": self.ready,
            "race_ids": ["202605050101"],
            "entry_rows": 2,
            "reasons": [] if self.ready else ["ENTRY_SOURCE_NOT_EXCLUSIVE"],
        }

    def jra_startup(self, profile, policy):
        self.calls.append("startup")
        return {"requests_sent": 0, "jra_interval_seconds": 10}

    def results(self, profile, day, policy, fingerprint, race_ids):
        self.calls.append("results")
        self.requests_sent = 2
        return {
            "exit_code": 0,
            "requests_sent": 2,
            "business_rows_written": 3,
            "job_count": 2,
            "unsupported_date": 0,
        }


def run(s, action, *, backend=None, send=False, write_profile=None, suffix="one"):
    return M.run_manual(
        action,
        DAY,
        policy_path=s.policy,
        database_profile=s.profile,
        output=s.root / "artifacts" / suffix,
        send=send,
        backend=backend,
        write_profile=write_profile,
        model_config=s.root / "model-not-installed.json",
    )


@pytest.mark.parametrize("action", ["preflight", "list", "morning", "results"])
def test_default_dry_plan_does_not_even_read_private_profile(
    setup, action, monkeypatch
):
    setup.profile.unlink()
    monkeypatch.setattr(
        M, "read_profile", lambda _: pytest.fail("private profile read")
    )
    backend = FakeBackend()
    result = run(setup, action, backend=backend)
    assert result["status"] == "DRY_RUN" and backend.calls == []
    assert result["requests_sent"] == result["business_rows_written"] == 0
    assert not result["database_connected"] and not result["owner_fallback"]


@pytest.mark.parametrize(
    "action,profile,reason",
    [
        ("entries", None, "EXPLICIT_WRITE_PROFILE_REQUIRED"),
        ("entries", "current", "EXPLICIT_APPROVED_ENTRY_MANIFEST_REQUIRED"),
        ("entries", "jrdb_canonical", "EXPLICIT_APPROVED_ENTRY_MANIFEST_REQUIRED"),
        ("quote", None, "NATIVE_MODEL_ACTIVATION_NOT_INSTALLED"),
    ],
)
def test_unconnected_native_operation_is_not_falsely_ready(
    setup, action, profile, reason
):
    backend = FakeBackend()
    result = run(setup, action, backend=backend, send=True, write_profile=profile)
    assert result["status"] == "NOT_READY" and result["reasons"] == [reason]
    assert backend.calls == [] and result["requests_sent"] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("netkeiba_enabled", True),
        ("jrdb_enabled", False),
        ("near_post_source", "netkeiba"),
        ("allowed_sources", ["jrdb", "jra_official", "netkeiba"]),
        ("source_contract_version", "old"),
        ("shared_limiter_enabled", False),
        ("jrdb_interval_seconds", 1),
        ("jra_official_interval_seconds", 1),
    ],
)
def test_invalid_policy_blocks_every_io(setup, key, value):
    setup.value[key] = value
    setup.policy.write_text(json.dumps(setup.value))
    backend = FakeBackend()
    result = run(setup, "results", send=True, backend=backend)
    assert result["status"] == "NOT_READY" and backend.calls == []
    assert result["requests_sent"] == result["business_rows_written"] == 0


def test_missing_policy_does_not_reenable_legacy_default(setup):
    setup.policy.unlink()
    result = run(setup, "list", send=True, backend=FakeBackend())
    assert result["reasons"] == ["EXCLUSIVE_POLICY_UNREADABLE"]


def test_readonly_list_and_morning_preflight_only(setup):
    backend = FakeBackend()
    result = run(setup, "list", send=True, backend=backend)
    assert result["status"] == "READ_ONLY_LISTED" and backend.calls == ["probe"]
    assert result["requests_sent"] == result["business_rows_written"] == 0
    morning = run(setup, "morning", send=True, backend=backend, suffix="morning")
    assert morning["status"] == "NOT_READY"
    assert morning["reasons"] == ["NATIVE_MORNING_USE_DEDICATED_CLI"]
    assert backend.calls == ["probe", "probe", "startup"]


def test_legacy_or_missing_entry_scope_stops_before_http(setup):
    backend = FakeBackend(False)
    result = run(setup, "results", send=True, backend=backend)
    assert result["status"] == "NOT_READY" and backend.calls == []
    assert result["requests_sent"] == 0


def test_results_explicit_send_has_only_official_backend_and_metadata(setup):
    backend = FakeBackend()
    result = run(setup, "results", send=True, backend=backend)
    assert result["status"] == "NOT_READY"
    assert result["reasons"] == ["NATIVE_MODEL_ACTIVATION_NOT_INSTALLED"]
    assert backend.calls == [] and result["requests_sent"] == 0
    assert result["business_rows_written"] == 0 and result["netkeiba_requests"] == 0
    saved = (setup.root / "artifacts/one/result.json").read_text()
    assert "never-real" not in saved and "postgresql" not in saved
    assert not result["full_training_and_prediction_migration_proven"]


@pytest.mark.parametrize("change", ["mode", "missing", "database", "symlink"])
def test_connection_never_uses_inherited_owner_url(setup, monkeypatch, change):
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+psycopg://inherited:secret@127.0.0.1:15432/owner"
    )
    if change == "mode":
        setup.profile.chmod(0o644)
    elif change == "missing":
        setup.profile.unlink()
    elif change == "database":
        setup.profile.write_text(
            setup.profile.read_text().replace(
                "EXPECTED_DATABASE=source_test", "EXPECTED_DATABASE=wrong"
            )
        )
    else:
        actual = setup.profile.with_suffix(".actual")
        setup.profile.rename(actual)
        setup.profile.symlink_to(actual)
    backend = FakeBackend()
    result = run(setup, "list", send=True, backend=backend)
    assert result["status"] == "NOT_READY" and not result["database_connected"]
    assert backend.calls == [] and not result["owner_fallback"]


def test_forbidden_host_never_reaches_shared_slot(setup):
    calls = []
    p = M.OfficialPolicy(
        SimpleNamespace(pre_request=calls.append),
        setup.policy,
        M.strict_policy(setup.policy)[1],
    )
    for url in (
        "https://race.netkeiba.com/x",
        "https://jrdb.com/x",
        "https://www.jra.go.jp.evil/x",
        "http://www.jra.go.jp/x",
    ):
        with pytest.raises(M.NotReady, match="NON_OFFICIAL_HTTP_REFUSED"):
            p.pre_request(url)
    assert calls == []
    p.pre_request("https://www.jra.go.jp/JRADB/accessS.html")
    assert len(calls) == 1


def test_policy_change_while_waiting_blocks_send(setup):
    def wait(_url):
        setup.value["netkeiba_enabled"] = True
        setup.policy.write_text(json.dumps(setup.value))

    p = M.OfficialPolicy(
        SimpleNamespace(pre_request=wait),
        setup.policy,
        M.strict_policy(setup.policy)[1],
    )
    with pytest.raises(M.NotReady, match="NETKEIBA_MUST_BE_DISABLED"):
        p.pre_request("https://www.jra.go.jp/JRADB/accessS.html")


def test_old_id_mapping_table_is_structurally_unreadable():
    with pytest.raises(M.NotReady, match="LEGACY_ID_MAPPING_READ_FORBIDDEN"):
        M.refuse_mapping_read(
            None, None, 'SELECT id_mappings.source FROM "id_mappings"', (), None, False
        )
    M.refuse_mapping_read(None, None, "SELECT race_id FROM races", (), None, False)


def test_failure_after_send_does_not_claim_zero_requests_or_zero_writes(setup):
    class Failed(FakeBackend):
        def results(self, *args):
            self.requests_sent = 2
            raise RuntimeError("a private driver error must not be printed")

    result = run(setup, "results", send=True, backend=Failed())
    assert result["status"] == "NOT_READY" and result["reasons"] == [
        "NATIVE_MODEL_ACTIVATION_NOT_INSTALLED"
    ]
    assert result["requests_sent"] == result["business_rows_written"] == 0
    assert result["business_write_state"] == "NOT_STARTED"


def test_read_only_probe_rejects_borrowed_vocab_and_sources(setup, monkeypatch):
    import sqlalchemy

    rows = [
        dict(
            race_id="202605050101",
            horse_id="2021100001",
            horse_number=1,
            running_style="先行",
            data_source="jrdb",
            sire_line="1234",
            damsire_line=None,
            entry_source="netkeiba",
            race_source="jrdb",
        )
    ]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, statement, *a):
            if "current_database" in str(statement):
                return SimpleNamespace(one=lambda: ("source_test", "synthetic"))
            return SimpleNamespace(mappings=lambda: rows)

        def rollback(self):
            pass

    monkeypatch.setattr(
        sqlalchemy,
        "create_engine",
        lambda _: SimpleNamespace(connect=Connection, dispose=lambda: None),
    )
    report = M.Backend().probe(M.read_profile(setup.profile), DAY)
    assert not report["exclusive_entry_scope"]
    assert report["reasons"] == [
        "ENTRY_SOURCE_NOT_EXCLUSIVE",
        "LEGACY_STYLE_VOCABULARY_PRESENT",
    ]


def test_real_results_never_delegates_to_alias_based_legacy_writer(setup, monkeypatch):
    from horseracing_scrape.jra import cli

    monkeypatch.setattr(
        cli, "run_command", lambda *a, **k: pytest.fail("legacy writer called")
    )
    with pytest.raises(M.NotReady, match="NATIVE_SETTLEMENT_WRITER_NOT_REGISTERED"):
        M.Backend().results(
            M.read_profile(setup.profile),
            DAY,
            setup.policy,
            M.strict_policy(setup.policy)[1],
            ["202605050101"],
        )


def test_output_cannot_escape_with_parent_traversal(setup):
    with pytest.raises(M.NotReady, match="OUTPUT_OUTSIDE_CANONICAL_ARTIFACTS"):
        M.publish(setup.root / "artifacts" / ".." / "outside", "result.json", {})
    assert not (setup.root / "outside").exists()


@pytest.mark.parametrize(("interval", "accepted"), [(5, True), (4.99, False)])
def test_official_interval_floor_is_five_seconds(setup, interval, accepted):
    setup.value["jra_official_interval_seconds"] = interval
    setup.policy.write_text(json.dumps(setup.value))
    if accepted:
        assert M.strict_policy(setup.policy)[0]["jra_official_interval_seconds"] == interval
    else:
        with pytest.raises(ValueError):
            M.strict_policy(setup.policy)
