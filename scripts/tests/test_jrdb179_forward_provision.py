"""No database connection or real password is used by these permission-contract tests."""

import pytest
from sqlalchemy.engine import make_url

from scripts.jrdb179_forward import provision as P


def test_plan_is_connection_free_and_column_scoped(monkeypatch):
    monkeypatch.setattr(
        P.psycopg, "connect", lambda *a, **k: pytest.fail("no connection for plan")
    )
    plan = P.plan()
    assert plan["status"] == "PLAN_ONLY" and plan["database_connected"] is False
    assert plan["select_columns"] == P.SELECT_COLUMNS
    assert "field" in plan["select_columns"]["decision_quotes"]
    assert "horse_name" in plan["select_columns"]["horses"]
    assert "owner_name" not in plan["select_columns"]["horses"]
    assert plan["existing_role_grants_changed"] is False
    assert plan["application_data_writes"] is False


def test_profile_contains_only_new_role_and_is_not_returned_by_plan():
    body = P.profile_body("synthetic-secret-for-test")
    values = dict(
        line.split("=", 1)
        for line in body.decode().splitlines()
        if line and not line.startswith("#")
    )
    url = make_url(values["DATABASE_URL"])
    assert url.username == P.ROLE and url.password == "synthetic-secret-for-test"
    assert values["HORSERACING_EXPECTED_DATABASE"] == P.DATABASE
    assert "DATABASE_URL" not in str(P.plan())


def test_grants_are_select_only_and_have_no_wildcards():
    class Connection:
        def __init__(self):
            self.statements = []

        def execute(self, sql, args=None):
            self.statements.append(sql.as_string())

    connection = Connection()
    P.grant_role(connection)
    sql = "\n".join(connection.statements)
    assert 'GRANT SELECT ("decision_quote_id"' in sql
    assert (
        "GRANT INSERT" not in sql
        and "GRANT UPDATE" not in sql
        and "GRANT ALL" not in sql
    )
    assert "default_transaction_read_only=on" in sql and "statement_timeout" in sql
    assert "*" not in sql
    assert len(
        [x for x in connection.statements if x.startswith("GRANT SELECT")]
    ) == len(P.SELECT_COLUMNS)


def test_private_profile_permissions_are_enforced(tmp_path, monkeypatch):
    path = tmp_path / "private-profile"
    path.write_bytes(P.profile_body("synthetic-secret-for-test"))
    path.chmod(0o644)
    with pytest.raises(ValueError, match="PRIVATE_PROFILE_NOT_OWNED_0600"):
        P.read_private_url(path)
    path.chmod(0o600)
    assert P.read_private_url(path).username == P.ROLE
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="PRIVATE_PROFILE_NOT_OWNED_0600"):
        P.read_private_url(link)


def test_owner_endpoint_cannot_be_substituted():
    valid = make_url(
        "postgresql+psycopg://example:synthetic@localhost:15432/horseracing"
    )
    P.validate_owner_url(valid)
    for changed in [
        valid.set(host="remote.example"),
        valid.set(port=5432),
        valid.set(database="other"),
    ]:
        with pytest.raises(ValueError, match="OWNER_ENDPOINT_CHANGED"):
            P.validate_owner_url(changed)
