"""Create-only, column-scoped research observer. No business row or old-role writes."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

from dotenv import dotenv_values
import psycopg
from psycopg import sql
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url

from scripts.roi_explore.db_runtime_166.database import LOCAL_URL, database_only
from scripts.roi_explore.provision_observer_170 import apply as prior
from scripts.roi_explore.provision_observer_170.private_profile import (
    publish_profile,
    stage_profile,
)

from .common import PREPARATION, ROOT, publish, require

ROLE = "hr_jrdb179_observer"
DATABASE = "horseracing"
ENDPOINT = {"host": "127.0.0.1", "port": 15432, "database": DATABASE}
PROFILE = ROOT / "config/.env.jrdb179-shadow"
EXPECTED = {
    "database_name": DATABASE,
    "database_oid": "5987755",
    "system_identifier": "7624360747090018342",
    "server_address": "172.18.0.2/32",
    "server_port": 5432,
    "standby": False,
}
SELECT_COLUMNS = {
    "decision_quotes": [
        "decision_quote_id",
        "race_id",
        "captured_at",
        "official_at",
        "post_time",
        "ensemble_version",
        "features_sha256",
        "ensemble_manifest_sha256",
        "field",
        "pred",
        "source",
        "quote_digest",
        "field_digest",
    ],
    "races": ["race_id", "race_date", "post_time"],
    "race_horses": ["race_id", "horse_id", "horse_number", "entry_status"],
    "horses": ["horse_id", "horse_name", "birth_year"],
    "id_mappings": [
        "entity_type",
        "source",
        "source_id",
        "canonical_id",
        "mapping_status",
    ],
    "race_results": ["race_id", "horse_id", "finish_order", "result_status"],
    "official_win_payouts": [
        "race_id",
        "horse_number",
        "payout_yen",
        "source",
        "observed_at",
        "html_sha256",
    ],
}
ROLE_FLAGS = [
    "rolcanlogin",
    "rolsuper",
    "rolcreatedb",
    "rolcreaterole",
    "rolinherit",
    "rolreplication",
    "rolbypassrls",
]


def plan():
    return {
        "status": "PLAN_ONLY",
        "kind": "jrdb179_column_scoped_observer_v1",
        "role": ROLE,
        "endpoint": ENDPOINT,
        "expected_cluster": EXPECTED,
        "profile_path": str(PROFILE),
        "select_columns": SELECT_COLUMNS,
        "profile_mode": "0600",
        "create_only": True,
        "default_transaction_read_only": True,
        "statement_timeout_ms": 10000,
        "existing_role_grants_changed": False,
        "application_data_writes": False,
        "database_connected": False,
        "ordinary_owner_fallback": False,
    }


def profile_body(password):
    url = URL.create(
        "postgresql+psycopg",
        username=ROLE,
        password=password,
        host=ENDPOINT["host"],
        port=ENDPOINT["port"],
        database=DATABASE,
    )
    return (
        "# Private JRDB179 research observer; never print or shell-source.\n"
        f"HORSERACING_EXPECTED_DATABASE={DATABASE}\nHORSERACING_EXPECTED_ROLE={ROLE}\n"
        "HORSERACING_ENDPOINT_CONFIRMED=true\n"
        f"DATABASE_URL={url.render_as_string(hide_password=False)}\n"
    ).encode()


def validate_owner_url(url):
    require(
        url.drivername == "postgresql+psycopg"
        and url.host in ("localhost", "127.0.0.1")
        and url.port == ENDPOINT["port"]
        and url.database == DATABASE
        and url.username
        and url.password
        and not url.query,
        "OWNER_ENDPOINT_CHANGED",
    )


def read_private_url(path=PROFILE):
    path = Path(path)
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_nlink == 1
        and info.st_uid == os.geteuid(),
        "PRIVATE_PROFILE_NOT_OWNED_0600",
    )
    require(
        not any(p.is_symlink() for p in path.parents), "PRIVATE_PROFILE_PARENT_UNSAFE"
    )
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r") as stream:
        opened = os.fstat(stream.fileno())
        require(
            (opened.st_dev, opened.st_ino) == (info.st_dev, info.st_ino),
            "PRIVATE_PROFILE_CHANGED",
        )
        values = dotenv_values(stream=stream)
    try:
        url = make_url(values.get("DATABASE_URL", ""))
    except Exception:
        raise ValueError("PRIVATE_PROFILE_URL_INVALID") from None
    require(
        values.get("HORSERACING_EXPECTED_DATABASE") == DATABASE
        and values.get("HORSERACING_EXPECTED_ROLE") == ROLE
        and values.get("HORSERACING_ENDPOINT_CONFIRMED") == "true",
        "PRIVATE_PROFILE_IDENTITY_CHANGED",
    )
    validate_owner_url(url)
    require(url.username == ROLE, "OBSERVER_ROLE_REQUIRED_NO_OWNER_FALLBACK")
    return url


def observer_engine(profile=PROFILE):
    url = read_private_url(profile)
    return create_engine(
        url,
        connect_args={
            "connect_timeout": 5,
            "options": "-c default_transaction_read_only=on -c statement_timeout=10000 -c lock_timeout=1000",
        },
        isolation_level="REPEATABLE READ",
    )


def grant_role(connection):
    role = sql.Identifier(ROLE)
    connection.execute(
        sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
            sql.Identifier(DATABASE), role
        )
    )
    connection.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
    for table, columns in SELECT_COLUMNS.items():
        connection.execute(
            sql.SQL("GRANT SELECT ({}) ON TABLE {} TO {}").format(
                sql.SQL(", ").join(map(sql.Identifier, columns)),
                sql.Identifier("public", table),
                role,
            )
        )
    connection.execute(
        sql.SQL("ALTER ROLE {} SET default_transaction_read_only=on").format(role)
    )
    connection.execute(
        sql.SQL("ALTER ROLE {} SET statement_timeout='10s'").format(role)
    )
    connection.execute(sql.SQL("ALTER ROLE {} SET lock_timeout='1s'").format(role))


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, default=str, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def existing_state(connection):
    roles = connection.execute(
        "SELECT rolname,"
        + ",".join(ROLE_FLAGS)
        + ",rolconfig FROM pg_roles WHERE rolname<>%s ORDER BY rolname",
        (ROLE,),
    ).fetchall()
    acl = connection.execute(
        """
SELECT 'relation',c.oid::text,x.grantor::text,x.grantee::text,x.privilege_type,x.is_grantable
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
CROSS JOIN LATERAL aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) x
LEFT JOIN pg_roles g ON g.oid=x.grantee
WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') AND coalesce(g.rolname,'PUBLIC')<>%s
UNION ALL
SELECT 'column',c.oid::text||':'||a.attnum::text,x.grantor::text,x.grantee::text,x.privilege_type,x.is_grantable
FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace
CROSS JOIN LATERAL aclexplode(a.attacl) x LEFT JOIN pg_roles g ON g.oid=x.grantee
WHERE n.nspname='public' AND a.attnum>0 AND NOT a.attisdropped AND coalesce(g.rolname,'PUBLIC')<>%s
UNION ALL
SELECT 'schema',n.oid::text,x.grantor::text,x.grantee::text,x.privilege_type,x.is_grantable
FROM pg_namespace n CROSS JOIN LATERAL aclexplode(coalesce(n.nspacl,acldefault('n',n.nspowner))) x
LEFT JOIN pg_roles g ON g.oid=x.grantee WHERE n.nspname='public' AND coalesce(g.rolname,'PUBLIC')<>%s
UNION ALL
SELECT 'database',d.oid::text,x.grantor::text,x.grantee::text,x.privilege_type,x.is_grantable
FROM pg_database d CROSS JOIN LATERAL aclexplode(coalesce(d.datacl,acldefault('d',d.datdba))) x
LEFT JOIN pg_roles g ON g.oid=x.grantee WHERE d.datname=current_database() AND coalesce(g.rolname,'PUBLIC')<>%s
ORDER BY 1,2,3,4,5,6""",
        (ROLE,) * 4,
    ).fetchall()
    active = connection.execute(
        "SELECT model_version FROM public.model_versions WHERE adoption_status='active' ORDER BY model_version"
    ).fetchall()
    return {
        "existing_roles_sha": _digest(roles),
        "existing_acl_sha": _digest(acl),
        "active_models_sha": _digest(active),
    }


def verify_permissions(connection):
    flags = connection.execute(
        "SELECT " + ",".join(ROLE_FLAGS) + ",rolconfig FROM pg_roles WHERE rolname=%s",
        (ROLE,),
    ).fetchone()
    require(
        flags is not None
        and tuple(flags[:-1]) == (True, False, False, False, False, False, False),
        "OBSERVER_ROLE_FLAGS_WRONG",
    )
    require(
        connection.execute(
            "SELECT count(*) FROM pg_auth_members WHERE member=(SELECT oid FROM pg_roles WHERE rolname=%s)",
            (ROLE,),
        ).fetchone()[0]
        == 0,
        "OBSERVER_MEMBERSHIP_FORBIDDEN",
    )
    config = dict(x.split("=", 1) for x in flags[-1] or [])
    require(
        config.get("default_transaction_read_only") == "on"
        and config.get("statement_timeout") in ("10s", "10000")
        and config.get("lock_timeout") in ("1s", "1000"),
        "OBSERVER_DEFAULTS_WRONG",
    )
    tables = connection.execute("""SELECT c.relname,
has_table_privilege(current_user,c.oid,'SELECT'),has_table_privilege(current_user,c.oid,'INSERT'),
has_table_privilege(current_user,c.oid,'UPDATE'),has_table_privilege(current_user,c.oid,'DELETE'),
has_table_privilege(current_user,c.oid,'TRUNCATE') FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') ORDER BY c.relname""").fetchall()
    require(
        all(not any(row[1:]) for row in tables), "OBSERVER_TABLE_PRIVILEGES_TOO_BROAD"
    )
    columns = connection.execute("""SELECT c.relname,a.attname,
has_column_privilege(current_user,c.oid,a.attnum,'SELECT'),
has_column_privilege(current_user,c.oid,a.attnum,'INSERT'),has_column_privilege(current_user,c.oid,a.attnum,'UPDATE')
FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') AND a.attnum>0 AND NOT a.attisdropped
ORDER BY c.relname,a.attnum""").fetchall()
    observed = {(row[0], row[1]) for row in columns if row[2]}
    expected = {
        (table, column) for table, names in SELECT_COLUMNS.items() for column in names
    }
    require(
        observed == expected and all(not any(row[3:]) for row in columns),
        "OBSERVER_COLUMN_PRIVILEGES_NOT_EXACT",
    )
    require(
        connection.execute(
            "SELECT has_schema_privilege(current_user,'public','USAGE'),has_schema_privilege(current_user,'public','CREATE')"
        ).fetchone()
        == (True, False),
        "OBSERVER_SCHEMA_PRIVILEGES_WRONG",
    )
    return {
        "select_columns": SELECT_COLUMNS,
        "other_relation_or_column_select": False,
        "table_or_column_dml": False,
        "role_memberships": 0,
        "superuser": False,
        "bypass_rls": False,
    }


def readiness(profile=PROFILE):
    url = read_private_url(profile)
    with (
        database_only(),
        psycopg.connect(
            host=ENDPOINT["host"],
            hostaddr=ENDPOINT["host"],
            port=ENDPOINT["port"],
            dbname=DATABASE,
            user=ROLE,
            password=url.password,
            connect_timeout=5,
            autocommit=True,
            application_name="jrdb179_observer_readiness",
        ) as connection,
    ):
        with connection.transaction():
            connection.execute(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            )
            values = connection.execute("""SELECT current_database(),(SELECT oid::text FROM pg_database WHERE datname=current_database()),
inet_server_addr()::text,inet_server_port(),pg_is_in_recovery(),current_user,session_user,
current_setting('default_transaction_read_only'),current_setting('transaction_read_only'),current_setting('statement_timeout')""").fetchone()
            require(
                tuple(values[:5])
                == (
                    DATABASE,
                    EXPECTED["database_oid"],
                    EXPECTED["server_address"],
                    EXPECTED["server_port"],
                    False,
                ),
                "OBSERVER_ENDPOINT_IDENTITY_CHANGED",
            )
            require(
                tuple(values[5:]) == (ROLE, ROLE, "on", "on", "10s"),
                "OBSERVER_NATIVE_DEFAULTS_WRONG",
            )
            permissions = verify_permissions(connection)
            n = connection.execute(
                "SELECT count(decision_quote_id) FROM public.decision_quotes"
            ).fetchone()[0]
    return {
        "status": "READY",
        "role": ROLE,
        "endpoint": ENDPOINT,
        "native_default_readonly": True,
        "transaction_readonly": True,
        "isolation": "repeatable read",
        "permissions": permissions,
        "existing_quote_count": n,
        "ordinary_owner_fallback": False,
    }


def provision(output, *, apply=False):
    if not apply:
        return plan()
    output = Path(output).resolve()
    require(
        not PROFILE.exists() and not PROFILE.is_symlink(),
        "PROFILE_ALREADY_EXISTS_NO_ROTATION",
    )
    staged = PROFILE.with_name(PROFILE.name + ".staged179")
    require(
        not staged.exists() and not staged.is_symlink(),
        "PRIVATE_STAGING_ALREADY_EXISTS",
    )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    result = {
        **plan(),
        "status": "STARTED",
        "role_created": False,
        "db_commit_attempted": False,
        "db_transaction_committed": False,
        "profile_published": False,
        "secret_or_verifier_logged": False,
    }
    phase = "private_staging"
    try:
        with PROFILE.with_name(PROFILE.name + ".provision.lock").open("a+b") as lock:
            os.chmod(lock.name, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not PROFILE.exists(), "PROFILE_CONCURRENTLY_CREATED")
            password = secrets.token_urlsafe(48)
            stage_profile(staged, profile_body(password))
            admin = make_url(LOCAL_URL)
            validate_owner_url(admin)
            options = " ".join(
                "-c " + key + "=" + value for key, value in prior.LOG_SETTINGS.items()
            )
            phase = "administrative_connection"
            with (
                database_only(),
                psycopg.connect(
                    host=ENDPOINT["host"],
                    hostaddr=ENDPOINT["host"],
                    port=ENDPOINT["port"],
                    dbname=DATABASE,
                    user=admin.username,
                    password=admin.password,
                    autocommit=True,
                    connect_timeout=5,
                    options=options
                    + " -c statement_timeout=30000 -c lock_timeout=3000",
                    application_name="jrdb179_authorized_readonly_provision",
                ) as connection,
            ):
                result["logging_protection"] = prior._log_guard(connection)
                with connection.transaction():
                    phase = "identity_and_existing_state"
                    connection.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (ROLE,)
                    )
                    actual = prior._identity(
                        connection.execute(prior.IDENTITY).fetchone()
                    )
                    require(
                        prior.match_identity(actual, EXPECTED),
                        "FIXED_CLUSTER_IDENTITY_CHANGED",
                    )
                    require(
                        not connection.execute(
                            "SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname=%s)",
                            (ROLE,),
                        ).fetchone()[0],
                        "ROLE_ALREADY_EXISTS_NO_ROTATION",
                    )
                    before = existing_state(connection)
                    phase = "create_new_role"
                    verifier = connection.pgconn.encrypt_password(
                        password.encode(), ROLE.encode(), b"scram-sha-256"
                    ).decode("ascii")
                    require(
                        verifier.startswith("SCRAM-SHA-256$"), "UNEXPECTED_VERIFIER"
                    )
                    connection.execute(
                        sql.SQL(
                            "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {}"
                        ).format(sql.Identifier(ROLE), sql.Literal(verifier))
                    )
                    grant_role(connection)
                    connection.execute(
                        sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(ROLE))
                    )
                    result["precommit_permissions"] = verify_permissions(connection)
                    connection.execute("RESET ROLE")
                    require(
                        existing_state(connection) == before,
                        "EXISTING_ROLE_ACL_OR_ACTIVE_MODEL_CHANGED",
                    )
                    result["preserved_existing_state"] = before
                    phase = "commit_new_role"
                    result["db_commit_attempted"] = True
                result.update(role_created=True, db_transaction_committed=True)
            phase = "publish_private_profile"
            publish_profile(staged, PROFILE, expected_previous=None)
            result["profile_published"] = True
            del admin, password, verifier
            phase = "observer_connection_verification"
            result["readiness"] = readiness(PROFILE)
            result["status"] = "PROVISIONED_AND_READY"
            result["database_connected"] = True
            result["completed_at"] = dt.datetime.now(dt.UTC)
            publish(output / "provision-receipt.json", result)
            return result
    except BaseException as error:
        result.update(
            status="RECOVERY_REQUIRED",
            failed_step=phase,
            error_class=type(error).__name__,
        )
        publish(output / "provision-receipt.json", result)
        raise ValueError("PROVISION_STOPPED_SEE_PRIVATE_RECEIPT") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    require(not (args.apply and args.verify), "CHOOSE_APPLY_OR_VERIFY")
    try:
        result = (
            readiness()
            if args.verify
            else provision(PREPARATION / "provision", apply=args.apply)
        )
        print(json.dumps(result, default=str, sort_keys=True))
    except Exception as error:
        print(json.dumps({"status": "REFUSED", "error_class": type(error).__name__}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
