"""Explicit one-time provisioning of a new local forecast observer; no application data writes.

The administrative credential is used in memory only for this command. Capture/evaluation
receive only the new role's private profile and never fall back to an owner credential.
Without --apply no connection, secret generation, role or profile creation occurs.
"""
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

import psycopg
from psycopg import sql
from sqlalchemy.engine import URL, make_url

from scripts.roi_explore.db_runtime_166.database import LOCAL_URL, database_only
from scripts.roi_explore.provision_observer_170 import apply as prior
from scripts.roi_explore.provision_observer_170.private_profile import stage_profile, publish_profile

from . import contract as C

ROLE = 'hr_forecast_observer_20261107'
DATABASE = 'horseracing'
ENDPOINT = {'host': '127.0.0.1', 'port': 15432, 'database': DATABASE}
PROFILE = C.ROOT / 'config/.env.forecast-adoption-20261107'
RAW_TABLES = ('races', 'race_horses', 'race_results', 'horses')
MODEL_COLUMNS = ('model_version', 'adoption_status')
CONTROL = 'mix-129-nj6'
LOG_SETTINGS = dict(prior.LOG_SETTINGS)
# The already confirmed local cluster, not whichever database happens to answer a port.
EXPECTED = {'database_name': DATABASE, 'database_oid': '5987755',
            'system_identifier': '7624360747090018342', 'server_address': '172.18.0.2/32',
            'server_port': 5432, 'standby': False}
ROLE_COLUMNS = ('rolcanlogin', 'rolsuper', 'rolcreatedb', 'rolcreaterole', 'rolinherit',
                'rolreplication', 'rolbypassrls')
ROLE_EXPECTED = (True, False, False, False, False, False, False)
IDENTITY = prior.IDENTITY
PUBLIC_IDENTITY = """SELECT current_database(),(SELECT oid::text FROM pg_database WHERE datname=current_database()),
inet_server_addr()::text,inet_server_port(),pg_is_in_recovery(),current_user,session_user,
current_setting('default_transaction_read_only'),current_setting('transaction_read_only'),
current_setting('transaction_isolation'),current_setting('statement_timeout')"""


class ProvisionStopped(RuntimeError):
    """Fixed non-secret reason only; never retain a database exception or credential."""


def require(condition, code):
    if not condition:
        raise ProvisionStopped(code)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def plan():
    return {'kind': 'forecast_readonly_role_provision_v1', 'role': ROLE, 'endpoint': ENDPOINT,
            'profile_path': str(PROFILE), 'profile_mode': '0600', 'create_only': True,
            'select_tables': list(RAW_TABLES), 'model_versions_select_columns': list(MODEL_COLUMNS),
            'application_data_writes': False, 'existing_role_grants_changed': False,
            'active_changed': False, 'ordinary_capture_owner_fallback': False}


def profile_body(password):
    url = URL.create('postgresql+psycopg', username=ROLE, password=password,
                     host=ENDPOINT['host'], port=ENDPOINT['port'], database=DATABASE)
    return ('# Private forecast observer profile; never print or shell-source.\n'
            f'HORSERACING_EXPECTED_DATABASE={DATABASE}\nHORSERACING_EXPECTED_ROLE={ROLE}\n'
            'HORSERACING_ENDPOINT_CONFIRMED=true\n'
            f'DATABASE_URL={url.render_as_string(hide_password=False)}\n').encode()


def grant_role(conn):
    role = sql.Identifier(ROLE)
    conn.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(sql.Identifier(DATABASE), role))
    conn.execute(sql.SQL('GRANT USAGE ON SCHEMA public TO {}').format(role))
    for table in RAW_TABLES:
        conn.execute(sql.SQL('GRANT SELECT ON TABLE {} TO {}').format(sql.Identifier('public', table), role))
    conn.execute(sql.SQL('GRANT SELECT ({}) ON TABLE public.model_versions TO {}').format(
        sql.SQL(',').join(map(sql.Identifier, MODEL_COLUMNS)), role))
    conn.execute(sql.SQL('ALTER ROLE {} SET default_transaction_read_only=on').format(role))
    conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout='60s'").format(role))


def _existing_state(conn):
    roles = conn.execute('SELECT rolname,' + ','.join(ROLE_COLUMNS) +
                         ',rolconfig FROM pg_roles WHERE rolname<>%s ORDER BY rolname', (ROLE,)).fetchall()
    # Compare effective ACL entries for every pre-existing grantee. New-role ACL entries are
    # intentionally excluded; a NULL ACL is expanded to its built-in default before comparison.
    acl = conn.execute("""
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
ORDER BY 1,2,3,4,5,6
""", (ROLE,) * 4).fetchall()
    active = [row[0] for row in conn.execute(
        "SELECT model_version FROM public.model_versions WHERE adoption_status='active' ORDER BY model_version").fetchall()]
    require(active == [CONTROL], 'active_control_changed')
    return {'existing_roles_sha256': _digest(roles), 'existing_acl_sha256': _digest(acl), 'active': active}


def _created_role(conn):
    row = conn.execute('SELECT ' + ','.join(ROLE_COLUMNS) + ',rolconfig FROM pg_roles WHERE rolname=%s',
                       (ROLE,)).fetchone()
    require(row is not None and tuple(row[:-1]) == ROLE_EXPECTED, 'new_role_flags_wrong')
    config = dict(item.split('=', 1) for item in row[-1] or [])
    require(config.get('default_transaction_read_only') == 'on', 'new_role_default_not_readonly')
    require(config.get('statement_timeout') in ('60s', '1min', '60000'), 'new_role_timeout_wrong')
    require(conn.execute('SELECT count(*) FROM pg_auth_members WHERE member=(SELECT oid FROM pg_roles WHERE rolname=%s)',
                         (ROLE,)).fetchone()[0] == 0, 'new_role_has_membership')


def _read_private_url(path):
    path = Path(path)
    for ancestor in path.parents:
        require(not ancestor.is_symlink() and ancestor.is_dir(), 'private_profile_parent_unsafe')
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1 and info.st_uid == os.geteuid(), 'private_profile_not_owned_0600')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'r') as stream:
        opened = os.fstat(stream.fileno())
        require((opened.st_dev, opened.st_ino) == (info.st_dev, info.st_ino), 'private_profile_changed')
        values = dict(line.split('=', 1) for line in stream.read().splitlines() if line and not line.startswith('#') and '=' in line)
    try:
        url = make_url(values.get('DATABASE_URL', ''))
    except Exception:
        raise ProvisionStopped('private_profile_url_invalid') from None
    require(url.drivername == 'postgresql+psycopg' and url.username == ROLE and url.password
            and url.host == ENDPOINT['host'] and url.port == ENDPOINT['port'] and url.database == DATABASE,
            'private_profile_endpoint_changed')
    return url


def _verify_permissions(conn):
    require(conn.execute('SELECT has_database_privilege(current_user,current_database(),%s)', ('CONNECT',)).fetchone()[0],
            'observer_connect_missing')
    require(conn.execute("SELECT has_schema_privilege(current_user,'public','USAGE'),has_schema_privilege(current_user,'public','CREATE')").fetchone()
            == (True, False), 'observer_schema_permissions_wrong')
    tables = conn.execute("""SELECT c.relname,has_table_privilege(current_user,c.oid,'SELECT'),
has_table_privilege(current_user,c.oid,'INSERT'),has_table_privilege(current_user,c.oid,'UPDATE'),
has_table_privilege(current_user,c.oid,'DELETE'),has_table_privilege(current_user,c.oid,'TRUNCATE')
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') ORDER BY c.relname""").fetchall()
    by_table = {row[0]: row for row in tables}
    require(set(RAW_TABLES) <= set(by_table) and 'model_versions' in by_table, 'observer_relations_missing')
    require(all(row[1] is (row[0] in RAW_TABLES) and not any(row[2:]) for row in tables),
            'observer_table_permissions_not_exact')
    columns = conn.execute("""SELECT c.relname,a.attname,
has_column_privilege(current_user,c.oid,a.attnum,'SELECT'),
has_column_privilege(current_user,c.oid,a.attnum,'INSERT'),
has_column_privilege(current_user,c.oid,a.attnum,'UPDATE')
FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') AND a.attnum>0 AND NOT a.attisdropped
ORDER BY c.relname,a.attnum""").fetchall()
    require(all(row[2] is (row[0] in RAW_TABLES or (row[0] == 'model_versions' and row[1] in MODEL_COLUMNS))
                and not any(row[3:]) for row in columns), 'observer_column_permissions_not_exact')
    require({row[1] for row in columns if row[0] == 'model_versions' and row[2]} == set(MODEL_COLUMNS),
            'observer_model_columns_missing')
    return {'raw_table_select': list(RAW_TABLES), 'model_columns': list(MODEL_COLUMNS),
            'other_public_relation_or_column_select': False, 'table_or_column_dml': False}


def readiness(profile_path=PROFILE):
    """Native new-role defaults and a read-only repeatable metadata-only transaction."""
    url = _read_private_url(profile_path)
    with database_only():
        with psycopg.connect(host=ENDPOINT['host'], hostaddr=ENDPOINT['host'], port=ENDPOINT['port'],
                             dbname=DATABASE, user=ROLE, password=url.password, connect_timeout=5,
                             application_name='forecast20261107_readiness', autocommit=True) as conn:
            with conn.transaction():
                conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
                row = conn.execute(PUBLIC_IDENTITY).fetchone()
                require(tuple(row[:5]) == (EXPECTED['database_name'], EXPECTED['database_oid'], EXPECTED['server_address'],
                                           EXPECTED['server_port'], False), 'observer_database_identity_changed')
                require(tuple(row[5:10]) == (ROLE, ROLE, 'on', 'on', 'repeatable read'), 'observer_not_native_readonly_rr')
                require(row[10] in ('60s', '1min', '60000'), 'observer_timeout_wrong')
                _created_role(conn)
                permissions = _verify_permissions(conn)
                active = [r[0] for r in conn.execute(
                    "SELECT model_version FROM public.model_versions WHERE adoption_status='active' ORDER BY model_version").fetchall()]
                require(active == [CONTROL], 'active_control_changed')
                races = conn.execute('SELECT count(*) FROM public.races WHERE race_date=%s',
                                     (dt.date(2026, 11, 8),)).fetchone()[0]
    del url
    return {'status': 'READY', 'role': ROLE, 'endpoint': ENDPOINT, 'native_default_readonly': True,
            'transaction_readonly': True, 'isolation': 'repeatable read', 'permissions': permissions,
            'active': active, 'nov8_scheduled_race_count': races, 'metadata_only': True,
            'target_feature_or_result_values_read': False, 'owner_credential_used': False}


def _recovery_receipt(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), 'recovery_receipt_not_regular')
    try:
        previous = C.read_json(path)
    except Exception:
        raise ProvisionStopped('recovery_receipt_unreadable') from None
    require(isinstance(previous, dict) and previous.get('status') == 'RECOVERY_REQUIRED'
            and previous.get('role') == ROLE and previous.get('endpoint') == ENDPOINT,
            'recovery_receipt_not_this_failed_attempt')
    require(all(previous.get(key) is False for key in (
        'db_commit_attempted', 'db_transaction_committed', 'role_created', 'profile_published')),
        'recovery_requires_confirmed_precommit_failure')
    return {'file': str(path.resolve()), 'sha256': C.sha(path)}


def provision(output_dir, *, apply=False, recover_from=None):
    if not apply:
        require(recover_from is None, 'recovery_requires_explicit_apply')
        return {**plan(), 'status': 'PLAN_ONLY', 'database_connected': False}
    out = Path(output_dir).resolve()
    for ancestor in PROFILE.parents:
        require(not ancestor.is_symlink() and ancestor.is_dir(), 'private_profile_parent_unsafe')
    require(not PROFILE.exists() and not PROFILE.is_symlink(), 'private_profile_already_exists')
    staged = PROFILE.with_name(PROFILE.name + '.staged')
    previous = None
    if recover_from is None:
        require(not staged.exists() and not staged.is_symlink(), 'private_staging_already_exists')
    else:
        previous = _recovery_receipt(recover_from)
        require(staged.is_file() and not staged.is_symlink(), 'recovery_private_staging_missing')
    out.mkdir(parents=True, exist_ok=False)
    report = {**plan(), 'status': 'STARTED', 'role_created': False, 'db_commit_attempted': False,
              'db_transaction_committed': False, 'profile_published': False,
              'recovered_from_failed_precommit_attempt': previous is not None,
              'prior_attempt_receipt': previous,
              'private_staging_reused': previous is not None,
              'private_secret_or_verifier_or_secret_hash_saved_publicly': False}
    phase = 'private_staging'
    lock = None
    try:
        lock_path = PROFILE.with_name(PROFILE.name + '.provision.lock')
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        lock = os.fdopen(descriptor, 'a+b')
        info = os.fstat(lock.fileno())
        require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_nlink == 1 and info.st_uid == os.geteuid(), 'provision_lock_not_private')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        require(not PROFILE.exists() and not PROFILE.is_symlink(), 'private_profile_concurrently_created')
        if previous is None:
            require(not staged.exists() and not staged.is_symlink(), 'private_staging_concurrently_created')
            password = secrets.token_urlsafe(48)
            stage_profile(staged, profile_body(password))
        else:
            require(_recovery_receipt(recover_from) == previous, 'recovery_receipt_changed')
            private_url = _read_private_url(staged)
            password = private_url.password
            del private_url
        admin = make_url(LOCAL_URL)
        require(admin.host in ('localhost', '127.0.0.1') and admin.port == ENDPOINT['port']
                and admin.database == DATABASE and admin.username and admin.password, 'owner_endpoint_changed')
        options = ' '.join('-c ' + key + '=' + value for key, value in LOG_SETTINGS.items())
        phase = 'admin_connection'
        with database_only():
            with psycopg.connect(host=ENDPOINT['host'], hostaddr=ENDPOINT['host'], port=ENDPOINT['port'],
                                 dbname=DATABASE, user=admin.username, password=admin.password, connect_timeout=5,
                                 application_name='forecast20261107_authorized_role_provision', autocommit=True,
                                 options=options + ' -c statement_timeout=30000 -c lock_timeout=3000') as conn:
                report['logging_protection'] = prior._log_guard(conn)
                with conn.transaction():
                    conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', ('forecast20261107:' + ROLE,))
                    phase = 'fixed_cluster_identity'
                    identity = prior._identity(conn.execute(IDENTITY).fetchone())
                    require(prior.match_identity(identity, EXPECTED), 'fixed_cluster_identity_changed')
                    require(conn.execute('SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname=%s)',
                                         (ROLE,)).fetchone()[0] is False, 'role_already_exists_no_rotation')
                    phase = 'existing_state_before_create'
                    before = _existing_state(conn)
                    report['identity'] = identity
                    phase = 'create_new_role'
                    verifier = conn.pgconn.encrypt_password(password.encode(), ROLE.encode(), b'scram-sha-256').decode('ascii')
                    require(verifier.startswith('SCRAM-SHA-256$'), 'unexpected_password_verifier')
                    conn.execute(sql.SQL('CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT '
                                         'NOREPLICATION NOBYPASSRLS PASSWORD {}').format(sql.Identifier(ROLE), sql.Literal(verifier)))
                    grant_role(conn)
                    _created_role(conn)
                    phase = 'preserve_existing_state'
                    require(_existing_state(conn) == before, 'existing_role_acl_or_active_changed')
                    report['preserved_existing_state'] = before
                    phase = 'commit'
                    report['db_commit_attempted'] = True
                report.update(role_created=True, db_transaction_committed=True)
            phase = 'publish_private_profile'
            report['private_profile'] = publish_profile(staged, PROFILE, expected_previous=None)
            report['profile_published'] = True
        del password, verifier, admin
        phase = 'new_role_readiness'
        report['readiness'] = readiness(PROFILE)
        report['status'] = 'PROVISIONED_AND_READY'
        C.publish(out / 'provision-receipt.json', report)
        return report
    except BaseException as error:
        report.update(status='RECOVERY_REQUIRED', failed_step=phase, error_class=type(error).__name__)
        if isinstance(error, ProvisionStopped):
            report['error_code'] = error.args[0]
        try:
            C.publish(out / 'provision-receipt.json', report)
        except BaseException:
            # A second filesystem error must not expose the original database exception
            # context, which can contain a rejected SQL verifier or connection details.
            raise ProvisionStopped('forecast_provision_failed_receipt_unavailable') from None
        raise ProvisionStopped('forecast_provision_failed_see_receipt') from None
    finally:
        if lock is not None:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--recover-from', type=Path,
                        help='Explicit prior failed-precommit receipt; reuse its untouched private staging secret')
    args = parser.parse_args()
    result = provision(args.output, apply=args.apply, recover_from=args.recover_from)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
