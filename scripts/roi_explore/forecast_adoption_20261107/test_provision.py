"""Provisioning safety with synthetic connections only; no database or real secret use."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from types import SimpleNamespace
import traceback

import pytest

from scripts.roi_explore.forecast_adoption_20261107 import provision as P


SECRET = 'synthetic-secret-@:/?#-unit-only'
VERIFIER = 'SCRAM-SHA-256$synthetic-unit-verifier'


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class Connection:
    def __init__(self, answer=None):
        self.statements = []
        self.events = []
        self.answer = answer or (lambda query, params: [])
        self.pgconn = SimpleNamespace(encrypt_password=self.encrypt)

    def encrypt(self, password, role, algorithm):
        assert password == SECRET.encode() and role == P.ROLE.encode() and algorithm == b'scram-sha-256'
        self.events.append('encrypt')
        return VERIFIER.encode()

    def execute(self, query, params=None):
        text = query if isinstance(query, str) else query.as_string()
        self.statements.append((text, params))
        self.events.append(text)
        return Rows(self.answer(text, params))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @contextmanager
    def transaction(self):
        self.events.append('BEGIN')
        try:
            yield
        except BaseException:
            self.events.append('ROLLBACK')
            raise
        else:
            self.events.append('COMMIT')


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    config = root / 'config'
    config.mkdir()
    profile = config / '.env.forecast-adoption-20261107'
    monkeypatch.setattr(P, 'PROFILE', profile)
    monkeypatch.setattr(P, 'LOCAL_URL', 'postgresql+psycopg://synthetic-owner:synthetic-owner-secret@localhost:15432/horseracing')
    monkeypatch.setattr(P.secrets, 'token_urlsafe', lambda count: SECRET)
    monkeypatch.setattr(P, 'database_only', nullcontext)
    return root, profile


def test_plan_does_not_connect_generate_secret_or_create_output(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('plan performed an effect')
    monkeypatch.setattr(P.psycopg, 'connect', forbidden)
    monkeypatch.setattr(P.secrets, 'token_urlsafe', forbidden)
    out = tmp_path / 'not-created'
    result = P.provision(out)
    assert result['status'] == 'PLAN_ONLY' and result['database_connected'] is False
    assert result['ordinary_capture_owner_fallback'] is False
    assert not out.exists()


def test_private_profile_roundtrip_and_create_only(environment):
    _, profile = environment
    staged = profile.with_suffix('.staged')
    P.stage_profile(staged, P.profile_body(SECRET))
    receipt = P.publish_profile(staged, profile, expected_previous=None)
    assert receipt['mode'] == '0o600'
    assert P._read_private_url(profile).password == SECRET
    assert os.stat(profile).st_mode & 0o777 == 0o600
    assert SECRET not in json.dumps(receipt)
    with pytest.raises(Exception):
        P.stage_profile(profile, P.profile_body('replacement'))
    assert P._read_private_url(profile).password == SECRET


@pytest.mark.parametrize('unsafe', ['mode', 'symlink', 'hardlink', 'wrong_endpoint'])
def test_readiness_profile_rejects_unsafe_file_or_endpoint(environment, unsafe):
    root, profile = environment
    P.stage_profile(profile, P.profile_body(SECRET))
    if unsafe == 'mode':
        profile.chmod(0o644)
    elif unsafe == 'symlink':
        profile.rename(root / 'actual')
        profile.symlink_to(root / 'actual')
    elif unsafe == 'hardlink':
        os.link(profile, root / 'extra-link')
    else:
        profile.write_bytes(P.profile_body(SECRET).replace(b':15432/', b':5432/'))
    with pytest.raises(P.ProvisionStopped):
        P._read_private_url(profile)


def test_grants_are_only_select_and_only_for_new_role():
    conn = Connection()
    P.grant_role(conn)
    statements = [q for q, _ in conn.statements]
    assert len(statements) == 9
    assert all(P.ROLE in query for query in statements)
    assert sum(query.startswith('GRANT SELECT ON TABLE') for query in statements) == 4
    assert any('SELECT ("model_version","adoption_status") ON TABLE public.model_versions' in q for q in statements)
    assert not any(token in '\n'.join(statements) for token in ('INSERT', 'UPDATE', 'DELETE', 'REVOKE', 'ALL PRIVILEGES'))


def test_existing_acl_snapshot_keeps_null_column_acl_as_no_explicit_grants():
    roles = [('existing-role', True, False)]
    acl = [('column', '1:2', '1', '2', 'SELECT', False)]
    def catalog(query, params):
        if 'aclexplode' in query:
            # On the pinned PostgreSQL, aclexplode('{}'::aclitem[]) raises 22023;
            # NULL ACL means zero explicit column grants, already covered by table ACL.
            assert "coalesce(a.attacl" not in query
            assert 'aclexplode(a.attacl)' in query
            return acl
        if 'WHERE adoption_status' in query:
            return [(P.CONTROL,)]
        return roles
    result = P._existing_state(Connection(catalog))
    assert result == {'existing_roles_sha256': P._digest(roles), 'existing_acl_sha256': P._digest(acl), 'active': [P.CONTROL]}


def valid_permissions():
    tables = [(name, name in P.RAW_TABLES, False, False, False, False)
              for name in (*P.RAW_TABLES, 'model_versions', 'unrelated')]
    columns = [(name, 'race_id', True, False, False) for name in P.RAW_TABLES]
    columns += [('model_versions', name, name in P.MODEL_COLUMNS, False, False)
                for name in (*P.MODEL_COLUMNS, 'artifact_path')]
    columns += [('unrelated', 'secret', False, False, False)]
    return tables, columns


@pytest.mark.parametrize('excess', [None, 'table_select', 'column_select', 'dml', 'schema_create', 'missing_column'])
def test_permission_proof_rejects_excessive_or_missing_privileges(excess):
    tables, columns = valid_permissions()
    schema = (True, False)
    if excess == 'table_select':
        tables[-1] = ('unrelated', True, False, False, False, False)
    elif excess == 'column_select':
        columns[-1] = ('unrelated', 'secret', True, False, False)
    elif excess == 'dml':
        tables[0] = ('races', True, True, False, False, False)
    elif excess == 'schema_create':
        schema = (True, True)
    elif excess == 'missing_column':
        columns = [r for r in columns if r[1] != 'adoption_status']
    def answer(query, params):
        if 'has_database_privilege' in query:
            return [(True,)]
        if 'has_schema_privilege' in query:
            return [schema]
        return columns if 'FROM pg_attribute' in query else tables
    if excess is None:
        assert P._verify_permissions(Connection(answer))['table_or_column_dml'] is False
    else:
        with pytest.raises(P.ProvisionStopped):
            P._verify_permissions(Connection(answer))


@pytest.mark.parametrize('problem', [None, 'superuser', 'inherit', 'readwrite', 'timeout', 'membership'])
def test_role_proof_checks_flags_defaults_and_no_memberships(problem):
    flags = list(P.ROLE_EXPECTED)
    if problem == 'superuser':
        flags[1] = True
    if problem == 'inherit':
        flags[4] = True
    config = ['default_transaction_read_only=' + ('off' if problem == 'readwrite' else 'on'),
              'statement_timeout=' + ('0' if problem == 'timeout' else '60s')]
    conn = Connection(lambda q, p: [(int(problem == 'membership'),)] if 'pg_auth_members' in q else [(*flags, config)])
    if problem is None:
        P._created_role(conn)
    else:
        with pytest.raises(P.ProvisionStopped):
            P._created_role(conn)


def owner_mock(monkeypatch, *, wrong_identity=False, existing_role=False, unsafe_logs=False, state_change=False):
    identity = dict(P.EXPECTED)
    if wrong_identity:
        identity['database_oid'] = 'different-cluster'
    def answer(query, params):
        if query == P.IDENTITY:
            return [tuple(identity[k] for k in ('database_name', 'database_oid', 'system_identifier', 'server_address', 'server_port', 'standby'))]
        if 'SELECT EXISTS' in query:
            return [(existing_role,)]
        return []
    conn = Connection(answer)
    connections = []
    def connect(**kwargs):
        connections.append(kwargs)
        return conn
    monkeypatch.setattr(P.psycopg, 'connect', connect)
    def log_guard(connection):
        conn.events.append('LOG_GUARD')
        if unsafe_logs:
            raise RuntimeError('unsafe log setup ' + SECRET)
        return {'logging_disabled': True}
    monkeypatch.setattr(P.prior, '_log_guard', log_guard)
    states = iter([{'safe_state': 1}, {'safe_state': 2 if state_change else 1}])
    monkeypatch.setattr(P, '_existing_state', lambda connection: next(states))
    monkeypatch.setattr(P, '_created_role', lambda connection: None)
    monkeypatch.setattr(P, 'readiness', lambda path: {'status': 'READY', 'owner_credential_used': False})
    return conn, connections


def assert_public_receipt_is_secret_free(receipt):
    text = json.dumps(receipt)
    for sensitive in (SECRET, VERIFIER, 'synthetic-owner-secret', hashlib.sha256(SECRET.encode()).hexdigest()):
        assert sensitive not in text


def test_apply_commits_only_new_role_then_publishes_private_profile(environment, monkeypatch):
    root, profile = environment
    conn, connections = owner_mock(monkeypatch)
    report = P.provision(root / 'receipt', apply=True)
    assert report['status'] == 'PROVISIONED_AND_READY'
    assert report['role_created'] and report['db_transaction_committed'] and report['profile_published']
    assert P._read_private_url(profile).password == SECRET
    assert conn.events.index('LOG_GUARD') < conn.events.index('encrypt') < conn.events.index('COMMIT')
    create = [q for q, _ in conn.statements if q.startswith('CREATE ROLE')]
    assert len(create) == 1 and all(flag in create[0] for flag in (
        'NOSUPERUSER', 'NOCREATEDB', 'NOCREATEROLE', 'NOINHERIT', 'NOREPLICATION', 'NOBYPASSRLS'))
    assert SECRET not in create[0] and VERIFIER in create[0]
    assert connections[0]['host'] == connections[0]['hostaddr'] == '127.0.0.1'
    assert connections[0]['port'] == 15432
    assert all('-c ' + k + '=' + v in connections[0]['options'] for k, v in P.LOG_SETTINGS.items())
    assert_public_receipt_is_secret_free(report)
    assert_public_receipt_is_secret_free(json.loads((root / 'receipt/provision-receipt.json').read_text()))


def recovery_fixture(root, profile, **changes):
    previous = {**P.plan(), 'status': 'RECOVERY_REQUIRED', 'db_commit_attempted': False,
                'db_transaction_committed': False, 'role_created': False, 'profile_published': False,
                **changes}
    receipt = root / 'old-attempt/provision-receipt.json'
    P.C.publish(receipt, previous)
    P.stage_profile(profile.with_name(profile.name + '.staged'), P.profile_body(SECRET))
    return receipt


def test_explicit_recovery_reuses_exact_private_staging_and_keeps_old_receipt(environment, monkeypatch):
    root, profile = environment
    previous = recovery_fixture(root, profile)
    old_bytes = previous.read_bytes()
    old_sha = P.C.sha(previous)
    owner_mock(monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError('recovery generated another secret')
    monkeypatch.setattr(P.secrets, 'token_urlsafe', forbidden)
    monkeypatch.setattr(P, 'stage_profile', forbidden)
    result = P.provision(root / 'recovery01', apply=True, recover_from=previous)
    assert result['status'] == 'PROVISIONED_AND_READY'
    assert result['recovered_from_failed_precommit_attempt'] and result['private_staging_reused']
    assert result['prior_attempt_receipt'] == {'file': str(previous), 'sha256': old_sha}
    assert previous.read_bytes() == old_bytes
    assert P._read_private_url(profile).password == SECRET
    assert_public_receipt_is_secret_free(result)


@pytest.mark.parametrize('key,value', [
    ('status', 'PROVISIONED_AND_READY'), ('db_commit_attempted', True),
    ('db_transaction_committed', True), ('role_created', True), ('profile_published', True),
    ('db_commit_attempted', None), ('role', 'different-role'),
])
def test_recovery_refuses_uncertain_commit_or_other_attempt_before_connect(environment, monkeypatch, key, value):
    root, profile = environment
    previous = recovery_fixture(root, profile, **{key: value})
    old_bytes = previous.read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('invalid recovery connected or generated secret')
    monkeypatch.setattr(P.psycopg, 'connect', forbidden)
    monkeypatch.setattr(P.secrets, 'token_urlsafe', forbidden)
    with pytest.raises(P.ProvisionStopped):
        P.provision(root / 'recovery01', apply=True, recover_from=previous)
    assert previous.read_bytes() == old_bytes and not (root / 'recovery01').exists()


def test_recovery_refuses_existing_role_without_rotation(environment, monkeypatch):
    root, profile = environment
    previous = recovery_fixture(root, profile)
    old_bytes = previous.read_bytes()
    staged = profile.with_name(profile.name + '.staged')
    staged_bytes = staged.read_bytes()
    conn, _ = owner_mock(monkeypatch, existing_role=True)
    with pytest.raises(P.ProvisionStopped, match='forecast_provision_failed_see_receipt'):
        P.provision(root / 'recovery01', apply=True, recover_from=previous)
    assert previous.read_bytes() == old_bytes and staged.read_bytes() == staged_bytes
    assert not profile.exists()
    assert not any(q.startswith('CREATE ROLE') for q, _ in conn.statements)


def test_recovery_requires_explicit_apply(environment):
    root, profile = environment
    previous = recovery_fixture(root, profile)
    with pytest.raises(P.ProvisionStopped, match='recovery_requires_explicit_apply'):
        P.provision(root / 'recovery01', recover_from=previous)


@pytest.mark.parametrize('guard,code', [
    ('wrong_identity', 'fixed_cluster_identity_changed'),
    ('existing_role', 'role_already_exists_no_rotation'),
    ('unsafe_logs', None),
    ('state_change', 'existing_role_acl_or_active_changed'),
])
def test_failure_does_not_publish_or_rotate_and_saves_only_safe_metadata(environment, monkeypatch, guard, code):
    root, profile = environment
    conn, _ = owner_mock(monkeypatch, **{guard: True})
    with pytest.raises(P.ProvisionStopped, match='forecast_provision_failed_see_receipt') as stopped:
        P.provision(root / 'receipt', apply=True)
    report = json.loads((root / 'receipt/provision-receipt.json').read_text())
    assert report['status'] == 'RECOVERY_REQUIRED'
    assert report.get('error_code') == code
    assert not profile.exists()
    assert profile.with_name(profile.name + '.staged').exists()
    assert_public_receipt_is_secret_free(report)
    assert SECRET not in str(stopped.value)
    assert 'COMMIT' not in conn.events
    if guard != 'state_change':
        assert not any(q.startswith('CREATE ROLE') for q, _ in conn.statements)


def test_existing_private_profile_prevents_any_connection_or_secret_generation(environment, monkeypatch):
    root, profile = environment
    P.stage_profile(profile, b'existing-private-content')
    def forbidden(*args, **kwargs):
        raise AssertionError('create-only check did not run first')
    monkeypatch.setattr(P.psycopg, 'connect', forbidden)
    monkeypatch.setattr(P.secrets, 'token_urlsafe', forbidden)
    with pytest.raises(P.ProvisionStopped, match='private_profile_already_exists'):
        P.provision(root / 'receipt', apply=True)
    assert profile.read_bytes() == b'existing-private-content'
    assert not (root / 'receipt').exists()


def test_receipt_write_failure_also_suppresses_sensitive_original_exception(environment, monkeypatch):
    root, _ = environment
    owner_mock(monkeypatch, unsafe_logs=True)
    def disk_failure(*args, **kwargs):
        raise OSError('synthetic disk failure')
    monkeypatch.setattr(P.C, 'publish', disk_failure)
    with pytest.raises(P.ProvisionStopped, match='forecast_provision_failed_receipt_unavailable') as stopped:
        P.provision(root / 'receipt', apply=True)
    assert SECRET not in ''.join(traceback.format_exception(stopped.type, stopped.value, stopped.tb))


def test_readiness_uses_only_new_role_readonly_rr_and_metadata_queries(environment, monkeypatch):
    _, profile = environment
    P.stage_profile(profile, P.profile_body(SECRET))
    def answer(query, params):
        if query == P.PUBLIC_IDENTITY:
            e = P.EXPECTED
            return [(e['database_name'], e['database_oid'], e['server_address'], e['server_port'], False,
                     P.ROLE, P.ROLE, 'on', 'on', 'repeatable read', '60s')]
        if 'adoption_status' in query:
            return [(P.CONTROL,)]
        if query.startswith('SELECT count(*) FROM public.races'):
            assert str(params[0]) == '2026-11-08'
            return [(36,)]
        return []
    conn = Connection(answer)
    kwargs_seen = []
    def connect(**kwargs):
        kwargs_seen.append(kwargs)
        return conn
    monkeypatch.setattr(P.psycopg, 'connect', connect)
    monkeypatch.setattr(P, '_created_role', lambda connection: None)
    monkeypatch.setattr(P, '_verify_permissions', lambda connection: {'proof': True})
    result = P.readiness(profile)
    assert kwargs_seen[0]['user'] == P.ROLE and kwargs_seen[0]['password'] == SECRET
    assert 'options' not in kwargs_seen[0]  # default read-only is observed, never forced to mask a bad role default.
    assert conn.statements[0][0] == 'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'
    assert result['metadata_only'] and result['target_feature_or_result_values_read'] is False
    assert result['nov8_scheduled_race_count'] == 36
    assert not any('race_results' in q or 'race_horses' in q or 'SELECT *' in q for q, _ in conn.statements)
    assert_public_receipt_is_secret_free(result)
