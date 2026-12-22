"""Five-SELECT read-only identity observation for two already-posted races.

Never reads results, payouts or predictive features; source IDs remain distinct.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = 'scripts/roi_explore/highhit_forward_identity_20261108/run.py'
PROVIDER = 'scripts/roi_explore/highhit_pdf_official_provenance_readonly_20261108/launch.py'
PRODUCER = 'scripts/roi_explore/highhit_inventory_20261107.py'
REVIEW = 'artifacts/highhit-pdf-payout-fullfield-join-design-20261108/raw-producer-source-review.json'
RACES = ['202603030201', '202605050201']
PROOF_SQL = "SELECT transaction_timestamp() AS snapshot_begin, clock_timestamp() AS db_wall, current_setting('transaction_read_only') AS read_only, current_setting('transaction_isolation') AS isolation"
FIELD_SQL = 'SELECT rh.race_id,rh.horse_id,rh.horse_number,rh.entry_status,h.horse_name FROM race_horses rh LEFT JOIN horses h ON h.horse_id=rh.horse_id WHERE rh.race_id=ANY(%(rids)s) ORDER BY rh.race_id,rh.horse_number LIMIT %(cap)s'
MASTER_SQL = 'SELECT horse_id,horse_name FROM horses WHERE horse_id=ANY(%(ids)s) ORDER BY horse_id LIMIT %(cap)s'
MAP_SQL = "SELECT source_id,mapping_status,canonical_id FROM id_mappings WHERE entity_type='horse' AND source='netkeiba' AND source_id=ANY(%(ids)s) ORDER BY source_id LIMIT %(cap)s"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc)


def encode(x):
    if isinstance(x, datetime):
        return x.isoformat()
    raise TypeError('unsupported_identity_metadata_type')


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=encode, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def verify(mapping):
    for name, digest in mapping.items():
        p = Path(name)
        assert not p.is_absolute() and '..' not in p.parts and sha(ROOT / p) == digest


def aliases(candidates, fields, masters, mappings):
    master = {x['horse_id']: x for x in masters}
    assert len(master) == len(masters)
    statuses = {x['source_id']: x for x in mappings}
    assert len(statuses) == len(mappings)
    by_race = {}
    for row in fields:
        key = row['race_id'], row['horse_id']
        assert key not in by_race
        by_race[key] = row
    observations = []
    for item in candidates:
        x, rid = item['primary_reference_id'], item['race_id']
        assert re.fullmatch(r'\d{10}', x) and re.fullmatch(r'\d{12}', rid)
        plain, alias = by_race.get((rid, x)), by_race.get((rid, 'nk:' + x))
        candidates_found = [row for row in (plain, alias) if row is not None]
        row = candidates_found[0] if len(candidates_found) == 1 else None
        name = master.get(row['horse_id'], {}).get('horse_name') if row else None
        status = statuses.get(x, {}).get('mapping_status')
        checks = {
            'same_race_exactly_one_plain_or_alias_row': len(candidates_found) == 1,
            'same_number': row is not None and row['horse_number'] == item['horse_number'],
            'same_original_stored_forecast_id': row is not None and row['horse_id'] == item['stored_candidate_id'],
            'entry_still_started': row is not None and row['entry_status'] == 'started',
            'master_and_joined_name_both_present_and_exact_primary_name': bool(name) and name == item['primary_name'] and row is not None and row['horse_name'] == name,
            'plain_master_absent_for_alias': row is not alias or x not in master,
            'mapping_missing_or_unmapped_for_alias': row is not alias or status in (None, 'unmapped'),
        }
        observations.append({'race_id': rid, 'primary_reference_id': x,
            'stored_candidate_id': item['stored_candidate_id'], 'horse_number': item['horse_number'],
            'primary_name': item['primary_name'], 'observed_stored_name': name,
            'observed_mapping_status': status, 'checks': checks,
            'approved_for_this_settlement_snapshot_only': all(checks.values())})
    # A whole-field qualification, never a partial per-horse promotion.
    for item in observations:
        item['whole_race_approved'] = all(x['approved_for_this_settlement_snapshot_only']
            for x in observations if x['race_id'] == item['race_id'])
    return observations


def clock_ok(proof, before, after):
    assert proof['read_only'] == 'on' and proof['isolation'].lower() == 'repeatable read'
    assert before <= after and before.timestamp() - 5 <= proof['db_wall'].timestamp() <= after.timestamp() + 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    p = json.loads(args.protocol.read_bytes())
    assert p['recipe'] == 'highhit_forward_current_identity_v1' and p['race_ids'] == RACES
    assert Path(sys.prefix).resolve() == (ROOT / 'training/.venv').resolve() and sys.flags.optimize == 0
    inputs = p['inputs_and_source_sha256']
    for name in (SOURCE, PROVIDER, PRODUCER, REVIEW, p['candidate_path'], p['runtime_path']):
        assert name in inputs
    verify(inputs)
    runtime = json.loads((ROOT / p['runtime_path']).read_bytes())
    assert str(Path(sys.executable).resolve()) == runtime['python_executable']
    for name, digest in runtime['files_sha256'].items():
        assert sha(name) == digest
    source = json.loads((ROOT / p['candidate_path']).read_bytes())
    candidates = source['candidate_rows']
    assert len(candidates) == 27 and sorted({x['race_id'] for x in candidates}) == RACES
    assert len({(x['race_id'], x['stored_candidate_id'], x['horse_number']) for x in candidates}) == 27
    assert all(x['approved_alias'] is False for x in candidates)
    output = ROOT / p['output_root']
    assert output.resolve().is_relative_to((ROOT / 'artifacts/highhit-forward-identity-20261108').resolve()) and not output.exists()
    output.mkdir(parents=True, mode=0o700)
    connection, ledger, phase = None, [], 'provider'
    result = None
    try:
        spec = importlib.util.spec_from_file_location('safe_identity_provider', ROOT / PROVIDER)
        provider = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(provider)
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
        from psycopg.rows import dict_row
        review = json.loads((ROOT / REVIEW).read_bytes())
        assert inputs[PRODUCER] == review['source_sha256']
        secret = provider.select_literal((ROOT / PRODUCER).read_bytes(), inputs[PRODUCER])
        url = provider.encoded_child_url(secret, conninfo_to_dict)
        del secret
        phase = 'readonly_connection'
        connection = psycopg.connect(url, row_factory=dict_row, connect_timeout=5,
            options='-c default_transaction_read_only=on -c statement_timeout=5000')
        del url
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        def query(sql, params=None):
            ledger.append({'at': now(), 'statement': sql, 'parameters': params or {}})
            return [dict(x) for x in connection.execute(sql, params or {}).fetchall()]
        before = now()
        opening = query(PROOF_SQL)[0]
        after = now()
        clock_ok(opening, before, after)
        latest_saved_post = datetime.fromisoformat(p['latest_saved_post'])
        assert min(opening['snapshot_begin'], opening['db_wall'], before, after) > latest_saved_post
        phase = 'identity_only_queries'
        fields = query(FIELD_SQL, {'rids': RACES, 'cap': 28})
        ids = sorted({x['primary_reference_id'] for x in candidates})
        masters = query(MASTER_SQL, {'ids': sorted(set(ids) | {'nk:' + x for x in ids}), 'cap': 55})
        mappings = query(MAP_SQL, {'ids': ids, 'cap': 28})
        close_before = now()
        closing = query(PROOF_SQL)[0]
        close_after = now()
        clock_ok(closing, close_before, close_after)
        assert closing['snapshot_begin'] == opening['snapshot_begin']
        assert closing['db_wall'] >= opening['db_wall']
        save(output / 'raw-identity-snapshot.json', {
            'opening': opening, 'host_before': before, 'host_after': after,
            'closing': closing, 'close_host_before': close_before, 'close_host_after': close_after,
            'SQL': ledger, 'race_field_rows': fields, 'master_rows': masters, 'mapping_rows': mappings,
            'scope': 'current identity metadata only; no result/payout/feature query',
        })
        assert len(ledger) == 5 and len(fields) == 27 and len(masters) <= 54 and len(mappings) <= 27
        assert {(x['race_id'], x['horse_id'], x['horse_number']) for x in fields} == {
            (x['race_id'], x['stored_candidate_id'], x['horse_number']) for x in candidates}
        phase = 'wholefield_alias_qualification'
        qualified = aliases(candidates, fields, masters, mappings)
        result = {'status': 'CURRENT_IDENTITY_OBSERVED_NOT_BACKDATED', 'protocol_sha256': protocol_sha,
            'opening': opening, 'host_before': before, 'host_after': after,
            'closing': closing, 'close_host_before': close_before, 'close_host_after': close_after,
            'SQL': ledger, 'race_field_rows': fields, 'master_rows': masters, 'mapping_rows': mappings,
            'alias_observations': qualified,
            'approved_whole_races': sorted({x['race_id'] for x in qualified if x['whole_race_approved']}),
            'identity_observation_scope': 'current settlement identity only; not asserted available at prediction time',
            'name_policy': 'strict exact nonempty equality, stronger than existing normalized-name guard',
            'source_ids_or_forecast_ids_rewritten': False, 'result_or_payout_queries': 0,
            'DB_writes': 0, 'new_fits': 0, 'native_predictions': 0,
            'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}
    except Exception as error:
        result = {'status': 'STOP_IDENTITY_FIRST_FAILURE_NO_AUTOMATIC_RETRY',
            'error_class': type(error).__name__, 'fixed_phase': phase, 'SELECT_attempted': len(ledger),
            'raw_exception_or_credentials_saved': False, 'new_fits': 0, 'DB_writes': 0, 'can_adopt': False}
    finally:
        cleanup = {'rollback_attempted': False, 'rollback_error_class': None,
                   'close_attempted': False, 'close_error_class': None}
        if connection is not None:
            cleanup['rollback_attempted'] = True
            try:
                connection.rollback()
            except Exception as error:
                cleanup['rollback_error_class'] = type(error).__name__
            cleanup['close_attempted'] = True
            try:
                connection.close()
            except Exception as error:
                cleanup['close_error_class'] = type(error).__name__
    verify(inputs)
    for name, digest in runtime['files_sha256'].items():
        assert sha(name) == digest
    assert sha(args.protocol) == protocol_sha
    result['source_input_runtime_SHA_prepost_equal'] = True
    result['connection_cleanup'] = cleanup
    result['connection_rollback_and_close_completed'] = (
        cleanup['rollback_attempted'] and cleanup['close_attempted']
        and cleanup['rollback_error_class'] is None and cleanup['close_error_class'] is None)
    if result['status'] == 'CURRENT_IDENTITY_OBSERVED_NOT_BACKDATED' and not result['connection_rollback_and_close_completed']:
        result['status'] = 'STOP_IDENTITY_CLEANUP_FAILURE'
    save(output / 'identity.json', result)
    print(json.dumps({'status': result['status'], 'approved_whole_races': result.get('approved_whole_races', []),
        'SELECT_attempted': len(ledger), 'result_or_payout_queries': 0, 'DB_writes': 0, 'new_fits': 0}))
    return 0 if result['status'] == 'CURRENT_IDENTITY_OBSERVED_NOT_BACKDATED' else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_BEFORE_OR_AFTER_IDENTITY_SNAPSHOT', 'error_class': type(error).__name__,
            'raw_message_displayed': False, 'DB_writes': 0, 'can_adopt': False}))
        raise SystemExit(1)
