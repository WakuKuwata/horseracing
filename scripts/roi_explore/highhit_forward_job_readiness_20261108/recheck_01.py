"""One bounded read-only view of existing scoped jobs; never starts or polls a worker."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = 'scripts/roi_explore/highhit_forward_job_readiness_20261108/run.py'
PLAN = 'docs/plan/highhit-forward-job-readiness-20261108.md'
OBSERVER = 'scripts/roi_explore/highhit_forward_price_observation_20261108/run.py'
OBSERVER_SHA = '73c63480607ebccdb1d8dd8eee9a73be76d763cf03e459f3824b44da1e2ce904'
OUTPUT = 'artifacts/highhit-forward-job-readiness-20261108/run-recheck-01'
RECIPE = 'highhit_forward_scoped_job_metadata_v1'
DAY = '2026-11-08'
JOB_SQL = """SELECT ingestion_job_id,source,job_type,scope,scope_value,status,
created_at,started_at,completed_at,processed_rows,skipped_rows,error_count,
COUNT(*) OVER() AS scoped_total FROM ingestion_jobs
WHERE (scope='race' AND scope_value=ANY(%(rids)s))
OR (scope IN ('day','date') AND scope_value=%(day)s)
ORDER BY created_at DESC,ingestion_job_id DESC LIMIT %(cap)s"""
LIMITS = {'SELECTs': 3, 'SETs': 1, 'job_rows': 200,
          'connect_timeout_seconds': 5, 'statement_timeout_ms': 5000}


def scope_allowed(row, rids):
    return ((row['scope'] == 'race' and row['scope_value'] in rids)
            or (row['scope'] in ('day', 'date') and row['scope_value'] == DAY))


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = args.protocol.read_bytes()
    protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    del protocol_bytes
    bindings = protocol['inputs_and_source_sha256']
    if bindings.get(OBSERVER) != OBSERVER_SHA:
        raise ValueError('fixed_pure_observer_helper_required')
    if hashlib.sha256((ROOT / OBSERVER).read_bytes()).hexdigest() != OBSERVER_SHA:
        raise ValueError('observer_source_changed')
    o = module('scoped_jobs_pure_observer_helpers', OBSERVER)
    o.require(o.sha(args.protocol) == protocol_sha, 'protocol_changed_before_guard')
    o.require(set(protocol) == {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'output_root', 'limits'}
              and protocol['recipe'] == RECIPE and protocol['output_root'] == OUTPUT
              and protocol['limits'] == LIMITS, 'fixed_job_metadata_protocol')
    o.require(sys.flags.dont_write_bytecode, 'python_minus_B_required')
    required = [SOURCE, PLAN, OBSERVER, o.GUARD, o.PROVIDER, o.PRODUCER, o.REVIEW,
                o.FIRST, o.MANIFEST, protocol['runtime_path'],
                'db/src/horseracing_db/models/ingestion.py',
                'ops/src/horseracing_ops/enqueue.py', 'ops/src/horseracing_ops/__init__.py']
    o.require(all(name in bindings and o.sha(o.path(name)) == bindings[name] for name in required),
              'all_job_scope_source_inputs_bound')
    guard = module('scoped_jobs_runtime_guard', o.GUARD)
    before = guard.verify(protocol)
    o.require(bindings[o.MANIFEST] == '3376a2d9c02b5fac1537b6c225c5d95daf26a8f30aebe3ee0937e6e78ff1404c'
              and o.read(o.MANIFEST)['first-snapshot.json'] == bindings[o.FIRST], 'fixed_capture_scope_envelope')
    targets = o.read(o.FIRST)['targets']
    rids = sorted(row['race']['race_id'] for row in targets)
    o.require(len(rids) == len(set(rids)) == 36 and all(len(r) == 12 and r.isdigit() for r in rids),
              'original36_race_scope')
    output = ROOT / OUTPUT
    o.require(not output.exists(), 'exclusive_job_metadata_output')
    output.mkdir(parents=True, mode=0o700)
    ledger, connection = [], None
    packet = {'race_ids': rids, 'day': DAY, 'SQL': ledger, 'jobs': [],
              'source_protocol_sha256': protocol_sha, 'SET_attempted': 0}
    result = None
    phase = 'reviewed_memory_only_provider'
    try:
        provider = module('scoped_jobs_safe_provider', o.PROVIDER)
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
        from psycopg.rows import dict_row
        guard.verify(protocol)
        review = o.read(o.REVIEW)
        o.require(review['source_path'] == o.PRODUCER and review['source_sha256'] == bindings[o.PRODUCER],
                  'reviewed_secret_source')
        secret = provider.select_literal(o.path(o.PRODUCER).read_bytes(), bindings[o.PRODUCER])
        url = provider.encoded_child_url(secret, conninfo_to_dict)
        del secret
        phase = 'read_only_connection'
        connection = psycopg.connect(url, row_factory=dict_row, connect_timeout=5,
            options='-c default_transaction_read_only=on -c statement_timeout=5000')
        del url
        packet['SET_attempted'] = 1
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')

        def query(sql, params=None):
            item = {'host_before': o.now(), 'statement': sql, 'parameters': params or {}}
            ledger.append(item)
            rows = [dict(row) for row in connection.execute(sql, params or {}).fetchall()]
            item['host_after'] = o.now()
            return rows

        phase = 'three_metadata_SELECTs'
        packet['opening'] = query(o.PROOF_SQL)[0]
        packet['jobs'] = query(JOB_SQL, {'rids': rids, 'day': DAY, 'cap': 200})
        packet['closing'] = query(o.PROOF_SQL)[0]
        o.save(output / 'raw-job-snapshot.json', packet)
        for proof, item in [(packet['opening'], ledger[0]), (packet['closing'], ledger[-1])]:
            o.verify_clock(proof, item['host_before'], item['host_after'])
        o.require(packet['opening']['snapshot_begin'] == packet['closing']['snapshot_begin']
                  and packet['closing']['db_wall'] >= packet['opening']['db_wall'], 'same_monotone_snapshot')
        jobs = packet['jobs']
        cap = o.pool_cap(jobs, 200)
        o.require(all(scope_allowed(row, set(rids)) for row in jobs)
                  and len({row['ingestion_job_id'] for row in jobs}) == len(jobs), 'scoped_unique_job_rows')
        result = {'status': 'OBSERVED_SCOPED_JOB_METADATA_ONLY', 'scope_cap': cap,
                  'returned_status_counts': dict(Counter(row['status'] for row in jobs)),
                  'returned_job_type_counts': dict(Counter(row['job_type'] or '<null>' for row in jobs)),
                  'asof_DB_utc': packet['opening']['snapshot_begin'], 'source_protocol_sha256': protocol_sha,
                  'raw_snapshot_sha256': o.sha(output / 'raw-job-snapshot.json'), 'runtime_before': before,
                  'no_match_means_global_no_jobs': False, 'DB_running_row_proves_live_worker': False,
                  'job_completion_proves_fullfield_settlement': False,
                  'result_payout_odds_label_feature_queries': 0, 'jobs_started_or_restarted': 0,
                  'HTTP_native_fit_DBwrite_failed_producer_reruns': 0, **o.FLAGS}
    except Exception as error:
        result = {'status': 'STOP_JOB_METADATA_FIRST_FAILURE_NO_AUTOMATIC_RETRY',
                  'error_class': type(error).__name__, 'fixed_phase': phase,
                  'raw_exception_or_secret_saved': False, **o.FLAGS}
        if not (output / 'raw-job-snapshot.json').exists():
            o.save(output / 'raw-job-snapshot.json', packet)
    finally:
        cleanup = {}
        for action in ('rollback', 'close'):
            cleanup[action + '_attempted'] = connection is not None
            cleanup[action + '_error_class'] = None
            if connection is not None:
                try:
                    getattr(connection, action)()
                except Exception as error:
                    cleanup[action + '_error_class'] = type(error).__name__
    result['connection_cleanup'] = cleanup
    if result['status'].startswith('OBSERVED') and any(cleanup[k] is not v for k, v in
            [('rollback_attempted', True), ('close_attempted', True),
             ('rollback_error_class', None), ('close_error_class', None)]):
        result['status'] = 'STOP_JOB_METADATA_CLEANUP_FAILURE'
    try:
        result['runtime_after'] = guard.verify(protocol)
        o.require(o.sha(args.protocol) == protocol_sha, 'protocol_unchanged')
        result['source_runtime_SHA_prepost_equal'] = True
    except Exception as error:
        result.update({'status': 'STOP_JOB_METADATA_POST_GUARD', 'error_class': type(error).__name__})
    result['SELECT_attempted'] = len(ledger)
    o.save(output / 'observation.json', result)
    print(json.dumps({'status': result['status'], 'SELECT_attempted': len(ledger),
                      'job_rows': len(packet['jobs']), **o.FLAGS}))
    return 0 if result['status'].startswith('OBSERVED') else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_JOB_METADATA_GUARD', 'error_class': type(error).__name__,
                          'raw_exception_or_secret_saved': False}))
        raise SystemExit(1)
