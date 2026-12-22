"""One bounded current-quote observation; no results, payouts, features or decisions."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[3]
SOURCE = 'scripts/roi_explore/highhit_forward_price_observation_20261108/run.py'
PLAN = 'docs/plan/highhit-forward-price-observation-20261108.md'
CAPTURE = 'artifacts/highhit-forward-capture-20261108/coordinator-private/run-first'
FIRST = CAPTURE + '/first-snapshot.json'
SECOND = CAPTURE + '/second-snapshot.json'
MANIFEST = CAPTURE + '/files-sha256.json'
REGISTRATION = 'artifacts/highhit-forward-evaluation-20261108/registration-first.json'
AUDIT = 'artifacts/highhit-forward-capture-independent-20261108/coordinator-private/run-first/audit.json'
PROVIDER = 'scripts/roi_explore/highhit_pdf_official_provenance_readonly_20261108/launch.py'
PRODUCER = 'scripts/roi_explore/highhit_inventory_20261107.py'
REVIEW = 'artifacts/highhit-pdf-payout-fullfield-join-design-20261108/raw-producer-source-review.json'
GUARD = 'scripts/roi_explore/highhit_member_disagreement_20261108/runtime.py'
OUTPUT = 'artifacts/highhit-forward-price-observation-20261108/coordinator-private/run-first'
RECIPE = 'highhit_forward_current_price_observation_v1'
LIMITS = {'race_rows': 36, 'entry_rows': 649, 'provenance_rows': 72, 'SELECTs': 5,
          'connect_timeout_seconds': 5, 'statement_timeout_ms': 5000, 'clock_tolerance_seconds': 5}
PROOF_SQL = "SELECT transaction_timestamp() AS snapshot_begin,clock_timestamp() AS db_wall,current_setting('transaction_read_only') AS read_only,current_setting('transaction_isolation') AS isolation"
RACE_SQL = 'SELECT race_id,race_date,post_time,win_odds_official_at,win_odds_observed_at,place_odds_official_at,place_odds_observed_at,updated_at,COUNT(*) OVER() AS scoped_total FROM races WHERE race_id=ANY(%(rids)s) ORDER BY race_id LIMIT %(cap)s'
ENTRY_SQL = 'SELECT race_id,horse_id,horse_number,entry_status,odds,place_odds_low,place_odds_high,updated_at,COUNT(*) OVER() AS scoped_total FROM race_horses WHERE race_id=ANY(%(rids)s) ORDER BY race_id,horse_number,horse_id LIMIT %(cap)s'
PROVENANCE_SQL = "SELECT race_id,field_group,source,official_at,observed_at,ingestion_job_id,updated_at,COUNT(*) OVER() AS scoped_total FROM race_field_provenance WHERE race_id=ANY(%(rids)s) AND field_group IN ('win_odds','place_odds') ORDER BY race_id,field_group LIMIT %(cap)s"
FLAGS = {'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}


def require(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def path(name):
    p = Path(name)
    require(not p.is_absolute() and '..' not in p.parts, 'invalid_relative_path')
    p = (ROOT / p).resolve()
    require(p.is_relative_to(ROOT), 'path_leaves_ROOT')
    return p


def read(name):
    return json.loads(path(name).read_text())


def clock(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    require(isinstance(value, datetime) and value.tzinfo is not None, 'unqualified_clock')
    return value.astimezone(timezone.utc)


def now():
    return datetime.now(timezone.utc)


def encode(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    raise TypeError('unsupported_quote_metadata_type')


def save(filename, value):
    with Path(filename).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=encode, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(Path(filename).parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, path(filename))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def pool_cap(rows, cap):
    require(type(cap) is int and cap >= 0 and len(rows) <= cap, 'returned_row_cap')
    totals = {row['scoped_total'] for row in rows}
    require(not rows or len(totals) == 1, 'inconsistent_scoped_total')
    total = next(iter(totals)) if rows else 0
    require(type(total) is int and total >= len(rows), 'invalid_scoped_total')
    return {'returned_rows': len(rows), 'scoped_total': total,
            'complete': total == len(rows), 'overflow': total > cap}


def field_comparison(saved_entries, current_entries):
    def keys(rows, started=False):
        return sorted((r['horse_id'], r['horse_number'], r['entry_status']) for r in rows
                      if not started or r['entry_status'] == 'started')
    old, current = keys(saved_entries), keys(current_entries)
    return {'saved_rows': len(old), 'current_rows': len(current),
            'same_ID_number_status_multiset': old == current,
            'same_started_ID_number_status_multiset': keys(saved_entries, True) == keys(current_entries, True),
            'current_duplicate_horse_ID': len({r['horse_id'] for r in current_entries}) != len(current_entries),
            'current_duplicate_number': len({r['horse_number'] for r in current_entries}) != len(current_entries),
            'original_forecast_registration_selection_rewritten': False}


def timing(saved_post, current_post, db_open, db_close, host_before, host_after):
    lo, hi = min(clock(db_open), clock(host_before)), max(clock(db_close), clock(host_after))
    require(lo <= hi, 'reversed_observation_window')
    result = {'conservative_window_begin': lo, 'conservative_window_end': hi,
              'saved_post_time': saved_post, 'current_post_time': current_post}
    try:
        saved, current = clock(saved_post), clock(current_post)
    except (TypeError, ValueError):
        return {**result, 'phase': 'UNKNOWN_POST_TIME', 'minutes_remaining_saved': None,
                'minutes_remaining_current': None}
    earliest = min(saved, current)
    phase = ('BEFORE_BOTH_POSTS' if hi < earliest else
             'AT_OR_AFTER_AT_LEAST_ONE_POST' if lo >= earliest else 'WINDOW_CROSSES_AT_LEAST_ONE_POST')
    return {**result, 'phase': phase, 'seconds_remaining_saved_at_open': (saved-lo).total_seconds(),
            'seconds_remaining_saved_at_close': (saved-hi).total_seconds(),
            'seconds_remaining_current_at_open': (current-lo).total_seconds(),
            'seconds_remaining_current_at_close': (current-hi).total_seconds(),
            'minutes_remaining_saved': (saved-hi).total_seconds()/60,
            'minutes_remaining_current': (current-hi).total_seconds()/60}


def verify_clock(proof, before, after):
    require(proof['read_only'] == 'on' and proof['isolation'].lower() == 'repeatable read', 'not_read_only_RR')
    require(before <= after and before.timestamp()-5 <= clock(proof['db_wall']).timestamp() <= after.timestamp()+5,
            'DB_host_clock_mismatch')
    require(clock(proof['snapshot_begin']) <= clock(proof['db_wall']) + timedelta(seconds=5),
            'transaction_clock_in_future')


def pool_metadata(race, provenance, pool, observed_at):
    matches = [r for r in provenance if r['field_group'] == pool + '_odds']
    official, observed = race.get(pool+'_odds_official_at'), race.get(pool+'_odds_observed_at')
    exact = len(matches) == 1 and matches[0]['official_at'] == official and matches[0]['observed_at'] == observed
    result = {'race_official_effective_at': official, 'race_source_observed_at': observed,
              'declared_source_HTTP_fetch_time': matches[0]['observed_at'] if len(matches) == 1 else None,
              'DB_snapshot_fetched_at': observed_at, 'raw_provenance_rows': matches,
              'provenance_count': len(matches), 'race_provenance_clock_exact': exact,
              'missing_official_clock_not_backfilled': official is None,
              'declared_metadata_only': True,
              'current_price_values_authenticated_to_provenance': False,
              'value_to_source_link': 'UNPROVEN_NO_QUOTE_PAYLOAD_OR_VALUE_HASH_IN_THIS_SNAPSHOT'}
    try:
        off, obs, fetched = clock(official), clock(observed), clock(observed_at)
        result.update({'source_quote_age_seconds': (fetched-obs).total_seconds(),
                       'official_age_seconds': (fetched-off).total_seconds(),
                       'clocks_ordered_official_le_source_observed_le_DBfetch': off <= obs <= fetched})
    except (TypeError, ValueError):
        result.update({'source_quote_age_seconds': None, 'official_age_seconds': None,
                       'clocks_ordered_official_le_source_observed_le_DBfetch': False})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    p = json.loads(args.protocol.read_bytes())
    require(set(p) == {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'output_root', 'limits'} and
            p['recipe'] == RECIPE and p['limits'] == LIMITS and p['output_root'] == OUTPUT, 'fixed_protocol')
    require(sys.flags.optimize == 0 and Path(sys.prefix).resolve() == (ROOT/'training/.venv').resolve(), 'interpreter')
    bindings = p['inputs_and_source_sha256']
    for name in [SOURCE, PLAN, FIRST, SECOND, MANIFEST, REGISTRATION, AUDIT, GUARD, PROVIDER, PRODUCER, REVIEW,
                 p['runtime_path'], 'db/src/horseracing_db/models/core.py',
                 'db/src/horseracing_db/models/provenance.py']:
        require(name in bindings and sha(path(name)) == bindings[name], 'missing_or_changed_input')
    guard = module('quote_current_runtime_guard', GUARD)
    before_runtime = guard.verify(p)
    require(sha(args.protocol) == protocol_sha, 'protocol_changed')
    manifest = read(MANIFEST)
    require(manifest['first-snapshot.json'] == bindings[FIRST] and manifest['second-snapshot.json'] == bindings[SECOND],
            'capture_manifest_changed')
    require(read(AUDIT)['status'] == 'PASS_CURRENT_FIXED_RUNTIME_FULL_REPLAY_OF_TODAY_CAPTURE',
            'capture_full_audit_missing')
    first, second = read(FIRST), read(SECOND)
    targets = {r['race']['race_id']: r for r in first['targets']}
    saved = {r['race_id']: r for r in second['records']}
    require(len(targets) == len(first['targets']) == len(saved) == len(second['records']) == 36 and
            set(targets) == set(saved), 'fixed_36_target_scope')
    saved = {rid: {'post_time': r['race']['post_time'], 'first_post_time': targets[rid]['race']['post_time'],
                   'entries': [{k: e[k] for k in ('horse_id', 'horse_number', 'entry_status')} for e in r['entries']]}
             for rid, r in saved.items()}
    del first, second, targets
    output = path(OUTPUT)
    require(not output.exists(), 'output_already_exists')
    output.mkdir(parents=True, mode=0o700)
    connection, ledger, phase = None, [], 'reviewed_provider'
    packet = {'saved_capture_identity': saved, 'current_races': [], 'current_entries': [], 'current_provenance': [],
              'SQL': ledger, 'source_protocol_sha256': protocol_sha}
    result = None
    try:
        provider = module('quote_safe_secret_provider', PROVIDER)
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
        from psycopg.rows import dict_row
        guard.verify(p)
        review = read(REVIEW)
        require(review['source_path'] == PRODUCER and review['source_sha256'] == bindings[PRODUCER], 'producer_review')
        secret = provider.select_literal(path(PRODUCER).read_bytes(), bindings[PRODUCER])
        url = provider.encoded_child_url(secret, conninfo_to_dict)
        del secret
        phase = 'read_only_connection'
        connection = psycopg.connect(url, row_factory=dict_row, connect_timeout=5,
            options='-c default_transaction_read_only=on -c statement_timeout=5000')
        del url
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        def query(sql, params=None):
            item = {'host_before': now(), 'statement': sql, 'parameters': params or {}}
            ledger.append(item)
            rows = [dict(r) for r in connection.execute(sql, params or {}).fetchall()]
            item['host_after'] = now()
            return rows
        phase = 'five_metadata_SELECTs'
        packet['opening'] = query(PROOF_SQL)[0]
        rids = sorted(saved)
        packet['current_races'] = query(RACE_SQL, {'rids': rids, 'cap': 36})
        packet['current_entries'] = query(ENTRY_SQL, {'rids': rids, 'cap': 649})
        packet['current_provenance'] = query(PROVENANCE_SQL, {'rids': rids, 'cap': 72})
        packet['closing'] = query(PROOF_SQL)[0]
        phase = 'raw_packet_seal'
        save(output/'raw-price-snapshot.json', packet)
        phase = 'observation_metadata'
        opening, closing = packet['opening'], packet['closing']
        verify_clock(opening, ledger[0]['host_before'], ledger[0]['host_after'])
        verify_clock(closing, ledger[-1]['host_before'], ledger[-1]['host_after'])
        require(opening['snapshot_begin'] == closing['snapshot_begin'] and closing['db_wall'] >= opening['db_wall'],
                'transaction_clock_changed')
        caps = {name: pool_cap(packet[name], cap) for name, cap in
                [('current_races', 36), ('current_entries', 649), ('current_provenance', 72)]}
        require(len(ledger) == 5 and all(r['race_id'] in saved for name in caps for r in packet[name]), 'query_scope')
        races = {r['race_id']: r for r in packet['current_races']}
        observations = []
        for rid in rids:
            race = races.get(rid, {})
            entries = [e for e in packet['current_entries'] if e['race_id'] == rid]
            provenance = [e for e in packet['current_provenance'] if e['race_id'] == rid]
            observations.append({'race_id': rid, 'saved_first_post_time': saved[rid]['first_post_time'],
                'current_race_present': rid in races,
                'timing': timing(saved[rid]['post_time'], race.get('post_time'), opening['db_wall'], closing['db_wall'],
                                 ledger[0]['host_before'], ledger[-1]['host_after']),
                'field': field_comparison(saved[rid]['entries'], entries),
                'current_price_entries': entries,
                'price_pools': {pool: pool_metadata(race, provenance, pool, closing['db_wall']) for pool in ('win', 'place')},
                'whole_scope_rows_complete': all(v['complete'] for v in caps.values())})
        result = {'status': 'OBSERVED_CURRENT_DB_QUOTES_NOT_DECISION_OR_SETTLEMENT',
                  'scope_caps': caps, 'observations': observations, 'raw_snapshot_sha256': sha(output/'raw-price-snapshot.json'),
                  'all_races_present': set(races) == set(saved),
                  'source_HTTP_prices_refetched': False, 'post_prices_backdated_to_morning': False,
                  'price_provenance_tier': 'RAW_DB_OBSERVATION_DECLARED_METADATA_ONLY_VALUE_LINK_UNPROVEN',
                  'post_time_scope': 'saved_and_current_scheduled_DB_post_times_not_authenticated_actual_starts',
                  'source_protocol_sha256': protocol_sha, 'runtime_before': before_runtime,
                  'new_fits': 0, 'native_predictions': 0, 'result_payout_feature_queries': 0, 'DB_writes': 0, **FLAGS}
    except Exception as error:
        result = {'status': 'STOP_PRICE_OBSERVATION_FIRST_FAILURE_NO_AUTOMATIC_RETRY',
                  'error_class': type(error).__name__, 'fixed_phase': phase,
                  'SELECT_attempted': len(ledger), 'raw_exception_or_secret_saved': False,
                  'new_fits': 0, 'native_predictions': 0, 'result_payout_feature_queries': 0, 'DB_writes': 0, **FLAGS}
        if not (output/'raw-price-snapshot.json').exists():
            save(output/'raw-price-snapshot.json', packet)
    finally:
        cleanup = {'rollback_attempted': False, 'rollback_error_class': None,
                   'close_attempted': False, 'close_error_class': None}
        if connection is not None:
            for action in ('rollback', 'close'):
                cleanup[action+'_attempted'] = True
                try:
                    getattr(connection, action)()
                except Exception as error:
                    cleanup[action+'_error_class'] = type(error).__name__
    result['connection_cleanup'] = cleanup
    if result['status'].startswith('OBSERVED') and (not cleanup['rollback_attempted'] or not cleanup['close_attempted'] or
            cleanup['rollback_error_class'] is not None or cleanup['close_error_class'] is not None):
        result['status'] = 'STOP_PRICE_OBSERVATION_CLEANUP_FAILURE'
    try:
        result['runtime_after'] = guard.verify(p)
        require(sha(args.protocol) == protocol_sha, 'protocol_changed')
        result['source_input_runtime_SHA_prepost_equal'] = True
    except Exception as error:
        result.update({'status': 'STOP_PRICE_OBSERVATION_POST_GUARD', 'error_class': type(error).__name__,
                       'fixed_phase': 'post_freeze',
                       'source_input_runtime_SHA_prepost_equal': False})
    save(output/'observation.json', result)
    print(json.dumps({'status': result['status'], 'target_races': 36, 'SELECT_attempted': len(ledger),
                      'new_fits': 0, 'native_predictions': 0, 'result_payout_feature_queries': 0, **FLAGS}))
    return 0 if result['status'].startswith('OBSERVED') else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_PRICE_OBSERVATION_METADATA_GUARD', 'error_class': type(error).__name__,
                          'raw_exception_or_secret_displayed': False, **FLAGS}))
        raise SystemExit(1)
