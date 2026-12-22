"""One new as-of DB-only settlement snapshot of the same immutable 93 selections.

Never adds snapshots together or replaces the prior primary-page supplement.
No native inference, fitting, HTTP, new policy, registration or quote-based selector.
"""
# ruff: noqa: E402 -- limit scientific imports to one numerical thread.
from __future__ import annotations

import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[3]
SOURCE = 'scripts/roi_explore/highhit_forward_db_refresh_20261108/run.py'
OLD = 'scripts/roi_explore/highhit_forward_evaluation_20261108/run.py'
OLD_SHA = '764c96193404e220810a952d97748fffb0b5a03f3b4bf9389d804836ae5ead78'
PROVIDER = 'scripts/roi_explore/highhit_pdf_official_provenance_readonly_20261108/launch.py'
PRODUCER = 'scripts/roi_explore/highhit_inventory_20261107.py'
REVIEW = 'artifacts/highhit-pdf-payout-fullfield-join-design-20261108/raw-producer-source-review.json'
OUTPUT = 'artifacts/highhit-forward-db-refresh-20261108/coordinator-private/run-first'
RECIPE = 'highhit_forward_db_refresh_v1'
FLAGS = {'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def temporary_database_url(value):
    missing = object()
    original = os.environ.get('DATABASE_URL', missing)
    try:
        os.environ['DATABASE_URL'] = value
        yield
    finally:
        if original is missing:
            os.environ.pop('DATABASE_URL', None)
        else:
            os.environ['DATABASE_URL'] = original


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    old = load('refresh_existing_preliminary_library', OLD)
    protocol_sha = old.base.sha(args.protocol)
    p = old.read(args.protocol)
    if old.base.sha(args.protocol) != protocol_sha:
        raise ValueError('protocol_changed')
    if (set(p) != {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'bootstrap', 'output_root'}
            or p['recipe'] != RECIPE or p['bootstrap'] != old.BOOTSTRAP or p['output_root'] != OUTPUT):
        raise ValueError('fixed_refresh_protocol_required')
    bindings = p['inputs_and_source_sha256']
    if bindings.get(OLD) != OLD_SHA or any(n not in bindings for n in (SOURCE, PROVIDER, PRODUCER, REVIEW)):
        raise ValueError('refresh_or_legacy_sources_not_bound')
    old.verify_bindings(p)
    old.verify_current_runtime(p)
    output = (ROOT / OUTPUT).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError('new_fixed_snapshot_output_required')
    forecasts, targets, _ = old.verified_capture(old.REGISTRATION, old.CAPTURE, p)
    selected = old.select_bets(forecasts)
    original = old.verify_presealed_selection(old.REGISTRATION, old.CAPTURE, p, forecasts, selected, targets)
    if len(selected) != 93:
        raise ValueError('immutable_selected_93_keys_required')
    output.mkdir(parents=True, mode=0o700)
    phase, SQL_attempted = 'memory_only_provider', 0
    try:
        provider = load('refresh_safe_secret_provider', PROVIDER)
        from psycopg.conninfo import conninfo_to_dict
        review = old.read(ROOT / REVIEW)
        if review['source_path'] != PRODUCER or review['source_sha256'] != bindings[PRODUCER]:
            raise ValueError('reviewed_producer_required')
        old.verify_current_runtime(p)
        old.publish_frame(output/'selection-reproduced-before-db.parquet', old.preliminary_frame(selected))
        receipt = old.publish(output/'reproduction-receipt.json', {
            **original, 'not_a_new_forward_registration': True, 'same_selection_keys': 93,
            'selected_reproduction_sha256': old.base.sha(output/'selection-reproduced-before-db.parquet')})
        secret = provider.select_literal((ROOT / PRODUCER).read_bytes(), bindings[PRODUCER])
        url = provider.encoded_child_url(secret, conninfo_to_dict)
        del secret
        phase = 'fetch_after_current_and_saved_posts'
        with temporary_database_url(url):
            del url
            SQL_attempted = None
            evidence = old.fetch_evidence(targets)
        SQL_attempted = len(evidence['sql'])
        # This is a later standalone DB snapshot; no old evidence is mutated/added.
        evidence.update({'original_preselection': original, 'reproduction_receipt': receipt,
                         'evidence_tier': old.EVIDENCE_TIER, 'snapshot_is_not_additive_to_prior_snapshots': True})
        old.publish(output/'raw-outcome-evidence.json', evidence)
        if evidence['sql'] and old.C.aware(receipt['completed_at']) > old.C.aware(evidence['sql'][0]['at']):
            raise ValueError('DB_read_preceded_saved_reproduction')
        phase = 'DB_internal_consistency_accounting'
        summary, outcomes, bets, daily = old.evaluate(forecasts, selected, evidence, **old.BOOTSTRAP)
        if not selected[['policy', *old.KEYS]].equals(bets[['policy', *old.KEYS]]):
            raise ValueError('immutable_selection_changed')
        if not summary['single_day_diagnostic'] or any(row['intervals'] is not None for row in summary['policies']):
            raise ValueError('single_day_must_not_have_CI')
        for item in [summary, *summary['policies'], *summary['decisions']]:
            item.update({**FLAGS, 'evidence_tier': old.EVIDENCE_TIER, 'published_positive_completeness_verified': False})
        summary.update({'status': 'DB_PRELIMINARY_NEW_ASOF_SNAPSHOT', **original,
            'source_protocol_sha256': protocol_sha, 'raw_evidence_sha256': old.base.sha(output/'raw-outcome-evidence.json'),
            'SQL_attempted_all_commands': SQL_attempted, 'selection_unchanged_after_outcomes': True,
            'DATABASE_URL_environment_restored': True,
            'snapshot_is_not_additive_to_prior_snapshots': True, 'prior_DB_and_primary_supplement_unchanged': True,
            'quality_and_legacy_official_columns_scope': 'DB internal consistency only; not authenticated public settlement',
            'new_fits': 0, 'native_predictions': 0, 'DB_writes': 0, 'HTTP_requests': 0})
        for name, frame in [('outcomes.parquet', outcomes), ('policy-bets.parquet', bets), ('policy-days.parquet', daily)]:
            old.publish_frame(output/name, old.preliminary_frame(frame))
        phase = 'post_freeze_verification'
        repeated, repeated_targets, _ = old.verified_capture(old.REGISTRATION, old.CAPTURE, p)
        if not repeated.equals(forecasts) or targets != repeated_targets:
            raise ValueError('immutable_capture_changed')
        old.verify_presealed_selection(old.REGISTRATION, old.CAPTURE, p, repeated, selected, repeated_targets)
        old.verify_current_runtime(p)
        if old.base.sha(args.protocol) != protocol_sha:
            raise ValueError('protocol_changed')
        old.publish(output/'summary.json', summary)
        old.publish(output/'files-sha256.json', {f.name: old.base.sha(f) for f in sorted(output.iterdir()) if f.is_file()})
        print(json.dumps({'status': summary['status'], 'planned_races': summary['planned_races'],
                          'result_states': summary['result_states'], 'new_fits': 0, **FLAGS}))
        return 0
    except Exception as error:
        result = {'status': 'STOP_DB_REFRESH_FIRST_FAILURE_NO_AUTOMATIC_RETRY', 'error_class': type(error).__name__,
                  'fixed_phase': phase, 'SQL_attempted_all_commands': SQL_attempted,
                  'SQL_attempt_count_unknown_if_fetch_raised': SQL_attempted is None,
                  'library_connection_cleanup_when_fetch_raises': 'UNKNOWN_NOT_ASSERTED_COMPLETED',
                  'raw_exception_or_credentials_saved': False, 'new_fits': 0, 'native_predictions': 0, **FLAGS}
        old.publish(output/'failure-first.json', result)
        print(json.dumps(result))
        return 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_DB_REFRESH_METADATA_GUARD', 'error_class': type(error).__name__,
                          'raw_exception_or_credentials_displayed': False, 'new_fits': 0, **FLAGS}))
        raise SystemExit(1)
