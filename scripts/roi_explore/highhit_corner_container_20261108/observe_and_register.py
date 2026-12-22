"""One metadata snapshot then seal a paired future QUALITY cohort; no income selector."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = 'scripts/roi_explore/highhit_forward_price_observation_20261108/run.py'
BASE_SHA = '73c63480607ebccdb1d8dd8eee9a73be76d763cf03e459f3824b44da1e2ce904'
NATIVE = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/native-first'
SEAL = NATIVE+'/forecast-seal.json'
SEAL_SHA = '4c40f065202d9783add1c9c12489a65c5f978b0e6fdea006d027b22c04ac522e'
NATIVE_AUDIT = 'artifacts/highhit-corner-container-independent-20261108/native-first/audit.json'
NATIVE_AUDIT_SHA = '87413c5017866173149ab1bb44699875738cb1b24b5cd7257f05c4af3b736d3e'
CAP = 'artifacts/highhit-forward-capture-20261108/coordinator-private/run-first'
OBS = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/post-prediction-observation-first'
OUT = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/quality-forward-registration-first'
CAP_MANIFEST_SHA = '3376a2d9c02b5fac1537b6c225c5d95daf26a8f30aebe3ee0937e6e78ff1404c'
PRESTART = {'scheduled', 'pending', 'not_started', 'pre_race', 'upcoming'}
FLAGS = {'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clock(value):
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(result, datetime) or result.tzinfo is None:
        raise ValueError('qualified-aware-clock-required')
    return result.astimezone(timezone.utc)


def classify(original, current, observed, ready, registration_time):
    """No price or target outcome enters eligibility; return a fixed first-held reason."""
    if current is None:
        return 'HELD', 'current_race_missing', False, []
    if 'race_status' not in current:
        raise ValueError('race-status-not-queried-is-not-NULL')
    if current.get('race_id') != original['race_id'] or str(current.get('race_date'))[:10] != '2026-11-08':
        return 'HELD', 'current_race_identity_or_date_changed', False, []
    status = current['race_status']
    if status is not None and not isinstance(status, str):
        return 'HELD', 'race_status_invalid_type', False, []
    status = '' if status is None else status.strip().lower()
    placeholder = status in {'', 'unknown'}
    if not placeholder and status not in PRESTART:
        return 'HELD', 'race_status_not_prestart', False, []
    if not observed['whole_scope_rows_complete']:
        return 'HELD', 'metadata_scope_incomplete', placeholder, []
    field = observed['field']
    if (not field['same_ID_number_status_multiset'] or not field['same_started_ID_number_status_multiset']
            or field['current_duplicate_horse_ID'] or field['current_duplicate_number']):
        return 'HELD', 'current_whole_field_changed', placeholder, []
    timing = observed['timing']
    lo, hi = clock(timing['conservative_window_begin']), clock(timing['conservative_window_end'])
    if lo <= ready:
        return 'HELD', 'observation_not_strictly_after_new_forecast', placeholder, []
    try:
        posts = [clock(original.get('post_time')), clock(timing.get('saved_post_time')), clock(current.get('post_time'))]
    except (TypeError, ValueError):
        return 'HELD', 'post_clock_missing_or_invalid', placeholder, []
    if hi >= min(posts):
        return 'HELD', 'at_or_after_at_least_one_post', placeholder, posts
    if min(posts)-registration_time < timedelta(seconds=30):
        return 'HELD', 'less_than_fixed30second_registration_buffer', placeholder, posts
    return 'QUALIFIED_SHADOW_QUALITY_ONLY', None, placeholder, posts


def flatten(payload):
    result = {}
    if len(payload['predictions']) != 36:
        raise ValueError('36-prediction-packets-required')
    for packet in payload['predictions']:
        sums = [0., 0., 0.]
        for row in packet['rows']:
            key = (packet['race_id'], row['horse_id'])
            values = [row[k] for k in ('p_win', 'p_top2', 'p_top3')]
            if (key in result or not all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                    or values[0] > values[1]+1e-10 or values[1] > values[2]+1e-10):
                raise ValueError('whole-field-prediction-heads')
            sums = [a+b for a, b in zip(sums, values, strict=True)]
            result[key] = row
        if any(abs(x-y) > 1e-8 for x, y in zip(sums, [1, 2, 3], strict=True)):
            raise ValueError('prediction-head-sums')
    if len(result) != 497:
        raise ValueError('497-prediction-heads-required')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    bindings = p['inputs_and_source_sha256']
    own = str(Path(__file__).resolve().relative_to(ROOT))
    required = [own, BASE, SEAL, NATIVE_AUDIT, NATIVE+'/predictions.json', CAP+'/predictions.json', CAP+'/first-snapshot.json', CAP+'/files-sha256.json']
    if any(name not in bindings or sha(ROOT/name) != bindings[name] for name in required):
        raise ValueError('cohort-inputs-not-bound')
    if bindings[BASE] != BASE_SHA or bindings[SEAL] != SEAL_SHA or bindings[NATIVE_AUDIT] != NATIVE_AUDIT_SHA:
        raise ValueError('fixed-source-and-prediction-proof-required')
    if p['output_root'] != OBS or (ROOT/OUT).exists():
        raise ValueError('exclusive-new-namespace-required')
    if bindings[CAP+'/files-sha256.json'] != CAP_MANIFEST_SHA:
        raise ValueError('original-capture-envelope-required')
    old_manifest = json.loads((ROOT/CAP/'files-sha256.json').read_text())
    for name in ['predictions.json', 'first-snapshot.json']:
        if old_manifest[name] != bindings[CAP+'/'+name]:
            raise ValueError('original-prediction-envelope-changed')
    seal = json.loads((ROOT/SEAL).read_text())
    if sha(ROOT/CAP/'first-snapshot.json') != seal['original_snapshot_sha256']:
        raise ValueError('native-original-snapshot-link-changed')
    if sha(ROOT/NATIVE/'predictions.json') != seal['predictions_sha256']:
        raise ValueError('sealed-new-predictions-changed')
    if json.loads((ROOT/NATIVE_AUDIT).read_text())['status'] != 'PASS_INDEPENDENT_RESTORED_CANDIDATE_NATIVE216_REPLAY':
        raise ValueError('native-audit-not-passed')
    ready = clock(seal['forecast_ready'])
    original = flatten(json.loads((ROOT/CAP/'predictions.json').read_text()))
    corrected = flatten(json.loads((ROOT/NATIVE/'predictions.json').read_text()))
    if set(original) != set(corrected) or any(original[k]['horse_number'] != corrected[k]['horse_number'] for k in original):
        raise ValueError('paired497-keys-or-numbers-changed')
    if datetime.now(timezone.utc) <= ready:
        raise ValueError('observation-must-follow-new-forecast')
    spec = importlib.util.spec_from_file_location('corner_future_existing_observer', ROOT/BASE)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    if not base.RACE_SQL.startswith('SELECT race_id,race_date,post_time,') or 'race_status' in base.RACE_SQL:
        raise ValueError('original-five-SELECT-shape-changed')
    base.RACE_SQL = base.RACE_SQL.replace('post_time,', 'post_time,race_status,', 1)
    base.OUTPUT = OBS
    code = base.main()
    if code:
        return code
    raw = json.loads((ROOT/OBS/'raw-price-snapshot.json').read_text())
    observation = json.loads((ROOT/OBS/'observation.json').read_text())
    targets = {t['race']['race_id']: t['race'] for t in json.loads((ROOT/CAP/'first-snapshot.json').read_text())['targets']}
    current = {r['race_id']: r for r in raw['current_races']}
    started = datetime.now(timezone.utc)
    dispositions, paired, all_posts = [], [], []
    for observed in observation['observations']:
        rid = observed['race_id']
        state, reason, placeholder, posts = classify(targets[rid], current.get(rid), observed, ready, started)
        dispositions.append({'race_id': rid, 'state': state, 'reason': reason,
            'current_status_queried': rid in current and 'race_status' in current[rid],
            'queried_status_is_placeholder': placeholder,
            'current_status': current.get(rid, {}).get('race_status'),
            'all_saved_current_posts': [x.isoformat() for x in posts]})
        if state != 'QUALIFIED_SHADOW_QUALITY_ONLY':
            continue
        all_posts.extend(posts)
        for key, old in original.items():
            if key[0] != rid:
                continue
            new = corrected[key]
            paired.append({'race_id': rid, 'horse_id': key[1], 'horse_number': old['horse_number'],
                **{'original_'+k: old[k] for k in ('p_win', 'p_top2', 'p_top3')},
                **{'restored_'+k: new[k] for k in ('p_win', 'p_top2', 'p_top3')}})
    if len(dispositions) != 36 or len({r['race_id'] for r in dispositions}) != 36:
        raise ValueError('all36-dispositions-required')
    output = ROOT/OUT
    output.mkdir(parents=True, exist_ok=False)
    descriptor = base.os.open(output.parent, base.os.O_RDONLY)
    try:
        base.os.fsync(descriptor)
    finally:
        base.os.close(descriptor)
    base.save(output/'registration-body.json', {'scope': 'PAIRED_SHADOW_QUALITY_FIXED0927_INPUTS_ONLY',
        'forecast_ready': ready.isoformat(), 'registration_begun_at': started.isoformat(),
        'registration_buffer_seconds': 30, 'dispositions': dispositions, 'paired_heads': paired,
        'source_protocol_sha256': protocol_sha, 'native_seal_sha256': SEAL_SHA,
        'observer_source_sha256': BASE_SHA,
        'observer_configuration_changes': ['OUTPUT', 'RACE_SQL:add_race_status_column_only'],
        'raw_observation_sha256': sha(ROOT/OBS/'raw-price-snapshot.json'),
        'original93_selection_and_admission_unchanged': True, 'new_income_EV_selection': False,
        'latest_weather_jockey_weight_context_not_rebuilt': True,
        'not_authenticated_actual_start_or_full_live_context': True, **FLAGS})
    body_completed = datetime.now(timezone.utc)
    before_posts = all(body_completed < post for post in all_posts)
    base.save(output/'registration-receipt.json', {'registration_body_sha256': sha(output/'registration-body.json'),
        'body_durable_completed_at': body_completed.isoformat(), 'body_saved_before_all_selected_posts': before_posts,
        'qualified_races': sum(x['state'] == 'QUALIFIED_SHADOW_QUALITY_ONLY' for x in dispositions),
        'paired_heads': len(paired), 'source_protocol_sha256': protocol_sha, **FLAGS})
    completed = datetime.now(timezone.utc)
    status = 'SEALED_BEFORE_ALL_QUALIFIED_POSTS' if before_posts and all(completed < post for post in all_posts) else 'HELD_REGISTRATION_COMPLETION_REACHED_POST'
    if not paired:
        status = 'SEALED_EMPTY_COHORT_NO_FORWARD_EVALUATION'
    if sha(args.protocol) != protocol_sha:
        raise ValueError('protocol-changed')
    base.save(output/'completion-check.json', {'status': status,
        'receipt_durable_completed_at': completed.isoformat(),
        'registration_receipt_sha256': sha(output/'registration-receipt.json'),
        'new_DB_metadata_SELECTs': 5, 'new_native_predictions': 0, 'new_fits': 0,
        'new_result_payout_queries': 0, 'new_income_policy': False, **FLAGS})
    print(json.dumps({'status': status, 'qualified_races': sum(x['state'] == 'QUALIFIED_SHADOW_QUALITY_ONLY' for x in dispositions),
                      'paired_heads': len(paired), 'new_income_policy': False, **FLAGS}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_FORWARD_QUALITY_REGISTRATION_NO_AUTOMATIC_RETRY',
            'error_class': type(error).__name__, 'raw_exception_or_credentials_displayed': False, **FLAGS}))
        raise SystemExit(1)
