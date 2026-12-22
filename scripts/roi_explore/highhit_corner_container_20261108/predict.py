"""Exactly 216 candidate native predictions using independently restored inputs."""
# ruff: noqa: E402
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa

import features as F

ROOT, CAP, FROZEN, BUNDLE = F.ROOT, F.CAP, F.FROZEN, F.BUNDLE
INPUT = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/features-first'
AUDIT = 'artifacts/highhit-corner-container-independent-20261108/run-first/audit.json'
OUTPUT = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/native-first'
FEATURE_SHA = 'f0ee3dc607b4c644a3ad07f5fea9d228d56351d2d1e4afc141d56fc2f3d35f55'
AUDIT_SHA = '06bb6a56d42769ee7dbbe7831fbe8cd41e79db89bf1a9e478faca4342aada161'
CAP_MANIFEST_SHA = '3376a2d9c02b5fac1537b6c225c5d95daf26a8f30aebe3ee0937e6e78ff1404c'
MEMBERS = ['joint-42', 'joint-43', 'joint-44', 'anchor-42', 'anchor-43', 'anchor-44']
LIMITS = {'candidate_native_predictions': 216, 'control_native_predictions': 0,
          'new_fits': 0, 'feature_builds': 0, 'threads': 1}
NATIVE_ATTEMPTED = NATIVE_COMPLETED = 0
PHASE = 'fixed-input-and-runtime'
CODEC = []


def now():
    return datetime.now(timezone.utc).isoformat()


def save_encoded(path, frame, race_id, member_id):
    """Only the existing empty all-NA going/weather category codec exception."""
    with path.open('xb') as stream:
        frame.to_parquet(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    F.fsync_dir(path.parent)
    restored = pd.read_parquet(path)
    if list(restored.columns) != list(frame.columns) or not restored.index.equals(frame.index):
        raise ValueError('encoded-readback-identity')
    patched = restored.copy()
    for col in frame:
        try:
            pd.testing.assert_series_equal(restored[col], frame[col], check_exact=True)
        except AssertionError:
            x, y = restored[col], frame[col]
            if (col not in {'going', 'weather'} or not isinstance(x.dtype, pd.CategoricalDtype)
                    or not isinstance(y.dtype, pd.CategoricalDtype) or len(x.cat.categories) != 0
                    or len(y.cat.categories) != 0 or x.cat.ordered != y.cat.ordered
                    or not x.isna().all() or not y.isna().all()
                    or not x.cat.codes.eq(-1).all() or not y.cat.codes.eq(-1).all()):
                raise
            np.testing.assert_array_equal(x.cat.codes.to_numpy(), y.cat.codes.to_numpy(), strict=True)
            patched[col] = x.cat.set_categories(y.cat.categories)
            CODEC.append({'race_id': race_id, 'member_id': member_id, 'column': col,
                          'saved_categories_dtype': str(x.cat.categories.dtype),
                          'in_memory_categories_dtype': str(y.cat.categories.dtype),
                          'all_NA_codes_minus_one_and_order_unchanged': True})
    pd.testing.assert_frame_equal(patched, frame, check_exact=True)


def validate_heads(rows):
    values = np.array([[r['p_win'], r['p_top2'], r['p_top3']] for r in rows])
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
            or (np.diff(values, axis=1) < -1e-10).any()
            or not np.allclose(values.sum(axis=0), [1, 2, 3], rtol=0, atol=1e-8)):
        raise ValueError('fixed-three-head-domain')


def main():
    global PHASE, NATIVE_ATTEMPTED, NATIVE_COMPLETED
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    spec = importlib.util.spec_from_file_location('corner_native_runtime', ROOT/F.RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    protocol_sha = runtime.sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    if (set(p) != {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'limits', 'output_root'}
            or p['recipe'] != 'highhit_corner_container_native_v1' or p['limits'] != LIMITS
            or p['output_root'] != OUTPUT):
        raise ValueError('fixed-native-protocol')
    bindings = p['inputs_and_source_sha256']
    feature_path = INPUT+'/features-restored-preweight.parquet'
    if bindings.get(feature_path) != FEATURE_SHA or bindings.get(AUDIT) != AUDIT_SHA:
        raise ValueError('independently-passed-feature-input-required')
    required = [str(Path(__file__).resolve().relative_to(ROOT)),
                str(Path(F.__file__).resolve().relative_to(ROOT)), F.RUNTIME,
                feature_path, AUDIT, BUNDLE, CAP+'/first-snapshot.json',
                CAP+'/actual-model-recipe.json', CAP+'/model-copy-receipt.json',
                CAP+'/files-sha256.json', CAP+'/raw-race_horses.parquet', CAP+'/raw-races.parquet']
    if bindings.get(CAP+'/files-sha256.json') != CAP_MANIFEST_SHA:
        raise ValueError('pinned-original-capture-manifest-required')
    for name in required:
        if name not in bindings or runtime.sha(ROOT/name) != bindings[name]:
            raise ValueError('required-native-input-not-bound')
    original_files = json.loads((ROOT/CAP/'files-sha256.json').read_text())
    original_snapshot = json.loads((ROOT/CAP/'first-snapshot.json').read_text())
    required_cap = [name for name in required if name.startswith(CAP+'/')]
    required_cap += [CAP+'/history-'+t['race']['race_id']+'.parquet' for t in original_snapshot['targets']]
    mirror = json.loads((ROOT/CAP/'model-copy-receipt.json').read_text())
    for receipt in mirror['files'].values():
        path = Path(receipt['copy']).resolve()
        if not path.is_relative_to(ROOT/CAP/'frozen-model-repo'):
            raise ValueError('model-copy-outside-original-mirror')
        name = str(path.relative_to(ROOT))
        if bindings.get(name) != receipt['sha256']:
            raise ValueError('all-original-model-copy-files-required')
        required_cap.append(name)
    for name in required_cap:
        if name == CAP+'/files-sha256.json':
            continue
        expected = original_files.get(str(Path(name).relative_to(CAP)))
        if expected is None or bindings.get(name) != expected or runtime.sha(ROOT/name) != expected:
            raise ValueError('original-capture-input-envelope-mismatch')
    if mirror['files']['artifacts/model_versions/mix-129-nj6/bundle.json']['sha256'] != bindings[BUNDLE]:
        raise ValueError('bundle-not-linked-to-original-copy-envelope')
    before = runtime.verify(p)
    audit = json.loads((ROOT/AUDIT).read_text())
    if audit['status'] != 'PASS_INDEPENDENT_CORNER_CONTAINER_FEATURE_GATE_ONLY':
        raise ValueError('feature-audit-not-passed')
    out = ROOT/OUTPUT
    out.mkdir(parents=True, exist_ok=False)
    F.fsync_dir(out.parent)
    F.fsync_dir(out.parent.parent)
    F.save(out/'runtime-before.json', before)
    for package in ('features', 'training', 'serving', 'eval', 'db'):
        sys.path.insert(0, str(ROOT/FROZEN/package/'src'))
    from horseracing_serving.mixture_model import (
        load_mixture_bundle, prepare_race_inputs, predict_base, average_for_profile,
        coefficient_year_offset, profile_members)
    from horseracing_serving.mixture_correction import build_correction_inputs, correct_member_predictions
    from horseracing_serving.mixture_serving import history_for, assert_history_matches_features
    from horseracing_eval.stage_discount import StageDiscount
    from horseracing_training.predictor import assemble_predictions
    F.verify_frozen_origins()
    runtime.verify(p)
    PHASE = 'model-envelope-history-and-field-preflight'
    matrix = pd.read_parquet(ROOT/feature_path)
    snapshot = json.loads((ROOT/CAP/'first-snapshot.json').read_text())
    recipe = json.loads((ROOT/CAP/'actual-model-recipe.json').read_text())
    stage = recipe['stage']
    if recipe['all_cutoffs_prior_to'] != '2026-11-08' or stage['year'] != 2026 or stage['fallback']:
        raise ValueError('original-recipe-and-stage')
    if stage['fit_through'] >= '2026-01-01':
        raise ValueError('stage-not-strict-prior')
    discount = StageDiscount(lambda2=stage['lambda2'], lambda3=stage['lambda3'],
        n_races_l2=stage['n_stage2'], n_races_l3=stage['n_stage3'], fallback=False)
    bundle = load_mixture_bundle(ROOT/BUNDLE, expected_sha256=bindings[BUNDLE])
    if ([m.id for m in bundle.members] != MEMBERS
            or [s['id'] for s in profile_members(bundle.manifest['profile'])] != MEMBERS
            or any(m.model.booster is None or m.model.booster.params.get('num_threads') != 1 for m in bundle.members)):
        raise ValueError('same-six-members-one-thread-required')
    valid_years = {int(x['correction']['valid_year']) for x in bundle.manifest['members']}
    if len(valid_years) != 1:
        raise ValueError('coefficient-year-not-shared')
    valid_year = valid_years.pop()
    stale = coefficient_year_offset(valid_year, 2026, 0)
    rh = pd.read_parquet(ROOT/CAP/'raw-race_horses.parquet',
                         columns=['race_id', 'horse_id', 'entry_status'])
    races = pd.read_parquet(ROOT/CAP/'raw-races.parquet', columns=['race_id', 'race_date'])
    raw_history = rh.merge(races, on='race_id', validate='many_to_one')
    jobs = []
    for target in snapshot['targets']:
        rid = target['race']['race_id']
        rows, regime = prepare_race_inputs(matrix, rid, 'preweight')
        ids = rows.horse_id.tolist()
        expected = sorted((r['horse_id'], int(r['horse_number'])) for r in target['entries']
                          if r['entry_status'] == 'started')
        if sorted(zip(ids, rows.horse_number.astype(int), strict=True)) != expected:
            raise ValueError('frozen-started-field-mismatch')
        history = history_for(rows, raw_history)
        assert_history_matches_features(rows, history)
        pd.testing.assert_frame_equal(history, pd.read_parquet(ROOT/CAP/f'history-{rid}.parquet'), check_exact=True)
        correction = build_correction_inputs(rows, history[history.horse_id.isin(ids)])
        jobs.append((rid, rows, regime, history, correction))
    if len(jobs) != 36 or sum(len(x[1]) for x in jobs) != 497 or matrix.race_date.nunique() != 1:
        raise ValueError('same36races497heads-required')
    F.verify_frozen_origins()
    runtime.verify(p)
    F.save(out/'preflight.json', {'completed_at_utc': now(), 'all36_histories_fields_checked_before_native': True,
        'coefficient_year': valid_year, 'coefficient_stale_years': stale, 'member_order': MEMBERS,
        'candidate_native_planned': 216, 'new_fits': 0, 'control_native_planned': 0, **F.FLAGS})
    PHASE = 'candidate-native-inference'
    packets = []
    weights = [m['weight'] for m in bundle.manifest['members']]
    for rid, rows, regime, history, correction in jobs:
        ids = rows.horse_id.tolist()
        members, corrected = [], []
        for member in bundle.members:
            NATIVE_ATTEMPTED += 1
            base, encoded = predict_base(member.model, rows)
            NATIVE_COMPLETED += 1
            values = np.array([base[h].win for h in ids])
            heads = correct_member_predictions(ids, values, correction, member.terms, member.coefficients)
            corrected.append(heads)
            path = out/f'encoded-{rid}-{member.id}.parquet'
            save_encoded(path, encoded, rid, member.id)
            members.append({'member_id': member.id, 'base_win': dict(zip(ids, values.tolist(), strict=True)),
                'base_win_sha256': hashlib.sha256(values.astype('<f8').tobytes()).hexdigest(),
                'corrected_research_heads': {h: [heads[h].win, heads[h].top2, heads[h].top3] for h in ids},
                'encoded_matrix_sha256': runtime.sha(path)})
        mixed = average_for_profile(bundle.manifest['profile'], corrected, weights)
        win = np.array([mixed[h].win for h in ids])
        display = assemble_predictions(ids, win, eps=0., stage_discount=discount)
        # The original capture retains averaged WIN, while the stage tail normalizes it.
        result = [{'horse_id': h, 'horse_number': int(rows.horse_number.iloc[i]),
                   'p_win': float(win[i]), 'p_top2': display[h].top2, 'p_top3': display[h].top3,
                   'p_place': display[h].top2 if len(ids) <= 7 else display[h].top3}
                  for i, h in enumerate(ids)]
        validate_heads(result)
        packet = {'race_id': rid, 'race_date': '2026-11-08', 'computed_at': now(),
                  'regime': regime, 'rows': result, 'members': members, 'stage_discount': stage,
                  'native_predictions': 6, 'new_fits': 0,
                  'history_sha256': runtime.sha(ROOT/CAP/f'history-{rid}.parquet'),
                  'display_recipe': 'original132_2026_preweight_fixed_lambda_eps0_retain_mean_win',
                  'member_head_mean_is_not_display_head': True, **F.FLAGS}
        F.save(out/f'prediction-{rid}.json', packet)
        packets.append(packet)
    if NATIVE_ATTEMPTED != NATIVE_COMPLETED or NATIVE_COMPLETED != 216:
        raise ValueError('fixed216native-call-budget')
    F.save(out/'predictions.json', {'recipe': p['recipe'], 'predictions': packets,
        'native_predictions': NATIVE_COMPLETED, 'new_fits': 0, **F.FLAGS})
    ready = now()
    F.save(out/'forecast-seal.json', {'forecast_ready': ready, 'predictions_sha256': runtime.sha(out/'predictions.json'),
        'source_protocol_sha256': protocol_sha, 'feature_input_sha256': FEATURE_SHA,
        'original_snapshot_sha256': runtime.sha(ROOT/CAP/'first-snapshot.json'),
        'candidate_native_attempted': NATIVE_ATTEMPTED, 'candidate_native_completed': NATIVE_COMPLETED,
        'control_native_predictions': 0, 'new_fits': 0, 'new_outcome_payout_or_price_read': False,
        'not_all36_predictions_forward': True, 'current_post_field_forward_cohort_registration': 'PENDING',
        'old_original_forecasts_selection_and_admission_unchanged': True, **F.FLAGS})
    F.save(out/'empty-category-codec.json', {'approved_scope': 'all_NA_empty_going_weather_only', 'records': CODEC})
    PHASE = 'final-integrity'
    F.verify_frozen_origins()
    if runtime.sha(args.protocol) != protocol_sha:
        raise ValueError('protocol-changed')
    F.save(out/'runtime-after.json', runtime.verify(p))
    F.save(out/'files-sha256.json', {f.name: runtime.sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    print(json.dumps({'status': 'PASS_RESTORED_INPUT_NATIVE216_PREDICTIONS_SEALED', 'races': 36,
                      'heads': 497, 'native_predictions': NATIVE_COMPLETED, 'new_fits': 0,
                      'forecast_ready': ready, **F.FLAGS}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        path = ROOT/'artifacts/highhit-corner-container-replay-20261108/native-failure-first.json'
        if not path.exists():
            F.save(path, {'status': 'STOP_NATIVE_FIRST_FAILURE_NO_AUTOMATIC_RETRY', 'phase': PHASE,
                'error_class': type(error).__name__, 'predict_base_attempted': NATIVE_ATTEMPTED,
                'predict_base_completed': NATIVE_COMPLETED, 'retry_count': 0, 'new_fits': 0, **F.FLAGS})
        raise
