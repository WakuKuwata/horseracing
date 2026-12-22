"""Feature-fidelity gate only: restore one saved array container, never fit/predict."""
# ruff: noqa: E402
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from datetime import date
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[3]
CAP = 'artifacts/highhit-forward-capture-20261108/coordinator-private/run-first'
FROZEN = 'artifacts/highhit-forward-capture-20261108/coordinator-private/frozen-repo'
BUNDLE = CAP+'/frozen-model-repo/artifacts/model_versions/mix-129-nj6/bundle.json'
OUTPUT = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/features-first'
RUNTIME = 'scripts/roi_explore/highhit_member_disagreement_20261108/runtime.py'
DAY = date(2026, 11, 8)
ALLOWED = ('rel_corner_pos_avg', 'style_mismatch', 'asof_late_gain_avg',
           'asof_late_gain_best', 'asof_early_pos_avg', 'asof_mid_move_avg')
MASK = ['weight', 'weight_diff', 'carried_weight_ratio']
FLAGS = {'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}
PHASE = 'metadata-and-runtime'


def fsync_dir(path):
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def verify_frozen_origins():
    roots = ('horseracing_features', 'horseracing_training', 'horseracing_serving',
             'horseracing_eval', 'horseracing_db')
    for name, module in tuple(sys.modules.items()):
        if not any(name == root or name.startswith(root+'.') for root in roots):
            continue
        origin = getattr(module, '__file__', None)
        if origin is None:
            raise ValueError('unverifiable-frozen-namespace-origin')
        if str(origin).endswith('.pyc'):
            origin = importlib.util.source_from_cache(str(origin))
        if not Path(origin).resolve().is_relative_to(ROOT/FROZEN):
            raise ValueError('package-submodule-not-frozen-origin')


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(path.parent)


def save_frame(path, frame):
    with path.open('xb') as stream:
        frame.to_parquet(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_exact=True)
    fsync_dir(path.parent)


def normalize_corner_orders(results):
    """Restore only existing one-dimensional arrays; do not fill/flatten/coerce values."""
    if 'corner_orders' not in results:
        raise ValueError('missing-corner-orders-column')
    counts = {'ndarray': 0, 'empty_ndarray': 0, 'other_unchanged': 0}

    def restore(value):
        if isinstance(value, np.ndarray):
            if value.ndim != 1:
                raise ValueError('non-one-dimensional-corner-array')
            counts['ndarray'] += 1
            counts['empty_ndarray'] += int(len(value) == 0)
            return value.tolist()
        counts['other_unchanged'] += 1
        return value

    out = results.copy(deep=True)
    out['corner_orders'] = results.corner_orders.map(restore)
    return out, counts


def main():
    global PHASE
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    spec = importlib.util.spec_from_file_location('corner_gate_runtime', ROOT/RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    protocol_sha = runtime.sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    if (set(protocol) != {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'date', 'output_root'}
            or protocol['recipe'] != 'highhit_corner_container_feature_gate_v1'
            or protocol['date'] != DAY.isoformat() or protocol['output_root'] != OUTPUT):
        raise ValueError('fixed-feature-gate-protocol-required')
    required = [CAP+'/first-snapshot.json', CAP+'/features-preweight.parquet', BUNDLE, RUNTIME,
                str(Path(__file__).resolve().relative_to(ROOT))]
    bindings = protocol['inputs_and_source_sha256']
    if not all(p in bindings for p in required):
        raise ValueError('required-fixed-materials-missing')
    before = runtime.verify(protocol)
    out = ROOT/OUTPUT
    out.mkdir(parents=True, exist_ok=False)
    fsync_dir(out.parent)
    fsync_dir(out.parent.parent)
    save(out/'runtime-before.json', before)
    for package in ('features', 'training', 'serving', 'eval', 'db'):
        sys.path.insert(0, str(ROOT/FROZEN/package/'src'))
    from horseracing_features.loader import Frames
    from horseracing_features.builder import assemble_feature_matrix
    import horseracing_features.builder as builder_module
    if not Path(builder_module.__file__).resolve().is_relative_to(ROOT/FROZEN):
        raise ValueError('feature-builder-not-frozen-origin')
    verify_frozen_origins()
    runtime.verify(protocol)
    PHASE = 'frozen-frames-and-prior-history'
    manifest = json.loads((ROOT/CAP/'first-snapshot.json').read_text())
    values = {}
    for name, receipt in manifest['raw_files'].items():
        path = ROOT/CAP/f'raw-{name}.parquet'
        if runtime.sha(path) != receipt['sha256'] or bindings.get(str(path.relative_to(ROOT))) != receipt['sha256']:
            raise ValueError('raw-frozen-frame-SHA')
        values[name] = pd.read_parquet(path)
    target_ids = frozenset(r['race']['race_id'] for r in manifest['targets'])
    if len(target_ids) != len(manifest['targets']) or len(target_ids) != 36:
        raise ValueError('same36targets-required')
    prior = values['race_results'][['race_id']].merge(
        values['races'][['race_id', 'race_date']], on='race_id', how='left', validate='many_to_one')
    if prior.race_date.isna().any() or not pd.to_datetime(prior.race_date).lt(pd.Timestamp(DAY)).all():
        raise ValueError('nonprior-historical-result-row')
    columns = json.loads((ROOT/BUNDLE).read_text())['feature_profile']['full_columns']

    def matrix(frames):
        result = assemble_feature_matrix(frames, start_date=DAY, end_date=DAY,
            wanted=frozenset(columns), target_race_ids=target_ids, use_materialized=False)
        result = result[['race_id', 'horse_id', *columns]].copy()
        result['race_date'] = DAY.isoformat()
        result[MASK] = np.nan
        return result

    PHASE = 'original-feature-full-AA'
    baseline = matrix(Frames(**values))
    verify_frozen_origins()
    original = pd.read_parquet(ROOT/CAP/'features-preweight.parquet')
    pd.testing.assert_frame_equal(baseline, original, check_exact=True)
    if len(baseline) != 497 or set(baseline.race_id) != target_ids or len(baseline.columns) != 141:
        raise ValueError('original497wholefield141columns-required')
    save(out/'original-feature-AA.json', {'all141_columns497_heads_bitexact': True,
        'original_feature_sha256': runtime.sha(ROOT/CAP/'features-preweight.parquet'),
        'new_native_predictions': 0, **FLAGS})
    PHASE = 'corner-container-restoration'
    restored, counts = normalize_corner_orders(values['race_results'])
    values_corrected = dict(values)
    values_corrected['race_results'] = restored
    candidate = matrix(Frames(**values_corrected))
    verify_frozen_origins()
    remaining = [c for c in baseline if c not in ALLOWED]
    pd.testing.assert_frame_equal(candidate[remaining], baseline[remaining], check_exact=True)
    changes = {}
    for col in ALLOWED:
        if not np.isfinite(candidate.loc[candidate[col].notna(), col].to_numpy(float)).all():
            raise ValueError('nonfinite-restored-corner-feature')
        equal = candidate[col].eq(baseline[col]) | (candidate[col].isna() & baseline[col].isna())
        changes[col] = {'changed': int((~equal).sum()), 'old_null': int(baseline[col].isna().sum()),
                        'new_null': int(candidate[col].isna().sum()),
                        'newly_nonnull': int((baseline[col].isna() & candidate[col].notna()).sum())}
    if counts['ndarray'] == 0 or not any(v['newly_nonnull'] > 0 for v in changes.values()):
        raise ValueError('no-existing-corner-values-restored')
    save_frame(out/'features-restored-preweight.parquet', candidate)
    save(out/'restoration-summary.json', {'status': 'PASS_CORNER_CONTAINER_FEATURE_GATE_ONLY',
        'source_protocol_sha256': protocol_sha, 'normalization': counts,
        'all_original141columns497heads_AA': True, 'all_other135columns_bitexact_unchanged': True,
        'allowed_column_changes': changes, 'historical_result_through': str(pd.to_datetime(prior.race_date).max().date()),
        'feature_builds': 2, 'new_native_predictions': 0, 'new_fits': 0, 'DB_calls': 0,
        'HTTP_calls': 0, 'inference_precision_ROI_improvement_not_measured': True, **FLAGS})
    PHASE = 'final-integrity'
    if runtime.sha(args.protocol) != protocol_sha:
        raise ValueError('protocol-changed')
    save(out/'runtime-after.json', runtime.verify(protocol))
    save(out/'files-sha256.json', {p.name: runtime.sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps({'status': 'PASS_CORNER_CONTAINER_FEATURE_GATE_ONLY', 'changes': changes,
                      'new_native_predictions': 0, 'new_fits': 0, **FLAGS}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        failure = ROOT/'artifacts/highhit-corner-container-replay-20261108/feature-gate-failure-first.json'
        if not failure.exists():
            save(failure, {'status': 'STOP_FEATURE_GATE_FIRST_FAILURE', 'phase': PHASE,
                           'error_class': type(error).__name__, 'retry_count': 0,
                           'native_predictions': 0, 'new_fits': 0, **FLAGS})
        raise
