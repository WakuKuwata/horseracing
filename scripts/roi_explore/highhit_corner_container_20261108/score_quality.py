"""One saved-asof retrospective quality comparison; forward rows must remain unlabeled."""
# ruff: noqa: E402
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa

import features as F

ROOT = F.ROOT
CAP = F.CAP
NATIVE = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/native-first'
DB = 'artifacts/highhit-forward-db-refresh-20261108/coordinator-private/run-second'
FORWARD = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/quality-forward-registration-first'
FORWARD_AUDIT = 'artifacts/highhit-corner-container-independent-20261108/forward-first/audit.json'
FORWARD_AUDIT_SHA = 'ceb58412d4a7e018dc157272c14b51038b237c85458262830024aa01072757a3'
DB_AUDIT = 'artifacts/highhit-forward-db-refresh-independent-20261108/run-second/audit.json'
DB_AUDIT_SHA = '09783e8c9c278daafbe6783cf9934e7a74f407e9034d15628f3a915360040c38'
QUALITY_SOURCE = 'scripts/roi_explore/highhit_member_disagreement_20261108/evaluation.py'
QUALITY_SOURCE_SHA = 'e2bccbc44b78315083131e04da5cf56a859a682ac0a97e0f21f093bd60e6ab74'
OUTPUT = 'artifacts/highhit-corner-container-replay-20261108/coordinator-private/quality-saved-first'
IDENTITY = ['race_id', 'race_date', 'horse_id', 'horse_number', 'n']
LABELS = ['result_state', 'y_win', 'y_top2', 'y_top3']
PINNED = {DB+'/outcomes.parquet': 'd0dbe6950394587c69284af02480bea98e31e72d4f7cbeb202a5d1f05fe32eb7',
          DB+'/summary.json': '26894ae9fe6eecf98dc7a1dafa1a5b99a102ddf3010f2e1a29ed3f93f37614ce',
          NATIVE+'/predictions.json': 'fcc9e7fc5a7ec139cee40a4457ace93f2b248b14c63b7c4187ef8f4e8381f2b8',
          NATIVE+'/forecast-seal.json': '4c40f065202d9783add1c9c12489a65c5f978b0e6fdea006d027b22c04ac522e',
          FORWARD+'/registration-body.json': '07ad31c7796ca2095fe507f493250dd54c371f565f7a0b5e14840fc278b44b5a',
          CAP+'/files-sha256.json': '3376a2d9c02b5fac1537b6c225c5d95daf26a8f30aebe3ee0937e6e78ff1404c'}
METRICS = ('winner_nll', 'win_binary_logloss', 'win_brier', 'win_ece20',
           'top2_binary_logloss', 'top2_brier', 'top3_binary_logloss', 'top3_brier')


def load(name):
    return json.loads((ROOT/name).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    spec = importlib.util.spec_from_file_location('corner_quality_runtime', ROOT/F.RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    protocol_sha = runtime.sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    if (set(p) != {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'output_root'}
            or p['recipe'] != 'highhit_corner_saved_quality_v1' or p['output_root'] != OUTPUT):
        raise ValueError('fixed-quality-only-protocol')
    bindings = p['inputs_and_source_sha256']
    required = [str(Path(__file__).resolve().relative_to(ROOT)), str(Path(F.__file__).resolve().relative_to(ROOT)),
        F.RUNTIME, QUALITY_SOURCE, DB_AUDIT, FORWARD_AUDIT, CAP+'/files-sha256.json', DB+'/outcomes.parquet', DB+'/summary.json',
        DB+'/raw-outcome-evidence.json', CAP+'/predictions.json', NATIVE+'/predictions.json',
        NATIVE+'/forecast-seal.json', FORWARD+'/registration-body.json', FORWARD+'/completion-check.json']
    if any(n not in bindings or runtime.sha(ROOT/n) != bindings[n] for n in required):
        raise ValueError('quality-input-not-bound')
    if (bindings[QUALITY_SOURCE] != QUALITY_SOURCE_SHA or bindings[DB_AUDIT] != DB_AUDIT_SHA
            or bindings[FORWARD_AUDIT] != FORWARD_AUDIT_SHA):
        raise ValueError('previously-verified-formula-and-snapshots-required')
    if any(bindings.get(n) != expected for n, expected in PINNED.items()):
        raise ValueError('fixed-asof-original-and-restored-registration-inputs')
    if (load(CAP+'/files-sha256.json')['predictions.json'] != bindings[CAP+'/predictions.json']
            or load(DB+'/summary.json')['raw_evidence_sha256'] != bindings[DB+'/raw-outcome-evidence.json']):
        raise ValueError('original-and-saved-DB-envelope-links')
    before = runtime.verify(p)
    if not load(FORWARD_AUDIT)['usable_shadow_quality_registration']:
        raise ValueError('forward-registration-must-be-fixed-before-retrospective-score')
    if load(FORWARD+'/completion-check.json')['status'] != 'SEALED_BEFORE_ALL_QUALIFIED_POSTS':
        raise ValueError('forward-registration-not-complete')
    labels = pd.read_parquet(ROOT/DB/'outcomes.parquet', columns=IDENTITY+LABELS)
    if (len(labels) != 497 or labels.race_id.nunique() != 36 or labels.duplicated(['race_id', 'horse_id']).any()
            or labels.duplicated(['race_id', 'horse_number']).any() or not labels.race_date.eq('2026-11-08').all()):
        raise ValueError('fixed497heads36races')
    group = labels.groupby('race_id')
    if not (group.size().eq(group.n.first()).all() and group.n.nunique().eq(1).all()
            and group.result_state.nunique().eq(1).all()):
        raise ValueError('wholefield-state-identity')
    states = {str(k): int(v) for k, v in labels[['race_id', 'result_state']].drop_duplicates().result_state.value_counts().items()}
    if states != load(DB+'/summary.json')['result_states']:
        raise ValueError('old-asof-state-counts-changed')
    for arm, source in [('original', CAP+'/predictions.json'), ('restored', NATIVE+'/predictions.json')]:
        packet = load(source)
        heads = {(r['race_id'], row['horse_id']): row for r in packet['predictions'] for row in r['rows']}
        if len(heads) != 497 or set(heads) != set(zip(labels.race_id, labels.horse_id, strict=True)):
            raise ValueError('paired-full497prediction-keys')
        for head in ('win', 'top2', 'top3'):
            name = 'p_'+arm if head == 'win' else 'p_'+arm+'_'+head
            labels[name] = [heads[rid, hid]['p_'+head] for rid, hid in zip(labels.race_id, labels.horse_id, strict=True)]
            prob = labels[name].to_numpy(float)
            if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
                raise ValueError('probability-domain')
            if head == 'win' and not (prob > 0).all():
                raise ValueError('positive-unclipped-winner-probability')
            if not np.allclose(labels.groupby('race_id')[name].sum(), {'win': 1, 'top2': 2, 'top3': 3}[head], rtol=0, atol=1e-8):
                raise ValueError('wholefield-probability-sum')
        if any(heads[rid, hid]['horse_number'] != number for rid, hid, number in
               zip(labels.race_id, labels.horse_id, labels.horse_number, strict=True)):
            raise ValueError('paired-horse-number-mismatch')
    complete = labels.loc[labels.result_state.eq('settled')].copy()
    for head, total in [('win', 1), ('top2', 2), ('top3', 3)]:
        y = complete['y_'+head]
        if not y.isin([0, 1]).all() or not complete.groupby('race_id')['y_'+head].sum().eq(total).all():
            raise ValueError('same-complete-binary-topk-labels')
    if (np.diff(complete[['y_win', 'y_top2', 'y_top3']].to_numpy(float), axis=1) < 0).any():
        raise ValueError('topk-label-order')
    forward = load(FORWARD+'/registration-body.json')
    future_keys = {(r['race_id'], r['horse_id']) for r in forward['paired_heads']}
    future = labels.loc[[key in future_keys for key in zip(labels.race_id, labels.horse_id, strict=True)]].copy()
    if (len(future) != len(future_keys) or not future.result_state.eq('pending').all()
            or not future[['y_win', 'y_top2', 'y_top3']].isna().all().all()):
        raise ValueError('old-asof-forward-labels-must-remain-entirely-unobserved')
    tree = ast.parse((ROOT/QUALITY_SOURCE).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'quality')
    declared = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'QUALITY_METRICS' for t in n.targets))
    if ast.literal_eval(declared) != METRICS:
        raise ValueError('same-fixed-eight-quality-metrics')
    namespace = {'np': np, 'QUALITY_METRICS': METRICS, '__name__': 'frozen_quality_AST_only'}
    exec(compile(ast.Module(body=[function], type_ignores=[]), QUALITY_SOURCE, 'exec'), namespace)
    quality = namespace['quality']
    points = {arm: quality(complete, arm) for arm in ('original', 'restored')}
    pending = {arm: quality(future.loc[future.result_state.eq('settled')], arm) for arm in ('original', 'restored')}
    deltas = {name: (points['restored'][name]-points['original'][name]) if points['original'][name] is not None else None for name in METRICS}
    out = ROOT/OUTPUT
    out.mkdir(parents=True, exist_ok=False)
    F.fsync_dir(out.parent)
    F.save_frame(out/'paired-all497-label-state-predictions.parquet', labels)
    F.save(out/'summary.json', {'status': 'DESCRIPTIVE_PREVIOUSLY_OBSERVED_ONE_DAY_QUALITY_ONLY',
        'source_protocol_sha256': protocol_sha, 'asof_DB_utc': load(DB+'/raw-outcome-evidence.json')['opening']['snapshot_begin'],
        'state_counts': states, 'retrospective_complete': points,
        'restored_minus_original': deltas, 'future_registered_races': future.race_id.nunique(),
        'future_registered_heads': len(future), 'future_all_states_pending_and_y_missing': True,
        'future_observed_complete_quality': pending, 'quality_source_sha256': QUALITY_SOURCE_SHA,
        'quality_function_AST_sha256': hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest(),
        'same_fullfield_without_admission_or_payout_filter': True, 'confidence_intervals': None,
        'ROI_evaluated': False, 'performance_continuation_supported': False,
        'new_native_predictions': 0, 'new_fits': 0, 'new_DB_HTTP_calls': 0,
        'new_future_results_read': False, **F.FLAGS})
    if runtime.sha(args.protocol) != protocol_sha:
        raise ValueError('protocol-changed')
    F.save(out/'runtime-before.json', before)
    F.save(out/'runtime-after.json', runtime.verify(p))
    F.save(out/'files-sha256.json', {f.name: runtime.sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    print(json.dumps({'status': 'DESCRIPTIVE_SAVED_QUALITY_COMPLETE', 'deltas': deltas,
                      'future_outcomes': 'PENDING', 'ROI_evaluated': False, **F.FLAGS}))


if __name__ == '__main__':
    main()
