"""One prior-year venue-residual kill-test; saved controls stay fixed."""
# ruff: noqa: E402
from __future__ import annotations

import os
for _thread_key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key] = '1'

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD_DIR = ROOT / 'scripts/roi_explore/highhit_member_disagreement_20261108'
sys.path.insert(0, str(OLD_DIR))
import data as D
import runtime
_spec = importlib.util.spec_from_file_location('venue_evaluation', HERE / 'evaluation.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

BASE = 'artifacts/highhit-member-disagreement-20261108/coordinator-private/run-retry01'
PLAN = 'docs/plan/highhit-venue-residual-20261108.md'
REVIEW = 'artifacts/highhit-venue-residual-20261108/plan-review-first.json'
OUTPUT = 'artifacts/highhit-venue-residual-20261108/coordinator-private/run-first'
RECIPE = 'highhit_fixed_control_venue_slope_v1'
VENUES = tuple(f'{i:02d}' for i in range(1, 11))
L2 = .01
OPTIONS = {'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8}
LIMITS = {'workers': 1, 'threads': 1, 'maximum_global_heavy_workers': 2,
          'new_calibrator_fits': 3, 'control_fits': 0, 'booster_fits': 0, 'stage_fits': 0}
PHASE = 'source-start'


def load(name):
    return json.loads((ROOT / name).read_text())


def venue_codes(frame):
    D.require(frame.race_id.str.fullmatch(r'\d{12}').all(), 'venue-race-ID')
    values = frame.race_id.str[4:6].to_numpy()
    D.require(np.isin(values, VENUES).all(), 'unknown-venue-code')
    return values


def venue_basis(frame):
    codes = venue_codes(frame)
    races = frame[['race_id']].copy()
    races['venue'] = codes
    counts = races.drop_duplicates('race_id').venue.value_counts()
    observed = [v for v in VENUES if v in counts]
    weights = np.array([int(counts[v]) for v in observed], dtype=float)
    weights /= weights.sum()
    if len(observed) == 1:
        basis = np.empty((1, 0))
    else:
        basis = np.linalg.qr(weights[:, None], mode='complete')[0][:, 1:]
    D.require(basis.shape == (len(observed), len(observed)-1) and
              np.allclose(weights @ basis, 0, rtol=0, atol=1e-12) and
              np.allclose(basis.T @ basis, np.eye(len(observed)-1), rtol=0, atol=1e-12),
              'invalid-venue-subspace')
    return observed, weights, basis, {v: int(counts[v]) for v in observed}


def fixed_offset(frame, control):
    D.require(control['feature_order'] == ['a', 'c'] and len(control['theta']) == 2,
              'control-feature-order')
    mean, sd = np.array(control['mean']), np.array(control['std'])
    D.require(np.isfinite(mean).all() and np.isfinite(sd).all() and (sd > 0).all(),
              'control-statistics')
    x = (frame[['a', 'c']].to_numpy(float) - mean) / sd
    return np.log(frame.q.to_numpy(float)) + x @ np.array(control['theta']), x[:, 1]


def design(frame, control, observed, basis):
    offset, c = fixed_offset(frame, control)
    codes = venue_codes(frame)
    x = np.zeros((len(frame), basis.shape[1]))
    for i, v in enumerate(observed):
        chosen = codes == v
        x[chosen] = c[chosen, None] * basis[i]
    return x, offset


def objective(theta, x, offset, y, starts, codes, basis):
    p, logp = D.old.probabilities(theta, x, offset, starts, codes)
    b = basis @ theta
    value = -float(logp[y == 1].sum()) / len(starts) + L2 * float(b @ b) / 2
    grad = x.T @ (p-y) / len(starts) + L2 * basis.T @ b
    return value, grad


def control_guard(train, target, control, years, year):
    D.model_frame(train, years, year, True)
    D.require(control['year'] == year and control['train_years'] == years and
              control['train_through'] < f'{year}-01-01', 'control-cutoff')
    D.require(D.frame_hash(train, D.IDENTITY) == control['train_identity_sha256'] and
              D.frame_hash(train, D.MODEL_COLUMNS) == control['train_all_features_sha256'],
              'control-train-input-AA')
    teacher = train[D.IDENTITY].copy()
    teacher['y_win'] = target
    D.require(D.frame_hash(teacher, D.IDENTITY + ['y_win']) == control['train_teacher_sha256'],
              'control-train-teacher-AA')
    D.require(np.array_equal(train[['a', 'c']].to_numpy(float).mean(axis=0), control['mean']) and
              np.array_equal(train[['a', 'c']].to_numpy(float).std(axis=0, ddof=0), control['std']),
              'control-shared-statistics-AA')


def fit(train, target, control, year):
    observed, weights, basis, counts = venue_basis(train)
    x, offset = design(train, control, observed, basis)
    starts, codes = D.old.segments(train)
    initial = np.zeros(basis.shape[1])
    began = time.monotonic()
    if len(initial):
        result = minimize(objective, initial, args=(x, offset, target, starts, codes, basis),
                          jac=True, method='L-BFGS-B', options=OPTIONS)
        D.require(result.success and np.isfinite(result.x).all(), 'venue-optimizer-nonconvergence')
        theta = result.x
        meta = {'performed': True, 'success': True, 'status': int(result.status),
                'iterations': int(result.nit), 'evaluations': int(result.nfev)}
    else:
        theta = initial
        meta = {'performed': False, 'success': True, 'reason': 'single-observed-venue-zero-dof'}
    value, gradient = objective(theta, x, offset, target, starts, codes, basis)
    if len(initial):
        D.require(np.isclose(result.fun, value, atol=1e-12, rtol=0) and
                  np.allclose(result.jac, gradient, atol=1e-12, rtol=0), 'optimizer-record-AA')
    b = basis @ theta
    D.require(abs(float(weights @ b)) < 1e-12, 'venue-weighted-mean')
    return {'year': year, 'train_years': list(range(2022, year)),
            'train_from': str(train.race_date.min()), 'train_through': str(train.race_date.max()),
            'train_rows': len(train), 'train_races': len(starts),
            'observed_venues': observed, 'race_counts': counts, 'race_weights': weights.tolist(),
            'basis': basis.tolist(), 'theta': theta.tolist(), 'effective_slopes': b.tolist(),
            'effective_dof': len(theta), 'l2_on_effective_slopes': L2, 'bounds': None,
            'options': OPTIONS, 'initial': initial.tolist(), 'control': control,
            'train_identity_sha256': D.frame_hash(train, D.IDENTITY),
            'train_features_sha256': D.frame_hash(train, D.MODEL_COLUMNS),
            'train_teacher_sha256': control['train_teacher_sha256'],
            'optimizer': {**meta, 'objective': value, 'gradient': gradient.tolist(),
                          'gradient_inf': float(np.max(np.abs(gradient))) if len(gradient) else 0.,
                          'elapsed_seconds': time.monotonic()-began}, **D.FLAGS}


def apply(frame, record):
    D.require(frame.race_date.ge(f"{record['year']}-01-01").all() and
              frame.race_date.le(f"{record['year']}-12-31").all() and
              record['train_through'] < f"{record['year']}-01-01", 'venue-apply-cutoff')
    x, offset = design(frame, record['control'], record['observed_venues'], np.array(record['basis']))
    starts, codes = D.old.segments(frame)
    p, _ = D.old.probabilities(np.array(record['theta']), x, offset, starts, codes)
    D.require(np.isfinite(p).all() and (p > 0).all() and (p <= 1).all() and
              np.allclose(np.add.reduceat(p, starts), 1, rtol=0, atol=1e-12), 'venue-probability-domain')
    return p


def verify_protocol(protocol):
    D.require(set(protocol) == {'recipe', 'inputs_and_source_sha256', 'runtime_path', 'bootstrap',
                               'limits', 'output_root'}, 'protocol-keys')
    D.require(protocol['recipe'] == RECIPE and protocol['limits'] == LIMITS and
              protocol['bootstrap'] == E.BOOTSTRAP and protocol['output_root'] == OUTPUT, 'recipe-fixed')
    mapping = protocol['inputs_and_source_sha256']
    required = [PLAN, REVIEW, BASE+'/predictor-inputs.parquet', BASE+'/forecasts.parquet',
                BASE+'/files-sha256.json', D.PREPARED, D.STAGE_SOURCE]
    required += [BASE+f'/models/year-{y}/control.json' for y in D.YEARS]
    required += [str(p.relative_to(ROOT)) for p in HERE.glob('*.py')]
    D.require(all(p in mapping for p in required), 'missing-binding')
    for path, expected in mapping.items():
        D.require(D.sha(runtime.resolve(path)) == expected, 'source-or-input-changed')
    review = load(REVIEW)
    D.require(review['major_findings'] == [] and review['finite_source_authoring_allowed'] is True, 'plan-review-blocked')
    for path, expected in review['input_sha256'].items():
        D.require(mapping.get(path) == expected, 'review-closure-not-bound')
    previous = load(BASE+'/files-sha256.json')
    for name in ['predictor-inputs.parquet', 'forecasts.parquet'] + [
            f'models/year-{y}/control.json' for y in D.YEARS]:
        D.require(mapping[BASE+'/'+name] == previous[name], 'saved-baseline-binding')


def main():
    global PHASE
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    protocol_sha = D.sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    before = runtime.verify(protocol)
    out = ROOT / OUTPUT
    out.mkdir(parents=True, exist_ok=False)
    D.write_json(out/'runtime-before.json', before)
    PHASE = 'saved-input-and-control-AA'
    predictors = pd.read_parquet(ROOT/BASE/'predictor-inputs.parquet')
    original = pd.read_parquet(ROOT/BASE/'forecasts.parquet', columns=D.IDENTITY + [
        'p_control', 'p_control_top2', 'p_control_top3'])
    D.validate_field(predictors, range(2022, 2027))
    forecasts, records, jobs = [], [], []
    for year in D.YEARS:
        years = list(range(2022, year))
        train = predictors.loc[predictors.year.isin(years), D.MODEL_COLUMNS].reset_index(drop=True)
        test = predictors.loc[predictors.year.eq(year)].reset_index(drop=True).copy()
        D.model_frame(test[D.MODEL_COLUMNS], [year], year, False)
        control = load(BASE+f'/models/year-{year}/control.json')
        target = D.read_training_target(train, years, year)
        control_guard(train, target, control, years, year)
        test['p_control'] = D.old.apply_calibrator(test, control)
        saved = original.loc[original.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        pd.testing.assert_frame_equal(test[D.IDENTITY], saved[D.IDENTITY], check_exact=True)
        D.require(np.array_equal(test.p_control, saved.p_control), 'control-full-probability-AA')
        jobs.append((year, train, target, control, test, saved))
    D.write_json(out/'baseline-preflight.json', {
        'all_three_controls_checked_before_any_candidate_fit': True,
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'controls': [dict(year=y, train_identity_sha256=c['train_identity_sha256'],
                          train_features_sha256=c['train_all_features_sha256'],
                          train_teacher_sha256=c['train_teacher_sha256'])
                     for y, _, _, c, _, _ in jobs],
        'all122934_control_probabilities_bitexact': True, 'new_fits': 0})
    for year, train, target, control, test, saved in jobs:
        PHASE = f'venue-fit-{year}'
        D.write_json(out/f'fit-attempt-{year}.json', {'year': year, 'attempted_at_utc': datetime.now(timezone.utc).isoformat(),
                                                       'optimizer_about_to_start': True})
        record = fit(train, target, control, year)
        D.write_json(out/f'venue-model-{year}.json', record)
        test['p_venue'] = apply(test, record)
        test['p_control_top2'], test['p_control_top3'] = saved.p_control_top2, saved.p_control_top3
        forecasts.append(test)
        records.append(record)
    PHASE = 'prediction-and-selection-seal'
    forecasts = pd.concat(forecasts, ignore_index=True)
    D.require(len(forecasts) == 122934 and forecasts.race_id.nunique() == 8973, 'same-application-cohort')
    parameters = D.stage_parameters(load(D.STAGE_SOURCE))
    forecasts['p_venue_top2'], forecasts['p_venue_top3'] = D.display_heads(forecasts, 'p_venue', parameters)
    selections = E.select_bets(forecasts)
    receipts = {'forecasts': D.save_frame(out/'forecasts.parquet', forecasts),
                'selections': D.save_frame(out/'selection-keys.parquet', selections)}
    seal = {'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
            'all_prediction_and_selection_files_readback_exact': True,
            'application_settlement_projection_not_yet_read': True,
            'prior_training_y_win_for_later_years_already_read': True,
            'not_an_unseen_holdout': True, 'files': receipts}
    D.write_json(out/'seal-before-settlement.json', seal)
    PHASE = 'saved-settlement-and-fixed-evaluation'
    settled = D.read_settlement(forecasts, out/'seal-before-settlement.json')
    summary, decision, bets, daily, annual, quality_daily = E.evaluate(settled, selections, **E.BOOTSTRAP)
    summary.update({'source_protocol_sha256': protocol_sha,
                    'new_calibrator_fits': sum(r['optimizer']['performed'] for r in records),
                    'control_fits': 0, 'booster_fits': 0, 'stage_fits': 0,
                    'extra_effective_dof_per_year': [r['effective_dof'] for r in records],
                    'control_probability_full_AA': True, 'venue_association_is_not_causal_effect': True})
    for name, value in [('summary.json', summary), ('decision.json', decision), ('annual.json', annual),
                        ('fit-ledger.json', {'completed_new_fits': summary['new_calibrator_fits'],
                                             'records': records, **D.FLAGS})]:
        D.write_json(out/name, value)
    for name, frame in [('scored-forecasts.parquet', settled), ('policy-bets.parquet', bets),
                        ('policy-days.parquet', daily), ('quality-days.parquet', quality_daily)]:
        D.save_frame(out/name, frame)
    PHASE = 'final-integrity'
    D.require(D.sha(args.protocol) == protocol_sha, 'protocol-changed')
    verify_protocol(protocol)
    D.write_json(out/'runtime-after.json', runtime.verify(protocol))
    D.write_json(out/'files-sha256.json', {str(p.relative_to(out)): D.sha(p)
                  for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps({'status': 'PASS_VENUE_RESIDUAL_FINITE_SCREEN',
                      'new_calibrator_fits': summary['new_calibrator_fits'],
                      'joint_exploratory_candidate': decision['joint_exploratory_candidate'], **D.FLAGS}))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        failure = ROOT/'artifacts/highhit-venue-residual-20261108/failure-first.json'
        if not failure.exists():
            D.write_json(failure, {'status': 'FAILED_FIRST_ATTEMPT', 'phase': PHASE,
                                   'error_class': type(exc).__name__, 'retry_count': 0, **D.FLAGS})
        raise
