"""Fixed corrected-component descriptors and prior-year calibration; no DB/native models."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
OLD_PATH = ROOT / 'scripts/roi_explore/highhit_nonlinear_market_20261107/run.py'
_spec = importlib.util.spec_from_file_location('disagreement_original_softmax', OLD_PATH)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
sys.path.insert(0, str(ROOT / 'eval/src'))
from horseracing_eval.baselines import harville_topk  # noqa: E402

KEYS = ['race_id', 'horse_id']
ORDER = ['race_date', 'race_id', 'horse_number']
IDENTITY = ORDER + ['horse_id']
COMPONENTS = [f'control_member_{i}_win' for i in range(6)]
FEATURES = {'control': ['a', 'c'], 'disagreement': ['a', 'c', 'd', 'variance_times_c']}
YEARS = (2024, 2025, 2026)
TRAIN_START = 2022
THROUGH = '2026-08-23'
PREPARED = 'artifacts/highhit-place-subset-20261107/score/prepared.parquet'
COMPONENT_SOURCE = 'artifacts/first3f-mixture-increment-20261103/mixture-preweight.parquet'
STAGE_SOURCE = 'artifacts/132-accuracy-first-batch/topk/summary.json'
PREDICTORS = IDENTITY + ['n', 'year', 'q', 'p_win', 'p_top2', 'p_top3',
                         'closing_win_odds', 'price_consistent']
COMPONENT_PROJECTION = IDENTITY + COMPONENTS + [f'control_p_{h}' for h in ('win', 'top2', 'top3')]
MODEL_COLUMNS = IDENTITY + ['n', 'year', 'q', 'p_win'] + FEATURES['disagreement']
FLAGS = {'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fsync_dir(path):
    handle = os.open(Path(path), os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(Path(path).parent)


def save_frame(path, frame):
    with Path(path).open('xb') as stream:
        frame.to_parquet(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(Path(path).parent)
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_exact=True)
    return {'path': str(Path(path).resolve()), 'sha256': sha(path), 'rows': len(frame), 'readback_exact': True}


def frame_hash(frame, columns):
    """Ordered pandas value hash including original float64 bits and column order."""
    header = json.dumps([(c, str(frame[c].dtype)) for c in columns]).encode()
    values = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy().tobytes()
    return hashlib.sha256(header + values).hexdigest()


def validate_field(frame, years):
    require(not frame.empty and not frame[IDENTITY + ['n', 'year']].isna().any().any(), 'empty_or_missing_field')
    require(not frame.duplicated(KEYS).any() and not frame.duplicated(['race_id', 'horse_number']).any(),
            'duplicate_field_identity')
    require(frame.race_id.str.fullmatch(r'\d{12}').all() and
            frame.race_date.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all(), 'malformed_field_identity')
    pd.to_datetime(frame.race_date, format='%Y-%m-%d', errors='raise')
    require(set(frame.year.unique()) == set(years) and
            np.array_equal(frame.year, frame.race_date.str[:4].astype(int)), 'wrong_year_set')
    require(frame.race_date.between('2022-01-01', THROUGH).all() and frame.n.ge(3).all() and
            np.equal(frame.n, np.floor(frame.n)).all() and frame.horse_number.ge(1).all() and
            np.equal(frame.horse_number, np.floor(frame.horse_number)).all(), 'invalid_field_scope')
    group = frame.groupby('race_id', sort=False)
    require(group.size().eq(group.n.first()).all() and group.n.nunique().eq(1).all() and
            group.race_date.nunique().eq(1).all() and group.year.nunique().eq(1).all(), 'not_whole_field')
    old.segments(frame)


def descriptors(frame):
    """No teacher/price is consumed except the existing mean-model feature c."""
    require(set(COMPONENTS + ['race_id', 'c']) <= set(frame), 'missing_components')
    p = frame[COMPONENTS].to_numpy(float)
    require(np.isfinite(p).all() and (p > 0).all() and (p <= 1).all(), 'invalid_component')
    logp = pd.DataFrame(np.log(p), index=frame.index, columns=COMPONENTS)
    ell = logp - logp.groupby(frame.race_id, sort=False).transform('mean')
    values = ell.to_numpy(float)
    d = values[:, :3].mean(axis=1) - values[:, 3:].mean(axis=1)
    variance = values.var(axis=1, ddof=0)
    vc = variance * frame.c.to_numpy(float)
    require(np.isfinite(np.c_[d, variance, vc]).all(), 'nonfinite_descriptor')
    return d, variance, vc


def prepare_predictors(raw, components):
    require(set(raw.columns) == set(PREDICTORS) and set(components.columns) == set(COMPONENT_PROJECTION),
            'projection_contains_nonpredictors')
    raw = raw.sort_values(ORDER).reset_index(drop=True).copy()
    raw.race_date = pd.to_datetime(raw.race_date).dt.strftime('%Y-%m-%d')
    components = components.copy()
    components.race_date = pd.to_datetime(components.race_date).dt.strftime('%Y-%m-%d')
    validate_field(raw, range(TRAIN_START, 2027))
    require(not components.duplicated(KEYS).any() and
            not components.duplicated(['race_id', 'horse_number']).any(), 'duplicate_component_identity')
    require(raw.price_consistent.isin([True, False]).all() and
            raw.groupby('race_id').price_consistent.nunique(dropna=False).eq(1).all(), 'partial_price_health')
    values = raw[['q', 'p_win', 'p_top2', 'p_top3', 'closing_win_odds']].to_numpy(float)
    require(np.isfinite(values).all() and (values > 0).all() and
            raw[['q', 'p_win', 'p_top2', 'p_top3']].le(1).all().all() and
            raw.closing_win_odds.ge(1).all(), 'invalid_original_predictor')
    groups = raw.groupby('race_id')
    for head, total in [('q', 1), ('p_win', 1), ('p_top2', 2), ('p_top3', 3)]:
        require(np.allclose(groups[head].sum(), total, rtol=0, atol=1e-8), 'invalid_original_head_sum')
    inverse = 1 / raw.closing_win_odds
    overround = inverse.groupby(raw.race_id).transform('sum')
    require(np.allclose(raw.q, inverse / overround, rtol=0, atol=1e-12) and
            np.array_equal(raw.price_consistent, overround.ge(1)), 'wrong_original_market_q')
    require(np.allclose(raw.closing_win_odds * 100, np.round(raw.closing_win_odds * 100),
                        rtol=0, atol=1e-6), 'noninteger_price_proxy_yen')
    relevant = components.loc[components.race_id.isin(raw.race_id)]
    extra = relevant[IDENTITY].merge(raw[IDENTITY], how='outer', on=IDENTITY, indicator=True,
                                    validate='one_to_one')
    keybad = set(extra.loc[extra._merge.ne('both'), 'race_id'])
    joined = raw.merge(relevant, on=IDENTITY, how='left', validate='one_to_one')
    cp = joined[COMPONENTS].to_numpy(float)
    bad = ~np.isfinite(cp).all(axis=1) | (cp <= 0).any(axis=1) | (cp > 1).any(axis=1)
    bad_races = keybad | set(joined.loc[bad, 'race_id'])
    ledger = raw[['race_id', 'race_date', 'year', 'n', 'price_consistent']].drop_duplicates('race_id').copy()
    ledger['component_wholefield_valid'] = ~ledger.race_id.isin(bad_races)
    ledger['reason'] = np.where(~ledger.component_wholefield_valid, 'HELD_COMPONENT_FIELD_OR_DOMAIN',
                               np.where(~ledger.price_consistent, 'HELD_PRICE_OVERROUND', 'INCLUDED'))
    joined = joined.loc[~joined.race_id.isin(bad_races)].copy()
    for head in ('win', 'top2', 'top3'):
        require(np.array_equal(joined[f'p_{head}'], joined[f'control_p_{head}']), 'component_reference_head_AA')
    require(np.array_equal(joined[COMPONENTS].mean(axis=1), joined.p_win), 'component_mean_AA')
    for name in COMPONENTS:
        require(np.allclose(joined.groupby('race_id')[name].sum(), 1, atol=1e-12, rtol=0),
                'component_win_sum')
    joined = joined.loc[joined.price_consistent].sort_values(ORDER).reset_index(drop=True)
    validate_field(joined, range(TRAIN_START, 2027))
    joined['a'] = np.log(joined.q.to_numpy(float))
    joined['c'] = np.log(joined.p_win.to_numpy(float) / joined.q.to_numpy(float))
    joined['d'], joined['member_variance'], joined['variance_times_c'] = descriptors(joined)
    for name, value in FLAGS.items():
        joined[name] = value
    return joined, ledger.reset_index(drop=True)


def model_frame(frame, years, apply_year, training):
    require(set(frame.columns) == set(MODEL_COLUMNS), 'model_frame_has_nonpredictors')
    validate_field(frame, years)
    require(np.isfinite(frame[['q', 'p_win'] + FEATURES['disagreement']].to_numpy(float)).all() and
            frame.q.gt(0).all() and frame.p_win.gt(0).all(), 'nonfinite_model_input')
    if training:
        require(sorted(years) == list(range(TRAIN_START, apply_year)) and
                frame.race_date.max() < f'{apply_year}-01-01', 'future_training_input')
    else:
        require(set(years) == {apply_year}, 'wrong_application_year')


def read_training_target(train, years, apply_year):
    model_frame(train, years, apply_year, True)
    columns = IDENTITY + ['year', 'y_win']
    labels = pd.read_parquet(ROOT / PREPARED, columns=columns, filters=[('year', 'in', list(years))])
    require(set(labels.year.unique()) == set(years) and labels.race_date.max() < f'{apply_year}-01-01',
            'future_training_teacher')
    joined = train[IDENTITY].merge(labels, on=IDENTITY, how='left', validate='one_to_one')
    target = joined.y_win.to_numpy(float)
    require(np.isin(target, [0, 1]).all(), 'missing_or_invalid_training_teacher')
    starts, _ = old.segments(train)
    require(np.equal(np.add.reduceat(target, starts), 1).all(), 'training_not_one_winner')
    return target


def statistics(train, years, year):
    model_frame(train, years, year, True)
    x = train[FEATURES['disagreement']].to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    zero = sd == 0
    sd[zero] = 1
    return {'mean': mean.tolist(), 'std': sd.tolist(), 'zero_std': zero.tolist(), 'ddof': 0,
            'train_years': list(years), 'apply_year': year,
            'train_features_sha256': frame_hash(train, MODEL_COLUMNS)}


def fit_calibrator(train, target, arm, shared, years, year):
    model_frame(train, years, year, True)
    require(shared == statistics(train, years, year), 'statistics_not_train_only_shared')
    names = FEATURES[arm]
    k = len(names)
    y = np.asarray(target, float)
    starts, codes = old.segments(train)
    require(y.shape == (len(train),) and np.isin(y, [0, 1]).all() and
            np.equal(np.add.reduceat(y, starts), 1).all(), 'invalid_separate_fit_target')
    mean, sd = np.array(shared['mean'][:k]), np.array(shared['std'][:k])
    x = (train[names].to_numpy(float) - mean) / sd
    offset = np.log(train.q.to_numpy(float))
    started = time.monotonic()
    result = minimize(old.objective, np.zeros(k), args=(x, offset, y, starts, codes),
                      method='L-BFGS-B', jac=True, bounds=[old.BOUNDS] * k, options=old.OPTIONS)
    require(result.success and np.isfinite(result.x).all(), 'fixed_calibrator_nonconvergence')
    value, gradient = old.objective(result.x, x, offset, y, starts, codes)
    require(np.isclose(result.fun, value, rtol=0, atol=1e-12) and
            np.allclose(result.jac, gradient, rtol=0, atol=1e-12), 'optimizer_record_mismatch')
    projected = result.x - np.clip(result.x - gradient, *old.BOUNDS)
    teacher = train[IDENTITY].copy()
    teacher['y_win'] = y
    allvalues = train.copy()
    allvalues['y_win'] = y
    return {'model': arm, 'year': year, 'feature_order': names, 'mean': mean.tolist(), 'std': sd.tolist(),
            'zero_std': shared['zero_std'][:k], 'ddof': 0, 'theta': result.x.tolist(),
            'offset': 'fixed log(q)', 'l2': old.L2, 'initial': [0.] * k,
            'bounds': [list(old.BOUNDS)] * k, 'options': old.OPTIONS, 'train_years': list(years),
            'train_from': str(train.race_date.min()), 'train_through': str(train.race_date.max()),
            'train_rows': len(train), 'train_races': int(train.race_id.nunique()),
            'train_identity_sha256': frame_hash(train, IDENTITY),
            'train_all_features_sha256': frame_hash(train, MODEL_COLUMNS),
            'train_teacher_sha256': frame_hash(teacher, IDENTITY + ['y_win']),
            'train_full_feature_teacher_sha256': frame_hash(allvalues, MODEL_COLUMNS + ['y_win']),
            'training_teacher_basis': 'saved_research_teacher_not_formal_settlement',
            'optimizer': {'success': True, 'status': int(result.status), 'iterations': int(result.nit),
                          'evaluations': int(result.nfev), 'objective': value, 'gradient': gradient.tolist(),
                          'projected_gradient': projected.tolist(),
                          'projected_gradient_inf': float(np.abs(projected).max()),
                          'elapsed_seconds': time.monotonic() - started}, **FLAGS}


def apply_calibrator(test, record):
    model_frame(test, [record['year']], record['year'], False)
    require(record['train_years'] == list(range(TRAIN_START, record['year'])) and
            record['train_through'] < f"{record['year']}-01-01", 'apply_model_cutoff')
    return old.apply_calibrator(test, record)


def stage_parameters(summary, years=YEARS):
    rows = summary['regimes']['preweight']['annual_stage_fits']
    result = {}
    for year in years:
        found = [r for r in rows if r['year'] == year]
        require(len(found) == 1, 'stage_year_missing_or_duplicate')
        row = found[0]
        require(not row['fallback'] and row['fit_through'] < f'{year}-01-01' and
                all(np.isfinite(row[k]) and row[k] > 0 for k in ('lambda2', 'lambda3')), 'stage_not_fixed_prior')
        result[year] = row
    return result


def display_heads(frame, probability, parameters):
    p = frame[probability].to_numpy(float)
    require(np.isfinite(p).all() and (p > 0).all() and (p <= 1).all(), 'display_invalid_win')
    top2, top3 = np.empty(len(frame)), np.empty(len(frame))
    starts, _ = old.segments(frame)
    for start, end in zip(starts, np.r_[starts[1:], len(frame)], strict=True):
        year = int(frame.year.iloc[start])
        require(frame.year.iloc[start:end].eq(year).all(), 'display_race_year')
        row = parameters[year]
        # Same eps=0 clip/normalization used only for the original assemble tail.
        normalized = np.clip(p[start:end], 0., 1.)
        normalized = normalized / float(normalized.sum())
        top2[start:end], top3[start:end] = harville_topk(normalized.tolist(),
            lambda2=row['lambda2'], lambda3=row['lambda3'])
    heads = np.c_[p, top2, top3]
    require(np.isfinite(heads).all() and (heads >= 0).all() and (heads <= 1).all() and
            (np.diff(heads, axis=1) >= -1e-10).all(), 'display_head_domain')
    require(np.allclose(np.add.reduceat(heads, starts), [1, 2, 3], rtol=0, atol=1e-8),
            'display_head_sums')
    return top2, top3


def read_settlement(predictions, seal_path):
    receipt = json.loads(Path(seal_path).read_text())
    require(receipt['all_prediction_and_selection_files_readback_exact'] is True,
            'missing_prediction_selection_seal')
    for record in receipt['files'].values():
        require(record['readback_exact'] and sha(record['path']) == record['sha256'], 'changed_sealed_output')
    columns = IDENTITY + ['year', 'y_win', 'y_top2', 'y_top3']
    facts = pd.read_parquet(ROOT / PREPARED, columns=columns, filters=[('year', 'in', list(YEARS))])
    frame = predictions.merge(facts, on=IDENTITY + ['year'], how='left', validate='one_to_one')
    require(len(frame) == len(predictions) and frame[columns].notna().all().all(), 'settlement_missing')
    for head, expected in [('win', 1), ('top2', 2), ('top3', 3)]:
        require(frame[f'y_{head}'].isin([0, 1]).all() and
                frame.groupby('race_id')[f'y_{head}'].sum().eq(expected).all(), 'invalid_research_target_cardinality')
    require((np.diff(frame[['y_win', 'y_top2', 'y_top3']].to_numpy(float), axis=1) >= 0).all(),
            'research_target_monotonicity')
    frame['win_return_yen'] = (np.round(frame.closing_win_odds * 100) * frame.y_win).astype('int64')
    frame['evaluation_teacher_basis'] = 'saved_research_teacher_not_formal_settlement'
    frame['price_basis'] = 'closing_win_odds_times100_proxy_not_official_payout'
    return frame
