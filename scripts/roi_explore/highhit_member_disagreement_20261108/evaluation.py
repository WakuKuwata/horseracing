"""Fixed eighteen selections and synchronized 134-family day-cluster accounting."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

import data as D

base = D.old.base
BOOTSTRAP = {'b': 40000, 'seed': 20261107, 'alpha': .05 / 134, 'family': 134}
PERIODS = ('main_2024_2026', 'recent_2025_2026')
QUALITY_METRICS = ('winner_nll', 'win_binary_logloss', 'win_brier', 'win_ece20',
                   'top2_binary_logloss', 'top2_brier', 'top3_binary_logloss', 'top3_brier')


def selectors():
    for arm in D.FEATURES:
        for p in (.2, .3, .4):
            for ev in (1., 1.1, 1.2):
                yield f'{arm}__win_ge_{round(p*100):03d}__ev_ge_{round(ev*100):03d}', arm, p, ev


def select_bets(predictions):
    """Strict predictor-only input; no target/payout/source availability in mask."""
    forbidden = [c for c in predictions if c.startswith('y_') or 'return_yen' in c or c in ('hit', 'finish_order')]
    D.require(not forbidden, 'selection_input_contains_outcomes')
    rows = []
    for name, arm, p, ev in selectors():
        probability = predictions[f'p_{arm}']
        chosen = predictions.loc[probability.ge(p) & (probability * predictions.closing_win_odds).ge(ev)]
        result = chosen[D.IDENTITY + ['n', 'year', 'closing_win_odds']].copy()
        result['policy'], result['model'] = name, arm
        result['probability_threshold'], result['ev_threshold'] = p, ev
        result['p'] = chosen[f'p_{arm}'].to_numpy(float)
        result['ev'] = result.p * result.closing_win_odds
        result['stake_yen'] = 100
        for flag, value in D.FLAGS.items():
            result[flag] = value
        rows.append(result)
    return pd.concat(rows, ignore_index=True).sort_values(['policy'] + D.ORDER).reset_index(drop=True)


def year_draws(days, b, seed):
    """Same draw matrix reused for all arms/metrics/periods, stratified by year."""
    D.require(days == sorted(set(days)) and days, 'unordered_or_empty_day_pool')
    rng = np.random.default_rng(seed)
    weights = np.zeros((b, len(days)), dtype=np.int64)
    years = np.array([str(day)[:4] for day in days])
    for year in sorted(set(years)):
        index = np.flatnonzero(years == year)
        weights[:, index] = rng.multinomial(len(index), np.full(len(index), 1 / len(index)), size=b)
    return weights


def sample_ci(values, alpha, undefined=0):
    values = np.asarray(values, float)
    undefined = int(undefined)
    if undefined:
        return {'ci': None, 'undefined_replicates': undefined, 'alpha': alpha}
    D.require(values.ndim == 1 and np.isfinite(values).all(), 'invalid_bootstrap_replicate')
    return {'ci': np.quantile(values, [alpha / 2, 1 - alpha / 2]).tolist(),
            'undefined_replicates': 0, 'alpha': alpha}


def paired_ratio_ci(candidate_return, candidate_count, control_return, control_count, alpha):
    """Subtract ratios after synchronized resampling, never ratio of differences."""
    cr, cn, br, bn = map(lambda x: np.asarray(x, float),
                         (candidate_return, candidate_count, control_return, control_count))
    D.require(cr.shape == cn.shape == br.shape == bn.shape and cr.ndim == 1, 'paired_ratio_shape')
    bad = int(((cn <= 0) | (bn <= 0)).sum())
    if bad:
        return sample_ci(np.empty(0), alpha, bad)
    return sample_ci(cr / (100 * cn) - br / (100 * bn), alpha)


def account(bets, universe):
    value = base.account(bets, universe)
    value['gap_predicted_minus_actual'] = (value['mean_p'] - value['hit_rate']) if value['n'] else None
    return value


def quality(frame, arm):
    if frame.empty:
        return {'rows': 0, 'races': 0, 'days': 0, **dict.fromkeys(QUALITY_METRICS)}
    result = {'rows': len(frame), 'races': int(frame.race_id.nunique()), 'days': int(frame.race_date.nunique())}
    for head in ('win', 'top2', 'top3'):
        pcol = f'p_{arm}' if head == 'win' else f'p_{arm}_{head}'
        p, y = frame[pcol].to_numpy(float), frame[f'y_{head}'].to_numpy(float)
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        result[f'{head}_binary_logloss'] = float(-(y * np.log(clipped) + (1-y) * np.log1p(-clipped)).mean())
        result[f'{head}_brier'] = float(np.square(p-y).mean())
        if head == 'win':
            bins = np.minimum(np.floor(p * 20).astype(int), 19)
            result['winner_nll'] = float(-np.log(p[y == 1]).mean())
            result['win_ece20'] = float(np.abs(np.bincount(bins, weights=p-y, minlength=20)).sum() / len(p))
    return result


def quality_day_arrays(frame, arm, days):
    """Sufficient sums, including bin residuals to recompute nonlinear bootstrap ECE."""
    rows = pd.DataFrame({'race_date': frame.race_date, 'row_count': 1., 'race_count': frame.y_win})
    for head in ('win', 'top2', 'top3'):
        p = frame[f'p_{arm}' if head == 'win' else f'p_{arm}_{head}'].to_numpy(float)
        y = frame[f'y_{head}'].to_numpy(float)
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        rows[f'{head}_binary_logloss'] = -(y * np.log(clipped) + (1-y) * np.log1p(-clipped))
        rows[f'{head}_brier'] = np.square(p-y)
        if head == 'win':
            rows['winner_nll'] = np.where(y == 1, -np.log(p), 0.)
            bins = np.minimum(np.floor(p * 20).astype(int), 19)
            for index in range(20):
                rows[f'bin_{index:02d}'] = np.where(bins == index, p-y, 0.)
    names = [c for c in rows if c != 'race_date']
    return rows.groupby('race_date', sort=True)[names].sum().reindex(days, fill_value=0)


def quality_intervals(frame, weights, days, alpha):
    points = {arm: quality(frame, arm) for arm in D.FEATURES}
    arrays = {arm: quality_day_arrays(frame, arm, days) for arm in D.FEATURES}
    boot = {arm: pd.DataFrame(weights @ values.to_numpy(float), columns=values.columns)
            for arm, values in arrays.items()}
    rows = []
    for metric in QUALITY_METRICS:
        denominator = 'race_count' if metric == 'winner_nll' else 'row_count'
        if metric == 'win_ece20':
            bins = [f'bin_{i:02d}' for i in range(20)]
            control = boot['control'][bins].abs().sum(axis=1) / boot['control'].row_count
            candidate = boot['disagreement'][bins].abs().sum(axis=1) / boot['disagreement'].row_count
        else:
            control = boot['control'][metric] / boot['control'][denominator]
            candidate = boot['disagreement'][metric] / boot['disagreement'][denominator]
        undefined = int(((boot['control'][denominator] <= 0) | (boot['disagreement'][denominator] <= 0)).sum())
        rows.append({'metric': metric, 'candidate_minus_control': points['disagreement'][metric] - points['control'][metric],
                     'interval': sample_ci((candidate-control).to_numpy(), alpha, undefined)})
    daily = []
    for arm, values in arrays.items():
        part = values.reset_index()
        part['model'] = arm
        daily.append(part)
    return points, rows, pd.concat(daily, ignore_index=True)


def absolute_gate(row):
    ci = row['intervals']['roi']['ci']
    return {'n_at_least_300': row['n'] >= 300,
            'purchase_days_at_least_50': row['days'] >= 50,
            'hit_rate_at_least_20pct': row['hit_rate'] is not None and row['hit_rate'] >= .2,
            'race_coverage_at_least_10pct': row['race_coverage'] is not None and row['race_coverage'] >= .1,
            'roi_point_gt_one': row['roi'] is not None and row['roi'] > 1,
            'roi_corrected_lower_gt_one': ci is not None and ci[0] > 1}


def evaluate(frame, selection, b=40000, seed=20261107, alpha=.05/134, family=134):
    D.require(family == 134, 'wrong_family')
    D.require(not selection.duplicated(['policy'] + D.KEYS).any(), 'duplicate_sealed_selection')
    bets = selection.merge(frame[D.KEYS + ['y_win', 'win_return_yen']], on=D.KEYS,
                           how='left', validate='many_to_one')
    D.require(bets[['y_win', 'win_return_yen']].notna().all().all(), 'unsettled_selection')
    bets['hit'] = bets.y_win.astype('int64')
    bets['return_yen'] = bets.win_return_yen.astype('int64')
    bets = bets.drop(columns=['y_win', 'win_return_yen'])
    D.require(np.equal(bets.return_yen > 0, bets.hit == 1).all() and bets.stake_yen.eq(100).all(),
              'selection_accounting_domain')
    days = sorted(frame.race_date.unique())
    weights = year_draws(days, b, seed)
    points, quality_differences, quality_daily = quality_intervals(frame, weights, days, alpha)
    policies, period_rows, annual, daily, boot = [], [], [], [], {}
    lookup = {}
    for name, arm, pthreshold, evthreshold in selectors():
        selected = bets.loc[bets.policy.eq(name)]
        part = selected.assign(count=1., p_sum=selected.p, gap_sum=selected.p-selected.hit)
        names = ['count', 'hit', 'p_sum', 'gap_sum', 'return_yen']
        matrix = base.daily_matrix(part, days, names)
        daily.extend({'policy': name, 'model': arm, 'race_date': str(day),
                      **dict(zip(names, value.tolist(), strict=True))}
                     for day, value in zip(days, matrix, strict=True))
        for label in PERIODS:
            mask = np.array([True if label == PERIODS[0] else str(day)[:4] >= '2025' for day in days])
            universe = frame if label == PERIODS[0] else frame.loc[frame.year.ge(2025)]
            chosen = selected.loc[selected.race_id.isin(universe.race_id)]
            count, hit, _, gap, returns = (weights[:, mask] @ matrix[mask]).T
            row = {'policy': name, 'model': arm, 'period': label,
                   'probability_threshold': pthreshold, 'ev_threshold': evthreshold, **account(chosen, universe)}
            row['intervals'] = {'roi': base.ratio_ci(returns, count*100, alpha),
                                'hit_rate': base.ratio_ci(hit, count, alpha),
                                'gap_predicted_minus_actual': base.ratio_ci(gap, count, alpha)}
            row['absolute_gates'] = absolute_gate(row)
            row['absolute_exploratory_profitability_supported'] = all(row['absolute_gates'].values())
            lookup[name, label], boot[name, label] = row, (returns, count)
            period_rows.append(row)
            if label == PERIODS[0]:
                policies.append(row)
        for year in sorted(frame.year.unique()):
            universe = frame.loc[frame.year.eq(year)]
            chosen = selected.loc[selected.year.eq(year)]
            annual.append({'policy': name, 'model': arm, 'year': int(year), **account(chosen, universe)})
    deltas, cells = [], []
    for _, arm, pthreshold, evthreshold in selectors():
        if arm != 'disagreement':
            continue
        suffix = f'__win_ge_{round(pthreshold*100):03d}__ev_ge_{round(evthreshold*100):03d}'
        candidate_name, control_name = 'disagreement'+suffix, 'control'+suffix
        gates = {}
        for label in PERIODS:
            candidate, control = lookup[candidate_name, label], lookup[control_name, label]
            cr, cn = boot[candidate_name, label]
            br, bn = boot[control_name, label]
            interval = paired_ratio_ci(cr, cn, br, bn, alpha)
            increment = (candidate['roi'] - control['roi']) if candidate['roi'] is not None and control['roi'] is not None else None
            delta = {'candidate_policy': candidate_name, 'control_policy': control_name, 'period': label,
                     'roi_candidate_minus_control': increment,
                     'profit_yen_candidate_minus_control': candidate['profit_yen'] - control['profit_yen'],
                     'bets_candidate_minus_control': candidate['n'] - control['n'], 'interval': interval}
            deltas.append(delta)
            gates[label] = {'absolute': candidate['absolute_gates'],
                            'incremental_roi_corrected_lower_gt_zero': interval['ci'] is not None and interval['ci'][0] > 0}
        absolute = all(all(gates[label]['absolute'].values()) for label in PERIODS)
        incremental = absolute and all(gates[label]['incremental_roi_corrected_lower_gt_zero'] for label in PERIODS)
        cells.append({'policy': candidate_name, 'matched_control': control_name, 'period_gates': gates,
                      'absolute_exploratory_profitability_supported': absolute,
                      'incremental_roi_supported': incremental, **D.FLAGS})
    bymetric = {r['metric']: r for r in quality_differences}
    nll = bymetric['winner_nll']
    accuracy_gates = {'winner_nll_corrected_upper_lt_zero': nll['interval']['ci'] is not None and nll['interval']['ci'][1] < 0,
                      'win_logloss_point_not_worse': bymetric['win_binary_logloss']['candidate_minus_control'] <= 0,
                      'win_brier_point_not_worse': bymetric['win_brier']['candidate_minus_control'] <= 0,
                      'win_ece20_increase_at_most_002': bymetric['win_ece20']['candidate_minus_control'] <= .002}
    accuracy = all(accuracy_gates.values())
    decision = {'status': 'PASS', 'accuracy_gates': accuracy_gates, 'accuracy_continuation_supported': accuracy,
                'cells': cells, 'incremental_roi_supported': any(r['incremental_roi_supported'] for r in cells),
                'joint_exploratory_candidate': accuracy and any(r['incremental_roi_supported'] for r in cells), **D.FLAGS}
    def cohort(x):
        return {'rows': len(x), 'races': int(x.race_id.nunique()), 'days': int(x.race_date.nunique()),
                'from': str(x.race_date.min()), 'through': str(x.race_date.max())}
    reference = frame.rename(columns={'p_win': 'p_raw', 'p_top2': 'p_raw_top2', 'p_top3': 'p_raw_top3'})
    summary = {'status': 'PASS_FINITE_PREVIOUSLY_OBSERVED_EXPLORATORY_SCREEN',
               'cohort': cohort(frame), 'recent_cohort': cohort(frame.loc[frame.year.ge(2025)]),
               'quality': points, 'quality_differences_candidate_minus_control': quality_differences,
               'original_sixmix_reference_quality': quality(reference, 'raw'),
               'annual_quality': [{'year': int(y), 'models': {a: quality(g, a) for a in D.FEATURES}}
                                  for y, g in frame.groupby('year', sort=True)],
               'recent_quality': {a: quality(frame.loc[frame.year.ge(2025)], a) for a in D.FEATURES},
               'policies': policies, 'policy_periods': period_rows, 'paired_roi_differences': deltas,
               'bootstrap': {'b': b, 'seed': seed, 'alpha': alpha, 'family': family,
                             'family_components': {'absolute_policy_intervals': 108, 'quality_differences': 8, 'paired_roi_differences': 18},
                             'year_stratified_shared_day_pool': days,
                             'draw_matrix_sha256': hashlib.sha256(weights.tobytes()).hexdigest(),
                             'zero_purchase_days_included': True, 'any_undefined_replicate_gives_null_CI': True},
               'price_basis': 'saved_closing_price_times100_proxy_not_official_or_executable',
               'teacher_basis': 'previously_observed_saved_research_teacher_not_formal_settlement',
               'native_booster_replay': False, 'member_variance_is_calibrated_uncertainty': False,
               'ordering_caveat': 'race_id within date; verified post-time order unavailable',
               'limitations': ['historical as-of feature and original native-booster availability weaknesses inherited',
                               'recent is an overlapping previously observed period, not independent holdout',
                               'intervals exclude training and previous model-selection/teacher uncertainty'], **D.FLAGS}
    return summary, decision, bets, pd.DataFrame(daily), annual, quality_daily
