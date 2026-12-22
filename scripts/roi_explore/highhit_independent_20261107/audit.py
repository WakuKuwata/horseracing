"""Independent reconstruction and full scoring audit of high-hit historical diagnostics."""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/highhit-independent-20261107'
MAIN = ROOT / 'artifacts/highhit-win-place-20261107'
INV = ROOT / 'artifacts/highhit-inventory-20261107'
KEYS = ['race_id', 'horse_id']
ORDER = ['race_date', 'race_id', 'horse_number']
EDGES = {'win': [0, .1, .2, .3, .4, .5, .7, 1],
         'place': [0, .2, .4, .5, .6, .7, .8, .9, 1]}
THRESHOLDS = {'win': [.2, .3, .4], 'place': [.5, .6, .7]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def eq(actual, expected, trail='root'):
    if expected is None:
        assert actual is None, (trail, actual, expected)
    elif isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, (trail, key)
            eq(actual[key], value, trail + '.' + str(key))
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), trail
        for i, value in enumerate(expected):
            eq(actual[i], value, trail + f'[{i}]')
    elif isinstance(expected, (float, np.floating)):
        assert np.isclose(actual, expected, atol=1e-10, rtol=1e-10), (trail, actual, expected)
    else:
        assert actual == expected, (trail, actual, expected)


def valid_amount(value, multiplier=1):
    try:
        amount = Decimal(str(value)) * multiplier
        return int(amount) if amount.is_finite() and amount >= 100 and amount == int(amount) else None
    except (ValueError, TypeError, ArithmeticError):
        return None


def payouts(rows, expected, column, multiplier):
    if len(rows) != len(expected):
        return None
    result = {}
    for row in rows.itertuples(index=False):
        number = getattr(row, 'horse_number')
        if pd.isna(number) or int(number) != number or int(number) in result:
            return None
        value = valid_amount(getattr(row, column), multiplier)
        if value is None:
            return None
        result[int(number)] = value
    return result if set(result) == expected else None


def rebuild():
    predpath = ROOT / 'artifacts/track-variant-mixture-20261105/mixture-preweight.parquet'
    p = pd.read_parquet(predpath)
    p = p.loc[p.race_date.between('2021-01-01', '2026-08-23')]
    db = pd.read_parquet(INV / 'db-results.parquet')
    win = pd.read_parquet(INV / 'official-win.parquet')
    place = pd.read_parquet(INV / 'official-place.parquet')
    started = db.loc[db.entry_status.eq('started')]
    dbgroups = dict(tuple(started.groupby('race_id', sort=False)))
    wingroups = dict(tuple(win.groupby('race_id', sort=False)))
    placegroups = dict(tuple(place.groupby('race_id', sort=False)))
    result = []
    for race_id, g in p.groupby('race_id', sort=False):
        d = dbgroups.get(race_id)
        if d is None or not g.complete_results.all() or len(g) < 5 or len(g) != len(d):
            continue
        if set(g.horse_id) != set(d.horse_id) or d.duplicated(KEYS).any():
            continue
        if not d.result_status.isin(['finished', 'stopped']).all():
            continue
        finished = d.loc[d.result_status.eq('finished')]
        if finished.finish_order.isna().any() or finished.finish_order.le(0).any() or finished.finish_order.duplicated().any():
            continue
        d = d.set_index('horse_id').loc[g.horse_id]
        if not np.array_equal(g.horse_number.to_numpy(), d.horse_number.to_numpy()):
            continue
        if not np.array_equal(g.race_date.astype(str).to_numpy(), d.race_date.astype(str).to_numpy()):
            continue
        computed_y = [(d.result_status.eq('finished') & d.finish_order.le(k)).to_numpy(dtype=int) for k in [1, 2, 3]]
        if any(y.sum() != k or not np.array_equal(y, g[f'y_{h}'].to_numpy())
               for k, h, y in zip([1, 2, 3], ['win', 'top2', 'top3'], computed_y)):
            continue
        n = len(g)
        output = g[KEYS + ['race_date', 'horse_number']].copy().reset_index(drop=True)
        output['n'] = n
        for h, y in zip(['win', 'top2', 'top3'], computed_y):
            output[f'p_{h}'] = g[f'control_p_{h}'].to_numpy()
            output[f'y_{h}'] = y
        output['p_place'] = output.p_top2 if n < 8 else output.p_top3
        output['y_place'] = output.y_top2 if n < 8 else output.y_top3
        winners = set(output.loc[output.y_win.eq(1), 'horse_number'].astype(int))
        placers = set(output.loc[output.y_place.eq(1), 'horse_number'].astype(int))
        w = payouts(wingroups.get(race_id, win.iloc[:0]), winners, 'payout_yen', 1)
        t = payouts(placegroups.get(race_id, place.iloc[:0]), placers, 'odds', 100)
        closing = [valid_amount(v, 100) for v in d.closing_win_odds]
        output['closing_eligible'] = all(v is not None for v in closing)
        output['place_official_eligible'] = t is not None
        output['official_pair_eligible'] = w is not None and t is not None
        output['win_return_yen'] = (np.asarray(closing, float) * output.y_win.to_numpy()
                                    if all(v is not None for v in closing) else np.nan)
        output['official_win_return_yen'] = output.horse_number.map(w).fillna(0) if w is not None else np.nan
        output['place_return_yen'] = output.horse_number.map(t).fillna(0) if t is not None else np.nan
        result.append(output)
    f = pd.concat(result, ignore_index=True).sort_values(ORDER).reset_index(drop=True)
    cohorts = {'calibration_all': f, 'win_proxy': f.loc[f.closing_eligible].copy(),
               'place_official': f.loc[f.closing_eligible & f.place_official_eligible].copy(),
               'both_official': f.loc[f.official_pair_eligible].copy()}
    cohorts['both_official']['win_return_yen'] = cohorts['both_official'].official_win_return_yen
    summaries = {}
    for name, expected in cohorts.items():
        actual = pd.read_parquet(MAIN / f'{name}.parquet')
        expected = expected.sort_values(ORDER).reset_index(drop=True)
        actual = actual.sort_values(ORDER).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, atol=1e-12, rtol=0)
        summaries[name] = {'rows': len(actual), 'races': int(actual.race_id.nunique()), 'days': int(actual.race_date.nunique())}
    return cohorts, summaries


def quality(frame):
    heads = {}
    for h in ['win', 'top2', 'top3', 'place']:
        p, y = frame[f'p_{h}'].to_numpy(float), frame[f'y_{h}'].to_numpy(float)
        if len(p) == 0:
            heads[h] = None
            continue
        c = np.clip(p, 1e-15, 1-1e-15)
        counts, diffs = [0] * 20, [0.] * 20
        b = np.minimum(np.floor(p * 20).astype(int), 19)
        for i in range(20):
            mask = b == i
            counts[i] = int(mask.sum())
            diffs[i] = float((y[mask] - p[mask]).sum())
        heads[h] = {'n': len(p), 'hits': int(y.sum()), 'mean_p': float(p.mean()), 'hit_rate': float(y.mean()),
                    'gap_actual_minus_predicted': float((y-p).mean()), 'brier': float(((y-p)**2).mean()),
                    'binary_logloss': float(np.mean(-y*np.log(c)-(1-y)*np.log(1-c))),
                    'ece_20_equal_width': float(sum(abs(v) for v in diffs)/len(p)), 'ece_bin_counts': counts}
    return {'n': len(frame), 'races': int(frame.race_id.nunique()), 'days': int(frame.race_date.nunique()), 'heads': heads}


def account(bets, universe, ticket):
    bets = bets.sort_values(ORDER)
    n = len(bets)
    r = bets[f'{ticket}_return_yen'].to_numpy(float)
    h = bets[f'y_{ticket}'].to_numpy(float)
    p = bets[f'p_{ticket}'].to_numpy(float)
    running = np.cumsum(r-100)
    peak, dd, streak, longest = 0., 0., 0, 0
    for profit, hit in zip(running, h):
        peak = max(peak, profit)
        dd = max(dd, peak-profit)
        streak = streak+1 if hit == 0 else 0
        longest = max(longest, streak)
    races, days = int(bets.race_id.nunique()), int(bets.race_date.nunique())
    all_races, all_days = int(universe.race_id.nunique()), int(universe.race_date.nunique())
    return {'n': n, 'races': races, 'days': days, 'hits': int(h.sum()), 'stake_yen': 100*n,
            'return_yen': float(r.sum()), 'profit_yen': float(r.sum()-100*n),
            'roi': float(r.sum()/100/n) if n else None, 'hit_rate': float(h.mean()) if n else None,
            'mean_p': float(p.mean()) if n else None, 'gap_actual_minus_predicted': float(np.mean(h-p)) if n else None,
            'points_per_100_races': n*100/all_races, 'race_coverage': races/all_races, 'day_coverage': days/all_days,
            'max_loss_streak': longest, 'max_drawdown_yen': dd,
            'top5_removed_profit_yen': float(r.sum()-np.sort(r)[-5:].sum()-100*n),
            'universe_races': all_races, 'universe_days': all_days}


def interval(num, den, alpha):
    missing = int(np.count_nonzero(den <= 0))
    return {'ci': None if missing else np.quantile(num/den, [alpha/2, 1-alpha/2]).tolist(),
            'undefined_replicates': missing, 'alpha': alpha}


def matrix(frame, days, ticket, head=None):
    p = frame[f'p_{ticket if head is None else head}']
    y = frame[f'y_{ticket if head is None else head}']
    m = pd.DataFrame({'race_date': frame.race_date, 'n': 1, 'hits': y, 'gap': y-p,
                      'return': frame[f'{ticket}_return_yen'] if ticket else 0})
    return m.groupby('race_date')[['n', 'hits', 'gap', 'return']].sum().reindex(days, fill_value=0).to_numpy(float)


def audit_scores(cohorts):
    result = {}
    for name, f in cohorts.items():
        folder = MAIN / name
        if not (folder / 'result.json').exists():
            folder = MAIN / f'score-{name}'
        main = load(folder / 'result.json')
        eq(main['calibration_cohort'], quality(f), name + '.quality')
        eq(main['calibration_official_pair_subset'], quality(f.loc[f.official_pair_eligible]), name + '.official_quality')
        for year, part in f.groupby(f.race_date.str[:4], sort=True):
            row = next(v for v in main['annual_quality'] if v['year'] == int(year))
            eq(row, quality(part), name + '.annual_quality.' + year)
        days = sorted(f.race_date.unique())
        counts = np.random.default_rng(20261107).multinomial(len(days), np.repeat(1/len(days), len(days)), 20000)
        alpha = .05 / 18
        annual = load(folder / 'annual.json')
        bet_rows = pd.read_parquet(folder / 'policy-bets.parquet')
        for row in main['policies']:
            selector, threshold, ticket = row['selector_head'], row['threshold'], row['ticket']
            assert threshold in THRESHOLDS[selector]
            selected = f.loc[f[f'p_{selector}'] >= threshold]
            eq(row, account(selected, f, ticket), name + '.' + row['policy'])
            saved = bet_rows.loc[bet_rows.policy.eq(row['policy'])].sort_values(ORDER)
            assert list(zip(saved.race_id, saved.horse_id)) == list(zip(selected.sort_values(ORDER).race_id, selected.sort_values(ORDER).horse_id))
            m = counts @ matrix(selected, days, ticket)
            eq(row['intervals'], {'roi': interval(m[:, 3], m[:, 0]*100, alpha),
                                  'hit_rate': interval(m[:, 1], m[:, 0], alpha), 'gap': interval(m[:, 2], m[:, 0], alpha)}, name + '.' + row['policy'] + '.CI')
            primary = (name == 'win_proxy' and selector == ticket == 'win') or (name == 'place_official' and selector == ticket == 'place')
            assert row['primary'] == primary
            for year, part in f.groupby(f.race_date.str[:4], sort=True):
                values = next(v for v in annual if v['policy'] == row['policy'] and v['year'] == int(year))
                eq(values, account(selected.loc[selected.race_date.str[:4].eq(year)], part, ticket), name + '.annual')
        bands = load(folder / 'band.json')
        for row in bands:
            h, low, high = row['head'], row['lower'], row['upper']
            assert low in EDGES[h] and high in EDGES[h]
            selected = f.loc[f[f'p_{h}'].ge(low) & (f[f'p_{h}'].le(high) if high == 1 else f[f'p_{h}'].lt(high))]
            n = len(selected)
            p, y = selected[f'p_{h}'], selected[f'y_{h}']
            eq(row, {'n': n, 'hits': int(y.sum()), 'races': int(selected.race_id.nunique()), 'days': int(selected.race_date.nunique()),
                     'mean_p': float(p.mean()) if n else None, 'hit_rate': float(y.mean()) if n else None,
                     'gap_actual_minus_predicted': float((y-p).mean()) if n else None}, name + '.band')
            m = counts @ matrix(selected, days, h if h in main['tickets'] else '', head=h)
            eq(row['gap_interval_nominal95'], interval(m[:, 2], m[:, 0], .05), name + '.band.gapCI')
            eq(row['hit_rate_interval_nominal95'], interval(m[:, 1], m[:, 0], .05), name + '.band.hitCI')
            if h in main['tickets']:
                eq(row, {'roi': float(selected[f'{h}_return_yen'].sum()/100/n) if n else None,
                         'stake_yen': n*100, 'return_yen': float(selected[f'{h}_return_yen'].sum()),
                         'profit_yen': float(selected[f'{h}_return_yen'].sum()-100*n)})
                eq(row['roi_interval_nominal95'], interval(m[:, 3], m[:, 0]*100, .05), name + '.band.roiCI')
        result[name] = {'policies': len(main['policies']), 'bands': len(bands), 'annual_rows': len(annual), 'bet_rows': len(bet_rows), 'status': 'PASS'}
    return result


def run(action):
    for name, digest in load(MAIN / 'prepare-protocol.json')['inputs_and_source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    cohorts, sizes = rebuild()
    result = {'status': 'PASS', 'source_sha256': sha(__file__), 'prepared': sizes, 'new_fits': 0}
    if action == 'full':
        result['scores'] = audit_scores(cohorts)
    target = OUT / f'{action}-audit.json'
    with target.open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'full'])
    run(parser.parse_args().action)
