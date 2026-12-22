"""Exploratory time-forward comparison of fixed market rules and saved forecasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/sk-10am-long-purchase-policies-hjc-20261126/paired-predictions-and-tickets.parquet'
OUT = ROOT / 'artifacts/rule-only-roi-comparison-20261128'


def main():
    d = pd.read_parquet(SOURCE)
    assert len(d) == 525967 and d.race_id.nunique() == 37605
    assert not d.duplicated(['race_id', 'horse_id']).any()
    assert (d.actual_return_yen == np.where(d.won, d.win_payoff_yen, 0)).all()
    rank = d.odds.groupby(d.race_id, sort=False).rank(method='min')
    rules = {f'rank_{i}': rank.eq(i).to_numpy() for i in range(1, 11)}
    for lo, hi in [(1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, np.inf)]:
        rules[f'odds_{lo}_{hi}'] = (d.odds.ge(lo) & d.odds.lt(hi)).to_numpy()
    y = d.year.to_numpy()
    payout = d.actual_return_yen.to_numpy()
    chosen = np.zeros(len(d), dtype=bool)
    selections = {}
    # Each year's entire candidate policy is selected exclusively using earlier years.
    for year in range(2013, 2027):
        past, future = y < year, y == year
        ranked = []
        for name, mask in rules.items():
            train = past & mask
            n = int(train.sum())
            if n >= 300:
                ranked.append((float(payout[train].sum() / (100 * n)), name, n))
        best = max(ranked, key=lambda x: (x[0], x[1]))
        selections[str(year)] = {'rule': best[1], 'past_bets': best[2], 'past_roi': best[0]}
        chosen |= future & rules[best[1]]
    limit = np.where(rank.ge(10), 1.4, 1.2)
    methods = {'favorite': rules['rank_1'], 'past_best_rule': chosen,
               'display_model_120': (d.p_win_10am * d.odds > 1.2).to_numpy(),
               'payout_model_120': (d.p_win_10am * d.winner_payout_multiplier > 1.2).to_numpy(),
               'payout_model_rank_threshold': (d.p_win_10am * d.winner_payout_multiplier > limit).to_numpy()}
    def calc(mask):
        n = int(mask.sum()); ret = int(payout[mask].sum()); cost = n * 100
        return {'bets': n, 'return_yen': ret, 'profit_yen': ret - cost, 'roi': ret / cost if cost else None}
    def summary(scope):
        return {'races': int(d.loc[scope, 'race_id'].nunique()),
                'methods': {name: calc(scope & m) for name, m in methods.items()}}
    years = {str(i): summary(y == i) for i in range(2013, 2027)}
    scope = y >= 2013
    recent = y >= 2024
    daily = pd.DataFrame({'date': d.race_date})
    for name, mask in methods.items():
        daily[name + '_n'] = (mask & scope).astype(int)
        daily[name + '_ret'] = np.where(mask & scope, payout, 0)
    daily = daily.loc[scope].groupby('date').sum()
    rng = np.random.default_rng(20261128)
    intervals = {}
    for target in ('past_best_rule', 'favorite'):
        diffs = []
        for _ in range(2000):
            sample = rng.integers(0, len(daily), len(daily))
            sums = daily.iloc[sample].sum()
            a = sums[target + '_ret'] / (100 * sums[target + '_n'])
            b = sums['payout_model_rank_threshold_ret'] / (100 * sums['payout_model_rank_threshold_n'])
            diffs.append(a - b)
        intervals[target] = np.quantile(diffs, [0.025, 0.975]).tolist()
    report = {'source': str(SOURCE), 'scope': '2013-01-05 to 2026-11-01',
              'source_limit': 'retrospective JRDB 10am prices, historical exact delivery not proven',
              'rule_candidates': list(rules), 'rule_selection': 'max prior-years aggregate ROI, at least 300 bets',
              'selections': selections, 'yearly': years, 'overall': summary(scope), 'recent_2024_2026': summary(recent),
              'paired_day_bootstrap_roi_delta_vs_payout_rank_threshold': intervals}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'overall': report['overall'], 'recent': report['recent_2024_2026'],
                      'selections': selections, 'intervals': intervals}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
