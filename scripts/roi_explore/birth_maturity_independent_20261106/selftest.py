"""Synthetic-only birth history, calendar boundaries, leave-self-out and scoring."""
from common import OWN, ROOT, sha, write, sources
import numpy as np
import pandas as pd
from features_oracle import build, resolve, day, EXTRA, LAST, MONTH_DAYS
from metrics_oracle import accuracy, policy_pair


def fixture():
    events = pd.DataFrame([
        ('a', '2017-01-01', '2019-06-01'),
        ('b', '2017-05-01', '2019-07-01'),
        ('c', '2016-02-01', '2018-05-01'),
        ('conflict', '2017-03-01', '2019-01-01'),
        ('conflict', '2017-04-01', '2020-01-01'),
        ('old', '1980-01-01', '2000-01-01'),
    ], columns=['horse_id', 'birth_date', 'first_observed_date'])
    target = pd.DataFrame({'race_id': ['r'] * 5, 'horse_id': ['a', 'b', 'c', 'unknown', 'conflict'],
                           'race_date': ['2020-01-01'] * 5, 'odds': [2., 5., 3., 9., 10.], 'won': [True, False, False, False, False]})
    return events, target


def rejects(call):
    try:
        call()
    except (AssertionError, ValueError, TypeError):
        return
    raise AssertionError('Invalid input was not rejected')


def run():
    cases = []
    events, target = fixture()
    graph = build(events, target)
    assert graph[KEY := ['race_id', 'horse_id']].equals(target[KEY])
    assert graph.loc[0, EXTRA[0]] == (day('2020-01-01') - day('2017-01-01')) / MONTH_DAYS
    cases.append('exact_age_days_over_fixed_month_days')
    assert graph.loc[0, 'birth_peer_count'] == 2
    expected = ((day('2017-05-01') + day('2017-03-01')) / 2 - day('2017-01-01')) / MONTH_DAYS
    assert abs(graph.loc[0, EXTRA[1]] - expected) < 1e-12
    cases.append('same_birthyear_known_peers_only_focal_excluded')
    assert graph.loc[0, EXTRA[1]] > 0 and graph.loc[1, EXTRA[1]] < 0
    cases.append('positive_means_focal_older_than_peers')
    assert graph.loc[2, 'birth_peer_count'] == 0 and pd.isna(graph.loc[2, EXTRA[1]])
    assert pd.notna(graph.loc[2, EXTRA[0]])
    cases.append('different_birthyear_no_peer_NaN_not_zero')
    assert graph.loc[3, EXTRA].isna().all() and pd.isna(graph.loc[3, LAST])
    cases.append('unknown_horse_no_alias_or_fill')
    assert graph.loc[4, 'birth_reason'] == 'known_prior_DOB' and pd.isna(graph.loc[4, 'birth_conflict_observed_date'])
    cases.append('same_day_conflict_does_not_change_current_day')
    later = build(events, target.assign(race_date='2020-01-02'))
    assert later.loc[4, EXTRA].isna().all() and later.loc[4, 'birth_reason'] == 'conflicting_prior_DOB'
    assert later.loc[4, 'birth_first_observed_date'] == pd.Timestamp('2019-01-01')
    assert later.loc[4, 'birth_conflict_observed_date'] == pd.Timestamp('2020-01-01') and pd.isna(later.loc[4, LAST])
    cases.append('prior_conflict_unknown_retains_diagnostic_source_dates')
    same_day = build(events, target.iloc[:1].assign(race_date='2019-06-01'))
    assert same_day.loc[0, EXTRA].isna().all()
    cases.append('first_observation_same_day_unknown')
    assert build(events, target.iloc[:1].assign(race_date='2019-06-02')).loc[0, 'birth_reason'] == 'known_prior_DOB'
    cases.append('first_observation_available_next_day')
    changed = pd.concat([events, pd.DataFrame([('a', '2017-08-01', '2021-01-01')], columns=events.columns)], ignore_index=True)
    pd.testing.assert_frame_equal(graph, build(changed, target), check_exact=True)
    cases.append('future_conflict_cannot_retroactively_change_features')
    short = events.loc[events.first_observed_date.lt('2020-01-01')]
    pd.testing.assert_frame_equal(graph, build(short, target), check_exact=True)
    cases.append('prefix_truncation_equivalence')
    altered = target.assign(odds=np.inf, won=False)
    pd.testing.assert_frame_equal(graph, build(events, altered), check_exact=True)
    cases.append('target_results_and_prices_unused')
    assert graph.loc[0, LAST] == pd.Timestamp('2019-07-01')
    assert graph.loc[0, 'birth_peer_last_source_date'] == pd.Timestamp('2019-07-01')
    assert graph.loc[0, 'birth_first_observed_date'] == pd.Timestamp('2019-06-01')
    cases.append('combined_source_max_and_peer_max_exclude_focal')
    shuffled = target.iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(build(events, shuffled), graph.iloc[::-1].reset_index(drop=True), check_exact=True)
    cases.append('row_order_and_field_permutation_equivariance')
    leap = pd.DataFrame([('leap', '2016-02-29', '2018-01-01')], columns=events.columns)
    age = build(leap, target.iloc[:1].assign(horse_id='leap', race_date='2020-03-01'))
    assert age.loc[0, EXTRA[0]] == 1462 / MONTH_DAYS
    cases.append('leap_day_exact_calendar_age')
    old = build(events, target.iloc[:1].assign(horse_id='old'))
    assert old.loc[0, 'birth_reason'] == 'age_out_of_range' and old.loc[0, EXTRA].isna().all()
    cases.append('broad_fixed_age_sanity_unknown')
    rejects(lambda: build(pd.concat([events, events.iloc[:1]], ignore_index=True), target))
    cases.append('duplicate_horse_DOB_event_rejected')
    invalid = events.copy(); invalid.loc[0, 'birth_date'] = '2019-06-01'
    rejects(lambda: build(invalid, target)); cases.append('birth_must_predate_observation')
    rejects(lambda: build(events, pd.concat([target, target.iloc[:1]], ignore_index=True)))
    cases.append('duplicate_target_key_rejected')
    bad = target.copy(); bad.loc[0, 'race_date'] = '2020-01-02'
    rejects(lambda: build(events, bad)); cases.append('same_race_mixed_dates_rejected')
    all_unknown = build(events.iloc[:0], target)
    assert all_unknown[EXTRA].isna().all().all() and all_unknown[LAST].isna().all()
    cases.append('empty_events_whole_field_remains_NaN')
    f = pd.DataFrame({'race_id': ['r1'] * 3 + ['r2'] * 3, 'horse_id': ['a', 'b', 'c'] * 2,
        'horse_number': [1, 2, 3] * 2, 'race_date': pd.to_datetime(['2020-01-01'] * 3 + ['2020-01-02'] * 3),
        'year': [2020] * 6, 'odds': [3., 6., 10.] * 2, 'payout_yen': [300., 0., 0.] * 2,
        'y_win': [1, 0, 0] * 2, 'y_top2': [1, 1, 0] * 2, 'y_top3': [1, 1, 1] * 2, 'complete_results': [True] * 6})
    for arm, p in [('control', [.4, .3, .3]), ('static', [.5, .3, .2]), ('variant', [.6, .25, .15])]:
        f[arm + '_p'] = p * 2
    assert accuracy(f, 40)['contrasts']['variant_minus_static']['differences']['winner_nll'] < 0
    for policy in ('budget1000', 'flat100'):
        stats, records = policy_pair(f, policy, 40)
        assert records['variant'][1].sum() > 0 and stats['contrasts']['variant_minus_static']['undefined_roi_replicates'] == 0
    assert accuracy(f.iloc[:3].reset_index(drop=True), 40)['contrasts']['variant_minus_static']['nll_difference_family95_ci'] is None
    cases.append('independent_purchase_daybootstrap_and_single_day_unknown')
    write(OWN / 'selftest.json', {'status': 'PASS', 'synthetic_cases': len(cases), 'cases': cases,
        'new_fits': 0, 'historical_scores': 0, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources()}})
    print(f'PASS independent synthetic {len(cases)} cases; historical scores0/fits0', flush=True)


if __name__ == '__main__':
    run()
