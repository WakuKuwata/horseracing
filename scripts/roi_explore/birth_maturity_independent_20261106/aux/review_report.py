"""Independent rendered-cell audit of final maturity report; no rescoring."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, OUT, OWN, read, write, sha

ARMS = ('control', 'static', 'variant')
LABELS = {'control': '基準77', 'static': '馬場補正V84', 'variant': '月齢追加V86'}
CONTRASTS = {'variant_minus_static': 'V86−V84（主）', 'variant_minus_control': 'V86−基準77（副）'}
METRICS = [('勝者NLL', 'winner_nll'), ('勝率ECE', 'win_ece'), ('勝率binary logloss', 'win_binary_logloss'),
    ('勝率Brier', 'win_brier'), ('Top2 logloss', 'implied_top2_logloss'), ('Top3 logloss', 'implied_top3_logloss'),
    ('Top2 Brier', 'implied_top2_brier'), ('Top3 Brier', 'implied_top3_brier')]


def dec(value, digits=6):
    return 'UNKNOWN' if value is None else format(value, f'.{digits}f')


def pct(value):
    return '—' if value is None else format(100 * value, '.2f') + '%'


def money(value):
    return format(value, '+,.0f') + '円'


def ci(value, scale=1., suffix='', digits=6):
    if value is None:
        return 'UNKNOWN'
    return '[' + ', '.join(format(v * scale, f'+.{digits}f') for v in value) + ']' + suffix


def tables(text):
    found = []; current = []
    for line in text.splitlines() + ['']:
        if line.startswith('|'):
            current.append([v.strip() for v in line.strip('|').split('|')])
        elif current:
            assert len(current) >= 3 and all(set(v) <= {'-', ':'} for v in current[1])
            found.append((current[0], current[2:])); current = []
    return found


def accuracy_rows(report):
    return [[label, *[dec(report['accuracy']['arms'][arm][key]) for arm in ARMS]] for label, key in METRICS]


def policy_rows(report, policies):
    rows = []
    for policy in policies:
        for arm in ARMS:
            p = report['policies'][policy]['arms'][arm]
            rows.append([policy, LABELS[arm], str(p['n_bets']), str(p['n_hits']), format(p['stake_yen'], ',.0f') + '円',
                format(p['return_yen'], ',.0f') + '円', money(p['profit_yen']), pct(p['roi']), format(p['max_drawdown_yen'], ',.0f') + '円'])
    return rows


def contrast_rows(report, policy):
    rows = []
    for name, label in CONTRASTS.items():
        a = report['accuracy']['contrasts'][name]; p = report['policies'][policy]['contrasts'][name]
        rows.append([label, dec(a['differences']['winner_nll']), ci(a['nll_difference_family95_ci']),
            dec(None if p['roi_difference'] is None else p['roi_difference'] * 100, 2), ci(p['roi_difference_family95_ci'], 100, 'pt', 2),
            money(p['profit_difference_yen']), ci(p['profit_difference_per_race_family95_ci'], 1, '円/race', 2)])
    return rows


def main():
    report = ROOT / 'docs/research/birth-maturity-20261106.md'
    paths = [Path(__file__), report, ROOT / 'docs/plan/birth-maturity-20261106.md', OUT / 'report.json', OUT / 'replay-report.json',
        OUT / 'decision.json', OUT / 'input-summary.json', OUT / 'unit-validation.json', OUT / 'protocol.json',
        OUT / 'subgroup-diagnostics.json', ROOT / 'artifacts/birthdate-inventory-20261106/report.json',
        OWN / 'preflight/result.json', OWN / 'full/result.json', OWN / 'selftest.json', OWN / 'replay-annual-review/result.json',
        OWN / 'aux/subgroup-review/result.json']
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    text = report.read_text(); actual = tables(text)
    long = read(OUT / 'report.json'); replay = read(OUT / 'replay-report.json'); decision = read(OUT / 'decision.json')
    summary = read(OUT / 'input-summary.json'); subgroup = read(OUT / 'subgroup-diagnostics.json')
    expected = []
    expected.append([[name, str(c['rows']), str(c['races']), str(c['days']), str(c['audit']['known_rows']),
        pct(c['audit']['known_rows'] / c['rows']), str(c['audit']['relative_known_rows'])] for name, c in summary['cohorts'].items()])
    expected += [accuracy_rows(long), policy_rows(long, ('budget1000', 'flat100')), contrast_rows(long, 'budget1000'), contrast_rows(long, 'flat100')]
    expected.append([[year, *[dec(a['contrasts'][name]['differences']['winner_nll']) for name in CONTRASTS],
        *[pct(long['policies']['budget1000']['by_year'][year][arm]['roi']) for arm in ARMS]] for year, a in long['accuracy_by_year'].items()])
    judged, near = replay['cohorts']['judged389'], replay['cohorts']['nearpost21']
    expected += [accuracy_rows(judged), policy_rows(judged, ('flat100', 'budget1000')), contrast_rows(judged, 'flat100')]
    expected.append([[label, *[str(judged['policies']['flat100']['turnover'][name][key]['n_bets']) + '/' + str(judged['policies']['flat100']['turnover'][name][key]['n_hits'])
        for key in ('added', 'removed', 'common')]] for name, label in CONTRASTS.items()])
    expected += [accuracy_rows(near), policy_rows(near, ('flat100', 'budget1000')), contrast_rows(near, 'flat100')]
    groups = {'young_le3': '3歳以下', 'older_gt3': '4歳以上', 'dob_known': 'DOB既知', 'dob_unknown': 'DOB不明'}
    expected.append([[cohort, label, str(g['rows']), str(g['wins']), LABELS[arm], *[dec(g['arms'][arm][metric]) for metric in ('binary_logloss', 'brier', 'ece')]]
        for cohort, value in subgroup['cohorts'].items() for group, label in groups.items() for g in [value['groups'][group]] for arm in ARMS])
    expected.append([[label, *['支持あり' if decision['contrasts'][name][key] else '支持なし' for key in ('accuracy_supported', 'historical_roi_supported', 'judged_roi_supported')],
        '通過' if decision['contrasts'][name]['followup_eligible'] else '不通過'] for name, label in CONTRASTS.items()])
    expected.append([[policy, LABELS[arm], money(long['policies'][policy]['arms'][arm]['profit_top5_returns_zero_yen'])]
        for policy in ('budget1000', 'flat100') for arm in ARMS])
    assert len(actual) == len(expected) == 16
    cells = 0
    for table_index, ((header, rows), expected_rows) in enumerate(zip(actual, expected)):
        assert rows == expected_rows, (table_index, rows, expected_rows)
        assert all(len(row) == len(header) for row in rows)
        cells += sum(map(len, rows))
    for name, label in CONTRASTS.items():
        d = decision['contrasts'][name]; a = long['accuracy']['contrasts'][name]; p = long['policies']['budget1000']['contrasts'][name]; j = judged['policies']['flat100']['contrasts'][name]
        narrative = f"{label}: 勝者NLL差 {dec(a['differences']['winner_nll'])}、長期主回収率差 {dec(p['roi_difference'] * 100, 2)}pt、長期損益差 {money(p['profit_difference_yen'])}、判断時損益差 {money(j['profit_difference_yen'])}。精度の統計的支持={d['accuracy_supported']}、長期ROIの支持={d['historical_roi_supported']}、点推定の次段階候補資格={d['followup_eligible']}。"
        assert narrative in text
        failed = [k for k, value in d['followup_conditions'].items() if not value]
        assert f"{label}の不通過条件: {', '.join(failed) if failed else 'なし'}。" in text
    audit = read(OWN / 'full/result.json'); preflight = read(OWN / 'preflight/result.json')
    assert audit['status'] == 'PASS' and audit['native_long']['native_models'] == 72 and audit['native_long']['saved_raw_models'] == 48
    assert audit['purchase_ledgers_verified'] == 18 and audit['race_and_day_ledgers_verified'] == 36
    assert len(read(OUT / 'protocol.json')['input_and_source_sha256']) == 655
    assert read(OUT / 'unit-validation.json')['test_count'] == 55 and read(OWN / 'selftest.json')['synthetic_cases'] == 22
    max_error = max(v['graph_differences']['birth_peer_age_advantage_months']['maximum_float64_absolute_difference'] for v in preflight['cohorts'].values())
    assert abs(max_error - 5.64e-14) < 1e-16
    assert all(v['graph_differences'][c]['float32_differing_values'] == 0 for v in preflight['cohorts'].values() for c in ('birth_exact_age_months', 'birth_peer_age_advantage_months'))
    inventory = read(ROOT / 'artifacts/birthdate-inventory-20261106/report.json')
    assert inventory['distinct_horse_DOB_events'] == 172291 and inventory['raw_counts']['raw_lines'] == 1825173 and inventory['conflicting_DOB_horses'] == 0
    assert '89.31%' in text and '48.46%' in text and '31.70%' in text
    caveats = ['NaN自体もDOBの入手可否', 'availabilityだけの対照を別に学習していない', '2026年2歳は既知0頭', '予測日Tより厳密に前',
        '同日・未来の矛盾', 'nk:など別IDへの推測結合もしない', '同出生年内で自馬を除外', '既知相手0ならNaN', '当時の捕捉時刻までは認証しない',
        '既存V7', 'Harville', 'proxy精算', '発走前実行利益ではない', '1開催日の診断', 'CI/Top2/3はUNKNOWN', '無購入ROIはnull',
        '馬の部分集合で再正規化せず', '4群の件数を母集団の人数として合算しない', '既読開発期間', '現行6混合への自動延長0本']
    # The main/sub contrast paragraph describes the V7 increment via84 versus77.
    caveats.remove('既存V7')
    for phrase in caveats:
        assert phrase in text, phrase
    assert not decision['followup_eligible'] and not decision['joint_accuracy_roi_supported'] and not decision['can_adopt']
    assert decision['main_booster_fits'] == 24 and decision['total_new_booster_fits'] == 26 and decision['extension_fits_executed'] == 0
    frozen = read(OUT / 'protocol.json')['input_and_source_sha256']; core = {}
    for directory in ('birth_maturity_20261106', 'birth_maturity_independent_20261106'):
        names = ('features', 'prepare', 'run', 'metrics', 'replay', 'protocol', 'decide') if directory == 'birth_maturity_20261106' else ('common', 'features_oracle', 'selftest', 'metrics_oracle', 'preflight', 'full', 'annual_review')
        for name in names:
            p = ROOT / 'scripts/roi_explore' / directory / f'{name}.py'; relative = str(p.relative_to(ROOT))
            assert sha(p) == frozen[relative]; core[relative] = frozen[relative]
    plan = 'docs/plan/birth-maturity-20261106.md'; assert sha(ROOT / plan) == frozen[plan]; core[plan] = frozen[plan]
    for name, digest in bindings.items():
        assert sha(ROOT / name) == digest, name
    write(OWN / 'aux/report-review.json', {'status': 'PASS', 'report_sha256': sha(report), 'evidence_sha256': bindings,
        'tables_verified': len(actual), 'rows_verified': sum(len(rows) for _, rows in actual), 'display_cells_verified': cells,
        'narrative_caveats_verified': len(caveats), 'frozen_core_and_plan_sha256': core,
        'new_fits': 0, 'new_native_predictions': 0, 'new_bootstrap_runs': 0, 'gate_changes': 0})
    print(f'PASS independent final report16tables/{sum(len(rows) for _, rows in actual)}rows/{cells}cells', flush=True)


if __name__ == '__main__':
    main()
