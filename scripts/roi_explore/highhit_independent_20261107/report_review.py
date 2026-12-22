"""Check every numerical Markdown table cell against frozen scoring outputs."""
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/highhit-independent-20261107'
MAIN = ROOT / 'artifacts/highhit-win-place-20261107'
REPORT = ROOT / 'docs/research/highhit-win-place-20261107.md'


def load(path):
    return json.loads(Path(path).read_text())


def pct(value):
    return f'{100*value:.2f}%'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    text = REPORT.read_text()
    tables = []
    for block in text.split('\n\n'):
        lines = [line for line in block.splitlines() if line.startswith('|')]
        if lines:
            rows = [[cell.strip() for cell in line.strip('|').split('|')] for line in lines]
            tables.append(rows[2:])
    assert len(tables) == 6
    a = load(MAIN/'win_proxy/result.json')
    b = load(MAIN/'place_official/result.json')
    all_result = load(MAIN/'calibration_all/result.json')
    p = load(MAIN/'prepare-summary.json')['cohorts']
    expected = []
    pop = []
    for title, key, settlement in [
        ('確率信頼性', 'calibration_all', '精算なし'),
        ('単勝・主', 'win_proxy', '保存確定単勝×勝利による近似'),
        ('複勝・主／同馬比較', 'place_official', '複勝は公式配当、単勝は確定単勝近似'),
        ('両公式・小標本診断', 'both_official', '両券種とも公式払戻')]:
        v = p[key]
        pop.append([title, v['from']+'〜'+v['to'], f"{v['races']:,}", f"{v['rows']:,}", f"{v['days']:,}", settlement])
    expected.append(pop)
    main_rows = []
    primary = [r for d in [a, b] for r in d['policies'] if r['primary']]
    for v in primary:
        title = ('単勝' if v['ticket']=='win' else '複勝') + f"確率≥{round(v['threshold']*100)}%"
        ci = v['intervals']['roi']['ci']
        main_rows.append([title, f"{v['n']:,}／{v['hits']:,}", pct(v['mean_p']), pct(v['hit_rate']), pct(v['roi']),
                          pct(ci[0])+'〜'+pct(ci[1]), pct(v['race_coverage']), f"{v['profit_yen']:,.0f}円", str(v['max_loss_streak'])])
    expected.append(main_rows)
    expected.append([[h, f"{v['binary_logloss']:.6f}", f"{v['brier']:.6f}", f"{100*v['ece_20_equal_width']:.3f}%"]
                     for h, v in all_result['calibration_cohort']['heads'].items()])
    band_rows = []
    for cohort, head, title in [('win_proxy', 'win', '単勝'), ('place_official', 'place', '複勝')]:
        for v in load(MAIN/cohort/'band.json'):
            if v['head'] == head:
                band_rows.append([f"{title} {round(v['lower']*100)}%〜{round(v['upper']*100)}%", f"{v['n']:,}",
                                  pct(v['mean_p']), pct(v['hit_rate']), pct(v['roi'])])
    expected.append(band_rows)
    lookup = {v['policy']: v for v in b['policies']}
    same_rows = []
    for head, title in [('win', '単勝'), ('place', '複勝')]:
        for t in ([20, 30, 40] if head == 'win' else [50, 60, 70]):
            left, right = lookup[f'{head}_ge_{t:03d}__win'], lookup[f'{head}_ge_{t:03d}__place']
            assert left['n'] == right['n']
            same_rows.append([f'{title}確率≥{t}%', f"{left['n']:,}", pct(left['hit_rate']), pct(left['roi']), pct(right['hit_rate']), pct(right['roi'])])
    expected.append(same_rows)
    annual_rows = []
    for cohort in ['win_proxy', 'place_official']:
        for v in load(MAIN/cohort/'annual.json'):
            if v['primary']:
                annual_rows.append([v['policy'], str(v['year']), f"{v['n']:,}", pct(v['hit_rate']), pct(v['roi']), f"{v['profit_yen']:,.0f}円"])
    expected.append(annual_rows)
    for i, (actual, target) in enumerate(zip(tables, expected)):
        assert actual == target, (i, [(x, y) for x, y in zip(actual, target) if x != y])
    place70 = lookup['place_ge_070__place']
    average = place70['return_yen']/place70['hits']
    breakeven = 100/average
    for value in [f'{average:.2f}円', pct(breakeven), f"{place70['races']:,}/{p['place_official']['races']:,}", f"{place70['days']}/{p['place_official']['days']}開催日"]:
        assert value in text, value
    for phrase in ['当時の本番で購入判断時に保存した予測ではなく', 'ens15によるS1〜S5注目条件とは別系列', '購入価格としてEV選抜することは禁止', '最大連敗・最大DDは日付/race_id/馬番順', '未参照の前向き証明']:
        assert phrase in text, phrase
    assert all(v['roi'] < 1 and v['intervals']['roi']['ci'][1] < 1 for v in primary)
    result = {'status': 'PASS', 'tables': len(tables), 'rows': sum(map(len, tables)), 'cells': sum(len(row) for t in tables for row in t),
              'all_primary_roi_point_and_ci_upper_below_one': True, 'average_hit_payout': average, 'realized_breakeven_hit_rate': breakeven,
              'report_sha256': sha(REPORT), 'source_sha256': sha(__file__), 'new_fits': 0}
    with (OUT/'report-review.json').open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
