"""Independent closed-form reconstruction of saved original six-member heads."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/highhit-independent-20261107'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive(p, l2, l3):
    a, b = p ** l2, p ** l3
    denominator2 = a.sum() - a
    t2 = p + a * (np.sum(p / denominator2) - p / denominator2)
    denominator3 = b.sum() - b[:, None] - b[None, :]
    pairs = (p / denominator2)[:, None] * a[None, :] / denominator3
    np.fill_diagonal(pairs, 0.0)
    t3 = t2 + b * (pairs.sum() - pairs.sum(axis=0) - pairs.sum(axis=1))
    return np.column_stack([p, t2, t3])


def run():
    path = ROOT / 'artifacts/track-variant-mixture-20261105/mixture-preweight.parquet'
    expected = '435c4fd9570e6e91a179bcd3c09f52c17262630fb38181e950adb14a58fdc17f'
    assert sha(path) == expected
    columns = ['race_id', 'horse_id', 'race_date'] + [f'control_p_{h}' for h in ['win', 'top2', 'top3']] + [f'control_member_{i}_win' for i in range(6)]
    f = pd.read_parquet(path, columns=columns)
    f = f.loc[f.race_date.ge('2021-01-01') & f.race_date.le('2026-08-23')].reset_index(drop=True)
    topk_path = ROOT / 'artifacts/132-accuracy-first-batch/topk/summary.json'
    fits = json.loads(topk_path.read_text())['regimes']['preweight']['annual_stage_fits']
    fits = {r['year']: r for r in fits}
    maximum_error = 0.0
    mean_error = 0.0
    sums_error = 0.0
    head_cols = [f'control_p_{h}' for h in ['win', 'top2', 'top3']]
    components = [f'control_member_{i}_win' for i in range(6)]
    for _, g in f.groupby('race_id', sort=False):
        year = int(g.race_date.iloc[0][:4])
        fit = fits[year]
        assert not fit['fallback'] and fit['fit_through'] < f'{year}-01-01'
        p = g.control_p_win.to_numpy(float)
        assert np.isfinite(p).all() and (p > 0).all()
        mean_error = max(mean_error, float(np.max(abs(p - g[components].to_numpy(float).mean(axis=1)))))
        heads = derive(p, fit['lambda2'], fit['lambda3'])
        maximum_error = max(maximum_error, float(np.max(abs(heads - g[head_cols].to_numpy(float)))))
        sums_error = max(sums_error, float(np.max(abs(heads.sum(axis=0) - np.minimum([1, 2, 3], len(g))))))
    assert maximum_error < 1e-12 and mean_error < 1e-12 and sums_error < 1e-8
    result = {'status': 'PASS', 'rows': len(f), 'races': int(f.race_id.nunique()), 'maximum_head_error': maximum_error, 'maximum_six_member_mean_error': mean_error, 'maximum_head_sum_error': sums_error, 'method': 'independent matrix pair-total-minus-row-and-column formulation, no production helpers', 'input_sha256': {str(path.relative_to(ROOT)): sha(path), str(topk_path.relative_to(ROOT)): sha(topk_path)}, 'source_sha256': sha(__file__), 'fits': {str(k): v for k, v in fits.items() if k >= 2021}, 'new_fits': 0, 'native_predictions': 0}
    (OUT / 'heads-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['fits', 'input_sha256']}, indent=2))


if __name__ == '__main__':
    run()
