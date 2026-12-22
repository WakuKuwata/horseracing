"""Independent prespecified horse subsets; no renormalization or outcome fitting."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OWN, OUT, ROOT, sha, read, begin, close, failure
import bisect
import math
import numpy as np
import pandas as pd

ARMS = ('control', 'static', 'variant')
KEYS = ['race_id', 'horse_id']


def binary_metrics(probabilities, labels):
    if len(labels) == 0:
        return dict(binary_logloss=None, brier=None, ece=None)
    p, y = np.asarray(probabilities, float), np.asarray(labels, float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and np.isin(y, (0, 1)).all()
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    ll = -float(np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
    brier = float(np.square(p - y).mean())
    order = np.argsort(p, kind='stable')
    sorted_p, sorted_y = p[order], y[order]
    n, first, contributions = len(p), 0, []
    for k in range(1, 11):
        cut = k * n // 10
        if cut <= first:
            continue
        end = bisect.bisect_right(sorted_p, sorted_p[cut - 1])
        pred = math.fsum(float(v) for v in sorted_p[first:end]) / (end - first)
        actual = float(sorted_y[first:end].sum()) / (end - first)
        contributions.append((end - first) / n * abs(pred - actual))
        first = end
        if first == n:
            break
    assert first == n
    return dict(binary_logloss=ll, brier=brier, ece=math.fsum(contributions))


def main():
    author = OUT / 'subgroup-diagnostics.json'
    inputs = [Path(__file__), author, OUT / 'protocol.json']
    for cohort in ('long', 'judged389', 'nearpost21'):
        inputs.extend([OUT / ('long-ensemble.parquet' if cohort == 'long' else f'{cohort}-ensemble.parquet'),
            OUT / ('prepared-input.parquet' if cohort == 'long' else f'replay-{cohort}.parquet'),
            OUT / f'graph-{cohort}.parquet'])
    (OWN / 'aux').mkdir(exist_ok=True)
    dest, bindings, started = begin('aux/subgroup-review', inputs)
    try:
        report = read(author)
        assert report['status'] == 'PASS' and report['new_fits'] == report['new_bootstrap_runs'] == report['gate_changes'] == 0
        assert report['whole_field_probabilities_unchanged']
        for name, digest in report['source_and_input_sha256'].items():
            assert sha(ROOT / name) == digest, name
        cohorts = {}; checked = 0
        for cohort in ('long', 'judged389', 'nearpost21'):
            frame = pd.read_parquet(OUT / ('long-ensemble.parquet' if cohort == 'long' else f'{cohort}-ensemble.parquet'))
            meta = pd.read_parquet(OUT / ('prepared-input.parquet' if cohort == 'long' else f'replay-{cohort}.parquet'), columns=KEYS + ['age', 'birth_exact_age_months'])
            graph = pd.read_parquet(OUT / f'graph-{cohort}.parquet', columns=KEYS + ['birth_date'])
            assert not meta.duplicated(KEYS).any() and not graph.duplicated(KEYS).any()
            order = pd.MultiIndex.from_frame(frame[KEYS])
            m = meta.set_index(KEYS).loc[order].reset_index(); g = graph.set_index(KEYS).loc[order].reset_index()
            pd.testing.assert_frame_equal(frame[KEYS], m[KEYS], check_exact=True)
            pd.testing.assert_frame_equal(frame[KEYS], g[KEYS], check_exact=True)
            age = pd.to_numeric(m.age, errors='raise').to_numpy(float); assert np.isfinite(age).all()
            known = g.birth_date.notna().to_numpy(); np.testing.assert_array_equal(known, m.birth_exact_age_months.notna())
            groups = {}
            for group, mask in [('young_le3', age <= 3), ('older_gt3', age > 3), ('dob_known', known), ('dob_unknown', ~known)]:
                labels = frame.y_win.to_numpy(float)[mask]
                arms = {arm: binary_metrics(frame[f'{arm}_p'].to_numpy(float)[mask], labels) for arm in ARMS}
                value = dict(rows=int(np.sum(mask)), wins=int(labels.sum()), arms=arms)
                actual = report['cohorts'][cohort]['groups'][group]
                assert value['rows'] == actual['rows'] and value['wins'] == actual['wins']
                for arm in ARMS:
                    for key, expected in arms[arm].items():
                        stored = actual['arms'][arm][key]
                        assert expected is None and stored is None or expected is not None and stored is not None and abs(expected - stored) < 1e-11, (cohort, group, arm, key, expected, stored)
                        checked += 1
                groups[group] = value
            assert groups['young_le3']['rows'] + groups['older_gt3']['rows'] == len(frame)
            assert groups['dob_known']['rows'] + groups['dob_unknown']['rows'] == len(frame)
            cohorts[cohort] = dict(groups=groups)
        close(dest, bindings, started, {'cohorts': cohorts, 'metric_cells_verified': checked,
            'author_sha256': sha(author), 'new_bootstrap_runs': 0, 'new_native_predictions': 0,
            'no_subgroup_renormalization': True, 'group_membership_independently_joined': True,
            'DOB_known_independently_checked_against_graph': True, 'gate_changes': 0})
    except BaseException as error:
        failure(dest, started, error)
        raise


if __name__ == '__main__':
    main()
