"""Only new venue geometry/gradient/cutoff boundaries; no optimizer fits."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location('venue_candidate', Path(__file__).with_name('run.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def frame():
    return pd.DataFrame({'race_id': ['202205010101']*2 + ['202205010102']*4 + ['202208010101']*3,
                         'race_date': ['2024-01-01']*9, 'q': [0.5, 0.5] + [.25]*4 + [1/3]*3,
                         'a': [-1., -2., -1., -2., -3., -4., -1., -2., -3.],
                         'c': [.2, -.2, .1, .2, -.1, -.2, .3, -.1, -.2]})


CONTROL = {'feature_order': ['a', 'c'], 'mean': [0., .1], 'std': [2., .4], 'theta': [.2, -.3]}


def test_race_weight_geometry_and_single_venue():
    f = frame()
    observed, w, h, counts = M.venue_basis(f)
    assert observed == ['05', '08'] and counts == {'05': 2, '08': 1}
    np.testing.assert_allclose(w, [2/3, 1/3], atol=0, rtol=0)
    np.testing.assert_allclose(h@h.T, np.eye(2)-np.outer(w, w)/(w@w), atol=1e-14)
    assert abs(w@(h@np.array([.4]))) < 1e-14
    v, w, h, _ = M.venue_basis(f.iloc[:6])
    assert v == ['05'] and h.shape == (1, 0) and w.tolist() == [1.]


def test_effective_slope_gradient_and_rotated_basis():
    f = frame()
    v, _, h, _ = M.venue_basis(f)
    x, offset = M.design(f, CONTROL, v, h)
    starts, codes = M.D.old.segments(f)
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1.])
    theta = np.array([.23])
    value, gradient = M.objective(theta, x, offset, y, starts, codes, h)
    eps = 1e-6
    hi = M.objective(theta+eps, x, offset, y, starts, codes, h)[0]
    lo = M.objective(theta-eps, x, offset, y, starts, codes, h)[0]
    np.testing.assert_allclose(gradient, [(hi-lo)/(2*eps)], atol=2e-10, rtol=0)
    other, other_gradient = M.objective(-theta, -x, offset, y, starts, codes, -h)
    assert other == value
    np.testing.assert_allclose(other_gradient, -gradient, atol=0, rtol=0)


def test_unseen_legal_venue_zero_and_malformed_fatal():
    f = frame()
    _, _, h, _ = M.venue_basis(f.iloc[:6])
    x, offset = M.design(f, CONTROL, ['05'], h)
    assert x.shape == (9, 0) and np.isfinite(offset).all()
    v, _, basis, _ = M.venue_basis(f)
    unseen = f.copy()
    unseen['race_id'] = '202210010101'
    x, _ = M.design(unseen, CONTROL, v, basis)
    assert np.array_equal(x, np.zeros_like(x))
    bad = f.copy()
    bad.loc[0, 'race_id'] = '202299010101'
    with pytest.raises(ValueError, match='unknown-venue-code'):
        M.venue_codes(bad)


def test_fixed_control_offset_and_application_cutoff():
    f = frame()
    offset, _ = M.fixed_offset(f, CONTROL)
    expected = np.log(f.q) + (f.a/2)*.2 + ((f.c-.1)/.4)*(-.3)
    np.testing.assert_allclose(offset, expected, atol=1e-14, rtol=0)
    v, _, h, _ = M.venue_basis(f)
    record = {'year': 2024, 'train_through': '2023-12-31', 'control': CONTROL,
              'observed_venues': v, 'basis': h.tolist(), 'theta': [0.]}
    np.testing.assert_array_equal(M.apply(f, record), M.D.old.apply_calibrator(f, CONTROL))
    record['train_through'] = '2024-01-01'
    with pytest.raises(ValueError, match='venue-apply-cutoff'):
        M.apply(f, record)
