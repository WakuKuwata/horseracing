"""New normalization boundaries only; no feature build or model inference."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location('corner_gate', Path(__file__).with_name('features.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_one_dimensional_only_existing_values_and_copy():
    array = np.array([4, 2, 1])
    source = pd.DataFrame({'corner_orders': [array, [], (), None, 'unparseable', np.array([])],
                           'other': list(range(6))})
    restored, counts = M.normalize_corner_orders(source)
    assert isinstance(source.corner_orders.iloc[0], np.ndarray)
    np.testing.assert_array_equal(source.corner_orders.iloc[0], [4, 2, 1])
    assert restored.corner_orders.tolist() == [[4, 2, 1], [], (), None, 'unparseable', []]
    pd.testing.assert_series_equal(restored.other, source.other, check_exact=True)
    assert counts == {'ndarray': 2, 'empty_ndarray': 1, 'other_unchanged': 4}


def test_multidimensional_is_not_flattened_or_imputed():
    source = pd.DataFrame({'corner_orders': [np.array([[1, 2]])]})
    with pytest.raises(ValueError, match='non-one-dimensional-corner-array'):
        M.normalize_corner_orders(source)
    assert source.corner_orders.iloc[0].shape == (1, 2)
