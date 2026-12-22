import importlib.util
import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('supplement', 'scripts/roi_explore/highhit_forward_capture_independent_20261107/supplement01.py')
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def empty(dtype, ordered=False):
    return pd.Series(pd.Categorical([None, None], categories=pd.Index([], dtype=dtype), ordered=ordered), name='going')


def compare(x, y):
    s.assert_encoded_codec_exact(x.to_frame(), y.to_frame(), 'fake', 'member')


@pytest.mark.parametrize('col', ['going', 'weather'])
def test_only_empty_approved(col):
    compare(empty(object).rename(col), empty('str').rename(col))


def test_exact_normal():
    compare(pd.Series([1., np.nan], name='x'), pd.Series([1., np.nan], name='x'))


def test_wrong_column_rejects():
    with pytest.raises(AssertionError):
        compare(empty(object).rename('track_type'), empty('str').rename('track_type'))


def test_nonempty_categories_rejects():
    with pytest.raises(AssertionError):
        compare(pd.Series(pd.Categorical([None, None], categories=['x']), name='going'), empty('str'))


def test_numeric_difference_rejects():
    with pytest.raises(AssertionError):
        compare(pd.Series([1., 2.], name='going'), pd.Series([1., 3.], name='going'))


def test_ordered_difference_rejects():
    with pytest.raises(AssertionError):
        compare(empty(object, True), empty('str', False))


def test_real_category_value_rejects():
    with pytest.raises(AssertionError):
        compare(pd.Series(pd.Categorical(['x', None]), name='going'), empty('str'))


def test_column_order_rejects():
    x = pd.DataFrame({'going': empty(object), 'x': [1., 2.]})
    with pytest.raises(AssertionError):
        s.assert_encoded_codec_exact(x, x[['x', 'going']], 'fake', 'member')


def test_row_order_rejects():
    x = empty(object)
    with pytest.raises(AssertionError):
        compare(x, empty('str').iloc[::-1])
