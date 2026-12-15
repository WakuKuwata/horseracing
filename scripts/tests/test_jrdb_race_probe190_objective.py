from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts.jrdb_race_probe190 import objective as O
from horseracing_training.cond_logit import cond_logit_objective, race_softmax


def sample():
    sizes = np.array([2, 3, 4])
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0.0])
    s = np.array([-0.3, 0.7, 1.0, -0.5, 0.1, 0.9, 0.2, -0.3, 0.6])
    return sizes, y, s


def dataset(y, weights=None):
    return SimpleNamespace(get_label=lambda: y, get_weight=lambda: weights)


def test_legacy_loop_oracle_probabilities_gradients_and_hessians():
    rng = np.random.default_rng(190)
    sizes = rng.integers(2, 19, size=100)
    n = sum(sizes)
    s = rng.normal(size=n) * 5
    y = np.zeros(n)
    y[np.r_[0, np.cumsum(sizes)[:-1]]] = 1
    assert np.allclose(
        O.probabilities(s, sizes), race_softmax(s, sizes.tolist()), atol=1e-15, rtol=0
    )
    a = O.conditional_objective(sizes, y)(s, dataset(y))
    b = cond_logit_objective(sizes.tolist())(s, dataset(y))
    for v, w in zip(a, b):
        assert np.allclose(v, w, atol=1e-15, rtol=0)


def test_nll_finite_difference_gradient_and_diagonal_hessian():
    sizes, y, s = sample()
    grad, hess = O.conditional_objective(sizes, y)(s, dataset(y))
    step = 1e-5

    def loss(v):
        return -np.log(O.probabilities(v, sizes)[y == 1]).sum()

    for i in range(len(s)):
        delta = np.zeros(len(s))
        delta[i] = step
        numeric = (loss(s + delta) - loss(s - delta)) / (2 * step)
        assert numeric == pytest.approx(grad[i], abs=1e-9)
        high = O.conditional_objective(sizes, y)(s + delta, dataset(y))[0][i]
        low = O.conditional_objective(sizes, y)(s - delta, dataset(y))[0][i]
        assert (high - low) / (2 * step) == pytest.approx(hess[i], abs=1e-9)


def test_group_shift_and_within_group_permutation_invariance():
    sizes, y, s = sample()
    p = O.probabilities(s, sizes)
    assert np.allclose(
        p, O.probabilities(s + np.repeat([100.0, -100.0, 20.0], sizes), sizes), atol=1e-14, rtol=0
    )
    permutation = np.array([1, 0, 4, 2, 3, 8, 6, 5, 7])
    assert np.allclose(p[permutation], O.probabilities(s[permutation], sizes), atol=1e-15, rtol=0)
    assert np.allclose(np.add.reduceat(p, [0, 2, 5]), 1, atol=1e-15, rtol=0)


def test_extreme_scores_finite_and_hessian_floor():
    sizes = np.array([2, 3])
    s = np.array([10000.0, -10000.0, -10000.0, -10000.0, 10000.0])
    y = np.array([1, 0, 0, 0, 1.0])
    p = O.probabilities(s, sizes)
    g, h = O.conditional_objective(sizes, y)(s, dataset(y))
    assert np.isfinite(p).all() and np.isfinite(g).all() and (h >= 1e-6).all()
    assert np.array_equal(p, [1, 0, 0, 0, 1])


@pytest.mark.parametrize("sizes", [[1, 2], [0, 3], [True, True], [2.0, 3.0], [], [3]])
def test_invalid_group_size_refused(sizes):
    with pytest.raises(ValueError):
        O.probabilities(np.zeros(5), sizes)


@pytest.mark.parametrize(
    "y", [[0, 0, 1, 0, 0], [1, 1, 1, 0, 0], [1, 0, 1, 0.5, 0], [1, 0, 1, np.nan, 0]]
)
def test_missing_tied_or_nonbinary_winner_refused(y):
    with pytest.raises(ValueError):
        O.conditional_objective([2, 3], y)


def test_label_order_and_weights_cannot_change():
    sizes, y, s = sample()
    f = O.conditional_objective(sizes, y)
    with pytest.raises(ValueError, match="LABEL_ORDER"):
        f(s, dataset(1 - y))
    with pytest.raises(ValueError, match="WEIGHTS"):
        f(s, dataset(y, np.ones(len(y))))
    with pytest.raises(ValueError, match="SCORES"):
        f(s * float("inf"), dataset(y))


def test_noncontiguous_groups_and_duplicate_identity_refused():
    with pytest.raises(ValueError, match="CONTIGUOUS"):
        O.sizes_from_ids(["a", "b", "a", "b"])
    frame = pd.DataFrame(
        {
            "race_id": ["a", "a"],
            "horse_id": ["h", "h"],
            "horse_number": [1, 2],
            "race_date": ["2020-01-01"] * 2,
            "won": [1, 0],
        }
    )
    with pytest.raises(ValueError, match="DUPLICATED"):
        O.group_profile(frame)


def test_uint64_size_overflow_and_incomplete_field_refused():
    with pytest.raises(ValueError, match="SIZES"):
        O.probabilities(np.zeros(4), np.array([2**63, 2**63 + 4], dtype=np.uint64))
    frame = pd.DataFrame(
        {
            "race_id": ["a", "a"],
            "horse_id": ["h1", "h2"],
            "horse_number": [1, 2],
            "race_date": ["2020-01-01"] * 2,
            "won": [1, 0],
            "field_size": [3, 3],
        }
    )
    with pytest.raises(ValueError, match="INCOMPLETE"):
        O.group_profile(frame)
