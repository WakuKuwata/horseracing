import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_stack_refit_20261105/fit.py"
spec = importlib.util.spec_from_file_location("vstack_fit_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def frames():
    rows = []
    for year in (2020, 2021, 2022):
        for horse in range(3):
            rows.append(dict(race_id=f"{year}01010101", horse_id=f"h{horse}", horse_number=horse+1,
                race_date=f"{year}-01-01", year=year, field_size=3, won=horse == 0,
                q=[.2, .3, .5][horse], p_mev=[.3, .4, .3][horse],
                p_pred_preweight=[.4, .4, .2][horse], p_pred_full=[.5, .2, .3][horse],
                p_variant_preweight=[.6, .3, .1][horse], p_variant_full=[.1, .3, .6][horse]))
    return pd.DataFrame(rows)


def fake_optimizer(calls):
    def fit(frame, columns, initial):
        calls.append((frame.copy(), list(columns), list(initial)))
        theta = np.asarray([.7, .2] if len(columns) == 2 else [.7, .2, .1])
        info = dict(coefficients=dict(zip(columns, theta.tolist(), strict=True)),
            train_nll=2. if len(columns) == 2 else 1.9, converged=True, iterations=1, projected_gradient_max=0.)
        return theta, info, {"theta": theta.tolist()}
    return fit


def test_exact_five_fits_share_reduced_initial_and_variant_columns_only():
    train, test = F.split_year(frames(), 2022)
    calls = []
    records, receipts, probabilities = F.fit_one_year(train, test, optimizer=fake_optimizer(calls))
    assert len(calls) == len(records) == len(receipts) == len(probabilities) == 5
    assert calls[0][2] == [1., 0.]
    assert all(c[2] == [.7, .2, 0.] for c in calls[1:])
    for c in calls:
        assert c[0].year.max() == 2021
    np.testing.assert_array_equal(calls[3][0].p_pred_preweight, train.p_variant_preweight)
    np.testing.assert_array_equal(calls[4][0].p_pred_full, train.p_variant_full)
    np.testing.assert_array_equal(calls[1][0].p_pred_preweight, train.p_pred_preweight)
    pd.testing.assert_frame_equal(train, frames().loc[frames().year.lt(2022)])


def test_test_labels_do_not_change_fitted_inputs_or_probabilities():
    train, test = F.split_year(frames(), 2022)
    a, b = [], []
    first = F.fit_one_year(train, test, optimizer=fake_optimizer(a))
    altered = test.copy()
    altered["won"] = ~altered.won
    second = F.fit_one_year(train, altered, optimizer=fake_optimizer(b))
    for ca, cb in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(ca[0], cb[0], check_exact=True)
        assert ca[1:] == cb[1:]
    for key in first[2]:
        np.testing.assert_array_equal(first[2][key], second[2][key])


def test_missing_warmup_future_cutoff_and_unknown_year_rejected():
    frame = frames()
    with pytest.raises(ValueError, match="cutoff|warmup"):
        F.split_year(frame.loc[frame.year.ne(2020)], 2022)
    with pytest.raises(ValueError, match="year"):
        F.split_year(frame, 2020)
    train, test = F.split_year(frame, 2022)
    train.loc[:, "race_date"] = "2022-01-01"
    with pytest.raises(ValueError, match="strictly"):
        F.fit_one_year(train, test, optimizer=fake_optimizer([]))


def test_original151_objective_gradient_matches_finite_difference():
    train, _ = F.split_year(frames(), 2022)
    starts, ridx = F.A.group_structure(train)
    x = np.log(train[["q", "p_mev", "p_pred_preweight"]].to_numpy(float))
    wins = np.flatnonzero(train.won.to_numpy(bool))
    theta = np.asarray([.7, .2, .1])
    _, gradient = F.A.objective(theta, x, starts, ridx, wins)
    numeric = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6
        numeric.append((F.A.objective(theta+step, x, starts, ridx, wins)[0]-F.A.objective(theta-step, x, starts, ridx, wins)[0])/2e-6)
    np.testing.assert_allclose(gradient, numeric, atol=2e-10, rtol=0)
