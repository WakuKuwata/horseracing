import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import build, develop_teacher
from scripts.tests.test_stable_base2007_develop import _rows

ranker = develop_teacher.flat.refinement


def _train(days=6):
    rows = develop_teacher.flat._order(_rows(days=days))
    return rows.reset_index(drop=True)


def _q(train, seed=1):
    raw = pd.Series(np.random.default_rng(seed).uniform(0.2, 2.0, len(train)))
    return (raw / raw.groupby(train.race_id).transform("sum")).to_numpy().copy()


class _Data:
    def __init__(self, label):
        self.label = label

    def get_label(self):
        return self.label


def test_alpha_zero_is_the_current_objective():
    train = _train()
    ranks, current = ranker._weighted_objective(train, "reference_residual", None, 2020)
    got_ranks, soft = develop_teacher.objective(train, _q(train), 0.0)
    scores = np.random.default_rng(2).normal(size=len(train))
    assert np.array_equal(ranks, got_ranks)
    for a, b in zip(current(scores, _Data(ranks)), soft(scores, _Data(ranks)), strict=True):
        assert np.allclose(a, b, atol=1e-12)


def test_soft_target_moves_only_the_win_stage_and_gradient_sums_to_zero_per_race():
    train = _train()
    q = _q(train)
    ranks, soft = develop_teacher.objective(train, q, 1.0)
    _, hard = develop_teacher.objective(train, q, 0.0)
    scores = np.zeros(len(train))
    grad_soft, grad_hard = soft(scores, _Data(ranks))[0], hard(scores, _Data(ranks))[0]
    # the difference is exactly (winner - q) / 3 : only the first of three equally weighted stages changed
    winner = (ranks == 1).astype(float)
    assert np.allclose(grad_soft - grad_hard, (winner - q) / 3, atol=1e-12)
    assert np.allclose(pd.Series(grad_soft).groupby(train.race_id.to_numpy()).sum(), 0, atol=1e-9)


def test_all_stages_shares_the_market_among_the_horses_still_at_risk():
    train = _train()
    q = _q(train)
    ranks, soft = develop_teacher.objective(train, q, 1.0, "all")
    grad = soft(np.zeros(len(train)), _Data(ranks))[0]
    assert np.allclose(pd.Series(grad).groupby(train.race_id.to_numpy()).sum(), 0, atol=1e-9)
    assert not np.allclose(grad, develop_teacher.objective(train, q, 1.0, "win")[1](np.zeros(len(train)), _Data(ranks))[0])


def test_a_race_without_prices_learns_from_the_finish_order_only():
    train = _train()
    q = _q(train)
    first = train.race_id.eq(train.race_id.iloc[0]).to_numpy()
    q[first] = np.nan
    ranks, soft = develop_teacher.objective(train, q, 1.0)
    _, hard = develop_teacher.objective(train, np.nan_to_num(q, nan=0.1), 0.0)
    scores = np.zeros(len(train))
    assert np.allclose(soft(scores, _Data(ranks))[0][first], hard(scores, _Data(ranks))[0][first], atol=1e-12)


def test_market_is_normalised_within_race_and_blank_when_a_price_is_missing(tmp_path):
    rows = _train(days=2)
    prices = rows[["race_id", "horse_number"]].assign(fin_win=np.linspace(2.0, 60.0, len(rows)))
    prices.loc[0, "fin_win"] = 0.0
    path = tmp_path / "panel.parquet"
    prices.to_parquet(path, index=False)
    q = develop_teacher.market(rows, path)
    broken = rows.race_id.eq(rows.race_id.iloc[0])
    assert q[broken].isna().all() and q[~broken].notna().all()
    assert np.allclose(q[~broken].groupby(rows.race_id[~broken]).sum(), 1.0)


def test_variants_never_change_the_inputs_and_refuse_the_evaluation_window(tmp_path):
    for name, variant in develop_teacher.VARIANTS.items():
        assert set(variant) <= {"teacher", "recipe", "params", "seeds"}, name
        assert set(variant["teacher"]) == {"alpha", "stages"}, name
    assert develop_teacher.VARIANTS["teacher00"]["teacher"]["alpha"] == 0.0
    with pytest.raises(build.BuildError, match="UNKNOWN_VARIANT"):
        develop_teacher.run("nope", tmp_path / "out")
