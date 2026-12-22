from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

PATH = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/highhit_place_return_20261107/run.py"
)
SPEC = importlib.util.spec_from_file_location("highhit_place_return", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def fixtures():
    source, prices = [], []
    for year in (2025, 2026):
        for r, n in enumerate((6, 8)):
            p = np.arange(n, 0, -1, dtype=float)
            p /= p.sum()
            for i in range(n):
                item = {
                    "race_id": f"{year}010101{r + 1:02d}",
                    "race_date": f"{year}-01-{5 + r:02d}",
                    "horse_id": str(i + 1),
                    "horse_number": i + 1,
                    "n": n,
                }
                rank = (i + r) % n + 1
                for head, k in [("win", 1), ("top2", 2), ("top3", 3)]:
                    item[f"p_{head}"], item[f"y_{head}"] = p[i] * k, int(rank <= k)
                item["p_place"], item["y_place"] = (
                    item["p_top2" if n <= 7 else "p_top3"],
                    item["y_top2" if n <= 7 else "y_top3"],
                )
                source.append(item)
                prices.append(
                    {
                        **{k: item[k] for k in m.KEYS + ["horse_number", "race_date"]},
                        "n_started": n,
                        "entry_status": "started",
                        "result_status": "finished",
                        "finish_order": rank,
                        "closing_win_odds": str([2, 3, 5, 7, 11, 17, 23, 31][i]),
                    }
                )
    data = m.subset.prepare(pd.DataFrame(source), pd.DataFrame(prices))
    data["p_plus_ability"] = data.p_original
    forecasts = m.prepare_forecasts(data[m.SOURCE_COLUMNS])
    labels = data[m.LABEL_COLUMNS].copy()
    official = data[m.ORDER + ["horse_id", "n", "y_place", "y_win"]].copy()
    official["p_place"] = data.p_original
    official["place_return_yen"] = official.y_place * 180
    official["win_return_yen"] = data.closing_win_odds * 100 * official.y_win
    raw = official.loc[official.y_place.eq(1), ["race_id", "horse_number"]].copy()
    raw["odds"] = "1.8"
    return forecasts, labels, official, raw


def year_parts(year=2025, small_official=False):
    f, labels, o, r = fixtures()
    f = f.loc[f.year.eq(year)].copy()
    labels = labels.loc[labels.race_date.str.startswith(str(year))].copy()
    o = o.loc[o.race_date.str.startswith(str(year))].copy()
    r = r.loc[r.race_id.str.startswith(str(year))].copy()
    if small_official:
        ids = set(o.loc[o.n.eq(6), "race_id"])
        o = o.loc[o.race_id.isin(ids)]
        r = r.loc[r.race_id.isin(ids)]
    return f, labels, o, r


def training():
    f, labels, o, r = year_parts()
    u, _, _ = m.official_join(f, labels, o, r, pd.DataFrame(columns=m.KEYS), 2025)
    return u[m.MODEL_COLUMNS].copy(), u.place_return_yen.to_numpy(float) / 100


def evaluation(empty=False):
    f, labels, o, r = year_parts(2026, small_official=True)
    f["mu_market_mean"] = f["mu_ability_mean"] = 0.5 if empty else 1.2
    selected = m.select_keys(f[m.SELECT_COLUMNS])
    u, b, s = m.official_join(f, labels, o, r, selected, 2026)
    return f, selected, u, b, s


def test_prepare_predictor_only_fields_and_constant_basis():
    f, _, _, _ = fixtures()
    assert len(f) == 28 and f.race_id.nunique() == 4
    assert f.b.to_numpy() == pytest.approx(np.log(f.n / f.k))
    assert not {"y_place", "place_return_yen", "official_pair_eligible"} & set(
        f.columns
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_horse",
        "duplicate_number",
        "futureyear",
        "q",
        "basis",
        "price",
        "k",
        "probability",
    ],
)
def test_frozen_forecast_contract_rejects_faults(fault):
    f, _, _, _ = fixtures()
    raw = f[m.SOURCE_COLUMNS].copy()
    if fault == "missing_horse":
        raw = raw.iloc[1:]
    elif fault == "duplicate_number":
        raw.loc[0, "horse_number"] = raw.loc[1, "horse_number"]
    elif fault == "futureyear":
        raw.loc[0, "year"] = 2027
    elif fault == "q":
        raw.loc[0, "q"] += 0.01
    elif fault == "basis":
        raw.loc[0, "c"] += 0.01
    elif fault == "price":
        raw.loc[0, "closing_win_odds"] = 0
    elif fault == "k":
        raw.loc[0, "k"] = 3
    else:
        raw.loc[0, "p_plus_ability"] = 2
    with pytest.raises(ValueError):
        m.prepare_forecasts(raw)


def test_quasi_gradient_matches_finite_difference_and_race_weighting():
    train, target = training()
    stats = m.feature_statistics(train)
    x = m.matrix(train, ("a", "b", "c"), stats["mean"], stats["std"])
    weights = 1 / train.n.to_numpy(float) / train.race_id.nunique()
    theta = np.array([-0.2, 0.03, -0.01, 0.04])
    loss, g = m.objective(theta, x, target, weights)
    finite = []
    for i in range(4):
        h = np.zeros(4)
        h[i] = 1e-6
        finite.append(
            (
                m.objective(theta + h, x, target, weights)[0]
                - m.objective(theta - h, x, target, weights)[0]
            )
            / 2e-6
        )
    assert g == pytest.approx(finite, abs=1e-8, rel=1e-8)
    eta = x @ theta
    expected = (
        pd.Series(np.exp(eta) - target * eta)
        .groupby(train.race_id.to_numpy())
        .mean()
        .mean()
        + 0.01 * (theta[1:] @ theta[1:]) / 2
    )
    assert loss == pytest.approx(expected)
    assert weights.sum() == pytest.approx(1)
    assert (
        stats["std"] == pytest.approx(train[["a", "b", "c"]].std(ddof=0))
        and stats["ddof"] == 0
    )


def test_constant_mean_zero_teacher_and_unpenalized_intercept():
    train, _ = training()
    stats = m.feature_statistics(train)
    x = m.matrix(train, ("a", "b", "c"), stats["mean"], stats["std"])
    w = 1 / train.n.to_numpy() / train.race_id.nunique()
    theta = np.array([np.log(2), 0, 0, 0])
    target = np.full(len(train), 2.0)
    loss, g = m.objective(theta, x, target, w)
    assert loss == pytest.approx(2 - 2 * np.log(2)) and g == pytest.approx(
        np.zeros(4), abs=1e-14
    )
    zero_loss, zero_g = m.objective(np.zeros(4), x, np.zeros(len(train)), w)
    assert zero_loss == pytest.approx(1) and zero_g[0] == pytest.approx(1) and np.isfinite(zero_g).all()
    # An intercept-only penalty would shift this exact constant-mean stationary point.
    assert g[0] == pytest.approx(0, abs=1e-14)


def test_train_only_shared_statistics_and_zero_variance():
    train, _ = training()
    stats = m.feature_statistics(train)
    train["b"] = 0.0
    zero = m.feature_statistics(train)
    assert zero["zero_std"][1] and zero["std"][1] == 1
    assert stats["mean"][:2] == pytest.approx(training()[0][["a", "b"]].mean())


def test_future_teachers_cannot_change_previous_fit_or_predictions():
    train, target = training()
    future, labels, official, _ = year_parts(2026)
    stats = m.feature_statistics(train)
    first = []
    second = []
    for model in m.MODELS:
        record = m.fit_mean(train, target, model, stats)
        first.append(record)
    labels["y_place"] = 0
    official["place_return_yen"] = 999999
    future["y_place"] = 0
    future["place_return_yen"] = 999999
    future["official_available"] = False
    for model in m.MODELS:
        second.append(m.fit_mean(train, target, model, stats))
    # Four tiny synthetic optimizer calls; no real-input fit or candidate prediction.
    for a, b in zip(first, second, strict=True):
        assert (
            a["theta"] == b["theta"] and a["mean"] == b["mean"] and a["std"] == b["std"]
        )
        assert a["train_features_teacher_sha256"] == b["train_features_teacher_sha256"]
        assert (
            m.predict_mean(future[m.MODEL_COLUMNS], a).tolist()
            == m.predict_mean(future[m.MODEL_COLUMNS], b).tolist()
        )
    assert (
        first[0]["mean"] == first[1]["mean"][:2]
        and first[0]["std"] == first[1]["std"][:2]
    )


def test_model_and_selector_contracts_reject_teacher_or_wrong_year():
    train, target = training()
    future, *_ = year_parts(2026)
    for col in ["y_place", "place_return_yen", "official_available"]:
        with pytest.raises(ValueError, match="Predictor contract"):
            m.fit_mean(train.assign(**{col: 0}), target, "market_mean", {})
        with pytest.raises(ValueError, match="Predictor contract"):
            m.predict_mean(future[m.MODEL_COLUMNS].assign(**{col: 0}), {})
    with pytest.raises(ValueError, match="year"):
        m.fit_mean(future[m.MODEL_COLUMNS], np.zeros(len(future)), "market_mean", {})
    with pytest.raises(ValueError, match="Future mean"):
        m.predict_mean(future[m.MODEL_COLUMNS], {"train_through": "2026-01-01"})
    future["mu_market_mean"] = future["mu_ability_mean"] = 1.2
    with pytest.raises(ValueError, match="Selector contract"):
        m.select_keys(future[m.SELECT_COLUMNS].assign(y_place=0))


def test_nonconvergence_stops_without_retry(monkeypatch):
    train, target = training()
    calls = []

    def failed(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(success=False, message="fixed synthetic failure")

    monkeypatch.setattr(m, "minimize", failed)
    with pytest.raises(ValueError, match="did not converge"):
        m.fit_mean(train, target, "market_mean", m.feature_statistics(train))
    assert len(calls) == 1


def test_all18_inclusive_common_probability_gate_and_payout_independence():
    frame, *_ = year_parts(2026)
    frame["p_plus_ability"] = 0.7
    frame["mu_market_mean"] = frame["mu_ability_mean"] = 1.2
    view = frame[m.SELECT_COLUMNS]
    first = m.select_keys(view)
    assert first.policy.nunique() == 18 and len(first) == 18 * len(frame)
    edge = view.assign(p_plus_ability=0.5, mu_market_mean=1.0, mu_ability_mean=1.0)
    assert m.select_keys(edge).policy.nunique() == 2
    frame["y_place"] = 0
    frame["place_return_yen"] = 999
    frame["official_available"] = False
    assert first.equals(m.select_keys(frame[m.SELECT_COLUMNS]))


@pytest.mark.parametrize(
    "fault",
    [
        "teacher_key",
        "teacher_date",
        "payout_missing",
        "payout_wrong",
        "official_field",
        "wrong_year",
    ],
)
def test_official_settlement_or_teacher_fault_is_not_a_loss(fault):
    f, labels, o, r = year_parts(2026)
    f["mu_market_mean"] = f["mu_ability_mean"] = 1.2
    s = m.select_keys(f[m.SELECT_COLUMNS])
    if fault == "teacher_key":
        labels = labels.iloc[1:]
    elif fault == "teacher_date":
        labels.loc[labels.index[0], "race_date"] = "2026-01-09"
    elif fault == "payout_missing":
        r = r.iloc[1:]
    elif fault == "payout_wrong":
        o.loc[o.y_place.eq(1), "place_return_yen"] += 1
    elif fault == "official_field":
        o = o.iloc[1:]
    else:
        o["race_date"] = "2025-01-05"
    with pytest.raises(ValueError):
        m.official_join(f, labels, o, r, s, 2026)


def test_unsettled_null_and_exact_gross_gap_units():
    f, s, u, b, status = evaluation()
    assert (
        status.loc[status.settlement_status.ne("official_complete"), "return_yen"]
        .isna()
        .all()
        if "return_yen" in status
        else status.loc[
            status.settlement_status.ne("official_complete"), "place_return_yen"
        ]
        .isna()
        .all()
    )
    summary, daily, months, decision = m.evaluate(f, s, u, b, {}, b=80)
    for row in summary["policies"]:
        if row["n"]:
            assert row["mean_mu"] == pytest.approx(1.2)
            assert row["predicted_minus_realized_gross"] == pytest.approx(
                1.2 - row["roi"]
            )
            part = daily.loc[daily.policy.eq(row["policy"])]
            assert part.gross_error_sum.sum() / part["count"].sum() == pytest.approx(
                row["predicted_minus_realized_gross"]
            )
    assert len(daily) == 18 * 2 and len(months) == 18
    assert (
        all(not x["joint_candidate"] for x in decision["cells"])
        and not decision["can_adopt"]
    )


def test_empty_bets_full_daily_zeros_and_54family_null_cis():
    f, s, u, b, _ = evaluation(empty=True)
    summary, daily, months, decision = m.evaluate(f, s, u, b, {}, b=80)
    assert s.empty and b.empty and len(daily) == 36
    assert all(row["intervals"]["roi"]["ci"] is None for row in summary["policies"])
    assert summary["bootstrap"]["alpha"] == 0.05 / 54
    assert (
        not decision["any_single_year_diagnostic_pass"]
        and not decision["multi_period_condition_met"]
    )
    assert daily["count"].sum() == 0 and len(months) == 18


def test_fixed_mu_bins_and_temporal_limit_remain_diagnostic():
    _, _, u, _, _ = evaluation()
    u = u.copy()
    u["mu_market_mean"] = 0.75
    report = m.mean_diagnostics(u, "market_mean")
    assert report["bins"][1]["n"] == 0 and report["bins"][2]["n"] == len(u)
    assert m.BANDS == (0.0, 0.5, 0.75, 1.0, 1.1, 1.2, 1.5, 2.0, np.inf)
    row = {
        "roi": 1.2,
        "n": 400,
        "days": 60,
        "hit_rate": 0.6,
        "race_coverage": 0.2,
        "intervals": {"roi": {"ci": [1.01, 1.3]}},
    }
    decision = m.diagnostic_gate(row)
    assert (
        decision["single_year_diagnostic_pass"]
        and not decision["joint_candidate"]
        and not decision["can_adopt"]
    )
    missing = copy.deepcopy(row)
    missing["intervals"]["roi"]["ci"] = None
    assert not m.diagnostic_gate(missing)["single_year_diagnostic_pass"]
