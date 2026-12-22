from __future__ import annotations

import copy
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from horseracing_eval.joint_calibration import normalized_independent

PATH = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/highhit_place_subset_20261107/run.py"
)
SPEC = importlib.util.spec_from_file_location("highhit_place_subset", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def inputs():
    source, prices = [], []
    for year in range(2021, 2027):
        for race, n in enumerate((6, 8)):
            date, rid = f"{year}-01-{5 + race:02d}", f"{year}010101{race + 1:02d}"
            original = np.arange(n, 0, -1, dtype=float)
            original /= original.sum()
            odds = np.array([2, 3, 5, 7, 11, 17, 23, 31], float)[:n]
            if year == 2021 and race == 0:
                odds *= 2
            for i in range(n):
                rank = (i + year - 2021) % n + 1
                item = {
                    "race_id": rid,
                    "horse_id": str(i + 1),
                    "horse_number": i + 1,
                    "race_date": date,
                    "n": n,
                }
                for head, k in [("win", 1), ("top2", 2), ("top3", 3)]:
                    item[f"p_{head}"], item[f"y_{head}"] = (
                        original[i] * k,
                        int(rank <= k),
                    )
                item["p_place"], item["y_place"] = (
                    item["p_top2" if n <= 7 else "p_top3"],
                    item["y_top2" if n <= 7 else "y_top3"],
                )
                source.append(item)
                prices.append(
                    {
                        **{
                            key: item[key]
                            for key in m.KEYS + ["race_date", "horse_number"]
                        },
                        "entry_status": "started",
                        "result_status": "finished",
                        "finish_order": rank,
                        "closing_win_odds": str(odds[i]),
                        "n_started": n,
                    }
                )
    return pd.DataFrame(source), pd.DataFrame(prices)


def prepared():
    return m.prepare(*inputs())


def forecasts():
    frame = prepared().loc[lambda t: t.price_consistent & t.year.ge(2025)].copy()
    for model in m.MODELS:
        frame[f"p_{model}"], frame[f"score_{model}"], frame[f"logz_{model}"] = (
            frame.r0,
            frame.score_r0,
            frame.logz_r0,
        )
    return frame


def officials(frame):
    official = frame.loc[
        frame.n.eq(6), m.ORDER + ["horse_id", "n", "y_place", "y_win"]
    ].copy()
    official["p_place"] = frame.loc[frame.n.eq(6), "p_original"].to_numpy()
    official["place_return_yen"] = official.y_place * 180
    odds = frame.set_index(m.KEYS).closing_win_odds
    official["win_return_yen"] = [
        odds.loc[(row.race_id, row.horse_id)] * 100 * row.y_win
        for row in official.itertuples()
    ]
    raw = official.loc[official.y_place.eq(1), ["race_id", "horse_number"]].copy()
    raw["odds"] = "1.8"
    return official, raw


@pytest.mark.parametrize("n,k", [(6, 2), (8, 3), (18, 3)])
def test_dp_matches_independent_enumeration_and_existing_baseline(n, k):
    q = np.arange(1, n + 1, dtype=float)
    q /= q.sum()
    score = np.log(q)
    indices = list(itertools.combinations(range(n), k))
    subset_scores = np.array([score[list(s)].sum() for s in indices])
    expected_z = logsumexp(subset_scores)
    expected_p = np.zeros(n)
    for s, p in zip(indices, np.exp(subset_scores - expected_z), strict=True):
        expected_p[list(s)] += p
    inclusion, z = m.subset_distribution(score[None, :], k)
    assert z[0] == pytest.approx(expected_z, abs=1e-13)
    assert inclusion[0] == pytest.approx(expected_p, abs=1e-13)
    old = normalized_independent(q, tuple(range(n)), k, ordered=False)
    assert list(old.values()) == pytest.approx(
        np.exp(subset_scores - expected_z), abs=1e-13
    )
    assert inclusion.sum() == pytest.approx(k, abs=1e-13)


@pytest.mark.parametrize("n,k", [(5, 2), (7, 2), (8, 3), (18, 3)])
def test_uniform_constant_and_permutation_invariance(n, k):
    scores = np.zeros((2, n))
    scores[1] = np.linspace(-35, 35, n)
    p, z = m.subset_distribution(scores, k)
    assert p[0] == pytest.approx(np.full(n, k / n))
    shifted, zshift = m.subset_distribution(scores + 400, k)
    assert shifted == pytest.approx(p, abs=1e-12)
    assert zshift - z == pytest.approx(np.full(2, 400 * k), abs=1e-12)
    perm = np.arange(n)[::-1]
    reversed_p, _ = m.subset_distribution(scores[:, perm], k)
    assert reversed_p[:, perm] == pytest.approx(p, abs=1e-13)
    assert ((p >= 0) & (p <= 1)).all()


def test_prepare_wholefield_prices_flags_and_labels():
    frame = prepared()
    assert len(frame) == 84 and frame.race_id.nunique() == 12
    assert frame.loc[~frame.price_consistent].race_id.nunique() == 1
    assert frame.groupby("race_id").r0.sum().to_numpy() == pytest.approx(
        frame.groupby("race_id").k.first()
    )
    assert (
        frame.loc[frame.n.eq(6), "k"].eq(2).all()
        and frame.loc[frame.n.eq(8), "k"].eq(3).all()
    )
    assert (
        "place_return_yen" not in frame.columns
        and "place_official_eligible" not in frame.columns
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_price",
        "number",
        "date",
        "label",
        "price_null",
        "price_fraction",
        "duplicate_number",
    ],
)
def test_strict_input_faults_rejected(fault):
    source, raw = inputs()
    if fault == "missing_price":
        raw = raw.iloc[1:]
    elif fault == "number":
        raw.loc[0, "horse_number"] = 25
    elif fault == "date":
        raw.loc[0, "race_date"] = "2021-01-07"
    elif fault == "label":
        raw.loc[0, "finish_order"] = 2
    elif fault == "price_null":
        raw.loc[0, "closing_win_odds"] = None
    elif fault == "price_fraction":
        raw.loc[0, "closing_win_odds"] = "2.001"
    else:
        source.loc[0, "horse_number"] = source.loc[1, "horse_number"]
    with pytest.raises(ValueError):
        m.prepare(source, raw)


def test_analytic_gradient_and_l2_match_finite_difference():
    frame = prepared().iloc[:14]
    stats = m.feature_statistics(frame)
    x = (frame[["a", "c"]].to_numpy() - np.array(stats["mean"])) / np.array(
        stats["std"]
    )
    groups = m.structure(frame)
    args = (x, np.log(frame.q.to_numpy()), frame.y_place.to_numpy(float), groups)
    theta = np.array([0.13, -0.08])
    loss, gradient = m.objective(theta, *args)
    finite = []
    for i in range(2):
        step = np.zeros(2)
        step[i] = 1e-6
        finite.append(
            (m.objective(theta + step, *args)[0] - m.objective(theta - step, *args)[0])
            / 2e-6
        )
    assert gradient == pytest.approx(finite, abs=1e-8, rel=1e-8)
    p, score, z = m.predict_arrays(theta, x, args[1], groups)
    independent = np.mean(
        [
            z[idx[0]] - np.sum(score[idx] * args[2][idx])
            for matrix, _ in groups
            for idx in matrix
        ]
    )
    assert loss == pytest.approx(independent + 0.01 * (theta @ theta) / 2)
    assert stats["ddof"] == 0 and stats["std"] == pytest.approx(
        frame[["a", "c"]].std(ddof=0)
    )
    assert p.sum() == pytest.approx(5)


def test_logit_clips_only_features_and_preserves_raw_probability():
    frame = prepared().iloc[:14].copy()
    frame.loc[frame.index[:2], "p_original"] = [0.0, 1.0]
    expected = frame.r0.copy()
    value = m.add_features(frame)
    assert value.p_original.iloc[:2].tolist() == [0.0, 1.0]
    assert value.original_logit_clipped.sum() == 2
    assert np.isfinite(value.c).all()
    assert value.r0.equals(expected)
    assert value.groupby("race_id").r0.sum().to_numpy() == pytest.approx([2, 3])


def test_future_labels_and_payout_availability_do_not_change_previous_fits():
    frame = prepared()
    frame["place_return_yen"] = np.nan
    frame["place_official_eligible"] = False
    first, models = m.annual_predictions(frame, years=(2025,))
    changed = frame.copy()
    for _, part in changed.loc[changed.year.ge(2025)].groupby("race_id"):
        changed.loc[part.index, "y_place"] = np.roll(part.y_place.to_numpy(), 1)
    changed["place_return_yen"] = 99999
    changed["place_official_eligible"] = True
    second, models2 = m.annual_predictions(changed, years=(2025,))
    # Four synthetic optimizer calls only; no real-input fits.
    for a, b in zip(models, models2, strict=True):
        assert (
            a["theta"] == b["theta"] and a["mean"] == b["mean"] and a["std"] == b["std"]
        )
        assert (
            a["train_feature_and_teacher_sha256"]
            == b["train_feature_and_teacher_sha256"]
        )
        assert a["train_through"] < "2025-01-01"
    assert (
        models[0]["mean"] == models[1]["mean"][:1]
        and models[0]["std"] == models[1]["std"][:1]
    )
    assert first[["p_market", "p_plus_ability"]].equals(
        second[["p_market", "p_plus_ability"]]
    )


def test_teacher_payout_and_availability_contracts_reject_before_optimizer():
    frame = prepared().iloc[:14]
    train = frame[m.TRAIN_COLUMNS].copy()
    for name in ["place_return_yen", "place_official_eligible", "y_place"]:
        bad = train.assign(**{name: 1})
        with pytest.raises(ValueError, match="Fit contract"):
            m.fit_calibrator(bad, frame.y_place, "market", m.feature_statistics(train))
        with pytest.raises(ValueError, match="Prediction contract"):
            m.apply_calibrator(bad, {})
    pred = forecasts()[m.SELECTION_COLUMNS]
    with pytest.raises(ValueError, match="Selection contract"):
        m.select_keys(pred.assign(y_place=1))


def test_incomplete_warmup_rejected_before_fit():
    frame = prepared().loc[lambda t: t.year.ne(2023)]
    with pytest.raises(ValueError, match="cutoff or warmup"):
        m.annual_predictions(frame, years=(2025,))


def test_selectors_are_inclusive_and_outcome_independent():
    frame = forecasts()
    view = frame[m.SELECTION_COLUMNS].copy()
    view["p_market"] = view["p_plus_ability"] = 0.75
    view["r0"] = 0.5
    first = m.select_keys(view)
    assert first.policy.nunique() == 18 and len(first) == len(frame) * 18
    view["p_market"] = view["p_plus_ability"] = 0.5
    view["r0"] = 0.5
    edge = m.select_keys(view)
    assert edge.policy.nunique() == 2 and len(edge) == len(frame) * 2
    frame["y_place"] = 0
    frame["place_return_yen"] = 999999
    frame["place_official_eligible"] = False
    assert first.equals(m.select_keys(view.assign(p_market=0.75, p_plus_ability=0.75)))


def test_official_join_has_unsettled_rows_and_outcome_free_selection():
    frame = forecasts()
    official, raw = officials(frame)
    view = frame[m.SELECTION_COLUMNS].copy()
    view["p_market"] = view["p_plus_ability"] = 0.75
    view["r0"] = 0.5
    selected = m.select_keys(view)
    universe, settled, status = m.settle(frame, selected, official, raw)
    assert len(universe) == 12 and len(settled) == 12 * 18
    unknown = status.loc[status.settlement_status.eq("not_in_frozen_official_cohort")]
    assert (
        len(unknown) == 16 * 18
        and unknown.place_return_yen.isna().all()
        and unknown.y_place.isna().all()
    )
    assert settled.return_yen.eq(settled.place_return_yen).all()
    official2 = official.copy()
    official2["place_return_yen"] *= 2
    raw2 = raw.copy()
    raw2["odds"] = "3.6"
    _, changed, _ = m.settle(frame, selected, official2, raw2)
    assert settled[m.KEYS + ["policy"]].equals(changed[m.KEYS + ["policy"]])
    assert changed.return_yen.sum() == 2 * settled.return_yen.sum()


@pytest.mark.parametrize(
    "fault", ["missing_winner", "fraction", "return_disagreement", "field"]
)
def test_official_incomplete_mapping_is_never_loss(fault):
    frame = forecasts()
    official, raw = officials(frame)
    if fault == "missing_winner":
        raw = raw.iloc[1:]
    elif fault == "fraction":
        raw.loc[raw.index[0], "odds"] = "1.801"
    elif fault == "return_disagreement":
        official.loc[official.y_place.eq(1), "place_return_yen"] += 1
    else:
        official = official.iloc[1:]
    with pytest.raises(ValueError):
        m.settle(frame, m.select_keys(frame[m.SELECTION_COLUMNS]), official, raw)


def test_empty_policy_full_day_matrix_and_unique_paired_bce():
    frame = forecasts()
    official, raw = officials(frame)
    selected = m.select_keys(
        frame[m.SELECTION_COLUMNS].assign(p_market=0.01, p_plus_ability=0.01)
    )
    universe, bets, status = m.settle(frame, selected, official, raw)
    summary, periods, annual, daily, bce_days, decision = m.evaluate(
        frame, selected, universe, bets, b=80
    )
    assert selected.empty and bets.empty and status.empty
    assert len(summary["policies"]) == 18 and len(periods) == 54 and len(annual) == 36
    assert len(daily) == 18 * 4 and len(bce_days) == 4
    assert summary["primary_bce"]["difference_plus_ability_minus_market"] == 0
    assert summary["primary_bce"]["interval"]["ci"] == [0.0, 0.0]
    assert all(value["intervals"]["roi"]["ci"] is None for value in summary["policies"])
    assert (
        not decision["any_historical_candidate"]
        and not decision["ability_joint_target_supported"]
    )
    assert summary["quality"]["all_label"]["models"]["market"]["races"] == 4
    assert summary["quality"]["official_diagnostic"]["models"]["market"]["races"] == 2
    assert summary["bootstrap"]["alpha"] == 0.05 / 55


def test_zero_denominator_and_place_specific_recent_gate():
    assert (
        m.base.ratio_ci(np.ones(3), np.array([1, 0, 1]), 0.05)["undefined_replicates"]
        == 1
    )
    full = {
        "roi": 1.1,
        "n": 400,
        "days": 60,
        "race_coverage": 0.2,
        "hit_rate": 0.55,
        "intervals": {"roi": {"ci": [1.01, 1.2]}},
    }
    assert m.gate(full, full)["historical_candidate"]
    recent = copy.deepcopy(full)
    recent["hit_rate"] = 0.49
    assert not m.gate(full, recent)["historical_candidate"]


def test_json_receipt_is_exclusive_and_durable(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import os
    import stat

    calls = []
    original = m.os.fsync

    def synced(fd):
        calls.append(os.fstat(fd).st_mode)
        return original(fd)

    monkeypatch.setattr(m.os, "fsync", synced)
    target = tmp_path / "receipt.json"
    value = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_value_parse_before_this_receipt": False,
    }
    m.write_json(target, value)
    assert m.json.loads(target.read_text()) == value
    assert any(stat.S_ISREG(mode) for mode in calls)
    assert any(stat.S_ISDIR(mode) for mode in calls)
    with pytest.raises(FileExistsError):
        m.write_json(target, value)
