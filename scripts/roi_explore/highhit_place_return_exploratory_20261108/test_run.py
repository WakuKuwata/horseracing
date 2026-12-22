"""Ten finite synthetic contracts. Never read real data or execute the CLI.

The synthetic optimizer case makes exactly two tiny mean fits, separately from
the six real slots in the study. No calibration/booster/mixture/lambda fit here.
Source authored first; test/import execution requires separate authorization.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("exploratory_synthetic_subject", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)
d, e = study.data, study.evaluation


def frame(years=(2024,)):
    rows = []
    for number, year in enumerate(years):
        for horse in range(4):
            rows.append({"race_date": f"{year}-10-01", "race_id": f"{year}01010001",
                "horse_number": horse + 1, "horse_id": f"horse-{year}-{horse}", "n": 4, "k": 2,
                "year": year, "a": np.log(.25), "b": np.log(2), "c": (horse - 1.5) * .1 + number})
    return pd.DataFrame(rows)[d.MODEL]


def test_mixed_year_cutoff_and_shared_training_statistics():
    train = frame((2024, 2025))
    stats = study.statistics(train, {2024, 2025}, 2026)
    assert stats["mean"] == train[["a", "b", "c"]].mean().tolist()
    assert stats["std"][:2] == [1.0, 1.0]
    assert stats["zero_std"][:2] == [True, True]
    with pytest.raises(ValueError, match="Future"):
        study.statistics(train, {2024, 2025}, 2025)
    with pytest.raises(ValueError, match="teachers"):
        study.statistics(train.assign(return_yen=0), {2024, 2025}, 2026)


def test_calibration_label_projection_is_pre2024_only(monkeypatch):
    train = frame((2021, 2022, 2023))
    called = []
    def fake_read(path, columns, filters):
        called.append((path, columns, filters))
        return train[d.IDENTITY + ["year"]].assign(y_place=[1, 1, 0, 0] * 3)
    monkeypatch.setattr(d.pd, "read_parquet", fake_read)
    y = d.research_labels(train, {2021, 2022, 2023})
    assert y.tolist() == [1, 1, 0, 0] * 3
    assert called[0][1] == d.IDENTITY + ["year", "y_place"]
    assert called[0][2] == [("year", ">=", 2021), ("year", "<=", 2023)]
    with pytest.raises(ValueError, match="forbidden"):
        d.research_labels(frame((2024,)), {2024})
    assert len(called) == 1


def test_mean_objective_gradient_and_two_synthetic_arm_fits():
    train = frame((2024, 2025))
    stats = study.statistics(train, {2024, 2025}, 2026)
    x = study.old.matrix(train, ("a", "b", "c"), stats["mean"], stats["std"])
    y = np.array([0., 1.2, 0., 2.] * 2)
    weights = 1 / train.n.to_numpy(float) / 2
    theta = np.array([.1, .2, -.1, .3])
    loss, gradient = study.old.objective(theta, x, y, weights)
    expected = weights @ (np.exp(x @ theta) - y * (x @ theta)) + .01 * (theta[1:] @ theta[1:]) / 2
    assert loss == pytest.approx(expected, abs=1e-14)
    for index in range(len(theta)):
        step = np.eye(len(theta))[index] * 1e-6
        numerical = (study.old.objective(theta + step, x, y, weights)[0] - study.old.objective(theta - step, x, y, weights)[0]) / 2e-6
        assert gradient[index] == pytest.approx(numerical, abs=1e-8)
    records = [study.fit_mean(train, y, arm, stats, {2024, 2025}, 2026, {d.FORMAL_BASIS, d.WEAK}) for arm in study.old.MODELS]
    assert records[0]["mean"] == records[1]["mean"][:2]
    assert all(r["teacher_bases"] == sorted([d.FORMAL_BASIS, d.WEAK]) and r["can_adopt"] is False for r in records)
    assert {p["source_class"] for p in records[0]["teacher_provenance"]} == {"qualified_pdf_settlement", "netkeiba"}
    application = frame((2026,)).assign(race_date="2026-08-23")
    assert np.isfinite(study.predict_mean(application, records[1])).all()
    with pytest.raises(ValueError, match="application scope"):
        study.predict_mean(frame((2026,)), records[1])
    future = {**records[1], "train_through": "2026-01-01"}
    with pytest.raises(ValueError, match="Future"):
        study.predict_mean(application, future)


def test_exact_selector_whitelist_and_inclusive_shared_gate():
    forecast = frame((2025,)).assign(p_plus_ability=[.5, .6, .7, .49], mu_market_mean=1.1, mu_ability_mean=1.1)[d.SELECT]
    chosen = study.old.select_keys(forecast)
    assert len(list(study.old.selectors())) == 18
    assert len(chosen.loc[chosen.policy.eq("market_mean__place_ge_050__gross_ge_110")]) == 3
    assert len(chosen.loc[chosen.policy.eq("ability_mean__place_ge_060__gross_ge_110")]) == 2
    assert chosen.loc[chosen.gross_threshold.eq(1.2)].empty
    with pytest.raises(ValueError, match="forbids"):
        study.old.select_keys(forecast.assign(settled=True))


def test_whole_field_join_keeps_mismatch_and_unknown_not_zero():
    forecasts = frame((2024, 2025))
    facts = forecasts.loc[forecasts.year.eq(2024), d.IDENTITY].copy()
    facts = facts.assign(hit=[1, 1, 1, 0], return_yen=[110, 120, 130, 0], win_hit=[1, 0, 0, 0],
        win_return_yen=[300, 0, 0, 0], teacher_basis=d.FORMAL_BASIS, y_place_research=[1, 1, 0, 0],
        source_class="qualified_pdf_settlement", coverage_class="qualified_started_wholefield")
    retained, ledger = d.intersect_whole_fields(forecasts, facts)
    assert len(retained) == 4 and int(ledger.whole_field_intersection.sum()) == 1
    result = d.join_teachers(forecasts, retained)
    assert result.loc[result.settled, "research_paid_count_mismatch"].all()
    assert result.research_teacher_mismatch.sum() == 1
    assert result.loc[~result.settled, ["hit", "return_yen"]].isna().all().all()
    assert result.loc[result.settled, "hit"].sum() == 3  # never exclude final-n/paid-count disagreement
    with pytest.raises(ValueError, match="No whole-field"):
        d.intersect_whole_fields(forecasts, facts.iloc[:-1])
    assert result.study_legacy_db_internal_consistency_only.all() and not result.can_adopt.any()


def test_integer_money_domain_and_readback_barrier(tmp_path):
    d.validate_money(pd.DataFrame({"hit": [0, 1], "paid": [0., 110.]}), "hit", "paid")
    for paid in ([0., np.nan], [0., 110.5], [0., 111.], [100., 110.]):
        with pytest.raises(ValueError, match="Settlement"):
            d.validate_money(pd.DataFrame({"hit": [0, 1], "paid": paid}), "hit", "paid")
    seal = d.seal_phase(tmp_path, 2025, frame((2025,)), pd.DataFrame({"key": [1]}))
    d.require_seal(seal, 2025, True)
    with pytest.raises(ValueError, match="Missing phase seal"):
        d.require_seal(seal, 2025, False)
    path = tmp_path / "year-2025" / "selection-keys.parquet"
    with path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="SHA"):
        d.require_seal(seal, 2025, True)


def test_common_day_pool_ratio_and_zero_denominator():
    forecasts = frame((2025, 2026))
    extra = forecasts.iloc[[-1]].copy()
    extra["race_date"] = "2026-10-02"  # no selection/settlement required to enter pool
    forecasts = pd.concat([forecasts, extra], ignore_index=True)
    pools = e.common_draws(forecasts, b=40, seed=11)
    assert pools[2026][0] == ["2026-10-01", "2026-10-02"]
    assert np.array_equal(pools[2026][1].sum(axis=1), np.full(40, 2))
    assert np.array_equal(pools[2026][1], e.common_draws(forecasts, b=40, seed=11)[2026][1])
    interval = e.ratio_interval(np.array([300., 400.]), np.array([100., 200.]), alpha=.1)
    assert interval["ci"] == pytest.approx([2.05, 2.95])
    missing = e.ratio_interval(np.array([0., 100.]), np.array([0., 100.]))
    assert missing["ci"] is None and missing["undefined_replicates"] == 1 and missing["effective_replicates"] == 1
    assert e.ALPHA == .05 / 108


def test_fixed_key_sensitivity_and_always_false_formal_gate():
    bets = frame((2025,)).assign(return_yen=[600, 200, 0, 0])
    result = e.sensitivity(bets)
    assert result["required_return_reduction_yen_for_roi_le_one"] == 400
    assert result["required_return_reduction_fraction"] == .5
    assert result["minimum_highest_return_items_zeroed_for_roi_le_one"] == 1
    assert result["top5_paid_zero_profit_yen"] == -400
    no_gain = e.sensitivity(bets.assign(return_yen=0))
    assert no_gain["required_return_reduction_yen_for_roi_le_one"] == 0
    assert no_gain["minimum_highest_return_items_zeroed_for_roi_le_one"] == 0
    assert no_gain["required_return_reduction_fraction"] is None
    assert e.FALSE_FLAGS["can_adopt"] is False and e.FALSE_FLAGS["eligible_for_formal_verdict"] is False and e.FALSE_FLAGS["goal_achieved"] is False


def test_source_classes_keep_formal_research_and_unsettled_distinct():
    forecasts = frame((2025, 2026))
    before = d.flags(forecasts, d.WEAK)
    assert before.intended_evaluation_source.eq("netkeiba").all()
    assert before.intended_evaluation_coverage_class.eq("partial").all()
    assert before[["source_class", "coverage_class"]].isna().all().all()
    facts = forecasts.loc[forecasts.year.eq(2025), d.IDENTITY].assign(hit=[1, 1, 0, 0],
        return_yen=[110, 120, 0, 0], win_hit=[1, 0, 0, 0], win_return_yen=[300, 0, 0, 0],
        teacher_basis=d.WEAK, y_place_research=[1, 1, 0, 0], source_class="netkeiba", coverage_class="partial")
    after = d.join_teachers(forecasts, facts)
    assert after.loc[after.settled, "source_class"].eq("netkeiba").all()
    assert after.loc[after.settled, "coverage_class"].eq("partial").all()
    assert after.loc[~after.settled, ["source_class", "coverage_class"]].isna().all().all()
    assert d.teacher_provenance(d.FORMAL_BASIS)["source_class"] == "qualified_pdf_settlement"
    assert d.teacher_provenance("old_research_labels_2021_2023")["source_class"] == "saved_research_teacher"
    assert d.teacher_provenance(d.WEAK)["partial_is_stored_classification_not_observed_missing"] is True
    assert d.teacher_provenance(d.WEAK)["formal_publication_completeness_authenticated"] is False


def test_source_category_inventory_binding_required_before_metadata_read(monkeypatch):
    called = []
    def unread(path):
        called.append(path)
        raise AssertionError("inventory must remain unread when unbound")
    monkeypatch.setattr(study, "load_json", unread)
    for mapping in ({}, {d.SOURCE_CATEGORY_INVENTORY: "wrong-sha"}):
        with pytest.raises(ValueError, match="Missing frozen evidence binding"):
            study.verify_source_category(mapping)
    assert called == []
    assert study.FROZEN_EVIDENCE[d.SOURCE_CATEGORY_INVENTORY] == d.SOURCE_CATEGORY_SHA
    assert d.SOURCE_CATEGORY_INVENTORY in study.LINEAGE
