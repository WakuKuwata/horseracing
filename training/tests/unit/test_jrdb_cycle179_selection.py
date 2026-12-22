"""179 readiness is determined before labels and preserves sparse explicit gear codes."""

from __future__ import annotations

import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179 import datasets, model, runner
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_CAT, BASELINE_NUM


def annual(group, first=2009):
    return {
        year: {
            "rows": 1000,
            "supplied": 1000,
            "anchor_known": 950,
            "nonblank_codes": 220,
            "valid_codes": 220,
            "semantic_verified": True,
            "edition_verified": True,
        }
        for year in range(first, 2027)
    }


def test_sparse_blinker_and_optional_late_fields_do_not_shift_group_start():
    data = {"E1": annual("E1"), "M1": annual("M1")}
    data["E1"][2009]["anchor_known"] = 10
    report = datasets.audit_readiness(data)
    assert report["ready_groups"] == ["M1", "E1"]
    assert report["A_by_group"] == {"M1": 2009, "E1": 2009}
    assert report["years"] == list(range(2019, 2027))
    data["E1"][2025]["valid_codes"] = 199
    failed = datasets.audit_readiness(data)
    assert "E1" not in failed["ready_groups"]


def test_late_start_or_unverified_semantics_never_receives_comparable_status():
    assert datasets.audit_readiness({"T1": annual("T1", 2023)})["status"] == "INCOMPARABLE"
    unknown = annual("T2")
    for row in unknown.values():
        row["semantic_verified"] = False
    result = datasets.audit_readiness({"T2": unknown})
    assert result["status"] == "DATA_NOT_READY" and not result["ready_groups"]


def quality(delta=-0.01, **kw):
    return dict(
        nll_difference=delta,
        logloss_difference=-0.001,
        ece_difference=0,
        seed_nll_differences=[-0.01, -0.02, 0.01],
        **kw,
    )


def test_fixed_tie_order_and_quality_guard_and_no_replacement_group():
    result = runner.select_screen(
        {
            "E1": quality(),
            "T1": quality(),
            "M1": quality(),
            "T2": {**quality(-0.1), "ece_difference": 0.002},
        }
    )
    assert result["selected"] == ["T1", "M1"]
    assert result["groups"]["T2"]["status"] == "SCREEN_STOP"
    assert result["groups"]["M2"]["status"] == "DATA_NOT_READY"
    assert result["family_size"] == 5


def test_shadow_single_requires_interval_support_union_is_exploratory():
    union = {**quality(-0.1), "mean_sum_difference": 0}
    assert runner.select_shadow({}, union=union)["kind"] == "union"
    single = {**quality(-0.02), "mean_sum_difference": 0, "nll_ci_high": -0.001}
    result = runner.select_shadow({"T2": single}, union=union)
    assert result["recipe"] == "T2" and result["formal_display_eligibility"] is False
    single["nll_ci_high"] = 0.01
    assert runner.select_shadow({"T2": single})["status"] == "NO_SHADOW_CANDIDATE"


def test_additions_preserve_missing_horses_and_duplicate_or_overlapping_keys_fail():
    base = pd.DataFrame(
        {"race_id": ["201905010101"] * 2, "horse_id": ["H1", "H2"], "horse_number": [1, 2]}
    )
    extra = pd.DataFrame({"race_id": ["201905010101"], "horse_id": ["H1"], "jrdb179_x": [1.0]})
    joined = datasets.attach_additions(base, extra, ["jrdb179_x"])
    assert len(joined) == 2 and pd.isna(joined.loc[1, "jrdb179_x"])
    with pytest.raises(ValueError, match="duplicate"):
        datasets.attach_additions(base, pd.concat([extra, extra]), ["jrdb179_x"])
    with pytest.raises(ValueError):
        datasets.attach_additions(
            base, extra.rename(columns={"jrdb179_x": "horse_number"}), ["horse_number"]
        )


def test_preparation_separates_outcomes_and_cancels_before_freezing_fold_keys():
    base = pd.DataFrame({c: [0.0] * 5 for c in BASELINE_NUM})
    for c in BASELINE_CAT:
        base[c] = "known"
    base["race_id"] = ["201805010101"] * 2 + ["201905010101"] * 3
    base["horse_id"] = ["A", "B", "C", "D", "E"]
    base["horse_number"] = [1, 2, 1, 2, 3]
    base["race_date"] = ["2018-01-01"] * 2 + ["2019-01-05"] * 3
    base["entry_status"] = ["started"] * 4 + ["cancelled"]
    base["result_status"] = ["finished"] * 4 + [None]
    base["finish_order"] = [1, 2, 1, 2, None]
    base["last_3f"] = [35.0] * 5
    base["margin_sec"] = [0.0, 1.0, 0.0, 1.0, None]
    base["finished"] = [True] * 4 + [False]
    bundle = datasets.prepare_dataset(
        base,
        readiness={"status": "DATA_NOT_READY", "ready_groups": [], "years": [2019]},
        mode="historical_revised",
        min_training_rows=0,
        min_days=0,
    )
    assert len(bundle.rows) == len(bundle.labels) == 4
    assert not {"won", "result_status", "finish_order", "last_3f", "margin_sec", "finished"} & set(
        bundle.rows
    )
    assert bundle.manifest["folds"]["2019"]["target_rows"] == 2


def test_train_facility_rarity_does_not_assign_unseen_values_to_rare_bucket():
    column = "jrdb179_facility_name"
    maps, seen = model.category_maps(pd.DataFrame({column: ["frequent"] * 50 + ["rare"]}), [column])
    matrix = model.design_matrix(
        pd.DataFrame({column: ["frequent", "rare", "future-only", None]}),
        {"numeric": [], "categorical": [column], "cat_maps": maps, "observed_categories": seen},
    )
    assert list(matrix[:2, 0]) == [0.0, 1.0]
    assert pd.isna(matrix[2:, 0]).all()


def test_date_key_hash_supports_naive_date_column_without_weakening_event_timestamps():
    rows = pd.DataFrame(
        {"race_id": ["201905010101"], "horse_id": ["A"], "race_date": ["2019-01-05"]}
    )
    typed = rows.copy()
    typed["race_date"] = pd.to_datetime(typed.race_date)
    assert model._ordered_sha(rows) == model._ordered_sha(typed)


def test_raw_snapshot_keeps_incomplete_starters_and_isolates_payouts():
    from tests._market_ev_synth import raw_frame

    raw = raw_frame()
    raw["entry_status"] = "started"
    raw["official_payout_yen"] = raw.finish_order.map({1: 200.0})
    raw.loc[raw.index[-1], "result_status"] = None
    raw.loc[raw.index[-1], "finish_order"] = None
    snapshot = datasets.export_snapshot_rows(raw)
    assert snapshot.manifest["status"] == "SNAPSHOT"
    assert len(snapshot.rows) == len(snapshot.labels) == len(raw)
    assert set(model.BASELINE_FEATURES) <= set(snapshot.rows)
    assert "official_payout_yen" in snapshot.labels and "official_payout_yen" not in snapshot.rows
    assert snapshot.manifest["funnel"]["incomplete_results"] == 1
    assert snapshot.rows.race_date.map(type).eq(str).all()


def test_primary_training_excludes_dead_heat_but_target_keeps_diagnostic_rows():
    base = pd.DataFrame({c: [0.0] * 6 for c in BASELINE_NUM})
    for column in BASELINE_CAT:
        base[column] = "known"
    base["race_id"] = ["201805010101"] * 2 + ["201905010101"] * 2 + ["201905010102"] * 2
    base["horse_id"] = list("ABCDEF")
    base["horse_number"] = [1, 2] * 3
    base["race_date"] = ["2018-01-01"] * 2 + ["2019-01-05"] * 4
    base["won"] = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    base["complete_results"] = True
    bundle = datasets.prepare_dataset(
        base,
        readiness={"status": "DATA_NOT_READY", "ready_groups": [], "years": [2019]},
        mode="historical_revised",
        min_training_rows=0,
        min_days=0,
    )
    fold = bundle.manifest["folds"]["2019"]
    assert fold["train_rows"] == 2
    assert fold["target_rows"] == 4
    assert fold["nll_target_rows"] == 2
