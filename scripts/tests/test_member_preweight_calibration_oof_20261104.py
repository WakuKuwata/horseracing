"""Zero-booster OOF contracts; three tiny isotonic reference fits are test-only."""

import datetime as dt
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/member_preweight_calibration_20261104/oof.py"
)
spec = importlib.util.spec_from_file_location("test_member_preweight_oof", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def er(i, winners=("a",), n=2):
    return NS(
        context=NS(
            race_id=f"r{i}",
            race_date=dt.date(2007, 1, i),
            started_horses=[NS(horse_id=h) for h in ["a", "b"]],
        ),
        n_result_rows=n,
        labels=[NS(horse_id=h, win=int(h in winners)) for h in ["a", "b"]],
    )


def test_fixed_no_booster_counts_and_all_saved_roles_bound():
    assert M.CONFIG["additional_booster_fits"] == 0
    assert M.CONFIG["new_isotonic_fits"] == M.CONFIG["aa_isotonic_refits"] == 21
    assert len([p for p in M.input_paths() if p.name == "model.txt"]) == 168
    assert M.CONFIG["routing"]["full"] == "original member calibrator unchanged"
    assert list(M.F.WEIGHT_MASK_COLUMNS) == [
        "weight",
        "weight_diff",
        "carried_weight_ratio",
    ]


def test_original_day_blocks_and_cutoffs_are_reconstructed():
    races = [er(i) for i in range(1, 17)]
    trace = [{"role": "outer", "train_race_ids": [f"r{i}" for i in range(1, 17)]}]
    for k in range(1, 8):
        ids = [f"r{i}" for i in range(1, 2 * k + 1)]
        trace.append(
            {
                "role": f"inner_{k:02}",
                "train_race_ids": ids,
                "train_ids_sha256": M.stable(ids),
                "train_from": "2007-01-01",
                "train_through": str(dt.date(2007, 1, 2 * k)),
                "prediction_from": str(dt.date(2007, 1, 2 * k + 1)),
                "prediction_through": str(dt.date(2007, 1, 2 * k + 2)),
            }
        )
    plans = M.plan_blocks(list(reversed(races)), 2020, trace)
    assert [[r.context.race_id for r in targets] for _, _, targets in plans] == [
        [f"r{2 * k + 1}", f"r{2 * k + 2}"] for k in range(1, 8)
    ]
    trace[2]["train_through"] = "2007-01-05"
    with pytest.raises(ValueError, match="partition"):
        M.plan_blocks(races, 2020, trace)


def test_complete_started_dead_heat_is_retained_no_winner_and_partial_are_excluded():
    kept, incomplete, dead = M.eligible_targets(
        [er(1), er(2, ("a", "b")), er(3, (), 2), er(4, ("a",), 1)]
    )
    assert len(kept) == 2 and incomplete == 2 and dead == 1
    assert kept[1][2] == {"a", "b"}


def test_block_selection_preserves_context_order_categories_and_labels():
    races = [er(1, ("a", "b")), er(2)]
    kept, _, _ = M.eligible_targets(races)
    d = pd.DataFrame(
        {
            "race_id": ["r2", "r1", "r2", "r1"],
            "horse_id": ["b", "b", "a", "a"],
            "race_date": pd.to_datetime(
                ["2007-01-02", "2007-01-01", "2007-01-02", "2007-01-01"]
            ),
            "x": [20, 10, 21, 11],
            "category": pd.Categorical(["v", "w", "v", "w"], categories=["v", "w"]),
        }
    )
    rows, counts, meta = M.block_rows(d, d.groupby("race_id", sort=False).indices, kept)
    assert counts == [2, 2] and rows.x.tolist() == [11, 10, 21, 20]
    assert rows.category.dtype == d.category.dtype and meta.y_win.tolist() == [
        1,
        1,
        1,
        0,
    ]
    d.loc[3, "horse_id"] = "unknown"
    with pytest.raises(ValueError, match="complete started"):
        M.block_rows(d, d.groupby("race_id", sort=False).indices, kept)


class Encoder:
    def transform(self, values):
        return values.map({"a": 0.1, "b": 0.2}).to_numpy()


class Booster:
    def predict(self, x, raw_score, num_threads):
        assert raw_score is True and num_threads == 1
        return x["x"].to_numpy(float) + x["jockey_id"].to_numpy(float)


def test_batch_only_native_margins_and_each_race_softmax():
    model = NS(
        feature_cols=["x", "jockey_id"],
        encoders={"jockey_id": Encoder()},
        booster=Booster(),
    )
    d = pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r2", "r2"],
            "horse_id": ["a", "b", "c", "d"],
            "x": [1000.0, 999.0, -1000.0, -999.0],
            "jockey_id": ["a", "b", "a", "b"],
        }
    )
    margin, raw = M.batch_raw(model, d, [2, 2])
    expected = np.r_[
        np.exp([0.0, -0.9]) / np.exp([0.0, -0.9]).sum(),
        np.exp([-1.1, 0.0]) / np.exp([-1.1, 0.0]).sum(),
    ]
    np.testing.assert_allclose(raw, expected, atol=1e-13, rtol=0)
    assert margin.tolist() == [1000.1, 999.2, -999.9, -998.8]
    with pytest.raises(ValueError, match="contiguous"):
        M.batch_raw(model, d.iloc[[0, 2, 1, 3]], [2, 2])


def test_preweight_mask_preserves_previous_weight_first3f_and_every_other_column():
    d = pd.DataFrame(
        {
            "weight": [450.0, 460.0],
            "weight_diff": [2.0, 3.0],
            "carried_weight_ratio": [0.12, 0.13],
            "prev_weight": [449.0, 459.0],
            "asof_rel_first3f_avg": [0.1, np.nan],
            "race_id": ["r", "r"],
        }
    )
    masked = M.F.preweight(d)
    assert masked[list(M.F.WEIGHT_MASK_COLUMNS)].isna().all().all()
    pd.testing.assert_frame_equal(
        masked.drop(columns=list(M.F.WEIGHT_MASK_COLUMNS)),
        d.drop(columns=list(M.F.WEIGHT_MASK_COLUMNS)),
    )
    assert d.weight.tolist() == [450.0, 460.0]


def test_full_ooof_reference_isotonic_exact_and_original_not_replaced(monkeypatch):
    for key in [
        "MIN_OOF_RACES",
        "MIN_OOF_ROWS",
        "MIN_OOF_POSITIVES",
        "MIN_OOF_DISTINCT_SCORES",
    ]:
        monkeypatch.setattr(M, key, 1)
    samples = pd.DataFrame(
        {
            "race_id": ["r1"] * 3 + ["r2"] * 3,
            "y_win": [1, 0, 0, 1, 0, 0],
            "full_raw": [0.6, 0.3, 0.1, 0.4, 0.35, 0.25],
            "preweight_raw": [0.5, 0.3, 0.2, 0.45, 0.3, 0.25],
        }
    )
    samples = pd.concat([samples, samples], ignore_index=True)
    samples["race_id"] = np.repeat(["r1", "r2", "r3", "r4"], 3)
    original = M.fit_calibrator(
        samples.full_raw, samples.y_win, method="isotonic", clip=1e-6
    )
    before = M.canonical(original.params_dict())
    t = pd.DataFrame(
        {
            "race_id": samples.race_id,
            "horse_id": ["a", "b", "c"] * 4,
            "won_placeholder": [False] * len(samples),
            **{c: np.zeros(len(samples)) for c in M.PROBABILITY_COLUMNS},
        }
    )
    t["p_raw_softmax"] = samples.preweight_raw
    t = M.assemble_frame(t, original)
    metadata = {
        "fit_info": {
            "calibration_protocol": {
                "threshold_checksum": M.stable(original.params_dict())
            }
        }
    }
    report = M.reproduce_original(samples, original, metadata, t)
    assert (
        report["params_dict_exact"] and report["outer_preweight_five_columns_bit_equal"]
    )
    assert (
        not report["original_calibrator_replaced"]
        and M.canonical(original.params_dict()) == before
    )
    metadata["fit_info"]["calibration_protocol"]["threshold_checksum"] = "wrong"
    with pytest.raises(ValueError, match="checksum"):
        M.reproduce_original(samples, original, metadata, t)


def test_insufficient_sample_never_silently_becomes_identity():
    d = pd.DataFrame({"race_id": ["r"], "y_win": [1], "full_raw": [0.5]})
    with pytest.raises(ValueError, match="sufficiency"):
        M.sufficiency(d, "full_raw")
