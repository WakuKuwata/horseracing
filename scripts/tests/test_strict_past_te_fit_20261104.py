"""Research-hook contracts and restoration; no native fitting or real-data loading."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1] / "roi_explore/strict_past_te_20261104/run.py"
)
spec = importlib.util.spec_from_file_location("test_strict_te_fit", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frame():
    return pd.DataFrame(
        {
            "race_id": np.repeat([f"r{i}" for i in range(1, 7)], 2),
            "horse_id": [f"h{i}" for i in range(12)],
            "race_date": pd.to_datetime(
                np.repeat(pd.date_range("2007-01-01", periods=6).to_numpy(), 2)
            ),
            "jockey_id": pd.Categorical(["a", "b"] * 6),
            "trainer_id": pd.Categorical(["x", "y"] * 6),
            "win": [1, 0] * 6,
            "previous_weight": [450.0] * 12,
        },
        index=pd.Index(range(12), name="fit-row"),
    )


def record(tmp_path):
    return NS(active_role="outer", record_output=tmp_path, te_records={})


def test_noop_hook_exact_and_original_binding_restored(tmp_path):
    df = frame()
    prior = float(df.win.mean())
    original = M.ORIGINAL_TE
    expected = original(
        df,
        "jockey_id",
        race_id_col="race_id",
        race_date_col="race_date",
        label_col="win",
        prior=prior,
        smoothing=10,
    )
    recorder = record(tmp_path)
    old_serializer = M.R.S
    with M.te_context(recorder, "neutral"):
        actual = M.predictor_module.oof_target_encode(
            df,
            "jockey_id",
            race_id_col="race_id",
            race_date_col="race_date",
            label_col="win",
            prior=prior,
            smoothing=10,
        )
        assert M.R.S is M.S
    pd.testing.assert_series_equal(actual, expected, check_exact=True)
    assert M.predictor_module.oof_target_encode is original and M.R.S is old_serializer
    audit = pd.read_parquet(tmp_path / "te-audit/outer/jockey_id.parquet")
    assert (
        audit.horse_id.tolist() == df.horse_id.tolist()
        and audit.source_index.tolist() == df.index.tolist()
    )
    assert recorder.te_records["outer"]["jockey_id"]["rows"] == 12


def test_candidate_hook_has_before_day_evidence_and_does_not_mutate_inputs(tmp_path):
    df = frame()
    before = df.copy(deep=True)
    recorder = record(tmp_path)
    with M.te_context(recorder, "candidate"):
        values = M.predictor_module.oof_target_encode(
            df,
            "jockey_id",
            race_id_col="race_id",
            race_date_col="race_date",
            label_col="win",
            prior=0.5,
            smoothing=10,
        )
    assert values.iloc[0] == 1 / 16 and values.iloc[2] == 6 / 11
    pd.testing.assert_frame_equal(df, before, check_exact=True)
    audit = pd.read_parquet(tmp_path / "te-audit/outer/jockey_id.parquet")
    assert audit.global_starts_before.tolist() == [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10]
    assert audit.role.eq("outer").all() and audit.row_position.tolist() == list(
        range(12)
    )
    assert (
        audit.global_last_source_day.dropna()
        < audit.loc[audit.global_last_source_day.notna(), "day"]
    ).all()


def test_failed_candidate_hook_restores_both_module_bindings(tmp_path):
    df = frame()
    df.loc[0, "win"] = 2
    old_te = M.predictor_module.oof_target_encode
    old_serializer = M.R.S
    with pytest.raises(ValueError, match="binary"):
        with M.te_context(record(tmp_path), "candidate"):
            M.predictor_module.oof_target_encode(
                df,
                "jockey_id",
                race_id_col="race_id",
                race_date_col="race_date",
                label_col="win",
                smoothing=10,
            )
    assert M.predictor_module.oof_target_encode is old_te and M.R.S is old_serializer


def test_plain_control_is_no_patch_and_invalid_modes_rejected(tmp_path):
    old = M.predictor_module.oof_target_encode
    with M.te_context(record(tmp_path), "plain"):
        assert M.predictor_module.oof_target_encode is old
    with pytest.raises(ValueError, match="Unknown"):
        with M.te_context(record(tmp_path), "invalid"):
            pass


def test_registered_fit_counts_recipe_and_output_contract(tmp_path):
    assert M.CONFIG["main_outer_fits"] == 21 and M.CONFIG["main_booster_fits"] == 168
    assert (
        M.CONFIG["smoke"]["booster_fits"] == 6
        and M.CONFIG["neutral_aa"]["booster_fits"] == 1
    )
    recipe = M.R.original.recipe(seed=43)
    assert dict(recipe.params) == {"n_estimators": 900} and recipe.te_smoothing == 10
    assert recipe.target_encode_cols == ("jockey_id", "trainer_id")
    assert (
        M.folder(2026, 43, out=tmp_path)
        == tmp_path / "fits/year_2026/seed_43/candidate"
    )
    assert len([p for p in M.input_paths() if p.name == "model.txt"]) == 168


def test_final_encoders_are_exact_reference_and_wrong_mapping_rejected(tmp_path):
    import pickle
    from horseracing_training.target_encoding import TargetEncoder

    encoder = TargetEncoder("jockey_id", 0.5, {"a": 0.4}, 10.0)
    with (tmp_path / "preprocessor.pkl").open("wb") as h:
        pickle.dump({"encoders": {"jockey_id": encoder}}, h)
    assert M.check_final_encoders(
        NS(encoders_={"jockey_id": encoder}), tmp_path, check_recipe=False
    )
    changed = TargetEncoder("jockey_id", 0.5, {"a": 0.41}, 10.0)
    with pytest.raises(ValueError, match="final TE"):
        M.check_final_encoders(
            NS(encoders_={"jockey_id": changed}), tmp_path, check_recipe=False
        )


def test_native_roundtrip_uses_immutable_serving_model_without_attribute_mutation(
    monkeypatch,
):
    class Identity:
        def transform(self, x):
            return np.asarray(x, float)

    original_booster = object()
    trained_booster = object()
    calibrator = Identity()
    loaded = M.S.ServingModel(
        "frozen-regression", original_booster, 0.0, calibrator, [], []
    )
    base = NS(win_model_=NS(booster_=trained_booster), calibrator_=calibrator)
    rows = pd.DataFrame(
        {
            "race_id": ["r", "r"],
            "horse_id": ["a", "b"],
            "weight": [450.0, 460.0],
            "weight_diff": [0.0, 0.0],
            "carried_weight_ratio": [0.12, 0.12],
        }
    )
    template = rows[M.B.KEYS].copy()
    for name in M.B.PROBABILITY_COLUMNS:
        template[name] = 0.0
    seen = []

    def raw(model, data, counts):
        assert model.booster in (original_booster, trained_booster)
        seen.append(model.booster)
        return np.array([0.2, -0.2]), np.array([0.6, 0.4])

    monkeypatch.setattr(M.B, "batch_raw", raw)
    predictions, checks = M.predict_all(base, loaded, NS(frame=rows), template)
    assert loaded.booster is original_booster and loaded.calibrator is calibrator
    assert seen == [
        original_booster,
        trained_booster,
        original_booster,
        trained_booster,
    ]
    assert all(v["margin_reload_bit_equal"] for v in checks.values())
    for value in predictions.values():
        np.testing.assert_array_equal(value.p_raw_margin, [0.2, -0.2])
