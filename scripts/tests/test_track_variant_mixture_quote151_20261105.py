"""Fixed judgement-price MEV inputs and original model identity without real fits."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "track_variant_mixture_quote151_test",
    ROOT / "scripts/roi_explore/track_variant_mixture_20261105/quote151.py",
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def model_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ENS", tmp_path)
    recipe = {"training_cutoff_by_year": {"2026": {"train_from": 2007, "train_through": 2025}},
              "train_from": 2007, "train_through": 2025, "trained_for_year": 2026,
              "objective": "binary", "rounds": 300, "features": ["odds"],
              "cats": [], "cat_maps": {}, "feature_hash": "original"}
    (tmp_path / "ensemble.spec.json").write_text(json.dumps(recipe))
    members = [{"seed": seed, "path": f"seed_{seed:02}/model_2026.txt"} for seed in range(1, 16)]
    (tmp_path / "ensemble_2026.json").write_text(json.dumps({"year": 2026, "members": members}))
    for seed in range(1, 16):
        folder = tmp_path / f"seed_{seed:02}"
        folder.mkdir()
        (folder / "model.spec.json").write_text(json.dumps(dict(recipe, seed=seed)))
    return tmp_path


def test_all15_original_models_and_past_only_recipe_required(tmp_path, monkeypatch):
    folder = model_directory(tmp_path, monkeypatch)
    paths = M.model_paths()
    assert len(paths) == 32 and len([p for p in paths if p.suffix == ".txt"]) == 15
    path = folder / "seed_04/model.spec.json"
    changed = json.loads(path.read_text())
    changed["train_through"] = 2026
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="past-only2026"):
        M.model_paths()


def test_latest_year_or_member_schema_substitution_rejected(tmp_path, monkeypatch):
    folder = model_directory(tmp_path, monkeypatch)
    path = folder / "seed_02/model.spec.json"
    changed = json.loads(path.read_text())
    changed["feature_hash"] = "different"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="schema"):
        M.model_paths()
    path = folder / "ensemble_2026.json"
    changed = json.loads(path.read_text())
    changed["year"] = 2027
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="manifest identity"):
        M.model_paths()


def quote_fixture(monkeypatch):
    vectors = [np.array([.7 + i * .01, .3, 1e-8]) for i in range(15)]
    raw = np.column_stack(vectors).mean(axis=1)
    rows = pd.DataFrame({"race_id": ["202601010101"] * 3, "horse_id": ["a", "b", "c"],
                         "race_date": ["2026-01-01"] * 3, "horse_number": [1, 2, 3],
                         "odds": [2., 4., 8.], "O_J": [2., 4., 8.], "O_F": [99., 99., 99.],
                         "payout_yen": [200, 0, 0], "post_time": ["2026-01-01T12:00:00+09:00"] * 3,
                         "current_ens15": raw, "q": [4 / 7, 2 / 7, 1 / 7]})

    class Booster:
        def __init__(self, p):
            self.p = p

        def current_iteration(self):
            return 300

        def num_feature(self):
            return 77

        def dump_model(self):
            return {"objective": "binary sigmoid:1"}

        def predict(self, data, num_threads):
            assert num_threads == 1
            np.testing.assert_array_equal(data.odds, rows.O_J)
            return self.p

    class Model:
        def load_members(self, manifest):
            assert manifest.name == "ensemble_2026.json"
            return [Booster(p) for p in vectors], "frozen-manifest"

        def design_matrix(self, value):
            return value

    monkeypatch.setattr(M.pd, "read_parquet", lambda path: rows.copy())
    monkeypatch.setattr(M.market_ev, "EnsembleMarketEvModel", SimpleNamespace(load=lambda *args: Model()))
    monkeypatch.setitem(M.CONFIG, "rows", 3)
    monkeypatch.setitem(M.CONFIG, "races", 1)
    return rows, raw


def test_quote_price_raw15_mean_then_clip_no_field_normalization(monkeypatch):
    rows, raw = quote_fixture(monkeypatch)
    result, audit = M.predict_quote_rows({"202601010101"})
    np.testing.assert_array_equal(result.p_mev, np.clip(raw, 1e-6, 1 - 1e-6))
    np.testing.assert_allclose(result.q, rows.q, atol=1e-15)
    assert not np.isclose(result.p_mev.sum(), 1.)
    assert audit["current_ens15_maximum_difference"] == 0.
    assert audit["new_fits"] == 0 and not audit["mean_field_normalization_applied"]


def test_partial_quote_field_or_changed_price_rejected_before_model(monkeypatch):
    rows, _ = quote_fixture(monkeypatch)
    with pytest.raises(ValueError, match="original131 full fields"):
        M.predict_quote_rows(set())
    rows.loc[0, "odds"] = 99.
    with pytest.raises(ValueError, match="closing odds"):
        M.predict_quote_rows({"202601010101"})


def test_original_saved_mev_probability_parity_is_fail_closed(monkeypatch):
    rows, _ = quote_fixture(monkeypatch)
    rows.loc[0, "current_ens15"] += .001
    with pytest.raises(AssertionError):
        M.predict_quote_rows({"202601010101"})
