"""No-fit quarterly routing, strict whole fields and fixed ensemble ordering checks."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/quarterly_refresh_20261106/run.py"
spec = importlib.util.spec_from_file_location("test_quarterly_refresh_run", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def small_frame():
    return pd.DataFrame({"race_id": ["202601010101"] * 2 + ["202604010101"] * 2,
        "horse_id": ["a", "b", "c", "d"], "horse_number": [1., 2., 1., 2.],
        "race_date": ["2026-01-01"] * 2 + ["2026-04-01"] * 2,
        "year": [2026] * 4, "odds": [3., 4., 5., 6.], "won": [True, False, True, False], "field_size": [2.] * 4})


def test_unchanged_v84_and_fixed_71_fit_contract():
    assert len(M.base.FEATURES) == 77
    assert len(M.FEATURES["variant"]) == 84
    assert M.NUM["variant"] == M.NUM["static"] == M.M.NUM
    assert M.EXTRA == []
    assert M.CONFIG["new_features"] == 0
    assert len(M.MAIN_CUTOFFS) == 22 and len(M.CUTOFFS) == 23
    assert M.CONFIG["new_fits"] == 69
    assert M.CONFIG["main_new_fits"] == 66 and M.CONFIG["replay_new_fits"] == 3
    assert M.CONFIG["total_new_fits_with_preflight"] == 71
    assert M.CONFIG["new_calibrator_fits"] == 0
    assert M.CONFIG["rounds"] == 300 and M.CONFIG["seeds"] == [1, 2, 3]
    assert M.CONFIG["execution_order"] == sorted(M.CUTOFFS, reverse=True)
    assert M.member_dir("2026-04-01", 2).as_posix().endswith("fits/cutoff_2026-04-01/seed_02")
    assert M.old_member_dir("static", 2, 2025).as_posix().endswith("track-variant-20261104/fits/year_2025/variant/seed_02")
    with pytest.raises(ValueError, match="Unregistered"):
        M.member_dir("2026-10-01", 1)


def test_native_has_no_query_optin(monkeypatch):
    M.assert_native()
    monkeypatch.setenv("HORSERACING_QUERY_BAGGING_LIB", "forbidden")
    with pytest.raises(ValueError, match="original installed"):
        M.assert_native()


def test_inputs_bind48_old_bodies_and_schedule():
    paths = M.input_paths()
    assert M.WEIGHTS in paths and M.OUT / "cutoff-schedule.json" in paths
    assert len([p for p in paths if p.name == "model.txt"]) == 48
    assert len(M.expected_receipts()) == 69


def test_verify_delegates_without_recursing(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(M, "module", lambda name, path: SimpleNamespace(verify=lambda out: seen.append((path, out)) or {"status": "PASS"}))
    assert M.verify(tmp_path) == {"status": "PASS"}
    assert seen == [(M.HERE / "protocol.py", tmp_path.resolve())]


def test_whole_fields_rejected_before_normalization():
    frame = small_frame()
    M.validate_whole_fields(frame)
    with pytest.raises(ValueError, match="Incomplete"):
        M.validate_whole_fields(frame.iloc[[0, 2, 3]])
    with pytest.raises(ValueError, match="date/size"):
        M.validate_whole_fields(frame.assign(field_size=[2., 3., 2., 2.]))
    with pytest.raises(ValueError, match="number"):
        M.validate_whole_fields(frame.assign(horse_number=[1., 1., 1., 2.]))


def make_saved(folder, frame, p, receipt=None):
    folder.mkdir(parents=True)
    frame.assign(p=p).to_parquet(folder / "predictions.parquet", index=False)
    M.write(folder / "feature_spec.json", {})
    M.write(folder / "receipt.json", {**(receipt or {}), "hashes": {n: M.sha(folder / n) for n in ("predictions.parquet", "feature_spec.json")}})


def test_quarters_stitch_per_seed_then_average_then_field_normalize(monkeypatch, tmp_path):
    frame = small_frame()
    annual = [[.8, .4, .9, .2], [.1, .2, .4, .1], [.3, .3, .2, .8]]
    quarterly = [[.2, .6], [.7, .1], [.1, .3]]
    for seed, a, q in zip(M.SEEDS, annual, quarterly, strict=True):
        make_saved(tmp_path / "annual" / str(seed), frame, a)
        make_saved(tmp_path / "quarter" / str(seed), frame.iloc[2:].reset_index(drop=True), q, {"cutoff": "2026-04-01", "role": "main"})
    monkeypatch.setattr(M, "prepared", lambda out: frame)
    monkeypatch.setattr(M, "old_member_dir", lambda arm, seed, year: tmp_path / "annual" / str(seed))
    monkeypatch.setattr(M, "member_dir", lambda cutoff, seed, out: tmp_path / "quarter" / str(seed))
    actual = M.ensemble(2026, "variant", tmp_path)
    expected = np.array([a[:2] + q for a, q in zip(annual, quarterly, strict=True)])
    np.testing.assert_array_equal(actual.p_raw, expected.mean(axis=0))
    np.testing.assert_array_equal(actual.p, M.metrics.normalize(expected.mean(axis=0), frame.race_id))
    wrong = np.array([M.metrics.normalize(p, frame.race_id) for p in expected]).mean(axis=0)
    assert not np.allclose(actual.p, wrong)
    pd.testing.assert_frame_equal(actual[M.models143.PRED_KEYS], frame, check_exact=True)
    # A later model cannot quietly predict the Q1 rows or overwrite them.
    path = tmp_path / "quarter" / "1" / "predictions.parquet"
    frame.assign(p=.2).to_parquet(path, index=False)
    receipt_path = path.parent / "receipt.json"
    receipt = M.read(receipt_path)
    receipt["hashes"][path.name] = M.sha(path)
    receipt_path.write_text(__import__("json").dumps(receipt))
    with pytest.raises(AssertionError):
        M.ensemble(2026, "variant", tmp_path)


def test_score_requires_exact66main3replay_receipt_set(tmp_path):
    M.write(tmp_path / "fit-complete.json", {"new_fits": 69, "main_new_fits": 66, "replay_new_fits": 3, "receipts": {}})
    with pytest.raises(ValueError, match="Incomplete"):
        M.require_complete(tmp_path)


def test_replay_uses_fixed_july_members_and_preserves_saved_member_bits(monkeypatch, tmp_path):
    frame = small_frame().iloc[:2].assign(race_date="2026-08-01").reset_index(drop=True)
    seen = []
    vectors = {1: np.array([.8, .4]), 2: np.array([.1, .2]), 3: np.array([.3, .3])}
    for seed in M.SEEDS:
        folder = tmp_path / "july" / str(seed)
        folder.mkdir(parents=True)
        M._save_prediction(folder, "predictions-judged389.parquet", frame, np.log(vectors[seed] / (1 - vectors[seed])))
    monkeypatch.setattr(M, "member_dir", lambda cutoff, seed, out: tmp_path / "july" / str(seed))
    monkeypatch.setattr(M, "old_member_dir", lambda arm, seed, year: tmp_path / arm / str(seed))
    def fake_predict(frame, folder, arm, cutoff):
        seen.append((arm, cutoff, folder))
        p = vectors[int(folder.name)]
        return np.log(p / (1 - p))
    monkeypatch.setattr(M, "predict_member", fake_predict)
    actual = M.predict_replay("judged389", frame, tmp_path)
    pd.testing.assert_frame_equal(actual[frame.columns], frame, check_exact=True)
    for arm in M.metrics.ARMS:
        expected = np.mean([M.expit(np.log(p / (1 - p))) for p in vectors.values()], axis=0)
        np.testing.assert_array_equal(actual[f"{arm}_p_raw"], expected)
        for seed in M.SEEDS:
            path = tmp_path / "replay-predictions" / "judged389" / arm / f"seed_{seed:02}.parquet"
            assert path.is_file()
    assert [(arm, cutoff) for arm, cutoff, _ in seen if arm == "variant"] == [("variant", "2026-07-01")] * 3
    assert all(cutoff == "2026-01-01" for arm, cutoff, _ in seen if arm != "variant")
