"""No-fit recipe and fixed ensemble order checks for the jockey-horse familiarity screen."""

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/jockey_horse_20261106/run.py"
)
spec = importlib.util.spec_from_file_location("test_jockey_horse_run", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_exact_77_v84_new88_contract_and_fixed_recipe():
    assert len(M.base.FEATURES) == 77
    assert {a: len(v) for a, v in M.FEATURES.items()} == {"variant": 88}
    assert M.NUM["static"] == M.oldvariant.NUM["variant"]
    assert M.NUM["variant"] == M.NUM["static"] + M.CONDITION_EXTRA
    assert len(M.CONDITION_EXTRA) == 4 and set(M.CONDITION_EXTRA).isdisjoint(
        M.STATIC_EXTRA
    )
    assert M.EXTRA == M.JOCKEY_HORSE_EXTRA == M.feature_builder.EXTRA
    assert M.EXTRA == ["jh_prior_starts_log1p", "jh_prior_ride_share",
                       "jh_days_since_pair_ride", "jh_returning_switch"]
    assert M.PROVENANCE_COLUMN == M.feature_builder.LAST
    assert M.PROVENANCE_COLUMN == "jh_last_prior_run_date"
    assert all(M.PROVENANCE_COLUMN not in columns for columns in M.NUM.values())
    assert M.CONFIG["new_calibrator_fits"] == 0
    assert M.CONFIG["bootstrap"]["seed"] == 20261106
    assert all(v[-len(M.base.CAT) :] == M.base.CAT for v in M.FEATURES.values())
    assert M.CONFIG["seeds"] == [1, 2, 3] and M.CONFIG["new_fits"] == 24
    assert M.CONFIG["rounds"] == 300
    assert M.CONFIG["execution_order"] == list(range(2026, 2018, -1))
    assert (
        M.member_dir("static", 2, 2025)
        .as_posix()
        .endswith("track-variant-20261104/fits/year_2025/variant/seed_02")
    )
    assert (
        M.member_dir("variant", 2, 2025)
        .as_posix()
        .endswith("jockey-horse-20261106/fits/year_2025/variant/seed_02")
    )


def test_average_raw_before_race_normalization_has_distinct_contract():
    probabilities = np.array([[0.8, 0.4], [0.1, 0.2], [0.3, 0.3]])
    actual = M.metrics.normalize(probabilities.mean(axis=0), ["r", "r"])
    wrong = np.stack([M.metrics.normalize(p, ["r", "r"]) for p in probabilities]).mean(
        axis=0
    )
    assert not np.allclose(actual, wrong)
    assert actual.sum() == pytest.approx(1.0)


def test_original_stock_native_and_no_query_optin(monkeypatch):
    M.assert_native()
    monkeypatch.setenv("HORSERACING_QUERY_BAGGING_LIB", "forbidden")
    with pytest.raises(ValueError, match="original installed"):
        M.assert_native()


def test_paths_bind_all48_control_models_and_raw_weights():
    paths = M.input_paths()
    assert M.ROWS in paths and M.WEIGHTS in paths
    assert len([p for p in paths if p.name == "model.txt"]) == 48
    assert (
        M.control_dir(1, 2026)
        .as_posix()
        .endswith("seed_01/year_2026/weighted_baseline")
    )


def test_protocol_verification_delegates_without_recursing(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        M,
        "module",
        lambda name, path: SimpleNamespace(
            verify=lambda out: seen.append((path, out)) or {"status": "PASS"}
        ),
    )
    assert M.verify(tmp_path) == {"status": "PASS"}
    assert seen == [(M.HERE / "protocol.py", tmp_path.resolve())]


def test_prepared_v84_columns_and_count_are_immutable():
    old = pd.DataFrame(
        {
            "race_id": ["r", "r"],
            "horse_id": ["a", "b"],
            "variant_spdfig_count": [0.0, 3.0],
            "old": [np.nan, 1.0],
        }
    )
    candidate = old.assign(**{c: [np.nan, 0.1] for c in M.CONDITION_EXTRA})
    candidate[M.PROVENANCE_COLUMN] = pd.to_datetime([None, "2025-01-01"])
    M.assert_preserved_input(candidate, old)
    with pytest.raises(AssertionError):
        M.assert_preserved_input(candidate.assign(variant_spdfig_count=[1.0, 3.0]), old)
    with pytest.raises(ValueError, match="Exactly four"):
        M.assert_preserved_input(candidate.assign(unregistered=0), old)
    with pytest.raises(ValueError, match="provenance"):
        M.assert_preserved_input(candidate.drop(columns=M.PROVENANCE_COLUMN), old)


@pytest.mark.parametrize("observed", ["2026-01-01", "2026-01-02"])
def test_provenance_rejects_target_day_and_future_before_training(observed):
    frame = pd.DataFrame(
        {"race_date": pd.to_datetime(["2026-01-01"]), M.PROVENANCE_COLUMN: pd.to_datetime([observed])}
    )
    with pytest.raises(ValueError, match="strictly before"):
        M.validate_observation_cutoff(frame)


def test_provenance_allows_past_and_missing_without_filling():
    frame = pd.DataFrame(
        {"race_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
         M.PROVENANCE_COLUMN: pd.to_datetime(["2025-12-31", None])}
    )
    before = frame.copy()
    M.validate_observation_cutoff(frame)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def test_latest_prior_context_date_is_retained_when_current_rider_is_unknown():
    previous = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"],
                             "race_date": pd.to_datetime(["2026-01-01"]),
                             "variant_spdfig_recent3": [2.0]})
    frame = previous.assign(**{name: np.nan for name in M.EXTRA})
    frame[M.PROVENANCE_COLUMN] = pd.to_datetime(["2025-12-31"])
    before = frame.copy()
    M.assert_preserved_input(frame, previous)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def test_first_time_rider_zero_experience_keeps_prior_context_without_pair_gap():
    previous = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"],
                             "race_date": pd.to_datetime(["2026-01-01"]),
                             "jockey_change": [1.]})
    frame = previous.assign(jh_prior_starts_log1p=0., jh_prior_ride_share=0.,
                            jh_days_since_pair_ride=np.nan, jh_returning_switch=0.)
    frame[M.PROVENANCE_COLUMN] = pd.to_datetime(["2025-12-31"])
    before = frame.copy()
    M.assert_preserved_input(frame, previous)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def small_frame(year):
    return pd.DataFrame(
        {
            "race_id": [f"{year}01010101"] * 2,
            "horse_id": ["a", "b"],
            "horse_number": [1.0, 2.0],
            "race_date": [f"{year}-01-01"] * 2,
            "year": [year] * 2,
            "odds": [3.0, 4.0],
            "won": [True, False],
            "field_size": [2.0, 2.0],
        }
    )


def test_ensemble_keeps_seed_order_and_normalizes_only_after_mean(
    monkeypatch, tmp_path
):
    d = small_frame(2026)
    vectors = [[0.8, 0.4], [0.1, 0.2], [0.3, 0.3]]
    for seed, p in zip(M.SEEDS, vectors, strict=True):
        folder = tmp_path / f"seed_{seed}"
        folder.mkdir()
        d.assign(p=p).to_parquet(folder / "predictions.parquet", index=False)
        M.write(
            folder / "receipt.json",
            {"hashes": {"predictions.parquet": M.sha(folder / "predictions.parquet")}},
        )
    monkeypatch.setattr(
        M, "member_dir", lambda arm, seed, year, out: tmp_path / f"seed_{seed}"
    )
    actual = M.ensemble(2026, "variant", tmp_path)
    np.testing.assert_array_equal(actual.p_raw, np.mean(np.array(vectors), axis=0))
    np.testing.assert_array_equal(
        actual.p, M.metrics.normalize(actual.p_raw, actual.race_id)
    )
    wrong = np.mean([M.metrics.normalize(p, actual.race_id) for p in vectors], axis=0)
    assert not np.allclose(actual.p, wrong)


def control_fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "CONTROLS", tmp_path / "weighted")
    monkeypatch.setattr(M, "STATIC_ROOT", tmp_path / "v84")
    train, target = small_frame(2025), small_frame(2026)
    maps = {col: {"a": 0} for col in M.base.CAT}
    info = {"vector_sha256": "a" * 64, "recipe": "same"}
    key_sha = hashlib.sha256(
        train[M.models143.KEYS].to_csv(index=False).encode()
    ).hexdigest()
    M.STATIC_ROOT.mkdir()
    M.write(M.STATIC_ROOT / "protocol.json", {"fixed": True})
    complete = {
        str(
            (M.member_dir("static", s, y) / "receipt.json").relative_to(M.STATIC_ROOT)
        ): "0" * 64
        for y in M.YEARS
        for s in M.SEEDS
    }
    for seed in M.SEEDS:
        params = dict(
            M.base.BASE_PARAMS, seed=seed, objective="binary", metric="binary_logloss"
        )
        for arm in ("control", "static"):
            folder = M.member_dir(arm, seed, 2026)
            folder.mkdir(parents=True)
            (folder / "model.txt").write_text("fixedbody")
            target[M.models143.PRED_KEYS].to_parquet(
                folder / "predictions.parquet", index=False
            )
            nums = M.NUM[arm]
            spec = {
                "features": nums,
                "cats": M.base.CAT,
                "cat_maps": maps,
                "params": params,
                "feature_order": nums + M.base.CAT,
                "objective": "binary",
                "training_cutoff": "2025-01-01",
                "trained_for_year": 2026,
                "target_year": 2026,
                "train_through": 2025,
                "weight_vector_sha256": info["vector_sha256"],
            }
            M.write(folder / "feature_spec.json", spec)
            hashes = {
                n: M.sha(folder / n)
                for n in ["model.txt", "feature_spec.json", "predictions.parquet"]
            }
            if arm == "control":
                receipt = {
                    "hashes": hashes,
                    "actual_iterations": 300,
                    "recipe": {
                        "weights": info,
                        "params": params,
                        "rounds": 300,
                        "seed": seed,
                        "arm": "weighted_baseline",
                        "train_start": "2025-01-01",
                        "train_end": "2025-01-01",
                        "train_rows": 2,
                        "target_start": "2026-01-01",
                        "target_end": "2026-01-01",
                        "target_rows": 2,
                    },
                }
            else:
                receipt = {
                    "hashes": hashes,
                    "year": 2026,
                    "seed": seed,
                    "rounds": 300,
                    "arm": "variant",
                    "smoke": False,
                    "train_rows": 2,
                    "target_rows": 2,
                    "training_cutoff": "2025-01-01",
                    "train_key_sha256": key_sha,
                    "weight_info": info,
                    "native_library_sha256": M.NATIVE_SHA,
                    "protocol_sha256": M.sha(M.STATIC_ROOT / "protocol.json"),
                    "roundtrip_raw_bit_equal": True,
                    "roundtrip_max_abs_difference": 0.0,
                }
            M.write(folder / "receipt.json", receipt)
            if arm == "static":
                complete[str((folder / "receipt.json").relative_to(M.STATIC_ROOT))] = (
                    M.sha(folder / "receipt.json")
                )
    M.write(M.STATIC_ROOT / "fit-complete.json", {"new_fits": 24, "receipts": complete})
    return train, target, maps, info


def test_all_six_saved_controls_matched_for_each_year(monkeypatch, tmp_path):
    train, target, maps, info = control_fixture(monkeypatch, tmp_path)
    assert len(M.matched_controls(train, target, 2026, maps, info)) == 6


@pytest.mark.parametrize(
    "change", ["weight", "category", "feature_order", "native", "rounds", "train_order"]
)
def test_consistent_but_wrong_v84_receipt_or_spec_is_rejected(
    monkeypatch, tmp_path, change
):
    train, target, maps, info = control_fixture(monkeypatch, tmp_path)
    folder = M.member_dir("static", 2, 2026)
    receipt = json.loads((folder / "receipt.json").read_text())
    spec = json.loads((folder / "feature_spec.json").read_text())
    if change == "weight":
        receipt["weight_info"]["vector_sha256"] = "b" * 64
    elif change == "native":
        receipt["native_library_sha256"] = "b" * 64
    elif change == "rounds":
        receipt["rounds"] = 299
    elif change == "train_order":
        receipt["train_key_sha256"] = "b" * 64
    elif change == "category":
        spec["cat_maps"][M.base.CAT[0]] = {"a": 1}
    else:
        spec["feature_order"] = spec["feature_order"][::-1]
    (folder / "feature_spec.json").write_text(json.dumps(spec))
    receipt["hashes"]["feature_spec.json"] = M.sha(folder / "feature_spec.json")
    (folder / "receipt.json").write_text(json.dumps(receipt))
    complete_path = M.STATIC_ROOT / "fit-complete.json"
    complete = json.loads(complete_path.read_text())
    complete["receipts"][str((folder / "receipt.json").relative_to(M.STATIC_ROOT))] = (
        M.sha(folder / "receipt.json")
    )
    complete_path.write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="V84 training recipe"):
        M.matched_controls(train, target, 2026, maps, info)
