"""Preparation provenance, model schema and graph roundtrip checks."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/opposition_clock_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("opposition_clock_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    obs = pd.DataFrame({"race_id": ["past"], "horse_id": ["h"], "race_date": [pd.Timestamp("2020-01-01").date()],
        "spdfig_z": [1.], "time_s": [100.], "result_status": ["finished"]})
    meta = pd.DataFrame({"race_id": ["past"], "race_date": pd.to_datetime(["2020-01-01"]),
        "track_type": ["芝"], "distance": [1600.], "going": ["良"], "unused": ["ignored"]})
    target = pd.DataFrame({"race_id": ["now"], "horse_id": ["h"], "race_date": ["2020-02-01"],
        "track_type": ["芝"], "distance": [1600.], "going": ["重"], "variant_spdfig_count": [1],
        "variant_spdfig_avg": [1.], "original_missing": [np.nan], "original_signed_zero": [-0.]})
    return obs, meta, target


def test_exact_metadata_join_original_bits_and_only_four_model_columns_plus_last():
    obs, meta, target = materials()
    enriched = P.F.enrich_observations(obs, meta)
    P.assert_original_unchanged(obs, enriched)
    result, audit = P.append_features(target, enriched)
    P.assert_original_unchanged(target, result)
    assert np.signbit(result.original_signed_zero.iloc[0])
    assert audit["selected_observation_pairs"] == audit["target_with_history_rows"] == 1
    assert "going" not in enriched and "unused" not in enriched
    assert set(result)-set(target) == set(P.EXTRA+[P.F.LAST])
    assert all(result[c].dtype == np.dtype("float64") for c in P.EXTRA)
    np.testing.assert_array_equal(result[P.EXTRA].to_numpy(float), [[1., 1., 0., 0.]])


def test_saved_graphs_are_minimal_reconstructible_and_roundtrip(tmp_path):
    obs, meta, target = materials()
    enriched = P.F.enrich_observations(obs, meta)
    expected_graphs = {"prior-ability-graph.parquet": enriched[P.F.PRIOR_GRAPH_COLUMNS],
        "clock-revaluation-graph.parquet": enriched[P.F.CLOCK_GRAPH_COLUMNS]}
    for name, graph in expected_graphs.items():
        P.save(tmp_path/name, graph)
        pd.testing.assert_frame_equal(graph, pd.read_parquet(tmp_path/name), check_exact=True)
    result, _ = P.append_features(target, enriched)
    P.save(tmp_path/"features.parquet", result)
    P.assert_original_unchanged(target, pd.read_parquet(tmp_path/"features.parquet"))
    with pytest.raises(FileExistsError):
        P.save(tmp_path/"features.parquet", result)


@pytest.mark.parametrize("change", ["duplicate_metadata", "missing_race", "wrong_date", "duplicate_observation"])
def test_enrichment_refuses_ambiguous_or_mismatched_provenance(change):
    obs, meta, _ = materials()
    if change == "duplicate_metadata":
        meta = pd.concat([meta, meta])
    elif change == "missing_race":
        meta.loc[0, "race_id"] = "other"
    elif change == "wrong_date":
        meta.loc[0, "race_date"] = pd.Timestamp("2020-01-02")
    else:
        obs = pd.concat([obs, obs])
    with pytest.raises(ValueError):
        P.F.enrich_observations(obs, meta)


def test_existing_extras_or_metadata_cannot_be_silently_overwritten():
    obs, meta, target = materials()
    with pytest.raises(ValueError, match="overwrite"):
        P.F.enrich_observations(obs.assign(oc_surface="dirt"), meta)
    target[P.EXTRA[0]] = 999.
    with pytest.raises(ValueError, match="overwrite"):
        P.append_features(target, P.F.enrich_observations(obs, meta))


def test_bit_guard_detects_signed_zero_change_even_when_values_compare_equal():
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"x": [-0.]}), pd.DataFrame({"x": [0.]}))


def test_parent_manifest_mapping_refuses_escape_and_wrong_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    path = tmp_path/"data.txt"
    path.write_text("fixed")
    P.verify_mapping({"data.txt": P.sha(path)}, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        P.verify_mapping({"data.txt": "0"*64}, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        P.verify_mapping({"../escape.txt": "0"*64}, tmp_path)
