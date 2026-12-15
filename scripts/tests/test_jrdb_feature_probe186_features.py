"""F/D186 leakage and native-original tests; invented bytes, no external access."""

import copy
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import make_member_receipt
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe186 import features as F


def test_raw_decoder_dependency_closure_has_six_exact_absolute_pins():
    expected = {
        F.ROOT / "scrape/src/horseracing_scrape/jrdb" / name
        for name in (
            "ids.py",
            "decode.py",
            "models.py",
            "errors.py",
            "profile.py",
            "layout/__init__.py",
        )
    }
    assert set(F.DECODER_DEPENDENCY_PATHS) == expected
    assert len(F.DECODER_DEPENDENCY_PATHS) == 6
    assert Path(F.__file__).resolve() not in expected
    pins = F.decoder_dependency_hashes()
    for path, digest in pins.items():
        assert Path(path).is_absolute() and re.fullmatch("[a-f0-9]{64}", digest)
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    F.require_decoder_dependencies(pins)


def test_different_decoder_dependency_bytes_are_refused_without_editing_source():
    pins = F.decoder_dependency_hashes()
    pins[next(iter(pins))] = "0" * 64
    with pytest.raises(ValueError, match="DECODER_DEPENDENCY_CHANGED"):
        F.require_decoder_dependencies(pins)


def inputs():
    days = ["2021-01-01", "2021-01-11", "2021-01-21", "2021-03-22"]
    base = pd.DataFrame(
        {
            "race_id": f"202105010{r}01",
            "horse_id": f"201900000{h}",
            "horse_number": h,
            "race_date": day,
            "days_since_last": [np.nan, 10.0, 10.0, 60.0][r - 1],
            "won": float(h == 1),
            "finish_order": h,
            "result_status": "finished",
            "odds": 3.0,
            **{c: float(r * 10 + h) for c in F.D_SOURCES},
        }
        for r, day in enumerate(days, 1)
        for h in (1, 2)
    )
    facilities = base[list(F.KEYS)].copy()
    facilities[F.F_CAT[0]] = [
        " Alpha　Farm ",
        None,
        "Ａｌｐｈａ Farm",
        "X",
        "Beta Farm",
        "X",
        "Beta Farm",
        "Y",
    ]
    return base, facilities


def test_native_raw_name_change_is_distinct_from_missing_and_normalized():
    base, facilities = inputs()
    got, audit = F.build_additions(base, facilities)
    assert got[F.F_CAT[0]].iloc[0] == "Alpha Farm"
    assert pd.isna(got[F.F_CAT[0]].iloc[1])
    np.testing.assert_allclose(
        got[F.F_NUM[0]].to_numpy()[2:],
        [0.0, np.nan, 1.0, 0.0, 0.0, 1.0],
        equal_nan=True,
    )
    assert pd.isna(got[F.F_NUM[1]].iloc[3])
    assert got[F.F_NUM[1]].iloc[-1] == 1.0
    assert audit["facility_changed_rows"] == 2


def test_deltas_use_immediately_preceding_start_and_never_backfill_missing():
    base, facilities = inputs()
    source, derived = F.D_SOURCES[0], F.D_NUM[0]
    base.loc[2, source] = np.nan
    got, _ = F.build_additions(base, facilities)
    assert got[derived].iloc[:2].isna().all()
    assert pd.isna(got[derived].iloc[2])  # current missing
    assert pd.isna(got[derived].iloc[4])  # actual predecessor missing; do not use row0
    assert got[derived].iloc[6] == 10.0


def test_previous_facility_missing_does_not_search_an_older_known_name():
    base, facilities = inputs()
    facilities.loc[2, F.F_CAT[0]] = None
    got, _ = F.build_additions(base, facilities)
    assert pd.isna(got[F.F_NUM[0]].iloc[2])
    assert pd.isna(got[F.F_NUM[0]].iloc[4])


@pytest.mark.parametrize("gap", [0.0, 9.0, np.nan, -10.0, 366.0])
def test_gap_must_match_actual_previous_start_exactly(gap):
    base, facilities = inputs()
    base.loc[2, "days_since_last"] = gap
    got, _ = F.build_additions(base, facilities)
    assert got.loc[2, list(F.F_NUM + F.D_NUM)].isna().all()


def test_actual_366_day_gap_does_not_pass_even_when_reported_gap_matches():
    base, facilities = inputs()
    base = base.iloc[[0, 2]].copy().reset_index(drop=True)
    base.loc[1, "race_date"] = "2022-01-02"
    base.loc[1, "days_since_last"] = 366
    facilities = base[list(F.KEYS)].copy()
    facilities[F.F_CAT[0]] = ["A", "B"]
    got, _ = F.build_additions(base, facilities)
    assert got.loc[1, list(F.F_NUM + F.D_NUM)].isna().all()


def test_shuffled_source_and_target_keep_original_order():
    base, facilities = inputs()
    original, _ = F.build_additions(base, facilities)
    order = [4, 1, 7, 0, 2, 3, 6, 5]
    got, _ = F.build_additions(
        base.iloc[order].reset_index(drop=True), facilities.iloc[::-1]
    )
    pd.testing.assert_frame_equal(got, original.iloc[order].reset_index(drop=True))


def test_labels_results_prices_and_future_values_cannot_change_past_features():
    base, facilities = inputs()
    original, _ = F.build_additions(base, facilities)
    base["won"], base["finish_order"], base["result_status"], base["odds"] = (
        0,
        99,
        "cancelled",
        100.0,
    )
    base.loc[6:, list(F.D_SOURCES)] = 999
    facilities.loc[6:, F.F_CAT[0]] = "Different Future"
    got, _ = F.build_additions(base, facilities)
    pd.testing.assert_frame_equal(got.iloc[:6], original.iloc[:6])


def test_missing_binding_duplicate_keys_and_same_day_are_refused():
    base, facilities = inputs()
    with pytest.raises(ValueError, match="BINDING_MISSING"):
        F.build_additions(base, facilities.iloc[1:])
    with pytest.raises(ValueError, match="FACILITY_KEYS_AMBIGUOUS"):
        F.build_additions(base, pd.concat([facilities, facilities.iloc[:1]]))
    base.loc[2, "race_date"] = base.loc[0, "race_date"]
    with pytest.raises(ValueError, match="AMBIGUOUS_HORSE_DATE"):
        F.build_additions(base, facilities)


def test_raw_change_comparison_precedes_rare_mapping_and_unseen_target_is_missing():
    base, facilities = inputs()
    got, _ = F.build_additions(base, facilities)
    maps, observed = category_maps(got.iloc[:6], list(F.F_CAT))
    assert observed[F.F_CAT[0]]["Alpha Farm"] == "__RARE__"
    assert observed[F.F_CAT[0]]["Beta Farm"] == "__RARE__"
    assert got.loc[4, F.F_NUM[0]] == 1.0
    manifest = {
        "numeric": list(F.F_NUM),
        "categorical": list(F.F_CAT),
        "cat_maps": maps,
        "observed_categories": observed,
    }
    matrix = design_matrix(got, manifest)
    assert np.isnan(matrix[-1, -1])  # unseen facility Y is not silently __RARE__


@pytest.mark.parametrize("all_missing", [False, True])
def test_new_facility_string_dtype_survives_plain_pandas_parquet(tmp_path, all_missing):
    base, facilities = inputs()
    if all_missing:
        facilities[F.F_CAT[0]] = np.nan
    extra, _ = F.build_additions(base, facilities)
    combined = base.copy()
    for name in extra:
        combined[name] = extra[name].copy()
    store = ArtifactStore(tmp_path / "roundtrip")
    path = store.write_parquet("data.parquet", combined)
    restored = pd.read_parquet(path)
    assert restored.equals(combined)
    assert str(restored[F.F_CAT[0]].dtype) == "str"


def encode_kyi(name=" Ａｌｐｈａ　 Farm "):
    layout = research_layout("KYI")
    row = bytearray(b" " * (layout.record_length - 2))
    for field in layout.fields:
        value = {
            "race_key": "05211101",
            "horse_number": "01",
            "blood_reg_no": "19000001",
            "facility_name": name,
        }.get(field.name)
        if value is not None:
            raw = value.encode("cp932")
            row[field.slice] = raw.ljust(field.length)
    return bytes(row) + b"\r\n"


def test_kyi_original_decoding_binds_blood_id_without_legacy_mapping(tmp_path):
    store = ArtifactStore(tmp_path / "original")
    raw = encode_kyi()
    store.put_blob(raw)
    member = make_member_receipt(
        None, "KYI210101.txt", raw, kind="KYI", data_date="2021-01-01"
    )
    got, proof = F.decode_kyi_facilities([member], store)
    assert got.loc[0, "horse_id"] == "2019000001"
    assert got.loc[0, F.F_CAT[0]] == "Alpha Farm"
    assert got.loc[0, "member_sha256"] == member["member_sha256"]
    assert proof[0]["rows"] == 1
    assert "transport_code" not in got and "facility_rank" not in got
    changed = copy.deepcopy(member)
    changed["member_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="MEMBER_RECEIPT_CHANGED"):
        F.decode_kyi_facilities([changed], store)


def test_bad_kyi_framing_is_not_padded_or_promoted(tmp_path):
    store = ArtifactStore(tmp_path / "original")
    raw = encode_kyi()[:-4] + b"\r\n"
    store.put_blob(raw)
    member = make_member_receipt(
        None, "KYI210101.txt", raw, kind="KYI", data_date="2021-01-01"
    )
    with pytest.raises(ValueError):
        F.decode_kyi_facilities([member], store)
