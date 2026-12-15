"""Closed vocabulary and actual live official→feature boundary; no model or fit."""

import copy
import importlib.util

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_update195 import canonical as C, dataset as D


@pytest.mark.parametrize("raw,expected", list(C.GOING_MAP.items()) + [(None, None)])
def test_closed_six_labels_and_json_missing(raw, expected):
    assert C.normalize_going(raw) == expected
    assert C.normalize_going(C.normalize_going(raw)) == expected
    assert C.going_evidence(raw) == {
        "raw_value": raw,
        "canonical_value": expected,
        "transform_version": C.VERSION,
    }


@pytest.mark.parametrize(
    "raw", ["", "稍 重", "稍重 ", "不良馬場", "soft", "未知", 0, 20, [], np.nan]
)
def test_unknown_nonmissing_tokens_fail_closed(raw):
    with pytest.raises(C.CanonicalInputNotReady, match="UNKNOWN_GOING"):
        C.normalize_going(raw)


@pytest.mark.parametrize("dtype", [object, "string"])
def test_projection_only_changes_alias_cells_preserves_null_zero_order_and_types(dtype):
    original = pd.DataFrame(
        {
            "going": pd.Series(["稍重", "不良", None, "良"], dtype=dtype),
            "x": pd.Series([0, None, 2, 3], dtype="Int64"),
            "label": [True, False, False, True],
            "raw": ["稍重", "不良", None, "良"],
        },
        index=[8, 3, 4, 1],
    )
    # Construct by position, independently of the unusual row labels.
    original["going"] = pd.array(["稍重", "不良", None, "良"], dtype=dtype)
    before = original.copy(deep=True)
    fixed, changes = C.project_frame(original)
    pd.testing.assert_frame_equal(original, before, check_exact=True)
    pd.testing.assert_frame_equal(
        fixed.drop(columns="going"), before.drop(columns="going"), check_exact=True
    )
    assert fixed.dtypes.equals(original.dtypes) and fixed.index.equals(original.index)
    assert fixed.going.iloc[:2].tolist() == ["稍", "不"]
    assert pd.isna(fixed.going.iloc[2])
    assert changes.row_position.tolist() == [0, 1]
    twice, second_changes = C.project_frame(fixed)
    pd.testing.assert_frame_equal(twice, fixed, check_exact=True)
    assert second_changes.empty


def test_categorical_unrepresentable_alias_is_rejected_not_cast_to_nan():
    original = pd.DataFrame({"going": pd.Categorical(["稍重", "良"])})
    with pytest.raises(C.CanonicalInputNotReady, match="NOT_REPRESENTABLE"):
        C.project_frame(original)


def toy():
    frame = pd.DataFrame(
        {
            "race_id": ["202603030406"] * 2 + ["202603030407"],
            "horse_id": ["2023100001", "2023100002", "2023100003"],
            "horse_number": [1, 2, 1],
            "race_date": pd.to_datetime(["2026-11-15"] * 3),
            "going": ["稍重", "稍重", "良"],
            "odds": [1.0, 2.0, 3.0],
            "finish_order": [1.0, 2.0, 1.0],
        }
    )
    proof = {
        "affected": [
            {
                "race_id": "202603030406",
                "actual_horses": 2,
                "JRA_raw_going": "稍重",
                "JRDB_native_going": "稍",
            }
        ]
    }
    return frame, proof


def test_source_verified_entire_race_and_other_columns_are_exact():
    frame, proof = toy()
    fixed, changes = D.project(frame, proof)
    assert fixed.going.tolist() == ["稍", "稍", "良"] and len(changes) == 2
    pd.testing.assert_frame_equal(
        fixed.drop(columns="going"), frame.drop(columns="going"), check_exact=True
    )
    frame.loc[1, "going"] = "稍"
    with pytest.raises(ValueError, match="ENTIRE_SOURCE_VERIFIED"):
        D.project(frame, proof)


@pytest.mark.parametrize("dtype", ["string", "datetime64[ns]"])
def test_latest_date_guard_accepts_actual_parent_string_dtype_without_changing_it(dtype):
    frame, proof = toy()
    frame["race_date"] = frame.race_date.astype(dtype)
    _, changes = D.project(frame, proof)
    original = changes.copy(deep=True)
    D.require_latest_change_scope(changes)
    pd.testing.assert_frame_equal(changes, original, check_exact=True)
    changes.loc[0, "race_date"] = "2026-11-14"
    with pytest.raises(ValueError, match="NONLATEST_INPUT_CHANGED"):
        D.require_latest_change_scope(changes)


@pytest.mark.parametrize(
    "field,value",
    [("actual_horses", 3), ("JRA_raw_going", "不良"), ("JRDB_native_going", "不")],
)
def test_source_mismatch_is_never_repaired_by_labels(field, value):
    frame, proof = toy()
    proof["affected"][0][field] = value
    with pytest.raises(ValueError, match="SOURCE_VALUE_OR_FIELD"):
        D.project(frame, proof)


@pytest.fixture
def live_data():
    # Reuse the established, independently maintained actual source180 fixture.
    path = D.ROOT / "live/tests/unit/test_source_exclusive180.py"
    spec = importlib.util.spec_from_file_location("source180_fixture195", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = module.data.__wrapped__()
    return module, data


@pytest.mark.parametrize("raw,expected", list(C.GOING_MAP.items()))
def test_actual_live_projection_preserves_receipts_and_exposes_canonical_trace(
    live_data, raw, expected
):
    module, data = live_data
    for row in data[2][0]["rows"]:
        row["values"]["going"] = raw
    before = copy.deepcopy(data[2])
    result = module.project(data)
    assert data[2] == before
    assert result.current_rows.going.eq(expected).all()
    proof = result.field_evidence.query("column == 'going'")
    assert proof.raw_value.eq(raw).all() and proof.canonical_value.eq(expected).all()
    assert proof.transform_version.eq(C.VERSION).all()
    assert module.L.validate_native_live_projection(result) is result
    assert result.audit["official_receipt_shas"] == [
        module.L.identity_sha(r) for r in before
    ]


def test_actual_production_feature_path_receives_canonical_going_and_keeps_source_trace(
    live_data,
):
    from horseracing_training.source_exclusive180 import production as P
    from horseracing_training.source_exclusive180.dataset import native_frame_sha

    module, data = live_data
    history = data[0]
    for col, value in {
        "distance": 1600,
        "track_type": "芝",
        "venue_code": "05",
        "race_number": 1,
        "frame": 1,
        "race_class": "1勝",
    }.items():
        history.raw_rows[col] = value
    history.audit["raw_rows_sha"] = native_frame_sha(history.raw_rows)
    for row in data[2][0]["rows"]:
        row["values"]["going"] = "稍重"
    projection = module.project(data)
    before = copy.deepcopy(projection.audit)
    features = P.build_native_live_features(projection)
    assert features.going.eq("稍").all()
    assert features.popularity.tolist() == [1.0, 2.0]
    assert projection.audit == before
    assert (
        projection.field_evidence.query("column == 'going'").raw_value.eq("稍重").all()
    )
    module.L.validate_native_live_projection(projection)


def test_equal_time_synonymous_receipts_agree_after_canonicalization(live_data):
    module, data = live_data
    original = data[2][0]
    for row in original["rows"]:
        row["values"]["going"] = "稍重"
    alias = copy.deepcopy(original)
    for row in alias["rows"]:
        row["values"]["going"] = "稍"
    alias["body_sha256"] = "f" * 64
    data[2].append(alias)
    projection = module.project(data)
    assert projection.current_rows.going.eq("稍").all()
    assert projection.field_evidence.query("column == 'going'").raw_value.eq("稍").all()
    alias["rows"][0]["values"]["going"] = "重"
    with pytest.raises(module.L.ProjectionNotReady, match="CONFLICTING_SAME_TIME"):
        module.project(data)


def test_unknown_official_token_rejects_in_actual_projection(live_data):
    module, data = live_data
    data[2][0]["rows"][0]["values"]["going"] = "未確認"
    with pytest.raises(
        module.L.ProjectionNotReady, match="OFFICIAL_HEADER_VALUE_INVALID"
    ):
        module.project(data)
