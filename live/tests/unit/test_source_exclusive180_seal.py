"""Typed seals detect real changes while ignoring representation noise."""

import datetime as dt
import numpy as np
import pandas as pd
import pytest
from horseracing_live.source_exclusive180_seal import fast_frame_sha


def frame():
    return pd.DataFrame(
        {
            "race_id": ["r2", "r1", "r1"],
            "horse_number": [1, 2, 1],
            "horse_id": ["h3", "h2", "h1"],
            "race_date": pd.to_datetime(["2026-11-08", "2026-11-01", "2026-11-01"]),
            "value": [1.5, np.nan, 3.0],
            "code": ["未知", None, "0"],
            "observed": [dt.datetime(2026, 11, 1, tzinfo=dt.UTC), None, None],
        }
    )


def test_key_column_order_index_metadata_do_not_change_content_seal():
    a = frame()
    before = a.copy(deep=True)
    b = a.iloc[::-1][list(reversed(a.columns))].copy()
    b.index = [101, 51, 74]
    b.attrs = {"untrusted": "metadata excluded"}
    assert fast_frame_sha(a) == fast_frame_sha(b)
    pd.testing.assert_frame_equal(a, before)


def test_date_string_timestamp_and_local_date_are_equivalent():
    a = frame()
    b = a.copy()
    b["race_date"] = a.race_date.dt.strftime("%Y-%m-%d")
    assert fast_frame_sha(a) == fast_frame_sha(b)
    b["race_date"] = pd.to_datetime(b.race_date).dt.tz_localize("Asia/Tokyo")
    assert fast_frame_sha(a) == fast_frame_sha(b)


def test_null_payloads_and_unknown_codes_are_distinct_from_values():
    a = frame()
    b = a.copy()
    b["value"] = b.value.astype(object)
    b.loc[1, "value"] = None
    assert fast_frame_sha(a) == fast_frame_sha(b)
    c = a.copy()
    c.loc[1, "value"] = 0.0
    assert fast_frame_sha(a) != fast_frame_sha(c)
    c = a.copy()
    c.loc[1, "code"] = "unknown"
    assert fast_frame_sha(a) != fast_frame_sha(c)
    c.loc[1, "code"] = ""
    assert fast_frame_sha(a) != fast_frame_sha(c)


def test_category_dictionary_order_and_string_storage_are_ignored():
    a = frame()
    b = a.copy()
    b["code"] = pd.Categorical(b.code, categories=["0", "未知", "unused"])
    assert fast_frame_sha(a) == fast_frame_sha(b)
    b["code"] = b.code.astype("string[pyarrow]")
    assert fast_frame_sha(a) == fast_frame_sha(b)


@pytest.mark.parametrize("mutation", ["value", "key", "column", "dtype"])
def test_real_value_schema_and_type_mutations_change_seal(mutation):
    a = frame()
    b = a.copy()
    if mutation == "value":
        b.loc[0, "value"] += 0.25
    elif mutation == "key":
        b.loc[0, "horse_id"] = "changed"
    elif mutation == "column":
        b = b.rename(columns={"value": "different"})
    else:
        b["horse_number"] = b.horse_number.astype("int32")
    assert fast_frame_sha(a) != fast_frame_sha(b)


def test_empty_and_nonkey_row_order_are_well_defined():
    assert fast_frame_sha(pd.DataFrame()) == fast_frame_sha(pd.DataFrame())
    a = pd.DataFrame({"value": [1, 2]})
    assert fast_frame_sha(a) != fast_frame_sha(a.iloc[::-1])


@pytest.mark.parametrize("values", [[{"nested": 1}], [[1, 2]]])
def test_nested_cells_fail_closed(values):
    with pytest.raises(ValueError, match="FAST_FRAME_UNSUPPORTED_TYPE"):
        fast_frame_sha(pd.DataFrame({"cell": values}))


def test_aware_observation_instants_normalize_to_utc():
    a = frame()
    b = a.copy()
    b["observed"] = pd.to_datetime(b.observed).dt.tz_convert("Asia/Tokyo")
    assert fast_frame_sha(a) == fast_frame_sha(b)


def test_arrow_chunk_and_slice_layout_do_not_change_content_seal():
    import pyarrow as pa

    a = pd.DataFrame({"v": pd.Series([None, "x", "y", None], dtype="string[pyarrow]")})
    chunks = pa.chunked_array([pa.array([None, "x"]), pa.array(["y", None])])
    b = pd.DataFrame({"v": pd.arrays.ArrowExtensionArray(chunks)})
    assert fast_frame_sha(a) == fast_frame_sha(b)
    c = pd.DataFrame(
        {
            "v": pd.arrays.ArrowExtensionArray(
                pa.array(["ignore", None, "x", "y", None, "ignore"]).slice(1, 4)
            )
        }
    )
    assert fast_frame_sha(a) == fast_frame_sha(c)


def test_invalid_race_date_does_not_disclose_member_value():
    with pytest.raises(ValueError, match="^FAST_FRAME_RACE_DATE_INVALID$"):
        fast_frame_sha(pd.DataFrame({"race_date": ["private-unparsed-value"]}))


def test_arrow_valid_nan_and_masked_null_are_the_same_missing_value():
    import pyarrow as pa

    a = pd.DataFrame({"v": [1.5, np.nan, 3.0]})
    b = pd.DataFrame(
        {"v": pd.arrays.ArrowExtensionArray(pa.array([1.5, float("nan"), 3.0], from_pandas=False))}
    )
    c = pd.DataFrame({"v": pd.arrays.ArrowExtensionArray(pa.array([1.5, None, 3.0]))})
    assert fast_frame_sha(a) == fast_frame_sha(b) == fast_frame_sha(c)
