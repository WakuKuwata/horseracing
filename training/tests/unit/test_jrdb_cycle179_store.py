import json

import numpy as np
import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179 import store as store_module
from horseracing_training.jrdb_feature_cycle179.records import ContractError, canonical_frame_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore


def test_create_once_hash_and_containment(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts", owner_root=tmp_path)
    path = store.write_json("manifest.json", {"b": 2, "a": 1})
    assert store.write_json("manifest.json", {"a": 1, "b": 2}) == path
    with pytest.raises(ContractError):
        store.write_json("manifest.json", {"a": 9})
    with pytest.raises(ContractError):
        store.write_bytes("../outside", b"bad")
    assert path.stat().st_mode & 0o777 == 0o600
    assert store.root.stat().st_mode & 0o777 == 0o700
    assert store.read_json("manifest.json") == {"a": 1, "b": 2}


def test_blob_and_parquet_and_symlink_refusal(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts", owner_root=tmp_path)
    sha = store.put_blob(b"original")
    assert store.get_blob(sha) == b"original"
    df = pd.DataFrame({"a": [1, 2], "b": [None, 1.0]})
    store.write_parquet("data.parquet", df)
    pd.testing.assert_frame_equal(store.read_parquet("data.parquet"), df)
    store.write_parquet("data.parquet", df)
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.root / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ContractError):
        store.write_bytes("escape/value", b"private")
    blob = store.root / "blobs/sha256" / sha
    blob.write_bytes(b"corrupted")
    with pytest.raises(ContractError):
        store.get_blob(sha)


def test_parallel_create_never_overwrites(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    store = ArtifactStore(tmp_path / "artifacts", owner_root=tmp_path)
    with ThreadPoolExecutor(4) as ex:
        paths = list(ex.map(lambda _: store.write_bytes("same", b"same"), range(8)))
    assert len(set(paths)) == 1
    assert not list(store.root.glob("*.tmp"))


def test_lossless_nested_columns_preserve_absent_keys_null_and_container_types(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    frame = pd.DataFrame(
        {
            "kind": ["KYI", "CHA", "CYB"],
            "values": [{"blinker": "1"}, {"course": None}, {}],
            "details": [[1, None], (2, 3), np.array([[1, 2], [3, 4]], dtype=np.int16)],
            "nested": [{"data": [1, np.nan]}, {"different": {"key": None}}, {"data": []}],
        }
    )
    frame.attrs = {"source": "synthetic", "user": {"preserved": True}}
    before = canonical_frame_sha(frame)
    path = store.write_parquet("nested.parquet", frame)
    restored = store.read_parquet("nested.parquet")
    assert restored["values"].tolist() == frame["values"].tolist()
    assert "course" not in restored.loc[0, "values"]
    assert "course" in restored.loc[1, "values"] and restored.loc[1, "values"]["course"] is None
    assert isinstance(restored.loc[0, "details"], list)
    assert isinstance(restored.loc[1, "details"], tuple)
    np.testing.assert_array_equal(restored.loc[2, "details"], frame.loc[2, "details"])
    assert restored.loc[2, "details"].dtype == np.dtype("int16")
    assert restored.attrs == frame.attrs
    assert canonical_frame_sha(restored) == before
    assert canonical_frame_sha(store_module.read_parquet_bytes(path.read_bytes())) == before
    assert store.write_parquet("nested.parquet", frame) == path
    assert store_module.PARQUET_CODEC_ATTR not in frame.attrs


def test_complex_column_encodes_scalar_strings_without_interpreting_them(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    value = np.empty(2, dtype=object)
    value[0], value[1] = [1, 2], [3, 4]
    frame = pd.DataFrame({"mixed": [value, '["tuple",[1,2]]', None, pd.NA]})
    store.write_parquet("mixed.parquet", frame)
    result = store.read_parquet("mixed.parquet")
    assert result.loc[0, "mixed"].shape == (2,)
    assert result.loc[0, "mixed"].dtype == np.dtype(object)
    assert result.loc[0, "mixed"].tolist() == [[1, 2], [3, 4]]
    assert result.loc[1, "mixed"] == '["tuple",[1,2]]'
    assert result.loc[2, "mixed"] is None
    assert result.loc[3, "mixed"] is pd.NA


def test_lossless_codec_refuses_reserved_metadata_and_corruption(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    frame = pd.DataFrame({"v": [{"x": 1}]})
    reserved = frame.copy()
    reserved.attrs[store_module.PARQUET_CODEC_ATTR] = {"version": "fake"}
    with pytest.raises(ContractError):
        store.write_parquet("reserved.parquet", reserved)
    path = store.write_parquet("data.parquet", frame)
    encoded = pd.read_parquet(path)
    encoded.attrs[store_module.PARQUET_CODEC_ATTR]["version"] = "unknown"
    import io

    buffer = io.BytesIO()
    encoded.to_parquet(buffer, index=False)
    with pytest.raises(ContractError):
        store_module.read_parquet_bytes(buffer.getvalue())


def test_create_once_rejects_different_structure_even_if_json_values_match(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    store.write_parquet("tuple.parquet", pd.DataFrame({"v": [(1, 2)]}))
    with pytest.raises(ContractError):
        store.write_parquet("tuple.parquet", pd.DataFrame({"v": [[1, 2]]}))


def test_codec_metadata_null_is_corruption_not_plain_legacy():
    import io

    frame = pd.DataFrame({"v": ['["none"]']})
    frame.attrs[store_module.PARQUET_CODEC_ATTR] = None
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    with pytest.raises(ContractError):
        store_module.read_parquet_bytes(buffer.getvalue())


def test_codec_refuses_numpy_object_pointer_bytes():
    import io

    payload = ["ndarray", {"dtype": "|O", "shape": [1], "data": "AAAAAAAAAAA="}]
    frame = pd.DataFrame({"v": [json.dumps(payload)]})
    frame.attrs[store_module.PARQUET_CODEC_ATTR] = {
        "version": store_module.PARQUET_CODEC_VERSION,
        "columns": ["v"],
    }
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    with pytest.raises(ContractError):
        store_module.read_parquet_bytes(buffer.getvalue())
