"""Content-addressed, create-once artifacts under an explicit owner root."""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .records import (
    ContractError,
    aware_utc,
    canonical_frame_sha,
    canonical_json,
    identity_sha,
    require_sha,
    sha256_bytes,
)

PARQUET_CODEC_ATTR = "_jrdb179_lossless_columns"
PARQUET_CODEC_VERSION = "tagged-json-v1"


def _strict_json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate JSON object key")
            result[key] = value
        return result

    try:
        return json.loads(
            data,
            object_pairs_hook=unique,
            parse_constant=lambda _: (_ for _ in ()).throw(ContractError("non-finite JSON")),
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("invalid artifact JSON") from exc


def _encode_cell(value):
    """Tag every cell in a complex column, including scalar lookalike strings."""
    import pandas as pd

    if value is pd.NA:
        return ["pd_na"]
    if value is pd.NaT:
        return ["nat"]
    if value is None:
        return ["none"]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ContractError("lossless dictionary keys must be strings")
        return ["dict", [[key, _encode_cell(value[key])] for key in sorted(value)]]
    if isinstance(value, (tuple, list)):
        return ["tuple" if isinstance(value, tuple) else "list", [_encode_cell(v) for v in value]]
    if isinstance(value, np.ndarray):
        if value.dtype.fields is not None:
            raise ContractError("structured numpy records are not supported")
        metadata = {"dtype": value.dtype.str, "shape": list(value.shape)}
        if value.dtype.hasobject:
            return ["ndarray_object", {**metadata, "items": [_encode_cell(x) for x in value.flat]}]
        return [
            "ndarray",
            {**metadata, "data": base64.b64encode(value.tobytes(order="C")).decode("ascii")},
        ]
    if isinstance(value, np.generic):
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise ContractError("unsupported numpy scalar type")
        return [
            "numpy_scalar",
            {"dtype": value.dtype.str, "data": base64.b64encode(value.tobytes()).decode("ascii")},
        ]
    if isinstance(value, dt.datetime):
        aware_utc(value)  # Never make a naive event timestamp acceptable.
        return ["timestamp" if isinstance(value, pd.Timestamp) else "datetime", value.isoformat()]
    if isinstance(value, dt.date):
        return ["date", value.isoformat()]
    if isinstance(value, float):
        if math.isnan(value):
            return ["nan"]
        if not math.isfinite(value):
            raise ContractError("non-finite value in complex parquet cell")
    if isinstance(value, (str, bool, int, float)):
        return ["value", value]
    raise ContractError("unsupported value in complex parquet cell")


def _decode_cell(node):
    import pandas as pd

    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        raise ContractError("invalid lossless parquet tag")
    tag = node[0]
    nulls = {"none": None, "nan": float("nan"), "pd_na": pd.NA, "nat": pd.NaT}
    if tag in nulls and len(node) == 1:
        return nulls[tag]
    if len(node) != 2:
        raise ContractError("invalid lossless parquet payload")
    value = node[1]
    if tag == "value":
        if (
            not isinstance(value, (str, bool, int, float))
            or isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ContractError("invalid lossless scalar")
        return value
    if tag in {"list", "tuple"}:
        if not isinstance(value, list):
            raise ContractError("invalid lossless sequence")
        result = [_decode_cell(v) for v in value]
        return tuple(result) if tag == "tuple" else result
    if tag == "dict":
        if not isinstance(value, list):
            raise ContractError("invalid lossless dictionary")
        result = {}
        for pair in value:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or pair[0] in result
            ):
                raise ContractError("invalid/duplicate lossless dictionary key")
            result[pair[0]] = _decode_cell(pair[1])
        return result
    if tag in {"datetime", "timestamp"}:
        aware_utc(value)
        return pd.Timestamp(value) if tag == "timestamp" else dt.datetime.fromisoformat(value)
    if tag == "date":
        return dt.date.fromisoformat(value)
    if tag in {"ndarray", "ndarray_object", "numpy_scalar"}:
        if not isinstance(value, dict):
            raise ContractError("invalid lossless numpy payload")
        dtype = np.dtype(value["dtype"])
        if dtype.fields is not None:
            raise ContractError("structured numpy records refused")
        if tag == "numpy_scalar":
            if dtype.hasobject or dtype.itemsize == 0:
                raise ContractError("unsafe numpy scalar dtype")
            raw = base64.b64decode(value["data"], validate=True)
            if len(raw) != dtype.itemsize:
                raise ContractError("numpy scalar byte length mismatch")
            return np.frombuffer(raw, dtype=dtype)[0]
        shape = value["shape"]
        if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            raise ContractError("invalid numpy shape")
        size = math.prod(shape)
        if tag == "ndarray_object":
            if (
                dtype != np.dtype(object)
                or not isinstance(value.get("items"), list)
                or len(value["items"]) != size
            ):
                raise ContractError("numpy object shape/payload mismatch")
            result = np.empty(shape, dtype=object)
            for i, item in enumerate(value["items"]):
                result.flat[i] = _decode_cell(item)
            return result
        if dtype.hasobject:
            raise ContractError("numpy object pointers cannot be decoded from bytes")
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != size * dtype.itemsize:
            raise ContractError("numpy shape/byte length mismatch")
        return (
            np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
            if dtype.itemsize
            else np.empty(shape, dtype=dtype)
        )
    raise ContractError("unknown lossless parquet tag")


def _encode_frame(frame):
    if PARQUET_CODEC_ATTR in frame.attrs:
        raise ContractError("reserved parquet codec metadata in input")
    encoded = frame.copy()
    columns = [
        col
        for col in frame
        if any(isinstance(v, (dict, list, tuple, np.ndarray)) for v in frame[col])
    ]
    for col in columns:
        encoded[col] = [canonical_json(_encode_cell(value)).decode("utf-8") for value in frame[col]]
    metadata = {"version": PARQUET_CODEC_VERSION, "columns": columns}
    if columns:
        encoded.attrs = {**frame.attrs, PARQUET_CODEC_ATTR: metadata}
    return encoded, metadata


def _frame_storage_identity(frame):
    encoded, metadata = _encode_frame(frame)
    return identity_sha({"frame": canonical_frame_sha(encoded), "codec": metadata})


def read_parquet_bytes(data):
    """Read legacy plain or lossless 179 parquet without changing input paths."""
    import pandas as pd

    frame = pd.read_parquet(io.BytesIO(data))
    has_codec = PARQUET_CODEC_ATTR in frame.attrs
    metadata = frame.attrs.pop(PARQUET_CODEC_ATTR, None)
    if not has_codec:
        return frame
    if (
        not isinstance(metadata, dict)
        or set(metadata) != {"version", "columns"}
        or metadata.get("version") != PARQUET_CODEC_VERSION
        or not isinstance(metadata.get("columns"), list)
        or any(not isinstance(c, str) for c in metadata["columns"])
        or len(set(metadata["columns"])) != len(metadata["columns"])
        or set(metadata["columns"]) - set(frame.columns)
    ):
        raise ContractError("invalid lossless parquet metadata")
    attrs = dict(frame.attrs)
    try:
        for col in metadata["columns"]:
            if not frame[col].map(lambda x: isinstance(x, str)).all():
                raise ContractError("non-string lossless parquet cell")
            frame[col] = pd.Series(
                [_decode_cell(_strict_json(v)) for v in frame[col]], index=frame.index, dtype=object
            )
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ContractError("invalid lossless parquet cell") from exc
    frame.attrs = attrs
    return frame


def canonical_owner_root(start: Path | str | None = None) -> Path:
    cwd = Path(start or Path(__file__).resolve().parents[4]).resolve()
    try:
        common = subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ContractError("canonical owner checkout unavailable") from exc
    common_path = Path(common).resolve()
    if common_path.name != ".git":
        raise ContractError("non-standard owner requires explicit artifact root")
    return common_path.parent


class ArtifactStore:
    def __init__(self, root: Path | str, *, owner_root: Path | str | None = None):
        original = Path(root).expanduser()
        if not original.is_absolute() or original.is_symlink():
            raise ContractError("absolute, non-symlink artifact root required")
        self.root = original.resolve()
        if owner_root is not None and not self.root.is_relative_to(Path(owner_root).resolve()):
            raise ContractError("artifact root escapes owner")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)

    def path(self, relative: Path | str) -> Path:
        candidate = Path(relative)
        candidate = candidate if candidate.is_absolute() else self.root / candidate
        if not candidate.resolve().is_relative_to(self.root):
            raise ContractError("artifact path escapes root")
        for part in [candidate, *candidate.parents]:
            if part == self.root:
                break
            if part.is_symlink():
                raise ContractError("artifact symlink refused")
        return candidate

    def write_bytes(self, relative: Path | str, data: bytes) -> Path:
        path = self.path(relative)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp_name = tempfile.mkstemp(prefix=".create-", suffix=".tmp", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ContractError("create-once artifact content differs") from None
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    def write_json(self, relative, value) -> Path:
        return self.write_bytes(relative, canonical_json(value) + b"\n")

    def read_bytes(self, relative, *, expected_sha: str | None = None) -> bytes:
        data = self.path(relative).read_bytes()
        if expected_sha is not None and sha256_bytes(data) != require_sha(expected_sha):
            raise ContractError("artifact sha256 mismatch")
        return data

    def read_json(self, relative, *, expected_sha: str | None = None):
        return _strict_json(self.read_bytes(relative, expected_sha=expected_sha))

    def put_blob(self, data: bytes) -> str:
        sha = sha256_bytes(data)
        self.write_bytes(Path("blobs/sha256") / sha, data)
        return sha

    def get_blob(self, sha: str) -> bytes:
        return self.read_bytes(Path("blobs/sha256") / require_sha(sha), expected_sha=sha)

    def write_parquet(self, relative, frame) -> Path:
        path = self.path(relative)
        if path.exists():
            if _frame_storage_identity(self.read_parquet(relative)) != _frame_storage_identity(
                frame
            ):
                raise ContractError("create-once parquet content differs")
            return path
        buffer = io.BytesIO()
        encoded, _ = _encode_frame(frame)
        encoded.to_parquet(buffer, index=False)
        return self.write_bytes(relative, buffer.getvalue())

    def read_parquet(self, relative, *, expected_sha: str | None = None):
        return read_parquet_bytes(self.read_bytes(relative, expected_sha=expected_sha))
