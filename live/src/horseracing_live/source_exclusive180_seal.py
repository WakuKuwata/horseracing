"""Typed content seals for live 180 frames; historical JSON seals remain immutable.

IPC has a distinct codec and runtime pin. Column order, canonical-key row order,
index, chunking and pandas metadata do not affect this seal. Numeric dtypes do:
this is a typed seal, not an alias for the historical JSON digest. NaN/None are
null; literal unknown strings remain values. Dates in race_date normalize to the
same local calendar date used by the historical seal.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import platform

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

FAST_FRAME_CODEC = "native180-arrow-ipc-v1"
_BATCH_ROWS = 65536


def fast_seal_runtime():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
    }


class _DigestSink(io.RawIOBase):
    def __init__(self, digest):
        super().__init__()
        self.digest, self.position = digest, 0

    def writable(self):
        return True

    def tell(self):
        return self.position

    def write(self, data):
        self.digest.update(data)
        self.position += len(data)
        return len(data)


def _canonical_array(array):
    """Erase invisible null payloads and validity padding before IPC serialization."""
    if pa.types.is_dictionary(array.type):
        array = array.dictionary_decode()
    if pa.types.is_string(array.type):
        array = array.cast(pa.large_string())
    if pa.types.is_binary(array.type):
        array = array.cast(pa.large_binary())
    if pa.types.is_floating(array.type):
        # Arrow-backed pandas columns can retain a valid NaN, unlike numpy's
        # from_pandas conversion; both must mean the same missing value.
        array = pc.if_else(pc.is_nan(array), pa.scalar(None, type=array.type), array)
    if pa.types.is_timestamp(array.type):
        # Observation instants use UTC; race_date was normalized separately.
        array = array.cast(pa.timestamp("ns", tz="UTC" if array.type.tz else None))
    kind = array.type
    if pa.types.is_null(kind):
        return array
    if pa.types.is_boolean(kind):
        default = False
    elif pa.types.is_integer(kind) or pa.types.is_floating(kind):
        default = 0
    elif pa.types.is_large_string(kind):
        default = ""
    elif pa.types.is_large_binary(kind):
        default = b""
    elif pa.types.is_date(kind):
        default = dt.date(1970, 1, 1)
    elif pa.types.is_timestamp(kind):
        default = dt.datetime(1970, 1, 1, tzinfo=dt.UTC) if kind.tz else dt.datetime(1970, 1, 1)
    elif pa.types.is_duration(kind):
        default = dt.timedelta(0)
    else:
        raise ValueError("FAST_FRAME_UNSUPPORTED_TYPE")
    if not array.null_count:
        return array
    valid = pc.is_valid(array).to_numpy(zero_copy_only=False)
    bitmap = pa.py_buffer(np.packbits(valid, bitorder="little"))
    filled = pc.fill_null(array, pa.scalar(default, type=kind))
    return pa.Array.from_buffers(
        kind, len(array), [bitmap, *filled.buffers()[1:]], null_count=array.null_count
    )


def fast_frame_sha(frame):
    """Hash canonical flat Arrow IPC without materializing its full serialized bytes."""
    if (
        not isinstance(frame, pd.DataFrame)
        or not all(isinstance(c, str) for c in frame.columns)
        or frame.columns.duplicated().any()
    ):
        raise ValueError("FAST_FRAME_COLUMNS_INVALID")
    keys = [k for k in ("race_id", "horse_number", "horse_id") if k in frame]
    ordered = frame.sort_values(keys, kind="stable") if keys else frame
    ordered = ordered.reindex(columns=sorted(frame.columns))
    # Assignment owns this frame; caller data and its dtype/metadata are unchanged.
    if "race_date" in ordered:
        ordered = ordered.copy(deep=False)
        try:
            dates = pd.to_datetime(ordered.race_date, errors="raise")
            if dates.dt.tz is not None:
                dates = dates.dt.tz_localize(None)
            ordered["race_date"] = pd.Series(
                pd.arrays.ArrowExtensionArray(pa.array(dates, type=pa.date32())),
                index=ordered.index,
            )
        except (ValueError, TypeError, AttributeError, pa.ArrowException):
            raise ValueError("FAST_FRAME_RACE_DATE_INVALID") from None
    try:
        table = pa.Table.from_pandas(ordered, preserve_index=False).combine_chunks()
        arrays = [_canonical_array(column.chunk(0)) for column in table.columns]
    except (pa.ArrowException, TypeError) as error:
        raise ValueError("FAST_FRAME_UNSUPPORTED_TYPE") from error
    table = pa.Table.from_arrays(arrays, names=table.column_names)
    digest = hashlib.sha256()
    digest.update((FAST_FRAME_CODEC + "\n").encode())
    digest.update(json.dumps(fast_seal_runtime(), sort_keys=True, separators=(",", ":")).encode())
    sink = _DigestSink(digest)
    options = pa.ipc.IpcWriteOptions(metadata_version=pa.ipc.MetadataVersion.V5, compression=None)
    with pa.ipc.new_stream(sink, table.schema.remove_metadata(), options=options) as writer:
        writer.write_table(table, max_chunksize=_BATCH_ROWS)
    return digest.hexdigest()
