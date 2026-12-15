"""197: shared paths, raw JRDB readers and the lag-7 as-of helper. Research only; no DB, no HTTP."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/jrdb-loop-probe197"
BASE_ROWS = ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet"
RAW = ROOT / "artifacts/jrdb"
KEYS = ["race_id", "horse_id"]
LAG_DAYS = 7
WINDOW = (dt.date(2007, 1, 1), dt.date(2026, 11, 8))
RECORD = {"SED": 374, "KYI": 1022, "UKC": 290}


def require(value, code):
    if not value:
        raise ValueError(code)


def raw_days(kind, start=WINDOW[0], end=WINDOW[1]):
    """Yield (day, path) for every stored original of ``kind`` inside the window."""
    for directory in sorted((RAW / kind).iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, "%Y%m%d").date()
        except ValueError:
            continue
        if not start <= day <= end:
            continue
        files = sorted(directory.glob(f"{kind}*.txt"))
        require(len(files) == 1, f"{kind}_DAY_FILE_AMBIGUOUS:{directory.name}")
        yield day, files[0]


def records(kind, path):
    recs, rejected, _ = split_records(path.read_bytes(), RECORD[kind])
    require(not rejected, f"{kind}_FRAMING_REJECTED:{path.name}")
    return [data for _line, _record, data in recs]


def text(data, pos, size):
    return data[pos - 1 : pos - 1 + size].decode("cp932", errors="replace").strip()


def number(data, pos, size):
    """Blank stays unknown (NaN); never a silent zero."""
    raw = data[pos - 1 : pos - 1 + size].decode("ascii", errors="replace").strip()
    if not raw:
        return np.nan
    try:
        return float(raw)
    except ValueError:
        return np.nan


def race_and_horse(data, day):
    rid = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
    if rid is None:
        return None, None
    return rid, horse_id_from_blood_no(text(data, 11, 8), race_year=day.year)


def load_base(columns=None):
    return pd.read_parquet(BASE_ROWS, columns=columns)


def days(series):
    return pd.to_datetime(series).to_numpy(dtype="datetime64[D]")


def asof_sums(source, target, by, values):
    """Sum ``values`` over source rows with the same ``by`` key and day <= target day - LAG_DAYS.

    ``source``/``target`` need a ``_day`` (datetime64[D]) column and the ``by`` key column.
    Returns a float array (len(target), len(values)); no matching history gives zeros.
    """
    daily = source.groupby([by, "_day"], sort=True, observed=True)[values].sum().reset_index()
    daily[values] = daily.groupby(by, sort=False, observed=True)[values].cumsum()
    left = target[[by]].copy()
    left["_cut"] = target["_day"].to_numpy() - np.timedelta64(LAG_DAYS, "D")
    left["_order"] = np.arange(len(left))
    left = left.dropna(subset=[by]).sort_values("_cut", kind="stable")
    merged = pd.merge_asof(
        left,
        daily.sort_values("_day", kind="stable"),
        left_on="_cut",
        right_on="_day",
        by=by,
        direction="backward",
        allow_exact_matches=True,
    )
    out = np.zeros((len(target), len(values)))
    out[merged["_order"].to_numpy()] = merged[values].fillna(0.0).to_numpy(float)
    return out
