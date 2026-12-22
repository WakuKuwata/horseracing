"""Read only going metadata for the forty already-frozen obstacle history races."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "artifacts/relative-ability-full-replay-20261103/delta/races.parquet"
OUT = ROOT / "artifacts/speed-state-20261104-going"
START, END = "2026-06-27", "2026-10-30"
META = ["race_id", "race_date", "venue_code", "distance", "track_type"]
QUERY = """SELECT race_id,race_date,venue_code,distance,track_type,going FROM races
WHERE race_id=ANY(:ids) AND race_date BETWEEN :start AND :end ORDER BY race_date,race_id"""


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(
            value, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str
        )
        handle.write("\n")


def expected_rows():
    frame = pd.read_parquet(OLD, columns=META)
    result = (
        frame.loc[frame.track_type.eq("障")]
        .sort_values(["race_date", "race_id"])
        .reset_index(drop=True)
    )
    result["race_date"] = pd.to_datetime(result.race_date).dt.normalize()
    if (
        len(result) != 40
        or result.race_id.duplicated().any()
        or not result.race_date.between(START, END).all()
    ):
        raise ValueError(
            "Frozen obstacle history does not contain exactly the registered forty races"
        )
    return result


def validate(actual, expected):
    if (
        len(actual) != 40
        or actual.race_id.duplicated().any()
        or set(actual.race_id) != set(expected.race_id)
    ):
        raise ValueError("Going export exact forty-race identity differs")
    actual = actual.copy()
    actual["race_date"] = pd.to_datetime(actual.race_date).dt.normalize()
    actual = actual.set_index("race_id").loc[expected.race_id].reset_index()
    for column in META:
        left, right = actual[column], expected[column]
        if column == "race_date":
            equal = np.array_equal(
                left.to_numpy(dtype="datetime64[D]"),
                right.to_numpy(dtype="datetime64[D]"),
            )
        elif column == "distance":
            left, right = (
                pd.to_numeric(left, errors="raise"),
                pd.to_numeric(right, errors="raise"),
            )
            equal = (
                np.array_equal(left.to_numpy(), right.to_numpy())
                and left.mod(1).eq(0).all()
            )
        else:
            equal = np.array_equal(
                left.astype("string").to_numpy(), right.astype("string").to_numpy()
            )
        if not equal:
            raise ValueError(f"Going export changed frozen history metadata: {column}")
    if (
        actual.going.isna().any()
        or not actual.going.isin(["良", "稍", "重", "不"]).all()
    ):
        raise ValueError(
            "Going export is incomplete; preserve and diagnose before any retry"
        )
    return actual


def export():
    expected = expected_rows()
    manifest = json.loads(OLD.with_name("manifest.json").read_text())
    if sha(OLD) != manifest["tables"]["races"]["sha256"]:
        raise ValueError("Original frozen delta races changed")
    OUT.mkdir(parents=True, exist_ok=False)
    protocol = {
        "scope": "going metadata only for frozen obstacle races",
        "new_fits": 0,
        "database_write": False,
        "mutable_horse_read": False,
        "new_external_requests": 0,
        "start": START,
        "end": END,
        "race_ids": expected.race_id.tolist(),
        "query": QUERY,
        "source_sha256": sha(__file__),
        "original_races_sha256": sha(OLD),
        "original_delta_manifest_sha256": sha(OLD.with_name("manifest.json")),
    }
    write(OUT / "export-protocol.json", protocol)
    engine = create_engine(
        os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://aiuma:aiuma@localhost:15432/horseracing",
        ),
        echo=False,
        hide_parameters=True,
    )
    try:
        with engine.connect() as conn:
            conn.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            conn.execute(text("SET LOCAL statement_timeout='120s'"))
            settings = dict(
                conn.execute(
                    text(
                        "SELECT current_setting('transaction_read_only') read_only,"
                        "current_setting('transaction_isolation') isolation, transaction_timestamp()::text transaction_time,"
                        "pg_current_snapshot()::text snapshot_identity"
                    )
                )
                .mappings()
                .one()
            )
            if (
                settings["read_only"] != "on"
                or settings["isolation"] != "repeatable read"
            ):
                raise ValueError("Read-only repeatable-read transaction required")
            actual = pd.read_sql(
                text(QUERY),
                conn,
                params={
                    "ids": expected.race_id.tolist(),
                    "start": dt.date.fromisoformat(START),
                    "end": dt.date.fromisoformat(END),
                },
            )
            conn.rollback()
        with (OUT / "raw-going.parquet").open("xb") as handle:
            actual.to_parquet(handle, index=False)
        checked = validate(actual, expected)
        with (OUT / "races.parquet").open("xb") as handle:
            checked.to_parquet(handle, index=False)
        write(
            OUT / "manifest.json",
            {
                "status": "PASS",
                "rows": len(checked),
                "settings": settings,
                "protocol_sha256": sha(OUT / "export-protocol.json"),
                "source_sha256": sha(__file__),
                "output_sha256": {
                    n: sha(OUT / n) for n in ("raw-going.parquet", "races.parquet")
                },
                "tables": {
                    "races": {
                        "rows": len(checked),
                        "sha256": sha(OUT / "races.parquet"),
                    }
                },
                "database_write": False,
                "mutable_horse_read": False,
            },
        )
        print(
            "Forty going metadata rows exported and matched to frozen history",
            flush=True,
        )
    except Exception as error:
        write(
            OUT / "failure.json",
            {
                "status": "FAILED_PRESERVED_NO_RETRY",
                "error_type": type(error).__name__,
                "error": str(error),
                "source_sha256": sha(__file__),
                "database_write": False,
            },
        )
        raise
    finally:
        engine.dispose()


if __name__ == "__main__":
    export()
