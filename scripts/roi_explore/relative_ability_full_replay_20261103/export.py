"""Immutable, read-only date-bounded history delta for original 059 replay axes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/relative-ability-full-replay-20261103"
START, END = "2026-06-27", "2026-10-30"
PLAN = ROOT / "docs/plan/relative-ability-full-replay-20261103.md"
PERIOD = "WITH period AS (SELECT race_id FROM races WHERE race_date BETWEEN :start AND :end) "
QUERIES = {
    "races": "SELECT race_id,race_date,venue_code,distance,track_type,race_class FROM races "
             "WHERE race_date BETWEEN :start AND :end ORDER BY race_date,race_id",
    "race_horses": PERIOD + "SELECT h.race_id,h.horse_id,h.horse_number,h.jockey_id,h.trainer_id,"
                   "h.jockey_weight,h.entry_status,h.running_style FROM race_horses h "
                   "JOIN period p USING(race_id) ORDER BY h.race_id,h.horse_number,h.horse_id",
    "race_results": PERIOD + "SELECT x.race_id,x.horse_id,x.finish_order,x.last_3f,x.result_status,"
                    "x.finish_time,x.finish_time_diff,x.corner_orders FROM race_results x "
                    "JOIN period p USING(race_id) ORDER BY x.race_id,x.horse_id",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        f.write("\n")


def export(out=OUT):
    destination = Path(out).resolve() / "delta"
    destination.mkdir(parents=True, exist_ok=False)
    write(destination / "export-protocol.json", {
        "start": START, "end": END, "queries": QUERIES,
        "source_sha256": sha(__file__), "plan_sha256": sha(PLAN),
        "horse_table_read": False, "price_columns_read": False,
        "external_requests": 0, "database_write": False,
    })
    url = os.getenv("DATABASE_URL", "postgresql+psycopg://aiuma:aiuma@localhost:15432/horseracing")
    engine = create_engine(url, echo=False, hide_parameters=True)
    tables = {}
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        conn.execute(text("SET LOCAL statement_timeout='120s'"))
        settings = dict(conn.execute(text(
            "SELECT current_setting('transaction_read_only') read_only,"
            "current_setting('transaction_isolation') isolation,"
            "transaction_timestamp()::text transaction_time,pg_current_snapshot()::text snapshot_identity"
        )).mappings().one())
        if settings["read_only"] != "on" or settings["isolation"] != "repeatable read":
            raise ValueError("Read-only repeatable-read snapshot required")
        ids = None
        for name, sql in QUERIES.items():
            frame = pd.read_sql(text(sql), conn, params={"start": START, "end": END})
            if name == "races":
                frame["race_date"] = pd.to_datetime(frame.race_date).dt.normalize()
                assert frame.race_date.between(START, END).all()
                ids = set(frame.race_id)
            else:
                assert set(frame.race_id) <= ids
            if name == "race_results":
                for col in ["finish_time", "finish_time_diff"]:
                    frame[col] = pd.to_timedelta(frame[col]).astype("timedelta64[us]")
            path = destination / (name + ".parquet")
            with path.open("xb") as handle:
                frame.to_parquet(handle, index=False)
            tables[name] = {"rows": len(frame), "sha256": sha(path)}
            print(f"history delta {name}: {len(frame):,} rows", flush=True)
        conn.rollback()
    engine.dispose()
    write(destination / "manifest.json", {"start": START, "end": END,
          "settings": settings, "tables": tables,
          "export_protocol_sha256": sha(destination / "export-protocol.json"),
          "source_sha256": sha(__file__), "plan_sha256": sha(PLAN),
          "horse_table_read": False, "price_columns_read": False,
          "external_requests": 0, "database_write": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    export(parser.parse_args().out)
