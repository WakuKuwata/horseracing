"""Read-only metadata and original-control provenance inventory; no ROI scoring."""
from __future__ import annotations

import hashlib
import json
import pickle
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/highhit-inventory-20261107"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mix_path = ROOT / "artifacts/track-variant-mixture-20261105/mixture-preweight.parquet"
    old_path = ROOT / "artifacts/132-accuracy-first-batch/topk/preweight-predictions.pkl"
    summary_path = old_path.parent / "summary.json"
    mix = pd.read_parquet(mix_path)
    with old_path.open("rb") as stream:
        old = pickle.load(stream)
    assert not mix.duplicated(["race_id", "horse_id"]).any()
    assert set(mix.race_id) == {r["race_id"] for r in old}
    grouped = {r: g for r, g in mix.groupby("race_id", sort=False)}
    max_error = 0.0
    checked_rows = 0
    bit_equal_races = 0
    for race in old:
        group = grouped[race["race_id"]].set_index("horse_id").loc[list(race["ids"])]
        values = group[["control_p_win", "control_p_top2", "control_p_top3"]].to_numpy(float)
        original = race["arms"]["annual_stage_discount"]
        assert values.shape == original.shape
        max_error = max(max_error, float(np.max(np.abs(values - original))))
        bit_equal_races += int(np.array_equal(values, original))
        checked_rows += len(group)
    assert max_error <= 1e-12
    fits = json.loads(summary_path.read_text())["regimes"]["preweight"]["annual_stage_fits"]
    for fit in fits:
        if fit["year"] > 2020:
            assert fit["fit_through"] < f"{fit['year']}-01-01"
    cohort = mix.assign(year=pd.to_datetime(mix.race_date).dt.year)
    by_year = cohort.groupby("year").agg(rows=("horse_id", "size"), races=("race_id", "nunique"))
    with psycopg.connect(
        "postgresql://aiuma:aiuma@localhost:15432/horseracing",
        options="-c default_transaction_read_only=on -c statement_timeout=20000",
    ) as connection:
        read_only = connection.execute("show transaction_read_only").fetchone()[0]
        assert read_only == "on"
        db_summary = connection.execute("""
            select extract(year from r.race_date)::int as year,
                   count(distinct r.race_id) filter(where w.race_id is not null) as win_races,
                   count(distinct r.race_id) filter(where p.race_id is not null) as place_races
            from races r
            left join (select distinct race_id from official_win_payouts) w using(race_id)
            left join (select distinct race_id from exotic_odds where bet_type='place') p using(race_id)
            where r.race_id=any(%s)
            group by 1 order by 1
        """, (list(grouped),)).fetchall()
        place_shape = connection.execute("""
            select jsonb_typeof(selection), jsonb_array_length(selection), count(*)
            from exotic_odds where bet_type='place' and race_id=any(%s)
            group by 1,2 order by 1,2
        """, (list(grouped),)).fetchall()
    result = {
        "status": "PASS",
        "scope": "metadata/provenance only; no outcome performance or policy selection",
        "recommended_predictions": str(mix_path),
        "recommended_columns": ["control_p_win", "control_p_top2", "control_p_top3"],
        "never_use_columns": "candidate_* are a different experimental model",
        "rows": len(mix), "races": mix.race_id.nunique(),
        "date_from": str(mix.race_date.min()), "date_to": str(mix.race_date.max()),
        "by_year": by_year.reset_index().to_dict("records"),
        "primary_years": "2021..2026; 2020 fallback lambda diagnostic only",
        "original132_annual_stage_discount_parity": {
            "checked_races": len(old), "checked_rows": checked_rows,
            "bit_equal_races": bit_equal_races, "maximum_absolute_error": max_error,
            "tolerance": 1e-12,
        },
        "stage_fits": fits,
        "db_transaction_read_only": read_only,
        "db_payout_coverage_columns": ["year", "races_with_win_payout", "races_with_place_payout"],
        "db_payout_coverage": db_summary,
        "place_selection_shape_columns": ["json_type", "array_length", "row_count"],
        "place_selection_shape": place_shape,
        "limitations": [
            "Annual out-of-sample research replay, not actual saved prerace production predictions",
            "Historical features use an archived snapshot; original130 anchors lack native-body replay",
            "Payout existence counts alone do not certify complete fields or result consistency",
            "Official place odds are dividend multipliers: multiply by 100 yen for settlement only",
            "Do not use winning-horse place dividends to select bets or as prerace prices",
        ],
        "input_sha256": {str(p): sha(p) for p in (mix_path, old_path, summary_path, Path(__file__))},
    }
    target = OUT / "inventory.json"
    with target.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ["status", "rows", "races", "original132_annual_stage_discount_parity", "db_payout_coverage"]}, ensure_ascii=False))


def export() -> None:
    """Freeze original settlement rows without choosing bets or reading model outcomes."""
    OUT.mkdir(parents=True, exist_ok=True)
    mix_path = ROOT / "artifacts/track-variant-mixture-20261105/mixture-preweight.parquet"
    mix = pd.read_parquet(mix_path, columns=["race_id", "race_date"])
    ids = sorted(mix.loc[mix.race_date.astype(str).between("2021-01-01", "2026-08-23"), "race_id"].unique())
    queries = {
        "official-win": "select w.* from official_win_payouts w where w.race_id=any(%s) order by w.race_id,w.horse_number",
        "official-place": "select e.* from exotic_odds e where e.bet_type='place' and e.race_id=any(%s) order by e.race_id,e.selection::text",
        "db-results": """select rh.race_id,r.race_date,rh.horse_id,rh.horse_number,
            rh.entry_status,rr.finish_order,rr.result_status,rh.odds::text as closing_win_odds,
            count(*) filter(where rh.entry_status='started') over(partition by rh.race_id) as n_started,
            count(*) over(partition by rh.race_id) as n_entries,
            rr.created_at as result_created_at,rr.updated_at as result_updated_at,
            rh.created_at as entry_created_at,rh.updated_at as entry_updated_at
            from race_horses rh join races r using(race_id)
            left join race_results rr on rr.race_id=rh.race_id and rr.horse_id=rh.horse_id
            where rh.race_id=any(%s) order by rh.race_id,rh.horse_number,rh.horse_id""",
    }
    outputs = {}
    observed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with psycopg.connect(
        "postgresql://aiuma:aiuma@localhost:15432/horseracing",
        options="-c default_transaction_read_only=on -c statement_timeout=20000",
    ) as connection:
        assert connection.execute("show transaction_read_only").fetchone()[0] == "on"
        for name, query in queries.items():
            cursor = connection.execute(query, (ids,))
            records = cursor.fetchall()
            columns = [v.name for v in cursor.description]
            # JSON dump is a lossless, textual snapshot of all selected raw DB values.
            raw_path = OUT / f"{name}-raw.json"
            with raw_path.open("x") as stream:
                json.dump({"columns": columns, "rows": records}, stream, ensure_ascii=False,
                          default=str, separators=(",", ":"))
                stream.write("\n")
            rows = [dict(zip(columns, row)) for row in records]
            if name == "official-place":
                for row in rows:
                    selection = row["selection"]
                    horse_number = None
                    if isinstance(selection, list) and len(selection) == 1:
                        value = selection[0]
                        if type(value) is int and value > 0:
                            horse_number = value
                        elif isinstance(value, str) and value.isdigit() and int(value) > 0:
                            horse_number = int(value)
                    row["selection_json"] = json.dumps(selection, ensure_ascii=False, separators=(",", ":"))
                    row.pop("selection")
                    row["horse_number"] = horse_number
                    row["odds"] = str(row["odds"])
            frame = pd.DataFrame(rows)
            for column in ["horse_number", "finish_order", "n_started", "n_entries"]:
                if column in frame:
                    frame[column] = frame[column].astype("Int64")
            path = OUT / f"{name}.parquet"
            with path.open("xb") as stream:
                frame.to_parquet(stream, index=False)
            outputs[name] = {"rows": len(frame), "races": int(frame.race_id.nunique()),
                             "parquet": str(path), "sha256": sha(path),
                             "raw_json": str(raw_path), "raw_sha256": sha(raw_path)}
    manifest = {
        "status": "PASS", "observed_at_utc": observed_at,
        "source_scope": "original control prediction race IDs; 2021-01-01..2026-08-23",
        "requested_races": len(ids), "input_sha256": {str(mix_path): sha(mix_path)},
        "database": {"host": "localhost", "port": 15432, "database": "horseracing",
                     "read_only": True, "statement_timeout_ms": 20000},
        "queries": queries, "outputs": outputs,
        "selection_normalization": "single positive integer or decimal-digit string only; otherwise null; raw JSON retained",
        "source_sha256": sha(Path(__file__)),
        "note": "Settlement-only export; official-place odds are final dividend multipliers, never prerace selection prices.",
    }
    with (OUT / "export-manifest.json").open("x") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "requested_races": len(ids), "outputs": outputs}, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--export"]:
        export()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("usage: highhit_inventory_20261107.py [--export]")
