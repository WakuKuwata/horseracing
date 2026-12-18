"""候補の材料の表を 2007 年から 1 度だけ作る(開発の段の行と同じ並び・キー)。

- ukc_age:UKC の生年月日(その日の取得版で、日付が未来・食い違いのものは除く)からの日齢と、同じ年齢の相手との差。
  作り方は採用済みの v21(stable_goal_turf_ukc_birth_age._attach_archival)をそのまま呼ぶ。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.jrdb_morning184.common import file_sha

from .build import require

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/stable-base2007/develop/materials"


def ukc_age(rows_dir, output=OUT):
    from scripts.jrdb_archive200 import stable_goal_turf_ukc_birth_age as ukc

    rows = pd.read_parquet(Path(rows_dir) / "rows.parquet", columns=["race_date", "race_id", "horse_id", "age"])
    parts, totals, missing = [], {}, []
    for year, part in rows.groupby(rows.race_date.str[:4], sort=True):
        out, receipts, total = ukc._attach_archival(part.reset_index(drop=True), {})
        parts.append(out[["race_id", "horse_id", *ukc.AGE]])
        totals[year] = {**dict(total), "rows": len(part), "filled": float(out[ukc.AGE[0]].notna().mean())}
        missing += [day for day, receipt in receipts.items() if receipt is None]
        print(year, totals[year], flush=True)
    table = pd.concat(parts, ignore_index=True)
    require(len(table) == len(rows) and not table.duplicated(["race_id", "horse_id"]).any(), "MATERIAL_UKC_ROWS")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "ukc_age.parquet"
    table.to_parquet(path, index=False)
    receipt = {"material": "ukc_age", "columns": list(ukc.AGE), "rows": len(table), "sha256": file_sha(path),
               "rows_receipt": json.loads((Path(rows_dir) / "receipt.json").read_text())["receipt_sha"],
               "missing_ukc_days": missing, "by_year": totals}
    (output / "ukc_age.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=["ukc_age"])
    parser.add_argument("--rows", required=True)
    args = parser.parse_args()
    receipt = ukc_age(args.rows)
    print(json.dumps({k: receipt[k] for k in ("rows", "sha256")} | {"missing_days": len(receipt["missing_ukc_days"])}))


if __name__ == "__main__":
    main()
