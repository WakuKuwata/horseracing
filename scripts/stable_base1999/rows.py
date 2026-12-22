"""1999 年からの土台の表に、本番と同じ時計の 2 列を足した行(開発・確認の道具が読む rows.parquet)を作る。

`stable_base2007.develop.prepare` と同じ計算で、時計の材料だけを配布物の過去走の表(2007 年から)ではなく、
表と一緒に作った過去走の表(`form/form.parquet`・始まりの年から)にする。2007 年からの表では両者はビット一致する。
受け取りの形は `stable_base2007.develop` と同じなので、その `_load`・学習の関数がそのまま読める。

    live/.venv/bin/python -m scripts.stable_base1999.rows --table artifacts/stable-base1999/v1 --output artifacts/stable-base1999/develop/rows-v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import develop as d2007
from scripts.stable_base2007 import reproduce

flat = stp.flat
ROOT = reproduce.build.ROOT
V1_ROWS = ROOT / "artifacts/stable-base2007/develop/rows-v1"


def prepare(table, output):
    table, output = Path(table).resolve(), Path(output).resolve()
    d2007.require(not output.exists(), "BASE1999_ROWS_OUTPUT_EXISTS")
    report = json.loads((table / "report.json").read_text())
    d2007.require(report == seal({k: v for k, v in report.items() if k != "report_sha"}, "report_sha")
                  and file_sha(table / "form/form.parquet") == report["files"]["form/form.parquet"]
                  and file_sha(table / "refinement/features.parquet") == report["files"]["refinement/features.parquet"],
                  "BASE1999_TABLE_REPORT")
    contract, _release_forms, _adoption, columns = reproduce._contract_and_forms()
    forms = pd.read_parquet(table / "form/form.parquet", columns=stp.flat.production.engine.HISTORY_COLUMNS)
    table_rows = pd.read_parquet(table / "refinement/features.parquet")
    rows = reproduce._with_clock(table_rows, forms, columns)
    labels = flat._order(table_rows[[*flat.KEYS, *d2007.LABELS]])
    d2007.require(labels[flat.KEYS].equals(rows[flat.KEYS]), "DEVELOP_LABEL_KEYS")
    rows = rows.assign(**{k: labels[k].to_numpy() for k in d2007.LABELS if k not in rows})
    store = ArtifactStore(output)
    path = store.write_parquet("rows.parquet", rows)
    receipt = seal({
        "schema": "stable-base2007-develop-rows-v1",
        "table_report_sha": report["report_sha"],
        "rows_sha256": file_sha(path),
        "contract": contract,
        "first_day": rows.race_date.min(), "last_day": rows.race_date.max(), "rows": len(rows),
        "clock_form": {"path": str((table / "form/form.parquet").relative_to(ROOT)),
                       "sha256": report["files"]["form/form.parquet"], "first_year": report["first_year"]},
    }, "receipt_sha")
    store.write_json("receipt.json", receipt)
    if report["first_year"] == 2007:
        original = json.loads((V1_ROWS / "receipt.json").read_text())
        d2007.require(receipt["rows_sha256"] == original["rows_sha256"], "BASE1999_2007_ROWS_DIFFER")
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    receipt = prepare(args.table, args.output)
    print(json.dumps({k: receipt[k] for k in ("rows_sha256", "first_day", "last_day", "rows")}, indent=1))


if __name__ == "__main__":
    main()
