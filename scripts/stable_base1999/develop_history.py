"""開発の段:1999 年からの表で、学習の期間を 2008 年より前に延ばすと土台が良くなるかを測る(2026-12-19)。

相手は S+K 入りの土台(`artifacts/stable-base2007/develop/runs/jrdb_sk-v1`:2007 年からの表・学習は 2008 年から)。
候補は 1999 年からの表(`artifacts/stable-base1999/develop/rows-v1`)に、1999 年からの S+K
(`artifacts/stable-base1999/materials`)を足し、学習の始まりだけを変えたもの。作り方(木の設定)は相手と同じ。

- `--table 2007 --history-from 2008-01-01` は道具の確認:相手と同じ表・同じ材料なので、差は 3 目標とも厳密に 0 になる。
- 学習・校正・予測は本番の関数(`develop_recipe.fit_predict` → `stp._split`・`stp._fit_flat`・`flat._predict`)。
- 既読の 2019〜2026 年なので、結果は方向の参考(採否には使わない)。台帳に selection として 1 件ずつ記録する。

    live/.venv/bin/python -m scripts.stable_base1999.develop_history --history-from 2000-01-01 \
        --output artifacts/stable-base1999/develop/history/h2000-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import candidates, develop, develop_over, develop_recipe

ROOT = vl.ROOT
TABLES = {
    "1999": ROOT / "artifacts/stable-base1999/develop/rows-v1",
    "2007": develop_recipe.ROWS,
}
MATERIALS = ROOT / "artifacts/stable-base1999/materials"
REFERENCE = develop_recipe.REFERENCE
JOIN = candidates.JOIN


def _materials():
    receipt = json.loads((MATERIALS / "receipt.json").read_text())
    develop.require(receipt == seal({k: v for k, v in receipt.items() if k != "receipt_sha"}, "receipt_sha"),
                    "HISTORY_MATERIALS_RECEIPT")
    develop.require(receipt["first_year"] == 1999, "HISTORY_MATERIALS_NOT_1999")
    out = {}
    for group in ("S", "K"):
        item = receipt["files"][group]
        path = MATERIALS / item["path"]
        develop.require(file_sha(path) == item["sha256"], f"HISTORY_MATERIALS_CHANGED: {group}")
        out[group] = pd.read_parquet(path)
    return out, receipt["receipt_sha"]


def _with_sk(rows, table):
    """Join S and K in the same column order as candidates.jrdb_sk (the reference)."""
    columns = candidates._columns("S") + candidates._columns("K")
    if table == "2007":
        made = candidates.CANDIDATES[develop_recipe.BASE].make(rows)
        return made, columns, None
    groups, materials_sha = _materials()
    out = rows
    for group in ("S", "K"):
        part = groups[group].drop(columns=["race_date"])
        develop.require(not part.duplicated(JOIN).any(), f"HISTORY_MATERIALS_KEYS: {group}")
        part = part.astype({k: rows[k].dtype for k in JOIN})
        out = out.merge(part, on=JOIN, how="left", validate="one_to_one")
    develop.require(out[["race_date", *JOIN, "horse_number"]].equals(rows[["race_date", *JOIN, "horse_number"]]),
                    "HISTORY_JOIN_CHANGED_ROWS")
    develop.require(set(columns) <= set(out.columns), "HISTORY_SK_COLUMNS")
    return out, columns, materials_sha


def _init(table, history_from, variant):
    rows, receipt = develop._load(TABLES[table])
    rows, columns, _ = _with_sk(rows, table)
    contract = receipt["contract"]
    develop.require(not set(columns) & set(contract["numeric"]), "HISTORY_SK_OVERLAP")
    contract = {**contract, "numeric": [*contract["numeric"], *columns]}
    develop._STATE.update(rows=rows, contract=contract)
    develop_recipe._STATE.update(variant={**develop_recipe.VARIANTS[variant], "history_from": history_from})


def _anchor(anchor):
    develop.require(anchor >= develop.DEV_FROM, "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    return develop_recipe.fit_predict(anchor)


def run(table, history_from, output, *, variant="control", anchors=develop.DEV_ANCHORS, workers=6, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    develop.require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    develop.require(table in TABLES, f"HISTORY_UNKNOWN_TABLE: {table}")
    develop.require(all(a >= develop.DEV_FROM for a in anchors), "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    first = dt.date.fromisoformat(history_from)
    develop.require(first.year >= int(table), "HISTORY_BEFORE_TABLE")
    ref_rows, ref_receipt = develop._load(TABLES["2007"])
    develop.require(variant in develop_recipe.VARIANTS and "history_from" not in develop_recipe.VARIANTS[variant],
                    f"HISTORY_UNKNOWN_VARIANT: {variant}")
    # 作り方を変えた案は、同じ作り方で 2007 年からの表・2008 年からの学習のもの(develop_recipe の run)と比べる。
    reference = REFERENCE if variant == "control" else develop_recipe.RECIPES / f"{variant}-v1"
    ref_report, ref = develop_over._reference(reference, ref_receipt, anchors)
    ref_name = ref_report["candidate"]["name"] if variant == "control" else ref_report["variant"]["name"]
    develop.require(ref_name == (develop_recipe.BASE if variant == "control" else variant), "HISTORY_REFERENCE_OTHER")
    rows, receipt = develop._load(TABLES[table])
    materials_sha = None if table == "2007" else _materials()[1]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(table, history_from, variant)) as pool:
        made = {key: (frame, info) for key, frame, info in pool.map(_anchor, anchors)}
    result = develop.compare(ref_rows, ref, {k: f for k, (f, _) in made.items()})
    store = ArtifactStore(output)
    for key, (frame, _) in made.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    last = max(develop.stp.period(a, develop.stp.policy())["next_anchor"] for a in anchors)
    last = min(last, (dt.date.fromisoformat(ref_rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    name = f"table{table}-from{first.year}" + ("" if variant == "control" else f"-{variant}")
    report = seal({
        "schema": "stable-base1999-develop-history-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "candidate": {"name": name, "table": table, "history_from": history_from, "columns": develop_recipe.BASE,
                      "variant": {"name": variant, **develop_recipe.VARIANTS[variant]},
                      "rows_receipt_sha": receipt["receipt_sha"], "materials_receipt_sha": materials_sha},
        "reference": {"name": ref_name, "path": str(reference.relative_to(ROOT)), "report_sha": ref_report["report_sha"],
                      "rows_receipt_sha": ref_receipt["receipt_sha"], "history_from": develop.HISTORY_FROM},
        "anchors": [a.isoformat() for a in anchors],
        "fits": {k: info for k, (_, info) in made.items()},
        "code": {p: file_sha(ROOT / p) for p in (
            "scripts/stable_base1999/develop_history.py", "scripts/stable_base2007/develop.py",
            "scripts/stable_base2007/develop_recipe.py", "scripts/stable_base2007/candidates.py",
            "scripts/stable_rollover221/turf_analogue.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    vl.note({
        "id": f"base1999-develop-history-{name}-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": f"development: base + {develop_recipe.BASE} ({variant}) on the {table} table trained from "
                    f"{history_from} vs the same on the 2007 table from {develop.HISTORY_FROM}",
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output),
        "approximate": False, "note": "development run of a longer training history (seen period); recorded automatically",
    }, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", choices=sorted(TABLES), default="1999")
    p.add_argument("--history-from", required=True)
    p.add_argument("--variant", choices=sorted(develop_recipe.VARIANTS), default="control")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    report = run(a.table, a.history_from, a.output, variant=a.variant, workers=a.workers)
    summary = develop_recipe._summary(report["candidate"]["name"], report["result"])
    summary["fits"] = {k: v["trained_from"] for k, v in report["fits"].items()}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
