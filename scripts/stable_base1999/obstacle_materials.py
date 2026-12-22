"""障害の S(過去走の JRDB 評価値)と K(当日朝の KYI の指数)を、1999 年からの障害の行で作る(2026-12-20)。

今の材料 `artifacts/stable-obstacle2007/materials`(`stable_obstacle2007.materials`)は、障害の dataset(2007 年から)の
行について、K は保存済みの KYI(`kyi_raw.parquet`)から、S は「平地の走り(192 の行)+障害で発走した走り」から作る。
ここでは同じ関数(`materials.k_table`・`materials.s_table`)を、次の 3 つだけ替えて呼ぶ。
- 障害の行:`obstacle_rows` で作った dataset の labels(`materials.DATASET` を計算の間だけ差し替え)。
- KYI:原本を `features_k.read_kyi` で読む(始まりの年から。`common.raw_days` は平地の 1999 年の材料と同じ読み替え)。
- 平地の走り:192 の行の代わりに、SED から作った平地の出走の行(`daily.history_rows_from_sed`・平地の
  1999 年の材料と同じ)。

確かめ方:`--first-year 2007`(dataset は始まり 2007 の作り直し)で作り、今の障害の S・K と完全に一致すること。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_materials --first-year 2007 \\
        --dataset artifacts/stable-obstacle1999/check2007-v1/dataset --output artifacts/stable-obstacle1999/materials-check2007
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_materials --first-year 1999 \\
        --dataset artifacts/stable-obstacle1999/v1/dataset --output artifacts/stable-obstacle1999/materials
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.jrdb_loop_probe197 import common as P
from scripts.jrdb_loop_probe197 import features_k as FK
from scripts.jrdb_loop_probe197 import features_s as FS
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.roi_loop.forward import daily as DY
from scripts.stable_base2007.build import require
from scripts.stable_obstacle2007 import materials as M

from . import materials as flat_materials

ROOT = flat_materials.ROOT
END = flat_materials.END  # flat source runs through 2026-11-01 (2026-11-07 has two SED originals)
CURRENT = M.OUT


def _flat_runs(start):
    sed = DY.read_sed_facts(list(P.raw_days("SED", start, END)))
    base = DY.history_rows_from_sed(sed, pd.DataFrame({"horse_id": pd.Series(dtype=str)}), None)
    return base.sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def build(year, dataset, output):
    output, dataset = Path(output).resolve(), Path(dataset).resolve()
    require(not output.exists(), "OBSTACLE1999_MATERIALS_OUTPUT_EXISTS")
    manifest = json.loads((dataset / "manifest.json").read_text())
    require(manifest["date_range_requested"][0] == f"{year}-01-01", "OBSTACLE1999_MATERIALS_DATASET_YEAR")
    start = dt.date(year, 1, 1)
    original_days, raw_days = flat_materials._window(start)
    timings = {}
    with patch.object(P, "raw_days", raw_days), patch.object(P, "WINDOW", (start, P.WINDOW[1])), \
            patch.object(M, "DATASET", dataset):
        t = time.time()
        flat = _flat_runs(start)
        timings["flat_runs"] = round(time.time() - t, 1)
        labels = M._labels()
        t = time.time()
        k, k_audit = M.k_table(labels, FK.read_kyi())
        timings["K"] = round(time.time() - t, 1)
        t = time.time()
        with patch.object(M.C, "load_base", lambda columns=None: flat[columns] if columns else flat):
            s, s_audit = M.s_table(labels, FS.read_sed())
        timings["S"] = round(time.time() - t, 1)
    require(P.raw_days is original_days and P.WINDOW[0] == dt.date(2007, 1, 1)
            and M.DATASET != dataset and M.C.load_base.__module__ == P.__name__, "OBSTACLE1999_PATCH_LEAKED")
    output.mkdir(parents=True)
    files, parity = {}, {}
    for name, table, audit in (("K", k, k_audit), ("S", s, s_audit)):
        path = output / f"{name}.parquet"
        table.to_parquet(path, index=False)
        sidecar = {**{x: audit[x] for x in audit if x != "coverage"}, "coverage": audit["coverage"],
                   "dataset_manifest_sha": manifest["manifest_sha"], "sha256": file_sha(path)}
        (output / f"{name}.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=1) + "\n")
        files[name] = {"sha256": sidecar["sha256"], "rows": len(table)}
        parity[name] = _parity(table, pd.read_parquet(CURRENT / f"{name}.parquet"))
    if year == 2007:
        for name, item in parity.items():
            require(item["matched_rows"] == item["current_rows"] == item["new_rows"]
                    and not item["columns_not_identical"], f"OBSTACLE1999_MATERIALS_2007_DIFFER: {name}: {item}")
    receipt = seal({
        "schema": "stable-obstacle1999-materials-v1", "first_year": year, "flat_sources_through": END.isoformat(),
        "dataset_manifest_sha": manifest["manifest_sha"], "files": files,
        "rows_by_year": {y: int(n) for y, n in labels.race_date.str[:4].value_counts().sort_index().items()},
        "coverage_by_year": {name: {y: round(float(g.notna().mean().mean()), 4) for y, g in
                                    table.drop(columns=M.C.KEYS).groupby(labels.race_date.str[:4].to_numpy())}
                             for name, table in (("K", k), ("S", s))},
        "parity_with_current": parity, "timings_seconds": timings,
        "code": {p: file_sha(ROOT / p) for p in (
            "scripts/stable_base1999/obstacle_materials.py", "scripts/stable_base1999/materials.py",
            "scripts/stable_obstacle2007/materials.py", "scripts/jrdb_loop_probe197/features_s.py",
            "scripts/jrdb_loop_probe197/features_k.py", "scripts/jrdb_loop_probe197/common.py",
            "scripts/roi_loop/forward/daily.py")},
    }, "receipt_sha")
    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return {"receipt_sha": receipt["receipt_sha"], "parity": parity, "timings": timings}


def _parity(new, current):
    keys = M.C.KEYS
    columns = [c for c in current.columns if c.startswith("jrdb197_")]
    require(columns == [c for c in new.columns if c.startswith("jrdb197_")], "OBSTACLE1999_MATERIALS_COLUMNS")
    merged = current.merge(new.astype({k: current[k].dtype for k in keys}), on=keys, how="inner",
                           suffixes=("", "__new"))
    equal = {}
    for c in columns:
        a, b = merged[c].to_numpy(float), merged[f"{c}__new"].to_numpy(float)
        equal[c] = float(((a == b) | (np.isnan(a) & np.isnan(b))).mean())
    return {"current_rows": len(current), "new_rows": len(new), "matched_rows": len(merged),
            "columns_not_identical": {c: v for c, v in equal.items() if v < 1}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--first-year", type=int, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    print(json.dumps(build(a.first_year, a.dataset, a.output), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
