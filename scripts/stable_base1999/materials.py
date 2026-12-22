"""197 の S(過去走の JRDB 評価値・SED を 7 日遅れで)と K(当日朝の KYI の指数)を、1999 年からの行で作る。

今の表(`artifacts/jrdb-loop-probe197/features/S.parquet`・`K.parquet`)は 2007〜2026-11 の 192 の行で作られている。
同じ関数(`features_s.build`・`features_k.build`)を、市場の系統の第 3 回(`scripts/roi_loop/old_period.py`)と同じく
SED から作った行(`forward/daily.history_rows_from_sed`・研究の行と一致を確認済み)の上で、履歴の始まりだけ変えて呼ぶ。

- S は「平地で出走した行」だけを過去走の源にする。始まりを 1999 年にすると、2007 年以降の行の過去走も変わりうる。
- K は当日の KYI だけを使う。行の始まりの年に関係なく、同じ行なら同じ値になる。
- `log_odds_over_kijun`(その日のオッズを使う)は、土台の候補では使わないので作らない(全て空)。

確かめ方:`--first-year 2007` で作り、今の S・K と同じキーの行で値が完全に一致すること。

    live/.venv/bin/python -m scripts.stable_base1999.materials --first-year 2007 --output artifacts/stable-base1999/materials-check2007
    live/.venv/bin/python -m scripts.stable_base1999.materials --first-year 1999 --output artifacts/stable-base1999/materials
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.jrdb_loop_probe197 import common as P
from scripts.jrdb_loop_probe197 import features_k as FK
from scripts.jrdb_loop_probe197 import features_s as FS
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.roi_loop.forward import daily as DY
from scripts.stable_base2007.build import require

ROOT = Path(__file__).resolve().parents[2]
END = dt.date(2026, 11, 1)  # the last day of the base table (2026-11-07 has two SED originals)
BASE192 = ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet"  # the rows the current S and K were built on
CURRENT = {"S": ROOT / "artifacts/jrdb-loop-probe197/features/S.parquet",
           "K": ROOT / "artifacts/jrdb-loop-probe197/features/K.parquet"}
SAME_RACE_ODDS = "jrdb197_k_log_odds_over_kijun"


def _window(start):
    """197's raw_days fixes its default window when defined; read P.WINDOW at call time instead."""
    original = P.raw_days

    def raw_days(kind, begin=None, end=None):
        return original(kind, P.WINDOW[0] if begin is None else begin, P.WINDOW[1] if end is None else end)

    return original, raw_days


def build(year, output):
    output = Path(output).resolve()
    require(not output.exists(), "BASE1999_MATERIALS_OUTPUT_EXISTS")
    start = dt.date(year, 1, 1)
    original_days, raw_days = _window(start)
    saved_window = P.WINDOW
    timings = {}
    try:
        P.raw_days, P.WINDOW = raw_days, (start, END)
        t = time.time()
        sed = DY.read_sed_facts(list(P.raw_days("SED", start, END)))
        base = DY.history_rows_from_sed(sed, pd.DataFrame({"horse_id": pd.Series(dtype=str)}), None)
        base = base.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
        timings["base"] = round(time.time() - t, 1)
        t = time.time()
        s, s_audit = FS.build(base[P.KEYS + ["race_date"]], FS.read_sed())
        timings["S"] = round(time.time() - t, 1)
        t = time.time()
        kyi = FK.read_kyi()
        k, k_audit = FK.build(base[P.KEYS].assign(odds=np.nan), kyi)
        k = k.drop(columns=[SAME_RACE_ODDS])
        timings["K"] = round(time.time() - t, 1)
    finally:
        P.raw_days, P.WINDOW = original_days, saved_window
    output.mkdir(parents=True)
    files = {}
    for name, frame in (("S", s), ("K", k)):
        frame = frame.assign(race_date=base.race_date.to_numpy())[["race_date", *frame.columns]]
        path = output / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        files[name] = {"path": path.name, "sha256": file_sha(path), "rows": len(frame),
                       "columns": [c for c in frame.columns if c.startswith("jrdb197_")]}
    parity = {}
    for name, frame in (("S", s), ("K", k)):
        current = pd.read_parquet(CURRENT[name])
        dates = pd.read_parquet(BASE192, columns=[*P.KEYS, "race_date"])
        require(len(dates) == len(current) and dates[P.KEYS].equals(current[P.KEYS]), "BASE1999_192_ROWS_DIFFER")
        current = current.loc[pd.to_datetime(dates.race_date).le(pd.Timestamp(END)).to_numpy()]
        columns = [c for c in current.columns if c.startswith("jrdb197_") and c != SAME_RACE_ODDS]
        merged = current[P.KEYS + columns].merge(frame[P.KEYS + columns], on=P.KEYS, how="inner",
                                                 suffixes=("", "__new"))
        equal = {}
        for c in columns:
            a, b = merged[c].to_numpy(float), merged[f"{c}__new"].to_numpy(float)
            equal[c] = float(((a == b) | (np.isnan(a) & np.isnan(b))).mean())
        parity[name] = {"current_rows": len(current), "new_rows": len(frame), "matched_rows": len(merged),
                        "columns_not_identical": {c: v for c, v in equal.items() if v < 1},
                        "min_equal_share": min(equal.values())}
    if year == 2007:
        for name, item in parity.items():
            require(item["matched_rows"] == item["current_rows"] and not item["columns_not_identical"],
                    f"BASE1999_MATERIALS_2007_DIFFER: {name}")
    receipt = seal({
        "schema": "stable-base1999-materials-v1",
        "first_year": year,
        "through": END.isoformat(),
        "files": files,
        "rows_by_year": {y: int(n) for y, n in base.race_date.str[:4].value_counts().sort_index().items()},
        "coverage": {"S": s_audit["coverage"], "K": {c: v for c, v in k_audit["coverage"].items() if c != SAME_RACE_ODDS}},
        "parity_with_current_197": parity,
        "timings_seconds": timings,
        "code": {p: file_sha(ROOT / p) for p in (
            "scripts/stable_base1999/materials.py", "scripts/jrdb_loop_probe197/features_s.py",
            "scripts/jrdb_loop_probe197/features_k.py", "scripts/jrdb_loop_probe197/common.py",
            "scripts/roi_loop/forward/daily.py")},
    }, "receipt_sha")
    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return {"receipt_sha": receipt["receipt_sha"], "parity": parity, "timings": timings}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--first-year", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(build(args.first_year, args.output), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
