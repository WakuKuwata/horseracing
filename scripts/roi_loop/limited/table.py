"""limited-v1 の学習表(1999〜2025・第 3 回と同じ作り方)。old_period.py は第 3 回の追補で sha を固定したので編集せず、定数だけ差し替える。

  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py build
  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py parity   # 1999〜2013 は第 3 回の表と、2014〜2025 は研究の表と照合
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import old_period as O  # noqa: E402

OUT = O.ROOT / "artifacts/roi_loop/limited/table"
END = dt.date(2025, 12, 31)
KEYS = ["race_id", "horse_id"]


def build() -> None:
    O.OUT, O.END = OUT, END
    OUT.mkdir(parents=True, exist_ok=True)
    sed = O.read_sed()
    sed.to_parquet(OUT / "sed.parquet", index=False)
    h = O.horses(sed, O.read_ukc_static())
    O.P.WINDOW = (O.START, END)
    kyi = O.FK.read_kyi()
    k = kyi.add_prefix("k_").rename(columns={"k_race_id": "race_id", "k_horse_id": "horse_id"})
    h = h.merge(k, on=KEYS, how="left", validate="one_to_one")
    h.to_parquet(OUT / "horses.parquet", index=False)
    start = dt.date(1999, 1, 1)
    base = O.base_rows(h, start)
    s, b, _ = O._features(base, start, kyi)
    base.to_parquet(OUT / "base_1999.parquet", index=False)
    s.to_parquet(OUT / "S_1999.parquet", index=False)
    b.to_parquet(OUT / "B_1999.parquet", index=False)
    print(json.dumps({"sed": len(sed), "horses": len(h), "base": len(base),
                      "years": h.race_date.dt.year.value_counts().sort_index().to_dict()}, default=str))


def _strict(a, b, keys, cols):
    O.P.require(not a.duplicated(keys).any() and not b.duplicated(keys).any(), "PARITY_KEYS_NOT_UNIQUE")
    m = a[keys + cols].merge(b[keys + cols], on=keys, suffixes=("_a", "_b"))
    out = {"rows_a": len(a), "rows_b": len(b), "matched": len(m), "mismatch": {}}
    for c in cols:
        x, y = m[c + "_a"], m[c + "_b"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            eq = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            eq = (x.astype("string").fillna("<NA>") == y.astype("string").fillna("<NA>")).to_numpy()
        if (~eq).sum():
            out["mismatch"][c] = int((~eq).sum())
    return out


def parity() -> None:
    rep = {}
    new = pd.read_parquet(OUT / "horses.parquet")
    old = pd.read_parquet(O.OUT / "horses.parquet")
    cols = [c for c in old.columns if c not in KEYS and c != "file_day"]
    rep["horses_1999_2013_vs_r3"] = _strict(new[new.race_date <= "2013-12-31"], old, KEYS, cols)
    for f in ("S_1999", "B_1999"):
        a, b = pd.read_parquet(OUT / f"{f}.parquet"), pd.read_parquet(O.OUT / f"{f}.parquet")
        a = a.merge(b[KEYS], on=KEYS)
        rep[f"{f}_vs_r3_overlap"] = _strict(a, b, KEYS, [c for c in b.columns if c not in KEYS])
    ph = pd.read_parquet(O.ROOT / "artifacts/roi_loop/panel/horses.parquet")
    ph["race_date"] = pd.to_datetime(ph.race_date)
    lo, hi = "2014-01-01", "2025-12-31"
    a = new[(new.race_date >= lo) & (new.race_date <= hi)]
    b = ph[(ph.race_date >= lo) & (ph.race_date <= hi)]
    kc = [c for c in b.columns if c.startswith("k_")]
    rep["horses_2014_2025_vs_research"] = _strict(a, b, KEYS, ["horse_number", "sex", "age", "weight", "weight_diff", "odds",
                                                               "popularity", "result_status", "finish_order", "field_size",
                                                               "win_payout", "distance", "track_type", "going"] + kc)
    (OUT / "parity.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    for k, v in rep.items():
        print(k, {x: v[x] for x in ("rows_a", "rows_b", "matched")}, v["mismatch"])


if __name__ == "__main__":
    {"build": build, "parity": parity}[sys.argv[1]]()
