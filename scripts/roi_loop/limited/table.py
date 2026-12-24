"""limited-v1 の学習表(1999〜予測年の前年末・第 3 回と同じ作り方)。old_period.py は第 3 回の追補で sha を固定したので編集せず、定数だけ差し替える。

  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py build [年] [--root 置き場] [--raw 合成保存庫]
  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py pedigree [年] [--root 置き場] [--raw 合成保存庫]
  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py parity    # 2026 年の表: 1999〜2013 は第 3 回の表と、2014〜2025 は研究の表と照合
  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/table.py parity_prev 2027 [--root 置き場]   # 前の年の表と重なる行を照合

年は予測年(既定 2026)。年ごとの場所は years.py。2027 年以降は研究の保存庫の後(2026-11-09〜)の生データが要るので、
raw_union.py で作った合成保存庫(1 種 1 日 1 ファイル)を --raw で渡す。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import years as Y  # noqa: E402

OUT = Y.staged(Y.FIRST).table  # 2026 年の表(live.py・freeze.py の既定)
END = Y.staged(Y.FIRST).table_end
KEYS = ["race_id", "horse_id"]
_READ_UKC = O.FB.read_ukc


def _use(b: Y.Bundle, raw: Path | None) -> None:
    """old_period の定数をこの年の束に向ける。血統名の UKC の窓は old_period._features の中で 2026-11-08 に固定されて
    いるので、FB.read_ukc を包んで束の窓(2026 年の束は同じ 11-08)に差し替える。"""
    global OUT, END
    OUT, END = b.table, b.table_end
    O.OUT, O.END = b.table, b.table_end
    if raw is not None:
        O.P.RAW = raw
    def read_ukc():
        saved = O.P.WINDOW
        O.P.WINDOW = (saved[0], b.ukc_window_end)
        try:
            ukc, info = _READ_UKC()
        finally:
            O.P.WINDOW = saved
        return (ukc if b.year == Y.FIRST else keep_names(ukc, Y.staged(b.year - 1))), info
    O.FB.read_ukc = read_ukc


def keep_names(ukc: pd.DataFrame, prev: Y.Bundle) -> pd.DataFrame:
    """前の年の血統表にいる馬は、その年に使った名前のままにする(後の UKC で父の表記が直ると、過去の行の産駒の集計が
    変わり、前の年の表との照合が通らない。2026-12-13 の UKC で 1 頭。specs/233)。新しい馬だけ今の UKC から足す。"""
    old = pd.read_parquet(prev.pedigree)
    O.P.require(list(old.columns) == list(ukc.columns) and old.horse_id.isin(ukc.horse_id).all(), "PEDIGREE_PREV_DIFFERS")
    new = ukc.set_index("horse_id")
    new.loc[old.horse_id] = old.set_index("horse_id").to_numpy()
    return new.reset_index()[list(ukc.columns)]


def build(b: Y.Bundle | None = None, raw: Path | None = None) -> None:
    b = b or Y.staged(Y.FIRST)
    _use(b, raw)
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


def pedigree(b: Y.Bundle | None = None, raw: Path | None = None) -> None:
    """推論の血統表(1999 年からの UKC の最後の記録・窓は束の ukc_window_end まで)。学習の B と同じ読み方。
    2026 年の束は 12/13 に同じ手順(窓 1999-01-01〜2026-11-08)で作った。"""
    b = b or Y.staged(Y.FIRST)
    _use(b, raw)
    O.P.WINDOW = (dt.date(1999, 1, 1), b.ukc_window_end)
    ukc, _ = O.FB.read_ukc()  # _use が束の窓と名前の扱いを入れたもの
    b.table.mkdir(parents=True, exist_ok=True)
    ukc.to_parquet(b.pedigree, index=False)
    print(json.dumps({"pedigree": len(ukc), "window_end": str(b.ukc_window_end)}))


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


def parity_prev(b: Y.Bundle, prev: Y.Bundle | None = None) -> dict:
    """新しい年の表を前の年の表と照合する。重なる期間(〜前の年の表の最後の日)の行は、血統名の窓を延ばした B の列を除いて
    すべて一致するはず(同じ生データ・同じ関数)。B は血統名が後で変わった馬だけ違ってよい(件数を記録する)。"""
    prev = prev or Y.staged(b.year - 1)
    rep = {"new": str(b.table), "prev": str(prev.table), "prev_end": str(prev.table_end)}
    for f in ("horses", "S_1999", "B_1999", "base_1999"):
        a, p = pd.read_parquet(b.table / f"{f}.parquet"), pd.read_parquet(prev.table / f"{f}.parquet")
        if "race_date" in p.columns:
            a = a[pd.to_datetime(a.race_date) <= pd.Timestamp(prev.table_end)]
        keys = KEYS if f != "base_1999" else KEYS
        a = a[a.set_index(keys).index.isin(p.set_index(keys).index)] if f in ("S_1999", "B_1999") else a
        r = _strict(a, p, keys, [c for c in p.columns if c not in keys and c != "file_day"])
        r["only_new"] = int(len(a) - r["matched"])
        rep[f] = r
    (b.table / "parity_prev.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    for k, v in rep.items():
        if isinstance(v, dict):
            print(k, {x: v[x] for x in ("rows_a", "rows_b", "matched", "only_new")}, v["mismatch"])
    return rep


def _args(argv: list[str]) -> tuple[Y.Bundle, Path | None]:
    year = int(argv[0]) if argv and argv[0].isdigit() else Y.FIRST
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else Y.ROOT
    raw = Path(argv[argv.index("--raw") + 1]) if "--raw" in argv else None
    return Y.staged(year, root), raw


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "parity":
        parity()
    elif cmd == "parity_prev":
        parity_prev(_args(rest)[0])
    else:
        {"build": build, "pedigree": pedigree}[cmd](*_args(rest))
