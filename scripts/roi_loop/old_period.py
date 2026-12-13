"""第 3 回(旧期間 2003〜2009)の表を、研究用の生ファイル(artifacts/jrdb/<種別>/<日>/)から作る。DB にもネットにも触れない。

  training/.venv/bin/python scripts/roi_loop/old_period.py build    # 1999〜2013 の表と特徴を作る
  training/.venv/bin/python scripts/roi_loop/old_period.py parity   # 2012〜2013 で研究の表・特徴と照合(採点の前提)

定義は研究の経路をそのまま使う:
- 馬行と払戻 = build_panel.py(DB の races / race_horses / race_results / official_win_payouts)を SED から同じ語彙で作る。
- 基準行 = 192 の rows(market_ev.build_features の平地・出走)のうち S・B が使う列を同じ式で作る。
- K(k_* = KYI の生値)・S(SED 過去走 lag7)・B(血統 lag7)は 197 の関数をそのまま呼ぶ(履歴の開始年だけ変える)。
照合では、研究の履歴が 2007 年から始まるので同じ開始年で作って比べる。本番の旧期間は 1999 年から。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_info_study  # noqa: E402,F401  (scrape / training のパスを通す)
from horseracing_scrape.jrdb.normalize import going_from_code, sex_from_code, track_from_code  # noqa: E402
from scripts.jrdb_loop_probe197 import common as P  # noqa: E402
from scripts.jrdb_loop_probe197 import features_b as FB  # noqa: E402
from scripts.jrdb_loop_probe197 import features_k as FK  # noqa: E402
from scripts.jrdb_loop_probe197 import features_s as FS  # noqa: E402
from scripts.roi_loop.forward import daily as DY  # noqa: E402  (研究の土台とビット一致を確認済みの SED → 土台行)

_raw_days = P.raw_days


def _raw_days_now(kind, start=None, end=None):
    """197 の raw_days は既定の期間を定義時に固定するので、呼ぶ時点の P.WINDOW を使うように包む。"""
    return _raw_days(kind, P.WINDOW[0] if start is None else start, P.WINDOW[1] if end is None else end)


P.raw_days = _raw_days_now
OUT = ROOT / "artifacts/roi_loop/old_period"
START, END = dt.date(1999, 1, 1), dt.date(2013, 12, 31)
STATUS = {0: "finished", 3: "stopped", 4: "disqualified", 5: "finished", 6: "finished"}  # 1 取消・2 除外 = 出走せず


def _signed(data, pos, size):
    raw = data[pos - 1: pos - 1 + size].decode("ascii", errors="replace").replace(" ", "")
    try:
        return float(raw) if raw not in ("", "+", "-") else np.nan
    except ValueError:
        return np.nan


def read_sed() -> pd.DataFrame:
    rows = []
    for day, path in P.raw_days("SED", START, END):
        for data in P.records("SED", path):
            rid, hid = P.race_and_horse(data, day)
            if rid is None:
                continue
            n = lambda pos, size: P.number(data, pos, size)  # noqa: E731
            ymd = P.text(data, 19, 8)
            rows.append({
                "race_id": rid, "horse_id": hid, "file_day": day,
                "race_date": pd.Timestamp(ymd) if ymd.isdigit() else pd.NaT,
                "horse_number": n(9, 2), "distance": n(63, 4), "track_code": n(67, 1), "going_code": n(70, 2),
                "head_count": n(131, 2), "finish_order": n(141, 2), "abnormal": n(143, 1),
                "odds": n(175, 6), "popularity": n(181, 2), "weight": n(333, 3), "weight_diff": _signed(data, 336, 3),
                "win_payout_sed": n(342, 7), "post_hhmm": n(371, 4),
            })
    sed = pd.DataFrame(rows)
    P.require(not sed.duplicated(["race_id", "horse_id"]).any(), "SED_KEYS_AMBIGUOUS")
    return sed


def read_ukc_static() -> pd.DataFrame:
    """性別の記録をすべて(馬・ファイル日)。レース時点の性別は、その日以前で最後の記録(騸馬は後で変わる)。"""
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
    rows = []
    for day, path in P.raw_days("UKC", START, END):
        for data in P.records("UKC", path):
            blood = P.text(data, 1, 8)
            if not blood.isdigit() or len(blood) != 8:
                continue
            rows.append({"horse_id": horse_id_from_blood_no(blood, race_year=day.year), "_d": pd.Timestamp(day),
                         "sex_code": P.number(data, 45, 1)})
    return pd.DataFrame(rows).drop_duplicates(["horse_id", "_d"], keep="last")


def horses(sed: pd.DataFrame, ukc: pd.DataFrame) -> pd.DataFrame:
    """build_panel の horses.parquet と同じ意味の馬行(出走馬だけ・障害を含む)。"""
    h = sed[~sed.abnormal.isin([1, 2])].copy()
    h["entry_status"] = "started"
    h["result_status"] = h.abnormal.map(STATUS)
    h["track_type"] = [track_from_code(int(c)) if c == c else None for c in h.track_code]
    h["going"] = [going_from_code(int(c)) if c == c else None for c in h.going_code]
    P.require(h.race_date.notna().all(), "SED_RACE_DATE_MISSING")
    h = h.sort_values("race_date")
    h["race_date"] = h.race_date.astype("datetime64[ns]")
    u = ukc.assign(_d=ukc._d.astype("datetime64[ns]")).sort_values("_d")
    h = pd.merge_asof(h, u, left_on="race_date", right_on="_d", by="horse_id", direction="backward")
    h["sex"] = [sex_from_code(int(c)) if c == c else None for c in h.sex_code]
    h["age"] = DY.age_from_id(h.horse_id, h.race_date.dt.year)
    h["finish_order"] = h.finish_order.where(h.result_status.eq("finished"))
    h["win_payout"] = h.win_payout_sed.fillna(0.0).where(h.result_status.eq("finished") & h.finish_order.eq(1), 0.0)
    h["field_size"] = h.groupby("race_id").horse_id.transform("size")
    return h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def base_rows(h: pd.DataFrame, hist_start: dt.date) -> pd.DataFrame:
    """192 rows の S・B 用の列(平地・出走)。forward/daily.py の同じ関数で作る。履歴(career_starts)は hist_start から。"""
    sed = DY.read_sed_facts(list(P.raw_days("SED", hist_start, END)))
    b = DY.history_rows_from_sed(sed, pd.DataFrame({"horse_id": pd.Series(dtype=str)}), None)
    return b.sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def _features(base: pd.DataFrame, hist_start: dt.date, kyi: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    P.WINDOW = (hist_start, END)
    s, _ = FS.build(base[P.KEYS + ["race_date"]], FS.read_sed())
    P.WINDOW = (START, dt.date(2026, 11, 8))  # 血統名は保存されたすべての UKC の最後の記録(研究と同じ)
    ukc, _ = FB.read_ukc()
    b, _ = FB.build(base[FB.BASE_COLUMNS], ukc)
    return s, b, kyi


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sed = read_sed()
    sed.to_parquet(OUT / "sed.parquet", index=False)
    ukc = read_ukc_static()
    h = horses(sed, ukc)
    P.WINDOW = (START, END)
    kyi = FK.read_kyi()
    kyi.to_parquet(OUT / "kyi_raw.parquet", index=False)
    k = kyi.add_prefix("k_").rename(columns={"k_race_id": "race_id", "k_horse_id": "horse_id"})
    h = h.merge(k, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    h.to_parquet(OUT / "horses.parquet", index=False)
    for start in (dt.date(1999, 1, 1), dt.date(2007, 1, 1)):
        base = base_rows(h, start)
        s, b, _ = _features(base, start, kyi)
        tag = start.year
        base.to_parquet(OUT / f"base_{tag}.parquet", index=False)
        s.to_parquet(OUT / f"S_{tag}.parquet", index=False)
        b.to_parquet(OUT / f"B_{tag}.parquet", index=False)
        print(tag, len(base), flush=True)
    print(json.dumps({"sed": len(sed), "horses": len(h), "kyi": len(kyi),
                      "years": h.race_date.dt.year.value_counts().sort_index().to_dict()}, default=str))


def _cmp(a: pd.DataFrame, b: pd.DataFrame, keys: list[str], cols: list[str]) -> dict:
    m = a[keys + cols].merge(b[keys + cols], on=keys, how="inner", suffixes=("_a", "_b"))
    out = {"rows_a": len(a), "rows_b": len(b), "matched": len(m), "cols": {}}
    for c in cols:
        x, y = m[c + "_a"], m[c + "_b"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            eq = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            eq = (x.astype("string").fillna("<NA>") == y.astype("string").fillna("<NA>")).to_numpy()
        out["cols"][c] = round(float(eq.mean()), 6)
    return out


def parity() -> None:
    lo, hi = "2012-01-01", "2013-12-31"
    rep = {}
    h = pd.read_parquet(OUT / "horses.parquet")
    h = h[(h.race_date >= lo) & (h.race_date <= hi)]
    ph = pd.read_parquet(ROOT / "artifacts/roi_loop/panel/horses.parquet")
    ph["race_date"] = pd.to_datetime(ph.race_date)
    ph = ph[(ph.race_date >= lo) & (ph.race_date <= hi)]
    kcols = [c for c in ph.columns if c.startswith("k_")]
    rep["horses"] = _cmp(h, ph, ["race_id", "horse_id"],
                         ["horse_number", "sex", "age", "weight", "weight_diff", "odds", "popularity", "result_status",
                          "finish_order", "field_size", "win_payout", "distance", "track_type", "going"] + kcols)
    r = pd.read_parquet(ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet", columns=FB.BASE_COLUMNS)
    r["race_date"] = pd.to_datetime(r.race_date).dt.strftime("%Y-%m-%d")
    r = r[(r.race_date >= lo) & (r.race_date <= hi)]
    b7 = pd.read_parquet(OUT / "base_2007.parquet")
    b7 = b7[(b7.race_date >= lo) & (b7.race_date <= hi)]
    rep["base"] = _cmp(b7, r, P.KEYS, [c for c in FB.BASE_COLUMNS if c not in P.KEYS])
    for name, mine, theirs in (("S", "S_2007", "S"), ("B", "B_2007", "B")):
        a = pd.read_parquet(OUT / f"{mine}.parquet").merge(b7[P.KEYS], on=P.KEYS)
        t = pd.read_parquet(ROOT / f"artifacts/jrdb-loop-probe197/features/{theirs}.parquet").merge(r[P.KEYS], on=P.KEYS)
        rep[name] = _cmp(a, t, P.KEYS, [c for c in t.columns if c not in P.KEYS])
    (OUT / "parity.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for k, v in rep.items():
        bad = {c: x for c, x in v["cols"].items() if x < 0.999}
        print(k, {"rows_a": v["rows_a"], "rows_b": v["rows_b"], "matched": v["matched"]}, "cols<0.999:", bad)


if __name__ == "__main__":
    {"build": build, "parity": parity}[sys.argv[1]]()
