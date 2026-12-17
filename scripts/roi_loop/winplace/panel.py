"""単勝+複勝の過去の表(1999〜2026-11-08・1 行 = 出馬表の 1 頭。取消・除外も残す)。DB にもネットにも触れない。

  training/.venv/bin/python scripts/roi_loop/winplace/panel.py build   # → artifacts/roi_loop/winplace/panel.parquet
  training/.venv/bin/python scripts/roi_loop/winplace/panel.py check   # 充足・精算の照合 → docs/roi-loop-20261211/winplace-data-check.json

価格(判断時点ごと・単勝と複勝の下限):
  prev = KYI の基準オッズ(JRDB の予想値で、投票の価格ではない)/ t10 = SED の 10 時オッズ / tyb = TYB の直前オッズ(取得時刻つき)
  fin  = SED の確定(単勝オッズ・複勝の下限)。判断には使えない列なので、名前を必ず fin_ で始める。
精算: 払戻は HJC(公式払戻の写し)。100 円あたりの円。列は res_ で始める。SED の払戻と照合する。
check は回収率も的中率も、買い方ごとの成績も出さない(件数・充足・一致だけ)。
"""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/roi_loop"))
import old_period as O  # noqa: E402
from horseracing_scrape.jrdb.decode import split_records  # noqa: E402
from horseracing_scrape.jrdb.ids import race_id_from_key  # noqa: E402

P = O.P
OUT = ROOT / "artifacts/roi_loop/winplace"
DOC = ROOT / "docs/roi-loop-20261211/winplace-data-check.json"
START, END = dt.date(1999, 1, 1), dt.date(2026, 11, 8)
UNION = ROOT / "artifacts/roi_loop/timed/raw"  # 第 6 回の学習表と同じ保存庫(SED・KYI は 1 日 1 ファイル・11-07/08 は正式版)
JRDB = ROOT / "artifacts/jrdb"
KEYS = ["race_id", "horse_number"]


def days(kind: str):
    P.RAW = UNION if kind in ("SED", "KYI") else JRDB
    return list(P.raw_days(kind, START, END))


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _pos(x: pd.Series) -> pd.Series:
    return x.where(x > 0)


def sed() -> pd.DataFrame:
    rows = []
    for day, path in days("SED"):
        for d in P.records("SED", path):
            rid, hid = P.race_and_horse(d, day)
            if rid is None:
                continue
            n = lambda pos, size: P.number(d, pos, size)  # noqa: E731
            rows.append((rid, int(n(9, 2)), hid, pd.Timestamp(P.text(d, 19, 8)), n(67, 1), n(131, 2), n(141, 2), n(143, 1),
                         n(175, 6), n(291, 6), n(297, 6), n(303, 6), n(342, 7), n(349, 7)))
    t = pd.DataFrame(rows, columns=KEYS + ["horse_id", "race_date", "track_code", "head_count", "finish_order", "abnormal",
                                           "fin_win", "fin_place", "t10_win", "t10_place", "sed_win_pay", "sed_place_pay"])
    for c in ("fin_win", "fin_place", "t10_win", "t10_place"):
        t[c] = _pos(t[c])
    return t


def kyi() -> pd.DataFrame:
    rows = []
    for day, path in days("KYI"):
        for d in P.records("KYI", path):
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
            if rid is not None:
                rows.append((rid, int(P.number(d, 9, 2)), P.number(d, 96, 5), P.number(d, 103, 5)))
    t = pd.DataFrame(rows, columns=KEYS + ["prev_win", "prev_place"])
    t["prev_win"], t["prev_place"] = _pos(t.prev_win), _pos(t.prev_place)
    t["in_kyi"] = True
    return t


def bac() -> pd.DataFrame:
    """発走予定時刻。2025-12-13/14 だけ一部(9・10 レース)の版と全レースの版の 2 つがあるので、レース数の多い版を使い、
    重なるレースの時刻が同じことを確かめる。"""
    x = []
    for d in sorted((JRDB / "BAC").iterdir()):
        day = dt.datetime.strptime(d.name, "%Y%m%d").date()
        if not START <= day <= END:
            continue
        v = sorted((O.DY.read_bac(f, day)[["race_id", "post_min"]] for f in d.glob("BAC*.txt")), key=len)
        P.require(len(v) > 0, f"BAC_MISSING:{day}")
        for y in v[:-1]:
            m = y.merge(v[-1], on="race_id", how="left")
            P.require(len(y) < len(v[-1]) and (m.post_min_x == m.post_min_y).all(), f"BAC_VERSIONS_DIFFER:{day}")
        x.append(v[-1])
    t = pd.concat(x).drop_duplicates()
    P.require(not t.race_id.duplicated().any(), "BAC_KEYS_AMBIGUOUS")
    return t


def hjc() -> tuple[pd.DataFrame, pd.DataFrame]:
    """馬ごとの単勝・複勝の払戻と、レースごとの払戻の有無。"""
    rows, races = [], []
    for day, path in days("HJC"):
        recs, rejected, _ = split_records(path.read_bytes(), 442)
        P.require(not rejected, f"HJC_FRAMING:{path.name}")
        for _l, _r, d in recs:
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            k = {"win": 0, "place": 0}
            for kind, at, slots in (("win", 8, 3), ("place", 35, 5)):
                for i in range(slots):
                    s = at + i * 9
                    num, yen = d[s:s + 2].strip(), d[s + 2:s + 9].strip()
                    if num.isdigit() and int(num) > 0 and yen.isdigit() and int(yen) > 0:
                        rows.append((rid, int(num), kind, float(yen)))
                        k[kind] += 1
            races.append((rid, k["win"], k["place"]))
    t = pd.DataFrame(rows, columns=KEYS + ["kind", "yen"]).drop_duplicates()
    P.require(not t.duplicated(KEYS + ["kind"]).any(), "HJC_KEYS_AMBIGUOUS")
    t = t.pivot(index=KEYS, columns="kind", values="yen").reset_index().rename(columns={"win": "res_win", "place": "res_place"})
    r = pd.DataFrame(races, columns=["race_id", "hjc_win_n", "hjc_place_n"]).drop_duplicates()
    P.require(not r.race_id.duplicated().any(), "HJC_RACES_AMBIGUOUS")
    return t, r


def _tyb_rows(recs, year: int) -> list[tuple]:
    rows = []
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=year)
        if rid is None:
            continue
        num = lambda a, b: float(d[a:b]) if d[a:b].strip() else np.nan  # noqa: E731
        tk = d[84:88].strip()
        rows.append((rid, int(d[8:10]), num(72, 78), num(78, 84), d[47:48] == b"1",
                     (int(tk) // 100) * 60 + int(tk) % 100 if tk.isdigit() else np.nan))
    return rows


def tyb() -> tuple[pd.DataFrame, dict]:
    """1999〜2022 = 年度パック(archive200)・2023〜 = 日次の写し(timed_odds.py と同じ置き場・_t の別名は読まない)。"""
    packs, rows = {}, []
    for p in glob.glob(str(ROOT / "artifacts/jrdb-archive200/raw/receipts/*.json")):
        r = json.loads(Path(p).read_text())
        if r.get("kind") == "TYB" and r.get("variant") == "archive" and r.get("name", "").endswith(".zip") \
                and r.get("status") == "RAW_CAPTURED" and r.get("year", 9999) <= 2022:
            P.require(r["year"] not in packs, f"TYB_PACK_DUPLICATE:{r['year']}")
            packs[r["year"]] = r
    P.require(sorted(packs) == list(range(1999, 2023)), "TYB_PACKS_MISSING")
    for y in sorted(packs):
        raw = Path(packs[y]["raw_path"]).read_bytes()
        P.require(sha_bytes(raw) == packs[y]["raw_sha256"], f"TYB_PACK_SHA:{y}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in sorted(z.namelist()):
            if not n.upper().startswith("TYB") or "_T" in n.upper():
                continue
            got, rejected, _ = split_records(z.read(n), 126)
            P.require(not rejected, f"TYB_FRAMING:{n}")
            rows += _tyb_rows(got, y)
    for d in sorted((ROOT / "artifacts/jrdb/TYB").iterdir()):
        day = dt.datetime.strptime(d.name, "%Y%m%d").date()
        files = sorted((f for f in d.glob("TYB*.txt") if "_t" not in f.name), key=lambda f: f.stat().st_mtime)
        if files and dt.date(2023, 1, 1) <= day <= END:
            got, rejected, _ = split_records(files[-1].read_bytes(), 126)
            P.require(not rejected, f"TYB_FRAMING:{files[-1].name}")
            rows += _tyb_rows(got, day.year)
    t = pd.DataFrame(rows, columns=KEYS + ["tyb_win", "tyb_place", "tyb_cancelled", "tyb_taken_min"]).drop_duplicates()
    P.require(not t.duplicated(KEYS).any(), "TYB_KEYS_AMBIGUOUS")
    t["tyb_win"], t["tyb_place"] = _pos(t.tyb_win), _pos(t.tyb_place)
    return t, {str(y): packs[y]["raw_sha256"] for y in sorted(packs)}


def build() -> None:
    P.WINDOW = (START, END)
    OUT.mkdir(parents=True, exist_ok=True)
    s, k, b = sed(), kyi(), bac()
    P.require(not s.duplicated(KEYS).any(), "SED_KEYS_AMBIGUOUS")
    P.require(not k.duplicated(KEYS).any(), "KYI_KEYS_AMBIGUOUS")
    pay, rc = hjc()
    t, packs = tyb()
    h = s.merge(k, on=KEYS, how="outer", validate="one_to_one")
    h["in_sed"] = h.horse_id.notna()
    h["in_kyi"] = h.in_kyi.eq(True)
    h["race_date"] = h.groupby("race_id").race_date.transform("max")
    h = h.merge(t, on=KEYS, how="left", validate="one_to_one").merge(pay, on=KEYS, how="left", validate="one_to_one") \
        .merge(rc, on="race_id", how="left", validate="many_to_one").merge(b, on="race_id", how="left", validate="many_to_one")
    # 出走 = SED にあって、異常区分が取消(1)・除外(2)でない。払戻の対象でない出走馬は 0 円
    h["started"] = h.in_sed & ~h.abnormal.isin([1, 2])
    for c, n in (("res_win", "hjc_win_n"), ("res_place", "hjc_place_n")):
        h[c] = h[c].fillna(0.0).where(h[n] > 0)
    h["entered_n"] = h.groupby("race_id").horse_number.transform("size")
    h["started_n"] = h.groupby("race_id").started.transform("sum")
    h["tyb_lead"] = h.post_min - h.tyb_taken_min
    h["t10_lead"] = h.post_min - 600
    h["jump"] = h.groupby("race_id").track_code.transform("max") == 3
    h["year"] = h.race_id.str[:4].astype(int)
    h = h.sort_values(KEYS).reset_index(drop=True)
    h.to_parquet(OUT / "panel.parquet", index=False)
    (OUT / "panel.json").write_text(json.dumps({"rows": len(h), "races": int(h.race_id.nunique()), "tyb_packs": packs,
                                                "panel_sha256": sha_bytes((OUT / "panel.parquet").read_bytes()),
                                                "code_sha256": sha_bytes(Path(__file__).read_bytes())}, indent=1))
    print(json.dumps({"rows": len(h), "races": int(h.race_id.nunique()), "years": [int(h.year.min()), int(h.year.max())]}))


def check() -> None:
    h = pd.read_parquet(OUT / "panel.parquet")
    rep: dict = {"panel": json.loads((OUT / "panel.json").read_text())}
    g = h[h.started & ~h.jump]
    yr = g.groupby("year")
    cov = pd.DataFrame({c: yr[c].apply(lambda x: x.notna().mean()) for c in
                        ("prev_win", "prev_place", "t10_win", "t10_place", "tyb_win", "tyb_place", "fin_win", "fin_place",
                         "res_win", "res_place", "post_min")}).round(4)
    cov["races"] = yr.race_id.nunique()
    rep["coverage_by_year_flat_started"] = {int(y): {k: float(v) for k, v in r.items()} for y, r in cov.iterrows()}
    # 同じ時点で全頭の単勝と複勝がそろうレースの割合
    r = {}
    for tp in ("prev", "t10", "tyb"):
        ok = (g[f"{tp}_win"].notna() & g[f"{tp}_place"].notna()).groupby(g.race_id).all()
        yy = ok.groupby(ok.index.str[:4].astype(int)).mean().round(4)
        r[tp] = {int(k): float(v) for k, v in yy.items()}
    rep["races_all_prices"] = r
    tr = g.drop_duplicates("race_id")
    rep["tyb_lead_by_year"] = {int(y): [float(q) for q in x.tyb_lead.quantile([.05, .5, .95])] for y, x in tr.groupby("year")}
    rep["post_min_missing_races"] = int(tr.post_min.isna().sum())
    # 精算: HJC と SED の払戻、払戻の数と頭数の規則
    s = h[h.started & (h.hjc_win_n > 0)]
    rep["pay_hjc_vs_sed"] = {k: {"rows": len(s), "mismatch": int((s[f"res_{k}"].fillna(0) != s[f"sed_{k}_pay"].fillna(0)).sum())}
                             for k in ("win", "place")}
    rep["pay_on_not_started"] = int((~h.started & ((h.res_win > 0) | (h.res_place > 0))).sum())
    x = h.drop_duplicates("race_id")
    x = x[x.hjc_win_n > 0]
    rep["races_without_hjc_win"] = int((h.drop_duplicates("race_id").hjc_win_n.fillna(0) == 0).sum())
    tab = x.groupby([x.started_n.clip(upper=9), x.entered_n.clip(upper=9), "hjc_place_n"]).size()
    rep["place_paid_by_started_entered"] = {f"started={a},entered={b},paid={c}": int(v) for (a, b, c), v in tab.items()}
    # 取消・除外
    ns = h[~h.started]
    rep["not_started"] = {"rows": len(ns), "in_kyi": int(ns.in_kyi.sum()), "prev_price": int(ns.prev_win.notna().sum()),
                          "t10_price": int(ns.t10_win.notna().sum()), "tyb_price": int(ns.tyb_win.notna().sum()),
                          "tyb_flagged_cancel": int(ns.tyb_cancelled.eq(True).sum()),
                          "races": int(ns.race_id.nunique())}
    rep["started_without_kyi"] = int((h.started & ~h.in_kyi).sum())
    rep["races_kyi_only"] = int((~h.groupby("race_id").in_sed.any()).sum())
    # 確定の複勝の下限と的中払戻: 払戻が下限を下回らない(下限 × 100 円を 10 円単位で切り捨て)
    w = h[h.started & (h.res_place > 0) & h.fin_place.notna()]
    rep["place_pay_below_final_low"] = {"rows": len(w), "below": int((w.res_place + 1e-6 < w.fin_place * 100).sum())}
    v = h[h.started & (h.res_win > 0) & h.fin_win.notna()]
    rep["win_pay_vs_final_odds"] = {"rows": len(v), "differs": int((~np.isclose(v.res_win, v.fin_win * 100, atol=0.6)).sum())}
    # 前に作った表との一致
    tp = pd.read_parquet(ROOT / "artifacts/roi_loop/panel/timed_odds.parquet")
    tp["horse_number"] = tp.horse_number.astype(int)
    m = h.merge(tp, on=KEYS, suffixes=("", "_o"))
    rep["vs_timed_odds"] = {"rows": len(m)} | {a: int((~np.isclose(m[a], m[b], equal_nan=True)).sum()) for a, b in (
        ("t10_win", "odds_t10"), ("t10_place", "place_t10_o" if "place_t10_o" in m else "place_t10"), ("fin_place", "place_final_low"))}
    n = m[m.year >= 2023]
    rep["vs_timed_odds"] |= {a: int((~np.isclose(n[a], n[b], equal_nan=True)).sum()) for a, b in (("tyb_win", "odds_tyb"), ("tyb_place", "place_tyb"))}
    p6 = pd.read_parquet(ROOT / "artifacts/roi_loop/timed/prices_tyb.parquet")
    m = h.merge(p6, on=KEYS, suffixes=("", "_o"))
    rep["vs_r6_tyb"] = {"rows": len(m), "tyb_win": int((~np.isclose(m.tyb_win.fillna(0), m.odds_tyb.fillna(0))).sum()),
                        "lead": int((~np.isclose(m.tyb_lead, m.lead, equal_nan=True)).sum())}
    ex = pd.read_parquet(ROOT / "artifacts/roi_loop/panel/exotic.parquet")
    for k in ("win", "place"):
        e = ex[ex.bet_type == k].assign(horse_number=lambda z: z.key.astype(int))[KEYS + ["payout_yen"]]
        m = h[h.race_id.isin(ex.race_id.unique()) & h.started].merge(e, on=KEYS, how="outer", indicator=True)
        m = m[m._merge != "right_only"] if k else m
        rep[f"pay_vs_db_{k}"] = {"rows": len(m), "mismatch": int((m[f"res_{k}"].fillna(0) != m.payout_yen.fillna(0)).sum())}
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("panel",)}, ensure_ascii=False, indent=None))


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
