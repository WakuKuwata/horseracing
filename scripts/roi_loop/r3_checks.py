"""第 3 回の採点前の照合(Codex 指摘の追加分)。止める条件に当たれば例外で終わる(VOID の判断材料)。

  training/.venv/bin/python scripts/roi_loop/r3_checks.py hjc      # HJC の単勝払戻(1999〜2013)を表に
  training/.venv/bin/python scripts/roi_loop/r3_checks.py parity   # 追加の照合を parity2.json に

照合:
- 既存(old_period.parity)を厳格化: キーの一意・集合一致・列ごとの不一致件数。
- B: 差の原因の 2 レース(2008-02-03 京都 5R・7R)の芝/ダだけ DB の値に置き換えると完全一致になること(=コードは研究と同じ)。
- TYB: 2013 年を同じ読み方で作り、第 1 回の past/tyb.parquet(年度パック・DB の発走時刻)と比べる。
- 馬体重 4 列: 研究の new_info_screen.add_info(2010 年からの表)と、この表を 2010 年から切って同じ式で作ったものを 2012〜13 で比べる。
- 払戻: HJC の単勝払戻と SED の単勝払戻(研究の公式払戻と 2012〜13 で一致済み)を 1999〜2013 で比べる。
"""
from __future__ import annotations

import datetime as dt
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import old_period as O  # noqa: E402

P, FB = O.P, O.FB
OUT = O.OUT
KEYS = ["race_id", "horse_id"]


def strict(a: pd.DataFrame, b: pd.DataFrame, keys: list[str], cols: list[str]) -> dict:
    P.require(not a.duplicated(keys).any() and not b.duplicated(keys).any(), "PARITY_KEYS_NOT_UNIQUE")
    ka, kb = set(map(tuple, a[keys].to_numpy())), set(map(tuple, b[keys].to_numpy()))
    out = {"rows_a": len(a), "rows_b": len(b), "only_a": len(ka - kb), "only_b": len(kb - ka), "mismatch": {}}
    m = a[keys + cols].merge(b[keys + cols], on=keys, suffixes=("_a", "_b"))
    for c in cols:
        x, y = m[c + "_a"], m[c + "_b"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            eq = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            eq = (x.astype("string").fillna("<NA>") == y.astype("string").fillna("<NA>")).to_numpy()
        out["mismatch"][c] = int((~eq).sum())
    return out


def hjc() -> None:
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key

    rows = []
    for day, path in P.raw_days("HJC", dt.date(1999, 1, 1), dt.date(2013, 12, 31)):
        recs, rejected, _ = split_records(path.read_bytes(), 442)
        P.require(not rejected, f"HJC_FRAMING:{path.name}")
        for _l, _r, d in recs:
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            for i in range(3):
                s = 8 + i * 9
                num, yen = d[s:s + 2].strip(), d[s + 2:s + 9].strip()
                if num.isdigit() and int(num) > 0 and yen.isdigit():
                    rows.append((rid, int(num), float(yen)))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "win_payout_hjc"]).drop_duplicates()
    P.require(not t.duplicated(["race_id", "horse_number"]).any(), "HJC_KEYS_AMBIGUOUS")
    t.to_parquet(OUT / "hjc_win.parquet", index=False)
    print({"rows": len(t), "races": t.race_id.nunique()})


def parity() -> None:
    import new_info_screen as NS
    import new_info_study as N
    import past_r3 as R

    rep = {}
    lo, hi = "2012-01-01", "2013-12-31"
    # 既存の照合を厳格に
    h = pd.read_parquet(OUT / "horses.parquet")
    h = h[(h.race_date >= lo) & (h.race_date <= hi)]
    ph = pd.read_parquet(O.ROOT / "artifacts/roi_loop/panel/horses.parquet")
    ph["race_date"] = pd.to_datetime(ph.race_date)
    ph = ph[(ph.race_date >= lo) & (ph.race_date <= hi)]
    kcols = [c for c in ph.columns if c.startswith("k_")]
    rep["horses"] = strict(h, ph, KEYS, ["horse_number", "sex", "age", "weight", "weight_diff", "odds", "popularity",
                                         "result_status", "finish_order", "field_size", "win_payout", "distance",
                                         "track_type", "going"] + kcols)
    r = pd.read_parquet(O.ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet", columns=FB.BASE_COLUMNS)
    r["race_date"] = pd.to_datetime(r.race_date).dt.strftime("%Y-%m-%d")
    r7 = r[r.race_date <= hi]
    b7 = pd.read_parquet(OUT / "base_2007.parquet")
    rep["base_2007_2013"] = strict(b7, r7, KEYS, [c for c in FB.BASE_COLUMNS if c not in KEYS])
    s = pd.read_parquet(OUT / "S_2007.parquet")
    st = pd.read_parquet(O.ROOT / "artifacts/jrdb-loop-probe197/features/S.parquet")
    sel = b7[(b7.race_date >= lo)][KEYS]
    rep["S"] = strict(s.merge(sel, on=KEYS), st.merge(sel, on=KEYS), KEYS, [c for c in st.columns if c not in KEYS])
    # B: 2 レースの芝/ダを DB の値にすると完全一致
    fixed = b7.copy()
    two = fixed.race_id.isin(["200808020205", "200808020207"])
    rep["B_patched_rows"] = int(two.sum())
    fixed.loc[two, "track_type"] = "芝"
    P.WINDOW = (O.START, dt.date(2026, 11, 8))
    ukc, _ = FB.read_ukc()
    bp, _ = FB.build(fixed[FB.BASE_COLUMNS], ukc)
    bt = pd.read_parquet(O.ROOT / "artifacts/jrdb-loop-probe197/features/B.parquet")
    rep["B_with_db_track"] = strict(bp.merge(sel, on=KEYS), bt.merge(sel, on=KEYS), KEYS, [c for c in bt.columns if c not in KEYS])
    # TYB 2013(同じ読み方)と第 1 回
    saved = R.LAST
    R.LAST = 2013
    try:
        tmp = R.OUT
        R.OUT = OUT / "r3_parity_tmp"
        R.tyb()
        t13 = pd.read_parquet(R.OUT / "tyb.parquet")
    finally:
        R.OUT, R.LAST = tmp, saved
    t13 = t13[t13.race_id.str[:4] == "2013"]
    t1 = pd.read_parquet(O.ROOT / "artifacts/roi_loop/past/tyb.parquet")
    t1 = t1[t1.race_id.str[:4] == "2013"]
    rep["tyb_2013"] = strict(t13, t1, ["race_id", "horse_number"], ["odds_tyb", "tyb_cancelled", "taken_min", "post_min", "lead"])
    # 馬体重 4 列(研究の式・2010 年からの表)
    hn, _g = N.load()
    hn = NS.add_info(hn)
    hn = hn[(hn.race_date >= lo) & (hn.race_date <= hi)]
    ho, _ = R.load()  # 1999 年から
    ho10 = pd.read_parquet(OUT / "horses.parquet")
    ho10 = ho10[(ho10.race_date >= "2010-01-01") & (ho10.race_date <= "2013-12-31") & (ho10.odds > 0)]
    n_all = ho10.groupby("race_id").horse_id.transform("size")
    wins = (ho10.win_payout > 0).groupby(ho10.race_id).transform("sum")
    ho10 = ho10[(wins >= 1) & (n_all >= 5)].copy()
    ho10["weight"] = ho10.weight.where(ho10.weight.between(300, 700))
    o = ho10.sort_values(["horse_id", "race_date", "race_id"])
    prior = o.groupby("horse_id").weight.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    ho10["w_dev5"] = ho10.weight - prior.reindex(ho10.index)
    ho10["w_rate"] = ho10.weight_diff / (ho10.weight - ho10.weight_diff)
    ho10 = ho10[(ho10.race_date >= lo)]
    rep["W_2012_2013"] = strict(ho10, hn, KEYS, R.W)
    # 払戻: HJC と SED
    hj = pd.read_parquet(OUT / "hjc_win.parquet")
    allh = pd.read_parquet(OUT / "horses.parquet", columns=["race_id", "horse_number", "win_payout", "race_date"])
    allh["horse_number"] = allh.horse_number.astype(int)
    m = allh.merge(hj, on=["race_id", "horse_number"], how="left")
    m["win_payout_hjc"] = m.win_payout_hjc.fillna(0.0)
    diff = m[~np.isclose(m.win_payout, m.win_payout_hjc)]
    rep["payout_hjc_vs_sed"] = {"rows": len(m), "mismatch": len(diff),
                                "mismatch_by_year": diff.race_date.dt.year.value_counts().sort_index().to_dict(),
                                "races_with_hjc": int(hj.race_id.nunique())}
    (OUT / "parity2.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    for k, v in rep.items():
        if isinstance(v, dict) and "mismatch" in v and isinstance(v["mismatch"], dict):
            print(k, {x: v[x] for x in ("rows_a", "rows_b", "only_a", "only_b")}, {c: n for c, n in v["mismatch"].items() if n})
        else:
            print(k, v)


if __name__ == "__main__":
    {"hjc": hjc, "parity": parity}[sys.argv[1]]()
