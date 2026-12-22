"""診断: JOA(JRDB 情報データ)で、初出走の馬の見分けと予測と市場の差が詰まるか(2026-12-20 用意・12-21 の取得の後に走らせる)。

    live/.venv/bin/python scripts/roi_loop/joa_study.py raw       # 保管庫の年度パック 2009〜2025 を読む(通信なし)
    live/.venv/bin/python scripts/roi_loop/joa_study.py features  # 1 頭 1 行(2019〜2025 年の研究の行に合わせる)・ファイルの時刻も見る
    live/.venv/bin/python scripts/roi_loop/joa_study.py lift      # debut_study と同じ線形の補正で、初出走の馬だけ / 全馬に足す

- 仕様: https://jrdb.com/program/Jo/Jodata_doc2.txt(最終改訂 2026.10.04・1 行 116 バイト・前日 19 時ごろ公開)。
- 使う列: CID 調教素点・CID 厩舎素点・CID 素点・CID・LS 指数・LS 評価(A/B/C)・EM・厩舎 BB 印と ◎ の単勝回収率・連対率・騎手 BB 印と同じ 2 つ。
  基準オッズ・基準複勝オッズは土台の K に同じ値があるので使わない。
- 年度パックは作り直しの恐れがある(CYB と同じ)ので、ファイルの時刻を年ごとに数えて報告する。
- 期間は既読の 2019〜2025 年(2026 年は年度パックが無い)。採否には使わない。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/roi_loop/joa_study"
FIELDS = {"key": (1, 8), "horse_number": (9, 2), "blood": (11, 8), "kijun_odds": (55, 5), "kijun_place_odds": (60, 5),
          "cid_chokyo": (65, 5), "cid_kyusha": (70, 5), "cid_soten": (75, 5), "cid": (80, 3), "ls_index": (83, 5),
          "ls_eval": (88, 1), "em": (89, 1), "kyusha_bb_mark": (90, 1), "kyusha_bb_win_ret": (91, 5), "kyusha_bb_rentai": (96, 5),
          "kishu_bb_mark": (101, 1), "kishu_bb_win_ret": (102, 5), "kishu_bb_rentai": (107, 5)}
NUM = ["cid_chokyo", "cid_kyusha", "cid_soten", "cid", "ls_index", "kyusha_bb_mark", "kyusha_bb_win_ret", "kyusha_bb_rentai",
       "kishu_bb_mark", "kishu_bb_win_ret", "kishu_bb_rentai"]
COLS = ["joa_" + c for c in NUM + ["ls_eval", "em"]]


def raw() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.jrdb_untested220 import raw as J
    J.LAYOUTS["JOA"] = (114, FIELDS)
    frame, packs = J.read_kind("JOA", range(2009, 2026))
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "raw.parquet", index=False)
    m = frame.drop_duplicates("member").copy()
    m["lag_h"] = (pd.to_datetime(m.member_time) - pd.to_datetime(m.file_day)).dt.total_seconds() / 3600
    by = m.groupby("pack_year").agg(members=("member", "size"), timely=("lag_h", lambda s: int(s.between(-30, -1).sum())),
                                    lag_median_h=("lag_h", "median"))
    print(json.dumps({"rows": len(frame), "packs": [(p["year"], p.get("members"), p.get("missing")) for p in packs]}))
    print(by.to_string())
    (OUT / "raw-summary.json").write_text(by.reset_index().to_json(orient="records", force_ascii=False) + "\n")


def features() -> None:
    sys.path.insert(0, str(ROOT / "scrape/src"))
    from horseracing_scrape.jrdb.ids import race_id_from_key
    f = pd.read_parquet(OUT / "raw.parquet")
    f["race_id"] = [race_id_from_key(k, file_year=d.year) for k, d in zip(f.key, f.file_day, strict=True)]
    f["horse_number"] = pd.to_numeric(f.horse_number, errors="coerce")
    f = f.dropna(subset=["race_id", "horse_number"])
    f["horse_number"] = f.horse_number.astype(int)
    late = (pd.to_datetime(f.member_time) >= pd.to_datetime(f.file_day) - pd.Timedelta(hours=1))
    f = f[~late]  # 前日 23:00 以降の時刻のファイル(作り直し・遅れ)は使わない
    f = f.sort_values(["file_day", "member"]).drop_duplicates(["race_id", "horse_number"], keep="last")
    out = f[["race_id", "horse_number"]].copy()
    for c in NUM:
        t = f[c].str.strip()
        out["joa_" + c] = pd.to_numeric(t.where(t.ne("")), errors="coerce")
    out.loc[out.joa_ls_index.eq(0.0), "joa_ls_index"] = np.nan  # 7 割が 0.0 = 値なし(結果を見る前に決めた・12-21)
    out["joa_ls_eval"] = f.ls_eval.str.strip().map({"A": 3.0, "B": 2.0, "C": 1.0})
    out["joa_em"] = f.em.str.strip().eq("1").astype(float)
    out.to_parquet(OUT / "features.parquet", index=False)
    print(json.dumps({"rows": len(out), "late_rows_dropped": int(late.sum()),
                      "nonnull": {c: round(float(out[c].notna().mean()), 3) for c in COLS}}))


def lift() -> None:
    sys.path.insert(0, str(ROOT / "scripts/roi_loop"))
    import debut_study as S
    d, _ = S._data()
    j = pd.read_parquet(OUT / "features.parquet")
    d = d.merge(j, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    d = d[d.race_date.dt.year <= 2025]
    ok = d.win.groupby(d.race_id).transform("sum").eq(1)
    d = d[ok].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    d["half"] = d.race_date.dt.year.astype(str) + np.where(d.race_date.dt.month <= 6, "-1", "-2")
    halves = sorted(d.half.unique())
    race, win, base = d.race_id.to_numpy(), d.win.astype(float).to_numpy(), d.log_p.to_numpy()
    rid = pd.unique(race)
    first = d.groupby("race_id").head(1).set_index("race_id").reindex(rid)
    scored = first.half.isin(halves[2:]).to_numpy()
    shinba = scored & first.joken_code.eq("A1").to_numpy()
    debut_race = scored & d.debut.groupby(d.race_id).any().reindex(rid).to_numpy()
    ref = S._nll(base, race, win)

    def design(cols: list[str], only_debut: bool) -> np.ndarray:
        mask = d.debut if only_debut else pd.Series(True, index=d.index)
        parts = [d.debut.astype(float).to_numpy()[:, None]] if only_debut else []
        for c in cols:
            v = d[c].astype(float)
            z = ((v - v[mask].mean()) / v[mask].std()).where(mask, 0.0)
            parts.append(z.fillna(0.0).to_numpy()[:, None])
            parts.append((mask & v.isna()).astype(float).to_numpy()[:, None])
        return np.hstack(parts)

    def run(X: np.ndarray) -> np.ndarray:
        add = np.zeros(len(d))
        for h in halves[2:]:
            tr, te = (d.half < h).to_numpy(), (d.half == h).to_numpy()
            add[te] = X[te] @ S._clogit(X[tr], base[tr], race[tr], win[tr])
        return S._nll(base + add, race, win) - ref

    sire = ["sire_win_index", "sire_q_index"]
    for c in sire:
        d[c] = np.log(d[c].astype(float))
    cid, ls, bb = COLS[:4], ["joa_ls_index", "joa_ls_eval", "joa_em"], COLS[5:11]
    arms = {("debut", "joa"): (COLS, True), ("debut", "cid"): (cid, True), ("debut", "ls_em"): (ls, True), ("debut", "bb"): (bb, True),
            ("debut", "sire"): (sire, True), ("debut", "sire+joa"): (sire + COLS, True),
            ("all", "joa"): (COLS, False), ("all", "cid"): (cid, False), ("all", "ls_em"): (ls, False), ("all", "bb"): (bb, False)}
    rep = {"coverage_debut": {c: round(float(d.loc[d.debut, c].notna().mean()), 3) for c in COLS}, "arms": {}}
    for (who, name), (cols, only) in arms.items():
        dif = pd.Series(run(design(cols, only)), index=rid)
        hs = first.half.to_numpy()
        r = {"shinba": float(dif[shinba].mean()), "races_with_debut": float(dif[debut_race].mean()), "all": float(dif[scored].mean()),
             "halves_better_shinba": int(sum(dif[shinba & (hs == h)].mean() < 0 for h in halves[2:])),
             "halves_better_all": int(sum(dif[scored & (hs == h)].mean() < 0 for h in halves[2:])), "halves": len(halves) - 2}
        rep["arms"][f"{who}:{name}"] = r
        print(who, name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    m = shinba
    rep["reference_shinba"] = {t: float((S._nll(d[f"log_q_{t}"].to_numpy(), race, win) - ref)[m].mean()) for t in ("tyb", "fin")}
    print(json.dumps(rep["reference_shinba"]))
    (OUT / "lift.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    {"raw": raw, "features": features, "lift": lift}[sys.argv[1]]()
