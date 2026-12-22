"""診断: 安定予測(S+K 入りの土台・オッズなし)と確定の市場が大きく食い違う馬は、どんな条件の馬か(2026-12-20)。

    live/.venv/bin/python scripts/roi_loop/gap_conditions.py frame    # 行を作る(market_gap.frame + 条件の列)
    live/.venv/bin/python scripts/roi_loop/gap_conditions.py tables   # 条件ごとの集計(JSON と表)

- 期間は既読の 2019〜2026 年(34 万頭)。記述の診断で、採否には使わない。
- r = 予測の 1 着の確率 ÷ 確定の市場の確率。「高く見すぎ」= r >= 2、「低く見すぎ」= r <= 0.5。
- 条件ごとに、(1) その条件の馬のうち食い違いが大きい馬の割合、(2) その馬たちの 予測の見込みの勝ち数・市場の見込み・実際 を出す。
- 予測は scripts/stable_base2007/market_gap.py の frame()(開発の予測 jrdb_sk-v1・その時点より前だけで学習)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/roi_loop/gap_conditions"
ROWS = ROOT / "artifacts/stable-base2007/develop/rows-v1/rows.parquet"
MARKS = ROOT / "artifacts/roi_loop/panel/tyb_marks_long.parquet"
HI, LO = 2.0, 0.5


def frame() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.stable_base2007 import market_gap as G
    d = G.frame().copy()
    d = d[d.log_q_fin.notna()].reset_index(drop=True)
    d["p"], d["q"] = np.exp(d.log_p), np.exp(d.log_q_fin)
    d["r"] = d.p / d.q
    # 人の成績(前の年の 1 着の数の順位)と、前走からの乗り替わり。2007 年からの土台の表で数える。
    h = pd.read_parquet(ROWS, columns=["race_date", "race_id", "horse_id", "jockey_id", "trainer_id", "win"])
    h["year"] = h.race_date.str[:4].astype(int)
    d["year"] = d.race_date.str[:4].astype(int)
    for who in ("jockey", "trainer"):
        w = h.groupby([f"{who}_id", "year"]).win.sum().rename("wins").reset_index()
        w[f"{who}_rank"] = w.groupby("year").wins.rank(ascending=False, method="min")
        w["year"] += 1  # 前の年の順位を、その年の馬に付ける
        d = d.merge(w[[f"{who}_id", "year", f"{who}_rank"]], on=[f"{who}_id", "year"], how="left", validate="many_to_one")
        if who == "jockey":
            jr = w[["jockey_id", "year", "jockey_rank"]]
    h = h.sort_values(["horse_id", "race_date", "race_id"])
    h["prev_jockey"] = h.groupby("horse_id").jockey_id.shift(1)
    h["career"] = h.groupby("horse_id").cumcount()  # 2007 年からの出走の数(この走の前まで)
    d = d.merge(h[["race_id", "horse_id", "prev_jockey", "career"]], on=["race_id", "horse_id"], how="left", validate="one_to_one")
    d = d.merge(jr.rename(columns={"jockey_id": "prev_jockey", "jockey_rank": "prev_jockey_rank"}), on=["prev_jockey", "year"], how="left",
                validate="many_to_one")
    m = pd.read_parquet(MARKS, columns=["race_id", "horse_number", "lead_min", "paddock_index", "weight_diff", "paddock_mark",
                                        "kehai_code", "batai_code"])
    m = m.sort_values("lead_min").drop_duplicates(["race_id", "horse_number"], keep="first")  # いちばん発走に近い版
    d = d.merge(m, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "frame.parquet", index=False)
    print(json.dumps({"rows": len(d), "races": int(d.race_id.nunique()), "tyb_rows": int(d.lead_min.notna().sum())}))


def cut(s, edges, labels):
    return pd.cut(s, edges, labels=labels, right=True).astype(object)


def conditions(d: pd.DataFrame) -> dict[str, pd.Series]:
    c = {}
    joken = {"A1": "1 新馬", "A3": "2 未勝利", "05": "3 1 勝クラス", "10": "4 2 勝クラス", "16": "5 3 勝クラス", "OP": "6 オープン"}
    c["クラス"] = d.joken_code.map(joken)
    c["芝・ダート"] = d.track_code.map({1: "芝", 2: "ダート"})
    c["距離"] = cut(d.distance, [0, 1300, 1700, 2100, 9999], ["1 〜1300m", "2 1400〜1700m", "3 1800〜2100m", "4 2200m〜"])
    c["頭数"] = cut(d.field_size, [0, 9, 13, 99], ["1 〜9 頭", "2 10〜13 頭", "3 14 頭〜"])
    c["年齢"] = cut(d.age, [0, 2, 3, 4, 5, 99], ["2 歳", "3 歳", "4 歳", "5 歳", "6 歳〜"])
    c["性"] = d.sex_code.map({1: "牡", 2: "牝", 3: "セン"})
    rest = cut(d.previous_days_ago, [0, 14, 35, 63, 119, 239, 99999],
               ["1 連闘〜中 1 週", "2 中 2〜4 週", "3 中 5〜8 週", "4 2〜4 か月", "5 4〜8 か月", "6 8 か月〜"])
    c["前走からの間隔"] = rest.where(d.previous_days_ago.notna(), "0 初出走")
    fin = cut(d.previous_finish_order, [0, 1, 3, 5, 9, 99], ["1 1 着", "2 2〜3 着", "3 4〜5 着", "4 6〜9 着", "5 10 着〜"])
    c["前走の着順"] = fin.where(d.previous_finish_order.notna(), "0 なし")
    pq = np.exp(d.past_final_win_last.astype(float))  # 前走の確定の市場の確率
    po = cut(pq, [0, 0.01, 0.033, 0.1, 0.2, 1], ["5 1% 未満(ほぼ 80 倍〜)", "4 1〜3.3%", "3 3.3〜10%", "2 10〜20%", "1 20% 以上(ほぼ 4 倍まで)"])
    c["前走の人気(確定の市場の確率)"] = po.where(d.past_final_win_last.notna(), "0 なし")
    gap = pd.to_numeric(d.form_last_distance_gap, errors="coerce").astype(float)
    c["前走からの距離の変化"] = np.select([gap.isna().to_numpy(), (gap < 100).to_numpy(), (gap < 300).to_numpy()], ["0 なし", "1 同じ", "2 100〜200m"], "3 300m 以上")
    c["キャリア(出走の数)"] = cut(d.career, [-1, 0, 2, 5, 10, 20, 999], ["0 初出走", "1 1〜2 走", "2 3〜5 走", "3 6〜10 走", "4 11〜20 走", "5 21 走〜"])
    c["調教の矢印(JRDB)"] = d.jrdb197_k_chokyo_arrow.map({1.0: "1 デキ抜群", 2.0: "2 上昇", 3.0: "3 平行", 4.0: "4 やや下降", 5.0: "4 やや下降"})
    c["厩舎の評価(JRDB)"] = d.jrdb197_k_kyusha_hyoka.map({1.0: "1 超強気・強気", 2.0: "1 超強気・強気", 3.0: "2 現状維持", 4.0: "3 弱気"})
    c["前走と同じ芝・ダートか"] = np.select([d.form_last_same_surface.isna().to_numpy(), (d.form_last_same_surface.astype(float) > 0.5).fillna(False).to_numpy()], ["0 なし", "1 同じ"], "2 替わり")
    for who, name in (("jockey", "騎手(前年の勝ち数の順位)"), ("trainer", "調教師(前年の勝ち数の順位)")):
        r = d[f"{who}_rank"]
        c[name] = cut(r, [0, 10, 30, 60, 9999], ["1 1〜10 位", "2 11〜30 位", "3 31〜60 位", "4 61 位〜"]).where(r.notna(), "5 前年の騎乗・出走なし")
    same = d.prev_jockey.eq(d.jockey_id)
    up = (d.jockey_rank.fillna(999) <= 30) & (d.prev_jockey_rank.fillna(999) > 30)
    down = (d.jockey_rank.fillna(999) > 30) & (d.prev_jockey_rank.fillna(999) <= 30)
    c["乗り替わり"] = np.select([d.prev_jockey.isna().to_numpy(), same.fillna(False).to_numpy(), up.to_numpy(), down.to_numpy()],
                           ["0 前走なし", "1 同じ騎手", "2 上位の騎手(30 位以内)へ", "4 上位の騎手から 31 位以下へ"], "3 そのほかの乗り替わり")
    c["JRDB の基準人気"] = cut(d.jrdb197_k_kijun_popularity, [0, 1, 3, 6, 10, 99], ["1 1 番人気", "2 2〜3 番人気", "3 4〜6 番人気", "4 7〜10 番人気", "5 11 番人気〜"])
    prank = d.groupby("race_id").p.rank(ascending=False, method="min")
    c["予測の順位"] = cut(prank, [0, 1, 3, 6, 10, 99], ["1 1 位", "2 2〜3 位", "3 4〜6 位", "4 7〜10 位", "5 11 位〜"])
    c["確定の単勝オッズ"] = cut(d.fin_win, [0, 4.9, 9.9, 29.9, 99.9, 99999], ["1 〜4.9 倍", "2 5〜9.9 倍", "3 10〜29.9 倍", "4 30〜99.9 倍", "5 100 倍〜"])
    drift = np.log(d.q / np.exp(d.log_q_t10))
    c["10 時から確定までの動き"] = cut(drift, [-99, -0.35, -0.1, 0.1, 0.35, 99],
                              ["1 大きく売れなくなった(確率 0.7 倍未満)", "2 やや売れなくなった", "3 ほぼ同じ", "4 やや売れた", "5 大きく売れた(1.4 倍超)"])
    wd = d.weight_diff
    c["馬体重の増減(直前)"] = cut(wd, [-99, -10, -4, 3, 9, 99], ["1 −10kg 以下", "2 −4〜−9kg", "3 −3〜+3kg", "4 +4〜+9kg", "5 +10kg 以上"]).where(wd.notna(), "0 なし")
    pi = d.paddock_index
    c["パドック指数(直前・JRDB)"] = cut(pi, [-99, 0.01, 2.05, 2.55, 99], ["1 0(印なし)", "2 〜2.0", "3 2.1〜2.5", "4 2.6〜"]).where(pi.notna(), "0 なし")
    return c


def summarize(d: pd.DataFrame, key: pd.Series) -> list[dict]:
    rows = []
    base_hi, base_lo = float((d.r >= HI).mean()), float((d.r <= LO).mean())
    for value, g in d.groupby(np.asarray(key, dtype=object)):
        row = {"value": str(value), "n": int(len(g)),
               "share_hi": float((g.r >= HI).mean()), "lift_hi": float((g.r >= HI).mean() / base_hi),
               "share_lo": float((g.r <= LO).mean()), "lift_lo": float((g.r <= LO).mean() / base_lo),
               "all": {"model": float(g.p.sum()), "market": float(g.q.sum()), "wins": int(g.win.sum())}}
        for name, m in (("hi", g.r >= HI), ("lo", g.r <= LO)):
            s = g[m]
            row[name] = {"n": int(len(s)), "model": float(s.p.sum()), "market": float(s.q.sum()), "wins": int(s.win.sum())}
        rows.append(row)
    return sorted(rows, key=lambda x: x["value"])


def tables() -> None:
    d = pd.read_parquet(OUT / "frame.parquet")
    rep = {"rows": len(d), "races": int(d.race_id.nunique()), "hi": HI, "lo": LO, "conditions": {}}
    bands = pd.cut(d.r, [0, 0.33, 0.5, 0.67, 0.8, 1.25, 1.5, 2, 3, 999])
    rep["bands"] = [{"band": str(k), "n": int(len(g)), "model": float(g.p.sum()), "market": float(g.q.sum()), "wins": int(g.win.sum())}
                    for k, g in d.groupby(bands, observed=True)]
    for name, key in conditions(d).items():
        rep["conditions"][name] = summarize(d, key)
    (OUT / "tables.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for name, rows in rep["conditions"].items():
        print(f"\n## {name}")
        print("値 | 頭数 | 高く見すぎの割合(倍) | 高: 予測→市場→実際 | 低く見すぎの割合(倍) | 低: 予測→市場→実際 | 全体: 予測→市場→実際")
        for r in rows:
            print(f"{r['value']} | {r['n']} | {r['share_hi']:.1%} ({r['lift_hi']:.2f}) | {r['hi']['model']:.0f}→{r['hi']['market']:.0f}→{r['hi']['wins']} | "
                  f"{r['share_lo']:.1%} ({r['lift_lo']:.2f}) | {r['lo']['model']:.0f}→{r['lo']['market']:.0f}→{r['lo']['wins']} | "
                  f"{r['all']['model']:.0f}→{r['all']['market']:.0f}→{r['all']['wins']} "
                  f"(実際÷予測 {r['all']['wins'] / r['all']['model']:.2f}・z {(r['all']['wins'] - r['all']['model']) / np.sqrt(r['all']['model']):+.1f})")


PRE = ["年齢", "性", "前走からの間隔", "前走の着順", "前走の人気(確定の市場の確率)", "前走からの距離の変化", "前走と同じ芝・ダートか", "キャリア(出走の数)",
       "騎手(前年の勝ち数の順位)", "調教師(前年の勝ち数の順位)", "乗り替わり", "調教の矢印(JRDB)", "厩舎の評価(JRDB)"]


def effects() -> None:
    """発走の前に分かる条件を同時に入れて、食い違い d = log(市場 ÷ 予測) への効き方を出す(予測の確率の水準は 20 分位で揃える)。"""
    d = pd.read_parquet(OUT / "frame.parquet")
    c = conditions(d)
    parts, names = [], []
    ctrl = pd.get_dummies(pd.qcut(d.log_p, 20, labels=False), prefix="p", drop_first=True, dtype=float)
    parts.append(ctrl)
    for name in PRE:
        key = pd.Series(np.asarray(c[name], dtype=object), index=d.index).fillna("9 不明")
        base = key.value_counts().idxmax()
        x = pd.get_dummies(key, dtype=float).drop(columns=[base])
        x.columns = [f"{name}|{v}|{base}" for v in x.columns]
        parts.append(x)
        names += list(x.columns)
    X = pd.concat(parts, axis=1)
    X = X - X.groupby(d.race_id).transform("mean")  # d はレースの中で平均 0
    keep = [n for n in X.columns]
    beta, *_ = np.linalg.lstsq(X[keep].to_numpy(), d.d_fin.to_numpy(), rcond=None)
    resid = d.d_fin.to_numpy() - X[keep].to_numpy() @ beta
    cov = np.linalg.pinv(X[keep].to_numpy().T @ X[keep].to_numpy()) * resid.var()
    se = np.sqrt(np.diag(cov))
    out = []
    for n, b, e in zip(keep, beta, se, strict=True):
        if n in names:
            cond, value, base = n.split("|")
            out.append({"condition": cond, "value": value, "base": base, "market_over_model": float(np.exp(b)), "t": float(b / e)})
    (OUT / "effects.json").write_text(json.dumps({"r2": float(1 - resid.var() / d.d_fin.var()), "effects": out}, ensure_ascii=False, indent=1) + "\n")
    print("R2", round(float(1 - resid.var() / d.d_fin.var()), 3))
    for o in sorted(out, key=lambda o: o["market_over_model"]):
        print(f"{o['condition']} = {o['value']}(基準 {o['base']}): 市場 ÷ 予測 {o['market_over_model']:.2f} (t {o['t']:+.0f})")




def fixed() -> None:
    """着順で学んだ補正の段(market_gap.py second・100 本)を足すと、条件ごとのずれがどれだけ消えるか(2020〜26 年・重み 0.8)。"""
    d = pd.read_parquet(OUT / "frame.parquet")
    a = pd.read_parquet(ROOT / "artifacts/stable-base2007/develop/market-gap-v1/second-own-outcome-100.parquet", columns=["race_id", "horse_number", "add"])
    d = d.merge(a, on=["race_id", "horse_number"], how="inner", validate="one_to_one")
    s = d.log_p + 0.8 * d["add"]
    e = np.exp(s - s.groupby(d.race_id).transform("max"))
    d["p2"] = e / e.groupby(d.race_id).transform("sum")
    c = conditions(d)
    rep = {"rows": len(d), "share": {k: {"hi": float((d[col] / d.q >= HI).mean()), "lo": float((d[col] / d.q <= LO).mean())} for k, col in (("before", "p"), ("after", "p2"))},
           "conditions": {}}
    print(json.dumps(rep["share"]))
    for name in [*PRE, "確定の単勝オッズ", "10 時から確定までの動き"]:
        rows = []
        for value, g in d.groupby(np.asarray(c[name], dtype=object)):
            rows.append({"value": str(value), "n": int(len(g)), "before": float(g.p.sum()), "after": float(g.p2.sum()), "market": float(g.q.sum()),
                         "wins": int(g.win.sum())})
        rep["conditions"][name] = sorted(rows, key=lambda r: r["value"])
        print("##", name)
        for r in rep["conditions"][name]:
            print(f"  {r['value']}: 前 {r['before']:.0f}({r['wins'] / r['before']:.2f}) → 後 {r['after']:.0f}({r['wins'] / r['after']:.2f}) 市場 {r['market']:.0f} 実際 {r['wins']}")
    (OUT / "fixed.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    {"frame": frame, "tables": tables, "effects": effects, "fixed": fixed}[sys.argv[1]]()
