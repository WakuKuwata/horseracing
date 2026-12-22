"""第 15 回: 過去走の文章(JRDB の特記 SKB)の点数を単勝の補正に足すと、回収率が上がるか(2026-12-22)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r15.py text LAST    # 2003〜LAST 年の文章の点数と重み(年ごとに、それより前の年だけで学ぶ)
  live/.venv/bin/python scripts/roi_loop/info_screen/r15.py dev          # 2010〜2018 年(1 回だけ・2019 年以降の結果は読まない)

決まりは docs/roi-loop-20261211/r15-prereg.json。比べる相手は第 14 回で合格した補正(流れの 18 列入り)。
- 点数 = 確定の市場 × 補正(第 14 回)の勝つ確率でもまだ外れる分を、前走の文章から当てるリッジ回帰(強さ 100 で固定)。直近 3 走の平均。
- 新しい補正 = 第 14 回の補正 + b × 点数。b は、それより前の年の点数(学習に使っていない年の値)だけで決める。
- 文章は対象の 7 日以上前の走だけ。数値にする部分は安定予測の道具(scripts/stable_base2007/skb_text.py)をそのまま呼ぶ。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import r14 as R

from scripts.stable_base2007 import skb_text as K

OUT = R.B.ROOT / "artifacts/roi_loop/info_screen/r15"
RUNS = K.HOME / "confirm/runs.parquet"  # 1999〜2026-11-08(2025 年までは年度パック・2026 年は週次)
KEYS, WK = R.KEYS, R.WK
START, SCORED, STRENGTH = 2001, 2003, 100.0  # 補正は 2001 年から・点数は 2003 年から
DEV, SEED = range(2010, 2019), 20261222


def base_f(last: int) -> pd.DataFrame:
    return R.both_f(last)[[*KEYS, "f_new"]].rename(columns={"f_new": "f_old"})


def starts(d: pd.DataFrame) -> np.ndarray:
    r = d.race_id.to_numpy()
    return np.flatnonzero(np.r_[True, r[1:] != r[:-1]])


def weight(d: pd.DataFrame) -> float:
    """市場と補正はそのまま(係数 1)にして、点数の重みだけを決める。"""
    st, z, s = starts(d), (d.lq + d.f_old).to_numpy(), d.s.to_numpy()

    def loss(b: float) -> float:
        v = z + b * s
        top = np.maximum.reduceat(v, st)
        size = np.diff(np.r_[st, len(v)])
        return float((np.log(np.add.reduceat(np.exp(v - np.repeat(top, size)), st)) + top - np.add.reduceat(d.y.to_numpy() * v, st)).sum())
    return float(minimize_scalar(loss, bounds=(0, 3), method="bounded").x)


def text(last: int) -> None:
    h, f = R.panel(last), base_f(last)
    d = R.rows(h, f.assign(f_new=f.f_old), "fin_win")  # 学ぶ・重みを決める行(平地・全頭に確定オッズ)
    t = pd.read_parquet(RUNS)
    t = t[t.day.dt.year <= last].reset_index(drop=True)
    x = K.vectors(t)
    every = h[h.year.between(SCORED, last)][[*WK, "horse_id", "race_date", "year"]].reset_index(drop=True)  # 取消の馬も(判断の時点では出走馬)
    at_d, at_e = K.link(d, t), K.link(every, t)
    p = np.clip(R.r6._softmax((d.lq + d.f_old).to_numpy(), d.race_id), 1e-4, 1 - 1e-4)
    every["s_raw"] = np.nan
    for y in range(SCORED, last + 1):
        tr, own = d.year.lt(y).to_numpy() & (at_d[:, 0] >= 0), every.year.eq(y).to_numpy()
        m = K.ridge(x[at_d[tr, 0]], d.y.to_numpy()[tr], np.asarray(p)[tr], STRENGTH)
        need = np.unique(at_e[own][at_e[own] >= 0])
        v = np.full((len(t), 1), np.nan)
        v[need, 0] = m.predict(x[need])
        every.loc[own, "s_raw"] = K.last_and_mean(v, at_e[own])[1][:, 0]
        print(y, int(tr.sum()), flush=True)
    every["has_text"] = every.s_raw.notna()
    every["s"] = every.s_raw.fillna(0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    every.drop(columns="race_date").to_parquet(OUT / f"score_{last}.parquet", index=False)


def with_text(last: int, shuffle: bool = False) -> tuple[pd.DataFrame, dict]:
    """f_old = 第 14 回の補正、f_new = それ + b × 点数。shuffle はレースの中で点数を入れ替えた対照。"""
    e = pd.read_parquet(OUT / f"score_{last}.parquet")
    if shuffle:
        rng = np.random.default_rng(SEED)
        e["s"] = e.groupby("race_id").s.transform(lambda v: rng.permutation(v.to_numpy()))
    f = base_f(last)
    d = R.rows(R.panel(last), f.assign(f_new=f.f_old), "fin_win")
    d = d[d.year >= SCORED].merge(e[[*KEYS, "s"]], on=KEYS, validate="one_to_one")
    b = {y: weight(d[d.year < y]) for y in range(2010, last + 1)}
    x = f.merge(e[[*KEYS, "s", "year"]], on=KEYS, validate="one_to_one")
    x = x[x.year.isin(list(b))]
    x["f_new"] = x.f_old + x.year.map(b) * x.s
    return x[[*KEYS, "f_old", "f_new"]], b


def nll_as_is(d: pd.DataFrame) -> pd.Series:
    """係数を決め直さず、画面と同じ p ∝ 市場 × exp(補正) のまま比べた、勝ち馬の −log p の差(レースごと)。"""
    v = [-(d.y * np.log(R.r6._softmax((d.lq + d[c]).to_numpy(), d.race_id))).groupby(d.race_id).sum() for c in ("f_new", "f_old")]
    return v[0] - v[1]


def compare(h: pd.DataFrame, f: pd.DataFrame, years: range, alpha: float) -> dict:
    """第 14 回と同じ買い方。差はレースの日ごとの復元抽出。"""
    d = R.rows(h[h.year.isin(list(years))], f, "fin_win")
    dif = nll_as_is(d)
    day = d.drop_duplicates("race_id").set_index("race_id").race_date.reindex(dif.index).dt.normalize()
    g = dif.groupby(day).agg(["sum", "size"]).to_numpy(float)
    m = np.random.default_rng(SEED).multinomial(len(g), np.full(len(g), 1 / len(g)), R.BOOT).astype(float) @ g
    by = dif.groupby(day.dt.year).mean()
    r = R.roi(h, f, years, alpha)
    # 今と同じ点数に絞る(期待値の高い順)
    u = R.W.universe(h, "tyb")
    u = u[u.year.isin(list(years)) & (u.lead <= 30)].merge(h[[*WK, "horse_id", "started", "res_win"]], on=WK, validate="one_to_one").merge(f, on=KEYS, how="left")
    u = u[u[["f_old", "f_new"]].notna().all(axis=1).groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
    for k in ("old", "new"):
        u[k] = R.r6._softmax((np.log(u.qw) + u[f"f_{k}"]).to_numpy(), u.race_id) * u.Ow
    s = u[u.started.astype(bool)]
    n = int((s.old >= 1).sum())
    top = s.nlargest(n, "new")
    return {"accuracy_final": {"races": len(dif), "diff": float(dif.mean()), "ci95": [float(v) for v in np.quantile(m[:, 0] / m[:, 1], [0.025, 0.975])],
                               "years_negative": int((by < 0).sum()), "years": len(by), "by_year": {int(k): round(float(v), 5) for k, v in by.items()}},
            "roi": r, "same_count": {"bets": n, "new": float(top.res_win.sum() / 100 / n), "old": float(s[s.old >= 1].res_win.sum() / 100 / n)}}


def dev() -> None:
    target = R.once("r15-dev.json")
    h = R.panel(2018)
    f, b = with_text(2018)
    rep = {"weight": {k: round(v, 3) for k, v in b.items()}, **compare(h, f, DEV, 0.05)}
    a, r = rep["accuracy_final"], rep["roi"]
    rep["conditions"] = {"1_diff_ci_upper_negative": a["ci95"][1] < 0, "2_years_7_of_9": a["years_negative"] >= 7,
                         "3_roi_not_below_now": r["new"]["roi"] >= r["old"]["roi"], "4_same_count_not_below_now": rep["same_count"]["new"] >= rep["same_count"]["old"]}
    rep["go"] = all(rep["conditions"].values())
    fs, bs = with_text(2018, shuffle=True)
    rep["control_shuffled"] = {"weight": {k: round(v, 3) for k, v in bs.items()}, "diff": float(nll_as_is(R.rows(h[h.year.isin(list(DEV))], fs, "fin_win")).mean())}
    R.dump(target, rep)


if __name__ == "__main__":
    text(int(sys.argv[2])) if sys.argv[1] == "text" else dev()
