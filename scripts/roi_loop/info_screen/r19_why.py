"""第 19 回の点検(判定の後・採否には使わない): どの項目が効いているか、後付けの値の疑いがないか。2018 年まで。

  live/.venv/bin/python scripts/roi_loop/info_screen/r19_why.py learn NAME   # 項目の群を抜いて学び直す
  live/.venv/bin/python scripts/roi_loop/info_screen/r19_why.py report

- figures = JRDB の指数と、それを使う項目を抜く(後から書き直された値の疑いを見る)。rivals = 相手のその後を抜く。market = 過去の人気を抜く。flow = 流れを抜く。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import r19 as T

D, R, Y, KEYS = T.D, T.R, T.Y, T.KEYS
HOME = T.OUT
OFF = {"figures": ["idm", "soten", "ten", "agari", "pace", "strength", "rival_idm"], "rivals": ["rival_idm", "rival_beat"], "market": ["popularity", "beat", "rival_beat"],
       "flow": D.FLOW_ITEMS}


def place(name: str):
    out = HOME / "why" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("value.npy", "near.npy", "today.npy", "there.npy", "rows.parquet"):
        if not (out / f).exists():
            (out / f).symlink_to(HOME / f)
    return out


class Fewer(T.Pairs):
    off: list[int] = []

    def __init__(self, at):
        super().__init__(at)
        self.x[:, self.off], self.known[:, self.off] = np.nan, 0


def learn(name: str) -> None:
    T.OUT, T.Pairs = place(name), Fewer
    Fewer.off = [D.ITEMS.index(c) for c in OFF[name]]
    T.learn(range(T.START, Y.LAST + 1))


def gap(d: pd.DataFrame, f: pd.DataFrame, a: str) -> dict:
    v = d[KEYS].merge(f[[*KEYS, a]], on=KEYS, how="left", validate="one_to_one")[a].to_numpy()
    x = R.accuracy(d.assign(f_new=v), Y.DEV)
    return {"diff": round(x["diff"], 5), "ci95": [round(c, 5) for c in x["ci95"]], "by_year": x["by_year"]}


def report() -> None:
    f = T.final()
    full, _ = T.arms(f)
    d = R.rows(R.panel(Y.LAST), f.assign(f_old=f.final, f_new=f.final), "fin_win")
    d = d[d.year >= Y.FIRST].reset_index(drop=True)  # 当たりやすさの重みは、それより前の年で決める
    rep = {"all": {a: gap(d, full, a) for a in T.ARMS}, "without": {}}
    for name in OFF:
        if len(list((HOME / "why" / name / "scores").glob("*.parquet"))) == Y.LAST + 1 - T.START:
            T.OUT = HOME / "why" / name
            rep["without"][name] = {a: gap(d, T.arms(f)[0], a) for a in T.ARMS}
    T.OUT = HOME
    # 過去走の数・人気の帯ごと
    n = pd.read_parquet(HOME / "rows.parquet", columns=KEYS).assign(runs=np.load(HOME / "there.npy").sum(1))
    e = d[d.year.isin(list(Y.DEV))].merge(full[[*KEYS, "deep"]], on=KEYS).merge(n, on=KEYS)
    race = e.groupby("race_id").runs.mean()
    old, new = (R.r6._softmax((e.lq + e[c]).to_numpy(), e.race_id) for c in ("final", "deep"))
    e["gain"] = -(e.y * (np.log(new) - np.log(old)))
    g = e.groupby("race_id").gain.sum()
    rep["by_mean_runs"] = {k: [int(m.sum()), round(float(g[m[m].index].mean()), 5)] for k, m in
                           {"0": race.eq(0), "0〜3": race.gt(0) & race.lt(3), "3〜6": race.ge(3) & race.lt(6), "6〜8": race.ge(6)}.items()}
    q = np.exp(e.lq)
    rep["horses_by_move"] = [{"move": str(k), "horses": len(x), "expected_before": round(float(old[x.index].mean()), 4), "expected_after": round(float(new[x.index].mean()), 4),
                              "market": round(float(q[x.index].mean()), 4), "won": round(float(x.y.mean()), 4)} for k, x in e.groupby(pd.cut(np.log(new / old), [-9, -0.3, -0.1, 0.1, 0.3, 9]), observed=True)]
    w = json.loads((HOME / "scores/2018.json").read_text())
    names = [*D.ITEMS, *D.NEAR, *D.TODAY]
    rep["tree_gain_2018"] = {names[i]: round(w["gain"][i] / sum(w["gain"]), 3) for i in np.argsort(w["gain"])[::-1][:14]}
    R.dump(R.once("r19-why.json"), rep)


if __name__ == "__main__":
    learn(sys.argv[2]) if sys.argv[1] == "learn" else report()
