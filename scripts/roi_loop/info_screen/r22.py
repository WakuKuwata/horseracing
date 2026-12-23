"""第 22 回: 前日と直前で買いの判断が違う馬を、どう扱うと単勝の回収率が高いか(2026-12-23)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r22.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r22.py simulate WORLD N0 N1     # 正解のわかる模擬(WORLD = none | full・結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r22.py dev                      # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r22-prereg.json。2019 年以降は読まない。学び直しはしない。
- 直前 = 第 19 回の補正(馬体重あり)× 発走 30 分前以内のオッズ、前日 = 第 20 回の補正(馬体重なし)× JRDB の基準オッズ。どちらも期待値 1.00 以上が買い。
- 対象は、両方の時点の値がそろうレースだけ。買い方: last = 直前だけ(今の形)・both = 両方・either = どちらか。
- 点数が違う買い方は、直前の期待値の高い順に同じ点数だけ買ったもの(same_*)とも比べる。線を上げ下げしただけの効き目と区別するため。
- 審判には、補正の全部に加えて 2 つの時点の市場と、買いの判断の組(両方・直前だけ・前日だけ)も入れる。買い方が使う情報を審判が知らないと、物差しが偏るため。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r20

Y, R, KEYS, WK = r20.Y, r20.R, r20.KEYS, r20.WK
OUT, Z, MARGIN = Y.INFO / "r22", 2.241, 0.01  # 案が 2 つなので 97.5% の幅
F = {"last": ("tyb", "w_deep"), "prev": ("prev", "deep")}
GROUPS = {"g_both": "両方", "g_last": "直前だけ", "g_prev": "前日だけ"}
PAIRS = {"both_vs_same": ("both", "same_both"), "both_vs_last": ("both", "last"), "either_vs_same": ("either", "same_either"), "either_vs_last": ("either", "last")}


def values(h: pd.DataFrame, f: pd.DataFrame, name: str) -> pd.DataFrame:
    """時点ごとの全年の期待値と市場。直前は、判断が発走 30 分前以内のレースだけ。"""
    tp, col = F[name]
    u = R.W.universe(h, tp)
    if tp == "tyb":
        u = u[u.lead <= 30]
    u = u.merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, col]], on=KEYS, how="left")
    u = u[u[col].notna().groupby(u.race_id).transform("all")].sort_values(WK).reset_index(drop=True)
    u["ev_" + name] = R.r6._softmax((np.log(u.qw) + u[col]).to_numpy(), u.race_id) * u.Ow
    u["m_" + name] = np.log(u.qw)
    return u[[*WK, "ev_" + name, "m_" + name]]


class Two(Y.Yardstick):
    def __init__(self, f: pd.DataFrame):
        super().__init__(f, r20.JUDGE, base="now")
        h, d = R.panel(Y.LAST), self.d
        self.recorded = int(self.line["w_deep"].sum())  # 第 19 回の点数と照らし合わせる
        for name in F:
            d = d.merge(values(h, f, name), on=WK, how="left", validate="one_to_one")
        d["ok"] = d[["ev_last", "ev_prev"]].notna().all(axis=1).groupby(d.race_id).transform("all")
        a, b = (d.ok & (d["ev_" + n] >= 1) for n in F)
        for c, m in (("g_both", a & b), ("g_last", a & ~b), ("g_prev", ~a & b)):
            d[c] = m.astype(float)
        for n in F:  # その時点の市場が、確定の市場とどれだけ違うか(値の無いレースは 0)
            d["d_m_" + n] = (d["m_" + n] - d.lq).where(d.ok, 0.0)
        extra = ["d_m_last", "d_m_prev", *GROUPS]
        self.d, self.x_cols = d, [*self.x_cols, *extra]
        self.start = np.r_[self.start, np.zeros(len(extra))]
        race = d.race_id.to_numpy()
        self.train = {y: Y.Races(race[self.year < y], d.loc[self.year < y, self.x_cols].to_numpy(float)) for y in Y.DEV}
        self.test = {y: Y.Races(race[self.year == y], d.loc[self.year == y, self.x_cols].to_numpy(float)) for y in Y.DEV}
        e = d[self.dev]
        self.buy = {"last": (e.g_both + e.g_last).to_numpy() > 0, "both": e.g_both.to_numpy() > 0, "either": (e.g_both + e.g_last + e.g_prev).to_numpy() > 0}
        self.group = {c: e[c].to_numpy() > 0 for c in GROUPS}
        order = np.argsort(-e.ev_last.where(e.ok, -1.0).to_numpy(), kind="stable")
        for c in ("both", "either"):
            m = np.zeros(len(e), bool)
            m[order[: int(self.buy[c].sum())]] = True
            self.buy["same_" + c] = m
        self.ok = e.ok.to_numpy()

    def diff(self, full: tuple, pair: str, pay: np.ndarray, years: range = Y.DEV) -> dict:
        """1 点あたりの回収率の差。yard = 審判の確率 × 確定オッズ、paid = 実際の払戻。"""
        p, th, cov = full
        yr = self.year[self.dev]
        q = np.isin(yr, list(years))
        a, b = (self.buy[c] & q for c in PAIRS[pair])
        w = a / a.sum() - b / b.sum()
        out = {}
        # 点数で割った平均の差なので、開催日ごとのぶれは「平均からの外れ」で測る
        for name, x in (("yard", p * self.odds), ("paid", pay)):
            z = a * (x - x[a].mean()) / a.sum() - b * (x - x[b].mean()) / b.sum()
            by = np.bincount(self.day, z)
            out[name], out[name + "_se"] = float((w * x).sum()), float(np.sqrt((by**2).sum()))
        g = {k: (w * self.odds)[yr == k] @ th[(k, "grad")] for k in years}
        var = sum(float(g[i] @ cov[max(i, j)] @ g[j]) for i in years for j in years)
        out["yard_se"] = float(np.sqrt(out["yard_se"] ** 2 + max(var, 0.0)))
        return out


def verdict(y: Two, full: tuple, pay: np.ndarray) -> dict:
    r = {k: y.diff(full, k, pay) for k in PAIRS}
    late = {k: y.diff(full, k, pay, range(2016, 2019))["yard"] for k in PAIRS}
    low = {k: v["yard"] - Z * v["yard_se"] for k, v in r.items()}
    fine = {k: v["paid"] + 1.96 * v["paid_se"] > 0 for k, v in r.items()}
    c = {"both": {"1_better_than_same_count": low["both_vs_same"] > 0, "2_better_than_now": low["both_vs_last"] > 0,
                  "3_paid_not_contradicting": fine["both_vs_same"] and fine["both_vs_last"], "4_2016_2018_same_sign": late["both_vs_same"] > 0 and late["both_vs_last"] > 0},
         "either": {"1_better_than_same_count": low["either_vs_same"] > 0, "2_not_worse_than_now_by_1pt": low["either_vs_last"] > -MARGIN,
                    "3_paid_not_contradicting": fine["either_vs_same"] and fine["either_vs_last"], "4_2016_2018_same_sign": late["either_vs_same"] > 0}}
    for k, v in r.items():
        v["yard_range"], v["yard_2016_2018"] = [low[k], v["yard"] + Z * v["yard_se"]], late[k]
    return {"diffs": r, "conditions": c, "pass": [k for k, v in c.items() if all(v.values())]}


def simulate(world: str, n0: int, n1: int) -> None:
    """none = 確定の市場がそのまま本当の確率(どの買い方も同じ)・full = 審判に入れた情報の全部に、実データに合わせた価値がある。"""
    y = Two(r20.ready()[0])
    x = Y.Races(y.d.race_id.to_numpy(), y.d[y.x_cols].to_numpy(float))
    truth = x.prob(np.r_[1.0, np.zeros(len(y.x_cols) - 1)] if world == "none" else x.fit(y.y, y.start, y.start)[0])
    rows = []
    for i in range(n0, n1):
        z = np.log(truth) + np.random.default_rng([Y.SEED, 22, i]).gumbel(size=len(truth))
        won = (z == np.repeat(np.maximum.reduceat(z, x.st), x.size)).astype(float)
        v = verdict(y, y.judge(won), won[y.dev] * y.odds)
        for k, (a, b) in PAIRS.items():
            t = truth[y.dev] * y.odds
            rows.append({"world": world, "i": i, "pair": k, "true": float(t[y.buy[a]].mean() - t[y.buy[b]].mean()), "pass": a in v["pass"],
                         **{c: v["diffs"][k][c] for c in ("yard", "yard_se", "paid", "paid_se")}})
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"sim/{world}_{n0}.parquet", index=False)


def by_hand(f: pd.DataFrame) -> dict[str, set]:
    """2 つの時点の買い目を、1 レースずつ素朴に計算し直す。"""
    h = pd.read_parquet(R.WP / "panel.parquet", columns=[*WK, "horse_id", "year", "jump", "prev_win", "prev_place", "tyb_win", "tyb_place", "tyb_lead"],
                        filters=[("year", ">=", Y.DEV[0]), ("year", "<=", Y.LAST)]).merge(f[[*KEYS, "w_deep", "deep"]], on=KEYS, how="left")
    lo, out = R.W.LEAD["tyb"][0], {"last": set(), "prev": set()}
    for rid, g in h[~h.jump].groupby("race_id"):
        ld = g.tyb_lead.to_numpy(float)
        if len(g) < 5 or not (g[["prev_win", "prev_place", "tyb_win", "tyb_place"]] > 0).all().all() or len(set(ld)) != 1 or not lo <= ld[0] <= 30 or g[["w_deep", "deep"]].isna().any().any():
            continue
        for n, (tp, c) in F.items():
            o = g[tp + "_win"].to_numpy(float)
            s = np.exp(g[c].to_numpy(float)) / o
            out[n] |= {(rid, int(k)) for k, e in zip(g.horse_number, s / s.sum() * o, strict=True) if e >= 1.0}
    return out


def check() -> None:
    f, _ = r20.ready()
    y = Two(f)
    e = y.d[y.dev]
    keys = [(r, int(n)) for r, n in zip(e.race_id, e.horse_number, strict=True)]
    got = lambda m: {k for k, on in zip(keys, m, strict=True) if on}  # noqa: E731
    hand = {n: s & set(keys) for n, s in by_hand(f).items()}
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r19-dev.json").read_text())["arms"]["deep"]["level"]["ev_100"]["bets"]
    print({"bets_last_all_races": y.recorded, "bets_recorded_r19": old, "races_all": int(e.race_id.nunique()), "races_both_times": int(e.race_id[y.ok].nunique())})
    print({"bets": {k: int(m.sum()) for k, m in y.buy.items()}, "groups": {k: int(m.sum()) for k, m in y.group.items()},
           "same_by_hand": {"last": got(y.buy["last"]) == hand["last"], "both": got(y.buy["both"]) == hand["last"] & hand["prev"], "either": got(y.buy["either"]) == hand["last"] | hand["prev"]}})
    print({"races_by_year": e[e.ok].groupby("year").race_id.nunique().to_dict(), "train_races_before_2010": int(y.d[y.d.ok & (y.d.year < 2010)].race_id.nunique())})
    x, keep = R.panel(Y.LAST), R.panel
    on = x.started.astype(bool)
    x.loc[on, "res_win"] = x[on].groupby("race_id").res_win.transform(lambda v: v.to_numpy()[::-1])
    R.panel = lambda _last: x
    z = Two(f)
    R.panel = keep
    print({"same_after_swapping_results": all(np.array_equal(y.buy[k], z.buy[k]) for k in y.buy), "results_changed": bool((y.y != z.y).any())})


def dev() -> None:
    target = R.once("r22-dev.json")
    y = Two(r20.ready()[0])
    full = y.judge(y.y)
    p, m = full[0] * y.odds, y.year[y.dev]

    def cell(q: np.ndarray) -> list:
        return [int(q.sum()), round(float(p[q].mean()), 4), round(float(y.pay[q].mean()), 4), round(float((y.pay[q] > 0).mean()), 4)] if q.any() else [0]

    every = {**y.buy, **y.group}
    R.dump(target, {**verdict(y, full, y.pay), "bets_yard_paid_hitrate": {k: cell(q) for k, q in every.items()},
                    "by_year": {int(k): {c: cell(q & (m == k)) for c, q in every.items()} for k in Y.DEV},
                    "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True))})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "simulate":
        simulate(a[1], int(a[2]), int(a[3]))
    else:
        {"check": check, "dev": dev}[a[0]]()
