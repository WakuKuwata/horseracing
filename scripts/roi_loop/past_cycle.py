"""過去データだけの採否判定サイクル(2026-12-12 から・利用者の方針「採否は過去レースの情報と結果だけで」)。

  training/.venv/bin/python scripts/roi_loop/past_cycle.py selftest           # 合成データで判定の仕組みを検査(実データを読まない)
  training/.venv/bin/python scripts/roi_loop/past_cycle.py fit SEED           # 補正 f を 2013〜2026 で毎年学び直し(SEED=1..5)
  training/.venv/bin/python scripts/roi_loop/past_cycle.py score 2            # 第 2 回を 1 回だけ採点

手順(docs/roi-loop-20261211/past-cycle-protocol.md・回ごとの事前登録は past-cycle-r<回>-prereg.json):
- 毎回、候補の一覧(M 個)・選ぶ手順・判定を計算前に固定して台帳へ push。
- 主判定: 総払戻 ÷ 総購入額の、M 候補の同時下限(開催日ブロックを全候補共通に再標本化・最大 t の単一段階)> 1.0。
  回 r の誤り率 α_r = 0.05 / (r (r + 1))。第 1 回 = past_test(2013〜2022 の forward-v1)。
- 補助(事前固定・独立の証拠には数えない): 年の過半で > 1.0・直近 3 年 > 1.0・払戻上位 10 点を 0 にして > 1.0。
- 採用 = 主判定に合格し補助も全部満たす候補のうち、同時下限が最大のもの。無ければ不採用。

第 2 回(r = 2・α = 0.05/6):
- モデル: forward-v1 の主(馬体重なしの補正・seed 1〜5 平均)。年 Y: 学習 2010-01-01〜Y−2 年末・早期停止 Y−1 年・予測 Y 年(2026 は 11/08 まで)。
- 価格: TYB 単勝。2013〜2022 は年度パック(past/tyb.parquet・発走時刻は研究 DB)、2023〜2026 は研究パネルの odds_tyb・x_tyb_min
  (2023 年は年度パックと 47,493 頭で一致を確認済み)。全出走馬に価格があり、取得が発走 3〜30 分前のレースだけ。
- 候補 24 = 期待値の閾値 {1.00, 1.05, 1.10, 1.20} × オッズ上限 {なし, 50, 20} × {条件を満たす全馬, レース内で期待値 1 位の馬だけ}。
  + 入れ子の選択 1 = 各年 Y で、2013〜Y−1 年の通し回収率が最大の候補(200 点以上)を Y に使う(2013 年は対象外)。M = 25。
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

OUT = C.ROOT / "artifacts/roi_loop/past_cycle"
DOC = C.ROOT / "docs/roi-loop-20261211"
SEEDS = [1, 2, 3, 4, 5]
NM = ["F1", "F1b", "F2", "F3", "F4"]
YEARS = list(range(2013, 2027))
END = pd.Timestamp("2026-11-08")
BOOT = 10000
THRESHOLDS = (1.00, 1.05, 1.10, 1.20)
CAPS = (None, 50.0, 20.0)
MODES = ("all", "top1")
NESTED_MIN_BETS = 200


def alpha(r: int) -> float:
    return 0.05 / (r * (r + 1))


def candidates() -> list[dict]:
    return [{"name": f"ev{t:.2f}_cap{c or 'none'}_{m}", "t": t, "cap": c, "mode": m}
            for t, c, m in itertools.product(THRESHOLDS, CAPS, MODES)]


# ---------- 学習 ----------
def fit(seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, g = N.load()
    d = h.race_date
    feats = [c for p in NM for c in g[p] if c not in ("weight", "weight_diff")]
    h["f"] = np.nan
    folds = []
    for y in YEARS:
        s, v0, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), min(pd.Timestamp(f"{y}-12-31"), END)
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= e)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
        folds.append({"year": y, "rounds": int(bst.best_iteration)})
        print(seed, folds[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    h.loc[h.f.notna(), ["race_id", "horse_id", "f"]].to_parquet(OUT / f"f_nw_{seed}.parquet", index=False)
    (OUT / f"f_nw_{seed}.json").write_text(json.dumps({"feats": feats, "folds": folds}, default=str))


# ---------- 採点の部品(実データにも合成データにも同じものを使う) ----------
def ev_table(x: pd.DataFrame) -> pd.DataFrame:
    """x: race_id, horse_number 順。odds_buy(TYB)・f・win_payout・race_date。p と期待値とレース内の期待値順位を足す。"""
    inv = 1.0 / x.odds_buy
    q = inv / inv.groupby(x.race_id).transform("sum")
    z = np.log(q) + x.f
    ez = np.exp(z - z.groupby(x.race_id).transform("max"))
    p = ez / ez.groupby(x.race_id).transform("sum")
    x = x.assign(p=p, ev=p * x.odds_buy)
    x["ev_rank"] = x.groupby("race_id").ev.rank(ascending=False, method="first")
    return x


def select(x: pd.DataFrame, c: dict) -> pd.Series:
    m = x.ev > c["t"]
    if c["cap"] is not None:
        m &= x.odds_buy <= c["cap"]
    if c["mode"] == "top1":
        m &= x.ev_rank == 1
    return m


def day_matrix(x: pd.DataFrame, cands: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """開催日 × 候補 の購入額(点数)と払戻(100 円あたりの倍率の合計)。入れ子の選択も 1 列として足す。"""
    days = x.race_date.dt.normalize()
    ret = x.win_payout.fillna(0) / 100.0
    stake, pay = {}, {}
    masks = {}
    for c in cands:
        m = select(x, c)
        masks[c["name"]] = m
        stake[c["name"]] = m.astype(float).groupby(days).sum()
        pay[c["name"]] = (ret * m).groupby(days).sum()
    S, P = pd.DataFrame(stake).fillna(0), pd.DataFrame(pay).fillna(0)
    # 入れ子: 年 Y は 2013〜Y−1 年の通し回収率が最大(200 点以上)の候補
    yr = S.index.year
    ns, np_ = pd.Series(0.0, index=S.index), pd.Series(0.0, index=S.index)
    chosen = {}
    for y in sorted(set(yr)):
        prior = yr < y
        if not prior.any():
            continue
        tot_s, tot_p = S[prior].sum(), P[prior].sum()
        ok = tot_s >= NESTED_MIN_BETS
        if not ok.any():
            continue
        best = (tot_p[ok] / tot_s[ok]).idxmax()
        chosen[int(y)] = best
        cur = yr == y
        ns[cur], np_[cur] = S.loc[cur, best], P.loc[cur, best]
    S["nested"], P["nested"] = ns, np_
    S.attrs["nested_choice"] = chosen
    return S, P


def simultaneous(S: pd.DataFrame, P: pd.DataFrame, a: float, *, blocks=None, seed: int = 20261212) -> pd.DataFrame:
    """候補ごとの回収率と、開催日ブロック共通再標本化の最大 t による同時下限(片側 1−a)。"""
    if blocks is not None:
        S, P = S.groupby(blocks).sum(), P.groupby(blocks).sum()
    s, p = S.to_numpy(), P.to_numpy()
    assert (s.sum(0) > 0).all(), "CANDIDATE_WITHOUT_BETS(購入 0 の候補は不合格として先に外す)"
    roi = p.sum(0) / s.sum(0)
    rng = np.random.default_rng(seed)
    n = len(s)
    boot = np.empty((BOOT, s.shape[1]))
    for b in range(BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boot[b] = (w @ p) / (w @ s)
    se = boot.std(0, ddof=1)
    t = (boot - roi) / se
    crit = float(np.quantile(t.max(1), 1 - a))
    return pd.DataFrame({"roi": roi, "se": se, "lower": roi - crit * se, "bets": s.sum(0), "crit": crit}, index=S.columns)


# ---------- 合成データでの検査 ----------
def _synthetic(rng, n_days: int, m: int, truth: float, pool: int = 40, take: float = 0.75):
    """1 日に pool 点の候補馬(単勝オッズは対数正規・中央値 12 倍・勝率 = truth / オッズ=期待回収率 truth)。
    各候補はその日の候補馬から 75% を買う(候補どうしが買い目を共有して相関する)。1 点ずつ当たり外れが決まる。"""
    odds = np.exp(rng.normal(np.log(12.0), 0.8, (n_days, pool))).clip(1.5, 500)
    win = rng.random((n_days, pool)) < truth / odds
    pay = np.where(win, odds, 0.0)
    masks = rng.random((m, n_days, pool)) < take
    S = masks.sum(2).T.astype(float)
    P = (masks * pay).sum(2).T
    return S, P


def selftest() -> None:
    """(1) 25 候補すべて真の回収率 1.0 の世界で α = 0.05 の誤採用率(400 回)。(2) 1 候補だけ真に 1.15 なら α = 0.0083 で拾えるか(50 回)。
    限界: α = 0.0083 そのものの保証は 400 回では確かめられない(0 回でも片側 95% 上限は約 0.75%)。"""
    global BOOT
    BOOT = 1000
    rng = np.random.default_rng(20261212)
    m, n_days, trials, rej = 25, 1500, 400, 0
    for _ in range(trials):
        S, P = _synthetic(rng, n_days, m, 1.0)
        rej += bool((simultaneous(pd.DataFrame(S), pd.DataFrame(P), 0.05).lower > 1.0).any())
    det = 0
    for _ in range(50):
        S, P = _synthetic(rng, n_days, m - 1, 1.0)
        S2, P2 = _synthetic(rng, n_days, 1, 1.15)
        r = simultaneous(pd.DataFrame(np.c_[S, S2]), pd.DataFrame(np.c_[P, P2]), 0.0083)
        det += bool(r.lower.iloc[-1] > 1.0)
    print(json.dumps({"null_truth_1.0_alpha_0.05_false_adopt": rej / trials, "trials": trials,
                      "power_truth_1.15_alpha_0.0083": det / 50, "m": m, "days": n_days}))


# ---------- 実データ ----------
def panel() -> pd.DataFrame:
    h, _g = N.load()
    h = h[(h.race_date >= "2013-01-01") & (h.race_date <= END)].copy()
    for s in SEEDS:
        h = h.merge(pd.read_parquet(OUT / f"f_nw_{s}.parquet").rename(columns={"f": f"f{s}"}), on=["race_id", "horse_id"], how="left")
    assert not h.duplicated(["race_id", "horse_id"]).any(), "KEYS_NOT_UNIQUE"
    h["f"] = h[[f"f{s}" for s in SEEDS]].mean(axis=1)
    h["f_complete"] = h[[f"f{s}" for s in SEEDS]].notna().all(axis=1)
    old = pd.read_parquet(C.ROOT / "artifacts/roi_loop/past/tyb.parquet")
    h["horse_number"] = h.horse_number.astype(int)
    h = h.merge(old[["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "lead"]].rename(columns={"odds_tyb": "odds_old"}),
                on=["race_id", "horse_number"], how="left")
    new = h.race_date >= "2023-01-01"
    h["odds_buy"] = np.where(new, h.odds_tyb.where(h.odds_tyb > 0), h.odds_old.where((h.odds_old > 0) & ~h.tyb_cancelled.fillna(True).astype(bool)))
    lead = np.where(new, h.groupby("race_id").x_tyb_min.transform("first"), h.lead)
    h["lead_buy"] = lead
    ok = (h.odds_buy > 0) & pd.Series(h.lead_buy).between(3, 30).to_numpy() & h.f_complete
    ok = pd.Series(ok, index=h.index).groupby(h.race_id).transform("all")  # 1 頭でも欠ければレースごと除く
    return h[ok].sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def score(r: int) -> None:
    target = DOC / f"past-cycle-r{r}.json"
    assert not target.exists(), "ALREADY_SCORED(1 回だけ)"
    pre = json.loads((DOC / f"past-cycle-r{r}-prereg.json").read_text())
    a = alpha(r)
    assert abs(pre["alpha"] - a) < 1e-12
    x = ev_table(panel())
    cands = candidates()
    S, P = day_matrix(x, cands)
    main = simultaneous(S, P, a)
    week = simultaneous(S, P, a, blocks=S.index.strftime("%G-%V"))
    yr = S.index.year
    aux = {}
    days = x.race_date.dt.normalize()
    ret = x.win_payout.fillna(0) / 100.0
    for name in S.columns:
        by = (P.groupby(yr).sum()[name] / S.groupby(yr).sum()[name].replace(0, np.nan))
        recent = S.index >= pd.Timestamp("2023-11-09")
        if name == "nested":
            pays = []
            for y, best in S.attrs["nested_choice"].items():
                c = next(c for c in cands if c["name"] == best)
                m = select(x, c) & (x.race_date.dt.year == y)
                pays.append(ret[m])
            pays = pd.concat(pays)
        else:
            pays = ret[select(x, next(c for c in cands if c["name"] == name))]
        z = pays.sort_values(ascending=False).to_numpy().copy()
        z[:10] = 0
        aux[name] = {"years_above_1": int((by > 1.0).sum()), "years": int(by.notna().sum()),
                     "recent3": float(P.loc[recent, name].sum() / S.loc[recent, name].sum()),
                     "top10_zeroed": float(z.sum() / max(len(z), 1)), "by_year": {int(k): round(float(v), 4) for k, v in by.items()}}
        aux[name]["aux_pass"] = bool(aux[name]["years_above_1"] > aux[name]["years"] / 2 and aux[name]["recent3"] > 1.0
                                     and aux[name]["top10_zeroed"] > 1.0)
    rows = main.join(week[["lower"]].rename(columns={"lower": "lower_week"}))
    rows["main_pass"] = rows.lower > 1.0
    rows["aux_pass"] = [aux[n]["aux_pass"] for n in rows.index]
    passed = rows[rows.main_pass & rows.aux_pass]
    verdict = {"adopt": passed.lower.idxmax() if len(passed) else None, "result": "ADOPT_LIMITED" if len(passed) else "NOT_ADOPTED"}
    out = {"round": r, "alpha": a, "M": int(S.shape[1]), "races": int(x.race_id.nunique()), "days": int(len(S)),
           "verdict": verdict, "candidates": rows.round(5).to_dict("index"), "aux": aux,
           "nested_choice": S.attrs["nested_choice"], "prereg_sha256": pre.get("_self_sha256"),
           "scored_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    show = rows.sort_values("lower", ascending=False)[["bets", "roi", "lower", "lower_week", "main_pass", "aux_pass"]]
    print(show.round(4).to_string())
    print(json.dumps({k: out[k] for k in ("round", "alpha", "M", "races", "days", "verdict", "nested_choice")}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        selftest()
    elif cmd == "fit":
        fit(int(sys.argv[2]))
    elif cmd == "score":
        score(int(sys.argv[2]))
