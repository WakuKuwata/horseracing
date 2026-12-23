"""第 20 回: 第 14〜19 回の情報を、馬体重を使わない補正に足し、前日と 10 時の単勝で物差しで比べる(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r20.py same SEED YEAR       # 列を足さずに作り直し、今の馬体重なしの補正と一致するか
  training/.venv/bin/python scripts/roi_loop/info_screen/r20.py fit [SEED …]         # 2001〜2018 年を毎年学び直す
  live/.venv/bin/python scripts/roi_loop/info_screen/r20.py text                     # 過去走の文章の点数(馬体重なしの木の上で)
  live/.venv/bin/python scripts/roi_loop/info_screen/r20.py learn                    # 過去走 8 走を読む点数(年ごとに、それより前の年だけ)
  live/.venv/bin/python scripts/roi_loop/info_screen/r20.py check                    # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r20.py simulate TP WORLD N0 N1  # 正解のわかる模擬(結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r20.py dev                      # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r20-prereg.json。2019 年以降は読まない。
- 作り方は第 19 回の形と同じ(木 + 文章 + 過去走の読み取り)で、当日の馬体重の列だけが無い。
- 買い方は画面の期待値の列(227)と同じ: p ∝ その時点の市場 × exp(補正)・期待値 1.00 以上を全部・均等・確定の払戻で精算。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r18

r17, Y, R, KEYS, WK = r18.r17, r18.Y, r18.R, r18.KEYS, r18.R.WK
OUT = Y.INFO / "r20"
NOW = R.WP / "f_nw"  # 今の馬体重なしの補正(2001〜2018)
YEARS = range(2001, Y.LAST + 1)
TPS = {"prev": "前日", "t10": "10 時"}
BODY = {"weight", "weight_diff", "w_dev5", "w_rate"}  # 当日に公表される馬体重の列
MATERIAL = ("there.npy", "value.npy", "near.npy", "today.npy", "rows.parquet")
# 審判に入れる補正。w_ = 馬体重あり(第 19 回まで)。審判は当たりやすさだけを受け持つので、買う側が使えない情報も入れてよい
JUDGE = ("w_base", "w_tree", "w_both", "w_final", "w_deep", "both", "final", "deep")


# ---------- 木 ----------
def tables(new: list[str]):
    """第 18 回と同じ表から、当日の馬体重の列だけを除いたもの。"""
    keep = R.E.tables
    R.E.tables = lambda _w: keep(False)
    try:
        h, e, feats = r18.tables(new)
    finally:
        R.E.tables = keep
    if BODY & set(feats):
        raise SystemExit("BODY_WEIGHT_USED")
    return h, e, feats


def fit(seeds: list[int]) -> None:
    (OUT / "both").mkdir(parents=True, exist_ok=True)
    h, e, feats = tables(r18.ADD["both"])
    (OUT / "feats.json").write_text(json.dumps(feats))
    for seed in seeds:
        for y in YEARS:
            f = OUT / f"both/f_{seed}_{y}.parquet"
            if f.exists():
                continue
            x, n = r17.one(h, e, feats, "now", seed, y, None)
            x.to_parquet(f, index=False)
            print(json.dumps({"seed": seed, "year": y, "trees": n, "cols": len(feats)}), flush=True)


def same(seed: int, y: int) -> None:
    keep = R.E.tables
    R.E.OUT = R.WP / "r7"
    h, e, feats = keep(False)
    x, n = r17.one(h, e, feats, "now", seed, y, None)
    z = x.merge(pd.read_parquet(NOW / f"f_{seed}.parquet", columns=[*KEYS, "f"]), on=KEYS)
    print({"trees": n, "rows": len(x), "matched": len(z), "cols": len(feats), "max_diff": float((z.f_x - z.f_y).abs().max())})


# ---------- 組み立て ----------
def weighted() -> pd.DataFrame:
    """第 19 回までの馬体重ありの補正(審判だけに使う)。"""
    import r19
    if r19.OUT == OUT:
        raise SystemExit("ORDER")
    f, _ = r19.arms(r19.final())
    return f[[*KEYS, "base", "tree", "both", "final", "deep"]].rename(columns=lambda c: c if c in KEYS else "w_" + c)


def trees() -> pd.DataFrame:
    f = weighted().set_index(KEYS)
    now = [pd.read_parquet(NOW / f"f_{s}.parquet").set_index(KEYS).f for s in Y.SEEDS]
    new = [pd.concat([pd.read_parquet(OUT / f"both/f_{s}_{y}.parquet") for y in YEARS]).set_index(KEYS).f for s in Y.SEEDS]
    for name, parts in (("now", now), ("both", new)):
        if any(p.index.duplicated().any() for p in parts):
            raise SystemExit("KEYS:" + name)
        f[name] = sum(p.reindex(f.index) for p in parts) / len(parts)
        if f[name].isna().any():
            raise SystemExit("ROWS_DIFFER:" + name)
    return f.reset_index()


def own() -> None:
    """ここから先の点数は、第 20 回の置き場所に書く。過去走の材料は第 19 回と同じもの。"""
    import r19
    for n in MATERIAL:
        if not (OUT / n).exists():
            (OUT / n).symlink_to(r19.D.OUT / n)
    Y.OUT = r19.OUT = OUT


def text() -> None:
    f = trees()
    own()
    Y.text_scores(f[[*KEYS, "both"]].rename(columns={"both": "f_old"}), "text")


def final() -> pd.DataFrame:
    f = trees()
    own()
    return Y.with_text(f, "both", "text", "final")


def learn() -> None:
    import r19
    f = final()
    r19.final = lambda: f
    r19.learn(range(r19.START, Y.LAST + 1))


def ready(shuffle: bool = False) -> tuple[pd.DataFrame, dict]:
    import r19
    return r19.arms(final(), shuffle)


class Timed(Y.Yardstick):
    """物差しは同じで、買い目だけを時点 tp の価格で決める。"""

    def __init__(self, f: pd.DataFrame, tp: str):
        super().__init__(f, JUDGE, base="now")
        h = R.panel(Y.LAST)
        self.tp, d = tp, self.d
        u = R.W.universe(h, tp)
        u = u[u.year.isin(list(Y.DEV))].merge(h[[*WK, "horse_id"]], on=WK, validate="one_to_one").merge(f[[*KEYS, *self.cols]], on=KEYS, how="left")
        ok = u[self.cols].notna().all(axis=1).groupby(u.race_id).transform("all")
        self.dropped, u = int(u[~ok].race_id.nunique()), u[ok].sort_values(WK).reset_index(drop=True)
        for c in self.cols:
            u["ev_" + c] = R.r6._softmax((np.log(u.qw) + u[c]).to_numpy(), u.race_id) * u.Ow
        e = d.loc[self.dev, WK].merge(u[[*WK, *["ev_" + c for c in self.cols]]], on=WK, how="left", validate="one_to_one")
        self.races = int(d.loc[self.dev, WK].merge(u[WK], on=WK).race_id.nunique())
        ev = {c: e["ev_" + c].fillna(-1.0).to_numpy() for c in self.cols}
        self.n = int((ev["now"] >= 1).sum())
        self.pick, self.line = {}, {}
        for c in self.cols:
            m = np.zeros(len(e), bool)
            m[np.argsort(-ev[c], kind="stable")[: self.n]] = True
            self.pick[c], self.line[c] = m, ev[c] >= 1


# ---------- 参考: 211 の参考の買い ----------
def reference_buys(f: pd.DataFrame) -> dict:
    """前日の「p × 値動きの見込み × 予想オッズ > 0.9・20 倍以下・1 レース 1 頭」を、今と新しい補正で並べる(合否に使わない)。"""
    B, W, WP = R.B, R.W, R.WP
    B.R.configure()
    W.TPS = (B.R.TP,)
    B.D.panel, B.D.LAST, B.D.OUT, B.R.OUT1 = lambda: R.panel(Y.LAST), Y.LAST, WP, WP / "dev_r1"
    d = B.R.frame()
    x = d.merge(f[[*KEYS, "now", "deep"]], on=KEYS, how="left", validate="one_to_one")
    x = x[x[["now", "deep"]].notna().all(axis=1).groupby(x.race_id).transform("all")].reset_index(drop=True)
    h, bets = R.panel(Y.LAST), {}
    for c in ("now", "deep"):
        o = B.R.base_all(x.drop(columns=["now", "deep"]).assign(f=x[c]), Y.LAST)
        b = B.prev_bets(o)
        bets[c] = B.settle(b[b.year.isin(list(Y.DEV))], h)
    return B.summary(bets["deep"], bets["now"], 0.05)


# ---------- 判定 ----------
def one(f: pd.DataFrame, mixed: pd.DataFrame, tp: str) -> dict:
    y = Timed(f, tp)
    full = y.judge(y.y)
    r = Y.compare(y, "deep", "now", 2.241, full)  # 2 つの時点を同時に見るので 97.5% の幅
    d = y.d.assign(f_old=y.d.now, f_new=y.d.deep)
    acc = R.accuracy(d, Y.DEV)
    r["conditions"]["3_accuracy_2016_2018_better"] = R.accuracy(d, range(2016, 2019))["diff"] < 0
    lost = y.d[KEYS].merge(mixed[[*KEYS, "deep"]], on=KEYS, how="left", validate="one_to_one").deep.to_numpy()
    p, m = full[0], y.year[y.dev]
    return {"name": TPS[tp], "races": y.races, "races_without_f": y.dropped, "bets": y.n, **r, "pass": all(r["conditions"].values()),
            "level": {c: Y.level(y, c, p) for c in ("now", "both", "final", "deep")}, "accuracy": acc,
            "accuracy_final_with_shuffled_reads": R.accuracy(d.assign(f_new=lost), Y.DEV)["diff"],
            "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)),
            "by_year_ev100": {int(k): {c: [int((y.line[c] & (m == k)).sum()), round(float((p * y.odds)[y.line[c] & (m == k)].mean()), 4), round(float(y.pay[y.line[c] & (m == k)].mean()), 4)]
                                       for c in ("now", "deep")} for k in Y.DEV}}


def dev() -> None:
    target = R.once("r20-dev.json")
    f, info = ready()
    rep = {"weights": info}
    mixed, _ = ready_again(f, info)
    rep["arms"] = {tp: one(f, mixed, tp) for tp in TPS}
    rep["pass"] = [tp for tp in TPS if rep["arms"][tp]["pass"]]
    rep["reference_211"] = reference_buys(f)
    R.dump(target, rep)


def ready_again(f: pd.DataFrame, info: dict) -> tuple[pd.DataFrame, dict]:
    """過去走の点数だけをレースの中で入れ替えた対照。"""
    import r19
    return r19.arms(f.drop(columns=["pool", "deep"]), shuffle=True)


def by_hand(f: pd.DataFrame, tp: str, col: str) -> set:
    """買い目を、1 レースずつ素朴に計算し直したもの(物差しの対象のレースだけで比べる)。"""
    h = pd.read_parquet(R.WP / "panel.parquet", columns=[*WK, "horse_id", "year", "jump", f"{tp}_win", f"{tp}_place", *([f"{tp}_lead"] if tp != "prev" else [])],
                        filters=[("year", ">=", Y.DEV[0]), ("year", "<=", Y.LAST)])
    h = h.merge(f[[*KEYS, col]], on=KEYS, how="left")
    out = set()
    for rid, g in h[~h.jump].groupby("race_id"):
        o, lead = g[f"{tp}_win"].to_numpy(float), g[f"{tp}_lead"].to_numpy(float) if tp != "prev" else np.array([99.0])
        if len(g) < 5 or not (o > 0).all() or not (g[f"{tp}_place"] > 0).all() or not (lead >= 30).all() or len(set(lead)) != 1 or g[col].isna().any():
            continue
        s = np.exp(g[col].to_numpy(float)) / o
        out |= {(rid, int(n)) for n, e in zip(g.horse_number, s / s.sum() * o, strict=True) if e >= 1.0}
    return out


def check() -> None:
    f, info = ready()
    feats = json.loads((OUT / "feats.json").read_text())
    print({"rows": len(f), "nan": int(f[["now", "both", "final", "deep"]].isna().sum().sum()), "cols": len(feats), "body": sorted(BODY & set(feats)), "b": info[Y.LAST]})
    old = json.loads((Y.ROOT / "docs/roi-loop-20261211/r19-dev.json").read_text())
    panel = R.panel
    for tp in TPS:
        y = Timed(f, tp)
        if tp == "prev":  # 馬体重ありの組み立てが、第 19 回の記録と同じか
            print({"r19_same": R.accuracy(y.d.assign(f_old=y.d.w_final, f_new=y.d.w_deep), Y.DEV)["diff"] == old["arms"]["deep"]["accuracy"]["diff"]})
        keys = list(y.d.loc[y.dev, WK].itertuples(index=False, name=None))
        hand = by_hand(f, tp, "deep")
        mine = {(r, int(n)) for (r, n), on in zip(keys, y.line["deep"], strict=True) if on}
        inside = {(r, int(n)) for r, n in keys}
        x = panel(Y.LAST)
        on = x.started.astype(bool)  # 出走した馬の中だけで、払戻を逆の順に入れ替える
        x.loc[on, "res_win"] = x[on].groupby("race_id").res_win.transform(lambda v: v.to_numpy()[::-1])
        R.panel = lambda _last, x=x: x
        z = Timed(f, tp)
        R.panel = panel
        print({"tp": tp, "races": y.races, "without_f": y.dropped, "bets_now": y.n, "bets_new": int(y.line["deep"].sum()), "both_buy": int((y.line["now"] & y.line["deep"]).sum()),
               "same_by_hand": mine == hand & inside, "same_after_swapping_results": all(np.array_equal(y.pick[c], z.pick[c]) for c in ("now", "deep")),
               "results_changed": bool((y.y != z.y).any())}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "same":
        same(int(a[1]), int(a[2]))
    elif a[0] == "fit":
        fit([int(s) for s in a[1:]] or list(Y.SEEDS))
    elif a[0] == "simulate":
        f_, _ = ready()
        kept = Timed(f_, a[1])
        Y.OUT, Y.load = OUT / a[1], lambda: kept
        Y.simulate(a[2], int(a[3]), int(a[4]))
    else:
        {"text": text, "learn": learn, "check": check, "dev": dev}[a[0]]()
