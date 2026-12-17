"""winplace-dev-v1 の改訂 1 回目(docs/roi-loop-20261211/winplace-dev-addendum-1.json)。前日だけ・均等 100 円だけ。

  training/.venv/bin/python scripts/roi_loop/winplace/dev_r1.py extra        # 初案で落ちたレースの馬の特徴と f
  training/.venv/bin/python scripts/roi_loop/winplace/dev_r1.py base | leak | fit SEED | judge

初案(dev.py・entries.py)は書き換えず、違うところだけをここに置く。2019 年以降は読み込む時点で捨てる。
"""
from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import entries as E  # noqa: E402
import frames as W  # noqa: E402
import r6  # noqa: E402

TP = "prev"
OUT1 = D.OUT / "dev_r1"
KEYS = W.KEYS
FIRST_P = E.FIRST + 1  # 学外の的中の確率がある最初の年
FIRST_M1 = FIRST_P + 1  # 補正の学習にも学外の確率だけを使うので、M1 は 1 年後から


def configure() -> None:
    """初案の共通部分(選び方・集計・比較)を、改訂の置き場所・前日・均等だけで使う。"""
    D.DEV, D.STAKES, W.TPS = OUT1, ("flat",), (TP,)
    train = D._train

    def registered(params, *a):  # 型 A の払戻の回帰も、登録どおり min_data_in_leaf = 2000
        return train(dict(params, min_data_in_leaf=D.PARAMS["min_data_in_leaf"]), *a)

    D._train = registered
    # 計算の向き(列・行)は実行時間で自動に選ばれ、型 A の払戻の回帰で末尾の桁(1e-17)が揺れる。固定して毎回同じ値にする
    D.PARAMS = dict(D.PARAMS, force_col_wise=True)
    D.round = lambda x, n=0: builtins.round(x, n) if n == 9 else x  # 判定は丸め前の値で行う(9 桁は選び方の同点の扱い)


def extra() -> None:
    """学習の表の条件(出走 5 頭以上・確定オッズあり)で落ちていた出走馬にも、保存したモデルで f を付ける。"""
    have = pd.read_parquet(D.OUT / "f_nw/f_1.parquet")[["race_id", "horse_id"]].assign(ok=True)
    u = W.universe(D.panel(), TP)
    u = u[u.year >= E.FIRST].merge(D.panel()[KEYS + ["horse_id"]], on=KEYS).merge(have, on=["race_id", "horse_id"], how="left")
    need = u[u.ok.isna()][KEYS + ["horse_id", "year"]]
    h, _, feats = E.tables(False)
    raw = pd.read_parquet(E.TABLE / "horses.parquet")
    code = {c: i for i, c in enumerate(sorted(raw.sex.dropna().unique()))}

    def rows(keys: pd.DataFrame) -> pd.DataFrame:
        x = keys.merge(raw.drop(columns=["horse_number", "year"], errors="ignore"), on=["race_id", "horse_id"], how="left", validate="one_to_one", indicator=True)
        if not x._merge.eq("both").all():
            raise SystemExit("HORSE_ROW_MISSING")
        for n in ("S_1999", "B_1999"):
            x = x.merge(pd.read_parquet(E.TABLE / f"{n}.parquet"), on=["race_id", "horse_id"], how="left", validate="one_to_one")
        x["sex"] = x.sex.map(code).fillna(-1).astype(int)
        return x

    known = h[h.race_date.dt.year <= D.LAST].sample(500, random_state=1).sort_values(KEYS)
    again = rows(known[["race_id", "horse_number", "horse_id"]])
    pd.testing.assert_frame_equal(again[feats].astype(float), known[feats].astype(float).reset_index(drop=True), check_exact=True)
    x = rows(need)
    f = []
    for s in D.SEEDS:
        for y, g in x.groupby("year"):
            b = lgb.Booster(model_file=str(D.OUT / f"f_nw/model_{s}_{y}.txt"))
            f.append(g[KEYS + ["horse_id"]].assign(seed=s, f=b.predict(g[feats].astype(float), raw_score=True)))
    OUT1.mkdir(parents=True, exist_ok=True)
    pd.concat(f, ignore_index=True).to_parquet(OUT1 / "extra_f.parquet", index=False)
    x[["race_id", "horse_id"] + feats].to_parquet(OUT1 / "extra_x.parquet", index=False)
    print(json.dumps({"rows": len(x), "races": int(x.race_id.nunique()), "known_rows_identical": len(known)}))


def frame(h: pd.DataFrame | None = None) -> pd.DataFrame:
    """dev.frame と同じ。ただし対象のレースを 1 つも落とさず、有効な券の払戻が欠けていれば止める。"""
    h = D.panel() if h is None else h
    d = W.universe(h, TP)
    d = d[d.year >= E.FIRST]
    ex = pd.read_parquet(OUT1 / "extra_f.parquet")
    cols = [f"f{s}" for s in D.SEEDS]
    for s, c in zip(D.SEEDS, cols):
        f = pd.concat([pd.read_parquet(D.OUT / f"f_nw/f_{s}.parquet")[KEYS + ["f"]], ex[ex.seed == s][KEYS + ["f"]]])
        d = d.merge(f.rename(columns={"f": c}), on=KEYS, how="left", validate="one_to_one")
    if d[cols].isna().any(axis=None):
        raise SystemExit("F_MISSING")
    d["f"] = d[cols].mean(axis=1)
    r = h[KEYS + ["horse_id", "started", "res_win", "res_place", "hjc_win_n", "hjc_place_n"]]
    d = d.drop(columns=cols).merge(r, on=KEYS, how="left", validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
    for k, o in (("win", "Ow"), ("place", "Op")):
        st = W.status(d, pd.Series(k, index=d.index))
        if (st == "unknown").any() or ((st == "valid") & d[f"res_{k}"].isna()).any():
            raise SystemExit("RESULT_UNKNOWN")
        d[f"st_{k}"] = st
        d[f"U_{k}"] = np.where(st == "valid", d[f"res_{k}"] / 100.0 / d[o], np.nan)
        d[f"rk_{k}"] = d.groupby("race_id")[o].rank(method="min")
    return d


def hit_probability(tr: pd.DataFrame, te: pd.DataFrame, m: str) -> dict[str, np.ndarray]:
    """tr だけで作った的中の確率。単勝は同着を 2 頭の的中と数えるため、合計 1 の値に「1 レースの的中の頭数」を掛ける。"""
    starts = np.flatnonzero(np.r_[True, tr.race_id.to_numpy()[1:] != tr.race_id.to_numpy()[:-1]])
    hit = (tr.U_win > 0).astype(float)
    y = (hit / hit.groupby(tr.race_id).transform("sum")).to_numpy()
    if not np.isfinite(y).all():
        raise SystemExit("RACE_WITHOUT_WINNER")

    def xw(z: pd.DataFrame) -> np.ndarray:
        return np.log(z.qw).to_numpy()[:, None] if m == "M00" else np.c_[np.log(z.qw), z.f]

    th = r6._clogit(xw(tr), y, starts)
    win = np.clip(r6._softmax(xw(te) @ th, te.race_id) * hit.sum() / len(starts), 1e-9, 1 - 1e-6)
    v = tr.U_place.notna().to_numpy()
    th = D.logistic(D._x_place(tr, m == "M1")[v], (tr.U_place.to_numpy()[v] > 0).astype(float))
    return {"win": win, "place": 1 / (1 + np.exp(-D._x_place(te, m == "M1") @ th))}


def base_all(d: pd.DataFrame, last: int) -> pd.DataFrame:
    """M00・M1 の学外の予測(2003〜last)。補正は、それより前の年の「学外の確率」と払戻だけで学ぶ。"""
    past, out = [], []
    for y in range(FIRST_P, last + 1):
        tr, te = d[d.year < y], d[d.year == y].copy()
        for m in ("M00", "M1"):
            for k, p in hit_probability(tr, te, m).items():
                te[f"{m}_p_{k}"] = p
        if y >= FIRST_M1:
            o = pd.concat(past, ignore_index=True)
            for k in D.KINDS:
                te[f"M00_r_{k}"] = tr[f"U_{k}"][tr[f"U_{k}"] > 0].mean()
                h = o[o[f"U_{k}"] > 0]
                g = lgb.train(r6.RHAT, lgb.Dataset(D._x_rhat(h, k, h[f"M1_p_{k}"].to_numpy()), h[f"U_{k}"].to_numpy()), r6.RHAT_ROUNDS)
                te[f"M1_r_{k}"] = np.clip(g.predict(D._x_rhat(te, k, te[f"M1_p_{k}"].to_numpy())), 0.2, 5)
            out.append(te)
        past.append(te[[c for c in te.columns if not c.startswith(("M00_r", "M1_r"))]])
    return pd.concat(out, ignore_index=True)


def design(o: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    matrix = E.matrix

    def with_extra(w: bool) -> tuple[pd.DataFrame, list[str]]:
        x, feats = matrix(w)
        e = pd.read_parquet(OUT1 / "extra_x.parquet")
        e[feats] = e[feats].astype("float32")
        return pd.concat([x, e[x.columns]], ignore_index=True), feats

    E.matrix = with_extra
    try:
        return D.design(TP, o)
    finally:
        E.matrix = matrix


def base() -> None:
    d = frame()
    o = base_all(d, D.LAST)
    o.to_parquet(OUT1 / f"base_{TP}.parquet", index=False)
    print(json.dumps({"races_in": int(d.race_id.nunique()), "rows": len(o), "races": int(o.race_id.nunique()), "years": [int(o.year.min()), int(o.year.max())]}))


def fit(seed: int) -> None:
    d, cols = design(pd.read_parquet(OUT1 / f"base_{TP}.parquet"))
    rows, infos = [], {}
    for y in range(D.DEV_FROM, D.LAST + 1):
        o, infos[y] = D.fit_year(d, cols, y, seed)
        rows.append(o)
        print(seed, y, infos[y], flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT1 / f"ab_{TP}_{seed}.parquet", index=False)
    (OUT1 / f"ab_{TP}_{seed}.json").write_text(json.dumps({"rounds": infos, "cols": cols}))


def leak(y: int = 2012) -> None:
    """年 y 以降の結果をレースの中で入れ替えても、年 y までの M00・M1・A・B が変わらない。"""
    h = D.panel()
    x, late = h.copy(), np.flatnonzero((h.year >= y).to_numpy())
    perm = late[np.lexsort((np.random.default_rng(7).random(len(late)), h.race_id.to_numpy()[late]))]
    order = late[np.argsort(h.race_id.to_numpy()[late], kind="stable")]
    for c in ("res_win", "res_place", "fin_win", "fin_place", "finish_order"):
        v = x[c].to_numpy().copy()
        v[order] = v[perm]
        x[c] = v
    got = []
    for z in (h, x):
        o = base_all(frame(z), y)
        full, cols = design(o)
        got.append((o.filter(regex="^M(00|1)_").to_numpy(), D.fit_year(full, cols, y, 1)[0].to_numpy(), o.U_win.fillna(-1).to_numpy()))
    parts = [np.array_equal(a, b) for a, b in zip(got[0][:2], got[1][:2])]
    same = all(parts)
    print(json.dumps({"year": y, "predictions_same": same, "m1_same": parts[0], "ab_same": parts[1], "results_changed": bool((got[0][2] != got[1][2]).any())}))
    if not same:
        raise SystemExit("LEAK")


def check_settlement(o: pd.DataFrame, b: D.Book, panel: pd.DataFrame, plans: list[tuple[int, dict]], book: dict) -> None:
    """買い目を登録した精算 frames.settle で券ごとに計算し直し、日ごとの金額・点数・的中と、当たり券の払戻の一覧を集計と照合する。"""
    bets = [o.loc[(o.year == y).to_numpy() & m, KEYS].assign(kind=k, stake=100.0) for y, masks in plans for k, m in masks.items()]
    s = W.settle(panel, pd.concat(bets, ignore_index=True))
    day = np.searchsorted(b.days, s.race_date.to_numpy())
    valid = s.status.eq("valid")
    want = {"cost": s.cost, "paid": s.paid, "n": valid * 1.0, "hits": (s.paid > 0) * 1.0, "refund": s.refund_yen}
    for c, v in want.items():
        got = np.bincount(day, weights=v.to_numpy(float), minlength=len(b.days))
        years = np.isin(b.day_year, [y for y, _ in plans])
        if np.abs(got - book[c])[years].max() > 1e-6:
            raise SystemExit(f"SETTLE_MISMATCH:{c}")
    t = book["tickets"]
    t = t[np.isin(b.day_year[t.day.to_numpy(int)], [y for y, _ in plans])]
    x = pd.DataFrame({"day": day, "paid": s.paid})[s.paid.to_numpy() > 0]
    if not np.allclose(*(z.sort_values(["day", "paid"])[["day", "paid"]].to_numpy(float) for z in (t, x)), rtol=0, atol=1e-6):
        raise SystemExit("SETTLE_MISMATCH:tickets")


def masks(o: pd.DataFrame, rid: np.ndarray, c: list) -> dict[str, np.ndarray]:
    m, kind, thr, wc, pc, unit, _ = c
    return {k: D.pick((o[f"{m}_{k}"] * o[price]).to_numpy(), o[price].to_numpy(), rid, thr, cap, unit)
            for k, price, cap in (("win", "Ow", wc), ("place", "Op", pc)) if kind in (k, "both")}


def verify(r: dict) -> None:
    """入れ子で選んだ買い方・最終案・今の買い方の 3 つを照合する。"""
    o, panel = D.oos(TP), D.panel()
    b = D.Book(o)
    nest = {int(y): c for y, c in r["chosen"].items() if c is not None}
    years = range(D.DEV_FROM, D.LAST + 1)
    if nest:
        parts = [(b.policy(c[0], tuple(c[1:6]), c[6]), b.day_year == y) for y, c in nest.items()]
        check_settlement(o, b, panel, [(y, masks(o, b.rid, c)) for y, c in nest.items()], D._sum(parts, b))
    if r["final_choice_2010_2018"]:
        c = r["final_choice_2010_2018"]["policy"]
        check_settlement(o, b, panel, [(y, masks(o, b.rid, c)) for y in years], b.policy(c[0], tuple(c[1:6]), c[6]))
    m = D.pick((o.M1_win * o.Ow).to_numpy(), o.Ow.to_numpy(), b.rid, 0.9, 20, "top1", strict=True)
    check_settlement(o, b, panel, [(y, {"win": m}) for y in years], b.current(TP))


def gate(r: dict, measure: dict) -> dict:
    """進む条件。すべて丸め前の値。(1) は最終案と、入れ子の各年で選ばれた案の両方。(4) は新しい買い方だけ上位 10 点を 0 にして、今の買い方の素の値と比べる。"""
    nest, cur, fin = r["nested_2013_2018"], r["current_2013_2018"], r["final_choice_2010_2018"]
    if nest is None or fin is None:
        return {"pass": False, "why": "NO_POLICY_CHOSEN"}
    used = {(c[0], k) for c in [fin["policy"], *r["chosen"].values()] if c is not None and c[0] != "M1" for k in (D.KINDS if c[1] == "both" else (c[1],))}
    c1 = all(measure[f"{k}:{m}-M1"]["U"][2] < 0 and measure[f"{k}:{m}-M1"]["R"][0] <= 0 for m, k in used)
    c = {"1": c1, "2": nest["roi"] >= 1, "3": r["diff_vs_current"]["diff"] > 0, "4": nest["roi_top10_zero"] >= cur["roi"]}
    return c | {"pass": all(c.values()), "checked_in_1": sorted(f"{k}:{m}" for m, k in used)}


def judge() -> None:
    D.measure()
    D.policy()
    r = json.loads((OUT1 / "policy.json").read_text())[TP]
    verify(r)
    g = gate(r, json.loads((OUT1 / "measure.json").read_text())[TP]) | {"settlement": "identical by day and ticket"}
    (OUT1 / "gate.json").write_text(json.dumps(g))
    print(json.dumps(g))


if __name__ == "__main__":
    configure()
    a = sys.argv[1:]
    {"extra": extra, "base": base, "leak": leak, "fit": lambda: fit(int(a[1])), "judge": judge}[a[0]]()
