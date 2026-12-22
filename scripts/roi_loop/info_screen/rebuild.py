"""選別に通った 2 つ(前日 + 調教 C・30 分前 + 全部 A)で、画面の買い方の回収率が上がるか(2026-12-19・第 10 回)。

  training/.venv/bin/python scripts/roi_loop/info_screen/rebuild.py fit TP SEED   # 補正 f を 2001〜2026 で毎年学び直し(TP = prev | tyb)
  training/.venv/bin/python scripts/roi_loop/info_screen/rebuild.py extra         # 前日: 学習表の外の馬にも f(保存したモデルで)
  training/.venv/bin/python scripts/roi_loop/info_screen/rebuild.py predict       # 前日: 的中の確率と補正 r(2003〜2026)。今の予測の再現も確かめる
  training/.venv/bin/python scripts/roi_loop/info_screen/rebuild.py dev           # 開発 2010〜2018 の判定(2019 年以降の結果は読まない)
  training/.venv/bin/python scripts/roi_loop/info_screen/rebuild.py score         # 2019〜2026-11-08 で 1 回だけ

決まりは docs/roi-loop-20261211/info-rebuild-prereg.json。買い方は作り直さず、いま画面に出している決め方に固定し、
補正だけを替えて比べる(開発の年で買い方を選び直すと、開発の年をもう一度使うことになるため)。
- 前日: 参考の買い(211)と同じ「期待値 = p × r × 予想オッズ > 0.9・20 倍以下・レースで 1 頭」。p・r は第 7 回と同じ作り(r7/pred が今の値)。
- 30 分前: 直前の期待値(222)と同じ「p = 市場の比 × exp(f) をレースで合計 1・期待値 = p × オッズ ≥ 1.0・全馬・判断が発走 30 分前以内」。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen as S  # noqa: E402

E, D, N, r6 = S.E, S.D, S.N, S.r6
sys.path.insert(0, str(S.ROOT / "scripts/roi_loop/winplace"))
import dev_r1 as R  # noqa: E402
import frames as W  # noqa: E402

F = E.F  # scripts/roi_loop/timed/fit.py(今の 30 分前の f の置き場所)

ROOT, KEYS, WK = S.ROOT, S.KEYS, W.KEYS  # KEYS = レース・馬 ID(f の表)・WK = レース・馬番(研究パネル)
WP = ROOT / "artifacts/roi_loop/winplace"
OUT = ROOT / "artifacts/roi_loop/info_screen/rebuild"
DOC = ROOT / "docs/roi-loop-20261211"
ARM = {"prev": ("C", False), "tyb": ("A", True)}
FIRST, LAST, END = 2001, 2026, pd.Timestamp("2026-11-08")
DEV, SCORE = range(2010, 2019), range(2019, 2027)
ALPHA = 0.05 / 110  # 第 10 回
BOOT, SEED = 20000, 20261219
PRED = ["M00_p_win", "M00_r_win", "M1_p_win", "M1_r_win"]


def full_panel() -> pd.DataFrame:
    return pd.read_parquet(WP / "panel.parquet")


# ---------- 補正 ----------
def fit(tp: str, seed: int) -> None:
    arm, w = ARM[tp]
    E.OUT = WP / "r7"  # 取消・除外の馬の行(1999〜2026)
    N.PARAMS.update(seed=seed, num_threads=3)
    h, e, feats = E.tables(w)
    xh, cols = S.extra(arm, h)
    xe, _ = S.extra(arm, e)
    h = pd.concat([h.reset_index(drop=True), xh[cols].reset_index(drop=True)], axis=1)
    e = pd.concat([e.reset_index(drop=True), xe[cols].reset_index(drop=True)], axis=1)
    feats = feats + cols
    out = OUT / tp
    (out / "f_nw").mkdir(parents=True, exist_ok=True)
    d, rows = h.race_date, []
    for y in range(FIRST, LAST + 1):
        s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= t1)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        bst.save_model(str(out / f"model_{seed}_{y}.txt"), num_iteration=bst.best_iteration)
        x = e[e.race_date.dt.year == y]
        for part, on in ((h.loc[pr], True), (x, False)):
            rows.append(part[KEYS + ["horse_number"]].assign(
                f=bst.predict(part[feats].astype(float), raw_score=True, num_iteration=bst.best_iteration), started=on))
        print(tp, seed, y, bst.best_iteration, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / "f_nw" / f"f_{seed}.parquet", index=False)
    (out / f"feats_{seed}.json").write_text(json.dumps(feats))


def extra() -> None:
    """前日の対象で学習表の外にいる馬(第 7 回の extra_x)に、保存したモデルで f を付ける。"""
    x = pd.concat([pd.read_parquet(WP / "dev_r1/extra_x.parquet"), pd.read_parquet(WP / "r7/extra_x.parquet")], ignore_index=True)
    x = x.merge(full_panel()[KEYS + ["horse_number", "race_date"]], on=KEYS, how="left", validate="one_to_one")
    xa, cols = S.extra("C", x)
    x = pd.concat([x.reset_index(drop=True), xa[cols].reset_index(drop=True)], axis=1)
    x["year"] = x.race_id.str[:4].astype(int)
    f = []
    for s in D.SEEDS:
        feats = json.loads((OUT / "prev" / f"feats_{s}.json").read_text())
        for y, g in x.groupby("year"):
            b = lgb.Booster(model_file=str(OUT / "prev" / f"model_{s}_{y}.txt"))
            f.append(g[WK + ["horse_id"]].assign(seed=s, f=b.predict(g[feats].astype(float), raw_score=True)))
    pd.concat(f, ignore_index=True).to_parquet(OUT / "prev" / "extra_f.parquet", index=False)
    print(json.dumps({"rows": len(x)}))


def _configure(where: Path) -> None:
    W.TPS = (R.TP,)
    D.panel, D.LAST, D.OUT, R.OUT1 = full_panel, LAST, where, where
    E.FIRST, E.LAST = FIRST, LAST


def predict() -> None:
    R.configure()
    _configure(WP / "r7/all")  # 今の補正で、第 7 回の予測を作り直せるか(作り方の確認)
    old = R.base_all(R.frame(), LAST)
    ref = pd.read_parquet(WP / "r7/pred.parquet")
    same = old[WK].reset_index(drop=True).equals(ref[WK]) and np.array_equal(old[PRED].to_numpy(), ref[PRED].to_numpy())
    if not same:
        raise SystemExit("OLD_PRED_NOT_REPRODUCED")
    _configure(OUT / "prev")
    o = R.base_all(R.frame(), LAST)
    o[WK + ["race_date", "year", "n", "Ow"] + PRED].to_parquet(OUT / "prev_pred.parquet", index=False)
    print(json.dumps({"old_reproduced": True, "rows": len(o)}))


# ---------- 買い目 ----------
def prev_bets(o: pd.DataFrame) -> pd.DataFrame:
    o = o.sort_values(WK).reset_index(drop=True)
    rid = pd.factorize(o.race_id)[0]
    m = D.pick((o.M1_p_win * o.M1_r_win * o.Ow).to_numpy(), o.Ow.to_numpy(), rid, 0.9, 20, "top1", strict=True)
    return o.loc[m, WK + ["year"]]


def tyb_frame() -> pd.DataFrame:
    """30 分前の対象(判断が発走 30 分前以内)・今の f と新しい f(seed 1〜5 の平均)。両方の f がそろうレースだけ。"""
    h = full_panel()
    u = W.universe(h, "tyb")
    u = u[(u.year >= 2003) & (u.lead <= 30)].merge(h[WK + ["horse_id"]], on=WK, how="left", validate="one_to_one")
    for name, src in (("f_old", F.OUT), ("f_new", OUT / "tyb" / "f_nw")):
        fs = [pd.read_parquet(src / f"f_{s}.parquet")[KEYS + ["f"]].drop_duplicates(KEYS).rename(columns={"f": f"g{s}"}) for s in D.SEEDS]
        for f in fs:
            u = u.merge(f, on=KEYS, how="left", validate="one_to_one")
        g = [f"g{s}" for s in D.SEEDS]
        u[name] = u[g].mean(axis=1).where(u[g].notna().all(axis=1))
        u = u.drop(columns=g)
    ok = u[["f_old", "f_new"]].notna().all(axis=1).groupby(u.race_id).transform("all")
    return u[ok].sort_values(WK).reset_index(drop=True)


def tyb_bets(u: pd.DataFrame, col: str) -> pd.DataFrame:
    p = r6._softmax((np.log(u.qw) + u[col]).to_numpy(), u.race_id)
    return u.loc[p * u.Ow.to_numpy() >= 1.0, WK + ["year"]]


def books(years: range) -> dict[str, dict[str, pd.DataFrame]]:
    old_prev = pd.read_parquet(WP / "r7/pred.parquet")
    new_prev = pd.read_parquet(OUT / "prev_pred.parquet")
    if not old_prev[WK].equals(new_prev[WK]):
        raise SystemExit("PREV_ROWS_DIFFER")
    u = tyb_frame()
    raw = {"prev": {"old": prev_bets(old_prev), "new": prev_bets(new_prev)},
           "tyb": {"old": tyb_bets(u, "f_old"), "new": tyb_bets(u, "f_new")}}
    return {tp: {k: b[b.year.isin(list(years))] for k, b in v.items()} for tp, v in raw.items()}


# ---------- 精算と区間 ----------
def settle(bets: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    s = W.settle(panel, bets[WK].assign(kind="win", stake=100.0))
    return s.assign(day=s.race_date.dt.normalize(), hit=(s.paid > 0) * 1.0, valid=s.status.eq("valid") * 1.0)


def summary(s_new: pd.DataFrame, s_old: pd.DataFrame, alpha: float) -> dict:
    days = np.union1d(s_new.day.unique(), s_old.day.unique())
    agg = [s.groupby("day")[["cost", "paid"]].sum().reindex(days, fill_value=0.0).to_numpy() for s in (s_new, s_old)]
    est = [a[:, 1].sum() / a[:, 0].sum() for a in agg]
    rng = np.random.default_rng(SEED)
    bt = np.empty((BOOT, 2))
    for i in range(0, BOOT, 2000):
        wgt = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), min(2000, BOOT - i)).astype(float)
        a, b = wgt @ agg[0], wgt @ agg[1]
        bt[i:i + len(wgt)] = np.c_[a[:, 1] / a[:, 0], a[:, 1] / a[:, 0] - b[:, 1] / b[:, 0]]
    se = bt.std(0, ddof=1)
    t0 = (bt[:, 0] - est[0]) / se[0]
    t1 = (bt[:, 1] - (est[0] - est[1])) / se[1]
    by = lambda s: {int(y): float(g.paid.sum() / g.cost.sum()) for y, g in s.groupby(s.race_date.dt.year)}  # noqa: E731
    return {"new": {"roi": float(est[0]), "bets": int(s_new.valid.sum()), "hits": int(s_new.hit.sum()), "races": int(s_new.race_id.nunique()),
                    "hit_rate": float(s_new.hit.sum() / s_new.valid.sum()), "lower": float(est[0] - np.quantile(t0, 1 - alpha) * se[0]),
                    "by_year": by(s_new)},
            "old": {"roi": float(est[1]), "bets": int(s_old.valid.sum()), "hits": int(s_old.hit.sum()), "races": int(s_old.race_id.nunique()),
                    "hit_rate": float(s_old.hit.sum() / s_old.valid.sum()), "by_year": by(s_old)},
            "diff": {"roi": float(est[0] - est[1]), "lower95": float(est[0] - est[1] - np.quantile(t1, 0.95) * se[1])},
            "days": int(len(days))}


def dev() -> None:
    target = DOC / "info-rebuild-dev.json"
    if target.exists():
        raise SystemExit("ALREADY_JUDGED")
    panel = full_panel()
    panel = panel[panel.year <= 2018]  # 2019 年以降の結果は読まない
    rep = {}
    for tp, b in books(DEV).items():
        r = summary(settle(b["new"], panel), settle(b["old"], panel), 0.05)
        r["go"] = bool(r["new"]["roi"] >= r["old"]["roi"])
        rep[tp] = r
        print(tp, json.dumps({k: (v if k != "new" and k != "old" else {kk: vv for kk, vv in v.items() if kk != "by_year"}) for k, v in r.items()}), flush=True)
    rep["judged_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    target.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


def score() -> None:
    target = DOC / "info-rebuild.json"
    if target.exists():
        raise SystemExit("ALREADY_SCORED")
    go = json.loads((DOC / "info-rebuild-dev.json").read_text())
    panel = full_panel()
    panel = panel[panel.race_date <= END]
    rep = {}
    for tp, b in books(SCORE).items():
        if not go[tp]["go"]:
            rep[tp] = {"skipped": "DEV_NOT_GO"}
            continue
        r = summary(settle(b["new"], panel), settle(b["old"], panel), ALPHA)
        n = r["new"]
        r["conditions"] = {"lower_ge_090": bool(n["lower"] >= 0.90), "bets_ge_300": bool(n["bets"] >= 300),
                           "hits_ge_30": bool(n["hits"] >= 30), "roi_ge_old": bool(r["diff"]["roi"] >= 0)}
        r["verdict"] = "REPLACE" if all(r["conditions"].values()) else "NONE"
        rep[tp] = r
        print(tp, json.dumps({"new": {k: v for k, v in n.items() if k != "by_year"}, "old_roi": r["old"]["roi"], "diff": r["diff"], "verdict": r["verdict"]}), flush=True)
    rep["scored_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    target.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"fit": lambda: fit(a[1], int(a[2])), "extra": extra, "predict": predict, "dev": dev, "score": score}[a[0]]()
