"""第 4 回(過去データだけの判定): v2 + 今の単勝購入条件を、判断時点 30〜15 分前(TYB)に置いて 2010〜2015 年で 1 回だけ採点する。

    live/.venv/bin/python scripts/roi_loop/v2_past/score.py check   # 勝敗・払戻を読まない確認(件数・充足・点数)
    live/.venv/bin/python scripts/roi_loop/v2_past/score.py score   # 1 回だけ

購入条件(api/src/horseracing_api/purchase_candidates.py と同じ定義):
- p × O > 1.20(等号を含めない)。p は v2 の勝率、O はその時点の TYB 単勝オッズ。
- モデル順位 = 1 + p がより高い馬の数 ≤ 3。
- 人気順位 = 1 + O がより低い馬の数。人気順位 − モデル順位 ≥ 3。
判断時点: TYB の取得が発走の 15 分超〜30 分以内(slot t30)。100 円ずつ・JRDB HJC の公式払戻で精算。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/roi_loop/v2_past"
DOC = ROOT / "docs/roi-loop-20261211"
PRE = DOC / "past-cycle-r4-prereg.json"
RESULT = DOC / "past-cycle-r4.json"
PRICES = ROOT / "artifacts/jrdb-morning-dataset/purchase-volume-replay-20261205-v1/older-prices.parquet"
EVIDENCE = PRICES.with_name("older-price-evidence.parquet")
MIN_BETS = 300
YEARS = list(range(2010, 2016))
LAST3 = [2013, 2014, 2015]
SLOT = "t30"
ROUND = 4
ALPHA = 0.05 / (ROUND * (ROUND + 1))  # 0.0025
BOOT = 10000
EV_MIN, MODEL_RANK_MAX, GAP_MIN = 1.20, 3, 3


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit(msg)


def panel(with_paid: bool) -> pd.DataFrame:
    preds = pd.concat([pd.read_parquet(OUT / f"fit-{y}/predictions.parquet") for y in YEARS], ignore_index=True)
    require(not preds.duplicated(["race_id", "horse_number"]).any(), "PRED_KEYS")
    cols = ["day", "race_id", "horse_id", "horse_number", "slot", "decision", "low"] + (["paid"] if with_paid else [])
    pr = pd.read_parquet(PRICES, columns=cols)
    pr = pr[(pr.slot == SLOT) & pr.day.astype(str).str[:4].astype(int).isin(YEARS)]
    require(not pr.duplicated(["race_id", "horse_number"]).any(), "PRICE_KEYS")
    x = preds.merge(pr.drop(columns=["day"]), on=["race_id", "horse_number"], how="left", suffixes=("", "_tyb"))
    n_pred = x.groupby("race_id").size()
    n_price = pr.groupby("race_id").size().reindex(n_pred.index).fillna(0)
    ok_race = (n_pred == n_price) & x.groupby("race_id").apply(
        lambda g: bool(g.low.notna().all() and (g.low > 0).all() and (g.horse_id == g.horse_id_tyb).all()))
    x = x[x.race_id.isin(ok_race[ok_race].index)].copy()
    x["year"] = x.race_date.str[:4].astype(int)
    g = x.groupby("race_id")
    x["model_rank"] = g.p_win.rank(method="min", ascending=False).astype(int)
    x["market_rank"] = g.low.rank(method="min", ascending=True).astype(int)
    x["ev"] = x.p_win * x.low
    x["buy"] = (x.ev > EV_MIN) & (x.model_rank <= MODEL_RANK_MAX) & (x.market_rank - x.model_rank >= GAP_MIN)
    return x.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)


def check() -> None:
    preds = pd.concat([pd.read_parquet(OUT / f"fit-{y}/predictions.parquet", columns=["race_date", "race_id"])
                       for y in YEARS])
    x = panel(with_paid=False)
    ev = pd.read_parquet(EVIDENCE)
    ev = ev[ev.slot == SLOT].set_index("race_id")
    lead = ev.post_min - ev.quote_min  # 発走の何分前に取得したか
    out = {}
    for y in YEARS:
        d = x[x.year == y]
        out[y] = {"races_predicted": int(preds[preds.race_date.str[:4] == str(y)].race_id.nunique()),
                  "races_scored": int(d.race_id.nunique()), "bets": int(d.buy.sum()),
                  "lead_min_median": float(lead[lead.index.isin(d.race_id)].median()) if len(d) else None}
    tot = {"races_scored": int(x.race_id.nunique()), "bets": int(x.buy.sum()),
           "p_sum_per_race_max_dev": float((x.groupby("race_id").p_win.sum() - 1).abs().max())}
    print(json.dumps({"by_year": out, "total": tot}, ensure_ascii=False, indent=1))


def _boot_lower(day: pd.Series, s: pd.Series, p: pd.Series) -> dict:
    """studentized: lower = roi − crit × se、crit は (boot − roi)/se の上側 1−α 分位点。"""
    S, P = s.groupby(day).sum().to_numpy(float), p.groupby(day).sum().to_numpy(float)
    roi = P.sum() / S.sum()
    rng = np.random.default_rng(20261213)
    boot = np.empty(BOOT)
    for i in range(BOOT):
        w = np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S)).astype(float)
        boot[i] = (w @ P) / (w @ S)
    require(np.isfinite(boot).all(), "BOOT_NOT_FINITE")
    se = boot.std(ddof=1)
    require(se > 0, "SE_ZERO")
    crit = float(np.quantile((boot - roi) / se, 1 - ALPHA))
    return {"roi": float(roi), "se": float(se), "crit": crit, "lower": float(roi - crit * se), "days": int(len(S))}


def score() -> None:
    require(not RESULT.exists(), "ALREADY_SCORED(1 回だけ)")
    pre = json.loads(PRE.read_text())
    require(abs(pre["alpha"] - ALPHA) < 1e-12 and pre["years"] == YEARS, "PREREG_MISMATCH")
    require(all(sha(ROOT / f) == h for f, h in pre["code_sha256"].items()), "PREREG_CODE_CHANGED")
    require(all(sha(ROOT / f) == h for f, h in pre["data_sha256"].items()), "PREREG_DATA_CHANGED")
    fits = json.loads((OUT / "fits.json").read_text())
    require([f["year"] for f in fits["fits"]] == YEARS and fits["start"] == 2007, "FITS_MISMATCH")
    require(all(sha(OUT / f"fit-{f['year']}/predictions.parquet") == f["predictions_sha256"]
                and sha(OUT / f"fit-{f['year']}/model.txt") == f["model_sha256"] for f in fits["fits"]),
            "PREDICTIONS_CHANGED_SINCE_FIT")
    x = panel(with_paid=True)
    ret = x.paid.astype(float) / 100.0  # HJC 公式払戻(100 円あたり)
    buy = x.buy
    day = pd.to_datetime(x.race_date)
    if buy.sum() < MIN_BETS:  # 事前登録: 300 点未満は判定不能=不採用(期間や条件を足して救わない)
        res = {"round": ROUND, "bets": int(buy.sum()), "verdict": "NOT_ADOPTED", "reason": "TOO_FEW_BETS"}
        RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(json.dumps(res, ensure_ascii=False))
        return
    main = _boot_lower(day, buy.astype(float), ret * buy)
    week = _boot_lower(day.dt.to_period("W-SUN").dt.start_time, buy.astype(float), ret * buy)
    by = (ret * buy).groupby(x.year).sum() / buy.groupby(x.year).sum()
    require(len(by.dropna()) == len(YEARS), "YEAR_WITHOUT_BETS")
    z = ret[buy].sort_values(ascending=False).to_numpy().copy()
    z[:10] = 0
    last3 = buy & x.year.isin(LAST3)
    win = buy & (ret > 0)
    res = {"round": ROUND, "alpha": ALPHA, "prereg_sha256": sha(PRE), "bets": int(buy.sum()),
           "hits": int(win.sum()), "races": int(x.race_id.nunique()), **main,
           "by_year": {int(k): round(float(v), 4) for k, v in by.items()},
           "bets_by_year": {int(k): int(v) for k, v in buy.groupby(x.year).sum().items()},
           "last3_2013_2015": float(ret[last3].sum() / last3.sum()),
           "top10_zeroed": float(z.sum() / len(z)),
           "sensitivity_week_block": {k: week[k] for k in ("se", "lower")},
           # 記述(判定に使わない): TYB の価格のまま払われたとした回収率
           "describe_paid_at_tyb_price": float((x.low[win]).sum() / buy.sum())}
    res["main_pass"] = res["lower"] > 1.0
    res["aux_pass"] = bool((by > 1.0).sum() >= 4 and res["last3_2013_2015"] > 1.0 and res["top10_zeroed"] > 1.0)
    res["verdict"] = "ADOPT_LIMITED" if res["main_pass"] and res["aux_pass"] else "NOT_ADOPTED"
    res["scored_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"check": check, "score": score}[sys.argv[1]]()
