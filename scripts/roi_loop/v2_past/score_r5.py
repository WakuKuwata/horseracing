"""第 5 回(過去データだけの判定): v2 + 今の単勝購入条件を、画面と同じ判断時点 15〜5 分前(TYB slot t15)で
2010〜2017 年に 1 回だけ採点する。購入条件と精算は第 4 回(score.py)と同じ。score.py は編集しない。

    live/.venv/bin/python scripts/roi_loop/v2_past/score_r5.py check   # 勝敗・払戻を読まない確認
    live/.venv/bin/python scripts/roi_loop/v2_past/score_r5.py score   # 1 回だけ

この条件は 2018〜2026 年の t15/t30 で選ばれたため、2018 年以降は使わない。2010〜2017 年の t15 は少なく、
勝敗を見る前から購入は 300 点未満と分かっている。事前登録どおり判定は NOT_ADOPTED で確定し、
数字は記述として残す(利用者選択・2026-12-14)。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.roi_loop.v2_past import score as S  # noqa: E402

ROUND = 5
S.ROUND = ROUND
S.ALPHA = 0.05 / (ROUND * (ROUND + 1))  # 0.001667
S.YEARS = list(range(2010, 2018))
S.SLOT = "t15"
S.LAST3 = [2015, 2016, 2017]
PRE = S.DOC / "past-cycle-r5-prereg.json"
RESULT = S.DOC / "past-cycle-r5.json"
FITS = [(S.OUT / "fits.json", list(range(2010, 2016))), (S.OUT / "fits-r5.json", [2016, 2017])]


def _fits_ok() -> None:
    for path, years in FITS:
        f = json.loads(path.read_text())
        S.require([r["year"] for r in f["fits"]] == years and f["start"] == 2007, f"FITS_MISMATCH {path.name}")
        S.require(all(S.sha(S.OUT / f"fit-{r['year']}/predictions.parquet") == r["predictions_sha256"]
                      and S.sha(S.OUT / f"fit-{r['year']}/model.txt") == r["model_sha256"] for r in f["fits"]),
                  "PREDICTIONS_CHANGED_SINCE_FIT")


def _context(x: pd.DataFrame) -> dict:
    """勝敗を読まない記述: t15 のレースがどんな日・レースに偏っているか。"""
    pr = pd.read_parquet(S.PRICES, columns=["day", "race_id", "slot"]).drop_duplicates(["race_id", "slot"])
    pr = pr[pr.day.astype(str).str[:4].astype(int).isin(S.YEARS)]
    per_day = pr.assign(t15=pr.slot.eq("t15")).groupby("day").t15.agg(["sum", "size"])
    with_t15 = per_day[per_day["sum"] > 0]
    races = x.drop_duplicates("race_id")
    return {"days_with_t15": int(len(with_t15)),
            "t15_share_on_those_days_median": float((with_t15["sum"] / with_t15["size"]).median()),
            "field_size_median": float(x.groupby("race_id").size().median()),
            "race_number_counts": races.race_id.str[-2:].value_counts().sort_index().to_dict()}


def check() -> None:
    _fits_ok()
    x = S.panel(with_paid=False)
    ev = pd.read_parquet(S.EVIDENCE)
    ev = ev[ev.slot == S.SLOT].set_index("race_id")
    lead = ev.post_min - ev.quote_min
    out = {y: {"races_scored": int(d.race_id.nunique()), "bets": int(d.buy.sum()),
               "lead_min_median": float(lead[lead.index.isin(d.race_id)].median()) if len(d) else None}
           for y, d in x.groupby("year")}
    tot = {"races_scored": int(x.race_id.nunique()), "bets": int(x.buy.sum()),
           "p_sum_per_race_max_dev": float((x.groupby("race_id").p_win.sum() - 1).abs().max()),
           "lead_min_quantiles": lead[lead.index.isin(x.race_id)].quantile([0, .1, .5, .9, 1]).to_dict()}
    print(json.dumps({"by_year": out, "total": tot, "context": _context(x)}, ensure_ascii=False, indent=1,
                     default=str))


def score() -> None:
    S.require(not RESULT.exists(), "ALREADY_SCORED(1 回だけ)")
    pre = json.loads(PRE.read_text())
    S.require(abs(pre["alpha"] - S.ALPHA) < 1e-12 and pre["years"] == S.YEARS, "PREREG_MISMATCH")
    S.require(all(S.sha(S.ROOT / f) == h for f, h in pre["code_sha256"].items()), "PREREG_CODE_CHANGED")
    S.require(all(S.sha(S.ROOT / f) == h for f, h in pre["data_sha256"].items()), "PREREG_DATA_CHANGED")
    _fits_ok()
    x = S.panel(with_paid=True)
    ret = x.paid.astype(float) / 100.0
    buy = x.buy
    day = pd.to_datetime(x.race_date)
    n = int(buy.sum())
    main = S._boot_lower(day, buy.astype(float), ret * buy)
    week = S._boot_lower(day.dt.to_period("W-SUN").dt.start_time, buy.astype(float), ret * buy)
    by = (ret * buy).groupby(x.year).sum() / buy.groupby(x.year).sum()
    z = ret[buy].sort_values(ascending=False).to_numpy().copy()
    z[:10] = 0
    last3 = buy & x.year.isin(S.LAST3)
    win = buy & (ret > 0)
    # 参考の基準(記述): 同じレースで「全馬に 100 円ずつ」買った回収率(このレース群の控除・偏りの目安)
    all_horses = float(ret.sum() / len(ret))
    res = {"round": ROUND, "alpha": S.ALPHA, "prereg_sha256": S.sha(PRE), "bets": n, "hits": int(win.sum()),
           "races": int(x.race_id.nunique()), **main,
           "by_year": {int(k): round(float(v), 4) for k, v in by.items()},
           "bets_by_year": {int(k): int(v) for k, v in buy.groupby(x.year).sum().items()},
           "last3_2015_2017": float(ret[last3].sum() / last3.sum()) if last3.any() else None,
           "top10_zeroed": float(z.sum() / len(z)),
           "sensitivity_week_block": {k: week[k] for k in ("se", "lower")},
           "describe_paid_at_tyb_price": float((x.low[win]).sum() / n),
           "describe_all_horses_same_races": all_horses,
           "describe_mean_tyb_odds_of_bets": float(x.low[buy].mean())}
    res["main_pass"] = res["lower"] > 1.0
    res["aux_pass"] = bool((by > 1.0).sum() >= 5 and (res["last3_2015_2017"] or 0) > 1.0
                           and res["top10_zeroed"] > 1.0)
    # 事前登録: 300 点未満は、主判定・補助の結果にかかわらず NOT_ADOPTED(数字は記述として残す)
    res["too_few_bets"] = n < S.MIN_BETS
    res["verdict"] = ("ADOPT_LIMITED" if res["main_pass"] and res["aux_pass"] and not res["too_few_bets"]
                      else "NOT_ADOPTED")
    res["scored_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"check": check, "score": score}[sys.argv[1]]()
