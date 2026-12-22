"""馬体重の列(2026-12-22)。前走までの体重(朝に使える)と、当日の体重(発走の約 60〜70 分前に公表)を分けて作る。

- 出所:JRDB の成績(SED)の馬体重と増減。1999〜2026-11-08・障害の走りも含む。当日の値は、発走前に配られる TYB と照らす(check)。
- 前走までの列は、対象のレースの 7 日以上前の走りだけから作る(成績の正式版が翌週に出るため)。
- 体重は 300〜700kg だけを使い、それ以外(未計測の 0・999)は空にする。増減は、体重が空なら空・前走比が無い馬(初出走など)も空。

past(前走まで・6 列): 前走の体重 / 前走での増減 / 前走 − 近 5 走の平均 / 前走 − 初めての走り / 斤量 ÷ 前走の体重 / 前走の体重 − 同じレースの馬の平均
today(当日・6 列): 当日の体重 / 公表の増減 / 当日 − 近 5 走の平均 / 当日 − 7 日以上前の前走 / 斤量 ÷ 当日の体重 / 当日の体重 − 同じレースの馬の平均

    live/.venv/bin/python -m scripts.stable_base2007.body_weight runs    # 1 走 1 行
    live/.venv/bin/python -m scripts.stable_base2007.body_weight check   # 埋まり具合・TYB との一致・未来を見ていないこと(着順は使わない)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records

from scripts import validation_ledger as vl
from scripts.jrdb_loop_probe197 import common as J

from . import place_stage as P
from . import second_stage_registered as R
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/body-weight"
RAW = ROOT / "artifacts/roi_loop/timed/raw/SED"
RECORD, LIMITS, RECENT = 374, (300, 700), 5
PAST = ["bw_last", "bw_last_diff", "bw_last_dev5", "bw_last_growth", "bw_last_load", "bw_last_field"]
TODAY = ["bw_today", "bw_today_diff", "bw_today_dev5", "bw_today_gap", "bw_today_load", "bw_today_field"]
COLUMNS = {"past": PAST, "today": [*PAST, *TODAY]}


def clean(weight):
    w = np.asarray(weight, float)
    return np.where((w >= LIMITS[0]) & (w <= LIMITS[1]), w, np.nan)


def signed(raw):
    """"+ 4" / "-12" / "  0" -> number; blanks and anything else -> missing."""
    s = raw.decode("ascii", "replace").replace(" ", "")
    return float(s) if s.lstrip("+-").isdigit() else np.nan


def one_day(day):
    files = sorted((RAW / day).glob("SED*.txt"), key=lambda f: f.stat().st_mtime)
    require(len(files) == 1 or day in ("20261107", "20261108"), f"BODY_WEIGHT_DAY: {day}")  # preliminary and official copies
    records, rejected, _ = split_records(files[-1].read_bytes(), RECORD)
    require(not rejected, f"BODY_WEIGHT_FRAMING: {day}")
    rows = []
    for _, _, d in records:
        race, horse = J.race_and_horse(d, pd.Timestamp(day))
        if race is not None:
            rows.append({"race_id": race, "horse_id": horse, "horse_number": J.number(d, 9, 2), "day": pd.Timestamp(day), "weight": J.number(d, 333, 3), "diff": signed(d[335:338])})
    return rows


def build():
    days = sorted(p.name for p in RAW.iterdir() if p.name.isdigit())
    with ProcessPoolExecutor(6) as pool:
        t = pd.DataFrame([r for rows in pool.map(one_day, days, chunksize=40) for r in rows])
    t = t.dropna(subset=["horse_id"])
    require(not t.duplicated(["race_id", "horse_id"]).any(), "BODY_WEIGHT_KEYS")
    t["weight"] = clean(t.weight)
    t["diff"] = t["diff"].where(t.weight.notna() & t["diff"].abs().lt(100))
    t = t.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    HOME.mkdir(parents=True, exist_ok=True)
    t.to_parquet(HOME / "runs.parquet", index=False)
    return t


def features(data, runs, arm="today", lag=K.LAG_DAYS):
    """Columns of one arm in the order of `data` (whole races; needs carried_weight). `runs` sorted by horse, day."""
    t = runs.loc[runs.weight.notna()].reset_index(drop=True)
    g = t.groupby("horse_id").weight
    t["mean5"] = g.rolling(RECENT, min_periods=1).mean().reset_index(level=0, drop=True)
    t["first"] = g.transform("first")
    at = K.link(data.reset_index(drop=True), t, lag)[:, 0]
    pick = lambda c: np.where(at >= 0, t[c].to_numpy(float)[at], np.nan)  # noqa: E731
    race = data.race_id.to_numpy()
    field = lambda v: v - pd.Series(v).groupby(race).transform("mean").to_numpy()  # noqa: E731
    load, last, mean5 = data.carried_weight.to_numpy(float), pick("weight"), pick("mean5")
    out = {"bw_last": last, "bw_last_diff": pick("diff"), "bw_last_dev5": last - mean5, "bw_last_growth": last - pick("first"),
           "bw_last_load": load / last, "bw_last_field": field(last)}
    if arm == "today":
        own = runs.set_index(R._key(runs))[["weight", "diff"]].reindex(R._key(data))
        now = own.weight.to_numpy(float)
        out |= {"bw_today": now, "bw_today_diff": own["diff"].to_numpy(float), "bw_today_dev5": now - mean5, "bw_today_gap": now - last,
                "bw_today_load": load / now, "bw_today_field": field(now)}
    return pd.DataFrame(out, index=data.index)[COLUMNS[arm]].astype("float32")


def check():
    data, _ = P.frame()
    runs = pd.read_parquet(HOME / "runs.parquet")
    f = features(data, runs)
    some = data.loc[data.race_date.astype(str).str[:10].eq("2015-06-14")]
    require(len(some) > 100, "BODY_WEIGHT_CHECK_DAY")
    old = runs.loc[(runs.day <= pd.Timestamp("2015-06-07"))].reset_index(drop=True)
    pd.testing.assert_frame_equal(f.loc[some.index, PAST], features(some, old, "past"), check_exact=True)
    tyb = pd.read_parquet(ROOT / "artifacts/roi_loop/panel/tyb_marks_long.parquet")
    j = tyb[["race_id", "horse_number", "weight", "weight_diff"]].astype({"race_id": str, "horse_number": float})
    j = j.merge(runs, on=["race_id", "horse_number"], suffixes=("_tyb", ""), validate="one_to_one")
    j["weight_tyb"] = clean(j.weight_tyb)
    both, years = j.weight.notna() & j.weight_tyb.notna(), j.day.dt.year
    known = f.notna().groupby(data.half.to_numpy()).mean()
    return {"runs": len(runs), "rows": len(data), "tyb_rows": len(j), "tyb_known": round(float(j.weight_tyb.notna().mean()), 4),
            "same_weight": round(float((j.weight == j.weight_tyb)[both].mean()), 5),
            "same_by_year": (j.weight == j.weight_tyb)[both].groupby(years[both]).mean().round(4).to_dict(),
            "tyb_known_by_year": j.weight_tyb.notna().groupby(years).mean().round(3).to_dict(),
            "known": f.notna().mean().round(3).to_dict(), "lowest_half": known.min().round(3).to_dict(),
            "same_diff": round(float((j["diff"] == j.weight_diff)[j["diff"].notna() & j.weight_diff.notna()].mean()), 5),
            "range": f.describe().loc[["min", "mean", "max"]].round(3).to_dict()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("runs", "check"))
    if p.parse_args().command == "runs":
        print(len(build()))
    else:
        for k, v in check().items():
            print(k, json.dumps(v, ensure_ascii=False, default=str))
