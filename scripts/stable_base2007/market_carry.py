"""過去のレースで市場と予測が食い違った分を、次のレースに持ち越す列(2026-12-23)。当日のオッズは読まない。

- 1 走の食い違い = log(確定オッズの確率) − log(そのとき、それより前のデータだけで作った土台の予測の 1 着の確率)。同じレースの中で平均 0 にする。
  確定オッズが 1 頭でも欠けたレースは使わない。土台の予測は 2011-01 からあるので、食い違いも 2011-01 から。
- 使うのは対象のレースの 7 日以上前のレースだけ(成績の正式版が翌週に出るため。騎手・調教師も同じ)。

4 列(どれも最後に、同じレースの出走馬の平均を引く):
  mc_last    馬の前走の食い違い
  mc_mean3   馬の近 3 走の平均
  mc_jockey  その騎手が乗った馬の食い違いの、過去 365 日の合計 ÷(騎乗数 + 50)
  mc_trainer その調教師の馬の食い違いの、過去 365 日の合計 ÷(出走数 + 50)

    live/.venv/bin/python -m scripts.stable_base2007.market_carry check   # 埋まり具合と、未来・当日・直近 7 日を見ていないこと(着順は使わない)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import market_gap as G
from . import place_stage as P
from . import skb_text as K
from .build import require

COLUMNS = ["mc_last", "mc_mean3", "mc_jockey", "mc_trainer"]
WINDOW, SHRINK = 365, 50


def gap(data, odds):
    """log market share - log prediction, centred within the race; missing for a race with any missing price."""
    race = data.race_id.to_numpy()
    inverse = pd.Series(1.0 / np.where(np.asarray(odds, float) >= 1, odds, np.nan))
    whole = inverse.notna().groupby(race).transform("all")
    d = np.log(inverse) - np.log(data.win_probability.reset_index(drop=True))
    return (d - d.groupby(race).transform("mean")).where(whole).to_numpy()


def prices(data):
    p = pd.read_parquet(G.PANEL, columns=[*G.KEYS, "fin_win"])
    p.index = p.race_id.astype(str) + "#" + p.horse_number.astype(int).astype(str)
    require(p.index.is_unique, "CARRY_PRICE_KEYS")
    return p.fin_win.reindex(data.race_id.astype(str) + "#" + data.horse_number.astype(int).astype(str)).to_numpy(float)


def person(data, who, value, lag=K.LAG_DAYS):
    """Sum over the person's rides in (day - lag - WINDOW, day - lag], divided by their number + SHRINK; missing without any."""
    day = pd.to_datetime(data.race_date).to_numpy().astype("datetime64[D]").astype(int)
    out = np.full(len(data), np.nan)
    known = np.isfinite(value)
    for _, at in pd.Series(np.arange(len(data))).groupby(data[who].astype(str).to_numpy()):
        at = at.to_numpy()
        past = at[known[at]]
        past = past[np.argsort(day[past], kind="stable")]
        total = np.r_[0.0, np.cumsum(value[past])]
        last = np.searchsorted(day[past], day[at] - lag, side="right")
        first = np.searchsorted(day[past], day[at] - lag - WINDOW, side="right")
        n = last - first
        out[at] = np.where(n > 0, (total[last] - total[first]) / (n + SHRINK), np.nan)
    return out


def features(data, odds=None):
    """The four columns in the order of `data` (whole races, 2011-01 on, with the foundation's win_probability)."""
    value = gap(data, prices(data) if odds is None else odds)
    runs = pd.DataFrame({"horse_id": data.horse_id.astype(str).to_numpy(), "day": pd.to_datetime(data.race_date).to_numpy(), "gap": value})
    runs = runs.loc[np.isfinite(value)].sort_values(["horse_id", "day"], kind="stable").reset_index(drop=True)
    last, mean = K.last_and_mean(runs[["gap"]].to_numpy(), K.link(data.reset_index(drop=True), runs))
    out = pd.DataFrame({"mc_last": last[:, 0], "mc_mean3": mean[:, 0], "mc_jockey": person(data, "jockey_id", value),
                        "mc_trainer": person(data, "trainer_id", value)})
    race = data.race_id.to_numpy()
    return (out - out.groupby(race).transform("mean")).set_index(data.index)[COLUMNS].astype("float32")


def check():
    data, _ = P.frame()
    odds = prices(data)
    f = features(data, odds)
    day = pd.to_datetime(data.race_date)
    some = day.eq(pd.Timestamp("2019-06-02")).to_numpy()
    require(some.sum() > 100, "CARRY_CHECK_DAY")
    late = day.gt(pd.Timestamp("2019-05-26")).to_numpy()  # everything after the cut may change without moving that day's columns
    noise = np.random.default_rng(1).uniform(1.5, 90, len(data))
    other = data.assign(win_probability=np.where(late, 1 / noise, data.win_probability))
    pd.testing.assert_frame_equal(f.loc[some], features(other, np.where(late, noise[::-1], odds)).loc[some], check_exact=True)
    year = data.half.str[:4]
    return {"rows": len(data), "races_without_prices": int(data.race_id[~np.isfinite(gap(data, odds))].nunique()),
            "known": f.notna().mean().round(3).to_dict(), "known_by_year": f.notna().groupby(year).mean().round(3).T.to_dict(),
            "spread": f.std().round(4).to_dict()}


if __name__ == "__main__":
    for k, v in check().items():
        print(k, json.dumps(v, ensure_ascii=False))
