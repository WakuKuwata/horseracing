"""過去の市場と予測の食い違いを、馬・騎手・調教師・血統・枠の分に同時に分け合って推定する(2026-12-23)。当日のオッズと着順は読まない。

1 走の食い違い(market_carry.gap)= それぞれの分の合計(レースの中で平均 0)+ その日だけの分、と置き、古い順に 1 レースずつ推定を直す。
- 直すとき、食い違いの残りを「まだ分かっていない度合い」に応じて分け合う(人気騎手の分を馬の分として数えない)。
- 推定は時間がたつほど 0 に戻る(馬の分は 500 日、ほかは 1500 日で 1/e)。
- あるレースの結果が次に使われるのは 7 日後から(market_carry と同じ)。
- 設定(PRIOR・NOISE・FADE)は最初に置いた値のまま。成績にも食い違いにも合わせていない。

3 列(どれも、同じレースの出走馬の平均を引く):
  gs_horse   馬・馬 × 芝ダート・馬 × 芝ダート × 距離帯
  gs_people  騎手・調教師・騎手 × 調教師・騎手 × 競馬場
  gs_ground  父系・母父系(それぞれ × 芝ダート × 距離帯)・競馬場 × 芝ダート × 距離 × 枠

    live/.venv/bin/python -m scripts.stable_base2007.gap_split build
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from scripts.validation_ledger import ROOT

from . import market_carry as C
from . import place_stage as P
from . import skb_text as K
from .build import require

FILE = ROOT / "artifacts/stable-base2007/gap-split/features.parquet"
COLUMNS = ["gs_horse", "gs_people", "gs_ground"]
NOISE = 0.45
#: part: (column, variance before anything is known, days to fall to 1/e)
PRIOR = {"h": (0, 0.12, 500), "hs": (0, 0.03, 500), "hd": (0, 0.03, 500), "j": (1, 0.01, 1500), "t": (1, 0.01, 1500), "jt": (1, 0.01, 1500),
         "jv": (1, 0.004, 1500), "sl": (2, 0.003, 1500), "dl": (2, 0.003, 1500), "fr": (2, 0.002, 1500)}


def parts(data):
    s = {k: data[k].astype(str).reset_index(drop=True) for k in (
        "horse_id", "jockey_id", "trainer_id", "track_code", "venue_code", "distance", "frame", "sire_line", "damsire_line")}
    band = s["track_code"] + "/" + pd.cut(data.distance.astype(float), [0, 1300, 1700, 2100, 9999], labels=False).astype(str).reset_index(drop=True)
    join = lambda *a: a[0].str.cat(a[1:], sep="/")  # noqa: E731
    return {"h": s["horse_id"], "hs": join(s["horse_id"], s["track_code"]), "hd": join(s["horse_id"], band), "j": s["jockey_id"], "t": s["trainer_id"],
            "jt": join(s["jockey_id"], s["trainer_id"]), "jv": join(s["jockey_id"], s["venue_code"]), "sl": join(s["sire_line"], band),
            "dl": join(s["damsire_line"], band), "fr": join(s["venue_code"], s["track_code"], s["distance"], s["frame"])}


def estimate(ids, race, day, gap, lag=K.LAG_DAYS):
    """n x 3, before each race, from races at least `lag` days older. Rows: whole races together, days ascending."""
    require((np.diff(day) >= 0).all(), "GAP_SPLIT_DAY_ORDER")
    start = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1, len(race)]
    require(len(start) - 1 == len(pd.unique(race)), "GAP_SPLIT_RACE_ORDER")
    names = list(ids)
    keys = [ids[k].to_numpy() for k in names]
    column, prior, fade = (list(x) for x in zip(*(PRIOR[k] for k in names), strict=True))
    known, out, spans, done = [{} for _ in names], np.zeros((len(race), len(COLUMNS))), list(zip(start[:-1], start[1:], strict=True)), 0

    def now(k, key, t):
        v = known[k].get(key)
        if v is None:
            return 0.0, prior[k]
        a = math.exp((v[2] - t) / fade[k])
        return v[0] * a, prior[k] - (prior[k] - v[1]) * a * a

    for a, b in spans:
        t = day[a]
        while day[spans[done][0]] <= t - lag:
            x, y = spans[done]
            done += 1
            if not np.isfinite(gap[x:y]).all():
                continue
            u = day[x]
            state = [[now(k, keys[k][r], u) for k in range(len(names))] for r in range(x, y)]
            total = np.array([sum(m for m, _ in row) for row in state])
            left = gap[x:y] - (total - total.mean())
            for r, row, z in zip(range(x, y), state, left, strict=True):
                scale = sum(p for _, p in row) + NOISE
                for k, (m, p) in enumerate(row):
                    share = p / scale
                    known[k][keys[k][r]] = (m + share * z, p * (1 - share), u)
        for r in range(a, b):
            for k in range(len(names)):
                out[r, column[k]] += now(k, keys[k][r], t)[0]
        out[a:b] -= out[a:b].mean(0)
    return out


def features(data, odds=None):
    order = np.lexsort((data.horse_number.astype(int), data.race_id.astype(str), pd.to_datetime(data.race_date)))
    value = C.gap(data, C.prices(data) if odds is None else odds)
    d = data.iloc[order]
    x = estimate(parts(d), d.race_id.astype(str).to_numpy(), pd.to_datetime(d.race_date).to_numpy().astype("datetime64[D]").astype(int), value[order])
    out = np.empty_like(x)
    out[order] = x
    return pd.DataFrame(out, columns=COLUMNS, index=data.index)


def build():
    require(not FILE.exists(), "GAP_SPLIT_EXISTS")
    data, _ = P.frame()
    odds = C.prices(data)
    f = features(data, odds)
    cut = pd.Timestamp("2024-06-01")  # prices from then on are changed: nothing before the lag has passed may move
    late = (pd.to_datetime(data.race_date) >= cut).to_numpy()
    own = (pd.to_datetime(data.race_date) < pd.Timestamp("2024-09-01")).to_numpy() & (pd.to_datetime(data.race_date) >= pd.Timestamp("2021-01-01")).to_numpy()
    d = data.loc[own]
    a, b = (features(d, np.where(late[own], o, odds[own])) for o in (odds[own], np.random.default_rng(0).uniform(1.5, 80, own.sum())))
    seen = (pd.to_datetime(d.race_date) < cut + pd.Timedelta(days=K.LAG_DAYS)).to_numpy()
    require((a[seen] == b[seen]).all(axis=None) and not (a[~seen] == b[~seen]).all(axis=None), "GAP_SPLIT_SEES_THE_FUTURE")
    FILE.parent.mkdir(parents=True)
    pd.concat([data[["race_id", "horse_id"]].astype(str), f], axis=1).to_parquet(FILE, index=False)
    return {"rows": len(f), "sd": f.std().round(3).to_dict()}


if __name__ == "__main__":
    print(json.dumps(build()))
