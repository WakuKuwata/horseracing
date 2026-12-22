"""第 14 回: 過去走の「レースの流れ」(JRDB の SRB)から、流れに逆らった度合いの列を作る(2026-12-22)。

  training/.venv/bin/python scripts/roi_loop/info_screen/srb.py runs       # 1999〜2026 年の 1 走 1 行
  training/.venv/bin/python scripts/roi_loop/info_screen/srb.py features   # 対象の馬 1 頭 1 行(前走と近 3 走の平均)
  training/.venv/bin/python scripts/roi_loop/info_screen/srb.py check      # 埋まり具合・未来を見ていないこと(成績とは突き合わせない)

使う過去走は平地の完走だけで、レース日が対象の 7 日以上前のもの(SRB は翌週の木曜に出る)。1 走ごとの値:
- gap4 = 4 角で先頭との差(隊列の記号: 群が替わるごとに , と記号なし = 1・- = 2・= = 5)/ lane = 3・4 角で群の何頭分外にいたか
- move = 3 角から 4 角で詰めた差 / shape = 流れ(先頭の上がり 600m − それまでの 600m あたり)の、同じ場・馬場・距離の過去の平均との差
- ag_pace = 流れに逆らった度合い(前にいて流れが速い、後ろにいて遅いほど大きい)
- ag_race・ag_day = 前残りのレース(同じ日・場・馬場のほかのレース)で後ろにいた度合い。逆も同じ
- ag_lane4・ag_straight = 不利な馬場を通ったか(JRDB の内外の有利不利 × 通ったコース。2008 年 6 月ごろから)
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scrape/src")]
from horseracing_scrape.jrdb.decode import split_records

from scripts.jrdb_loop_probe197 import common as P

RAW = {"SED": ROOT / "artifacts/roi_loop/timed/raw/SED", "SRB": ROOT / "artifacts/jrdb/SRB"}
SIZE = {"SED": 374, "SRB": 850}
OUT = ROOT / "artifacts/roi_loop/info_screen/srb"
KEYS = ["race_id", "horse_id"]
RUN = ["gap4", "lane", "move", "shape", "ag_pace", "ag_race", "ag_day", "ag_lane4", "ag_straight"]
COLS = [f"r_{a}_{c}" for a in ("prev", "mean3") for c in RUN]
LAG, MIN_CELL, MIN_FIELD = 7, 20, 6
BIAS = {"1": -1.0, "2": 0.0, "3": 1.0}  # 1 = 有利・3 = 不利(大きいほど不利なところを通った)
STEP = {"": 1, ",": 1, "-": 2, "=": 5}
TOKEN = re.compile(r"\(([^)]*)\)|(\d+)|([,\-=])")


def corner(s: str) -> dict[int, tuple[int, int]]:
    """隊列の文字列 → 馬番: (先頭との差, 群の中で内から何頭目か)。* は無視。同じ馬番が 2 度出たら全体を捨てる。"""
    out: dict[int, tuple[int, int]] = {}
    gap, mark, first = 0, "", True
    for g, n, sep in TOKEN.findall(s.replace("*", "").replace(" ", "")):
        if sep:
            mark = sep
            continue
        gap, mark, first = (0 if first else gap + STEP[mark]), "", False
        for i, h in enumerate(int(v) for v in (g.split(",") if g else [n]) if v):
            if h in out:
                return {}
            out[h] = (gap, i)
    return out


def shape(laps: str, distance: float) -> float:
    """先頭の上がり 600m の時計 − それまでの 600m あたりの時計(秒)。ハロンの数が距離と合わなければ空。"""
    v = [laps[i:i + 3].strip() for i in range(0, 54, 3)]
    n = 0 if np.isnan(distance) else int(np.ceil(distance / 200))
    if n < 5 or any(not x.isdigit() or int(x) == 0 for x in v[:n]) or any(x.strip("0") for x in v[n:]):
        return np.nan
    t = [int(x) / 10 for x in v[:n]]
    return sum(t[-3:]) - sum(t[:-3]) / (distance - 600) * 600


def _records(kind: str, day: str) -> list[bytes]:
    files = sorted((RAW[kind] / day).glob(f"{kind}*.txt"), key=lambda f: f.stat().st_mtime)
    P.require(len(files) == 1 or (kind == "SRB" and day in ("20261107", "20261108")), f"{kind}_DAY_FILE:{day}")  # この 2 日だけ速報版と正式版がある
    recs, rejected, _ = split_records(files[-1].read_bytes(), SIZE[kind])
    P.require(not rejected, f"{kind}_FRAMING:{day}")
    return [d for _l, _r, d in recs]


def one_day(day: str) -> list[dict]:
    race = {d[:8]: d for d in _records("SRB", day)}
    pos = {k: [corner(d[a:a + 64].decode("ascii", "replace")) for a in (190, 254)] for k, d in race.items()}
    rows = []
    for d in _records("SED", day):
        rid, hid = P.race_and_horse(d, pd.Timestamp(day))
        track, abn = P.number(d, 67, 1), P.number(d, 143, 1)
        if rid is None or track not in (1, 2) or not (np.isnan(abn) or abn in (0, 5, 6)):
            continue
        s, no = race.get(d[:8]), int(P.number(d, 9, 2))
        r = {"race_id": rid, "horse_id": hid, "race_date": pd.Timestamp(day), "venue": rid[4:6], "track": track, "distance": P.number(d, 63, 4),
             "finish": P.number(d, 141, 2), "rank4": P.number(d, 315, 2)}
        if s is not None:
            c3, c4 = (c.get(no) for c in pos[d[:8]])
            r["gap4"], r["lane"] = (c4[0] if c4 else np.nan), np.mean([c[1] for c in (c3, c4) if c]) if c3 or c4 else np.nan
            r["move"] = c3[0] - c4[0] if c3 and c4 else np.nan
            r["raw_shape"] = shape(s[8:62].decode("ascii", "replace"), r["distance"])
            for name, code, at in (("ag_lane4", P.number(d, 370, 1), 332), ("ag_straight", P.number(d, 216, 1), 337)):
                r[name] = BIAS.get(s[at + int(code) - 1:at + int(code)].decode("ascii", "replace"), np.nan) if 1 <= code <= 5 else np.nan
        rows.append(r)
    return rows


def before(x: pd.DataFrame, col: str) -> pd.Series:
    """同じ場・馬場・距離の、前の日までのレースの平均(20 レース以上)。x は 1 レース 1 行。"""
    cell = ["venue", "track", "distance"]
    g = x.groupby([*cell, "race_date"])[col].agg(["sum", "count"]).sort_index()
    c = g.groupby(level=cell).cumsum() - g
    m = (c["sum"] / c["count"]).where(c["count"] >= MIN_CELL)
    return pd.Series(m.reindex(pd.MultiIndex.from_frame(x[[*cell, "race_date"]])).to_numpy(), index=x.index)


def derive(r: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    ok = r.rank4.ge(1) & r.finish.ge(1)
    r["_a"], r["_b"] = r.rank4.where(ok).groupby(r.race_id).rank(), r.finish.where(ok).groupby(r.race_id).rank()
    n = ok.groupby(r.race_id).transform("sum")
    rel = ((r._a - 1) / (n - 1) - 0.5).where(n >= MIN_FIELD)
    d = r[ok & (n >= MIN_FIELD)]
    da, db = (d[c] - d.groupby("race_id")[c].transform("mean") for c in ("_a", "_b"))
    k = pd.DataFrame({"id": d.race_id, "ab": da * db, "aa": da * da, "bb": db * db}).groupby("id").sum()
    race = r.drop_duplicates("race_id").set_index("race_id")[["race_date", "venue", "track", "distance", "raw_shape"]]
    race["front"] = k.ab / np.sqrt((k.aa * k.bb).where(lambda v: v > 0))  # 4 角の順と着順の相関 = 前残りの強さ
    race["shape"], race["front"] = race.raw_shape - before(race, "raw_shape"), race.front - before(race, "front")
    g = race.groupby(["race_date", "venue", "track"]).front
    own = race.front.notna()
    race["day"] = (g.transform("sum") - race.front.fillna(0)) / (g.transform("count") - own).replace(0, np.nan)
    for c in ("shape", "front", "day"):
        r[c] = r.race_id.map(race[c])
    r["ag_pace"], r["ag_race"], r["ag_day"] = -r["shape"] * rel, r.front * rel, r.day * rel
    return r[[*KEYS, "race_date", *RUN]]


def runs() -> None:
    days = sorted(p.name for p in RAW["SED"].iterdir() if p.name.isdigit())
    P.require(all((RAW["SRB"] / d).is_dir() for d in days), "SRB_DAY_MISSING")
    with ProcessPoolExecutor(6) as ex:
        r = pd.DataFrame([x for y in ex.map(one_day, days, chunksize=40) for x in y])
    P.require(not r.duplicated(KEYS).any(), "KEYS_AMBIGUOUS")
    r = r.sort_values(["race_date", "race_id", "horse_id"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    derive(r).to_parquet(OUT / "runs.parquet", index=False)
    print(json.dumps({"runs": len(r), "days": len(days)}))


def project(t: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """対象(race_id・horse_id・race_date)ごとに、7 日以上前の最後の走と、近 3 走の平均。"""
    r = r.assign(race_date=r.race_date.astype("datetime64[ns]")).sort_values(["horse_id", "race_date"], kind="stable").reset_index(drop=True)
    m = r.groupby("horse_id")[RUN].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    s = pd.concat([r[["horse_id", "race_date"]], r[RUN].set_axis(COLS[:len(RUN)], axis=1), m.set_axis(COLS[len(RUN):], axis=1)], axis=1)
    s = s.rename(columns={"race_date": "_run"}).sort_values("_run", kind="stable")
    x = t[[*KEYS]].assign(_cut=t.race_date.astype("datetime64[ns]") - pd.Timedelta(days=LAG), _i=np.arange(len(t))).sort_values("_cut", kind="stable")
    x = pd.merge_asof(x, s, left_on="_cut", right_on="_run", by="horse_id", direction="backward").sort_values("_i")
    return x[[*KEYS, *COLS]].reset_index(drop=True)


def targets() -> pd.DataFrame:
    import screen as S
    S.E.OUT = ROOT / "artifacts/roi_loop/winplace/r7"  # 取消・除外の馬の行(1999〜2026)
    h, e, _ = S.E.tables(True)
    return pd.concat([h[[*KEYS, "race_date"]], e[[*KEYS, "race_date"]]], ignore_index=True).drop_duplicates(KEYS).reset_index(drop=True)


def features() -> None:
    x = project(targets(), pd.read_parquet(OUT / "runs.parquet"))
    x[COLS] = x[COLS].astype("float32")
    x.to_parquet(OUT / "features.parquet", index=False)
    print(json.dumps({"rows": len(x), "cols": len(COLS)}))


def check() -> None:
    r, x, t = pd.read_parquet(OUT / "runs.parquet"), pd.read_parquet(OUT / "features.parquet"), targets()
    P.require(x[KEYS].equals(t[KEYS]), "ROWS_DIFFER")
    cut = pd.Timestamp("2015-06-14")
    a = project(t[t.race_date == cut], r)
    b = project(t[t.race_date == cut], r[r.race_date <= cut - pd.Timedelta(days=LAG)])
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    y = t.race_date.dt.year.to_numpy()
    cov = x[COLS].notna().groupby(y).mean().round(2)
    print("7 日以内と未来の走を消しても、対象日の列は同じ(行数", len(a), ")")
    print(cov.loc[[2000, 2005, 2009, 2012, 2018, 2022, 2026], COLS[:len(RUN)]].to_string())
    print(r[RUN].describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"runs": runs, "features": features, "check": check}[sys.argv[1]]()
