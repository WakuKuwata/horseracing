"""第 19 回: 過去走 8 走を 1 走ずつ読む点数の材料(2026-12-23)。読み方は安定予測の run_pool / run_deep と同じで、市場と今の補正の外れ分を直接学ぶ。

  training/.venv/bin/python scripts/roi_loop/info_screen/reads.py raw       # 生の SED(指数)と KYI(IDM)から要る項目だけを抜く(1999 年〜)
  live/.venv/bin/python scripts/roi_loop/info_screen/reads.py build         # 対象の馬 1 頭 × 過去走 8 走の表
  live/.venv/bin/python scripts/roi_loop/info_screen/reads.py check         # 7 日以内と未来の走を入れ替えても値が変わらないこと(成績とは突き合わせない)

- 対象のレースの 7 日以上前の平地の走だけ。取消・中止は数えない。過去の人気は使うが、当日のオッズは読まない。
- 安定予測の予測値を材料にする 2 項目(食い違い・残差)は 2011 年からしか無いので使わない。短評は文章の点数で足してあるので使わない。
- 値の平均とばらつきは 1999〜2002 年の走だけで決める(対象は 2003 年から)。2008 年に始まる 2 項目は 2008〜09 年で決める(判定は 2010 年から)。
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]), str(HERE.parents[2] / "scrape/src")]
import cond as C

ROOT, KEYS, P = C.ROOT, C.KEYS, C.P
OUT = ROOT / "artifacts/roi_loop/info_screen/r19"
FORM = ROOT / "artifacts/stable-base1999/v1/form/form.parquet"
FLOW = ROOT / "artifacts/roi_loop/info_screen/srb/runs.parquet"
BODY = ROOT / "artifacts/stable-base2007/body-weight/runs.parquet"
RUNS, LAG, SCALE_TO, FIRST = 8, 7, 2002, 2003
SED = {"idm": (183, 3), "soten": (186, 3), "ten": (224, 5), "agari": (229, 5), "pace": (234, 5), "deokure": (195, 3), "furi": (201, 3)}
KYI_IDM = (55, 5)
FLOW_ITEMS = ["gap4", "lane", "move", "shape", "ag_pace", "ag_race", "ag_day", "ag_lane4", "ag_straight"]
OWN = ["idm", "soten", "ten", "agari", "pace", "finish", "time_gap", "last3f", "popularity", "beat", *FLOW_ITEMS, "bw_diff", "bw_field", "early", "gain", "strength"]
ITEMS = [*OWN, "rival_idm", "rival_beat"]  # 相手のその後は、走だけでなく対象の日にもよる
NEAR = ["same_surface", "distance", "same_venue", "days", "order", "class_gap", "same_jockey", "trouble", "field_gap"]
TODAY = ["longer", "today_distance", "today_turf", "today_size", "runs"]
LATE = ["ag_lane4", "ag_straight"]  # 2008 年から
SHRINK = 2.0


def _one(arg: tuple[str, str]) -> list[dict]:
    kind, day = arg
    files = sorted((C.RAW / kind / day).glob(f"{kind}*.txt"))
    P.require(len(files) == 1, f"{kind}_DAY_FILE:{day}")
    rows = []
    for d in P.records(kind, files[0]):
        rid, hid = P.race_and_horse(d, pd.Timestamp(day))
        if rid is not None:
            rows.append({"race_id": rid, "horse_id": hid, **({k: P.number(d, *v) for k, v in SED.items()} if kind == "SED" else {"card": P.number(d, *KYI_IDM)})})
    return rows


def raw() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("KYI", "SED"):
        days = sorted(p.name for p in (C.RAW / kind).iterdir() if p.name.isdigit())
        with ProcessPoolExecutor(5) as ex:
            t = pd.DataFrame([x for y in ex.map(_one, [(kind, d) for d in days], chunksize=40) for x in y])
        P.require(not t.duplicated(KEYS).any(), f"{kind}_KEYS")
        t.to_parquet(OUT / f"raw_{kind}.parquet", index=False)
        print(kind, len(t), len(days), flush=True)


def runs() -> pd.DataFrame:
    """平地を完走した走 1 走 1 行(馬・日付の順)。"""
    h = pd.read_parquet(C.TABLE, columns=[*KEYS, "race_date", "distance", "track_code", "finish_order", "abnormal", "odds", "popularity", "entry_status"])
    r = h[(h.entry_status == "started") & h.track_code.isin([1, 2]) & (h.finish_order > 0) & (h.abnormal == 0)].drop(columns=["abnormal", "entry_status"])
    for t in (pd.read_parquet(FORM, columns=[*KEYS, "finish_time", "last_3f", "corner_1", "corner_2", "corner_3", "corner_4"]), pd.read_parquet(OUT / "raw_SED.parquet"),
              pd.read_parquet(OUT / "raw_KYI.parquet"), pd.read_parquet(C.OUT / "raw_SED.parquet", columns=[*KEYS, "jockey"]),
              pd.read_parquet(FLOW, columns=[*KEYS, *FLOW_ITEMS]), pd.read_parquet(BODY, columns=[*KEYS, "weight", "diff"])):
        r = r.merge(t, on=KEYS, how="left", validate="one_to_one")
    race = r.race_id
    mean = lambda x: x.groupby(race).transform("mean")  # noqa: E731
    first = [r[f"corner_{i}"].where(r[f"corner_{i}"] > 0) for i in (1, 2, 3, 4)]
    r["n"] = r.groupby("race_id").horse_id.transform("size").astype(float)
    below = (r.n - 1).clip(lower=1)
    price = np.log(1 / r.odds.where(r.odds >= 1))
    r["strength"] = mean(r.card)
    r["finish"] = 0.5 - (r.finish_order - 1) / below
    r["time_gap"] = -((r.finish_time - r.finish_time.groupby(race).transform("min")) / r.distance * 1000).clip(upper=3)
    r["last3f"] = (mean(r.last_3f) - r.last_3f).clip(-3, 3)
    r["popularity_"], r["beat"] = price - mean(price), (r.popularity - r.finish_order) / below
    r["popularity"] = r.pop("popularity_")
    r["trouble"] = ((r.deokure.fillna(0) > 0) | (r.furi.fillna(0) > 0)).astype(float)
    r["early"] = 0.5 - (first[0].fillna(first[1]).fillna(first[2]) - 1) / below
    r["gain"] = (first[3] - r.finish_order) / below
    r["bw_diff"], r["bw_field"] = r["diff"].clip(-20, 20), r.weight - mean(r.weight)
    r["day"] = r.race_date.astype("datetime64[ns]")
    return r.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)


def targets() -> pd.DataFrame:
    """2003 年からの出走表の全馬(取消前)。条件・相手の強さ・頭数・騎手は前日の出走表の値。"""
    k = pd.read_parquet(C.OUT / "raw_KYI.parquet", columns=[*KEYS, "day", "horse_number", "jockey"]).merge(pd.read_parquet(OUT / "raw_KYI.parquet"), on=KEYS, validate="one_to_one")
    race = pd.read_parquet(C.TABLE, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    k = k.merge(race[race.track_code.isin([1, 2])], on="race_id", validate="many_to_one")
    k["level"], k["size"] = k.card.groupby(k.race_id).transform("mean"), k.groupby("race_id").horse_id.transform("size").astype(float)
    return k[k.day.dt.year >= FIRST].sort_values(["day", "race_id", "horse_number"], kind="stable").reset_index(drop=True)


def link(t: pd.DataFrame, r: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """対象ごとに、7 日以上前の新しい順 8 走の行番号と、その走があるか。"""
    a = pd.DataFrame({"horse_id": t.horse_id, "cut": t.day.astype("datetime64[ns]") - pd.Timedelta(days=LAG), "row": np.arange(len(t))}).sort_values("cut", kind="stable")
    b = pd.DataFrame({"horse_id": r.horse_id, "at": np.arange(len(r)), "day": r.day}).sort_values(["day", "at"], kind="stable")
    m = pd.merge_asof(a, b, left_on="cut", right_on="day", by="horse_id", direction="backward")
    last = np.full(len(t), -1)
    last[m.row.to_numpy()] = m["at"].fillna(-1).astype(int).to_numpy()
    at = np.where(last[:, None] >= 0, last[:, None] - np.arange(RUNS), -1)
    there = at >= 0
    code = pd.factorize(pd.concat([r.horse_id, t.horse_id], ignore_index=True))[0]
    own = np.broadcast_to(code[len(r):][:, None], at.shape)
    there[there] = code[: len(r)][at[there]] == own[there]
    return np.where(there, at, 0), there


def rivals(t: pd.DataFrame, r: pd.DataFrame, at: np.ndarray, there: np.ndarray) -> np.ndarray:
    """過去走で一緒に走った相手が、対象の 7 日以上前までの次の 1 走で、どれだけ良くなったか(IDM・人気より上の着順)。自分の次走は除く。"""
    day = r.day.to_numpy().astype("datetime64[D]").astype(np.int64)
    cut = t.day.to_numpy().astype("datetime64[D]").astype(np.int64) - LAG
    horse, race = pd.factorize(r.horse_id)[0], pd.factorize(r.race_id)[0].astype(np.int64)
    after = np.r_[horse[1:] == horse[:-1], False]
    follow = np.where(after, np.minimum(np.arange(len(r)) + 1, len(r) - 1), 0)
    when = np.where(after, day[follow], 10**7 - 1)
    better = np.column_stack([np.clip(r.idm.to_numpy(float)[follow] - r.idm.to_numpy(float), -30, 30) / 10, r.beat.to_numpy(float)[follow]])
    better[~after] = np.nan
    order = np.lexsort((when, race))
    keys, sums = race[order] * 10**7 + when[order], np.zeros((len(r) + 1, 4))
    v = better[order]
    sums[1:, :2], sums[1:, 2:] = np.cumsum(np.nan_to_num(v), 0), np.cumsum(np.isfinite(v), 0)
    out = np.full((*at.shape, 2), np.nan)
    for i in range(at.shape[1]):
        a, h = at[:, i], there[:, i]
        total = sums[np.searchsorted(keys, race[a] * 10**7 + cut, side="right")] - sums[np.searchsorted(keys, race[a] * 10**7)]
        mine = (when[a] <= cut)[:, None]
        n = total[:, 2:] - np.isfinite(better)[a] * mine
        out[:, i] = np.where(h[:, None] & (n > 0.5), (total[:, :2] - np.nan_to_num(better)[a] * mine) / (n + SHRINK), np.nan)
    return out


def raw_values(t: pd.DataFrame, r: pd.DataFrame):
    at, there = link(t, r)
    v = np.concatenate([r[OWN].to_numpy("float32")[at], rivals(t, r, at, there).astype("float32")], axis=2)
    v[~there] = np.nan
    col = lambda c: r[c].to_numpy(float)[at]  # noqa: E731
    days = (t.day.to_numpy().astype("datetime64[D]")[:, None] - r.day.to_numpy().astype("datetime64[D]")[at]).astype(float)
    P.require((days[there] >= LAG).all(), "SEES_THE_FUTURE")
    dist, size, level = (t[c].to_numpy(float)[:, None] for c in ("distance", "size", "level"))
    venue = lambda x: pd.factorize(pd.concat([r.race_id, t.race_id]).str[4:6])[0]  # noqa: E731
    ve, jo = venue(0), pd.factorize(pd.concat([r.jockey, t.jockey]).fillna(""))[0]
    same = lambda c: (c[: len(r)][at] == c[len(r):][:, None]).astype(float)  # noqa: E731
    near = np.stack([(col("track_code") == t.track_code.to_numpy(float)[:, None]).astype(float), -np.abs(np.log(col("distance") / dist)) * 5, same(ve),
                     -np.log(np.clip(days, 7, 1500) / 60), -np.broadcast_to(np.arange(RUNS) / 3.0, at.shape), -np.abs(np.nan_to_num(col("strength") - level)) / 10, same(jo),
                     col("trouble"), -np.abs(col("n") - size) / 5], axis=2)
    wide = lambda x: np.broadcast_to(x, at.shape)  # noqa: E731
    today = np.stack([np.log(dist / col("distance")), wide(dist), wide(t.track_code.to_numpy(float)[:, None] == 1), wide(size), wide(there.sum(1)[:, None])], axis=2)
    near = np.where(there[:, :, None], near, 0).astype("float32")
    P.require(np.isfinite(near).all(), "NEAR")
    return v, near, today.astype("float32"), there


def scale(r: pd.DataFrame) -> dict:
    """1999〜2002 年の走だけで決める。相手のその後は、その期間の最後の日から見た値で決める。"""
    old = r[r.day.dt.year <= SCALE_TO].reset_index(drop=True)
    x = old[OWN].to_numpy(float)
    late = r.loc[r.day.dt.year.isin([2008, 2009]), LATE].to_numpy(float)
    t = pd.DataFrame({"day": pd.Timestamp(f"{SCALE_TO}-12-31"), "horse_id": old.horse_id}).drop_duplicates("horse_id")
    v = rivals(t, old, *link(t, old)).reshape(-1, 2)
    x[:, [OWN.index(c) for c in LATE]] = 0.0  # この期間には値が無い
    out = {"mean": np.r_[np.nanmean(x, 0), np.nanmean(v, 0)], "std": np.r_[np.nanstd(x, 0), np.nanstd(v, 0)]}
    for i, c in enumerate(LATE):
        out["mean"][OWN.index(c)], out["std"][OWN.index(c)] = np.nanmean(late[:, i]), np.nanstd(late[:, i])
    return {k: a.tolist() for k, a in out.items()}


def scaled(v: np.ndarray, s: dict) -> np.ndarray:
    return np.clip((v - np.array(s["mean"], "float32")) / np.array(s["std"], "float32"), -4, 4)


def build() -> None:
    t, r = targets(), runs()
    s = scale(r)
    P.require(np.isfinite([*s["mean"], *s["std"]]).all() and min(s["std"]) > 0, "SCALE")
    v, near, today, there = raw_values(t, r)
    v = scaled(v, s)
    for name, x in (("value", v), ("near", near), ("today", today), ("there", there)):
        np.save(OUT / f"{name}.npy", x)
    t.to_parquet(OUT / "rows.parquet", index=False)
    (OUT / "scale.json").write_text(json.dumps({"items": ITEMS, **s}, indent=1) + "\n")
    y = t.day.dt.year.to_numpy()
    print({"rows": len(t), "runs": len(r), "mean_runs": round(float(there.sum(1).mean()), 2)})
    print(pd.DataFrame({k: np.isfinite(v[y == k]).sum((0, 1)) / there[y == k].sum() for k in (2003, 2006, 2010, 2014, 2018, 2022, 2026)}, index=ITEMS).round(3).to_string())


def check() -> None:
    t, r, s = pd.read_parquet(OUT / "rows.parquet"), runs(), json.loads((OUT / "scale.json").read_text())
    v, near = (np.load(OUT / f"{n}.npy", mmap_mode="r") for n in ("value", "near"))
    for d in ("2004-05-02", "2010-06-06", "2015-05-31", "2018-10-14"):
        day = pd.Timestamp(d)
        m = t.day.eq(day).to_numpy()
        P.require(m.sum() > 100, "CHECK_DAY")
        late = r.day.gt(day - pd.Timedelta(days=LAG)).to_numpy()
        other, order = r.copy(), np.random.default_rng(3).permutation(np.flatnonzero(late))
        for c in (*OWN, "distance", "trouble", "n", "jockey"):
            x = other[c].to_numpy(copy=True)
            x[late] = x[order]
            other[c] = x
        a, n, _, _ = raw_values(t[m].reset_index(drop=True), other)
        same = np.array_equal(n, near[m]) and np.allclose(scaled(a, s), v[m], rtol=0, atol=1e-5, equal_nan=True)
        P.require(same, "SEES_THE_FUTURE:" + d)
        print(d, int(m.sum()), "頭・入れ替えた走", int(late.sum()), "・値は同じ")


if __name__ == "__main__":
    {"raw": raw, "build": build, "check": check}[sys.argv[1]]()
