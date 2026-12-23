"""第 18 回: 今回の出走条件(A)と、市場の見込みをどれだけ上回ってきたか(B)の列を作る(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/cond.py raw        # 出走表 KYI と成績 SED から要る項目だけを抜く
  training/.venv/bin/python scripts/roi_loop/info_screen/cond.py features   # 対象の馬 1 頭 1 行
  training/.venv/bin/python scripts/roi_loop/info_screen/cond.py check      # 埋まり具合・未来を見ていないこと(成績とは突き合わせない)

A = レースの前日に届く出走表だけで決まる。前走との比べは、同じ馬の前の出走表(レース日が前)を使う。
B = 過去の 1 着の数 − 確定オッズから見た見込みの数、を頭数 + 50(馬自身は + 5)で割った値。血統の列と同じ作りで、レース日が対象の 7 日以上前の走だけ。
    騎手・調教師は成績ファイルの実際の人。対象の側は前日の出走表の人。
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scrape/src")]
from scripts.jrdb_loop_probe197 import common as P

RAW = ROOT / "artifacts/roi_loop/timed/raw"
OUT = ROOT / "artifacts/roi_loop/info_screen/r18"
TABLE = ROOT / "artifacts/roi_loop/timed/root/artifacts/roi_loop/limited/table-2026/horses.parquet"  # 学習と同じ表(1999〜2026-11-08)
KEYS = ["race_id", "horse_id"]
TEXT = {"frame": (324, 1), "carried": (184, 3), "appr": (187, 1), "aff": (200, 4), "prev": (204, 16), "jockey": (336, 5), "trainer": (341, 5), "owner": (405, 40),
        "earned": (347, 6), "shutoku": (353, 5), "blinker": (171, 1), "hoof": (164, 2), "class_code": (167, 2), "transport": (469, 1), "demotion": (539, 1),
        "gtype": (540, 2), "rest": (542, 2), "nth": (560, 2), "ndays": (570, 3), "horank": (623, 1), "kyrank": (624, 1)}
A = ["a_frame", "a_no_rel", "a_carried", "a_carried_rel", "a_carried_chg", "a_apprentice", "a_jockey_change", "a_jockey_return", "a_rest_days", "a_nyukyu_nth", "a_nyukyu_days",
     "a_rest_reason", "a_hoboku_rank", "a_stable_rank", "a_transport", "a_blinker", "a_blinker_chg", "a_demotion", "a_class_code", "a_prize_rel", "a_earned_rel", "a_class_move",
     "a_local", "a_gekiso_type", "a_hoof"]
B = ["b_jockey_n", "b_jockey_exc", "b_jockey_exc_year", "b_jockey_exc_surface", "b_trainer_n", "b_trainer_exc", "b_trainer_exc_year", "b_trainer_exc_rest", "b_pair_n", "b_pair_exc",
     "b_owner_n", "b_owner_exc", "b_ride_n", "b_ride_exc", "b_gate_exc", "b_horse_n", "b_horse_exc", "b_horse_beat3", "b_horse_beat5", "b_horse_support_prev", "b_horse_support3"]
COLS = {"A": A, "B": B, "AB": A + B}
SHRINK, SHRINK_HORSE, LONG_REST = 50.0, 5.0, 90
SED = {"jockey": (323, 5), "trainer": (328, 5)}
APPR = {"": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "9": 2.0}


def _one(arg: tuple[str, str]) -> list[dict]:
    kind, day = arg
    files = sorted((RAW / kind / day).glob(f"{kind}*.txt"))
    P.require(len(files) == 1, f"{kind}_DAY_FILE:{day}")
    rows = []
    for d in P.records(kind, files[0]):
        rid, hid = P.race_and_horse(d, pd.Timestamp(day))
        if rid is None:
            continue
        r = {"race_id": rid, "horse_id": hid, "day": pd.Timestamp(day), "horse_number": P.number(d, 9, 2)}
        if kind == "KYI":
            r |= {k: P.text(d, *v) for k, v in TEXT.items()}
        else:
            r |= {"jockey": P.text(d, *SED["jockey"]), "trainer": P.text(d, *SED["trainer"])}
        rows.append(r)
    return rows


def raw() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("KYI", "SED"):
        days = sorted(p.name for p in (RAW / kind).iterdir() if p.name.isdigit())
        with ProcessPoolExecutor(5) as ex:
            t = pd.DataFrame([x for y in ex.map(_one, [(kind, d) for d in days], chunksize=40) for x in y])
        P.require(not t.duplicated(KEYS).any(), f"{kind}_KEYS")
        t.sort_values(["day", "race_id", "horse_number"]).reset_index(drop=True).to_parquet(OUT / f"raw_{kind}.parquet", index=False)
        print(kind, len(t), len(days), flush=True)


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.where(s != ""), errors="coerce").astype(float)


def side_a(k: pd.DataFrame) -> pd.DataFrame:
    """出走表の全馬(取消前)で作る。k は日付・レース・馬番の順。"""
    g = k.groupby("race_id", sort=False)
    out = k[[*KEYS, "day"]].copy()
    carried, prize, earned = num(k.carried) / 10, np.log1p(num(k.shutoku)), np.log1p(num(k.earned))
    out["a_frame"] = num(k.frame)
    out["a_no_rel"] = k.horse_number / g.horse_id.transform("size")
    out["a_carried"] = carried
    out["a_carried_rel"] = carried - carried.groupby(k.race_id).transform("mean")
    h = k.groupby("horse_id", sort=False)
    out["a_carried_chg"] = carried - carried.groupby(k.horse_id).shift()
    out["a_apprentice"] = k.appr.map(APPR)
    prev = h.jockey.shift()
    known = (k.jockey != "") & prev.notna() & (prev != "")
    change = (k.jockey != prev).where(known).astype(float)
    out["a_jockey_change"] = change
    rode = k.groupby(["horse_id", "jockey"], sort=False).cumcount() > 0
    out["a_jockey_return"] = (change.eq(1) & rode).where(known).astype(float)
    last = pd.to_datetime(k.prev.str[-8:].where(k.prev.str.len() == 16), format="%Y%m%d", errors="coerce")
    rest = (k.day - last).dt.days.astype(float)
    out["a_rest_days"] = rest.where(rest > 0)
    out["a_nyukyu_nth"], out["a_nyukyu_days"], out["a_rest_reason"] = num(k.nth), num(k.ndays), num(k.rest)
    out["a_hoboku_rank"] = k.horank.map({c: i for i, c in enumerate("ABCDE")}).astype(float)
    out["a_stable_rank"], out["a_transport"] = num(k.kyrank), num(k.transport)
    blinker = num(k.blinker).fillna(0.0)
    out["a_blinker"] = blinker
    out["a_blinker_chg"] = (blinker > 0).astype(float) - (blinker > 0).astype(float).groupby(k.horse_id).shift()
    out["a_demotion"], out["a_class_code"], out["a_hoof"] = num(k.demotion), num(k.class_code), num(k.hoof)
    out["a_prize_rel"] = prize - prize.groupby(k.race_id).transform("mean")
    out["a_earned_rel"] = earned - earned.groupby(k.race_id).transform("mean")
    level = prize.groupby(k.race_id).transform("median")
    out["a_class_move"] = level - level.groupby(k.horse_id).shift()
    out["a_local"] = (~k.aff.isin(["栗東", "美浦"])).astype(float)
    out["a_gekiso_type"] = k.gtype.map({f"{a}{i}": 4 * j + i for j, a in enumerate("ABC") for i in range(1, 5)}).astype(float)
    return out[[*KEYS, "day", *A]]


def runs(sed: pd.DataFrame) -> pd.DataFrame:
    """平地の過去走 1 走 1 行: 市場の見込み q(確定オッズの逆数をレースで合計 1)と 1 着・人気と着順の差。"""
    h = pd.read_parquet(TABLE, columns=[*KEYS, "race_date", "horse_number", "distance", "track_code", "finish_order", "odds", "popularity", "entry_status"])
    h = h[(h.entry_status == "started") & h.track_code.isin([1, 2])].copy()  # 平地だけ
    inv = 1 / h.odds.where(h.odds > 0)
    ok = inv.notna().groupby(h.race_id).transform("all")
    n = h.groupby("race_id").horse_id.transform("size")
    win = h.finish_order.eq(1)
    ok &= win.groupby(h.race_id).transform("any") & (n >= 2)
    h["_q"] = inv / inv.groupby(h.race_id).transform("sum")
    h["_w"], h["_n"] = win.astype(float), 1.0
    h["beat"] = (h.popularity - h.finish_order) / (n - 1)
    h["support"] = np.log(h._q * n)
    h = h[ok].merge(sed[[*KEYS, "jockey", "trainer"]], on=KEYS, how="left", validate="one_to_one")
    h["_day"] = P.days(h.race_date)
    return h


def exc(source: pd.DataFrame, target: pd.DataFrame, key: pd.Series, tkey: pd.Series, shrink: float, days: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(log1p 頭数, (1 着 − 見込み) / (頭数 + shrink))。過去が無ければ 0 頭・空。"""
    codes, _ = pd.factorize(pd.concat([key.astype("string"), tkey.astype("string")], ignore_index=True))
    s = source.assign(_key=codes[: len(key)].astype(float))
    t = pd.DataFrame({"_key": np.where(codes[len(key):] >= 0, codes[len(key):], np.nan), "_day": target._day.to_numpy()})
    v = P.asof_sums(s[s._key >= 0], t, "_key", ["_n", "_w", "_q"])
    if days:
        v = v - P.asof_sums(s[s._key >= 0], t.assign(_day=t._day - np.timedelta64(days, "D")), "_key", ["_n", "_w", "_q"])
    n = np.round(v[:, 0])
    known = t._key.notna().to_numpy() | tkey.notna().to_numpy()
    return np.where(known, np.log1p(n), np.nan), np.where(known & (n > 0), (v[:, 1] - v[:, 2]) / (n + shrink), np.nan)


def side_b(t: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """t = 対象(KEYS・_day・jockey・trainer・owner・surface・cell・long)、r = 過去走(同じ列)。"""
    out = t[KEYS].copy()
    none = lambda s: s.where(s.notna() & (s != ""))  # noqa: E731
    j, tr, ow = (none(t[c]) for c in ("jockey", "trainer", "owner"))
    rj, rt, ro = (none(r[c]) for c in ("jockey", "trainer", "owner"))
    out["b_jockey_n"], out["b_jockey_exc"] = exc(r, t, rj, j, SHRINK)
    out["b_jockey_exc_year"] = exc(r, t, rj, j, SHRINK, 365)[1]
    out["b_jockey_exc_surface"] = exc(r, t, rj + "|" + r.surface, j + "|" + t.surface, SHRINK)[1]
    out["b_trainer_n"], out["b_trainer_exc"] = exc(r, t, rt, tr, SHRINK)
    out["b_trainer_exc_year"] = exc(r, t, rt, tr, SHRINK, 365)[1]
    out["b_trainer_exc_rest"] = exc(r, t, rt + "|" + r.long, tr + "|" + t.long, SHRINK)[1]
    out["b_pair_n"], out["b_pair_exc"] = exc(r, t, rj + "|" + rt, j + "|" + tr, SHRINK)
    out["b_owner_n"], out["b_owner_exc"] = exc(r, t, ro, ow, SHRINK)
    out["b_ride_n"], out["b_ride_exc"] = exc(r, t, r.horse_id + "|" + rj, t.horse_id + "|" + j, SHRINK_HORSE)
    out["b_gate_exc"] = exc(r, t, r.cell, t.cell, SHRINK)[1]
    out["b_horse_n"], out["b_horse_exc"] = exc(r, t, r.horse_id, t.horse_id, SHRINK_HORSE)
    x = r[["horse_id", "race_date", "beat", "support"]].assign(race_date=r.race_date.astype("datetime64[ns]")).sort_values(["horse_id", "race_date"], kind="stable").reset_index(drop=True)
    g = x.groupby("horse_id")
    x["b_horse_beat3"], x["b_horse_beat5"], x["b_horse_support3"] = (g[c].rolling(k, min_periods=1).mean().reset_index(level=0, drop=True) for c, k in (("beat", 3), ("beat", 5), ("support", 3)))
    x = x.rename(columns={"support": "b_horse_support_prev", "race_date": "_run"}).drop(columns="beat").sort_values("_run", kind="stable")
    c = pd.DataFrame({"horse_id": t.horse_id, "_cut": pd.to_datetime(t._day.to_numpy()).astype("datetime64[ns]") - pd.Timedelta(days=P.LAG_DAYS), "_i": np.arange(len(t))}).sort_values("_cut", kind="stable")
    m = pd.merge_asof(c, x, left_on="_cut", right_on="_run", by="horse_id", direction="backward").sort_values("_i")
    for name in ("b_horse_beat3", "b_horse_beat5", "b_horse_support_prev", "b_horse_support3"):
        out[name] = m[name].to_numpy()
    return out[[*KEYS, *B]]


def prepare(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    k, sed = pd.read_parquet(OUT / "raw_KYI.parquet"), pd.read_parquet(OUT / "raw_SED.parquet")
    a = side_a(k)
    r = runs(sed).merge(k[[*KEYS, "owner", "frame"]].merge(a[[*KEYS, "a_rest_days"]], on=KEYS), on=KEYS, how="left", validate="one_to_one")
    race = pd.read_parquet(TABLE, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    x = t[KEYS].merge(k[[*KEYS, "day", "jockey", "trainer", "owner", "frame"]], on=KEYS, how="left", validate="one_to_one").merge(a[[*KEYS, "a_rest_days"]], on=KEYS, how="left")
    x = x.merge(race, on="race_id", how="left", validate="many_to_one")
    x["_day"] = P.days(t.race_date)
    for d in (x, r):
        d["surface"] = d.track_code.astype("string")
        third = pd.cut(num(d.frame.fillna("")), [0, 3, 6, 8], labels=["in", "mid", "out"]).astype("string")
        d["cell"] = d.race_id.str[4:6] + "|" + d.surface + "|" + d.distance.astype("string") + "|" + third
        d["long"] = np.where(d.a_rest_days >= LONG_REST, "long", "short")
    return x, r, a


def build(t: pd.DataFrame, upto: pd.Timestamp | None = None) -> pd.DataFrame:
    x, r, a = prepare(t)
    if upto is not None:
        r = r[r.race_date <= upto]
    out = t[KEYS].merge(a.drop(columns="day"), on=KEYS, how="left", validate="one_to_one").merge(side_b(x, r), on=KEYS, how="left", validate="one_to_one")
    out[A + B] = out[A + B].astype("float32")
    return out


def targets() -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import srb
    return srb.targets()


def features() -> None:
    t = targets()
    build(t).to_parquet(OUT / "features.parquet", index=False)
    t.to_parquet(OUT / "targets.parquet", index=False)
    print(json.dumps({"rows": len(t), "A": len(A), "B": len(B)}))


def check() -> None:
    x, t = pd.read_parquet(OUT / "features.parquet"), pd.read_parquet(OUT / "targets.parquet")
    cut = pd.Timestamp("2015-06-14")
    m = (t.race_date == cut).to_numpy()
    P.require(x[KEYS].equals(t[KEYS]), "ROWS_DIFFER")
    pd.testing.assert_frame_equal(x[m].reset_index(drop=True), build(t[m].reset_index(drop=True), cut - pd.Timedelta(days=P.LAG_DAYS)), check_exact=True)
    print("7 日以内と未来の走を消しても、対象日の列は同じ(行数", int(m.sum()), ")")
    y = t.race_date.dt.year.to_numpy()
    c = x[A + B].notna().groupby(y).mean().round(2).T
    c["mean"], c["std"], c["min"], c["max"] = (getattr(x[A + B], f)().round(3) for f in ("mean", "std", "min", "max"))
    print(c[[2000, 2005, 2009, 2012, 2018, 2026, "mean", "std", "min", "max"]].to_string())


if __name__ == "__main__":
    {"raw": raw, "features": features, "check": check}[sys.argv[1]]()
