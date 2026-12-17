"""後で取消・除外になった馬にも、出走馬と同じ作り方の特徴と f を付ける(winplace-dev-v1 の f_for_all_entries)。

  training/.venv/bin/python scripts/roi_loop/winplace/entries.py features      # 取消・除外の馬の行 → entries.parquet
  training/.venv/bin/python scripts/roi_loop/winplace/entries.py fit SEED [w]  # 2001〜2018 年の f(既定は馬体重なし・w = あり)

出走馬の B の特徴は、行を足しても保存済みの表と全列一致すること。出走馬の f は第 6 回の保存済みの f とビット一致すること。
2019 年以降は開発で見ない年なので、どちらも作らない。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for p in ("scripts/roi_loop", "scripts/roi_loop/timed"):
    sys.path.insert(0, str(ROOT / p))
import fit as F  # noqa: E402
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402
from horseracing_scrape.jrdb.normalize import sex_from_code  # noqa: E402

OUT = ROOT / "artifacts/roi_loop/winplace"
UNION = ROOT / "artifacts/roi_loop/timed/raw"
TABLE = F.TABLE
KEYS = ["race_id", "horse_id"]
FIRST, LAST = 2001, 2018
END = dt.date(2026, 11, 8)


def features() -> None:
    O.P.RAW, O.OUT, O.END = UNION, TABLE, END
    sed = pd.read_parquet(TABLE / "sed.parquet")
    ns = sed[sed.abnormal.isin([1, 2]) & sed.track_code.isin([1, 2])].copy()
    ns = ns[ns.race_date.dt.year <= LAST].reset_index(drop=True)
    ns["horse_number"] = ns.horse_number.astype(int)
    base = pd.read_parquet(TABLE / "base_1999.parquet")
    race = base.drop_duplicates("race_id").set_index("race_id")
    ns = ns[ns.race_id.isin(race.index)].reset_index(drop=True)
    t = pd.DataFrame({c: np.nan for c in base.columns}, index=ns.index).astype(object)
    for c in KEYS + ["horse_number"]:
        t[c] = ns[c]
    for c in ("race_date", "track_type", "dist_band", "going"):
        t[c] = ns.race_id.map(race[c])
    t["age"] = O.DY.age_from_id(ns.horse_id, ns.race_date.dt.year)
    t["won"], t["race_ok"], t["complete_results"] = False, False, False
    t["result_status"] = "not_started"  # 出典の条件(有効な出走)に入らない値
    both = pd.concat([base, t], ignore_index=True)
    for c in base.columns:
        both[c] = both[c].astype(base[c].dtype) if base[c].dtype != object else both[c]
    O.P.WINDOW = (dt.date(1999, 1, 1), END)
    facts = O.FS.read_sed()
    facts = facts.merge(base[KEYS], on=KEYS)  # 過去走の出典は出走した行だけ
    s, _ = O.FS.build(both[KEYS + ["race_date"]], facts)
    ukc, _ = O.FB.read_ukc()
    # 血統の集計の出典は「全馬が有効なレース」だけ。足した行は別のレース番号にして、元のレースの条件に触れない
    n = len(base)
    alone = both[O.FB.BASE_COLUMNS].copy()
    alone.loc[alone.index >= n, "race_id"] = alone.race_id[n:] + "x"
    b, _ = O.FB.build(alone, ukc)
    b["race_id"] = b.race_id.str.removesuffix("x")
    rep = {"entries": len(t)}
    for name, x in (("S_1999", s), ("B_1999", b)):
        old = pd.read_parquet(TABLE / f"{name}.parquet")
        pd.testing.assert_frame_equal(x.iloc[:n].reset_index(drop=True), old.reset_index(drop=True), check_exact=True)
        rep[name] = "started rows identical"
    kyi = O.FK.read_kyi()
    k = kyi.add_prefix("k_").rename(columns={"k_race_id": "race_id", "k_horse_id": "horse_id"})
    out = ns[KEYS + ["horse_number", "race_date", "weight", "weight_diff", "sex_code" if "sex_code" in ns else "abnormal"]] \
        .merge(k, on=KEYS, how="left", validate="one_to_one")
    for x in (s.iloc[n:], b.iloc[n:]):
        out = out.merge(x, on=KEYS, how="left", validate="one_to_one")
    out["age"] = O.DY.age_from_id(out.horse_id, out.race_date.dt.year)
    u = O.read_ukc_static()
    u = u.assign(_d=u._d.astype("datetime64[ns]")).sort_values("_d").rename(columns={"sex_code": "_sex"})
    out["race_date"] = out.race_date.astype("datetime64[ns]")
    out = pd.merge_asof(out.sort_values("race_date"), u, left_on="race_date", right_on="_d", by="horse_id", direction="backward")
    out["sex_name"] = [sex_from_code(int(c)) if c == c else None for c in out._sex]
    out["k_missing"] = out.k_idm.isna()
    rep["no_kyi"] = int((~out.horse_id.isin(kyi.horse_id)).sum())
    out.drop(columns=["_d", "_sex"]).to_parquet(OUT / "entries.parquet", index=False)
    print(json.dumps(rep | {"rows": len(out), "sex_missing": int(out.sex_name.isna().sum())}))


def tables(w: bool) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """出走馬の学習表(第 6 回と同じ)・取消や除外の馬の行(同じ列)・特徴の名前。"""
    O.OUT, R.LAST = TABLE, 2026  # 並びとカテゴリの番号を第 6 回と同じにする(学習と推論は LAST 年まで)
    if not w:
        R.W = []
    h, feats = R.load()
    e = pd.read_parquet(OUT / "entries.parquet").reset_index(drop=True)
    raw = pd.read_parquet(TABLE / "horses.parquet", columns=["sex"]).sex
    code = {c: i for i, c in enumerate(sorted(raw.dropna().unique()))}
    e["sex"] = e.sex_name.map(code).fillna(-1).astype(h.sex.dtype)
    e["weight"] = e.weight.where(e.weight.between(300, 700))
    past = h[["horse_id", "race_date", "weight"]].sort_values(["horse_id", "race_date"])
    prior = {k: (v.race_date.to_numpy(), v.weight.to_numpy()) for k, v in past[past.horse_id.isin(set(e.horse_id))].groupby("horse_id")}
    mean5 = []
    for hid, day in zip(e.horse_id, e.race_date.to_numpy()):
        d, x = prior.get(hid, (np.array([], "datetime64[ns]"), np.array([])))
        x = x[d < day][-5:]
        mean5.append(np.nanmean(x) if np.isfinite(x).any() else np.nan)
    e["w_dev5"] = e.weight - np.array(mean5, float)
    e["w_rate"] = e.weight_diff / (e.weight - e.weight_diff)
    return h, e, feats


def matrix(w: bool) -> tuple[pd.DataFrame, list[str]]:
    """2018 年までの全馬(取消・除外を含む)の特徴。結果と市場の列は入れない。"""
    h, e, feats = tables(w)
    h = h[h.race_date.dt.year <= LAST]
    x = pd.concat([h[KEYS + feats], e[KEYS + feats]], ignore_index=True)
    x[feats] = x[feats].astype("float32")
    return x, feats


def fit(seed: int, w: bool) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, e, feats = tables(w)
    d, rows = h.race_date, []
    out = OUT / ("f_w" if w else "f_nw")
    out.mkdir(parents=True, exist_ok=True)
    for y in range(FIRST, LAST + 1):
        s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= t1)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        bst.save_model(str(out / f"model_{seed}_{y}.txt"), num_iteration=bst.best_iteration)
        x = e[e.race_date.dt.year == y]
        for part, on in ((h.loc[pr], True), (x, False)):
            rows.append(part[KEYS + ["horse_number"]].assign(f=bst.predict(part[feats].astype(float), raw_score=True,
                                                                           num_iteration=bst.best_iteration), started=on))
        print(seed, y, bst.best_iteration, flush=True)
    r = pd.concat(rows, ignore_index=True)
    old = pd.read_parquet((F.OUT if w else F.OUT_NW) / f"f_{seed}.parquet")
    m = r[r.started].merge(old, on=KEYS, how="left", suffixes=("", "_old"), validate="one_to_one")
    if not np.array_equal(m.f.to_numpy(), m.f_old.to_numpy()):
        raise SystemExit(f"F_NOT_IDENTICAL:{int((m.f != m.f_old).sum())}")
    r.to_parquet(out / f"f_{seed}.parquet", index=False)
    print(json.dumps({"seed": seed, "w": w, "rows": len(r), "started_identical": int(len(m))}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "features":
        features()
    else:
        fit(int(sys.argv[2]), sys.argv[3:] == ["w"])
