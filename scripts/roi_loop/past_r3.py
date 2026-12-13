"""第 3 回(旧期間)の学習と 1 回だけの採点。事前登録 = docs/roi-loop-20261211/past-cycle-r3-prereg.json。

  training/.venv/bin/python scripts/roi_loop/past_r3.py tyb          # 1999〜2011 の TYB 年度パック + BAC の発走時刻
  training/.venv/bin/python scripts/roi_loop/past_r3.py fit SEED     # 年 Y = 2003〜2011 を毎年学び直し(学習 1999〜Y−2・早期停止 Y−1)
  training/.venv/bin/python scripts/roi_loop/past_r3.py check        # 結果(勝敗・払戻)を見ない事前確認
  training/.venv/bin/python scripts/roi_loop/past_r3.py score        # 1 回だけ

表と特徴は old_period.py(研究の表と 2012〜13 年で一致を確認・parity.json)。特徴の列は forward-v1 の主と同じ並び + 馬体重 4 列。
"""
from __future__ import annotations

import datetime as dt
import glob
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_cycle as Q  # noqa: E402

ROOT = O.ROOT
OUT = O.OUT / "r3"
DOC = ROOT / "docs/roi-loop-20261211"
PRE = DOC / "past-cycle-r3-prereg.json"
RESULT = DOC / "past-cycle-r3.json"
ADD = DOC / "past-cycle-r3-addendum.json"
FROZEN = ["scripts/roi_loop/past_r3.py", "scripts/roi_loop/old_period.py", "scripts/roi_loop/r3_checks.py",
          "scripts/roi_loop/past_cycle.py", "scripts/roi_loop/new_info_study.py", "scripts/roi_loop/forward/daily.py",
          "scripts/jrdb_loop_probe197/common.py", "scripts/jrdb_loop_probe197/features_s.py",
          "scripts/jrdb_loop_probe197/features_b.py", "scripts/jrdb_loop_probe197/features_k.py"]
DATA = ["artifacts/roi_loop/old_period/horses.parquet", "artifacts/roi_loop/old_period/S_1999.parquet",
        "artifacts/roi_loop/old_period/B_1999.parquet", "artifacts/roi_loop/old_period/hjc_win.parquet",
        "artifacts/roi_loop/old_period/r3/tyb.parquet"] + [f"artifacts/roi_loop/old_period/r3/f_{s}.parquet" for s in range(1, 6)]


def _sha(path: str) -> str:
    import hashlib
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
FIRST, MAIN_END, LAST = 2003, 2009, 2011
W = ["weight", "weight_diff", "w_dev5", "w_rate"]
ALPHA = 0.05 / 12
BOOT = 10000


# ---------- 価格 ----------
def tyb() -> None:
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key

    recs = {}
    for p in glob.glob(str(ROOT / "artifacts/jrdb-archive200/raw/receipts/*.json")):
        r = json.loads(Path(p).read_text())
        if r.get("kind") == "TYB" and r.get("variant") == "archive" and r.get("name", "").endswith(".zip") \
                and r.get("status") == "RAW_CAPTURED" and 1999 <= r.get("year", 0) <= LAST:
            O.P.require(r["year"] not in recs, f"TYB_PACK_DUPLICATE:{r['year']}")
            recs[r["year"]] = r
    O.P.require(sorted(recs) == list(range(1999, LAST + 1)), "TYB_PACKS_MISSING")
    rows = []
    for y in sorted(recs):
        z = zipfile.ZipFile(io.BytesIO(Path(recs[y]["raw_path"]).read_bytes()))
        for n in sorted(z.namelist()):
            got, rejected, _ = split_records(z.read(n), 126)
            O.P.require(not rejected, f"TYB_FRAMING:{n}")
            for _l, _r, d in got:
                rid = race_id_from_key(d[:8].decode("ascii"), file_year=y)
                if rid is None:
                    continue
                odds, tk = d[72:78].strip(), d[84:88].strip()
                rows.append((rid, int(d[8:10]), float(odds) if odds else np.nan, d[47:48] == b"1",
                             (int(tk) // 100) * 60 + int(tk) % 100 if tk.isdigit() else np.nan))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "taken_min"])
    t = t.drop_duplicates()  # 年度パックの _t 版は同じ記録の写し
    O.P.require(not t.duplicated(["race_id", "horse_number"]).any(), "TYB_KEYS_AMBIGUOUS")
    bac = []
    O.P.WINDOW = (O.START, dt.date(LAST, 12, 31))
    for day, path in O.P.raw_days("BAC", dt.date(1999, 1, 1), dt.date(LAST, 12, 31)):
        bac.append(O.DY.read_bac(path, day)[["race_id", "post_min"]])
    post = pd.concat(bac).drop_duplicates("race_id", keep="last")
    t = t.merge(post, on="race_id", how="left")
    t["lead"] = t.post_min - t.taken_min
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "tyb.parquet", index=False)
    (OUT / "tyb.json").write_text(json.dumps({"packs": {y: recs[y]["raw_sha256"] for y in sorted(recs)}, "rows": len(t)}))
    print({"rows": len(t), "post_known": round(float(t.post_min.notna().mean()), 4),
           "lead_3_30": round(float(t.lead.between(3, 30).mean()), 4)})


# ---------- 表(new_info_study.load と同じ加工) ----------
def load() -> tuple[pd.DataFrame, list[str]]:
    h = pd.read_parquet(O.OUT / "horses.parquet")
    h = h[(h.race_date <= f"{LAST}-12-31")]
    h = h[h.odds > 0]
    n_all = h.groupby("race_id").horse_id.transform("size")
    wins = (h.win_payout > 0).groupby(h.race_id).transform("sum")
    h = h[(wins >= 1) & (n_all >= 5)].copy()
    s = pd.read_parquet(O.OUT / "S_1999.parquet")
    b = pd.read_parquet(O.OUT / "B_1999.parquet")
    h = h.merge(s, on=["race_id", "horse_id"], how="left").merge(b, on=["race_id", "horse_id"], how="left")
    h["horse_number"] = h.horse_number.astype(int)
    h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    inv = 1 / h.odds
    h["q"] = inv / inv.groupby(h.race_id).transform("sum")
    h["log_q"] = np.log(h.q)
    h["q_rank"] = h.groupby("race_id").q.rank(ascending=False, method="first")
    h["field_n"] = h.groupby("race_id").horse_id.transform("size")
    h["q_rel_max"] = h.q / h.groupby("race_id").q.transform("max")
    h["y_win"] = (h.win_payout > 0) / (h.win_payout > 0).groupby(h.race_id).transform("sum")
    for c in ("track_type", "sex"):
        h[c] = h[c].astype("category").cat.codes
    # 馬体重 4 列(new_info_screen.add_info と同じ式・過去 5 走はこの表の 1999 年から)
    h["weight"] = h.weight.where(h.weight.between(300, 700))
    o = h.sort_values(["horse_id", "race_date", "race_id"])
    prior = o.groupby("horse_id").weight.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    h["w_dev5"] = h.weight - prior.reindex(h.index)
    h["w_rate"] = h.weight_diff / (h.weight - h.weight_diff)
    ref = json.loads((Q.OUT / "f_nw_1.json").read_text())["feats"]  # forward-v1 の主の列(研究で使った並び)
    missing = [c for c in ref if c not in h.columns]
    O.P.require(not missing, f"FEATURES_MISSING:{missing}")
    return h, ref + W


def fit(seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, feats = load()
    d = h.race_date
    h["f"] = np.nan
    folds = []
    for y in range(FIRST, LAST + 1):
        s, v0, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= e)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
        folds.append({"year": y, "train_rows": int(tr.sum()), "rounds": int(bst.best_iteration)})
        print(seed, folds[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    h.loc[h.f.notna(), ["race_id", "horse_id", "f"]].to_parquet(OUT / f"f_{seed}.parquet", index=False)
    (OUT / f"f_{seed}.json").write_text(json.dumps({"feats": feats, "folds": folds}))


# ---------- 採点の母集団(第 2 回と同じ規則) ----------
def panel(h: pd.DataFrame | None = None) -> pd.DataFrame:
    if h is None:
        h, _ = load()
    h = h[h.race_date >= f"{FIRST}-01-01"].copy()
    for s in Q.SEEDS:
        h = h.merge(pd.read_parquet(OUT / f"f_{s}.parquet").rename(columns={"f": f"f{s}"}), on=["race_id", "horse_id"], how="left")
    O.P.require(not h.duplicated(["race_id", "horse_id"]).any(), "KEYS_NOT_UNIQUE")
    h["f"] = h[[f"f{s}" for s in Q.SEEDS]].mean(axis=1)
    h["f_complete"] = h[[f"f{s}" for s in Q.SEEDS]].notna().all(axis=1)
    t = pd.read_parquet(OUT / "tyb.parquet")
    h = h.merge(t, on=["race_id", "horse_number"], how="left")
    h["odds_buy"] = h.odds_tyb.where((h.odds_tyb > 0) & ~h.tyb_cancelled.fillna(True).astype(bool))
    ok = (h.odds_buy > 0) & h.lead.between(3, 30) & h.f_complete
    ok = ok.groupby(h.race_id).transform("all")
    return h[ok].sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def check() -> None:
    """勝敗・払戻を読まない確認: 年ごとのレース数・TYB の充足と取得時刻・特徴の充足・期待値 > 1.0 の点数。"""
    h, feats = load()
    hh = h[h.race_date >= f"{FIRST}-01-01"].drop(columns=["win_payout", "y_win", "finish_order", "result_status"])
    t = pd.read_parquet(OUT / "tyb.parquet")
    m = hh.merge(t, on=["race_id", "horse_number"], how="left")
    yr = m.race_date.dt.year
    x = panel(h).drop(columns=["win_payout", "y_win", "finish_order", "result_status"])
    inv = 1.0 / x.odds_buy
    z = np.log(inv / inv.groupby(x.race_id).transform("sum")) + x.f
    ez = np.exp(z - z.groupby(x.race_id).transform("max"))
    ev = ez / ez.groupby(x.race_id).transform("sum") * x.odds_buy
    out = {
        "races_by_year": hh.groupby(hh.race_date.dt.year).race_id.nunique().to_dict(),
        "tyb_price_rate": m.odds_tyb.gt(0).groupby(yr).mean().round(4).to_dict(),
        "lead_3_30_rate": m.lead.between(3, 30).groupby(yr).mean().round(4).to_dict(),
        "lead_median": m.lead.groupby(yr).median().to_dict(),
        "scored_races_by_year": x.groupby(x.race_date.dt.year).race_id.nunique().to_dict(),
        "bets_by_year": (ev > 1.0).groupby(x.race_date.dt.year).sum().to_dict(),
        "feature_fill": {c: round(float(hh[c].notna().mean()), 3) for c in feats},
        "f_sd_by_year": x.f.groupby(x.race_date.dt.year).std().round(4).to_dict(),
    }
    rr = m.assign(no_price=~(m.odds_tyb > 0) | m.tyb_cancelled.fillna(True).astype(bool), out_window=~m.lead.between(3, 30))
    g = rr.groupby("race_id").agg(y=("race_date", lambda d: d.iloc[0].year), venue=("race_id", lambda r: r.iloc[0][4:6]),
                                  rno=("race_id", lambda r: int(r.iloc[0][10:12])), no_price=("no_price", "any"),
                                  out_window=("out_window", "any"))
    g["scored"] = g.index.isin(set(x.race_id))
    out["race_exclusion_by_year"] = g.groupby("y").agg(races=("scored", "size"), scored=("scored", "sum"),
                                                       no_price=("no_price", "sum"), out_window=("out_window", "sum")).to_dict("index")
    out["scored_rate_by_venue"] = g.groupby("venue").scored.mean().round(3).to_dict()
    out["scored_rate_by_race_number"] = g.groupby("rno").scored.mean().round(3).to_dict()
    out["note"] = "登録済みの適格性判定(払戻のある勝ち馬・5 頭以上)以外に結果は使わず、回収率・勝率は計算しない"
    (OUT / "check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "feature_fill"}, ensure_ascii=False, default=str))
    low = {c: v for c, v in out["feature_fill"].items() if v < 0.5}
    print("fill<0.5:", low)


def score() -> None:
    O.P.require(not RESULT.exists(), "ALREADY_SCORED(1 回だけ)")
    pre = json.loads(PRE.read_text())
    O.P.require(abs(pre["alpha"] - ALPHA) < 1e-12 and pre["main_years"] == list(range(FIRST, MAIN_END + 1)), "PREREG_MISMATCH")
    add = json.loads(ADD.read_text())
    O.P.require(all(add["code_sha256"][f] == _sha(f) for f in FROZEN), "ADDENDUM_CODE_CHANGED")
    O.P.require(all(add["data_sha256"][f] == _sha(f) for f in DATA), "ADDENDUM_DATA_CHANGED")
    x = Q.ev_table(panel())
    hj = pd.read_parquet(O.OUT / "hjc_win.parquet")
    x = x.merge(hj, on=["race_id", "horse_number"], how="left")
    x["win_payout_hjc"] = x.win_payout_hjc.fillna(0.0)
    O.P.require(np.isclose(x.win_payout_hjc, x.win_payout.fillna(0)).all(), "HJC_SED_PAYOUT_DIFFER")
    buy = x.ev > 1.0
    O.P.require(np.isfinite(x.ev).all(), "EV_NOT_FINITE")
    ret = x.win_payout_hjc / 100.0  # 公式払戻(HJC)で精算
    day = x.race_date.dt.normalize()
    yr = x.race_date.dt.year
    res = {"round": 3, "alpha": ALPHA, "prereg_sha256": __import__("hashlib").sha256(PRE.read_bytes()).hexdigest()}
    for name, years in (("main", range(FIRST, MAIN_END + 1)), ("reported_2010_2011", range(2010, LAST + 1))):
        sel = buy & yr.isin(list(years))
        S = sel.astype(float).groupby(day).sum()
        P = (ret * sel).groupby(day).sum()
        S, P = S[S.index.year.isin(list(years))], P[P.index.year.isin(list(years))]
        s, p = S.to_numpy(), P.to_numpy()
        O.P.require(s.sum() > 0, f"NO_BETS:{name}")
        roi = p.sum() / s.sum()
        rng = np.random.default_rng(20261212)
        boot = np.empty(BOOT)
        for i in range(BOOT):
            w = np.bincount(rng.integers(0, len(s), len(s)), minlength=len(s)).astype(float)
            boot[i] = (w @ p) / (w @ s)
        O.P.require(np.isfinite(boot).all(), "BOOT_NOT_FINITE")
        se = boot.std(ddof=1)
        O.P.require(se > 0, "SE_ZERO")
        crit = float(np.quantile((boot - roi) / se, 1 - ALPHA))
        by = (ret * sel).groupby(yr).sum() / sel.groupby(yr).sum()
        by = by[by.index.isin(list(years))]
        O.P.require(len(by) == len(list(years)), f"YEAR_WITHOUT_BETS:{name}")
        z = ret[sel].sort_values(ascending=False).to_numpy().copy()
        z[:10] = 0
        last3 = sel & yr.isin([2007, 2008, 2009])
        r = {"bets": int(s.sum()), "races": int(x.race_id[yr.isin(list(years))].nunique()), "days": int(len(s)),
             "roi": float(roi), "se": float(se), "crit": crit, "lower": float(roi - crit * se),
             "by_year": {int(k): round(float(v), 4) for k, v in by.items()},
             "top10_zeroed": float(z.sum() / len(z))}
        if name == "main":
            r["last3_2007_2009"] = float(ret[last3].sum() / last3.sum())
            r["main_pass"] = r["lower"] > 1.0
            r["aux_pass"] = bool((by > 1.0).sum() >= 4 and r["last3_2007_2009"] > 1.0 and r["top10_zeroed"] > 1.0)
        res[name] = r
    res["verdict"] = "ADOPT_LIMITED" if res["main"]["main_pass"] and res["main"]["aux_pass"] else "NOT_ADOPTED"
    res["scored_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"tyb": tyb, "check": check, "score": score}.get(cmd, lambda: fit(int(sys.argv[2])))()
