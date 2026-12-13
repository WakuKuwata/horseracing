"""forward-v1 の規則を、直前時点の回収率を一度も計算していない 2013〜2022 年に 1 回だけ当てる(2026-12-12・利用者の決定)。

  training/.venv/bin/python scripts/roi_loop/past_test.py tyb            # TYB 年度パック → past/tyb.parquet(結果は読まない)
  training/.venv/bin/python scripts/roi_loop/past_test.py fit nw SEED    # 毎年学び直し(SEED=1..5)
  training/.venv/bin/python scripts/roi_loop/past_test.py fit f0 1       # 基準 F0(市場だけの再校正)
  training/.venv/bin/python scripts/roi_loop/past_test.py check          # 採点の計算を既読の V で研究の derive_timed と照合
  training/.venv/bin/python scripts/roi_loop/past_test.py score          # 1 回だけ。判定を docs/roi-loop-20261211/past-test.json へ

判定の条件は docs/roi-loop-20261211/past-test-prereg.json(計算前に台帳ブランチへ push)。
- 年 Y(暦年)ごとに、学習 = 2010-01-01〜Y−2 年末、早期停止 = Y−1 年、予測 = Y 年。特徴は forward-v1 の主(馬体重なし)、
  パラメータは研究の PARAMS(seed だけ 1〜5)。f̄ = 5 本の raw score の平均。
- 直前の価格 = JRDB TYB 年度パックの単勝オッズ。発走時刻はファイルに無いので研究 DB の races.post_time で補う。
  レースの全出走馬に TYB オッズ > 0(取消でない)があり、全馬のオッズ取得時刻が発走の 3〜30 分前のレースだけ。
- q = 1/TYB オッズを出走馬で正規化・p = softmax(log q + f̄)・p × TYB オッズ > 1.0 を 100 円買い、公式払戻で精算。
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scrape" / "src"))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

OUT = C.ROOT / "artifacts/roi_loop/past"
DOC = C.ROOT / "docs/roi-loop-20261211"
YEARS = list(range(2013, 2023))
SEEDS = [1, 2, 3, 4, 5]
NM = ["F1", "F1b", "F2", "F3", "F4"]
DSN = "postgresql://aiuma:aiuma@localhost:15432/horseracing_jrdb"
BOOT, ALPHA = 2000, 0.05


# ---------- 直前の価格 ----------
def tyb() -> None:
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    import psycopg

    recs = {}
    for p in glob.glob(str(C.ROOT / "artifacts/jrdb-archive200/raw/receipts/*.json")):
        r = json.loads(Path(p).read_text())
        if r.get("kind") == "TYB" and r.get("variant") == "archive" and r.get("name", "").endswith(".zip") \
                and r.get("status") == "RAW_CAPTURED" and r.get("year") in YEARS:
            assert r["year"] not in recs, r["year"]
            recs[r["year"]] = r
    assert sorted(recs) == YEARS
    rows = []
    for y in YEARS:
        z = zipfile.ZipFile(io.BytesIO(Path(recs[y]["raw_path"]).read_bytes()))
        for n in sorted(z.namelist()):
            assert n.upper().startswith("TYB") and "_T" not in n.upper(), n
            got, rejected, _ = split_records(z.read(n), 126)
            assert not rejected, n
            for _l, _r, d in got:
                rid = race_id_from_key(d[:8].decode("ascii"), file_year=y)
                if rid is None:
                    continue
                odds, tk = d[72:78].strip(), d[84:88].strip()
                rows.append((rid, int(d[8:10]), float(odds) if odds else np.nan, d[47:48] == b"1",
                             (int(tk) // 100) * 60 + int(tk) % 100 if tk.isdigit() else np.nan, recs[y]["raw_sha256"]))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "taken_min", "pack_sha256"])
    assert not t.duplicated(["race_id", "horse_number"]).any()
    with psycopg.connect(DSN) as con:
        pt = pd.read_sql("select race_id, post_time from races where race_date between '2013-01-01' and '2022-12-31'", con)
    jst = pt.post_time.dt.tz_convert("Asia/Tokyo")
    pt["post_min"] = jst.dt.hour * 60 + jst.dt.minute
    t = t.merge(pt[["race_id", "post_min"]], on="race_id", how="left")
    t["lead"] = t.post_min - t.taken_min
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "tyb.parquet", index=False)
    print({"rows": len(t), "lead_in_3_30": round(float(t.lead.between(3, 30).mean()), 4), "packs": {y: recs[y]["raw_sha256"][:12] for y in YEARS}})


# ---------- 毎年学び直し ----------
def fit(mode: str, seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, g = N.load()
    d = h.race_date
    feats = list(g["F0"]) if mode == "f0" else [c for p in NM for c in g[p] if c not in ("weight", "weight_diff")]
    h["f"] = np.nan
    folds = []
    for y in YEARS:
        s, v0, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= e)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        h.loc[pr, "f"] = bst.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
        folds.append({"year": y, "rounds": int(bst.best_iteration), "train_rows": int(tr.sum())})
        print(mode, seed, folds[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    h.loc[h.f.notna(), ["race_id", "horse_id", "f"]].to_parquet(OUT / f"f_{mode}_{seed}.parquet", index=False)
    (OUT / f"f_{mode}_{seed}.json").write_text(json.dumps({"feats": feats, "folds": folds, "params": {k: v for k, v in N.PARAMS.items()}}, default=str))


# ---------- 採点 ----------
def bets(x: pd.DataFrame, f_col: str) -> pd.DataFrame:
    """x: 1 行 1 出走馬(race_id, horse_number 順)、odds_tyb と f_col。p × オッズ > 1.0 の行を返す。"""
    inv = 1.0 / x.odds_tyb
    q = inv / inv.groupby(x.race_id).transform("sum")
    z = np.log(q) + x[f_col]
    ez = np.exp(z - z.groupby(x.race_id).transform("max"))
    p = ez / ez.groupby(x.race_id).transform("sum")
    x = x.assign(p=p, ev=p * x.odds_tyb)
    return x[x.ev > 1.0]


def block_boot(ret: pd.Series, blocks: pd.Series, seed: int = 11) -> np.ndarray:
    t = pd.DataFrame({"v": ret.to_numpy(float), "n": 1.0, "b": blocks.to_numpy()}).groupby("b")[["v", "n"]].sum().to_numpy()
    w = np.random.default_rng(seed).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
    s, c = (w @ t).T
    return s / c


def panel() -> pd.DataFrame:
    h, _g = N.load()
    h = h[(h.race_date >= "2013-01-01") & (h.race_date <= "2022-12-31")]
    for s in SEEDS:
        h = h.merge(pd.read_parquet(OUT / f"f_nw_{s}.parquet").rename(columns={"f": f"f{s}"}), on=["race_id", "horse_id"], how="left")
    h = h.merge(pd.read_parquet(OUT / "f_f0_1.parquet").rename(columns={"f": "f0"}), on=["race_id", "horse_id"], how="left")
    h["f_nw"] = h[[f"f{s}" for s in SEEDS]].mean(axis=1)
    t = pd.read_parquet(OUT / "tyb.parquet")
    h = h.drop(columns=[c for c in ("odds_tyb", "tyb_cancelled", "lead") if c in h])  # パネルの odds_tyb は 2023 年〜の別系統
    h["horse_number"] = h.horse_number.astype(int)
    h = h.merge(t[["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "lead"]], on=["race_id", "horse_number"], how="left")
    return h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def tyb_eligible(h: pd.DataFrame, lo: float = 3.0, hi: float = 30.0) -> pd.Series:
    ok = (h.odds_tyb > 0) & ~h.tyb_cancelled.fillna(True).astype(bool) & h.lead.between(lo, hi)
    return ok.groupby(h.race_id).transform("all")


def evaluate(h: pd.DataFrame, f_col: str = "f_nw", lead=(3.0, 30.0)) -> dict:
    x = h[tyb_eligible(h, *lead) & h[f_col].notna()].reset_index(drop=True)
    b = bets(x, f_col)
    ret = (b.win_payout.fillna(0) / 100.0).reset_index(drop=True)
    b = b.reset_index(drop=True)
    yr = b.race_date.dt.year
    by_year = ret.groupby(yr).agg(["size", "mean"])
    zero_top = ret.copy()
    zero_top.loc[ret.sort_values(ascending=False).index[:10]] = 0.0
    day = block_boot(ret, b.race_date)
    week = block_boot(ret, b.race_date.dt.strftime("%G-%V"))
    return {"races": int(x.race_id.nunique()), "bets": int(len(b)), "hits": int((ret > 0).sum()), "roi": float(ret.mean()),
            "day_lower_one_sided_95": float(np.quantile(day, ALPHA)), "week_lower_one_sided_95": float(np.quantile(week, ALPHA)),
            "years_above_1": int((by_year["mean"] > 1.0).sum()),
            "by_year": {int(k): {"bets": int(v["size"]), "roi": round(float(v["mean"]), 4)} for k, v in by_year.iterrows()},
            "roi_top10_payouts_zeroed": float(zero_top.mean()),
            "_bets": b[["race_id", "horse_number", "race_date", "odds_tyb", "p", "ev", "win_payout"]]}


def prediction(h: pd.DataFrame) -> dict:
    e = h[h.f_nw.notna() & h.f0.notna()].reset_index(drop=True)
    st = N.race_bounds(e.race_id.to_numpy())
    y, lq = e.y_win.to_numpy(), e.log_q.to_numpy()
    diff = N.race_loss_win(lq + e.f_nw.to_numpy(), st, y) - N.race_loss_win(lq + e.f0.to_numpy(), st, y)
    days = e.race_date.to_numpy()[st]
    m, lo, hi = N.boot(diff, days)
    by = pd.Series(diff).groupby(pd.DatetimeIndex(days).year).mean()
    return {"races": int(len(st)), "diff_vs_f0": m, "ci95": [lo, hi], "by_year": {int(k): round(float(v), 5) for k, v in by.items()}}


def check() -> None:
    """採点の式(bets)が研究の derive_timed(f_nw・直前・期待値>1.0)と同じ買い目になるかを既読の V で確かめる。"""
    h0, _ex, _ = C.load_panel(timed=True)
    elig = C.eligible_races(h0, ["tyb"])
    h0 = h0[h0.race_id.isin(elig) & (h0.race_date >= C.V_START) & (h0.race_date <= C.V_END) & h0.f_nw.notna()]
    ref = C.derive_timed(h0.copy(), "tyb")
    ref = ref[ref.evv_s > 1.0]
    x = h0.sort_values(["race_id", "horse_number"]).reset_index(drop=True).rename(columns={})
    mine = bets(x.assign(odds_tyb=x.odds_tyb.where(x.odds_tyb > 0)), "f_nw")
    a = set(zip(ref.race_id, ref.horse_id))
    b = set(zip(mine.race_id, mine.horse_id))
    print({"research_bets": len(a), "mine": len(b), "same": a == b, "only_research": len(a - b), "only_mine": len(b - a)})


def score() -> None:
    target = DOC / "past-test.json"
    assert not target.exists(), "PAST_TEST_ALREADY_SCORED(1 回だけ)"
    pre = json.loads((DOC / "past-test-prereg.json").read_text())
    h = panel()
    main = evaluate(h)
    pred = prediction(h)
    g = pre["gates"]
    gates = {
        "G1_day_block_lower": main["day_lower_one_sided_95"] > g["G1_day_block_lower_gt"],
        "G2_years_above_1": main["years_above_1"] >= g["G2_years_above_1_min"],
        "G3_top10_zeroed": main["roi_top10_payouts_zeroed"] > g["G3_top10_zeroed_gt"],
        "G4_prediction_ci_hi": pred["ci95"][1] < g["G4_prediction_ci_hi_lt"],
        "G5_week_block_lower": main["week_lower_one_sided_95"] > g["G5_week_block_lower_gt"],
    }
    sens = {}
    for s in SEEDS:
        r = evaluate(h, f"f{s}")
        sens[f"seed{s}"] = {k: r[k] for k in ("bets", "roi", "day_lower_one_sided_95")}
    r = evaluate(h, lead=(11.0, 30.0))
    sens["taken_lead_ge_11"] = {k: r[k] for k in ("races", "bets", "roi", "day_lower_one_sided_95")}
    b = main.pop("_bets")
    band = pd.cut(b.odds_tyb, [1, 5, 10, 20, 50, 100, 1e9])
    sens["by_odds_band"] = (b.win_payout.fillna(0) / 100).groupby(band, observed=True).agg(["size", "mean"]).round(4) \
        .rename(index=str).to_dict("index")
    out = {"prereg_sha256": pre["_sha256"] if "_sha256" in pre else None, "main": main, "prediction": pred, "gates": gates,
           "verdict": "ADOPT_LIMITED" if all(gates.values()) else "NOT_ADOPTED", "sensitivity_reported_only": sens,
           "scored_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    b.to_parquet(OUT / "bets.parquet", index=False)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tyb":
        tyb()
    elif cmd == "fit":
        fit(sys.argv[2], int(sys.argv[3]))
    elif cmd == "check":
        check()
    elif cmd == "score":
        score()
