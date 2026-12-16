"""211 timed-v1 の年替わり: 予測年 Y の束を作る(specs/211-timed-reference-display/rollover-2027.md)。

研究のコード(r6・fit・past_r3)と freeze.py は編集しない。モジュールの定数をこのプロセスの中だけ差し替えて呼ぶ。
run.py はこのファイルを読み込まない(本番の lock に入らない)。

  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py check 2027 [--root R] [--db]      # T1〜T4
  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py ext 2027 [--root R] [--db]        # 延長版 f・E1〜E5
  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py f <seed> 2027 [--root R] [--twice] # F1・f(Y)・F2
  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py coef 2027 [--root R]              # C1・a・b・r̂(Y)
  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py rule 2027 [--root R]              # R1〜R3・規則(Y)
  training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py manifest 2027 [--root R]          # 照合の合格を確かめて manifest・golden

--root は limited の束の置き場(予行は別の場所・本番は既定のリポジトリ)。出力は <root>/artifacts/roi_loop/timed-v1/models/<Y>/。
学習は非開催日に nice で。DB は読むだけ(--db のときだけ)。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "timed"))
sys.path.insert(0, str(HERE.parent / "limited"))
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402
import fit as TF  # noqa: E402
import r6  # noqa: E402
import importlib.util as _iu  # noqa: E402

_ys = _iu.spec_from_file_location("years", HERE.parent / "limited" / "years.py")  # limited の years(名前で探さない)
Y = sys.modules.get("years") or _iu.module_from_spec(_ys)
if "years" not in sys.modules:
    sys.modules["years"] = Y
    _ys.loader.exec_module(Y)
require_years = Path(Y.__file__).resolve() == (HERE.parent / "limited" / "years.py").resolve()

TP = "prev"
SEEDS = r6.SEEDS
RESEARCH_END = pd.Timestamp("2026-11-08")  # 第 6 回の研究の表・学外の行の終わり
RESEARCH_TABLE = TF.TABLE
RESEARCH_F = TF.OUT_NW
RESEARCH_OOS = r6.OUT / f"oos_{TP}.parquet"
RESULT = ROOT / "docs/roi-loop-20261211/past-cycle-r6.json"
FROZEN = ROOT / "artifacts/roi_loop/timed-v1/models"  # 凍結済みの年の束(2026 は freeze.py が作った)
TABLE_FILES = ("horses.parquet", "S_1999.parquet", "B_1999.parquet", "base_1999.parquet")
KEYS = ["race_id", "horse_id"]
OOS_INPUTS = ["race_id", "race_date", "year", "horse_number", "O", "lead", "log_q", "rank", "field_n", "f", "odds", "win", "pay", "y"]
OOS_OUT = ["f", "O", "log_q", "p", "p0", "r", "r0", "a", "b", "a0"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_frame(d: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes()).hexdigest()


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


def dump(p: Path, obj: dict, c: "Ctx | None" = None) -> None:
    if c is not None:
        obj["table_id"] = c.table_id()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in obj.items() if k not in ("feats", "stats")}, ensure_ascii=False, default=str)[:2000], flush=True)


class Ctx:
    def __init__(self, year: int, root: Path):
        self.year, self.root = year, root
        self.bundle = Y.staged(year, root)
        self.table = self.bundle.table
        self.out = root / "artifacts/roi_loop/timed-v1/models" / str(year)
        self.ext = self.out / "ext"
        self.prev_models = FROZEN / str(year - 1)

    def report(self, name: str) -> Path:
        return self.out / "checks" / f"{name}.json"

    def table_id(self) -> str:
        """この回の入力の表の世代(表のファイルの sha をまとめたもの)。すべての検査の報告に入れ、manifest で一致を求める
        (表を作り直した後に、前の表で作った検査・モデルを混ぜない)。"""
        files = sorted(p for p in self.table.glob("*.parquet"))
        return hashlib.sha256("".join(f"{p.name}:{sha(p)}\n" for p in files).encode()).hexdigest()


def same(a: np.ndarray, b: np.ndarray) -> bool:
    """値と欠損の位置まで同じ(NaN は NaN 同士で同じ)。"""
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        a, b = a.astype(float), b.astype(float)
        return bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())
    return bool((pd.Series(a).fillna("<NA>").to_numpy() == pd.Series(b).fillna("<NA>").to_numpy()).all())


@contextlib.contextmanager
def table_at(table: Path, last: int):
    """past_r3.load をこの表に向ける(馬体重なし)。抜けるときに元へ戻す。"""
    saved = (O.OUT, R.LAST, list(R.W))
    O.OUT, R.LAST = table, last
    R.W = []
    try:
        yield
    finally:
        O.OUT, R.LAST, R.W = saved[0], saved[1], saved[2]


@contextlib.contextmanager
def frames_at(table: Path, f_dir: Path, end: str):
    """r6.frames をこの表・この f に向ける。"""
    saved = (r6.F.TABLE, r6.F.OUT_NW, r6.END)
    r6.F.TABLE, r6.F.OUT_NW, r6.END = table, f_dir, end
    try:
        yield
    finally:
        r6.F.TABLE, r6.F.OUT_NW, r6.END = saved


def load(table: Path, last: int) -> tuple[pd.DataFrame, list[str]]:
    with table_at(table, last):
        return R.load()


def code_map(table: Path, last: int) -> dict:
    """R.load の後の実際の符号の対応(値 → 番号)。欠損は −1。"""
    h, feats = load(table, last)
    raw = pd.read_parquet(table / "horses.parquet", columns=KEYS + ["track_type", "sex"])
    m = h[KEYS + ["track_type", "sex"]].merge(raw, on=KEYS, suffixes=("_code", "_raw"), validate="one_to_one")
    out = {}
    for c in ("track_type", "sex"):
        pairs = m[[f"{c}_raw", f"{c}_code"]].astype({f"{c}_raw": object}).fillna({f"{c}_raw": "<NA>"}).drop_duplicates()
        require(not pairs[f"{c}_raw"].duplicated().any(), f"CODE_NOT_FUNCTION:{c}")
        out[c] = {str(k): int(v) for k, v in sorted(zip(pairs[f"{c}_raw"], pairs[f"{c}_code"]), key=lambda t: t[1])}
    out["feats"] = feats
    out["dtypes"] = {c: str(h[c].dtype) for c in feats}
    return out


# ---------- T1〜T4 ----------
def _dates(table: Path) -> pd.Series:
    h = pd.read_parquet(table / "horses.parquet", columns=["race_id", "race_date"]).drop_duplicates("race_id")
    return h.set_index("race_id").race_date


def t1_old(c: Ctx) -> dict:
    """1999-01-01〜研究の終端の行を、研究の表と厳密に照合する(キー・値・欠損・行の順・型)。"""
    dn, do = _dates(c.table), _dates(RESEARCH_TABLE)
    rep = {}
    for name in TABLE_FILES:
        a, b = pd.read_parquet(c.table / name), pd.read_parquet(RESEARCH_TABLE / name)
        a = a[a.race_id.map(dn) <= RESEARCH_END].reset_index(drop=True)
        b = b[b.race_id.map(do) <= RESEARCH_END].reset_index(drop=True)
        r = {"rows_new": len(a), "rows_research": len(b), "columns_equal": list(a.columns) == list(b.columns)}
        r["dtypes_equal"] = r["columns_equal"] and all(str(a[x].dtype) == str(b[x].dtype) for x in a.columns)
        r["keys_in_order"] = len(a) == len(b) and bool((a[["race_id"]].to_numpy() == b[["race_id"]].to_numpy()).all())
        bad = [x for x in a.columns if x in b.columns and not (len(a) == len(b) and same(a[x].to_numpy(), b[x].to_numpy()))]
        r["columns_mismatch"] = bad
        r["ok"] = bool(r["columns_equal"] and r["dtypes_equal"] and r["keys_in_order"] and not bad)
        rep[name] = r
    return {"ok": all(v["ok"] for v in rep.values()), "files": rep, "until": str(RESEARCH_END.date())}


def t2_codes(c: Ctx) -> dict:
    new, old = code_map(c.table, c.year - 1), code_map(RESEARCH_TABLE, 2026)
    rep = {k: new[k] == old[k] for k in ("track_type", "sex", "feats", "dtypes")}
    return {"ok": all(rep.values()), "equal": rep, "new": {k: new[k] for k in ("track_type", "sex")},
            "research": {k: old[k] for k in ("track_type", "sex")}}


def db_horses(first: dt.date, last: dt.date) -> pd.DataFrame:
    sys.path.insert(0, str(HERE.parent / "forward"))
    import psycopg
    import settle as ST
    with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
        cur.execute("""select r.race_date, rh.race_id, rh.horse_number, rh.entry_status from race_horses rh
                       join races r using (race_id) where r.race_date >= %s and r.race_date <= %s""", (first, last))
        d = pd.DataFrame(cur.fetchall(), columns=["race_date", "race_id", "horse_number", "entry_status"])
        cur.execute("""select o.race_id, o.horse_number, o.payout_yen::float8 from official_win_payouts o
                       join races r using (race_id) where r.race_date >= %s and r.race_date <= %s""", (first, last))
        p = pd.DataFrame(cur.fetchall(), columns=["race_id", "horse_number", "payout_yen"])
    d["horse_number"] = d.horse_number.astype(int)
    p["horse_number"] = p.horse_number.astype(int)
    return d.merge(p, on=["race_id", "horse_number"], how="left", validate="one_to_one")


def t3_complete(c: Ctx, end: dt.date, use_db: bool) -> dict:
    """研究の終端の後〜end を、DB の出走馬とレース×馬番で突き合わせ、段階ごとの行数と除外の理由を固定する。"""
    first = (RESEARCH_END + pd.Timedelta(days=1)).date()
    h = pd.read_parquet(c.table / "horses.parquet")
    h = h[(h.race_date > RESEARCH_END) & (h.race_date <= pd.Timestamp(end))].copy()
    h["horse_number"] = h.horse_number.astype(int)
    rep = {"from": str(first), "to": str(end), "table_rows": len(h), "table_races": int(h.race_id.nunique()),
           "table_days": sorted(str(x.date()) for x in h.race_date.unique())}
    # 段階: 確定オッズ > 0 → 勝ち馬あり・5 頭以上(past_r3.load・r6.base と同じ)
    s1 = h[h.odds > 0]
    n_all = s1.groupby("race_id").horse_id.transform("size")
    wins = (s1.win_payout > 0).groupby(s1.race_id).transform("sum")
    s2 = s1[(wins >= 1) & (n_all >= 5)]
    rep["stages"] = {"odds_positive": len(s1), "population": len(s2), "population_races": int(s2.race_id.nunique()),
                     "dropped_odds": len(h) - len(s1), "dropped_races_no_winner_or_small": int(s1.race_id.nunique() - s2.race_id.nunique())}
    rep["ok"] = True
    if use_db:
        db = db_horses(first, end)
        started = db[db.entry_status == "started"]
        a = set(zip(started.race_id, started.horse_number))
        b = set(zip(s1.race_id, s1.horse_number))
        rep["db"] = {"rows": len(db), "started": len(started), "status": db.entry_status.value_counts().to_dict(),
                     "days": sorted(str(x) for x in pd.to_datetime(db.race_date).dt.date.unique()),
                     "started_not_in_table": sorted(f"{r}:{n}" for r, n in a - b)[:50], "n_started_not_in_table": len(a - b),
                     "table_not_started": sorted(f"{r}:{n}" for r, n in b - a)[:50], "n_table_not_started": len(b - a)}
        rep["ok"] = bool(not (a - b) and not (b - a) and rep["db"]["days"] == rep["table_days"])
    return rep


def check(c: Ctx, use_db: bool) -> dict:
    end = dt.date(c.year - 1, 12, 31)
    h = pd.read_parquet(c.table / "horses.parquet", columns=["race_date"])
    last_day = h.race_date.max().date()
    rep = {"year": c.year, "table": str(c.table), "last_day": str(last_day),
           "T1": t1_old(c), "T2": t2_codes(c), "T3": t3_complete(c, min(end, last_day), use_db),
           "T4": {"ok": bool(last_day <= end), "max_date": str(last_day)}}
    rep["ok"] = all(rep[k]["ok"] for k in ("T1", "T2", "T3", "T4"))
    dump(c.report("check"), rep, c)
    return rep


# ---------- 延長版 f・E1〜E5 ----------
def frozen_parts(year: int) -> dict:
    md = FROZEN / str(year)
    man = json.loads((md / "manifest.json").read_text())
    require(man["predict_year"] == year and man["time_point"] == TP, "FROZEN_MANIFEST_YEAR")
    models = {}
    for s, m in man["f"]["models"].items():
        p = md / m["path"]
        require(sha(p) == m["sha256"], f"FROZEN_F_SHA:{s}")
        models[int(s)] = (lgb.Booster(model_file=str(p)), int(m["best_iteration"]))
    for k in ("rhat", "rhat0"):
        require(sha(md / f"{k}.txt") == man["coef"][f"{k}_sha256"], f"FROZEN_{k.upper()}_SHA")
    return {"man": man, "models": models, "feats": man["f"]["feats"], "dir": md}


def ext(c: Ctx, use_db: bool) -> dict:
    """2026 年の凍結部品で 11-09 以降の学外の行を足し、研究との一致(E1・E2・E3)と結果の列(E4・E5)を確かめる。"""
    prev = c.year - 1
    P = frozen_parts(prev)
    h, feats = load(c.table, prev)
    require(feats == P["feats"], "FEATS_CHANGED")
    yr = h[h.race_date.dt.year == prev]
    rep = {"year": c.year, "rows_prev_year": len(yr)}
    c.ext.mkdir(parents=True, exist_ok=True)
    e1 = {}
    for s, (bst, it) in sorted(P["models"].items()):
        f = bst.predict(yr[feats], raw_score=True, num_iteration=it)
        mine = yr[KEYS + ["race_date"]].assign(f=f)
        ref = pd.read_parquet(RESEARCH_F / f"f_{s}.parquet")
        old = mine[mine.race_date <= RESEARCH_END]
        j = old.merge(ref, on=KEYS, how="left", suffixes=("", "_r"), validate="one_to_one")
        e1[s] = {"rows": len(old), "missing": int(j.f_r.isna().sum()), "equal": bool(np.array_equal(j.f.to_numpy(), j.f_r.to_numpy()))}
        ref_yr = ref.merge(_dates(RESEARCH_TABLE).rename("race_date"), left_on="race_id", right_index=True)
        e1[s]["research_rows_prev_year"] = int((ref_yr.race_date.dt.year == prev).sum())
        new = mine[mine.race_date > RESEARCH_END][KEYS + ["f"]]
        require(not new.duplicated(KEYS).any() and not ref.duplicated(KEYS).any(), f"F_KEYS_DUP:{s}")
        full = pd.concat([ref, new], ignore_index=True)
        require(not full.duplicated(KEYS).any(), f"F_OVERLAP:{s}")
        full.to_parquet(c.ext / f"f_{s}.parquet", index=False)
        e1[s]["new_rows"], e1[s]["ext_sha256"] = len(new), sha(c.ext / f"f_{s}.parquet")
    rep["E1"] = {"ok": all(v["equal"] and v["missing"] == 0 and v["rows"] == v["research_rows_prev_year"] for v in e1.values()), "seeds": e1}
    # frames(prev) と 2026 年の学外の行
    with frames_at(c.table, c.ext, f"{prev}-12-31"):
        d = r6.frames((TP,))[TP]
    rep["frames"] = {"rows": len(d), "rows_prev_year": int((d.year == prev).sum()), "max_date": str(d.race_date.max().date()),
                     "price_files": {p.name: sha(p) for p in (r6.OUT / "prices_tyb.parquet", r6.OUT / "prices_t10.parquet")}}
    o = r6.oos_year(d, prev).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    res = pd.read_parquet(RESEARCH_OOS)
    rp = res[res.year == prev].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    old = o[o.race_date <= RESEARCH_END].reset_index(drop=True)
    keys = old[["race_id", "horse_number"]].equals(rp[["race_id", "horse_number"]])
    rep["E2"] = {"rows": len(old), "research_rows": len(rp), "keys_equal": bool(keys),
                 "columns": {k: bool(keys and np.array_equal(old[k].to_numpy(), rp[k].to_numpy())) for k in OOS_OUT}}
    rep["E2"]["ok"] = bool(keys and all(rep["E2"]["columns"].values()))
    # E3: 2026 年より前の学外の行の入力が、延長版の frames と同じ(学外の値は研究のものをそのまま使う)
    a = d[(d.year < prev) & (d.year >= res.year.min())].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    b = res[res.year < prev].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    k3 = a[["race_id", "horse_number"]].equals(b[["race_id", "horse_number"]])
    cols = [x for x in OOS_INPUTS if x in b.columns]
    rep["E3"] = {"rows": len(a), "research_rows": len(b), "first_year": int(res.year.min()), "keys_equal": bool(k3),
                 "columns": {x: bool(k3 and same(a[x].to_numpy(), b[x].to_numpy())) for x in cols}}
    rep["E3"]["ok"] = bool(k3 and all(rep["E3"]["columns"].values()))
    # E5: 延長部分の結果の列を入れ替えても、その年の学外の値とマスクは変わらない
    dd = d.copy()
    m = dd.race_date > RESEARCH_END
    rng = np.random.default_rng(20261215)
    for x in ("odds", "win", "pay", "y"):
        dd.loc[m, x] = rng.permutation(dd.loc[m, x].to_numpy())
    o2 = r6.oos_year(dd, prev).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    rep["E5"] = {"ok": bool(all(np.array_equal(o[k].to_numpy(), o2[k].to_numpy()) for k in ("p", "p0", "r", "r0")))}
    new = o[o.race_date > RESEARCH_END]
    rep["new_rows"], rep["new_races"], rep["new_days"] = len(new), int(new.race_id.nunique()), int(new.race_date.nunique())
    if use_db and len(new):
        db = db_horses(new.race_date.min().date(), new.race_date.max().date())
        j = new[["race_id", "horse_number", "win", "pay"]].merge(db, on=["race_id", "horse_number"], how="left")
        paid = j.payout_yen.fillna(0.0)
        rep["E4"] = {"rows": len(j), "missing_in_db": int(j.entry_status.isna().sum()),
                     "win_mismatch": int(((paid > 0) != j.win).sum()), "pay_mismatch": int((j.pay != paid).sum()),
                     "dead_heat_races": int((j[j.win].groupby("race_id").size() > 1).sum())}
        rep["E4"]["ok"] = rep["E4"]["missing_in_db"] == 0 and rep["E4"]["win_mismatch"] == 0 and rep["E4"]["pay_mismatch"] == 0
    else:
        rep["E4"] = {"ok": None, "skipped": "no db" if not use_db else "no new rows"}
    o.to_parquet(c.ext / f"oos_{TP}_{prev}.parquet", index=False)
    rep["oos_prev_year_sha256"] = sha(c.ext / f"oos_{TP}_{prev}.parquet")
    rep["ok"] = bool(rep["E1"]["ok"] and rep["E2"]["ok"] and rep["E3"]["ok"] and rep["E5"]["ok"] and rep["E4"]["ok"] is not False)
    dump(c.report("ext"), rep, c)
    return rep


def ext_frames(c: Ctx) -> pd.DataFrame:
    with frames_at(c.table, c.ext, f"{c.year - 1}-12-31"):
        return r6.frames((TP,))[TP]


# ---------- f ----------
def _fit_f(h: pd.DataFrame, feats: list[str], seed: int, year: int, path: Path) -> dict:
    N.PARAMS.update(seed=seed, num_threads=3)  # freeze.fit_f・past_r3.fit と同じ
    d = h.race_date
    tr = (d < pd.Timestamp(f"{year - 1}-01-01")).to_numpy()
    va = ((d >= pd.Timestamp(f"{year - 1}-01-01")) & (d < pd.Timestamp(f"{year}-01-01"))).to_numpy()
    bst = N.fit_win(h, feats, tr, va)
    path.parent.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(path))
    return {"best_iteration": int(bst.best_iteration), "train_rows": int(tr.sum()), "valid_rows": int(va.sum()), "sha256": sha(path)}


def fit_f(c: Ctx, seed: int, twice: bool) -> dict:
    h, feats = load(c.table, c.year - 1)
    P = frozen_parts(c.year - 1)
    require(feats == P["feats"], "FEATS_CHANGED")
    rep = {"seed": seed, "year": c.year}
    # F1: 同じ入口を前の年で回すと、凍結済みの前の年のモデルとバイト一致
    f1 = _fit_f(h, feats, seed, c.year - 1, c.out / "checks" / f"f1_{seed}.txt")
    want = P["man"]["f"]["models"][str(seed)]
    rep["F1"] = {**f1, "frozen_sha256": want["sha256"], "frozen_best_iteration": want["best_iteration"],
                 "ok": f1["sha256"] == want["sha256"]}
    rep["Y"] = _fit_f(h, feats, seed, c.year, c.out / f"f_{seed}.txt")
    back = lgb.Booster(model_file=str(c.out / f"f_{seed}.txt"))
    yr = h[h.race_date.dt.year == c.year - 1]
    a = back.predict(yr[feats].head(2000), raw_score=True, num_iteration=rep["Y"]["best_iteration"])
    rep["Y"]["reload_ok"] = bool(np.isfinite(a).all())
    if twice:
        t = _fit_f(h, feats, seed, c.year, c.out / "checks" / f"f2_{seed}.txt")
        rep["F2"] = {"ok": t["sha256"] == rep["Y"]["sha256"], "sha256": t["sha256"]}
    rep["feats"] = feats
    rep["ok"] = bool(rep["F1"]["ok"] and rep["Y"]["reload_ok"] and rep.get("F2", {"ok": True})["ok"])
    dump(c.report(f"f_{seed}"), rep, c)
    return rep


# ---------- a・b・r̂ ----------
def _coef(d: pd.DataFrame, year: int, mdir: Path) -> dict:
    """freeze.fit_coef(r6.oos_year)と同じ計算で、モデルを残す。"""
    tr = d[d.year < year]
    starts = np.flatnonzero(np.r_[True, tr.race_id.to_numpy()[1:] != tr.race_id.to_numpy()[:-1]])
    th = r6._clogit(np.c_[tr.log_q.to_numpy(), tr.f.to_numpy()], tr.y.to_numpy(), starts)
    th0 = r6._clogit(tr.log_q.to_numpy()[:, None], tr.y.to_numpy(), starts)
    p_tr = r6._softmax(np.c_[tr.log_q, tr.f] @ th, tr.race_id)
    p0_tr = r6._softmax(tr.log_q.to_numpy() * th0[0], tr.race_id)
    w = tr.win.to_numpy()
    target = (tr.odds.to_numpy() / tr.O.to_numpy())[w]
    m = lgb.train(r6.RHAT, lgb.Dataset(r6._rhat_x(tr, p_tr, False)[w], target), r6.RHAT_ROUNDS)
    m0 = lgb.train(r6.RHAT, lgb.Dataset(r6._rhat_x(tr, p0_tr, True)[w], target), r6.RHAT_ROUNDS)
    mdir.mkdir(parents=True, exist_ok=True)
    m.save_model(str(mdir / "rhat.txt"))
    m0.save_model(str(mdir / "rhat0.txt"))
    return {"year": year, "a": float(th[0]), "b": float(th[1]), "a0": float(th0[0]),
            "a_repr": repr(float(th[0])), "b_repr": repr(float(th[1])), "a0_repr": repr(float(th0[0])),
            "train_rows": int(len(tr)), "train_years": [int(tr.year.min()), int(tr.year.max())],
            "rhat_params": r6.RHAT, "rhat_rounds": r6.RHAT_ROUNDS, "rhat_clip": [0.2, 5],
            "rhat_inputs": ["log_O", "rank_min", "field_n", "lead", "f", "p"], "rhat0_inputs": ["log_O", "rank_min", "field_n", "lead"],
            "rhat_sha256": sha(mdir / "rhat.txt"), "rhat0_sha256": sha(mdir / "rhat0.txt")}


def fit_coef(c: Ctx) -> dict:
    d = ext_frames(c)
    frozen = json.loads((c.prev_models / "coef.json").read_text())
    c1 = _coef(d, c.year - 1, c.out / "checks" / "c1")
    rep = {"year": c.year, "C1": {k: c1[k] == frozen[k] for k in ("a_repr", "b_repr", "a0_repr", "rhat_sha256", "rhat0_sha256", "train_rows")}}
    rep["C1"]["ok"] = all(rep["C1"].values())
    coef = _coef(d, c.year, c.out)
    (c.out / "coef.json").write_text(json.dumps(coef, ensure_ascii=False, indent=1) + "\n")
    rep["coef"] = {k: coef[k] for k in ("a_repr", "b_repr", "a0_repr", "train_rows", "train_years", "rhat_sha256", "rhat0_sha256")}
    rep["ok"] = rep["C1"]["ok"]
    dump(c.report("coef"), rep, c)
    return rep


# ---------- 規則 ----------
def _stats(oo: pd.DataFrame) -> tuple[dict, list[dict]]:
    pr = r6.prep({TP: oo})[TP]
    return pr, r6._cand_stats(pr, oo.pay.to_numpy())


def rule(c: Ctx) -> dict:
    """入力 = 研究の oos_prev の前の年より前の全行 + 延長版の前の年の通年の学外の行。r6.prep → _cand_stats → select。"""
    prev = c.year - 1
    res = pd.read_parquet(RESEARCH_OOS)
    o_prev = pd.read_parquet(c.ext / f"oos_{TP}_{prev}.parquet")
    cols = list(res.columns)
    require(set(cols) <= set(o_prev.columns), "OOS_COLUMNS")
    oo = pd.concat([res[res.year < prev], o_prev[cols]], ignore_index=True).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    require(not oo.duplicated(["race_id", "horse_number"]).any(), "OOS_DUP")
    pr, st = _stats(oo)
    # R1: 前の年より前の日の候補ごとの統計量が、研究の入力だけから作ったものと同じ
    r_old = res[res.year < prev].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    pr0, st0 = _stats(r_old)
    days_old = pr["day_year"] < prev
    require(np.array_equal(pr["days"][days_old], pr0["days"]), "R1_DAYS")
    r1 = all(np.array_equal(a[k][days_old], b[k]) for a, b in zip(st, st0) for k in ("n", "p", "h"))
    r1 &= all(np.array_equal(a["races_y"][:prev], b["races_y"][:prev]) for a, b in zip(st, st0))
    # R2: select(…, 前の年) が第 6 回の chosen_by_year と同じ
    i_prev = r6.select(pr, st, prev)
    cand_prev = None if i_prev is None else dict(zip(("thr", "cap", "payout_adjust", "per_race"), r6.CANDS[i_prev]))
    want = json.loads(RESULT.read_text())["time_points"][TP]["chosen_by_year"].get(str(prev))
    idx = r6.select(pr, st, c.year)
    cand = None if idx is None else dict(zip(("thr", "cap", "payout_adjust", "per_race"), r6.CANDS[idx]))
    # R3: 前の年の通年の候補ごとの日の統計量と、選ぶ入力の sha
    py = pr["day_year"] == prev
    stats = [{"cand": dict(zip(("thr", "cap", "payout_adjust", "per_race"), r6.CANDS[i])), "bets": float(s["n"][py].sum()),
              "payout": float(s["p"][py].sum()), "hits": float(s["h"][py].sum())} for i, s in enumerate(st)]
    oo.to_parquet(c.out / "rule_input.parquet", index=False)
    # R3 の保存物: 前の年の通年の行ごとの候補別マスク(36 列)と、候補 × 日の購入数・払戻・的中数。合計が stats と一致すること
    rows = np.flatnonzero(pr["year"] == prev)
    masks = pd.DataFrame({"race_id": oo.race_id.to_numpy()[rows], "horse_number": oo.horse_number.to_numpy()[rows],
                          **{f"c{i:02d}": pr["masks"][i][rows] for i in range(len(r6.CANDS))}})
    masks.to_parquet(c.out / "rule_masks_prev.parquet", index=False)
    dix = np.flatnonzero(py)
    daily = pd.DataFrame([{"cand": i, "day": str(pd.Timestamp(pr["days"][j]).date()), "bets": float(s["n"][j]),
                           "payout": float(s["p"][j]), "hits": float(s["h"][j])} for i, s in enumerate(st) for j in dix])
    daily.to_parquet(c.out / "rule_daily_prev.parquet", index=False)
    tot = daily.groupby("cand")[["bets", "payout", "hits"]].sum()
    r3 = bool(len(masks) and all(float(tot.loc[i, "bets"]) == x["bets"] == float(masks[f"c{i:02d}"].sum())
                                 and float(tot.loc[i, "payout"]) == x["payout"] and float(tot.loc[i, "hits"]) == x["hits"]
                                 for i, x in enumerate(stats)))
    rep_r3 = {"ok": r3, "mask_rows": len(masks), "daily_rows": len(daily), "days": len(dix),
              "masks_sha256": sha(c.out / "rule_masks_prev.parquet"), "daily_sha256": sha(c.out / "rule_daily_prev.parquet")}
    rep = {"year": c.year, "R1": {"ok": bool(r1)}, "R2": {"ok": cand_prev == want, "got": cand_prev, "want": want}, "R3": rep_r3,
           "rule_index": idx, "rule": cand, "rule_input_sha256": sha(c.out / "rule_input.parquet"),
           "rule_input_frame_sha256": sha_frame(oo), "rows": len(oo), "years": [int(oo.year.min()), int(oo.year.max())],
           "stats": stats}
    rep["ok"] = bool(rep["R1"]["ok"] and rep["R2"]["ok"] and rep["R3"]["ok"])
    coef = json.loads((c.out / "coef.json").read_text())
    coef.update(rule_index=idx, rule=cand)
    (c.out / "coef.json").write_text(json.dumps(coef, ensure_ascii=False, indent=1) + "\n")
    dump(c.report("rule"), rep, c)
    return rep


# ---------- manifest・golden ----------
CODE = ["scripts/roi_loop/timed_v1/rollover.py", "scripts/roi_loop/timed/r6.py", "scripts/roi_loop/timed/fit.py",
        "scripts/roi_loop/past_r3.py", "scripts/roi_loop/old_period.py", "scripts/roi_loop/new_info_study.py",
        "scripts/roi_loop/past_cycle.py", "scripts/roi_loop/limited/years.py"]


def golden_rows(c: Ctx, coef: dict, models: dict, feats: list[str]) -> list[dict]:
    """前の年の最後の開催日の先頭 3 レース(延長版 frames の行)で、この年の部品の値を固定する。"""
    d = ext_frames(c)
    last = d.race_date.max()
    g = d[d.race_date == last]
    races = sorted(g.race_id.unique())[:3]
    g = g[g.race_id.isin(races)].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    h, _ = load(c.table, c.year - 1)
    x = g[["race_id", "horse_number"]].merge(h[["race_id", "horse_number", "horse_id"] + feats], on=["race_id", "horse_number"],
                                              how="left", validate="one_to_one")
    require(x.horse_id.notna().all(), "GOLDEN_ROWS_MISSING")
    fs = {s: bst.predict(x[feats], raw_score=True, num_iteration=it) for s, (bst, it) in sorted(models.items())}
    g["f"] = np.mean(np.c_[tuple(fs.values())], axis=1)
    g["p"] = r6._softmax(np.c_[g.log_q, g.f] @ np.array([coef["a"], coef["b"]]), g.race_id)
    rhat = lgb.Booster(model_file=str(c.out / "rhat.txt"))
    g["r"] = np.clip(rhat.predict(r6._rhat_x(g, g.p.to_numpy(), False)), 0.2, 5)
    adj = bool(coef["rule"]["payout_adjust"]) if coef["rule"] else True
    out = []
    for i, row in enumerate(g.itertuples()):
        ev = row.p * row.O * (row.r if adj else 1.0)
        out.append({"race_id": row.race_id, "horse_number": int(row.horse_number), "horse_id": x.horse_id.iloc[i],
                    "f_seeds": [repr(float(fs[s][i])) for s in sorted(fs)], "f": repr(float(row.f)), "O": float(row.O),
                    "p": repr(float(row.p)), "r": repr(float(row.r)), "ev": repr(float(ev))})
    x.to_parquet(c.out / "golden_x.parquet", index=False)
    return out


def manifest(c: Ctx) -> dict:
    chk = {n: json.loads(c.report(n).read_text()) for n in ["check", "ext", "coef", "rule", *[f"f_{s}" for s in SEEDS]]}
    bad = [n for n, v in chk.items() if not v.get("ok")]
    require(not bad, f"CHECKS_NOT_OK:{bad}")
    # F2(同じ seed を 2 回学習してバイト一致)は --twice のときだけ走る: 全 seed で走って合格していること
    no_f2 = [s for s in SEEDS if not chk[f"f_{s}"].get("F2", {}).get("ok")]
    require(not no_f2, f"F2_NOT_RUN_OR_FAILED:{no_f2}")
    require(bool(chk["rule"].get("R3", {}).get("ok")), "R3_NOT_OK")
    # どの検査も今の表で作ったもの・各 seed のモデルのファイルは報告の sha のもの(前の回の成果物を混ぜない)
    tid = c.table_id()
    stale = [n for n, v in chk.items() if v.get("table_id") != tid]
    require(not stale, f"CHECKS_FROM_ANOTHER_TABLE:{stale}")
    swapped = [s for s in SEEDS if sha(c.out / f"f_{s}.txt") != chk[f"f_{s}"]["Y"]["sha256"]]
    require(not swapped, f"MODEL_FILE_CHANGED_SINCE_CHECK:{swapped}")
    coef = json.loads((c.out / "coef.json").read_text())
    models, man_models = {}, {}
    for s in SEEDS:
        p, it = c.out / f"f_{s}.txt", chk[f"f_{s}"]["Y"]["best_iteration"]
        require(sha(p) == chk[f"f_{s}"]["Y"]["sha256"], f"F_SHA:{s}")
        models[s] = (lgb.Booster(model_file=str(p)), it)
        man_models[s] = {"path": f"f_{s}.txt", "sha256": sha(p), "best_iteration": it}
    for k in ("rhat", "rhat0"):
        require(sha(c.out / f"{k}.txt") == coef[f"{k}_sha256"], f"{k.upper()}_SHA")
    feats = chk["f_1"]["feats"]
    golden = golden_rows(c, coef, models, feats)
    m = {"name": "timed-v1", "time_point": TP, "predict_year": c.year,
         "source": {"result": "docs/roi-loop-20261211/past-cycle-r6.json", "result_sha256": sha(RESULT),
                    "design": "specs/211-timed-reference-display/rollover-2027.md"},
         "f": {"seeds": list(SEEDS), "feats": feats, "models": man_models,
               "train": f"race_date < {c.year - 1}-01-01", "early_stop": f"{c.year - 1}",
               "table": str(c.table.relative_to(c.root)),
               "table_sha256": {n: sha(c.table / n) for n in TABLE_FILES},
               "codes": {k: chk["check"]["T2"]["new"][k] for k in ("track_type", "sex")}},
         "coef": coef, "rule": coef["rule"],
         "inputs": {"ext_f": chk["ext"]["E1"]["seeds"], "oos_prev_year_sha256": chk["ext"]["oos_prev_year_sha256"],
                    "price_files": chk["ext"]["frames"]["price_files"], "rule_input_sha256": chk["rule"]["rule_input_sha256"],
                    "research_oos_sha256": sha(RESEARCH_OOS)},
         "checks": {n: {"ok": v["ok"], "sha256": sha(c.report(n))} for n, v in chk.items()},
         "code_sha256": {p: sha(ROOT / p) for p in CODE},
         "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
         "tolerance": "bit 一致(np.array_equal)", "golden": golden, "golden_x_sha256": sha(c.out / "golden_x.parquet")}
    (c.out / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"manifest": str(c.out / "manifest.json"), "sha256": sha(c.out / "manifest.json"), "rule": coef["rule"],
                      "golden_rows": len(golden)}, ensure_ascii=False))
    return m


def main(argv: list[str]) -> None:
    cmd, rest = argv[0], argv[1:]
    root = Path(rest[rest.index("--root") + 1]).resolve() if "--root" in rest else ROOT
    nums = [int(x) for x in rest if x.isdigit()]
    if cmd == "f":
        seed, year = nums[0], nums[1]
    else:
        seed, year = None, nums[0]
    require(require_years, "YEARS_NOT_LIMITED")
    require(year >= 2027, "YEAR_FROM_2027")  # 2026 年の束は freeze.py が作った
    c = Ctx(year, root)
    c.out.mkdir(parents=True, exist_ok=True)
    if cmd == "check":
        check(c, "--db" in rest)
    elif cmd == "ext":
        ext(c, "--db" in rest)
    elif cmd == "f":
        fit_f(c, seed, "--twice" in rest)
    elif cmd == "coef":
        fit_coef(c)
    elif cmd == "rule":
        rule(c)
    elif cmd == "manifest":
        manifest(c)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
