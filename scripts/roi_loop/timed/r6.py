"""第 6 回: 時点別の参考の買い(docs/roi-loop-20261211/past-cycle-r6-prereg.json・timed-reference-design.md)。

  training/.venv/bin/python scripts/roi_loop/timed/r6.py prices    # 時点ごとの価格表(勝敗は読まない)
  training/.venv/bin/python scripts/roi_loop/timed/r6.py oos       # 毎年の学外の p_T・r̂ と期待値(勝敗は学習の前の年だけ)
  training/.venv/bin/python scripts/roi_loop/timed/r6.py counts    # 結果を見ない確認(母集団の数・TYB の lead の偏り)
  training/.venv/bin/python scripts/roi_loop/timed/r6.py leak      # リーク検査(評価年の勝敗を入れ替えても購入が同じ)
  training/.venv/bin/python scripts/roi_loop/timed/r6.py null      # 帰無の合成(真の回収率 0.9)で参考の買いの格が通る割合
  training/.venv/bin/python scripts/roi_loop/timed/r6.py score     # 1 回だけ(追補 past-cycle-r6-addendum.json の sha と一致が条件)

counts・leak・null は勝敗を集計して表示しない(null は合成の勝敗だけ)。score は結果のファイルがあれば止まる。
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "scrape" / "src"))
import fit as F  # noqa: E402

ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/roi_loop/timed"
DOC = ROOT / "docs/roi-loop-20261211"
PRE = DOC / "past-cycle-r6-prereg.json"
ADD = DOC / "past-cycle-r6-addendum.json"
RESULT = DOC / "past-cycle-r6.json"
SEEDS = (1, 2, 3, 4, 5)
END = "2026-11-08"
ALPHA = 0.05 / 42
BOOT = 40000
BOOT_SEED = 20261214
TPS = ("prev", "t10", "m30", "m10")
POOL = {"prev": "prev", "t10": "t10", "m30": "tyb", "m10": "tyb"}
EVAL_FROM = {"prev": 2003, "t10": 2012, "m30": 2003, "m10": 2003}
BAND = {"m30": (25, 45, True), "m10": (5, 15, False)}  # (下限, 上限, 上限を含むか)
CANDS = [(thr, cap, adj, unit) for thr in (0.9, 1.0, 1.1) for cap in (None, 20, 10) for adj in (False, True)
         for unit in ("top1", "all")]
INNER_MIN_BETS, INNER_MIN_HITS, INNER_LB, INNER_Z = 300, 30, 0.90, 1.6448536269514722
GATE_LB, GATE_BETS, GATE_HITS = 0.90, 300, 30
RHAT = dict(objective="regression", num_leaves=15, learning_rate=0.05, min_data_in_leaf=200, seed=1,
            deterministic=True, force_col_wise=True, num_threads=4, verbose=-1)
RHAT_ROUNDS = 300
CODE = ["scripts/roi_loop/timed/r6.py", "scripts/roi_loop/timed/fit.py", "scripts/roi_loop/past_r3.py",
        "scripts/roi_loop/old_period.py", "scripts/roi_loop/new_info_study.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


# ---------- 母集団と価格 ----------
F_DIR = {"prev": "nw", "t10": "nw", "tyb": "w"}  # 追補 1: 馬体重は当日発走前の公表なので前日・10 時は馬体重なし


def base(kind: str = "w") -> pd.DataFrame:
    """past_r3.load と同じ母集団(確定オッズ > 0・勝ち馬の払戻あり・5 頭以上)+ 5 seed の f(kind = w: 馬体重あり / nw: なし)。"""
    h = pd.read_parquet(F.TABLE / "horses.parquet",
                        columns=["race_id", "horse_id", "race_date", "horse_number", "odds", "win_payout", "k_kijun_odds", "post_hhmm"])
    h = h[(h.race_date <= "2026-12-31") & (h.odds > 0)]
    n_all = h.groupby("race_id").horse_id.transform("size")
    wins = (h.win_payout > 0).groupby(h.race_id).transform("sum")
    h = h[(wins >= 1) & (n_all >= 5) & (h.race_date <= END)].copy()
    for s in SEEDS:
        f = pd.read_parquet((F.OUT if kind == "w" else F.OUT_NW) / f"f_{s}.parquet").rename(columns={"f": f"f{s}"})
        h = h.merge(f, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    h["f_complete"] = h[[f"f{s}" for s in SEEDS]].notna().all(axis=1)
    h["f"] = h[[f"f{s}" for s in SEEDS]].mean(axis=1)
    h["horse_number"] = h.horse_number.astype(int)
    h["year"] = h.race_date.dt.year
    h["win"] = h.win_payout > 0
    h["pay"] = h.win_payout.where(h.win, 0.0).astype(float)
    h["y"] = h.win / h.win.groupby(h.race_id).transform("sum")
    return h.drop(columns=[f"f{s}" for s in SEEDS]).sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def _tyb_2012() -> pd.DataFrame:
    """2012 年の TYB 年度パック(past_test.tyb と同じ解読・位置)。発走予定時刻は BAC(past_r3.tyb と同じ)。"""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    recs = [json.loads(Path(p).read_text()) for p in glob.glob(str(ROOT / "artifacts/jrdb-archive200/raw/receipts/*.json"))]
    recs = [r for r in recs if r.get("kind") == "TYB" and r.get("variant") == "archive" and r.get("year") == 2012
            and r.get("name", "").endswith(".zip") and r.get("status") == "RAW_CAPTURED"]
    require(len(recs) == 1, f"TYB_2012_PACK:{len(recs)}")
    raw = Path(recs[0]["raw_path"]).read_bytes()
    require(sha_bytes(raw) == recs[0]["raw_sha256"], "TYB_2012_SHA")
    z, rows = zipfile.ZipFile(io.BytesIO(raw)), []
    for n in sorted(z.namelist()):
        if not n.upper().startswith("TYB") or "_T" in n.upper():
            continue
        got, rejected, _ = split_records(z.read(n), 126)
        require(not rejected, f"TYB_2012_REJECTED:{n}")
        for _l, _r, d in got:
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=2012)
            if rid is None:
                continue
            odds, tk = d[72:78].strip(), d[84:88].strip()
            rows.append((rid, int(d[8:10]), float(odds) if odds else np.nan, d[47:48] == b"1",
                         (int(tk) // 100) * 60 + int(tk) % 100 if tk.isdigit() else np.nan))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "taken_min"])
    require(not t.duplicated(["race_id", "horse_number"]).any(), "TYB_2012_DUP")
    post = bac_post(2012)
    t = t.merge(post[["race_id", "post_min"]], on="race_id", how="left")
    t["lead"] = t.post_min - t.taken_min
    return t[["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "lead"]]


def bac_post(year: int) -> pd.DataFrame:
    """発走予定時刻(BAC・事前公表)。past_r3.tyb と同じ読み方(後の版を優先)。"""
    import datetime as dt
    import old_period as O
    O.P.WINDOW = (O.START, dt.date(year, 12, 31))
    bac = [O.DY.read_bac(path, day)[["race_id", "post_min"]] for day, path in O.P.raw_days("BAC", dt.date(year, 1, 1), dt.date(year, 12, 31))]
    return pd.concat(bac).drop_duplicates("race_id", keep="last")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def prices() -> None:
    old = pd.read_parquet(ROOT / "artifacts/roi_loop/old_period/r3/tyb.parquet")
    old = old[old.race_id.str[:4].astype(int) <= 2011][["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "lead"]]
    mid = pd.read_parquet(ROOT / "artifacts/roi_loop/past/tyb.parquet")[["race_id", "horse_number", "odds_tyb", "tyb_cancelled", "lead"]]
    pn = pd.read_parquet(ROOT / "artifacts/roi_loop/panel/timed_odds.parquet",
                         columns=["race_id", "horse_number", "odds_t10", "x_t10_min", "odds_tyb", "x_tyb_min"])
    new = pn[pn.race_id.str[:4].astype(int) >= 2023].rename(columns={"x_tyb_min": "lead"})[["race_id", "horse_number", "odds_tyb", "lead"]]
    new["tyb_cancelled"] = False
    tyb = pd.concat([old, _tyb_2012(), mid, new], ignore_index=True)
    tyb["horse_number"] = tyb.horse_number.astype(int)
    require(not tyb.duplicated(["race_id", "horse_number"]).any(), "TYB_KEYS_DUP")
    t10 = pn[["race_id", "horse_number", "odds_t10", "x_t10_min"]].copy()
    t10["horse_number"] = t10.horse_number.astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    tyb.to_parquet(OUT / "prices_tyb.parquet", index=False)
    t10.to_parquet(OUT / "prices_t10.parquet", index=False)
    print(json.dumps({"tyb_rows": len(tyb), "tyb_years": sorted(tyb.race_id.str[:4].unique().tolist()), "t10_rows": len(t10)}))


def frames(names: tuple[str, ...] = ("prev", "t10", "tyb")) -> dict[str, pd.DataFrame]:
    """時点の価格ごとの母集団(レース単位で全馬の価格がそろう・f がそろう)。"""
    hs = {k: base(k) for k in {F_DIR[n] for n in names}}
    tyb = pd.read_parquet(OUT / "prices_tyb.parquet")
    t10 = pd.read_parquet(OUT / "prices_t10.parquet")
    out = {}
    for name in names:
        d = hs[F_DIR[name]].copy()
        if name == "prev":
            d["O"], d["lead"] = d.k_kijun_odds.astype(float), 0.0
            ok = d.O > 0
        elif name == "t10":
            d = d.merge(t10, on=["race_id", "horse_number"], how="left", validate="one_to_one")
            d["O"], d["lead"] = d.odds_t10, d.x_t10_min
            ok = (d.O > 0) & (d.lead >= 30)
        else:
            d = d.merge(tyb, on=["race_id", "horse_number"], how="left", validate="one_to_one")
            d["O"] = d.odds_tyb.where(~d.tyb_cancelled.fillna(True).astype(bool))
            ok = (d.O > 0) & d.lead.between(3, 45)
        ok = (ok & d.f_complete).groupby(d.race_id).transform("all")
        d = d[ok].copy()
        if name == "tyb":  # レースの中で lead が 1 つ(1 回の取得)
            require((d.groupby("race_id").lead.nunique() == 1).all(), "TYB_LEAD_NOT_UNIQUE")
        inv = 1 / d.O
        d["log_q"] = np.log(inv / inv.groupby(d.race_id).transform("sum"))
        d["rank"] = d.groupby("race_id").O.rank(method="min")
        d["field_n"] = d.groupby("race_id").O.transform("size")
        out[name] = d[["race_id", "race_date", "year", "horse_number", "O", "lead", "log_q", "rank", "field_n", "f",
                       "odds", "win", "pay", "y"]].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    return out


# ---------- 学外の p_T と r̂ ----------
def _clogit(X: np.ndarray, y: np.ndarray, starts: np.ndarray, iters: int = 50) -> np.ndarray:
    """レースごとの softmax(X θ) の最尤(ニュートン法)。starts はレースの先頭行。"""
    th = np.zeros(X.shape[1])
    th[0] = 1.0
    for _ in range(iters):
        u = X @ th
        u = u - np.maximum.reduceat(u, starts).repeat(np.diff(np.r_[starts, len(u)]))
        e = np.exp(u)
        p = e / np.add.reduceat(e, starts).repeat(np.diff(np.r_[starts, len(u)]))
        g = X.T @ (y - p)
        xp = np.add.reduceat(X * p[:, None], starts)
        H = (X * p[:, None]).T @ X - xp.T @ (xp * 1.0)
        step = np.linalg.solve(H, g)
        th = th + step
        if np.abs(step).max() < 1e-10:
            break
    return th


def _softmax(u: np.ndarray, rid: pd.Series) -> np.ndarray:
    s = pd.Series(u).groupby(rid.to_numpy())
    e = np.exp(u - s.transform("max").to_numpy())
    return e / pd.Series(e).groupby(rid.to_numpy()).transform("sum").to_numpy()


def _rhat_x(d: pd.DataFrame, p: np.ndarray, market_only: bool) -> np.ndarray:
    cols = [np.log(d.O.to_numpy()), d["rank"].to_numpy(), d.field_n.to_numpy(), d.lead.to_numpy()]
    if not market_only:
        cols += [d.f.to_numpy(), p]
    return np.c_[tuple(cols)]


def oos_year(d: pd.DataFrame, y: int) -> pd.DataFrame | None:
    """年 y の行に、y より前の年だけで作った p・r̂(本体と補正なし)を付ける。前の年が無ければ None。"""
    tr, te = d[d.year < y], d[d.year == y]
    if tr.empty or te.empty:
        return None
    starts = np.flatnonzero(np.r_[True, tr.race_id.to_numpy()[1:] != tr.race_id.to_numpy()[:-1]])
    th = _clogit(np.c_[tr.log_q.to_numpy(), tr.f.to_numpy()], tr.y.to_numpy(), starts)
    th0 = _clogit(tr.log_q.to_numpy()[:, None], tr.y.to_numpy(), starts)
    p_tr = _softmax(np.c_[tr.log_q, tr.f] @ th, tr.race_id)
    p0_tr = _softmax(tr.log_q.to_numpy() * th0[0], tr.race_id)
    w = tr.win.to_numpy()
    target = (tr.odds.to_numpy() / tr.O.to_numpy())[w]
    m = lgb.train(RHAT, lgb.Dataset(_rhat_x(tr, p_tr, False)[w], target), RHAT_ROUNDS)
    m0 = lgb.train(RHAT, lgb.Dataset(_rhat_x(tr, p0_tr, True)[w], target), RHAT_ROUNDS)
    te = te.copy()
    te["p"] = _softmax(np.c_[te.log_q, te.f] @ th, te.race_id)
    te["p0"] = _softmax(te.log_q.to_numpy() * th0[0], te.race_id)
    te["r"] = np.clip(m.predict(_rhat_x(te, te.p.to_numpy(), False)), 0.2, 5)
    te["r0"] = np.clip(m0.predict(_rhat_x(te, te.p0.to_numpy(), True)), 0.2, 5)
    te["a"], te["b"], te["a0"] = th[0], th[1], th0[0]
    return te


def oos(names: tuple[str, ...] = ("prev", "t10", "tyb")) -> None:
    fr = frames(names)
    for name, d in fr.items():
        parts = [x for y in sorted(d.year.unique()) if (x := oos_year(d, int(y))) is not None]
        o = pd.concat(parts, ignore_index=True)
        o.to_parquet(OUT / f"oos_{name}.parquet", index=False)
        print(json.dumps({"pool": name, "rows": len(o), "years": [int(o.year.min()), int(o.year.max())]}), flush=True)


# ---------- 購入 ----------
def bet_mask(o: pd.DataFrame, cand: tuple, market_only: bool = False) -> np.ndarray:
    thr, cap, adj, unit = cand
    p = o.p0.to_numpy() if market_only else o.p.to_numpy()
    ev = p * o.O.to_numpy() * ((o.r0 if market_only else o.r).to_numpy() if adj else 1.0)
    m = ev > thr
    if cap is not None:
        m &= o.O.to_numpy() <= cap
    if unit == "top1":
        e = pd.Series(np.where(m, ev, -np.inf))
        best = e.groupby(o.race_id.to_numpy()).transform("max").to_numpy()
        first = pd.Series(m & (ev == best)).groupby(o.race_id.to_numpy()).cumsum().to_numpy() == 1
        m = m & (ev == best) & first
    return m


def in_band(o: pd.DataFrame, tp: str) -> np.ndarray:
    if tp not in BAND:
        return np.ones(len(o), bool)
    lo, hi, inc = BAND[tp]
    ld = o.lead.to_numpy()
    return (ld >= lo) & ((ld <= hi) if inc else (ld < hi))


def prep(oo: dict[str, pd.DataFrame]) -> dict:
    """勝敗に依存しない部分(購入の真偽・日と年とレースの番号)を先に作る。"""
    pr = {}
    for n, o in oo.items():
        days, dc = np.unique(o.race_date.to_numpy(), return_inverse=True)
        races, rc = np.unique(o.race_id.to_numpy(), return_inverse=True)
        race_year = np.zeros(len(races), int)
        race_year[rc] = o.year.to_numpy()
        pr[n] = {"masks": [bet_mask(o, c) for c in CANDS], "masks0": [bet_mask(o, c, True) for c in CANDS],
                 "dc": dc, "day_year": pd.DatetimeIndex(days).year.to_numpy(), "days": days, "rc": rc,
                 "race_year": race_year, "fav": o.groupby("race_id").O.rank(method="first").to_numpy(),
                 "year": o.year.to_numpy(), "O": o.O.to_numpy()}
    return pr


def _cand_stats(P: dict, pay: np.ndarray) -> list[dict]:
    D, R = len(P["days"]), len(P["race_year"])
    out = []
    for m in P["masks"]:
        dc = P["dc"][m]
        races = np.zeros(R, bool)
        races[P["rc"][m]] = True
        out.append({"n": np.bincount(dc, minlength=D).astype(float), "p": np.bincount(dc, weights=pay[m], minlength=D),
                    "h": np.bincount(dc, weights=(pay[m] > 0).astype(float), minlength=D),
                    "races_y": np.bincount(P["race_year"][races], minlength=2030)})
    return out


def select(P: dict, st: list[dict], Y: int) -> int | None:
    """年 Y の候補を、前の年の学外の購入だけで選ぶ(prereg の selection)。"""
    prior = P["day_year"] < Y
    rows = []
    for i, c in enumerate(st):
        n, hits = c["n"][prior].sum(), c["h"][prior].sum()
        if n < INNER_MIN_BETS or hits < INNER_MIN_HITS:
            continue
        sd, pd_ = c["n"][prior] * 100.0, c["p"][prior]
        keep = sd > 0
        lb = _lower_cluster(sd[keep], pd_[keep])
        if lb < INNER_LB:
            continue
        rows.append((i, int(c["races_y"][:Y].sum()), hits / n, lb))
    if not rows:
        return None
    mx = max(r[1] for r in rows)
    near = [r for r in rows if r[1] >= 0.95 * mx]
    near.sort(key=lambda r: (-r[2], -r[3], r[0]))
    return near[0][0]


def _lower_cluster(stake_d: np.ndarray, pay_d: np.ndarray) -> float:
    n = len(stake_d)
    if n < 2 or stake_d.sum() == 0:
        return -np.inf
    roi = pay_d.sum() / stake_d.sum()
    z = pay_d - roi * stake_d
    se = np.sqrt(n / (n - 1) * (z ** 2).sum()) / stake_d.sum()
    return roi - INNER_Z * se


def procedure(oo: dict[str, pd.DataFrame], pr: dict, pays: dict[str, np.ndarray] | None = None) -> dict:
    """4 時点の手順の購入と対照の購入(行の真偽)。pays を渡すと(合成の勝敗)それで選ぶ。"""
    out, stats = {}, {}
    for n in oo:
        stats[n] = _cand_stats(pr[n], oo[n].pay.to_numpy() if pays is None else pays[n])
    for tp in TPS:
        n = POOL[tp]
        o, P = oo[n], pr[n]
        band = in_band(o, tp)
        yr = P["year"]
        proc, c1, c2, c3 = (np.zeros(len(o), bool) for _ in range(4))
        chosen = {}
        for Y in range(EVAL_FROM[tp], 2027):
            cur = (yr == Y) & band
            if not cur.any():
                continue
            k = select(P, stats[n], Y)
            chosen[Y] = k
            if k is None:
                continue
            cap = CANDS[k][1]
            b = P["masks"][k] & cur
            proc |= b
            c1 |= cur & ((P["O"] <= cap) if cap is not None else True)
            c3 |= P["masks0"][k] & cur
            n_r = np.bincount(P["rc"][b], minlength=len(P["race_year"]))[P["rc"]]
            c2 |= cur & (n_r > 0) & (P["fav"] <= n_r)
        out[tp] = {"proc": proc, "C1": c1, "C2": c2, "C3": c3, "chosen": chosen}
    return out


# ---------- 判定 ----------
def _daily(o: pd.DataFrame, m: np.ndarray, pay: np.ndarray, days: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    g = pd.DataFrame({"day": o.race_date.to_numpy()[m], "p": pay[m]}).groupby("day").p.agg(["size", "sum"])
    g = g.reindex(days, fill_value=0)
    return g["size"].to_numpy() * 100.0, g["sum"].to_numpy().astype(float)


def gates(oo: dict, res: dict, pays: dict | None = None, boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    days = pd.Index(sorted(set().union(*[set(oo[POOL[tp]].race_date[res[tp][k]]) for tp in TPS for k in ("proc", "C1", "C2", "C3")])))
    if len(days) == 0:
        return {tp: {"bets": 0, "reference_buy": False, "adopt": False} for tp in TPS}
    ser = {}
    for tp in TPS:
        o = oo[POOL[tp]]
        pay = o.pay.to_numpy() if pays is None else pays[POOL[tp]]
        for k in ("proc", "C1", "C2", "C3"):
            ser[(tp, k)] = _daily(o, res[tp][k], pay, days)
    live = [tp for tp in TPS if ser[(tp, "proc")][0].sum() > 0]
    rng = np.random.default_rng(seed)
    n = len(days)
    keys_r = [(tp, "proc") for tp in live]
    keys_d = [(tp, c) for tp in live for c in ("C1", "C2", "C3") if ser[(tp, c)][0].sum() > 0]
    S = np.c_[tuple(ser[k][0] for k in keys_r + keys_d)] if live else np.zeros((n, 0))
    P = np.c_[tuple(ser[k][1] for k in keys_r + keys_d)] if live else np.zeros((n, 0))
    Sp = np.c_[tuple(ser[(k[0], "proc")][0] for k in keys_d)] if keys_d else np.zeros((n, 0))
    Pp = np.c_[tuple(ser[(k[0], "proc")][1] for k in keys_d)] if keys_d else np.zeros((n, 0))
    nr, nd = len(keys_r), len(keys_d)
    est = np.r_[P[:, :nr].sum(0) / S[:, :nr].sum(0), Pp.sum(0) / Sp.sum(0) - P[:, nr:].sum(0) / S[:, nr:].sum(0)]
    bt = np.empty((boot, nr + nd))
    for b0 in range(0, boot, 2000):
        b1 = min(boot, b0 + 2000)
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b1 - b0)]).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (W @ P[:, :nr]) / (W @ S[:, :nr])
            dd = (W @ Pp) / (W @ Sp) - (W @ P[:, nr:]) / (W @ S[:, nr:])
        bt[b0:b1] = np.c_[r, dd]
    # 再標本で購入額が 0 になる系列は計算できない(追補 1: その系列は不合格。手順なら格なし、対照なら勝てない扱い)
    bad = ~np.isfinite(bt).all(0)
    bt[:, bad] = 0.0
    se = bt.std(0, ddof=1)
    se[bad] = np.nan
    # ばらつき 0(対照と手順の購入が同じなど)は t = 0・下限 = 推定値(差 0 なら対照に勝たない)
    t = np.where(se > 0, (bt - est) / np.where(se > 0, se, 1.0), 0.0)
    t[:, bad] = -np.inf
    crit_r = float(np.quantile(t[:, :nr].max(1), 1 - ALPHA)) if nr else np.nan
    crit_d = float(np.quantile(t[:, nr:].max(1), 1 - ALPHA)) if nd else np.nan
    out = {}
    for tp in TPS:
        o = oo[POOL[tp]]
        pay = o.pay.to_numpy() if pays is None else pays[POOL[tp]]
        m = res[tp]["proc"]
        bets, hits = int(m.sum()), int((pay[m] > 0).sum())
        r = {"bets": bets, "hits": hits, "races": int(pd.unique(o.race_id.to_numpy()[m]).size)}
        if tp in live:
            j = keys_r.index((tp, "proc"))
            lo = float(est[j] - crit_r * se[j]) if not bad[j] else -np.inf
            r.update(roi=float(est[j]), se=float(se[j]), lower=lo, crit=crit_r, computable=bool(not bad[j]))
            dl = {}
            for c in ("C1", "C2", "C3"):
                if (tp, c) in keys_d:
                    jj = nr + keys_d.index((tp, c))
                    dl[c] = {"diff": float(est[jj]), "lower": float(est[jj] - crit_d * se[jj]) if not bad[jj] else -np.inf}
                else:
                    dl[c] = {"diff": None, "lower": None, "no_bets": True}  # 対照が 1 点も買わない(追補 1 の規則: 満たす扱い)
            r["controls"] = dl
            ctrl_ok = all(dl[c].get("no_bets") or dl[c]["lower"] > 0 for c in dl)
            r["reference_buy"] = bool(r["lower"] >= GATE_LB and bets >= GATE_BETS and hits >= GATE_HITS and ctrl_ok)
            r["adopt_main"] = bool(r["lower"] > 1.0 and r["reference_buy"])
        else:
            r.update(reference_buy=False, adopt_main=False)
        out[tp] = r
    return out


# ---------- 結果を見ない確認 ----------
def counts() -> None:
    fr = frames()
    rep = {}
    for tp in TPS:
        o = fr[POOL[tp]]
        b = in_band(o, tp) & (o.year >= EVAL_FROM[tp]).to_numpy()
        r = o[b].drop_duplicates("race_id")
        rep[tp] = {"races_by_year": r.groupby("year").size().astype(int).to_dict(),
                   "lead_quantiles": r.lead.quantile([0, .1, .5, .9, 1]).round(1).to_dict() if tp != "prev" else None}
    t = fr["tyb"].drop_duplicates("race_id").copy()
    t["band"] = np.select([in_band(t, "m10"), in_band(t, "m30")], ["m10", "m30"], "other")
    t["venue"], t["rno"] = t.race_id.str[4:6], t.race_id.str[10:12]
    rep["tyb_band_share"] = {c: pd.crosstab(t[c], t.band, normalize="index").round(3).to_dict(orient="index")
                             for c in ("venue", "rno", "field_n")}
    rep["tyb_band_by_year"] = pd.crosstab(t.year, t.band).to_dict(orient="index")
    # TYB の有無(母集団の全レースのうち、各帯の TYB がそろうレースの割合)
    allr = base("w").drop_duplicates("race_id")[["race_id", "year"]].copy()
    allr = allr.merge(t[["race_id", "band"]], on="race_id", how="left").fillna({"band": "none"})
    allr["venue"], allr["rno"] = allr.race_id.str[4:6], allr.race_id.str[10:12]
    rep["tyb_presence"] = {c: pd.crosstab(allr[c], allr.band, normalize="index").round(3).to_dict(orient="index")
                           for c in ("year", "venue", "rno")}
    # 2013〜2022 年の lead は DB の発走時刻から作られている: BAC の発走予定時刻と一致するか
    mid = pd.read_parquet(ROOT / "artifacts/roi_loop/past/tyb.parquet").drop_duplicates("race_id")[["race_id", "post_min"]]
    bac = pd.concat([bac_post(y) for y in range(2013, 2023)])
    m = mid.merge(bac, on="race_id", how="left", suffixes=("_db", "_bac"))
    rep["lead_2013_2022_bac_agree"] = {"races": len(m), "agree": float((m.post_min_db == m.post_min_bac).mean())}
    (OUT / "counts.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({tp: sum(rep[tp]["races_by_year"].values()) for tp in TPS}))


def load_oos() -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(OUT / f"oos_{n}.parquet").sort_values(["race_id", "horse_number"]).reset_index(drop=True)
            for n in ("prev", "t10", "tyb")}


def leak() -> None:
    """評価する年の勝敗・確定オッズ・払戻を入れ替えて、その年の p・r̂・購入が変わらないことを確かめる。"""
    fr = frames()
    oo = load_oos()
    pr = prep(oo)
    base_res = procedure(oo, pr)
    rep = {}
    rng = np.random.default_rng(1)
    for tp, years in {"prev": (2005, 2015, 2024), "t10": (2013, 2018, 2025), "m30": (2004, 2014, 2019),
                      "m10": (2008, 2021, 2025)}.items():
        name = POOL[tp]
        for Y in years:
            d = fr[name].copy()
            cur = (d.year == Y).to_numpy()
            perm = rng.permutation(cur.sum())
            for c in ("win", "pay", "y", "odds"):
                d.loc[cur, c] = d.loc[cur, c].to_numpy()[perm]
            x = oos_year(d, Y)
            o = oo[name]
            a = o[o.year == Y].reset_index(drop=True)
            same_model = bool(np.array_equal(a[["p", "p0", "r", "r0"]].to_numpy(), x[["p", "p0", "r", "r0"]].to_numpy()))
            o2 = pd.concat([o[o.year != Y], x[o.columns]], ignore_index=True).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
            require(np.array_equal(o2.race_id.to_numpy(), o.race_id.to_numpy()), "LEAK_ROWS_MISALIGNED")
            oo2 = {**oo, name: o2}
            res2 = procedure(oo2, {**pr, name: prep({name: o2})[name]})
            yr = o.year.to_numpy() == Y
            same_bets = bool(np.array_equal(base_res[tp]["proc"][yr], res2[tp]["proc"][yr])
                             and base_res[tp]["chosen"].get(Y) == res2[tp]["chosen"].get(Y))
            rep[f"{tp}:{Y}"] = {"same_p_rhat": same_model, "same_bets": same_bets}
            print(tp, Y, rep[f"{tp}:{Y}"], flush=True)
    order = {"tyb_lead_min": float(fr["tyb"].lead.min()), "t10_x_min": float(fr["t10"].lead.min())}
    rep["time_order"] = order
    # 特徴が判断時点に公表済みか: 前日・10 時の f は馬体重の列を使っていない(追補 1)
    W = {"weight", "weight_diff", "w_dev5", "w_rate"}
    feats = {k: set(json.loads(((F.OUT if k == "w" else F.OUT_NW) / "f_1.json").read_text())["feats"]) for k in ("w", "nw")}
    rep["features"] = {"nw_has_weight": bool(feats["nw"] & W), "w_has_weight": bool(W <= feats["w"]),
                       "nw_equals_w_minus_weight": feats["nw"] == feats["w"] - W}
    rep["f_label_independent"] = _f_label_check()
    order["features_ok"] = (not rep["features"]["nw_has_weight"]) and rep["features"]["nw_equals_w_minus_weight"]
    ok = (all(v["same_p_rhat"] and v["same_bets"] for k, v in rep.items() if ":" in k) and order["tyb_lead_min"] > 0
          and order["t10_x_min"] >= 30 and order["features_ok"] and rep["f_label_independent"]["same"])
    rep["ok"] = ok
    (OUT / "leak.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({"ok": ok}))


def _f_label_check(Y: int = 2015) -> dict:
    """補正の予測 f が年 Y の勝敗に依存しないこと: past_r3.fit と同じ 1 年分を、Y 年の勝敗を入れ替えて学び直して比べる(seed 1)。"""
    import new_info_study as N
    import old_period as O
    import past_r3 as RR
    O.OUT, RR.LAST = F.TABLE, 2026
    N.PARAMS.update(seed=1, num_threads=4)
    h, feats = RR.load()
    d = h.race_date
    s0, v0, e = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y - 1}-01-01"), pd.Timestamp(f"{Y}-12-31")
    tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s0)).to_numpy(), ((d >= s0) & (d <= e)).to_numpy()
    a = N.fit_win(h, feats, tr, va).predict(h.loc[pr, feats], raw_score=True)
    h2 = h.copy()
    rng = np.random.default_rng(2)
    for c in ("y_win", "win_payout", "odds", "finish_order"):
        if c in h2:
            h2.loc[pr, c] = h2.loc[pr, c].to_numpy()[rng.permutation(pr.sum())]
    b = N.fit_win(h2, feats, tr, va).predict(h2.loc[pr, feats], raw_score=True)
    return {"year": Y, "rows": int(pr.sum()), "same": bool(np.array_equal(a, b))}


def null(reps: int = 200) -> None:
    """全馬の勝敗を Bernoulli(0.9 ÷ 確定オッズ) で作り直し(p・r̂・期待値はそのまま)、手順と判定をやり直す。"""
    oo = load_oos()
    pr = prep(oo)
    rng = np.random.default_rng(20261215)
    keys = pd.MultiIndex.from_frame(pd.concat([o[["race_id", "horse_number"]] for o in oo.values()]).drop_duplicates()
                                    .sort_values(["race_id", "horse_number"]))
    passed = {tp: 0 for tp in TPS}
    any_pass = 0
    for i in range(reps):
        u = pd.Series(rng.random(len(keys)), index=keys)  # 同じ馬(レース・馬番)の勝敗は 4 時点で共通
        pays = {}
        for n, o in oo.items():
            od = o.odds.to_numpy()
            uu = u.reindex(pd.MultiIndex.from_arrays([o.race_id, o.horse_number])).to_numpy()
            pays[n] = np.where(uu < 0.9 / od, od * 100.0, 0.0)
        res = procedure(oo, pr, pays)
        g = gates(oo, res, pays, seed=BOOT_SEED + i)
        for tp in TPS:
            passed[tp] += bool(g[tp]["reference_buy"])
        any_pass += any(g[tp]["reference_buy"] for tp in TPS)
        if (i + 1) % 20 == 0:
            print(i + 1, passed, any_pass, flush=True)
    rep = {"reps": reps, "pass_rate": {tp: passed[tp] / reps for tp in TPS}, "any_pass_rate": any_pass / reps}
    rep["ok"] = all(v <= 0.05 for v in rep["pass_rate"].values())
    (OUT / "null.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep))


# ---------- 採点(1 回だけ) ----------
def _diag(o: pd.DataFrame, m: np.ndarray) -> dict:
    g = pd.DataFrame({"year": o.year.to_numpy()[m], "p": o.pay.to_numpy()[m], "race": o.race_id.to_numpy()[m]})
    if g.empty:
        return {}
    by = g.groupby("year").agg(bets=("p", "size"), pay=("p", "sum"), hits=("p", lambda x: int((x > 0).sum())))
    by["roi"] = by.pay / (by.bets * 100)
    tot_s, tot_p = len(g) * 100.0, g.p.sum()
    top = np.sort(g.p.to_numpy())[::-1]
    loyo = {int(y): float((tot_p - by.pay[y]) / (tot_s - by.bets[y] * 100)) for y in by.index if tot_s > by.bets[y] * 100}
    races_hit = g.groupby("race").p.sum().gt(0)
    n_years = by.index.size
    return {"by_year": {int(k): {"bets": int(v.bets), "hits": int(v.hits), "roi": float(v.roi)} for k, v in by.iterrows()},
            "leave_one_year_out": loyo, "top10_zero": float((tot_p - top[:10].sum()) / tot_s),
            "top1pct_share": float(top[: max(1, len(top) // 100)].sum() / tot_p) if tot_p > 0 else None,
            "bet_hit_rate": float((g.p > 0).mean()), "race_hit_rate": float(races_hit.mean()), "races": int(races_hit.size),
            "loss_per_100yen": float(100 - 100 * tot_p / tot_s), "loss_per_year_yen": float((tot_s - tot_p) / n_years),
            "years_with_bets": n_years}


def score() -> None:
    require(not RESULT.exists(), "ALREADY_SCORED")
    add = json.loads(ADD.read_text())
    require(add["prereg_sha256"] == sha(PRE), "PREREG_CHANGED")
    for c, s in add["code_sha256"].items():
        require(sha(ROOT / c) == s, f"CODE_CHANGED:{c}")
    for c, s in add["data_sha256"].items():
        require(sha(ROOT / c) == s, f"DATA_CHANGED:{c}")
    require(json.loads((OUT / "leak.json").read_text())["ok"], "LEAK_CHECK_NOT_OK")
    require(json.loads((OUT / "null.json").read_text())["ok"], "NULL_CHECK_NOT_OK")
    oo = load_oos()
    res = procedure(oo, prep(oo))
    g = gates(oo, res)
    out = {"round": 6, "alpha": ALPHA, "prereg_sha256": sha(PRE), "addendum_sha256": sha(ADD), "time_points": {}}
    for tp in TPS:
        o = oo[POOL[tp]]
        d = _diag(o, res[tp]["proc"])
        aux = None
        if d:
            # 評価年 = 評価の期間で母集団のレースがある年(買わなかった年も数え、> 1.0 ではない年とする)
            yrs = sorted(int(y) for y in pd.unique(o.year.to_numpy()[in_band(o, tp) & (o.year.to_numpy() >= EVAL_FROM[tp])]))
            by = d["by_year"]
            last = [y for y in yrs[-3:] if y in by]
            aux = {"eval_years": yrs,
                   "majority_years_gt1": sum(by.get(y, {"roi": 0})["roi"] > 1 for y in yrs) > len(yrs) / 2,
                   "last3_gt1": bool(len(last) == 3 and sum(by[y]["roi"] * by[y]["bets"] for y in last) / sum(by[y]["bets"] for y in last) > 1),
                   "top10_zero_gt1": d["top10_zero"] > 1}
        g[tp]["adopt"] = bool(g[tp].get("adopt_main") and aux and all(v for k, v in aux.items() if k != "eval_years"))
        chosen = {int(y): (None if k is None else {"thr": CANDS[k][0], "cap": CANDS[k][1], "payout_adjust": CANDS[k][2],
                                                    "per_race": CANDS[k][3]}) for y, k in res[tp]["chosen"].items()}
        ctrl = {c: _diag(o, res[tp][c]) for c in ("C1", "C2", "C3")}
        out["time_points"][tp] = {"gate": g[tp], "aux": aux, "diagnostics": d, "chosen_by_year": chosen,
                                  "controls_roi": {c: (None if not v else float(1 - v["loss_per_100yen"] / 100)) for c, v in ctrl.items()}}
    out["verdict"] = {tp: ("ADOPT" if g[tp]["adopt"] else "REFERENCE_BUY" if g[tp]["reference_buy"] else "NONE") for tp in TPS}
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n")
    print(json.dumps(out["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    cmd, rest = sys.argv[1], tuple(sys.argv[2:])
    if cmd == "oos" and rest:
        oos(rest)
    else:
        {"prices": prices, "oos": oos, "counts": counts, "leak": leak, "null": null, "score": score}[cmd]()
