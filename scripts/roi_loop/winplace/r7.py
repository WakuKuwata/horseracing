"""第 7 回の採点(docs/roi-loop-20261211/past-cycle-r7-prereg.json)。前日の 1 案を 2019〜2026-11-08 で 1 回だけ採点する。

  training/.venv/bin/python scripts/roi_loop/winplace/r7.py features | fit SEED | extra | merge | predict   # 予測(成績は出さない)
  training/.venv/bin/python scripts/roi_loop/winplace/r7.py pre      # 採点前の確認(結果を見ない)
  training/.venv/bin/python scripts/roi_loop/winplace/r7.py score    # 1 回だけ
  training/.venv/bin/python scripts/roi_loop/winplace/r7.py diagnose # 採点の後の診断(合否に使わない)

開発のコード(dev_r1.py など)は書き換えず、年と置き場所だけをこのプロセスの中で替える。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import dev_r1 as R  # noqa: E402
import entries as E  # noqa: E402
import frames as W  # noqa: E402

ROOT = E.ROOT
PANEL = D.OUT / "panel.parquet"
DEV_F, DEV_R1 = D.OUT / "f_nw", D.OUT / "dev_r1"
OUT = D.OUT / "r7"
ALL = OUT / "all"
DOC = ROOT / "docs/roi-loop-20261211"
PREREG, SEAL, RESULT = DOC / "past-cycle-r7-prereg.json", DOC / "past-cycle-r7-seal.json", DOC / "past-cycle-r7.json"
STARTS = OUT / "score-started"  # 開始の記録(-0・-1 …)。再開には、台帳の追補 1 件ごとに 1 回だけ許す
CODE = [f"scripts/roi_loop/winplace/{n}.py" for n in ("r7", "dev_r1", "dev", "entries", "frames", "panel")] + ["scripts/roi_loop/timed/r6.py"]
DATA = ["artifacts/roi_loop/winplace/panel.parquet", "artifacts/roi_loop/winplace/r7/pred.parquet", "artifacts/roi_loop/winplace/r7/pre.json"]
YEARS = range(2019, 2027)
KEYS = W.KEYS
FIRST, LAST, END = 2019, 2026, pd.Timestamp("2026-11-08")
LAST3 = 2024
ALPHA = 0.05 / 56
PLAN = {"model": "M1", "kind": "win", "thr": 1.2, "cap": 20, "unit": "top1", "stake": 100}
BOOT, BOOT_SEED = 200_000, 20261216
MIN_BETS, MIN_HITS = 300, 30
PRED = ["M00_p_win", "M00_r_win", "M1_p_win", "M1_r_win"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def need(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


def panel() -> pd.DataFrame:
    h = pd.read_parquet(PANEL)
    need(h.race_date.max() <= END and h.year.max() == LAST, "PANEL_RANGE")
    return h


def configure(where: Path, first: int) -> None:
    W.TPS = (R.TP,)
    D.panel, D.LAST, D.OUT, R.OUT1 = panel, LAST, where, where
    E.OUT, E.FIRST, E.LAST = where, first, LAST


# ---------- 予測 ----------
def features() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure(OUT, FIRST)
    E.features()
    a, b = pd.read_parquet(DEV_F.parent / "entries.parquet"), pd.read_parquet(OUT / "entries.parquet")
    b = b[b.race_date.dt.year <= 2018]
    k = ["race_id", "horse_id"]
    pd.testing.assert_frame_equal(a.sort_values(k).reset_index(drop=True), b.sort_values(k).reset_index(drop=True), check_exact=True)
    print("2018 年までの行は開発と同じ")


def merge() -> None:
    """開発の年の f と採点の年の f を 1 つに並べる。"""
    (ALL / "f_nw").mkdir(parents=True, exist_ok=True)
    for s in D.SEEDS:
        a, b = pd.read_parquet(DEV_F / f"f_{s}.parquet"), pd.read_parquet(OUT / f"f_nw/f_{s}.parquet")
        need(a.race_id.str[:4].astype(int).max() == FIRST - 1 and b.race_id.str[:4].astype(int).min() == FIRST, "F_YEARS")
        pd.concat([a, b], ignore_index=True).to_parquet(ALL / f"f_nw/f_{s}.parquet", index=False)
    pd.concat([pd.read_parquet(DEV_R1 / "extra_f.parquet"), pd.read_parquet(OUT / "extra_f.parquet")], ignore_index=True).to_parquet(ALL / "extra_f.parquet", index=False)


def predict() -> None:
    configure(ALL, 2001)
    o = R.base_all(R.frame(), LAST)
    old = pd.read_parquet(DEV_R1 / f"base_{R.TP}.parquet")
    new = o[o.year < FIRST].reset_index(drop=True)
    need(new[KEYS].equals(old[KEYS]) and np.array_equal(new[PRED].to_numpy(), old[PRED].to_numpy()), "DEV_YEARS_DIFFER")
    o[KEYS + ["race_date", "year", "n", "Ow"] + PRED].to_parquet(OUT / "pred.parquet", index=False)
    print(json.dumps({"rows": len(o), "races_by_year": {int(k): int(v) for k, v in o.groupby("year").race_id.nunique().items()}}))


# ---------- 買い目 ----------
def masks(o: pd.DataFrame) -> dict[str, np.ndarray]:
    """案・対照・今の買い方の買い目。o は race_id・馬番の順。結果の列は使わない。"""
    need(o[KEYS].equals(o[KEYS].sort_values(KEYS).reset_index(drop=True)), "ROWS_NOT_SORTED")
    rid, price = pd.factorize(o.race_id)[0], o.Ow.to_numpy()
    ev = {m: (o[f"{m}_p_win"] * o[f"{m}_r_win"] * o.Ow).to_numpy() for m in ("M1", "M00")}
    plan = D.pick(ev["M1"], price, rid, PLAN["thr"], PLAN["cap"], PLAN["unit"])
    raced = np.bincount(rid[plan], minlength=rid.max() + 1)[rid] > 0
    return {"plan": plan,
            "C1": price <= PLAN["cap"],
            "C2": raced & D.pick(-price, price, rid, -np.inf, None, "top1"),
            "C3": D.pick(ev["M00"], price, rid, PLAN["thr"], PLAN["cap"], PLAN["unit"]),
            "current": D.pick(ev["M1"], price, rid, 0.9, 20, "top1", strict=True)}


# ---------- 判定 ----------
def bounds(cost: dict[str, np.ndarray], paid: dict[str, np.ndarray], boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """第 6 回と同じ形の下限。開催日を全系列に共通で再標本化し、se = 再標本の標準偏差・t = (再標本の値 − 推定値) ÷ se・下限 = 推定値 − (t の分位) × se。
    案の回収率(1−α)・対照 3 本との差(最大 t の 1−α)・今の買い方との差(0.95)。再標本で 1 度でも計算できない系列は、下限 = −∞(不合格・勝てない)。"""
    names = [k for k in cost if k != "plan"]
    if cost["plan"].sum() == 0:
        return {"roi": None, "se": None, "crit": None, "lower": -np.inf, "diff": {k: {"roi": None, "diff": None, "lower": -np.inf} for k in names}}
    s, p = (np.c_[tuple(x[k] for k in ["plan", *names])] for x in (cost, paid))
    n = len(s)

    def stat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = b / a
        return np.c_[r[:, :1], r[:, :1] - r[:, 1:]]

    est = stat(s.sum(0)[None], p.sum(0)[None])[0]
    rng, bt = np.random.default_rng(seed), np.empty((boot, len(est)))
    for i in range(0, boot, 2000):
        w = rng.multinomial(n, np.full(n, 1 / n), min(2000, boot - i)).astype(float)
        bt[i:i + len(w)] = stat(w @ s, w @ p)
    bad = ~(np.isfinite(bt).all(0) & np.isfinite(est))
    bt[:, bad] = 0.0
    se = bt.std(0, ddof=1)
    with np.errstate(invalid="ignore"):
        t = np.where(se > 0, (bt - est) / np.where(se > 0, se, 1), 0.0)
    t[:, bad] = -np.inf
    ctrl = [i for i, k in enumerate(names, 1) if k != "current" and not bad[i]]
    crit = float(np.quantile(t[:, 0], 1 - ALPHA)) if not bad[0] else np.nan
    out = {"roi": float(est[0]), "se": float(se[0]), "crit": crit, "lower": -np.inf if bad[0] else float(est[0] - crit * se[0]), "diff": {}}
    crit_c = float(np.quantile(t[:, ctrl].max(1), 1 - ALPHA)) if ctrl else np.nan
    for i, k in enumerate(names, 1):
        if bad[i]:
            out["diff"][k] = {"roi": None, "diff": None, "lower": -np.inf}
            continue
        c = float(np.quantile(t[:, i], 0.95)) if k == "current" else crit_c
        out["diff"][k] = {"roi": float(p[:, i].sum() / s[:, i].sum()), "diff": float(est[i]), "lower": float(est[i] - c * se[i])}
    return out


def verdict(b: dict, bets: int, hits: int, by_year: dict[int, float | None], last3: float, top10_zero: float, c3_bets: int) -> dict:
    """登録した条件。年は 2019〜2026 の 8 つに固定。免除は「C3 の買い目が 0 点」のときだけで、ほかの比較不能は不合格。"""
    need(list(by_year) == list(YEARS), "YEARS_NOT_FIXED")
    ok = {c: b["diff"][c]["lower"] > 0 for c in ("C1", "C2", "C3", "current")}
    ref = {"lower_ge_090": b["lower"] >= 0.90, "bets_ge_300": bets >= MIN_BETS, "hits_ge_30": hits >= MIN_HITS,
           "beats_controls": ok["C1"] and ok["C2"] and (ok["C3"] or c3_bets == 0), "beats_current": ok["current"]}
    ad = {"lower_gt_100": b["lower"] > 1, "five_of_eight_years_gt_100": sum(v is not None and v > 1 for v in by_year.values()) >= 5,
          "last3_gt_100": last3 > 1, "top10_zero_gt_100": top10_zero is not None and top10_zero > 1}
    r, a = all(ref.values()), all(ad.values())
    return {"reference": ref, "adopt": ad, "verdict": "ADOPT" if r and a else "REFERENCE_BUY" if r else "NONE"}


def daily(o: pd.DataFrame, ms: dict[str, np.ndarray]) -> tuple[D.Book, dict[str, dict]]:
    b = D.Book(o)
    flat = np.full(len(o), 100.0)
    return b, {k: b.tickets({"win": m}, {"win": flat}) for k, m in ms.items()}


# ---------- 採点前の確認 ----------
def pre() -> None:
    """結果を見ない確認: 買う点数・漏れ・帰無の合成。回収率は 1 つも出さない。"""
    need(not starts() and not RESULT.exists(), "ALREADY_SCORED")
    (OUT / "pre.json").unlink(missing_ok=True)  # 失敗したときに古い成功を残さない
    o = pd.read_parquet(OUT / "pred.parquet")
    results(o)  # 対象・欠けの確認だけ。成績は計算しない
    rep = {"pred_sha256": sha(OUT / "pred.parquet")}
    ms = masks(o)
    ev = (o.year >= FIRST).to_numpy()
    rep["bets_by_year"] = {k: {int(y): int(v) for y, v in o[m & ev].groupby("year").size().items()} for k, m in ms.items()}
    configure(ALL, 2001)
    h = panel()
    rep["leak"] = {}
    for y in (2019, 2023, 2026):
        x = h.copy()
        late = np.flatnonzero((x.year >= y).to_numpy())
        rid = x.race_id.to_numpy()[late]
        order, perm = late[np.argsort(rid, kind="stable")], late[np.lexsort((np.random.default_rng(y).random(len(late)), rid))]
        for c in ("res_win", "res_place", "fin_win", "fin_place", "finish_order"):
            v = x[c].to_numpy().copy()
            v[order] = v[perm]
            x[c] = v
        z = R.base_all(R.frame(x), y)
        a, b = o[o.year <= y].reset_index(drop=True), z.reset_index(drop=True)
        rep["leak"][y] = bool(a[KEYS].equals(b[KEYS]) and np.array_equal(a[PRED].to_numpy(), b[PRED].to_numpy()))
    need(all(rep["leak"].values()), "LEAK")
    # 帰無: 真の回収率が全馬 90%(的中の確率 0.9 ÷ 確定オッズ)の世界で、参考の買いが通る割合
    z = o[ev].reset_index(drop=True).merge(h[KEYS + ["started", "fin_win"]], on=KEYS, how="left", validate="one_to_one")
    ok = (z.started.astype(bool) & (z.fin_win > 0)).to_numpy()
    z["st_win"] = np.where(ok, "valid", "refund")
    odds = np.where(ok, z.fin_win, 1.0)
    mz, rng, got = masks(z), np.random.default_rng(7), []
    for i in range(200):
        z["res_win"] = np.where(ok & (rng.random(len(z)) < 0.9 / odds), odds * 100, 0.0)
        b, t = daily(z, mz)
        got.append(judge(z, b, t, int(mz["C3"].sum()), boot=4000, seed=i)["verdict"])
    rep["null_090"] = {v: got.count(v) for v in ("NONE", "REFERENCE_BUY", "ADOPT")}
    rep["null_ok"] = got.count("NONE") >= 190
    need(rep["null_ok"], "NULL_CHECK")
    rep["ok"] = True
    (OUT / "pre.json").write_text(json.dumps(rep))
    print(json.dumps(rep))


def judge(o: pd.DataFrame, b: D.Book, t: dict[str, dict], c3_bets: int, boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    need(sorted(set(b.day_year)) == list(YEARS), "YEARS_MISSING")
    s = D.summary(t["plan"], b, np.ones(len(b.days), bool))
    sel = b.day_year >= LAST3
    c3 = t["plan"]["cost"][sel].sum()
    last3 = float(t["plan"]["paid"][sel].sum() / c3) if c3 else 0.0
    bd = bounds({k: v["cost"] for k, v in t.items()}, {k: v["paid"] for k, v in t.items()}, boot, seed)
    by = {y: s["by_year"].get(y) for y in YEARS}
    return {"bounds": bd, "summary": s, "last3": last3, **verdict(bd, s["tickets"], s["hits"], by, last3, s["roi_top10_zero"], c3_bets)}


def results(o: pd.DataFrame) -> pd.DataFrame:
    """予測の行に公式の結果を付ける。対象の行は、表から作り直した対象とキーが完全に一致すること。"""
    h = panel()
    u = W.universe(h, R.TP)
    u = u[u.year >= R.FIRST_M1][KEYS].sort_values(KEYS).reset_index(drop=True)
    need(o[KEYS].equals(u), "PRED_ROWS_DIFFER_FROM_UNIVERSE")
    need(np.isfinite(o[PRED + ["Ow"]].to_numpy()).all(), "PRED_NOT_FINITE")
    o = o.merge(h[KEYS + ["started", "res_win", "hjc_win_n", "hjc_place_n"]], on=KEYS, how="left", validate="one_to_one")
    o["st_win"] = W.status(o, pd.Series("win", index=o.index))
    need(not (o.st_win == "unknown").any() and not ((o.st_win == "valid") & o.res_win.isna()).any(), "RESULT_UNKNOWN")
    return o


# ---------- 採点(1 回だけ) ----------
def starts() -> list[Path]:
    return sorted(STARTS.parent.glob(STARTS.name + "-*.json"))


def ledger() -> list[dict]:
    t = subprocess.run(["git", "show", "origin/forward-v1-ledger:ledger.jsonl"], cwd=ROOT, capture_output=True, text=True)
    need(t.returncode == 0, "LEDGER_NOT_READABLE")
    return [json.loads(x) for x in t.stdout.splitlines() if x.strip()]


def registered() -> dict:
    """登録 → 封印の順に台帳にあり、決めた一式のファイルがすべて今も同じ中身であること。"""
    reg, seal, log = json.loads(PREREG.read_text()), json.loads(SEAL.read_text()), ledger()
    pos = {k: [i for i, r in enumerate(log) if r.get("kind") == k and r.get(f) == sha(p)] for k, f, p in
           (("past_cycle_r7_prereg", "prereg_sha256", PREREG), ("past_cycle_r7_seal", "seal_sha256", SEAL))}
    need(all(pos.values()) and pos["past_cycle_r7_prereg"][0] < pos["past_cycle_r7_seal"][0], "NOT_REGISTERED")
    need(seal["prereg_sha256"] == sha(PREREG) and set(reg["code_sha256"]) == set(CODE) and set(seal["data_sha256"]) == set(DATA), "MANIFEST")
    for m in (reg["code_sha256"], seal["data_sha256"]):
        for p, v in m.items():
            need(sha(ROOT / p) == v, f"CHANGED:{p}")
    pre_ = json.loads((OUT / "pre.json").read_text())
    need(pre_["ok"] and pre_["pred_sha256"] == seal["data_sha256"][DATA[1]], "PRE_IS_FOR_ANOTHER_PRED")
    return {"log": log, "seal": sha(SEAL)}


def begin(g: dict) -> None:
    """開始の記録を排他で作る。2 回目以降は、同じ封印への再開の追補が台帳に 1 件ずつ要る。"""
    need(not RESULT.exists(), "ALREADY_SCORED")
    n = len(starts())
    need(n == sum(r.get("kind") == "past_cycle_r7_resume" and r.get("seal_sha256") == g["seal"] for r in g["log"]), "ALREADY_SCORED")
    try:
        with open(STARTS.parent / f"{STARTS.name}-{n}.json", "x") as f:
            json.dump({"at": dt.datetime.now().isoformat(timespec="seconds"), "seal_sha256": g["seal"]}, f)
    except FileExistsError:
        raise SystemExit("ALREADY_SCORED") from None


def part(o: pd.DataFrame, h: pd.DataFrame, lo: int, hi: int) -> tuple:
    z = o[o.year.between(lo, hi)].reset_index(drop=True)
    ms = masks(z)
    b, t = daily(z, ms)
    for k, m in ms.items():
        if m.any():
            R.check_settlement(z, b, h, [(y, {"win": m}) for y in range(lo, hi + 1)], t[k])
    return z, ms, b, t


def score() -> None:
    g = registered()
    o, h = results(pd.read_parquet(OUT / "pred.parquet")), panel()
    begin(g)
    D.round = lambda x, n=0: x  # 判定は丸め前の値
    z, ms, b, t = part(o, h, FIRST, LAST)
    out = {"round": 7, "alpha": ALPHA, "plan": PLAN, "prereg_sha256": sha(PREREG), "seal_sha256": g["seal"],
           "score": judge(z, b, t, int(ms["C3"].sum()))}
    out["verdict"] = out["score"]["verdict"]
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")  # 診断より先に残す
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def diagnose() -> None:
    """合否に使わない診断(採点の後だけ・1 回だけ)。"""
    out = json.loads(RESULT.read_text())
    need("diagnostics" not in out, "ALREADY_DIAGNOSED")
    D.round = lambda x, n=0: x
    o, h = results(pd.read_parquet(OUT / "pred.parquet")), panel()
    z, ms, b, t = part(o, h, FIRST, LAST)
    m = ms["plan"] & (z.st_win == "valid").to_numpy()
    e = (z.M1_p_win * z.M1_r_win * z.Ow).to_numpy()[m]
    q = pd.DataFrame({"e": e, "r": z.res_win.to_numpy()[m] / 100}).groupby(pd.cut(e, [0, 1.3, 1.4, 1.6, 99]), observed=True)
    _, _, b0, t0 = part(o, h, 2003, 2009)
    out["diagnostics"] = {"calibration": {str(i): {"bets": len(x), "expected": float(x.e.mean()), "actual": float(x.r.mean())} for i, x in q},
                          "current_2019_2026": D.summary(t["current"], b, np.ones(len(b.days), bool)),
                          "old_2003_2009": {k: D.summary(t0[k], b0, np.ones(len(b0.days), bool)) for k in ("plan", "current")}}
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps(out["diagnostics"], ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv[1:]
    R.configure()
    W.TPS = (R.TP,)
    if a[0] in ("fit", "extra"):
        configure(OUT, FIRST)
    {"features": features, "fit": lambda: E.fit(int(a[1]), False), "extra": R.extra, "merge": merge, "predict": predict, "pre": pre, "score": score, "diagnose": diagnose}[a[0]]()
