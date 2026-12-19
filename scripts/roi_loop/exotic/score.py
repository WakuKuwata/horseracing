"""第 9 回の採点(docs/roi-loop-20261211/exotic-r9-prereg.json)。前日・馬単の 1 案を 2019-01〜2026-11-08 で 1 回だけ採点する。

  training/.venv/bin/python scripts/roi_loop/exotic/score.py rehearse  # 開発 2010〜2018 を採点の年に見立てた予行(開発の値と一致・帰無の合成)
  training/.venv/bin/python scripts/roi_loop/exotic/score.py data      # 払戻 1999〜2026-11-08・前日の土台・馬単の候補 2003〜2026(回収率は出さない)
  training/.venv/bin/python scripts/roi_loop/exotic/score.py pre       # 採点前の確認(回収率は出さない)→ r9/pre.json
  training/.venv/bin/python scripts/roi_loop/exotic/score.py seal      # 封印の記録 → exotic-r9-seal.json(この後、台帳に 登録 → 封印 の順で送る)
  training/.venv/bin/python scripts/roi_loop/exotic/score.py score     # 1 回だけ
  training/.venv/bin/python scripts/roi_loop/exotic/score.py diagnose  # 採点の後の診断(合否に使わない)

開発のコード(dev.py・payouts.py)は書き換えず、年と置き場所だけをこのプロセスの中で替える。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "winplace"))
sys.path.insert(0, str(HERE))  # exotic の dev.py を winplace の dev.py より先に
import dev as D  # noqa: E402
import frames as W  # noqa: E402
import payouts as P  # noqa: E402

ROOT = D.ROOT
DOC = D.DOC
R9 = D.OUT / "r9"
PREREG, SEAL, RESULT = DOC / "exotic-r9-prereg.json", DOC / "exotic-r9-seal.json", DOC / "exotic-r9.json"
DEV_RESULT = DOC / "exotic-dev-results.json"
PANEL = ROOT / "artifacts/roi_loop/winplace/panel.parquet"
R7_PRED = ROOT / "artifacts/roi_loop/winplace/r7/pred.parquet"
DEV_BASE = ROOT / "artifacts/roi_loop/winplace/dev_r1/base_prev.parquet"
STARTS = R9 / "score-started"
CODE = ["scripts/roi_loop/exotic/score.py", "scripts/roi_loop/exotic/dev.py", "scripts/roi_loop/exotic/payouts.py",
        "scripts/roi_loop/winplace/frames.py"]
DATA = [f"artifacts/roi_loop/exotic/r9/{n}" for n in ("payouts.parquet", "sales.parquet", "base_prev.parquet",
                                                       "combos_prev_exacta.parquet", "pre.json")]
PLAN = {"tp": "prev", "kind": "exacta", "thr": 1.25, "cap": 100.0, "per_race": 3, "stake": "target100000"}
YEARS = range(2019, 2027)
FIRST, LAST, END = 2003, 2026, pd.Timestamp("2026-11-08")
LAST3 = 2024
LEAK_YEARS = (2019, 2023, 2026)  # 年 Y 以降の結果を入れ替えて、年 Y の買い目が変わらないことを確かめる年
Z = D.Z_SELECT  # 0.05/72 の片側
MIN_BETS, MIN_HITS = 300, 30
NULL_REPS, NULL_SEED = 2000, 20261221
KEYS = W.KEYS
need = D.need


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def use_r9() -> None:
    """dev.py を、採点の置き場所・年・馬単だけに向ける(関数の中身は開発と同じ)。"""
    D.OUT, D.LAST = R9, LAST
    D.BASES = {"prev": "../exotic/r9/base_prev"}
    D.KINDS = {"exacta": D.KINDS["exacta"]}


# ---------- データ(回収率は出さない) ----------
def data() -> None:
    R9.mkdir(parents=True, exist_ok=True)
    P.OUT, P.PAYOUTS, P.START, P.END = R9, R9 / "payouts.parquet", dt.date(1999, 1, 1), END.date()
    P.build()
    h = pd.read_parquet(PANEL)
    need(h.race_date.max() <= END and h.year.max() == LAST, "PANEL_RANGE")
    u = W.universe(h, "prev")
    u = u[u.year.between(FIRST, LAST)]
    p = pd.read_parquet(R7_PRED, columns=[*KEYS, "M1_p_win"])
    b = u.merge(p, on=KEYS, how="left", validate="one_to_one").merge(h[[*KEYS, "started"]], on=KEYS, how="left",
                                                                    validate="one_to_one")
    need(b.M1_p_win.notna().all() and b.started.notna().all(), "P_MISSING")
    b.to_parquet(R9 / "base_prev.parquet", index=False)
    use_r9()
    D.combos("prev")


# ---------- 買い目 ----------
def plan_days(t: pd.DataFrame, years) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """years の各年 Y を Y より前の年だけで再校正し、最終の 1 案で買う。(開催日の表・係数・買った行)"""
    x, coef = D.recalibrate(t, years=years)
    m = t.year.isin(list(years)).to_numpy()
    t, x = t[m].reset_index(drop=True), x[m]
    order, starts = D.ranking(t, x)
    s = D.bets(t, x, PLAN, order, starts)
    bought = t.assign(x=x, stake=s)[s > 0]
    return D.by_day(t, s, x), coef, bought


def combos_r9() -> pd.DataFrame:
    t = pd.read_parquet(R9 / "combos_prev_exacta.parquet")
    need(t.race_date.max() <= END and set(YEARS) <= set(t.year), "COMBOS_RANGE")
    return t


def lower(d: pd.DataFrame) -> tuple[float, float, float]:
    return D.lower(d, Z)


def verdict(d: pd.DataFrame) -> dict:
    s = D.summary(d)
    roi, lb, se = lower(d)
    yrs = {y: s["by_year"].get(y) for y in YEARS}
    need(all(v is not None for v in yrs.values()), "YEAR_MISSING")  # 買わなかった年が出たら採点を止める(pre で確かめる)
    late = d[d.year >= LAST3]
    c = {
        "lower_gt_1": lb > 1,
        "bets_ge_300": s["bets"] >= MIN_BETS,
        "hits_ge_30": s["hits"] >= MIN_HITS,
        "years_gt_1_at_least_5": sum(v > 1 for v in yrs.values()) >= 5,
        "last3_gt_1": float(late.paid.sum() / late.cost.sum()) > 1,
        "top10_zeroed_gt_1": s["roi_top10_zeroed"] > 1,
        "lower_ge_0_9": lb >= 0.90,
    }
    adopt = all(c[k] for k in ("lower_gt_1", "bets_ge_300", "hits_ge_30", "years_gt_1_at_least_5", "last3_gt_1",
                               "top10_zeroed_gt_1"))
    ref = c["lower_ge_0_9"] and c["bets_ge_300"] and c["hits_ge_30"]
    return {**s, "z": Z, "lower_z": lb, "se_z": se, "last3_roi": float(late.paid.sum() / late.cost.sum()),
            "conditions": c, "verdict": "ADOPT_LIMITED" if adopt else ("REFERENCE_LIMITED" if ref else "NONE")}


# ---------- 予行(開発の年だけ) ----------
def null_rates(d: pd.DataFrame, days: int, truth: float, bar: float, rng) -> float:
    """開催日の成績を真の回収率 truth に合わせて縮め、days 日を引き直したとき、下限が bar を超える割合。"""
    g = d.groupby("day")[["cost", "paid"]].sum()
    c, p = g.cost.to_numpy(), g.paid.to_numpy() * truth / (g.paid.sum() / g.cost.sum())
    hit = 0
    for _ in range(NULL_REPS):
        i = rng.integers(0, len(c), days)
        cc, pp = c[i], p[i]
        roi = pp.sum() / cc.sum()
        se = math.sqrt(days / (days - 1) * ((pp - roi * cc) ** 2).sum()) / cc.sum()
        hit += (roi - Z * se) > bar if bar == 1.0 else (roi - Z * se) >= bar
    return hit / NULL_REPS


def rehearse() -> None:
    dev = json.loads(DEV_RESULT.read_text())
    need({k: dev["final_plan"][k] for k in PLAN} == PLAN, "PLAN_NOT_FINAL")
    t = pd.read_parquet(D.OUT / "combos_prev_exacta.parquet")
    t = t[t.year <= D.LAST].reset_index(drop=True)
    d, _, _ = plan_days(t, D.DEV)
    s = D.summary(d)
    same = all(s[k] == dev["final_dev"][k] for k in ("bets", "races", "hits", "cost", "paid", "days"))
    need(same and math.isclose(s["roi"], dev["final_dev"]["roi"], rel_tol=0, abs_tol=1e-12), "REHEARSAL_DIFFERS")
    rng = np.random.default_rng(NULL_SEED)
    days = round(s["days"] / len(D.DEV) * D.SCORE_YEARS)
    se1 = s["se"] * math.sqrt(s["days"] / days)  # 採点の日数での標準誤差(開発の値から)
    out = {
        "dev_reproduced": True, "dev_roi": s["roi"], "score_days_assumed": days, "se_at_score_days": se1,
        "needed_roi_adopt": 1 + Z * se1, "needed_roi_reference": 0.9 + Z * se1,
        "null_adopt_true_1_00": null_rates(d, days, 1.0, 1.0, rng),
        "null_reference_true_0_90": null_rates(d, days, 0.9, 0.9, rng),
        "power_lower_only": {f"{r:.2f}": {"adopt": 1 - _phi((1 + Z * se1 - r) / se1),
                                          "reference": 1 - _phi((0.9 + Z * se1 - r) / se1)} for r in (1.1, 1.2, 1.3, 1.5)},
    }
    # 判定の関数を開発の 9 年に通す(年の数だけ違うので、合否は見ない・通ることだけ)
    global YEARS, LAST3
    keep = YEARS, LAST3
    YEARS, LAST3 = D.DEV, 2016
    out["verdict_runs_on_dev"] = verdict(d)["verdict"] in ("ADOPT_LIMITED", "REFERENCE_LIMITED", "NONE")
    YEARS, LAST3 = keep
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---------- 採点前の確認(回収率は出さない) ----------
def pre() -> None:
    use_r9()
    t = combos_r9()
    dev = pd.read_parquet(ROOT / "artifacts/roi_loop/exotic/combos_prev_exacta.parquet")
    old = t[t.year <= 2018].reset_index(drop=True)
    cols = ["race_id", "race_date", "year", "combo", "pm", "qm", "price", "yen", "refund", "hit"]
    same_dev = old[cols].equals(dev[cols])
    b = pd.read_parquet(R9 / "base_prev.parquet")
    bd = pd.read_parquet(DEV_BASE, columns=[*KEYS, "qw", "M1_p_win", "started"])
    bo = b[b.year <= 2018].sort_values(KEYS).reset_index(drop=True)[bd.columns]
    same_base = bo.equals(bd.sort_values(KEYS).reset_index(drop=True))
    # リーク検査: 年 Y 以降の結果を入れ替えても、年 Y の X と買い目が同じ
    rng = np.random.default_rng(0)
    leak = {}
    for y in LEAK_YEARS:
        x0, _ = D.recalibrate(t, years=[y])
        bad = t.copy()
        late = (bad.year >= y).to_numpy()
        perm = rng.permutation(np.flatnonzero(late))
        bad.loc[late, ["hit", "yen"]] = bad.loc[perm, ["hit", "yen"]].to_numpy()
        x1, _ = D.recalibrate(bad, years=[y])
        m = (t.year == y).to_numpy()
        s0 = D.bets(t, x0, PLAN, *D.ranking(t, x0))[m]
        s1 = D.bets(bad, x1, PLAN, *D.ranking(bad, x1))[m]
        leak[str(y)] = bool(np.array_equal(np.nan_to_num(x0[m], nan=-1), np.nan_to_num(x1[m], nan=-1))
                            and np.array_equal(s0, s1))
    _, coef, bought = plan_days(t, YEARS)
    valid = bought[~bought.refund]
    per_year = {int(y): {"bets": int(len(g)), "races": int(g.race_id.nunique()), "stake": float(g.stake.sum())}
                for y, g in valid.groupby("year")}
    races = {int(y): int(g.race_id.nunique()) for y, g in t[t.year.isin(list(YEARS))].groupby("year")}
    ok = same_dev and same_base and all(leak.values()) and set(per_year) == set(YEARS) and len(valid) >= MIN_BETS
    out = {"ok": bool(ok), "combos_2003_2018_equal_dev": bool(same_dev), "base_2003_2018_equal_dev": bool(same_base),
           "leak_unchanged": leak, "candidate_races_by_year": races, "bets_by_year": per_year,
           "refund_bets": int(bought.refund.sum()), "coef": coef,
           "combos_sha256": sha(R9 / "combos_prev_exacta.parquet")}
    (R9 / "pre.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "coef"}, ensure_ascii=False, indent=1))
    need(ok, "PRE_FAILED")


def seal() -> None:
    need(not SEAL.exists(), "ALREADY_SEALED")
    pre_ = json.loads((R9 / "pre.json").read_text())
    need(pre_["ok"] and pre_["combos_sha256"] == sha(R9 / "combos_prev_exacta.parquet"), "PRE_NOT_OK")
    reg = json.loads(PREREG.read_text())
    need(set(reg["code_sha256"]) == set(CODE), "MANIFEST")
    for p, v in reg["code_sha256"].items():
        need(sha(ROOT / p) == v, f"CHANGED:{p}")
    out = {"round": 9, "sealed_at": dt.datetime.now().isoformat(timespec="seconds"), "prereg_sha256": sha(PREREG),
           "data_sha256": {p: sha(ROOT / p) for p in DATA}, "bets_by_year": pre_["bets_by_year"]}
    SEAL.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"seal_sha256": sha(SEAL), "prereg_sha256": out["prereg_sha256"]}, indent=1))


# ---------- 採点(1 回だけ) ----------
def ledger() -> list[dict]:
    t = subprocess.run(["git", "show", "origin/forward-v1-ledger:ledger.jsonl"], cwd=ROOT, capture_output=True, text=True)
    need(t.returncode == 0, "LEDGER_NOT_READABLE")
    return [json.loads(x) for x in t.stdout.splitlines() if x.strip()]


def registered() -> dict:
    """登録 → 封印の順に台帳にあり、決めた一式のファイルがすべて今も同じ中身であること。"""
    reg, sl, log = json.loads(PREREG.read_text()), json.loads(SEAL.read_text()), ledger()
    pos = {k: [i for i, r in enumerate(log) if r.get("kind") == k and r.get(f) == sha(p)] for k, f, p in
           (("exotic_r9_prereg", "prereg_sha256", PREREG), ("exotic_r9_seal", "seal_sha256", SEAL))}
    need(all(pos.values()) and pos["exotic_r9_prereg"][0] < pos["exotic_r9_seal"][0], "NOT_REGISTERED")
    need(sl["prereg_sha256"] == sha(PREREG) and set(reg["code_sha256"]) == set(CODE) and set(sl["data_sha256"]) == set(DATA),
         "MANIFEST")
    for m in (reg["code_sha256"], sl["data_sha256"]):
        for p, v in m.items():
            need(sha(ROOT / p) == v, f"CHANGED:{p}")
    return {"log": log, "seal": sha(SEAL)}


def begin(g: dict) -> None:
    """開始の記録を排他で作る。2 回目以降は、同じ封印への再開の追補が台帳に 1 件ずつ要る。"""
    need(not RESULT.exists(), "ALREADY_SCORED")
    n = len(sorted(R9.glob("score-started-*.json")))
    need(n == sum(r.get("kind") == "exotic_r9_resume" and r.get("seal_sha256") == g["seal"] for r in g["log"]),
         "ALREADY_SCORED")
    try:
        with open(R9 / f"score-started-{n}.json", "x") as f:
            json.dump({"at": dt.datetime.now().isoformat(timespec="seconds"), "seal_sha256": g["seal"]}, f)
    except FileExistsError:
        raise SystemExit("ALREADY_SCORED") from None


def score() -> None:
    g = registered()
    use_r9()
    t = combos_r9()
    begin(g)
    d, _, _ = plan_days(t, YEARS)
    out = {"round": 9, "alpha": "0.05/72", "plan": PLAN, "prereg_sha256": sha(PREREG), "seal_sha256": g["seal"],
           "score": verdict(d)}
    out["verdict"] = out["score"]["verdict"]
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")  # 診断より先に残す
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def diagnose() -> None:
    """合否に使わない診断(採点の後だけ・1 回だけ)。"""
    out = json.loads(RESULT.read_text())
    need("diagnostics" not in out, "ALREADY_DIAGNOSED")
    use_r9()
    t = combos_r9()
    t9 = t[t.year.isin(list(YEARS))]
    v = t9[~t9.refund]
    _, _, bought = plan_days(t, YEARS)
    bv = bought[~bought.refund]
    e = bv.x.to_numpy()
    q = pd.DataFrame({"e": e, "cost": bv.stake, "paid": bv.stake * bv.yen / 100}).groupby(
        pd.cut(e, [0, 1.5, 2, 3, 99]), observed=True)
    out["diagnostics"] = {
        "buy_all_candidates_flat": float(v.yen.sum() / (100 * len(v))),
        "calibration": {str(i): {"bets": len(x), "expected": float((x.e * x.cost).sum() / x.cost.sum()),
                                 "actual": float(x.paid.sum() / x.cost.sum())} for i, x in q},
        "hit_rate": float(bv.hit.mean()), "median_price": float(bv.price.median()),
        "races_bought_share": float(bv.race_id.nunique() / t9.race_id.nunique()),
    }
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps(out["diagnostics"], ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    {"rehearse": rehearse, "data": data, "pre": pre, "seal": seal, "score": score, "diagnose": diagnose}[sys.argv[1]]()
