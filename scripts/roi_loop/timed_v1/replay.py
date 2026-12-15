"""211 timed-v1 判断時点の再生(spec §3.1・U4)。事前登録 docs/roi-loop-20261211/timed-v1-replay-prereg.json。

研究(第 6 回)は確定時の出走馬で行を選んでから q・人気順・頭数を作った。本番は前日に KYI に載る全馬で計算する。
凍結した 2026 年の部品(freeze.py)で、2026-01-01〜2026-11-08 の開催日を本番の特徴の経路で作り直し、
選ばれる馬が変わるレースの割合を 1 回だけ測る。研究のコード・daily.py・limited の live.py は呼ぶだけで編集しない。

  training/.venv/bin/python scripts/roi_loop/timed_v1/replay.py days            # 対象日の一覧(入力の所在だけ)
  training/.venv/bin/python scripts/roi_loop/timed_v1/replay.py build [日...]   # 日ごとの特徴と f を作って保存(キャッシュ)
  training/.venv/bin/python scripts/roi_loop/timed_v1/replay.py parity [日...]  # 段階 A・B の照合だけ(率は出さない)
  training/.venv/bin/python scripts/roi_loop/timed_v1/replay.py run             # 段階 A・B が全日で通ったときだけ段階 C(率と判定)

出力 artifacts/roi_loop/timed-v1/replay/。DB には触らない。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
import importlib.util  # noqa: E402

# freeze.py は limited・forward にも同名があるので、この階層のものをファイルから読む(研究のコードの import もここで行う)
_spec = importlib.util.spec_from_file_location("timed_v1_freeze", HERE / "freeze.py")
FZ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FZ)
sys.path.insert(0, str(HERE.parent / "limited"))
import live as L  # noqa: E402
import years as Y  # noqa: E402

r6, TF = FZ.r6, FZ.TF
YEAR = 2026
START, END = dt.date(2026, 1, 1), dt.date(2026, 11, 8)
MODELS = FZ.OUT / str(YEAR)
OUT = ROOT / "artifacts/roi_loop/timed-v1/replay"
DAYS = OUT / "days"
PREREG = ROOT / "docs/roi-loop-20261211/timed-v1-replay-prereg.json"
RESULT = ROOT / "docs/roi-loop-20261211/timed-v1-replay-2026.json"
KEYS = ["race_id", "horse_id"]
THRESHOLD_NUM, THRESHOLD_DEN = 1, 50  # 変化 / N ≤ 0.02 ⇔ 50 × 変化 ≤ N


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


# ---------- 凍結した部品 ----------
def parts() -> dict:
    man = json.loads((MODELS / "manifest.json").read_text())
    require(man["predict_year"] == YEAR and man["time_point"] == "prev", "MANIFEST_YEAR")
    models = {}
    for s, m in man["f"]["models"].items():
        p = MODELS / m["path"]
        require(sha(p) == m["sha256"], f"F_MODEL_SHA:{s}")
        models[int(s)] = (lgb.Booster(model_file=str(p)), int(m["best_iteration"]))
    coef = man["coef"]
    for k in ("rhat", "rhat0"):
        require(sha(MODELS / f"{k}.txt") == coef[f"{k}_sha256"], f"{k.upper()}_SHA")
    return {"man": man, "feats": man["f"]["feats"], "models": models, "a": coef["a"], "b": coef["b"],
            "rhat": lgb.Booster(model_file=str(MODELS / "rhat.txt")), "rule": man["rule"],
            "manifest_sha256": sha(MODELS / "manifest.json")}


def predict_f(x: pd.DataFrame, P: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=x.index)
    for s, (bst, it) in sorted(P["models"].items()):
        out[f"f{s}"] = bst.predict(x[P["feats"]], raw_score=True, num_iteration=it)
    return out


# ---------- 研究の側 ----------
_RES: dict | None = None


def research() -> dict:
    """研究の表(past_r3.load・符号済み)・f_nw の各 seed・oos_prev の 2026 年の行・sex の符号表。"""
    global _RES
    if _RES is not None:
        return _RES
    h, feats = FZ.load_table()
    h = h[h.race_date.dt.year == YEAR].copy()
    raw = pd.read_parquet(TF.TABLE / "horses.parquet", columns=KEYS + ["sex"])
    m = h[KEYS + ["sex"]].merge(raw, on=KEYS, suffixes=("_code", "_raw"), validate="one_to_one")
    cmap = m.dropna(subset=["sex_raw"]).groupby("sex_raw").sex_code.agg(["min", "max"])
    require((cmap["min"] == cmap["max"]).all() and cmap["min"].is_unique, "SEX_CODE_MAP")
    sexmap = {k: int(v) for k, v in cmap["min"].items()}
    require(int(m[m.sex_raw.isna()].sex_code.max() if m.sex_raw.isna().any() else -1) == -1, "SEX_CODE_NA")
    fs = None
    for s in FZ.SEEDS:
        f = pd.read_parquet(TF.OUT_NW / f"f_{s}.parquet").rename(columns={"f": f"f{s}"})
        f = f[f.race_id.str[:4].astype(int) == YEAR]
        fs = f if fs is None else fs.merge(f, on=KEYS, how="outer", validate="one_to_one")
    oos = pd.read_parquet(FZ.RESEARCH / "oos_prev.parquet")
    oos = oos[oos.year == YEAR].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    pay = pd.read_parquet(TF.TABLE / "horses.parquet", columns=KEYS + ["race_date", "horse_number", "win_payout", "odds"])
    pay = pay[pay.race_date.dt.year == YEAR]
    _RES = {"h": h, "feats": feats, "sexmap": sexmap, "f": fs, "oos": oos, "pay": pay}
    return _RES


# ---------- 対象日 ----------
def day_list() -> list[dt.date]:
    """研究の 2026 年の開催日(表の race_date)と、保存庫に KYI がある日の和集合(START〜END)。"""
    R = research()
    days = {d.date() for d in pd.to_datetime(R["pay"].race_date.unique()) if START <= d.date() <= END}
    d = START
    while d <= END:
        if L.D.day_file("KYI", d) is not None:
            days.add(d)
        d += dt.timedelta(days=1)
    return sorted(days)


# ---------- 本番の経路で 1 日分 ----------
def build_day(day: dt.date, P: dict) -> pd.DataFrame:
    """limited の live.main_features(daily.assemble)で KYI に載る全馬の 103 列を作り、凍結した f で予測する。
    その年の過去走は SED から継ぎ足す(cut_history = 年の 1/1・limited の replay と同じ)。"""
    path = DAYS / f"{day}.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    R = research()
    paths = {k: L.D.day_file(k, day) for k in ("KYI", "BAC", "UKC")}
    for k, p in paths.items():
        require(p is not None and "morning8" not in str(p), f"DAY_FILE:{k}:{day}")
    feats = L.main_features(day, cut_history=dt.date(day.year, 1, 1), b=Y.staged(YEAR))
    x = feats.copy()
    bad = x.sex.notna() & ~x.sex.isin(list(R["sexmap"]))
    require(not bad.any(), f"SEX_UNKNOWN:{day}")
    x["sex"] = x.sex.map(R["sexmap"]).fillna(-1).astype("int8")
    missing = [c for c in P["feats"] if c not in x.columns]
    require(not missing, f"FEATURES_MISSING:{missing}")
    x = x.set_index(KEYS)
    out = x[["horse_number"] + P["feats"]].astype({c: float for c in P["feats"] if c != "sex"}).copy()
    out = out.join(predict_f(out, P))
    out = out.reset_index()
    out.insert(2, "race_date", pd.Timestamp(day))
    out["input_kyi_sha256"] = sha(paths["KYI"])
    DAYS.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


# ---------- 判断(凍結した部品) ----------
def decide(d: pd.DataFrame, P: dict) -> pd.DataFrame:
    """d: race_id・horse_number・O・f(5 seed の平均)。レースごとに全馬の O>0・f 有限・5 頭以上を満たすものだけ計算する。"""
    d = d.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    ok = (d.O > 0) & np.isfinite(d.O) & np.isfinite(d.f)
    n = d.groupby("race_id").horse_number.transform("size")
    elig = ok.groupby(d.race_id).transform("all") & (n >= 5)
    e = d[elig].copy()
    e["lead"] = 0.0
    inv = 1 / e.O
    e["log_q"] = np.log(inv / inv.groupby(e.race_id).transform("sum"))
    e["rank"] = e.groupby("race_id").O.rank(method="min")
    e["field_n"] = e.groupby("race_id").O.transform("size")
    e["p"] = r6._softmax(np.c_[e.log_q, e.f] @ np.array([P["a"], P["b"]]), e.race_id)
    e["r"] = np.clip(P["rhat"].predict(r6._rhat_x(e, e.p.to_numpy(), False)), 0.2, 5)
    r = P["rule"]
    e["buy"] = r6.bet_mask(e.reset_index(drop=True), (r["thr"], r["cap"], r["payout_adjust"], r["per_race"]))
    races = pd.DataFrame({"race_id": d.race_id.unique()})
    races["eligible"] = races.race_id.isin(e.race_id)
    return e, races


def picks(e: pd.DataFrame) -> pd.Series:
    b = e[e.buy]
    require(not b.race_id.duplicated().any(), "TOP1_NOT_UNIQUE")
    return b.set_index("race_id").horse_number.astype(int)


# ---------- 段階 A・B ----------
def parity_day(day: dt.date, P: dict) -> dict:
    R = research()
    live = build_day(day, P)
    h = R["h"][R["h"].race_date == pd.Timestamp(day)]
    rep = {"day": str(day), "kyi_horses": int(len(live)), "table_horses": int(len(h))}
    # A: 研究にも居る馬の 103 列と各 seed の f
    j = h[KEYS + P["feats"]].merge(live, on=KEYS, how="left", suffixes=("_t", ""), indicator=True)
    rep["table_not_in_kyi"] = int((j._merge == "left_only").sum())
    jj = j[j._merge == "both"]
    col_bad = {}
    for c in P["feats"]:
        a, b = jj[c + "_t"].to_numpy(float), jj[c].to_numpy(float)
        nbad = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        if nbad:
            col_bad[c] = nbad
    rep["A_col_mismatch"] = col_bad
    fj = jj[KEYS + [f"f{s}" for s in FZ.SEEDS]].merge(R["f"], on=KEYS, how="left", suffixes=("", "_r"))
    rep["A_f_mismatch"] = {s: int((fj[f"f{s}"].to_numpy() != fj[f"f{s}_r"].to_numpy()).sum()) for s in FZ.SEEDS}
    # B: 研究と同じ出走集合(oos_prev の行)に限って q・人気順・頭数・p・r̂・選択
    o = R["oos"][R["oos"].race_date == pd.Timestamp(day)]
    lv = live.assign(f=live[[f"f{s}" for s in FZ.SEEDS]].mean(axis=1))
    sub = o[["race_id", "horse_number", "O"]].merge(lv[["race_id", "horse_number", "f", "k_kijun_odds"]],
                                                    on=["race_id", "horse_number"], how="left")
    rep["B_rows"], rep["B_missing_live"] = int(len(sub)), int(sub.f.isna().sum())
    rep["B_O_equal"] = bool(np.array_equal(sub.O.to_numpy(float), sub.k_kijun_odds.to_numpy(float)))
    e, _ = decide(sub[["race_id", "horse_number", "O", "f"]], P)
    oo = o.set_index(["race_id", "horse_number"])
    ee = e.set_index(["race_id", "horse_number"])
    rep["B_rows_equal"] = bool(len(ee) == len(oo) and ee.index.equals(oo.index))
    if rep["B_rows_equal"]:
        rep["B_equal"] = {c: bool(np.array_equal(ee[c].to_numpy(), oo[c].to_numpy())) for c in ("f", "log_q", "rank", "field_n", "p", "r")}
        rr = P["rule"]
        ob = r6.bet_mask(o.reset_index(drop=True), (rr["thr"], rr["cap"], rr["payout_adjust"], rr["per_race"]))
        rep["B_equal"]["buy"] = bool(np.array_equal(e.buy.to_numpy(), ob))
    rep["ok"] = bool(rep["table_not_in_kyi"] == 0 and not col_bad and not any(rep["A_f_mismatch"].values())
                     and rep["B_missing_live"] == 0 and rep["B_O_equal"] and rep["B_rows_equal"]
                     and all(rep.get("B_equal", {"x": False}).values()))
    return rep


# ---------- 段階 C(率と判定・1 回だけ) ----------
def run() -> dict:
    require(PREREG.is_file(), "PREREG_MISSING")
    pre = json.loads(PREREG.read_text())
    require(pre["code_sha256"]["scripts/roi_loop/timed_v1/replay.py"] == sha(Path(__file__)), "CODE_CHANGED_SINCE_PREREG")
    require(not RESULT.exists(), "ALREADY_SCORED")
    P = parts()
    require(P["manifest_sha256"] == pre["manifest_sha256"], "MANIFEST_CHANGED")
    R = research()
    days = day_list()
    par, failed_days, lives = [], [], []
    for d in days:
        try:
            rep = parity_day(d, P)
        except SystemExit as ex:  # 入力の欠けなど: その日のレースは再生不能(変化に数える)
            rep = {"day": str(d), "ok": False, "error": str(ex)}
        par.append(rep)
        print(json.dumps({k: rep.get(k) for k in ("day", "ok", "kyi_horses", "table_horses", "error")}, ensure_ascii=False), flush=True)
        if "error" in rep:
            failed_days.append(d)
        else:
            lives.append(build_day(d, P))
    parity_ok = all(r["ok"] for r in par if "error" not in r)
    out = {"prereg_sha256": sha(PREREG), "manifest_sha256": P["manifest_sha256"], "days": [str(d) for d in days],
           "failed_days": [str(d) for d in failed_days], "parity_ok": parity_ok, "parity": par}
    OUT.mkdir(parents=True, exist_ok=True)
    if not parity_ok:  # 段階 A・B が崩れたら率を出さずに止める(prereg)
        out["decision"] = "STOPPED_PARITY"
        (OUT / "run.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n")
        print(json.dumps({"decision": out["decision"]}), flush=True)
        return out
    live = pd.concat(lives, ignore_index=True)
    live["f"] = live[[f"f{s}" for s in FZ.SEEDS]].mean(axis=1)
    live["O"] = live.k_kijun_odds.astype(float)
    e, races_live = decide(live[["race_id", "horse_number", "O", "f"]], P)
    rr = P["rule"]
    o = R["oos"]
    o = o[(o.race_date >= pd.Timestamp(START)) & (o.race_date <= pd.Timestamp(END))].reset_index(drop=True)
    o["buy"] = r6.bet_mask(o, (rr["thr"], rr["cap"], rr["payout_adjust"], rr["per_race"]))
    pr, pl = picks(o), picks(e)
    # 再生不能のレース: 研究にあって、その日が失敗した or KYI にそのレースが無い
    failed = set(o[o.race_date.dt.date.isin(failed_days)].race_id) | (set(o.race_id) - set(live.race_id))
    U = sorted(set(pr.index) | set(pl.index) | failed)  # 再生不能は研究が買わないレースでも変化に数える(0 変化で通さない)
    rows = []
    starters = set(zip(R["pay"].race_id, R["pay"].horse_number.astype(int)))
    in_res, in_live = set(o.race_id), set(e.race_id)
    for rid in U:
        a, b = pr.get(rid), pl.get(rid)
        if rid in failed:
            cause, changed = "replay_failure", True
        elif a == b:
            cause, changed = "same", False
        elif b is not None and (rid, int(b)) not in starters:
            cause, changed = "picked_non_starter", True
        elif a is None and rid not in in_res:
            cause, changed = "race_only_in_replay", True
        elif b is None and rid not in in_live:
            cause, changed = "race_only_in_research", True
        elif a is None or b is None:
            cause, changed = "threshold_crossing", True
        else:
            cause, changed = "argmax_changed", True
        rows.append({"race_id": rid, "research": None if a is None else int(a), "replay": None if b is None else int(b),
                     "changed": changed, "cause": cause})
    t = pd.DataFrame(rows)
    N, C = int(len(t)), int(t.changed.sum())
    decision = "UNDECIDABLE" if N == 0 else ("PLAN_1_DISPLAY_WITH_NOTE" if THRESHOLD_DEN * C <= THRESHOLD_NUM * N else "PLAN_2_ROUND_7")
    # 記述(判定に使わない)
    kyi_n = live.groupby("race_id").size()
    st_n = R["pay"].groupby("race_id").size()
    j = pd.concat([kyi_n.rename("kyi"), st_n.rename("starters")], axis=1)
    j = j[j.index.isin(live.race_id)]
    pay = R["pay"].assign(horse_number=R["pay"].horse_number.astype(int)).set_index(["race_id", "horse_number"]).win_payout
    bets = [(rid, int(hn)) for rid, hn in pl.items()]
    settled = [(k, float(pay.get(k, np.nan))) for k in bets if k in pay.index]
    refund = len(bets) - len(settled)
    stake = 100.0 * len(settled)
    ret = sum((v if v > 0 else 0.0) for _, v in settled if np.isfinite(v))
    def roi_of(pk):
        ks = [(rid, int(hn)) for rid, hn in pk.items() if (rid, int(hn)) in pay.index]
        return {"bets": len(ks), "roi": (sum(max(float(pay[k]), 0.0) for k in ks if np.isfinite(pay[k])) / (100.0 * len(ks))) if ks else None}
    out.update({
        "N": N, "changed": C, "rate": C / N if N else None, "threshold": "50 × changed ≤ N", "decision": decision,
        "causes": t.cause.value_counts().to_dict(),
        "describe": {
            "races_kyi": int(live.race_id.nunique()), "races_research": int(o.race_id.nunique()),
            "races_eligible_replay": int(races_live.eligible.sum()),
            "races_with_non_starter_in_kyi": int((j.kyi > j.starters.fillna(0)).sum()),
            "kyi_horses": int(len(live)), "kyi_horses_not_starting": int(sum((r, int(n)) not in starters for r, n in zip(live.race_id, live.horse_number))),
            "research_bets": roi_of(pr), "replay_bets_settled": {"bets": len(settled), "refund": refund,
                                                                  "roi": ret / stake if stake else None},
        },
    })
    t.to_parquet(OUT / "races.parquet", index=False)
    (OUT / "run.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n")
    res = {k: out[k] for k in ("prereg_sha256", "manifest_sha256", "N", "changed", "rate", "threshold", "decision", "causes", "describe",
                               "failed_days", "parity_ok")}
    res["days"] = len(days)
    res["parity_summary"] = {"days": len(par), "ok": sum(bool(r.get("ok")) for r in par)}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n")
    print(json.dumps(res, ensure_ascii=False, default=str), flush=True)
    return out


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "days":
        ds = day_list()
        print(len(ds), ds[0], ds[-1])
    elif cmd in ("build", "parity"):
        P = parts()
        ds = [dt.date.fromisoformat(a) for a in args] or day_list()
        for d in ds:
            if cmd == "build":
                x = build_day(d, P)
                print(d, len(x), flush=True)
            else:
                rep = parity_day(d, P)
                print(json.dumps(rep, ensure_ascii=False, default=str), flush=True)
    elif cmd == "run":
        run()
