"""211 timed-v1(前日の参考の買い)の凍結の入口。研究のコード(sha 固定・第 6 回の追補)は編集せず、呼ぶだけ。

研究の手順(timed/fit.py → past_r3.fit・timed/r6.oos_year)は予測の parquet だけを残し、モデル本体を保存していない。
ここで同じデータ・行順・符号表・設定・seed で学び直し、モデルを保存して、読み直した予測が第 6 回の値と全行で一致するかを確かめる。

  training/.venv/bin/python scripts/roi_loop/timed_v1/freeze.py f <seed> [year]   # f(馬体重なし)を 1 本学び直して保存・照合
  training/.venv/bin/python scripts/roi_loop/timed_v1/freeze.py coef [year]       # a・b・r̂(と市場だけの a0・r̂0)・選んだ規則を作って照合
  training/.venv/bin/python scripts/roi_loop/timed_v1/freeze.py manifest [year]   # 照合の通った部品の sha・版・golden を manifest に書く

出力 artifacts/roi_loop/timed-v1/models/<year>/。DB には触らない。学習は非開催日に nice で 1 本ずつ。
"""
from __future__ import annotations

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
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402
import fit as TF  # noqa: E402
import r6  # noqa: E402

RESEARCH = ROOT / "artifacts/roi_loop/timed"
OUT = ROOT / "artifacts/roi_loop/timed-v1/models"
RESULT = ROOT / "docs/roi-loop-20261211/past-cycle-r6.json"
TP = "prev"
SEEDS = r6.SEEDS


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SystemExit(code)


def out_dir(year: int) -> Path:
    d = OUT / str(year)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- f(馬体重なし・5 seed) ----------
def load_table() -> tuple[pd.DataFrame, list[str]]:
    """timed/fit.py の nw と同じ設定で past_r3.load を呼ぶ(表 = table-2026・R.W = []・LAST = 2026)。"""
    O.OUT, R.LAST = TF.TABLE, 2026
    R.W = []
    return R.load()


def fit_f(seed: int, year: int) -> dict:
    N.PARAMS.update(seed=seed, num_threads=3)  # past_r3.fit と同じ
    h, feats = load_table()
    d = h.race_date
    s, v0, e = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year - 1}-01-01"), pd.Timestamp(f"{year}-12-31")
    tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= e)).to_numpy()
    bst = N.fit_win(h, feats, tr, va)
    od = out_dir(year)
    path = od / f"f_{seed}.txt"
    bst.save_model(str(path))
    back = lgb.Booster(model_file=str(path))
    got = back.predict(h.loc[pr, feats], raw_score=True, num_iteration=bst.best_iteration)
    ref = pd.read_parquet(TF.OUT_NW / f"f_{seed}.parquet")
    mine = h.loc[pr, ["race_id", "horse_id"]].assign(f_new=got)
    j = mine.merge(ref, on=["race_id", "horse_id"], how="outer", indicator=True, validate="one_to_one")
    j = j[j.race_id.str[:4].astype(int) == year]
    both = j[j._merge == "both"]
    rep = {"seed": seed, "year": year, "rows_new": int(len(mine)), "rows_ref_year": int((j._merge != "left_only").sum()),
           "only_new": int((j._merge == "left_only").sum()), "only_ref": int((j._merge == "right_only").sum()),
           "exact_equal": bool(len(both) == len(mine) and np.array_equal(both.f_new.to_numpy(), both.f.to_numpy())),
           "max_abs_diff": float(np.abs(both.f_new - both.f).max()) if len(both) else None,
           "best_iteration": int(bst.best_iteration), "train_rows": int(tr.sum()), "valid_rows": int(va.sum()),
           "feats": feats, "model_sha256": sha(path)}
    ref_json = json.loads((TF.OUT_NW / f"f_{seed}.json").read_text())
    fold = next(x for x in ref_json["folds"] if x["year"] == year)
    rep["research_rounds"], rep["research_train_rows"] = fold["rounds"], fold["train_rows"]
    rep["feats_equal_research"] = ref_json["feats"] == feats
    rep["ok"] = bool(rep["exact_equal"] and rep["only_new"] == 0 and rep["only_ref"] == 0 and rep["feats_equal_research"]
                     and rep["best_iteration"] == fold["rounds"] and rep["train_rows"] == fold["train_rows"])
    (od / f"f_{seed}.check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "feats"}, ensure_ascii=False), flush=True)
    require(rep["ok"], f"F_SEED_MISMATCH:{seed}")
    return rep


# ---------- a・b・r̂・規則 ----------
def fit_coef(year: int) -> dict:
    """r6.oos_year(d, year) と同じ計算を、モデルを残す形で行い、第 6 回の oos_prev の該当年の行と照合する。"""
    d = r6.frames((TP,))[TP]
    tr, te = d[d.year < year], d[d.year == year].copy()
    starts = np.flatnonzero(np.r_[True, tr.race_id.to_numpy()[1:] != tr.race_id.to_numpy()[:-1]])
    th = r6._clogit(np.c_[tr.log_q.to_numpy(), tr.f.to_numpy()], tr.y.to_numpy(), starts)
    th0 = r6._clogit(tr.log_q.to_numpy()[:, None], tr.y.to_numpy(), starts)
    p_tr = r6._softmax(np.c_[tr.log_q, tr.f] @ th, tr.race_id)
    p0_tr = r6._softmax(tr.log_q.to_numpy() * th0[0], tr.race_id)
    w = tr.win.to_numpy()
    target = (tr.odds.to_numpy() / tr.O.to_numpy())[w]
    m = lgb.train(r6.RHAT, lgb.Dataset(r6._rhat_x(tr, p_tr, False)[w], target), r6.RHAT_ROUNDS)
    m0 = lgb.train(r6.RHAT, lgb.Dataset(r6._rhat_x(tr, p0_tr, True)[w], target), r6.RHAT_ROUNDS)
    od = out_dir(year)
    m.save_model(str(od / "rhat.txt"))
    m0.save_model(str(od / "rhat0.txt"))
    mb, m0b = lgb.Booster(model_file=str(od / "rhat.txt")), lgb.Booster(model_file=str(od / "rhat0.txt"))
    te["p"] = r6._softmax(np.c_[te.log_q, te.f] @ th, te.race_id)
    te["p0"] = r6._softmax(te.log_q.to_numpy() * th0[0], te.race_id)
    te["r"] = np.clip(mb.predict(r6._rhat_x(te, te.p.to_numpy(), False)), 0.2, 5)
    te["r0"] = np.clip(m0b.predict(r6._rhat_x(te, te.p0.to_numpy(), True)), 0.2, 5)
    ref = pd.read_parquet(RESEARCH / f"oos_{TP}.parquet")
    ref = ref[ref.year == year].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    te = te.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    keys_equal = te[["race_id", "horse_number"]].equals(ref[["race_id", "horse_number"]])
    cols = {c: bool(keys_equal and np.array_equal(te[c].to_numpy(), ref[c].to_numpy())) for c in ("f", "O", "log_q", "p", "p0", "r", "r0")}
    coef_equal = bool(np.array_equal([th[0], th[1], th0[0]], [ref.a.iloc[0], ref.b.iloc[0], ref.a0.iloc[0]]))
    # 規則: 前の年の学外の購入だけで選ぶ(第 6 回の select)。2026 は past-cycle-r6.json の chosen_by_year と照合する。
    oo = {TP: pd.read_parquet(RESEARCH / f"oos_{TP}.parquet").sort_values(["race_id", "horse_number"]).reset_index(drop=True)}
    pr = r6.prep(oo)
    st = r6._cand_stats(pr[TP], oo[TP].pay.to_numpy())
    idx = r6.select(pr[TP], st, year)
    cand = None if idx is None else dict(zip(("thr", "cap", "payout_adjust", "per_race"), r6.CANDS[idx]))
    chosen_ref = json.loads(RESULT.read_text())["time_points"][TP]["chosen_by_year"].get(str(year), "absent")
    coef = {"year": year, "a": float(th[0]), "b": float(th[1]), "a0": float(th0[0]),
            "a_repr": repr(float(th[0])), "b_repr": repr(float(th[1])), "a0_repr": repr(float(th0[0])),
            "rule_index": idx, "rule": cand, "train_rows": int(len(tr)), "train_years": [int(tr.year.min()), int(tr.year.max())],
            "rhat_params": r6.RHAT, "rhat_rounds": r6.RHAT_ROUNDS, "rhat_clip": [0.2, 5],
            "rhat_inputs": ["log_O", "rank_min", "field_n", "lead", "f", "p"], "rhat0_inputs": ["log_O", "rank_min", "field_n", "lead"],
            "rhat_sha256": sha(od / "rhat.txt"), "rhat0_sha256": sha(od / "rhat0.txt")}
    (od / "coef.json").write_text(json.dumps(coef, ensure_ascii=False, indent=1) + "\n")
    rep = {"year": year, "rows": int(len(te)), "keys_equal": bool(keys_equal), "columns_equal": cols, "coef_equal": coef_equal,
           "rule_equal": (chosen_ref == cand) if chosen_ref != "absent" else None, "rule": cand}
    rep["ok"] = bool(keys_equal and all(cols.values()) and coef_equal and rep["rule_equal"] is not False)
    (od / "coef.check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    require(rep["ok"], "COEF_MISMATCH")
    return rep


# ---------- manifest ----------
CODE = ["scripts/roi_loop/timed_v1/freeze.py", "scripts/roi_loop/timed/r6.py", "scripts/roi_loop/timed/fit.py",
        "scripts/roi_loop/past_r3.py", "scripts/roi_loop/old_period.py", "scripts/roi_loop/new_info_study.py",
        "scripts/roi_loop/past_cycle.py"]


def manifest(year: int) -> dict:
    od = out_dir(year)
    checks = {s: json.loads((od / f"f_{s}.check.json").read_text()) for s in SEEDS}
    coef = json.loads((od / "coef.check.json").read_text())
    require(all(c["ok"] for c in checks.values()) and coef["ok"], "CHECKS_NOT_OK")
    c = json.loads((od / "coef.json").read_text())
    # golden: 予測年の最初の 3 レースの各 seed の raw score・p・r̂・期待値(第 6 回の学外の行から)
    ref = pd.read_parquet(RESEARCH / f"oos_{TP}.parquet")
    ref = ref[ref.year == year].sort_values(["race_id", "horse_number"])
    races = ref.race_id.drop_duplicates().head(3).tolist()
    g = ref[ref.race_id.isin(races)]
    seeds = pd.concat([pd.read_parquet(TF.OUT_NW / f"f_{s}.parquet").rename(columns={"f": f"f{s}"}).set_index(["race_id", "horse_id"])
                       for s in SEEDS], axis=1)
    golden = []
    base_ = r6.base("nw")[["race_id", "horse_number", "horse_id"]]
    g = g.merge(base_, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    for row in g.itertuples():
        fs = seeds.loc[(row.race_id, row.horse_id)]
        golden.append({"race_id": row.race_id, "horse_number": int(row.horse_number),
                       "f_seeds": [repr(float(fs[f"f{s}"])) for s in SEEDS], "f": repr(float(row.f)), "O": float(row.O),
                       "p": repr(float(row.p)), "r": repr(float(row.r)), "ev": repr(float(row.p * row.O * row.r))})
    m = {"name": "timed-v1", "time_point": TP, "predict_year": year,
         "source": {"result": "docs/roi-loop-20261211/past-cycle-r6.json", "result_sha256": sha(RESULT),
                    "addendum_sha256": json.loads(RESULT.read_text())["addendum_sha256"]},
         "f": {"seeds": list(SEEDS), "feats": checks[SEEDS[0]]["feats"],
               "models": {s: {"path": f"f_{s}.txt", "sha256": checks[s]["model_sha256"], "best_iteration": checks[s]["best_iteration"]}
                          for s in SEEDS},
               "train": f"race_date < {year - 1}-01-01", "early_stop": f"{year - 1}", "table": str(TF.TABLE.relative_to(ROOT)),
               "category_codes": "past_r3.load の track_type・sex の cat.codes(表全体・LAST = 2026)"},
         "coef": c, "rule": c["rule"],
         "code_sha256": {p: sha(ROOT / p) for p in CODE},
         "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
         "tolerance": "bit 一致(np.array_equal)",
         "golden": golden}
    (od / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"manifest": str((od / "manifest.json").relative_to(ROOT)), "sha256": sha(od / "manifest.json"),
                      "rule": c["rule"], "golden_rows": len(golden)}, ensure_ascii=False))
    return m


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "f":
        fit_f(int(args[0]), int(args[1]) if len(args) > 1 else 2026)
    elif cmd == "coef":
        fit_coef(int(args[0]) if args else 2026)
    elif cmd == "manifest":
        manifest(int(args[0]) if args else 2026)
    else:
        raise SystemExit(__doc__)
