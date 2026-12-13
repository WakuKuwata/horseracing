"""limited-v1 の学習と凍結(第 3 回の折りと同じ規則・予測年 2026)。

  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/freeze.py train 1   # seed ごと(開催日は 1 本ずつ)
  training/.venv/bin/python scripts/roi_loop/limited/freeze.py manifest            # limited-v1.json と golden を書く

学習 race_date < 2025-01-01(1999 年から)・早期停止 2025 年・設定は new_info_study.PARAMS(seed と num_threads だけ変える)。
past_r3.py・old_period.py は第 3 回の追補で固定したので編集しない(表の場所と終わりの年だけ差し替える)。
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402
import table as T  # noqa: E402  (同じフォルダ)

VERSION = "limited-v1"
YEAR = 2026
OUT = O.ROOT / "artifacts/roi_loop/limited/v1"
MODELS = OUT / "models"
MANIFEST = O.ROOT / "docs/roi-loop-20261211/limited-v1.json"
SEEDS = (1, 2, 3, 4, 5)
CODE = ["scripts/roi_loop/limited/table.py", "scripts/roi_loop/limited/freeze.py", "scripts/roi_loop/limited/live.py", "scripts/roi_loop/past_r3.py",
        "scripts/roi_loop/old_period.py", "scripts/roi_loop/new_info_study.py", "scripts/roi_loop/past_cycle.py",
        "scripts/roi_loop/forward/daily.py", "scripts/jrdb_loop_probe197/common.py",
        "scripts/jrdb_loop_probe197/features_s.py", "scripts/jrdb_loop_probe197/features_b.py",
        "scripts/jrdb_loop_probe197/features_k.py"]
DATA = ["horses.parquet", "S_1999.parquet", "B_1999.parquet", "base_1999.parquet", "parity.json", "ukc_pedigree_1999.parquet"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load() -> tuple[pd.DataFrame, list[str], dict]:
    O.OUT, R.LAST = T.OUT, YEAR - 1
    raw = pd.read_parquet(T.OUT / "horses.parquet", columns=["track_type", "sex"])
    h, feats = R.load()
    # past_r3.load の cat.codes と同じ符号表(学習表に現れた値の並び)
    maps = {c: {str(v): i for i, v in enumerate(pd.Series(raw[c].dropna().unique()).sort_values())} for c in ("track_type", "sex")}
    return h, feats, maps


def train(seed: int) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, feats, _ = load()
    d = h.race_date
    tr = (d < pd.Timestamp(f"{YEAR - 1}-01-01")).to_numpy()
    va = ((d >= pd.Timestamp(f"{YEAR - 1}-01-01")) & (d <= pd.Timestamp(f"{YEAR - 1}-12-31"))).to_numpy()
    bst = N.fit_win(h, feats, tr, va)
    MODELS.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(MODELS / f"limited_{seed}.txt"), num_iteration=bst.best_iteration)
    info = {"seed": seed, "train_rows": int(tr.sum()), "valid_rows": int(va.sum()), "rounds": int(bst.best_iteration),
            "feats": feats, "at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    (MODELS / f"limited_{seed}.json").write_text(json.dumps(info, ensure_ascii=False))
    print(json.dumps({k: v for k, v in info.items() if k != "feats"}), flush=True)


def manifest() -> None:
    import lightgbm as lgb
    h, feats, maps = load()
    infos = [json.loads((MODELS / f"limited_{s}.json").read_text()) for s in SEEDS]
    O.P.require(all(i["feats"] == feats for i in infos), "FEATS_DIFFER")
    # 符号表の確認: past_r3.load の符号と表から作った符号表が同じ
    raw = pd.read_parquet(T.OUT / "horses.parquet", columns=["race_id", "horse_id", "track_type", "sex"])
    chk = h[["race_id", "horse_id", "track_type", "sex"]].merge(raw, on=["race_id", "horse_id"], suffixes=("", "_raw"))
    for c in ("track_type", "sex"):
        mapped = chk[c + "_raw"].astype("string").map(lambda v: maps[c].get(v, -1) if v is not pd.NA else -1)
        O.P.require((mapped.to_numpy() == chk[c].to_numpy()).all(), f"CATEGORY_MAP_MISMATCH:{c}")
    g = h[h.race_date >= "2025-12-01"].head(2000)
    gold = g[["race_id", "horse_id"]].copy()
    for s in SEEDS:
        b = lgb.Booster(model_file=str(MODELS / f"limited_{s}.txt"))
        gold[f"raw_{s}"] = b.predict(g[feats], raw_score=True)
    gold.to_parquet(OUT / "golden_raw_scores.parquet", index=False)
    g[["race_id", "horse_id"] + feats].to_parquet(OUT / "golden_x.parquet", index=False)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=O.ROOT).stdout.strip()
    m = {
        "version": VERSION, "predict_year": YEAR, "decided_by_user": "2026-12-13「A で進める」(限定運用の参考表示)",
        "evidence": "docs/roi-loop-20261211/past-cycle-r3.json(ADOPT_LIMITED)",
        "spec": "specs/207-limited-display/spec.md",
        "training": {"train": f"1999-01-01 ≤ race_date < {YEAR - 1}-01-01", "early_stopping": f"{YEAR - 1} 年",
                     "params": {k: v for k, v in N.PARAMS.items() if k not in ("seed", "num_threads")},
                     "folds_rule": "第 3 回と同じ(Y−2 年末まで学習・Y−1 年で早期停止・Y 年を予測)",
                     "seeds": [{k: i[k] for k in ("seed", "train_rows", "valid_rows", "rounds")} for i in infos]},
        "features": {"columns": feats, "dtypes": {c: str(h[c].dtype) for c in feats}},
        "category_maps": maps,
        "models": {f"limited_{s}.txt": sha(MODELS / f"limited_{s}.txt") for s in SEEDS},
        "golden_sha256": sha(OUT / "golden_raw_scores.parquet"), "golden_x_sha256": sha(OUT / "golden_x.parquet"),
        "data": {f: sha(T.OUT / f) for f in DATA},
        "code": {"git_head": head, "files": {f: sha(O.ROOT / f) for f in CODE}},
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"),
    }
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    print("manifest", sha(MANIFEST))


RUNTIME = ["docs/roi-loop-20261211/limited-v1.json",
           *[f"artifacts/roi_loop/limited/v1/models/limited_{s}.txt" for s in SEEDS],
           "artifacts/roi_loop/limited/v1/golden_raw_scores.parquet", "artifacts/roi_loop/limited/v1/golden_x.parquet",
           "artifacts/roi_loop/limited/table/base_1999.parquet", "artifacts/roi_loop/limited/table/horses.parquet",
           "artifacts/roi_loop/limited/table/ukc_pedigree_1999.parquet",
           "scripts/roi_loop/limited/live.py", "scripts/roi_loop/limited/run.py", "scripts/roi_loop/limited/table.py",
           "scripts/roi_loop/forward/daily.py", "scripts/roi_loop/forward/decide.py", "scripts/roi_loop/forward/settle.py",
           "scripts/jrdb_loop_probe197/common.py", "scripts/jrdb_loop_probe197/features_s.py",
           "scripts/jrdb_loop_probe197/features_b.py", "scripts/jrdb_loop_probe197/features_k.py"]


def lock() -> None:
    """実行時に照合する期待 sha(run.py の integrity が読む)。表示開始の前に台帳へ push する。"""
    import run as RN
    import live as LV
    # 実際に読み込まれるリポジトリ内のモジュールを全部固定する(特徴の生成が使う関数の変更も検出する)
    LV.main_features(dt.date(2025, 12, 28), cut_history=dt.date(2025, 1, 1))
    LV.history_for(dt.date(2025, 12, 28), table_end=dt.date(2025, 10, 31))
    RN.read_version  # noqa: B018
    import settle  # noqa: F401
    loaded = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.is_relative_to(O.ROOT) and ".venv" not in p.parts and "site-packages" not in p.parts and p.suffix == ".py":
            loaded.add(str(p.relative_to(O.ROOT)))
    files = sorted(set(RUNTIME) | loaded)
    out = {"version": VERSION, "files": {f: sha(O.ROOT / f) for f in files}, "stop_rule": "整合だけ(前向きの結果では止めない)",
           "record_from": RN.RECORD_FROM.isoformat(), "min_field": RN.MIN_FIELD,
           "written_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    p = Path(__file__).resolve().parent / "lock.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("lock", sha(p))


if __name__ == "__main__":
    {"train": lambda: train(int(sys.argv[2])), "manifest": manifest, "lock": lock}[sys.argv[1]]()
