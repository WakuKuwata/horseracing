"""limited-v1 の学習と凍結(第 3 回の折りと同じ規則)。年は予測年(既定 2026)。年ごとの場所は years.py。

  nice -n 19 training/.venv/bin/python scripts/roi_loop/limited/freeze.py train 1 [年] [--root 置き場]   # seed ごと(開催日は 1 本ずつ)
  training/.venv/bin/python scripts/roi_loop/limited/freeze.py manifest [年] [--root 置き場]            # manifest と golden を書く
  training/.venv/bin/python scripts/roi_loop/limited/freeze.py lock                                     # 本番の lock(years.ACTIVE の年)

予測年 Y: 学習 race_date < (Y−1)-01-01(1999 年から)・早期停止 Y−1 年・設定は new_info_study.PARAMS(seed と num_threads だけ変える)。
past_r3.py・old_period.py は第 3 回の追補で固定したので編集しない(表の場所と終わりの年だけ差し替える)。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import new_info_study as N  # noqa: E402
import old_period as O  # noqa: E402
import past_r3 as R  # noqa: E402
import flow as FL  # noqa: E402
import more as MR  # noqa: E402
import entry as EN  # noqa: E402
import reading as RD  # noqa: E402
import years as Y  # noqa: E402

VERSION = "limited-v1"
SEEDS = (1, 2, 3, 4, 5)
DECIDED = {2026: "2026-12-13「A で進める」(限定運用の参考表示)・2026-12-24「準備して入れてよい」(第 19 回で合格した形へ・specs/246)",
           2027: "2026-12-14「年替わりから始める」(第 3 回の規則どおり毎年作り直す・採否は変えない)"}
CODE = ["scripts/roi_loop/limited/table.py", "scripts/roi_loop/limited/freeze.py", "scripts/roi_loop/limited/live.py", "scripts/roi_loop/past_r3.py",
        "scripts/roi_loop/limited/flow.py", "scripts/roi_loop/info_screen/srb.py", "scripts/roi_loop/limited/more.py", "scripts/roi_loop/info_screen/cyb.py", "scripts/roi_loop/limited/entry.py", "scripts/roi_loop/info_screen/cond.py", "scripts/roi_loop/limited/reading.py", "scripts/roi_loop/info_screen/reads.py", "scripts/roi_loop/old_period.py", "scripts/roi_loop/new_info_study.py", "scripts/roi_loop/past_cycle.py",
        "scripts/roi_loop/forward/daily.py", "scripts/jrdb_loop_probe197/common.py",
        "scripts/jrdb_loop_probe197/features_s.py", "scripts/jrdb_loop_probe197/features_b.py",
        "scripts/jrdb_loop_probe197/features_k.py"]
DATA = ["horses.parquet", "S_1999.parquet", "B_1999.parquet", "base_1999.parquet", "parity.json", "ukc_pedigree_1999.parquet"]


def _data(b: Y.Bundle) -> list[str]:
    """manifest に sha を残す表のファイル。照合の記録は 2026 年の束が parity.json、それ以降は parity_prev.json。"""
    return [f if f != "parity.json" or b.year == Y.FIRST else "parity_prev.json" for f in DATA]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(b: Y.Bundle | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    b = b or Y.staged(Y.FIRST)
    O.OUT, R.LAST = b.table, b.year - 1
    raw = pd.read_parquet(b.table / "horses.parquet", columns=["track_type", "sex"])
    h, feats = R.load()
    if FL.on(b):  # 過去走の流れの 18 列(specs/233)。それより前の年の束は今のまま
        h, feats = pd.concat([h, FL.table_columns(h, b)], axis=1), feats + FL.COLS
    if MR.on(b):  # 調教分析の 16 列(specs/234)。文章の分は木に入れず、点数の後に足す
        h, feats = pd.concat([h, MR.table_columns(h, b)], axis=1), feats + MR.CYB
    if EN.on(b):  # 出走条件と、市場の見込みとの差の実績の 45 列(specs/239)
        h, feats = pd.concat([h, EN.table_columns(h, b)], axis=1), feats + EN.COLS
    # past_r3.load の cat.codes と同じ符号表(学習表に現れた値の並び)
    maps = {c: {str(v): i for i, v in enumerate(pd.Series(raw[c].dropna().unique()).sort_values())} for c in ("track_type", "sex")}
    return h, feats, maps


def train(seed: int, b: Y.Bundle | None = None) -> None:
    b = b or Y.staged(Y.FIRST)
    N.PARAMS.update(seed=seed, num_threads=3)
    h, feats, _ = load(b)
    d = h.race_date
    year = b.year
    tr = (d < pd.Timestamp(f"{year - 1}-01-01")).to_numpy()
    va = ((d >= pd.Timestamp(f"{year - 1}-01-01")) & (d <= pd.Timestamp(f"{year - 1}-12-31"))).to_numpy()
    bst = N.fit_win(h, feats, tr, va)
    MODELS = b.models
    MODELS.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(MODELS / f"limited_{seed}.txt"), num_iteration=bst.best_iteration)
    info = {"seed": seed, "train_rows": int(tr.sum()), "valid_rows": int(va.sum()), "rounds": int(bst.best_iteration),
            "feats": feats, "at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    (MODELS / f"limited_{seed}.json").write_text(json.dumps(info, ensure_ascii=False))
    print(json.dumps({k: v for k, v in info.items() if k != "feats"}), flush=True)


def manifest(b: Y.Bundle | None = None) -> None:
    import lightgbm as lgb
    b = b or Y.staged(Y.FIRST)
    YEAR, OUT, MODELS, MANIFEST = b.year, b.out, b.models, b.manifest
    h, feats, maps = load(b)
    infos = [json.loads((MODELS / f"limited_{s}.json").read_text()) for s in SEEDS]
    O.P.require(all(i["feats"] == feats for i in infos), "FEATS_DIFFER")
    # 符号表の確認: past_r3.load の符号と表から作った符号表が同じ
    raw = pd.read_parquet(b.table / "horses.parquet", columns=["race_id", "horse_id", "track_type", "sex"])
    chk = h[["race_id", "horse_id", "track_type", "sex"]].merge(raw, on=["race_id", "horse_id"], suffixes=("", "_raw"))
    for c in ("track_type", "sex"):
        mapped = chk[c + "_raw"].astype("string").map(lambda v: maps[c].get(v, -1) if v is not pd.NA else -1)
        O.P.require((mapped.to_numpy() == chk[c].to_numpy()).all(), f"CATEGORY_MAP_MISMATCH:{c}")
    g = h[h.race_date >= f"{YEAR - 1}-12-01"].head(2000)
    gold = g[["race_id", "horse_id"]].copy()
    for s in SEEDS:
        bst = lgb.Booster(model_file=str(MODELS / f"limited_{s}.txt"))
        gold[f"raw_{s}"] = bst.predict(g[feats], raw_score=True)
    gold.to_parquet(OUT / "golden_raw_scores.parquet", index=False)
    g[["race_id", "horse_id"] + feats].to_parquet(OUT / "golden_x.parquet", index=False)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=O.ROOT).stdout.strip()
    m = {
        "version": VERSION, "predict_year": YEAR, "decided_by_user": DECIDED[YEAR],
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
        "data": {f: sha(b.table / f) for f in _data(b)},
        "code": {"git_head": head, "files": {f: sha(O.ROOT / f) for f in CODE}},
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"),
    }
    if FL.on(b):
        m["flow"] = FL.seal(b)
    if MR.on(b):
        m["more"] = MR.seal(b)
    if EN.on(b):
        m["entry"] = EN.seal(b)
    if RD.on(b):  # 過去走 8 走を 1 走ずつ読む点数(specs/240)。木には入れず、点数の後に足す
        m["reading"] = RD.seal(b)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    print("manifest", sha(MANIFEST))


RUNTIME = [*[str(p.relative_to(O.ROOT)) for y in Y.ACTIVE for p in Y.for_year(y).runtime_files()],
           "scripts/roi_loop/limited/years.py", "scripts/roi_loop/limited/live.py", "scripts/roi_loop/limited/run.py", "scripts/roi_loop/limited/table.py",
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
    import years  # noqa: F401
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


def _bundle(argv: list[str]) -> Y.Bundle:
    year = int(argv[0]) if argv and argv[0].isdigit() else Y.FIRST
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else Y.ROOT
    return Y.staged(year, root)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(int(sys.argv[2]), _bundle(sys.argv[3:]))
    elif cmd == "manifest":
        manifest(_bundle(sys.argv[2:]))
    else:
        {"lock": lock}[cmd]()
