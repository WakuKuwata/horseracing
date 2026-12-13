"""forward-v1 の凍結物を作る(2026-12-12・利用者決定: 馬体重なしを主・ありを副)。

  training/.venv/bin/python scripts/roi_loop/forward/freeze.py train      # 主 5・副 5・F0 1 を学習して保存
  training/.venv/bin/python scripts/roi_loop/forward/freeze.py manifest   # forward-v1.json を書いて sha を出す

学習 race_date < 2025-11-09・早期停止 2025-11-09〜2026-11-08(設計書 1 節)。設定は new_info_study.PARAMS のまま。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

VERSION = "forward-v1"
OUT = C.ROOT / "artifacts/roi_loop/forward/v1"
MODELS = OUT / "models"
MANIFEST = C.ROOT / "docs/roi-loop-20261211/forward-v1.json"
VALID_START, VALID_END = pd.Timestamp("2025-11-09"), pd.Timestamp("2026-11-08")
SEEDS = (1, 2, 3, 4, 5)
NM = ["F1", "F1b", "F2", "F3", "F4"]
CATEGORICAL = ("venue_code", "track_type", "going", "race_class", "sex")
CODE_FILES = ["scripts/roi_loop/core.py", "scripts/roi_loop/new_info_study.py", "scripts/roi_loop/forward/freeze.py",
              "scripts/roi_loop/build_panel.py", "scripts/roi_loop/timed_odds.py",
              "scripts/jrdb_loop_probe197/common.py", "scripts/jrdb_loop_probe197/features_s.py",
              "scripts/jrdb_loop_probe197/features_b.py", "scripts/jrdb_loop_probe197/features_k.py"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arms(g: dict) -> dict[str, list[str]]:
    full = [c for p in NM for c in g[p]]
    return {"main": [c for c in full if c not in ("weight", "weight_diff")],  # 主: 当日馬体重なし
            "sub": full,                                                     # 副: 馬体重あり(記述だけ)
            "f0": list(g["F0"])}                                             # 主 A の基準


def train() -> None:
    h, g = N.load()
    d = h.race_date
    tr, va = (d < VALID_START).to_numpy(), ((d >= VALID_START) & (d <= VALID_END)).to_numpy()
    MODELS.mkdir(parents=True, exist_ok=True)
    for arm, feats in arms(g).items():
        for seed in (SEEDS if arm != "f0" else (1,)):
            N.PARAMS.update(seed=seed, num_threads=6)
            bst = N.fit_win(h, feats, tr, va)
            path = MODELS / f"{arm}_{seed}.txt"
            bst.save_model(str(path), num_iteration=bst.best_iteration)
            back = lgb.Booster(model_file=str(path))
            x = h.loc[va, feats]
            same = np.array_equal(back.predict(x, raw_score=True),
                                  bst.predict(x, raw_score=True, num_iteration=bst.best_iteration))
            st = N.race_bounds(h.loc[va, "race_id"].to_numpy())
            nll = float(N.race_loss_win(h.loc[va, "log_q"].to_numpy() + back.predict(x, raw_score=True), st,
                                        h.loc[va, "y_win"].to_numpy()).mean())
            meta = {"arm": arm, "seed": seed, "best_iteration": bst.best_iteration, "valid_race_nll": nll,
                    "reload_bit_equal": bool(same), "n_train_rows": int(tr.sum()), "n_valid_rows": int(va.sum())}
            (MODELS / f"{arm}_{seed}.json").write_text(json.dumps(meta, indent=1))
            print(meta, flush=True)


def category_maps() -> dict[str, list[str]]:
    """load() の cat.codes と同じ対応(辞書順)。1 日分で作り直すと番号がずれるので固定する。"""
    h, _ex, _races = C.load_panel(timed=True)
    h = h[(h.race_date <= C.V_END) & (h.race_date >= C.D_START)]
    h = h[h.odds > 0]
    n_all = h.groupby("race_id").horse_id.transform("size")
    wins = (h.win_payout > 0).groupby(h.race_id).transform("sum")
    h = h[(wins >= 1) & (n_all >= 5)]
    coded, _g = N.load()
    key = ["race_id", "horse_id"]
    out = {}
    for c in CATEGORICAL:
        cats = sorted(h[c].dropna().unique().tolist())
        m = h[key + [c]].merge(coded[key + [c]].rename(columns={c: "code"}), on=key)
        mapped = m[c].map({v: i for i, v in enumerate(cats)}).fillna(-1).astype(int)
        assert (mapped.to_numpy() == m.code.to_numpy()).all(), f"CATEGORY_MAP_MISMATCH:{c}"
        out[c] = cats
    return out


def manifest() -> None:
    h, g = N.load()
    feats = arms(g)
    models = {}
    for p in sorted(MODELS.glob("*.txt")):
        meta = json.loads(p.with_suffix(".json").read_text())
        assert meta["reload_bit_equal"], p.name
        models[p.stem] = {"file": str(p.relative_to(C.ROOT)), "sha256": sha(p), **meta}
    inputs = sorted({*C.PANEL.glob("*.parquet"), N.FEAT / "S.parquet", N.FEAT / "B.parquet"})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    design = C.ROOT / "docs/roi-loop-20261211/forward-record-design.md"
    doc = {
        "version": VERSION,
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"),
        "decided_by_user": "2026-12-12「その形で凍結」: 馬体重なしを主・馬体重ありを副(判定に使わない)",
        "design_doc": {"file": str(design.relative_to(C.ROOT)), "sha256": sha(design)},
        "rule": {
            "correction": "確定市場オフセットの条件付きロジット LightGBM(new_info_study.fit_win・PARAMS)の raw score",
            "main": "seed 1〜5 の main_*.txt の raw score の平均 f̄。p = softmax(log q_TYB + f̄)(q は判断に使う TYB 版の出走全馬で 1/odds を正規化)。p × TYB 単勝オッズ > 1.0 を単勝 100 円",
            "sub": "同じ手順で sub_*.txt(当日馬体重あり・TYB 位置 89 体重/92 増減)。判定に使わない。主と同じレース・同じ TYB 版で並べて記述だけ",
            "f0": "f0_1.txt。主 A の基準(確定市場 × f0 と確定市場 × f̄ の対数損失差)",
            "inference": "q = (1/odds) をそのレース・その版の出走全馬で割って正規化(確定市場は確定単勝オッズ、判断は TYB 単勝オッズ)。各モデルは保存した全木で raw_score を出し、5 本の raw score を平均してから softmax。期待値は float64 で p × オッズを計算し、厳密に > 1.0",
            "sub_weight": "副の体重は判断に使った TYB 版の位置 89(体重)・92(増減)の値そのもの。空白・数字でない値は NaN のまま渡す(補完しない)。学習は DB の確定体重(増減 9.6% 欠損は NaN)。日々 TYB 体重と DB 確定体重の不一致の件数を記述として残すが、主副の成績を見て扱いを変えない。副の体重が欠けても主の対象レースは外さない",
            "timing": "TYB 単勝オッズ。発走 3〜30 分前に受け取った版のうち、レースごとに最初の全頭そろいの版。買い目は 1 回だけ確定し取消で計算し直さない",
            "settle": "公式単勝払戻。TYB の後の取消・除外は分子分母から外す。予測の採点では同着の勝ち馬に均等配分",
            "exclusions": ["KYI が前日配信の版でない日は全体を除外", "SED・血統が lag 7 に間に合っていない日は除外",
                           "TYB なし・窓外・全頭そろわないレースは除外", "公式払戻なしは除外", "除外の件数と理由は必ず報告"],
            "judgement": {
                "order": "主 A に通ったときだけ主 B を有効判定(固定順序)。主 B の無益中止は主 A と関係なく効く",
                "A": "1,500 レースで確定市場 × f̄ − 確定市場 × F0 の 1 レースあたり対数損失差。開催日の復元抽出 95% 区間の上限 < 0 で合格。点推定が −0.002 より悪く上限 ≥ 0 なら記録を止める",
                "B": "TYB・期待値 > 1.0・単勝 100 円の回収率。1,500/3,000/4,500 点で 95% 区間上限 < 100% なら無益中止。有効判定は 4,500 点の 1 回だけ: 片側 p < 0.05 かつ上位 10 件を除いた回収率 > 100%",
                "A_detail": "差 = 確定市場 × f̄ の勝ち馬の負の対数尤度 − 確定市場 × F0 のそれ(負なら f̄ が良い)。レースごとに出して単純平均。区間は開催日ブロックの復元抽出 2,000 回のパーセンタイル。対象は記録開始日以降で TYB の有無によらず全レース(除外規則は適用)。1,500 レースに達した開催日の全レースまで含めて判定",
                "B_detail": "点 = 買った馬 1 頭。同じレースで複数頭買えば全部数える。返還は数えない。区間は開催日ブロックの復元抽出 2,000 回。片側 p は回収率を 100% に中心化した開催日ブロックの復元抽出。各チェックポイントは点数がその値に達した開催日の全点まで含める。記録開始から全点を通算(A の期間も含む)。A に通らなければ B の有効判定はしないが、B の数字と無益中止は報告する",
                "sub_reporting": "副は 2026-12-12 に利用者が追加した探索的な並走(きっかけは既読 V での事後比較: seed 4 本平均の直前回収率 あり 113.0% / なし 104.7%・予測差 −0.0007 で有意でない)。既読 V の成績は前向きの成績に足さない。毎週の報告と各チェックポイントで、結果によらず主と同じ表(全対象の回収率・区間・点数・的中数・上位 10 件を除いた回収率・対数損失差)を必ず並べる。良い期間・指標・部分集団だけを選ばない。副の欠測・停止も報告。副の結果で主の規則・判定・中止を変えない。副を主にするなら forward-v2 として新たに登録し、それまでの記録は通算しない",
            },
            "refit": "毎年 11 月第 2 週に 1 年ずらして同じ手順で学び直す。正式 SED が学習の終わりまで届いてから。失敗時は旧版継続(台帳に記録)",
        },
        "training": {"train": "race_date < 2025-11-09(2010-01-01 から)", "early_stopping": "2025-11-09〜2026-11-08",
                     "params": {k: v for k, v in N.PARAMS.items() if k not in ("seed", "num_threads")},
                     "num_boost_round_max": 3000, "early_stopping_rounds": 100,
                     "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "features": {arm: {"columns": cols, "dtypes": {c: str(h[c].dtype) for c in cols}} for arm, cols in feats.items()},
        "missing": "欠損は NaN のまま LightGBM に渡す(学習と同じ)",
        "category_maps": category_maps(),
        "models": models,
        "inputs": {str(p.relative_to(C.ROOT)): sha(p) for p in inputs},
        "code": {"git_head": head, "note": "作業ツリーは未コミット。下の各ファイルの sha256 で固定",
                 "files": {f: sha(C.ROOT / f) for f in CODE_FILES if (C.ROOT / f).exists()}},
    }
    snap = OUT / "code"
    snap.mkdir(parents=True, exist_ok=True)
    for f in CODE_FILES:
        if (C.ROOT / f).exists():
            (snap / f.replace("/", "__")).write_bytes((C.ROOT / f).read_bytes())
    doc["code"]["snapshot_dir"] = str(snap.relative_to(C.ROOT))
    va = ((h.race_date >= VALID_START) & (h.race_date <= VALID_END)).to_numpy()
    gold = h.loc[va, ["race_id", "horse_id"]].iloc[:3000].copy()
    for name in models:
        arm = name.split("_")[0]
        gold[name] = lgb.Booster(model_file=str(MODELS / f"{name}.txt")).predict(
            h.loc[va, feats[arm]].iloc[:3000], raw_score=True)
    gp = OUT / "golden_raw_scores.parquet"
    gold.to_parquet(gp, index=False)
    doc["golden"] = {"file": str(gp.relative_to(C.ROOT)), "sha256": sha(gp),
                     "note": "早期停止期間の先頭 3,000 頭に対する各モデルの raw score。日次の経路はこれと一致させる"}
    doc["evidence_note"] = "git のコミット日時は書き換えられるので、時刻の証明は GitHub が push を受け取った記録(リモートのブランチ履歴)に頼る。凍結後の訂正は上書きせず forward-v1 の訂正として追記する"
    MANIFEST.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"manifest_sha256": sha(MANIFEST), "models": {k: v["sha256"][:12] for k, v in models.items()}}, indent=1))


if __name__ == "__main__":
    {"train": train, "manifest": manifest}[sys.argv[1]]()
