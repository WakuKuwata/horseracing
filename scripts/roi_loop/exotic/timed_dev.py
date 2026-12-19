"""時点ごとの組合せの開発判定(docs/roi-loop-20261211/exotic-timed-design-20261219.md・事前登録 exotic-timed-dev-prereg.json)。

  training/.venv/bin/python scripts/roi_loop/exotic/timed_dev.py judge   # 1 回だけ: 10 時・30 分前それぞれの入れ子・最終の 1 案・条件

式・案の候補・入れ子・条件は exotic-dev-v1(dev.py)と同じ。違うのは次の 2 点だけ。
- 選ぶ範囲を時点ごとにする(10 時の 144 案・30 分前の 144 案から、それぞれ 1 案)。
- 選ぶ基準の z は、後の採点の誤り率 0.05/90 を 2 案で割った 0.05/180 の片側。
2019 年以降の行は読まない(候補の表は 2018 年までしかない)。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402

DOC = D.DOC
PREREG = DOC / "exotic-timed-dev-prereg.json"
RESULT = DOC / "exotic-timed-dev-results.json"
TPS = ("t10", "tyb")
ALPHA_ROUND, N_PLANS = 0.05 / 90, 2
Z_T = NormalDist().inv_cdf(1 - ALPHA_ROUND / N_PLANS)
CODE = ["scripts/roi_loop/exotic/timed_dev.py", "scripts/roi_loop/exotic/dev.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip(b: dict) -> dict:
    return {k: v for k, v in b.items() if k != "days"}


def judge_tp(tp: str) -> dict:
    keep = dict(D.BASES)
    D.BASES = {tp: keep[tp]}
    try:
        bk = D.books()
    finally:
        D.BASES = keep
    nested, picks = [], {}
    for y in D.NESTED:
        i = D.choose(bk, range(D.DEV.start, y))
        D.need(i is not None, f"NO_PLAN:{tp}:{y}")
        picks[y] = strip(bk[i])
        nested.append(bk[i]["days"][bk[i]["days"].year == y])
    nest = D.summary(pd.concat(nested))
    f = D.choose(bk, D.DEV)
    D.need(f is not None, f"NO_PLAN:{tp}:final")
    fs = D.summary(bk[f]["days"])
    per_year_days = fs["days"] / len(D.DEV)
    se_score = fs["se"] * math.sqrt(fs["days"] / (per_year_days * D.SCORE_YEARS))
    need_roi = 1 + Z_T * se_score
    cond = {
        "1_nested_lower95_gt_1": nest["lower95"] > 1,
        "2_nested_years_gt_1_at_least_4": sum(v > 1 for v in nest["by_year"].values()) >= 4,
        "3_nested_top10_zeroed_gt_1": nest["roi_top10_zeroed"] > 1,
        "4_nested_realized_over_expected_in_range": 0.85 <= nest["realized_over_expected"] <= 1.15,
        "5_final_dev_roi_ge_needed": fs["roi"] >= need_roi,
    }
    return {"nested_picks": picks, "nested": nest, "final_plan": strip(bk[f]), "final_dev": fs,
            "scoring_needed_roi": need_roi, "conditions": cond, "go_to_scoring": all(cond.values())}


def judge() -> None:
    D.need(not RESULT.exists(), "ALREADY_JUDGED")
    reg = json.loads(PREREG.read_text())
    for p, v in reg["code_sha256"].items():
        D.need(sha(D.ROOT / p) == v, f"CHANGED:{p}")
    D.Z_SELECT = Z_T  # choose() が読む選ぶ基準の z
    res = {"prereg_sha256": sha(PREREG), "z_select": Z_T, "by_time_point": {tp: judge_tp(tp) for tp in TPS}}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps({tp: {k: r[k] for k in ("nested", "final_plan", "final_dev", "scoring_needed_roi", "conditions",
                                             "go_to_scoring")} for tp, r in res["by_time_point"].items()},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    {"judge": judge}[sys.argv[1]]()
