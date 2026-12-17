"""2019 年以降にモデルの優位が落ちたかの診断(docs/roi-loop-20261211/edge19-prereg.json)。1 回だけ。回収率は計算しない。

  training/.venv/bin/python scripts/roi_loop/winplace/edge19.py dry   # 既知の年(2003〜2010 と 2011〜2018)での試運転
  training/.venv/bin/python scripts/roi_loop/winplace/edge19.py run   # 1 回だけ
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r7  # noqa: E402

PREREG, RESULT = r7.DOC / "edge19-prereg.json", r7.DOC / "edge19.json"
LINE = -0.010
CODE = ["scripts/roi_loop/winplace/edge19.py", "scripts/roi_loop/winplace/r7.py", "scripts/roi_loop/winplace/frames.py", "scripts/roi_loop/winplace/dev.py"]


def gains(o: pd.DataFrame) -> pd.DataFrame:
    """レースごとの上積み = 対数損失(M00) − 対数損失(M1)。確率はレースの中で合計 1 に直す。同着は半分ずつ。"""
    hit = ((o.st_win == "valid") & (o.res_win > 0)).astype(float)
    k = hit.groupby(o.race_id).transform("sum")
    r7.need((k >= 1).all(), "RACE_WITHOUT_WINNER")
    ln = {m: np.log(o[f"{m}_p_win"] / o.groupby("race_id")[f"{m}_p_win"].transform("sum")) for m in ("M00", "M1")}
    g = (hit / k * (ln["M1"] - ln["M00"])).groupby(o.race_id).sum()
    return o.groupby("race_id")[["race_date", "year"]].first().assign(gain=g)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """年ごとの平均を 1 つの値とみなし、後期 b − 前期 a の差と Welch の 95% 区間。"""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d, h = b.mean() - a.mean(), stats.t.ppf(0.975, df) * se
    return {"early": float(a.mean()), "late": float(b.mean()), "diff": float(d), "lo": float(d - h), "hi": float(d + h), "se": float(se), "df": float(df)}


def read(c: dict) -> str:
    return "DECLINED" if c["hi"] < LINE else "NO_LARGE_DECLINE" if c["lo"] > LINE else "UNCLEAR"


def bought(o: pd.DataFrame, years: range, seed: int = 5) -> dict:
    """第 7 回の規則が買った馬(有効な券)の、的中の確率の合計と実際の的中数。比の区間は開催日の再標本化。"""
    m = r7.masks(o)["plan"] & (o.st_win == "valid").to_numpy() & o.year.isin(list(years)).to_numpy()
    d = o[m].assign(hit=(o.res_win[m] > 0) * 1.0).groupby("race_date")[["M1_p_win", "hit"]].sum().to_numpy()
    w = np.random.default_rng(seed).multinomial(len(d), np.full(len(d), 1 / len(d)), 5000) @ d
    r = w[:, 1] / w[:, 0]
    return {"bets": int(m.sum()), "expected_hits": float(d[:, 0].sum()), "hits": int(d[:, 1].sum()), "actual_over_expected": float(d[:, 1].sum() / d[:, 0].sum()),
            "ci95": [float(x) for x in np.quantile(r, [0.025, 0.975])]}


def compute(early: range, late: range, last: int) -> dict:
    o = r7.results(pd.read_parquet(r7.OUT / "pred.parquet"))
    o = o[o.year <= last].reset_index(drop=True)
    g = gains(o[o.year.between(early[0], late[-1])].reset_index(drop=True))
    by = g.groupby("year").gain.mean()
    c = compare(by.loc[list(early)].to_numpy(), by.loc[list(late)].to_numpy())
    days = g.groupby("year").apply(lambda x: x.groupby("race_date").gain.mean().std(ddof=1) / np.sqrt(x.race_date.nunique()), include_groups=False)
    return {"main": c | {"reading": read(c), "late_over_early": c["late"] / c["early"]}, "by_year": {int(y): float(v) for y, v in by.items()},
            "by_year_se": {int(y): float(v) for y, v in days.items()}, "bought": {"early": bought(o, early), "late": bought(o, late)}}


def run() -> None:
    r7.need(not RESULT.exists(), "ALREADY_RUN")
    p = json.loads(PREREG.read_text())
    r7.need(any(x.get("kind") == "edge19_prereg" and x.get("prereg_sha256") == r7.sha(PREREG) for x in r7.ledger()), "NOT_REGISTERED")
    r7.need(set(p["code_sha256"]) == set(CODE), "MANIFEST")
    for f, s in (p["code_sha256"] | p["data_sha256"]).items():
        r7.need(r7.sha(r7.ROOT / f) == s, f"CHANGED:{f}")
    out = {"prereg_sha256": r7.sha(PREREG)} | compute(range(2011, 2019), range(2019, 2026), 2025)
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    r7.R.configure()
    r7.W.TPS = (r7.R.TP,)
    if sys.argv[1] == "dry":
        print(json.dumps(compute(range(2003, 2011), range(2011, 2019), 2018), indent=1))
    else:
        run()
