"""持ち越し(market_carry)の候補 direct の採点の後の点検(採否には使わない)。土台の上・2020〜25 年・重みは半期ごとにそれより前だけで決める。

- odds:食い違いの代わりに、過去の確定オッズの確率(対数・レースの中で平均 0)だけを同じ形の 4 列にして足す。
  results:食い違いの代わりに、過去の着順の残差(勝ち 1・負け 0 − 予測)を同じ形で足す。これらで同じ改善になるなら「食い違い」の手柄ではない。
- over_odds:odds の 4 列を先に入れた上に、食い違いの 4 列を足した分。
- only / without:4 列のうち 馬(2 列)・騎手・調教師 だけ、またはそれを除いた形。
- on_weight:馬体重入りの形(v37)の上に足したとき。
- market:1 着の確率を動かした分を、10 時と確定のオッズに足して上積みがあるか。

    live/.venv/bin/python -m scripts.stable_base2007.carry_after --output artifacts/stable-base2007/market-carry/after-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import body_weight as W
from . import carry_measure as CM
from . import flow_measure as F
from . import market_carry as C
from . import place_stage as P
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM


def instead(data, value):
    """The same four columns made from another per-run value."""
    with patch.object(C, "gap", lambda *_: value):
        return C.features(data, np.ones(len(data)))


def run(output):
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    learn = data.half.isin(CM.ALL).to_numpy()
    rows = data.loc[learn].reset_index(drop=True)
    own = rows.half.isin(CM.HALVES).to_numpy()
    t = rows.loc[own].reset_index(drop=True)
    v = F.values(rows, "", CM.ALL, {"base": M.home("base"), "today": W.HOME / "today"}, WM.text(rows))
    odds = C.prices(data)
    share = -np.log(odds)
    share = share - pd.Series(share).groupby(data.race_id.to_numpy()).transform("mean").to_numpy()
    result = (data.win - data.win_probability).to_numpy(float)
    x = {k: f.fillna(0).to_numpy(float)[learn] for k, f in (
        ("gap", C.features(data, odds)), ("odds", instead(data, share)), ("results", instead(data, result)))}

    def moved(columns, base="base"):
        w = CM.weights(rows, v[base], columns, CM.HALVES)
        return CM.add(t, v[base][own], columns[own], w)

    jobs = {"gap": x["gap"], "odds": x["odds"], "results": x["results"], "gap_and_odds": np.hstack([x["odds"], x["gap"]]),
            **{f"only_{k}": x["gap"][:, i] for k, i in (("horse", [0, 1]), ("jockey", [2]), ("trainer", [3]))},
            **{f"without_{k}": x["gap"][:, i] for k, i in (("horse", [2, 3]), ("jockey", [0, 1, 3]), ("trainer", [0, 1, 2]))}}
    with ThreadPoolExecutor(3) as pool:
        out = dict(zip(jobs, pool.map(moved, jobs.values()), strict=True))
    out["on_weight"] = moved(x["gap"], "today")
    compare = lambda a, b: P.brief(P.compare(t, a, b)[0])  # noqa: E731
    base = v["base"][own]
    versus = {k: compare(base, q) for k, q in out.items() if k != "on_weight"}
    versus |= {"over_odds": compare(out["odds"], out["gap_and_odds"]), "on_weight": compare(v["today"][own], out["on_weight"])}
    market = skb_after.on_market(t, pd.DataFrame({"win": np.log(out["gap"][:, 0] / base[:, 0])}), years=range(2021, 2026))
    report = seal({"schema": "stable-base2007-market-carry-after-v1", "code": file_sha(Path(__file__)), "versus": versus, "market": market}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "market-carry-after-2020-2025", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
             "role": "diagnostic", "question": "is it the disagreement (not past odds or results) that helps, which part, and what it adds to the market",
             "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": len(versus) + 2, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {k: [q["winner_nll"][0], *q["winner_nll"][1]] for k, q in versus.items()}},
             "decision": None, "source": "artifacts/stable-base2007/market-carry/after-v1", "approximate": False, "note": "after the development score; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    r = run(p.parse_args().output.resolve())
    for part in ("versus", "market"):
        print(*(f"{k} {q}" for k, q in r[part].items()), sep="\n")
