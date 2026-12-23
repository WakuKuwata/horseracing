"""過去走の読み方(run_pool の pool)の採点の後の点検(採否には使わない)。土台の上・2020〜25 年・係数は半期ごとにそれより前だけ。

- on_weight:馬体重入りの形(v37)+4 列(=v39 の形)の上に足したとき。点数の係数は v36 の形の上で学んだもの、4 列だけの重みは v37 の形の上。
- market:1 着の確率を v38 の形から動かした分を、10 時と確定のオッズに足して上積みがあるか。
- closeness:固定した 1 組の係数で、過去走の重みが何で決まっているか(1 走の近さが 1 目盛り良くなると重みが何倍か)。

    live/.venv/bin/python -m scripts.stable_base2007.pool_after --output artifacts/stable-base2007/run-pool/after-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import body_weight as W
from . import carry_measure as CM
from . import flow_measure as F
from . import place_stage as P
from . import pool_confirm, skb_after
from . import pool_measure as PM
from . import run_pool as RP
from . import skb_measure as M
from . import weight_measure as WM


def run(output):
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    known = data.half.isin(CM.ALL).to_numpy()
    t, x = PM.material(data, "pool")
    t, x, rows = tuple(a[known] for a in t), x[known], data.loc[known].reset_index(drop=True)
    v = F.values(rows, "", CM.ALL, {"base": M.home("base"), "today": W.HOME / "today"}, WM.text(rows))
    own = rows.half.isin(CM.HALVES).to_numpy()
    q, tq, xq = rows.loc[own].reset_index(drop=True), tuple(a[own] for a in t), x[own]
    fits = {h: json.loads((RP.HOME / "develop/pool" / f"{h}.json").read_text()) for h in CM.HALVES}
    pair = {h: (w["win"], w["place"]) for h, w in fits.items()}
    made = {}
    for name in ("base", "today"):
        made[name] = CM.add(q, v[name][own], xq, CM.weights(rows, v[name], x, CM.HALVES)), PM.add(q, v[name][own], tq, xq, pair)
    versus = {name: P.brief(P.compare(q, a, b)[0]) for name, (a, b) in made.items()}
    a, b = made["base"]
    market = skb_after.on_market(q, pd.DataFrame({"win": np.log(b[:, 0] / a[:, 0])}), years=range(2021, 2026))
    fixed = json.loads(pool_confirm.PROTOCOL.read_text())["coefficients"]
    closeness = {}
    for kind, w in fixed.items():
        theta, kappa, beta = RP.split(np.asarray(w[x.shape[1]:]), len(RP.CONTEXT), len(RP.ITEMS))
        closeness[kind] = [{"times": dict(zip(RP.CONTEXT, np.exp(theta[h]).round(2).tolist(), strict=True)), "unknown": round(float(np.exp(kappa[h])), 2),
                            "beta": dict(zip(RP.ITEMS, beta[h].round(3).tolist(), strict=True))} for h in range(RP.HEADS)]
    report = seal({"schema": "stable-base2007-run-pool-after-v1", "code": file_sha(Path(__file__)), "versus": versus, "market": market, "closeness": closeness}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "run-pool-after-2020-2025", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "diagnostic",
             "question": "does the run pooling still help on the body-weight form, and what does it add to the market",
             "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 3, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {k: [z["winner_nll"][0], *z["winner_nll"][1]] for k, z in versus.items()}},
             "decision": None, "source": "artifacts/stable-base2007/run-pool/after-v1", "approximate": False, "note": "after the confirmation; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    r = run(p.parse_args().output.resolve())
    for part in ("versus", "market", "closeness"):
        print(*(f"{k} {z}" for k, z in r[part].items()), sep="\n")
