"""同時推定(gap_split)の開発の採点の後の点検(採否には使わない)。土台の上・2020〜25 年・重みは半期ごとにそれより前だけで決める。

- results / odds:食い違いの代わりに、過去の着順の残差(勝ち 1・負け 0 − 予測)/過去の確定オッズだけを、同じ推定にかけて 3 列にする。
- horse / people / ground:3 列のうち 1 つだけを 4 列に足す。on_weight:馬体重入りの形(v37)の上。
- market:v38 の形から 1 着の確率を動かした分を、10 時と確定のオッズに足して上積みがあるか(both は v36 から動かした分)。

    live/.venv/bin/python -m scripts.stable_base2007.split_after --output artifacts/stable-base2007/gap-split/after-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import body_weight as W
from . import carry_measure as CM
from . import flow_measure as F
from . import gap_split as J
from . import market_carry as C
from . import place_stage as P
from . import skb_after
from . import skb_measure as M
from . import split_measure as SM
from . import weight_measure as WM


def instead(kind):
    """The three columns from another per-run value, scaled to the gap's own spread (the estimator's settings are for that size)."""
    data, _ = P.frame()
    odds, race = C.prices(data), data.race_id.to_numpy()
    size = np.nanstd(C.gap(data, odds))
    v = pd.Series(-np.log(np.where(odds >= 1, odds, np.nan))) if kind == "odds" else (data.win - data.win_probability).reset_index(drop=True).astype(float)
    v = (v - v.groupby(race).transform("mean")).where(v.notna().groupby(race).transform("all")).to_numpy()
    order = np.lexsort((data.horse_number.astype(int), data.race_id.astype(str), pd.to_datetime(data.race_date)))
    d = data.iloc[order]
    x = J.estimate(J.parts(d), d.race_id.astype(str).to_numpy(), pd.to_datetime(d.race_date).to_numpy().astype("datetime64[D]").astype(int),
                   (v * size / np.nanstd(v))[order])
    out = np.empty_like(x)
    out[order] = x
    return out


def run(output):
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    with ProcessPoolExecutor(2) as pool:
        other = dict(zip(("results", "odds"), pool.map(instead, ("results", "odds")), strict=True))
    learn = data.half.isin(CM.ALL).to_numpy()
    rows = data.loc[learn].reset_index(drop=True)
    own = rows.half.isin(CM.HALVES).to_numpy()
    t = rows.loc[own].reset_index(drop=True)
    v = F.values(rows, "", CM.ALL, {"base": M.home("base"), "today": W.HOME / "today"}, WM.text(rows))
    x = {k: q[learn] for k, q in SM.columns(data).items()}
    four, three = x["base"], x["both"][:, 4:]
    jobs = {"v38": four, "both": x["both"], **{k: np.hstack([four, q[learn]]) for k, q in other.items()},
            "over_results": np.hstack([four, other["results"][learn], three]),
            **{k: np.hstack([four, three[:, [i]]]) for i, k in enumerate(("horse", "people", "ground"))}}

    def moved(columns, base="base"):
        return CM.add(t, v[base][own], columns[own], CM.weights(rows, v[base], columns, CM.HALVES))

    with ThreadPoolExecutor(4) as pool:
        out = dict(zip(jobs, pool.map(moved, jobs.values()), strict=True))
    weight = {k: moved(x[k], "today") for k in ("base", "both")}
    brief = lambda a, b, m=None: P.brief(P.compare(t if m is None else t.loc[m].reset_index(drop=True), a if m is None else a[m], b if m is None else b[m])[0])  # noqa: E731
    versus = {k: brief(out["v38"], q) for k, q in out.items() if k not in ("v38", "over_results")}
    versus |= {"over_results": brief(out["results"], out["over_results"]), "on_weight": brief(weight["base"], weight["both"])}
    for name, column in (("ground_turf", "turf"), ("ground_dirt", "dirt")):
        versus[name] = brief(out["v38"], out["ground"], t.track.eq(column).to_numpy())
    market = {k: skb_after.on_market(t, pd.DataFrame({"win": np.log(out["both"][:, 0] / a)}), years=range(2021, 2026))
              for k, a in (("both_over_v36", v["base"][own][:, 0]),)}
    report = seal({"schema": "stable-base2007-gap-split-after-v1", "code": file_sha(Path(__file__)), "versus": versus, "market": market}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "gap-split-after-2020-2025", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
             "role": "diagnostic", "question": "is it the disagreement (not results or odds) that helps, which part, and what it adds to the market",
             "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": len(versus) + 1, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {k: [q["winner_nll"][0], *q["winner_nll"][1]] for k, q in versus.items()}},
             "decision": None, "source": "artifacts/stable-base2007/gap-split/after-v1", "approximate": False, "note": "after the development score; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    r = run(p.parse_args().output.resolve())
    print(*(f"{k} {q}" for k, q in r["versus"].items()), sep="\n")
    print(*(f"{k} {a} {q}" for k, m in r["market"].items() for a, q in m.items()), sep="\n")
