"""過去走の読み方の次の形(run_deep の both)の採点の後の点検(採否には使わない)。

- hindsight:新しい 29 項目と、土台の予測の残差(着内 − 予測)の相関を年ごとに出す。古い年だけ強い項目があれば、後から書き足された値を疑う。
  前走の値(その馬の一番新しい走り)だけで見る。比べる相手として、今までの 11 項目も同じように出す。
- groups:固定した形から、中身の 1 群を「不明」にしたときの悪化(2012〜18 年と 2026 年・学び直しはしない)。2 つの期間で同じ群に頼っているか。
- on_weight:馬体重入りの形(v41 の形)の上に足したとき(2020〜25 年・係数は半期ごとにそれより前だけ)。
- market:1 着の確率を v40 の形から動かした分を、10 時と確定のオッズに足して上積みがあるか(2021〜25 年)。

    live/.venv/bin/python -m scripts.stable_base2007.deep_after --output artifacts/stable-base2007/run-deep/after-v1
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
from . import deep_confirm as DC
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_deep as D
from . import run_pool as RP
from . import second_stage_registered as R
from . import skb_after
from . import skb_confirm as T
from . import skb_measure as M
from . import weight_measure as WM

GROUPS = {"flow": D.FLOW, "words": D.WORDS, "body": D.BODY, "place": D.PLACE, "strength": ["strength"], "rivals": D.RIVALS}


def _form(rows, score, base):
    return skb_after.direct(rows, base, pd.DataFrame(score, columns=["win", "top3"]), 1.0)


def hindsight(data, t, new):
    left, out = data.top3.to_numpy(float) - data.top3_probability.to_numpy(float), {}
    year = pd.to_datetime(data.race_date).dt.year.to_numpy()
    value, known = np.concatenate([t[0][:, 0], new[0][:, 0]], 1), np.concatenate([t[1][:, 0] > 0, new[1][:, 0]], 1)
    for i, name in enumerate([*RP.ITEMS, *D.NEW]):
        out[name] = {str(y): round(float(np.corrcoef(value[m, i], left[m])[0, 1]), 4)
                     for y in range(2011, 2027) if (m := (year == y) & known[:, i] & np.isfinite(left)).sum() > 1000}
    return out


def groups(data, t, x, new):
    p, body, key = F.protocol(DC.PROTOCOL), json.loads((DC.FIXED / "fixed.json").read_text()), pd.Index(R._key(data))
    f = pd.read_parquet(T.HOME / "text.parquet")
    f.index = R._key(f)
    registered, out = R.tape()[0], {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(DC.OLD)], "", DC.OLD, T.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(DC.RECENT)], "new_", DC.RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        base = F.values(rows, prefix, halves, {"base": home}, f.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])["base"]
        at = key.get_indexer(R._key(rows))
        own, mine = tuple(z[at] for z in t), tuple(z[at] for z in new)
        full = _form(rows, DC.scored(body, DC.FIXED, x[at], own, mine), base)
        out[name] = {}
        for g, columns in GROUPS.items():
            k = [D.NEW.index(c) for c in columns]
            value, known = mine[0].copy(), mine[1].copy()
            value[:, :, k], known[:, :, k] = 0, False
            less = _form(rows, DC.scored(body, DC.FIXED, x[at], own, (value, known, mine[2])), base)
            out[name][g] = P.brief(P.compare(rows, less, full)[0])
    return out, p["protocol_sha"]


def developed(data, t, x):
    known = data.half.isin(CM.ALL).to_numpy()
    rows = data.loc[known].reset_index(drop=True)
    v = F.values(rows, "", CM.ALL, {"base": M.home("base"), "today": W.HOME / "today"}, WM.text(rows))
    own = rows.half.isin(CM.HALVES).to_numpy()
    q, tq, xq = rows.loc[own].reset_index(drop=True), tuple(a[known][own] for a in t), x[known][own]
    pair = {h: tuple(json.loads((RP.HOME / "develop/pool" / f"{h}.json").read_text())[k] for k in ("win", "place")) for h in CM.HALVES}
    s = pd.concat([pd.read_parquet(D.HOME / "develop/both" / f"{h}.parquet") for h in CM.HALVES], ignore_index=True)
    s.index = R._key(s)
    s = s.reindex(R._key(q))[["win", "place"]].to_numpy()
    made = {name: (PM.add(q, v[name][own], tq, xq, pair), _form(q, s, v[name][own])) for name in ("base", "today")}
    a, b = made["base"]
    market = skb_after.on_market(q, pd.DataFrame({"win": np.log(b[:, 0] / a[:, 0])}), years=range(2021, 2026))
    return {n: P.brief(P.compare(q, *z)[0]) for n, z in made.items()}, market


def run(output):
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    t, x = PM.material(data, "pool")
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k] for k in ("value", "known", "today"))
    seen = hindsight(data, t, new)
    lacking, protocol = groups(data, t, x, new)
    versus, market = developed(data, t, x)
    report = seal({"schema": "stable-base2007-run-deep-after-v1", "code": file_sha(Path(__file__)), "confirm": protocol, "hindsight": seen, "groups": lacking,
                   "versus": versus, "market": market}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "run-deep-after", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "diagnostic",
             "question": "where does the deeper reading get its gain, is any content written afterwards, and what does it add to the market",
             "periods": [{"from": "2011-01-01", "until": "2026-11-02"}], "comparisons": 15, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {k: [z["winner_nll"][0], *z["winner_nll"][1]] for k, z in versus.items()}},
             "decision": None, "source": "artifacts/stable-base2007/run-deep/after-v1", "approximate": False, "note": "after the confirmation; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    r = run(p.parse_args().output.resolve())
    print(pd.DataFrame(r["hindsight"]).T.to_string())
    for n, g in r["groups"].items():
        print(n, *(f"\n  {k} {z}" for k, z in g.items()))
    for part in ("versus", "market"):
        print(*(f"{k} {z}" for k, z in r[part].items()), sep="\n")
