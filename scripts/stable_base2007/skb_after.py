"""skb_measure の採点の後の点検(採否には使わない)。文章の点数だけを使った場合と、市場に足した場合。

- direct:文章の点数(直近 3 走の平均)を、v35 と同じ形の予測に木を通さずそのまま足す。重み 0.25・0.5・1.0。
- market:10 時・確定の単勝の市場に、文章の点数だけを足す。2020〜25 年を、重みをそれより前の年だけで決めて採点する。
  対照は、点数をレースの中で馬どうし入れ替えたもの。

    live/.venv/bin/python -m scripts.stable_base2007.skb_after --output artifacts/stable-base2007/skb-text/after-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import place_stage as P
from . import second_stage as S
from . import second_stage_registered as R
from . import skb_measure as M
from . import skb_text as K

PANEL = P.ROOT / "artifacts/roi_loop/winplace/panel.parquet"


def direct(rows, base, scores, weight):
    race = rows.race_id.to_numpy()
    own = {k: (v - v.groupby(race).transform("mean")).to_numpy() for k, v in scores.fillna(0).items()}
    table = pd.DataFrame(base, columns=P.HEADS).assign(race_id=race)
    out = base.copy()
    out[:, 0] = S.apply(table, own["win"], dict(zip(P.HEADS, (weight, 0.0, 0.0), strict=True)))[0][P.HEADS[0]]
    for i in (1, 2):
        p = base[:, i]
        shifted = 1 / (1 + np.exp(-(P._logit(np.clip(p, 1e-9, 1 - 1e-9)) + weight * own["top3"])))
        out[:, i] = S.keep_sum(shifted, race, pd.Series(p).groupby(race).sum())
    return out


def on_market(rows, scores, years=range(2020, 2026)):
    p = pd.read_parquet(PANEL, columns=["race_id", "horse_number", "t10_win", "fin_win"])
    kinds = {"race_id": str, "horse_number": int}
    m = rows[["race_id", "horse_number", "race_date", "win"]].assign(text=scores["win"].fillna(0).to_numpy()).astype(kinds)
    m = m.merge(p.astype(kinds), on=["race_id", "horse_number"], how="left")
    whole = (m[["t10_win", "fin_win"]] >= 1).all(axis=1).groupby(m.race_id).transform("all")
    m = m[whole & m.groupby("race_id").win.transform("sum").eq(1)].reset_index(drop=True)
    g, races = pd.factorize(m.race_id)
    won, n = m.win.eq(1).to_numpy(), len(races)
    day = m.race_date[won].astype(str).to_numpy()  # rows are in race order, so winners are in the order of g
    year = np.array([d[:4] for d in day])

    def loss(score):
        peak = np.full(n, -np.inf)
        np.maximum.at(peak, g, score)
        return (peak + np.log(np.bincount(g, np.exp(score - peak[g]), n)) - score[np.flatnonzero(won)])

    rng, out = np.random.default_rng(20261222), {"races": n}
    texts = {"text": m.text.to_numpy(), "shuffled": M.shuffle(m.text.to_numpy()[:, None], m.race_id.to_numpy())[:, 0]}
    for name, column in (("10h", "t10_win"), ("final", "fin_win")):
        q = -np.log(m[column].to_numpy(float))
        for arm, x in texts.items():
            change, by_year = [], {}
            for y in map(str, years):
                earlier, own = year < y, year == y
                with_text = minimize(lambda t, x=x, q=q, e=earlier: loss(t[0] * q + t[1] * x)[e].mean(), [1.0, 0.5], method="Nelder-Mead").x
                alone = minimize(lambda t, q=q, e=earlier: loss(t[0] * q)[e].mean(), [1.0], method="Nelder-Mead").x
                d = (loss(with_text[0] * q + with_text[1] * x) - loss(alone[0] * q))[own]
                change.append(d)
                by_year[y] = float(d.mean())
            d = np.concatenate(change)
            code, days = pd.factorize(day[np.isin(year, [str(y) for y in years])])
            total, count = np.bincount(code, d), np.bincount(code)
            pick = rng.integers(0, len(days), (10000, len(days)))
            low, high = np.quantile(total[pick].sum(1) / count[pick].sum(1), [0.025, 0.975])
            out[f"{name}:{arm}"] = {"delta": float(d.mean()), "ci95": [float(low), float(high)], "by_year": by_year}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    output = p.parse_args(argv).output.resolve()
    M.protocol()
    data, _ = P.frame()
    rows = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    rows["track"] = "flat"
    f = pd.read_parquet(K.HOME / "features.parquet", columns=["race_id", "horse_id", *K.SCORES])
    f = f.set_index(R._key(f)).reindex(R._key(rows)).reset_index(drop=True)
    scores = {"win": f.skb_text_win_mean3, "top3": f.skb_text_top3_mean3}
    base = P.move(rows, "", P.attach(rows, M.SHAPE, M.HALVES, M.home("base")), M.MIX)[1]
    report = seal({"schema": "stable-base2007-skb-text-after-v1", "scored": "2019-2025 (seen; after skb_measure)",
                   "direct": {str(w): P.compare(rows, base, direct(rows, base, pd.DataFrame(scores), w))[0] for w in (0.25, 0.5, 1.0)},
                   "on_market_2020_2025": on_market(rows, scores), "panel": file_sha(PANEL),
                   "code": {"scripts/stable_base2007/skb_after.py": file_sha(__file__)}}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": f"base2007-skb-text-{output.name}", "recorded": dt.date.today().isoformat(), "family": "stable-flat",
             "surfaces": ["turf", "dirt"], "role": "diagnostic",
             "question": "SKB text score alone: added directly to the v35 form, and to the 10h and final win markets",
             "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 5, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {
                 **{f"direct{w}:{m}": [v["delta"], *v["ci95"]] for w, r in report["direct"].items() for m, v in r.items()},
                 **{f"market-{k}": [v["delta"], *v["ci95"]] for k, v in report["on_market_2020_2025"].items() if k != "races"}}},
             "decision": None, "source": str(output.relative_to(P.ROOT)), "approximate": False,
             "note": "after the score of skb-text-on-v35-stages-2019-2025; not a confirmation"})
    for w, r in report["direct"].items():
        print("direct", w, P.brief(r))
    print(json.dumps(report["on_market_2020_2025"], indent=1))


if __name__ == "__main__":
    main()
