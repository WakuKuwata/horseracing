"""点検:登録版(v33 の連鎖)と S+K 入りの土台を、どちらも v36 の形(段+文章)にして 2024〜26 年で比べる(採否には使わない)。

- chain = 登録版 → 段 → 文章(= v36)/ foundation = S+K 入りの土台 → 同じ段 → 同じ文章(連鎖を通さない)。
- half = 2 つを半分ずつ(1 着は対数の平均をレースの中で合計 1 に・2 着以内と 3 着以内はロジットの平均を合計 2・3 に戻す)。
  割合は 0.5 に決め打ちで、選んでいない。

    live/.venv/bin/python -m scripts.stable_base2007.two_paths --output artifacts/stable-base2007/two-paths-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import place_stage as P
from . import second_stage as S
from . import second_stage_registered as R
from . import skb_after as A
from . import skb_confirm as C
from . import skb_measure as M
from . import skb_text as K
from .build import require

HALVES = R.TARGETS


def text(rows):
    old = pd.read_parquet(K.HOME / "features.parquet", columns=["race_id", "horse_id", *K.SCORES])
    old = pd.DataFrame({"win": old.skb_text_win_mean3, "top3": old.skb_text_top3_mean3}).set_index(R._key(old))
    new = pd.read_parquet(C.HOME / "text.parquet").loc[lambda f: f.half.isin(C.RECENT)]
    new = new.set_index(R._key(new))[["win", "top3"]]
    both = pd.concat([old.loc[~old.index.isin(new.index)], new])
    return both.reindex(R._key(rows)).reset_index(drop=True)


def half(rows, a, b):
    race = rows.race_id.to_numpy()
    g = np.sqrt(a[:, 0] * b[:, 0])
    out = [g / pd.Series(g).groupby(race).transform("sum").to_numpy()]
    for i in (1, 2):
        q = 1 / (1 + np.exp(-(P._logit(a[:, i]) + P._logit(b[:, i])) / 2))
        out.append(S.keep_sum(q, race, pd.Series(a[:, i]).groupby(race).sum()))
    return np.column_stack(out)


def run(output):
    data, _ = P.frame()
    data = data.loc[data.half.isin(HALVES), ["race_id", "horse_id", *P.HEADS]]
    rows = R.tape()[0]
    rows = rows.loc[rows.track.ne("obstacle")].reset_index(drop=True)
    base = data.set_index(R._key(data)).reindex(R._key(rows))
    known = base[P.HEADS[0]].notna().groupby(rows.race_id.to_numpy()).transform("all").to_numpy()
    rows = pd.concat([rows, base[list(P.HEADS)].reset_index(drop=True).add_prefix("sk_")], axis=1).loc[known].reset_index(drop=True)
    require(rows.groupby("race_id")["sk_" + P.HEADS[0]].sum().sub(1).abs().max() < 1e-6, "TWO_PATHS_FIELD")
    add = {s: pd.concat([pd.read_parquet(P.HOME / "scores" / s / f"{h}.parquet") for h in HALVES]) for s in ("win", M.SHAPE)}
    add = {s: f.set_index(R._key(f)).reindex(R._key(rows)) for s, f in add.items()}
    add = {"win": add["win"].win.to_numpy(float), **{k: add[M.SHAPE][k].to_numpy(float) for k in P.LABELS[1:]}}
    t = text(rows)
    v = {name: A.direct(rows, P.move(rows, prefix, add, M.MIX)[1], t, C.WEIGHT) for name, prefix in (("chain", "new_"), ("foundation", "sk_"))}
    v["half"] = half(rows, v["chain"], v["foundation"])
    out = {}
    for name in ("foundation", "half"):
        part = lambda m, c=v[name]: P.compare(rows.loc[m].reset_index(drop=True), v["chain"][m], c[m])[0]  # noqa: E731
        out[name] = {"all": part(np.ones(len(rows), bool)), **{s: part(rows.track.eq(s).to_numpy()) for s in ("turf", "dirt")},
                     "by_half": {h: part(rows.half.eq(h).to_numpy()) for h in HALVES}}
    report = seal({"schema": "stable-base2007-two-paths-v1", "code": file_sha(Path(__file__)), "races": int(rows.race_id.nunique()), "versus_chain": out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "two-paths-on-v36-form-2024-2026", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
             "role": "diagnostic", "question": "registered chain vs the S+K foundation, both in the v36 form, and a fixed half-and-half",
             "periods": [{"from": "2024-01-01", "until": "2026-11-02"}], "comparisons": 2, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {f"{n}:{m}": [x["delta"], *x["ci95"]] for n in out for m, x in out[n]["all"].items()}},
             "decision": None, "source": "artifacts/stable-base2007/two-paths-v1", "approximate": False, "note": "seen period; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    r = run(a.output.resolve())
    print(r["races"])
    for n, x in r["versus_chain"].items():
        print(n, *(f"\n  {k} {P.brief(x[k])}" for k in ("all", "turf", "dirt")))
        print(*(f"  {h} {P.brief(y)}" for h, y in x["by_half"].items()), sep="\n")
