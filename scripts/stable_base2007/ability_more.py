"""「全部の馬の過去走を一度に解く」やり方を、着差のほかの物差しと人にも使う点数(研究用・本番では使わない)。オッズは読まない。

解き方は ability.py と同じ(対象の 7 日以上前・過去 3 年・レースの差は縮めずに消す・新しい走ほど重い縮小つき最小二乗)。
- late  :上がり 3 ハロン(レース平均との差・秒・±3 で打ち切り・大きいほど速い)
- early :最初のコーナーの位置(先頭 0.5 〜 最後方 −0.5)
- ten   :前半の速さ(JRDB のテン指数 ÷ 10)
- people:着差そのものを、馬の力+芝/ダートのずれ+**騎手+調教師** に分ける。点数は今回の騎手と調教師も足した合計
- *_own :late・early・ten から「レースの差」を外し、レース平均との差だけで解く(相手を見ない対照)

半減日数と縮小の強さは、物差しごとに 2009〜2011 年のその物差し自身の当たり方だけで選ぶ(`tune`)。*_own は元の物差しの設定を使う。

    live/.venv/bin/python -m scripts.stable_base2007.ability_more tune --arm late
    live/.venv/bin/python -m scripts.stable_base2007.ability_more build --arm late
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse

from . import ability as A
from .build import require

HOME = A.HOME.with_name("ability-more")
RUNS = A.ROOT / "artifacts/stable-run-reading/material-v1/runs.parquet"
MEASURES = {"late": "last3f", "early": "early", "ten": "ten", "people": "gap"}
OWN = ("late_own", "early_own", "ten_own")
ARMS = (*MEASURES, *OWN)
WIDE = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
CROWD = (0.3, 1.25, 5.0, 20.0, 80.0, 320.0)
START = {"half": 365.0, "horse": 0.5, "surface": 1.0, "jockey": 80.0, "trainer": 80.0}


def grid(arm):
    out = [("half", (60.0, 90.0, 180.0, 365.0, 730.0)), ("horse", WIDE), ("surface", WIDE)]
    return out + [("jockey", CROWD), ("trainer", CROWD)] if arm == "people" else out


def runs():
    """ability.runs() (every flat start in day order) with the other measures; nan where the horse did not finish properly."""
    key = ["race_id", "horse_id"]
    r = A.runs(since="2007-01-01")
    m = pd.read_parquet(RUNS, columns=[*key, "last3f", "early", "ten"]).astype(dict.fromkeys(key, str))
    who = pd.read_parquet(A.RP.FORM, columns=[*key, "jockey_id", "trainer_id"]).astype(dict.fromkeys(key, str))
    r = r.merge(m, on=key, how="left", validate="one_to_one").merge(who, on=key, how="left", validate="one_to_one")
    require(r.day.is_monotonic_increasing and r.last3f.notna().eq(r.gap.notna()).mean() > .999, "MORE_RUNS")
    return r.assign(ten=r.ten / 10)


def design(r, arm):
    horse, n = pd.factorize(r.horse_id)[0], r.horse_id.nunique()
    blocks = [("horse", horse, n), ("surface", horse + n * r.track_code.eq(2).to_numpy(), 2 * n)]
    if arm == "people":
        blocks += [(k, pd.factorize(r[f"{k}_id"].fillna("?"))[0], r[f"{k}_id"].fillna("?").nunique()) for k in ("jockey", "trainer")]
    start = np.cumsum([0, *(w for *_, w in blocks)])
    columns = np.concatenate([c + s for (_, c, _), s in zip(blocks, start, strict=False)])
    x = sparse.csr_matrix((np.ones(len(columns)), (np.tile(np.arange(len(r)), len(blocks)), columns)), shape=(len(r), start[-1]))
    return x, [(k, w) for k, _, w in blocks]


def scores(r, arm, setting, dates):
    """The score of every row whose day is in `dates`, from runs at least A.LAG days before it (nan elsewhere)."""
    base, own = arm.removesuffix("_own"), arm.endswith("_own")
    x, blocks = design(r, base)
    held = np.concatenate([np.full(w, setting[k]) for k, w in blocks])
    day, code, y = r.day.to_numpy(), pd.factorize(r.race_id)[0], r[MEASURES[base]].to_numpy(float)
    if own:
        y = y - pd.Series(y).groupby(code).transform("mean").to_numpy()
    b, out = np.zeros(x.shape[1]), np.full(len(r), np.nan)
    for d in np.unique(dates):
        first, last = np.searchsorted(day, [d - A.LAG - A.SPAN + 1, d - A.LAG + 1])
        use = first + np.flatnonzero(np.isfinite(y[first:last]))
        b = A.solve(x[use], y[use], code[use], .5 ** ((d - day[use]) / setting["half"]), held, b, not own)
        i, j = np.searchsorted(day, [d, d + 1])
        out[i:j] = x[i:j] @ b
    return out


def tune(arm, every=6):
    r = runs()
    r = r.loc[r.race_date.lt("2012-01-01")].reset_index(drop=True)
    dates, name = np.unique(r.day[r.race_date.ge("2009-01-01")])[::every], MEASURES[arm]
    seen = r.assign(gap=r[name])  # A.fit_of reads the measure from `gap`
    chosen, tried = dict(START), []
    for key, values in grid(arm):
        best = {v: A.fit_of(seen, scores(r, arm, {**chosen, key: v}, dates)) for v in values}
        tried += [[key, v, f] for v, f in best.items()]
        chosen[key] = max(best, key=best.get)
    return {"arm": arm, "chosen": chosen, "tried": tried, "dates": len(dates)}


def build(arm, since="2020-12-01"):
    file = HOME / f"{arm}.parquet"
    require(not file.exists(), "MORE_EXISTS")
    r, setting = runs(), json.loads((HOME / f"{arm.removesuffix('_own')}.json").read_text())["chosen"]
    s = scores(r, arm, setting, r.day[r.race_date.ge(since)])
    k = np.isfinite(s)
    r.loc[k, ["race_date", "race_id", "horse_id"]].assign(ability=s[k]).to_parquet(file, index=False)
    return int(k.sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("tune", "build"))
    p.add_argument("--arm", required=True, choices=ARMS)
    a, began = p.parse_args(argv), time.time()
    HOME.mkdir(parents=True, exist_ok=True)
    if a.command == "tune":
        file = HOME / f"{a.arm}.json"
        require(a.arm in MEASURES and not file.exists(), "MORE_SETTING")
        out = tune(a.arm)
        file.write_text(json.dumps(out, indent=1))
        print(out["chosen"], *out["tried"], sep="\n")
    else:
        print(a.arm, build(a.arm))
    print(round(time.time() - began), "s", flush=True)


if __name__ == "__main__":
    main()
