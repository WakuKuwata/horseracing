"""race_net の入力と学習に、今走以降の結果が入っていないことの点検(2026-12-24・条件を固定する前)。

1. 過去走の材料:ある開催日より 7 日前を過ぎた走りの中身を全部、走りどうしで入れ替えて(平均と幅は変わらない)材料を作り直し、
   その日の馬の材料が保存済みのものと同じか。入れ替えが効いていることは、同じ走りを読む後の日の材料が変わることで見る。
2. 今走の結果の列が、馬ごとの入力の列に無いか。
3. 採点する年の着順を書き換えても、学んだ重みと点数が 1 つも変わらないか(短い学習で)。

    live/.venv/bin/python -m scripts.stable_base2007.race_net_check
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import place_stage as P
from . import race_net as N
from . import run_deep as D
from . import run_pool as RP
from .build import require

DAYS = ("2014-05-10", "2016-12-24", "2018-06-02", "2021-01-05", "2021-04-18", "2021-10-31", "2022-07-09", "2023-11-05", "2024-03-23", "2025-09-06", "2026-05-31")
KEPT = ["race_id", "horse_id", "race_date", "day"]
RESULTS = {"finish_order", "win", "top2", "top3", "finish_time", "finish_time_diff", "last_3f", "first_3f", "corner_1", "corner_4", "fin_win", "odds", "popularity", "weight"}


def material(m, r, scale):
    """The rows of r.npy for `m`, made as in race_net.build but with the scale of the whole table given."""
    value, _, context, there = RP.tensors(m, r)
    i, seen = D.at(m, r)
    cut = pd.to_datetime(m.race_date).to_numpy().astype("datetime64[D]").astype(int) - D.K.LAG_DAYS
    raw = np.concatenate([r[D.OWN].to_numpy(float)[i], D.rivals(r, i, seen, cut)], axis=2)
    x = np.clip((raw - scale[0]) / scale[1], -4, 4)
    new = np.where(np.isfinite(x) & seen[..., None], x, 0)
    return np.concatenate([value, new, context, N.today(m, r.distance.to_numpy(float)[i], seen)], axis=2).astype("float32")


def scale_of(m, r):
    """Mean and width of the new contents over the rows since 2011, as in race_net.build."""
    i, seen = D.at(m, r)
    cut = pd.to_datetime(m.race_date).to_numpy().astype("datetime64[D]").astype(int) - D.K.LAG_DAYS
    raw = np.concatenate([r[D.OWN].to_numpy(float)[i], D.rivals(r, i, seen, cut)], axis=2)
    raw[~seen] = np.nan
    flat = raw[m.race_date.astype(str).ge("2011-01-01").to_numpy()].reshape(-1, len(D.NEW))
    return np.nanmean(flat, 0), np.nanstd(flat, 0)


def runs_do_not_leak():
    m, saved = N.rows(), np.load(N.HOME / "r.npy", mmap_mode="r")
    r = D.table(P.frame()[0])
    scale, date, rng = scale_of(m, r), m.race_date.astype(str).str[:10].to_numpy(), np.random.default_rng(0)
    out = {}
    for day in DAYS:
        late = np.flatnonzero(r.day.gt(pd.Timestamp(day) - pd.Timedelta(days=D.K.LAG_DAYS)).to_numpy())
        if not len(late):
            continue
        changed, from_ = r.copy(), late[rng.permutation(len(late))]
        for c in [c for c in r.columns if c not in KEPT]:
            v = r[c].to_numpy().copy()
            v[late] = v[from_]
            changed[c] = v
        at = np.flatnonzero(date == day)
        require(len(at) > 0, "NET_CHECK_DAY")
        after = np.flatnonzero(date > str(pd.Timestamp(day) + pd.Timedelta(days=60))[:10])[:300]
        near = lambda where, table: float(np.abs(material(m.iloc[where].reset_index(drop=True), table, scale) - np.asarray(saved[where])).max())  # noqa: E731
        out[day] = {"horses": len(at), "same_day": near(at, changed), "later_days": near(after, changed) if len(after) else None}
    return out


def results_do_not_teach(year=2021, rows=6000):
    """Two short learnings whose only difference is the finish order of the scored year."""
    q, past = N.fold(year)
    n = int(past.sum())
    begin, _ = N.races(q.race_id.to_numpy(str))
    low, high = begin[np.searchsorted(begin, n - rows)], begin[begin <= min(n + rows // 3, len(q) - 1)][-1]
    a = {p: np.asarray(np.load(N.HOME / f"{p}.npy", mmap_mode="r")[low:high]) for p in N.PARTS}
    q, old = q.iloc[low:high].reset_index(drop=True), n - low
    first, size = N.races(q.race_id.to_numpy(str))
    x = N.read(a["x"], a["c"], first, N.knots(a["x"][:old]))
    rank, seen = q.finish_order.fillna(0).to_numpy(int), []
    wrong = rank.copy()
    wrong[old:] = np.random.default_rng(1).permutation(rank[old:])
    for y in (rank, wrong):
        e = first < old
        net = N.learned(x[:old], a["r"], a["t"], y, first[e], size[e], 1, N.LEARN | {"epochs": 2, "races": 64, "warm": 5})
        seen.append(net.score(x, a["r"], a["t"], first, size))
    return {"rows": len(q), "changed_places": int((rank != wrong).sum()), "largest_difference": float(np.abs(seen[0] - seen[1]).max())}


def main():
    columns = N.numbers()
    out = {"results_among_the_columns": sorted(RESULTS & {*columns, *N.CATEGORIES}), "teaching": results_do_not_teach(), "runs": runs_do_not_leak()}
    # the runs swapped among themselves keep their mean only up to rounding
    out["passed"] = not out["results_among_the_columns"] and out["teaching"]["largest_difference"] == 0 and all(v["same_day"] < 1e-5 and (v["later_days"] is None or v["later_days"] > 1) for v in out["runs"].values())
    (N.HOME / "check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
