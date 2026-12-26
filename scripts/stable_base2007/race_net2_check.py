"""race_net2 で足した材料(過去走の相手の強さ・馬の力)に、対象の日の 7 日前より後の走りが入っていないことの点検(2026-12-25)。

ある開催日について、7 日前より後の走りの着差を走りどうしで入れ替えて解き直し、その日の馬の材料が変わらないことを見る。
入れ替えが効いていることは、60 日より後の開催日の材料が変わることで見る。ほかの材料は race_net_check で点検済み(作り方は同じ)。

    live/.venv/bin/python -m scripts.stable_base2007.race_net2_check
"""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import ability as A
from . import place_stage as P
from . import race_net as N
from . import race_net2 as N2
from . import run_deep as D
from . import run_pool as RP
from .race_net_check import RESULTS

DAYS = ("2014-05-10", "2019-06-02", "2021-04-18", "2023-11-05", "2025-09-06", "2026-05-31")


def main():
    m, r, a, out = N.rows(), D.table(P.frame()[0]), A.runs(), {}
    date = m.race_date.astype(str).str[:10].to_numpy()
    saved = {k: np.load(N2.HOME / f"{k}.npy", mmap_mode="r") for k in ("r", "x")}
    scale = [np.asarray(z)[-len(N2.LEVEL):] for z in json.loads((N2.HOME / "material.json").read_text())["scale"]]
    for day in DAYS:
        cut = A.days([day])[0] - A.LAG
        late, rng, other = np.flatnonzero(a.day.to_numpy() > cut), np.random.default_rng(0), a.copy()
        v = other.gap.to_numpy(float).copy()
        v[late] = v[late[rng.permutation(len(late))]]
        other["gap"] = v
        next_ = date[date > str(pd.Timestamp(day) + pd.Timedelta(days=60))[:10]]
        seen_ = {}
        for name, d in (("same_day", day), ("later_day", next_[0] if len(next_) else None)):
            if d is None:
                continue
            at = np.flatnonzero(date == d)
            some = m.iloc[at].reset_index(drop=True)
            with patch.object(RP, "RUNS", N2.RUNS):
                i, seen = D.at(some, r)
            level, own = N2.levels(some, r, i, seen, other)
            z = np.clip((level - scale[0]) / scale[1], -4, 4)
            z = np.where(np.isfinite(z) & seen[..., None], z, 0)
            old = np.nan_to_num(np.asarray(saved["x"][at, -1], float))
            seen_[name] = [float(np.abs(z - np.asarray(saved["r"][at][..., -len(N2.LEVEL):], float)).max()), float(np.abs(np.nan_to_num(own) - old).max())]
        out[day] = seen_
    note = json.loads((N2.HOME / "material.json").read_text())["columns"]
    passed = not RESULTS & set(note) and all(max(v["same_day"]) < .003 and ("later_day" not in v or min(v["later_day"]) > .05) for v in out.values())
    print(json.dumps({"days": out, "passed": passed}, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
