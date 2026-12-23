"""点検:ちょうど 1 週間前の走りが「開催日の夜の速報版」の中身しか持たないとき、v42 は悪くならないか(学習なし・採否には使わない)。

成績(SED)は開催日の夜に速報版、数日〜1 週間後に正式版が届く。速報版には IDM などの指数と馬場の内外の偏りがなく、短評(SKB)もまだ届いていない。
土曜の正式版は次の土曜の夜に届くことがあるので、朝の予測がその走りを速報版で読むのは、ちょうど 1 週間後に走る馬(約 1.3%)だけ。

    live/.venv/bin/python -m scripts.stable_run_reading.first_version
"""

import json

import numpy as np
import pandas as pd

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import carry_confirm as K
from scripts.stable_base2007 import deep_confirm as DC
from scripts.stable_base2007 import flow_measure as F
from scripts.stable_base2007 import place_stage as P
from scripts.stable_base2007 import pool_measure as PM
from scripts.stable_base2007 import run_deep as D
from scripts.stable_base2007 import run_pool as study
from scripts.stable_base2007 import second_stage_registered as G
from scripts.stable_base2007 import skb_confirm as T
from scripts.stable_run_pool import runs

from . import reading
from . import release as R

LATER = {"idm", "soten", "ten", "agari", "pace", "ag_lane4", "ag_straight", *reading.WORDS}  # what only the corrected files say


def _lacking(value, known, items, where):
    value, known = value.copy(), known.copy()
    for j in (items.index(k) for k in items if k in LATER):
        value[..., j][where] = 0
        known[..., j][where] = 0
    return value, known


def measure():
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    body, _ = R._fixed()
    tensors, x = PM.material(data, "pool")
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k] for k in ("value", "known", "today"))
    v40 = {k: np.asarray(w) for k, w in c.read(R.MATERIAL_V40 / R.bundle.MODEL_FILE)["weights"].items()}
    week = np.isclose(tensors[2][..., runs.CONTEXT.index("days")], -np.log(runs.LAG_DAYS / 60), atol=1e-6) & (tensors[3] > 0)
    less = (*_lacking(tensors[0], tensors[1], runs.ITEMS, week), *tensors[2:])
    forms = {"full": (tensors, DC.scored(body, DC.FIXED, x, tensors, new)),
             "less": (less, DC.scored(body, DC.FIXED, x, less, (*_lacking(new[0], new[1], reading.NEW, week), new[2])))}
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = G._key(note)
    registered, _ = G.tape()
    key, out = pd.Index(G._key(data)), {"horses": int(week.any(1).sum()), "of": len(data)}
    for name, rows, prefix, halves, home in (
            ("2012-2018", data.loc[data.half.isin(K.OLD)], "", K.OLD, T.HOME / "old"),
            ("2026", registered.loc[registered.track.ne("obstacle") & registered.half.isin(K.RECENT)], "new_", K.RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        start = F.values(rows, prefix, halves, {"base": home}, note.reindex(G._key(rows)).reset_index(drop=True)[list(T.LABELS)])["base"]
        own, race, made = key.get_indexer(G._key(rows)), rows.race_id.to_numpy(), {}
        v38 = R.below._apply(start, start, race, {k: x[own] @ np.asarray(w) for k, w in R.below.bundle.carry.WEIGHTS.items()})[0]
        for label, (t, score) in forms.items():
            old = {k: x[own] @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], tuple(z[own] for z in t)) for k, w in v40.items()}
            parent = R.below._apply(start, v38, race, old)[0]
            made[label] = parent, R.below._apply(start, parent, race, dict(zip(reading.KINDS, score[own].T, strict=True)))[0]
        brief = lambda a, b, rows=rows: P.brief(P.compare(rows, a, b)[0])  # noqa: E731
        out[name] = {"v42_less_v40": brief(*made["full"]), "v42_less_v40_first_version": brief(*made["less"]),
                     "v42_first_version_less_v42": brief(made["full"][1], made["less"][1])}
    return out


if __name__ == "__main__":
    print(json.dumps(measure(), ensure_ascii=False, indent=1))
