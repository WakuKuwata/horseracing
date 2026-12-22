"""馬体重の候補の採点の後の点検(採否には使わない)。2019〜25 年・土台の上の v36 の形。

- market:候補が 1 着の確率を動かした分 log(候補 ÷ 相手)を、10 時と確定のオッズに足して上積みがあるか(重みはその年より前で決める)。
- where:1 着・3 着以内の差を、季節・馬齢の構成・当日の増減の大きさで分けて見る。

    live/.venv/bin/python -m scripts.stable_base2007.weight_after --output artifacts/stable-base2007/body-weight/after-v1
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

from . import body_weight as W
from . import flow_measure as F
from . import place_stage as P
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM


def run(output):
    data, _ = P.frame()
    rows = data.loc[data.half.isin(M.HALVES)].reset_index(drop=True)
    rows["track"] = rows.track_code.map({1: "turf", 2: "dirt"})
    v = F.values(rows, "", M.HALVES, {"base": M.home("base"), "today": W.HOME / "today"}, WM.text(rows))
    shift = pd.DataFrame({"win": np.log(v["today"][:, 0] / v["base"][:, 0])})
    market = skb_after.on_market(rows, shift)
    f = WM.extra(rows, "today")
    race = rows.race_id
    age = rows.age.groupby(race).transform("max")
    young, old = rows.age.groupby(race).transform("min").eq(2), age.ge(4)
    move = f.bw_today_gap.abs().groupby(race).transform("mean")
    month = pd.to_datetime(rows.race_date).dt.month
    cuts = {"1-3月": month.le(3), "4-6月": month.between(4, 6), "7-9月": month.between(7, 9), "10-12月": month.ge(10),
            "2歳": young, "3歳だけ": age.eq(3) & ~young, "古馬を含む": old, "半分以上が過去の体重なし": f.bw_last.isna().groupby(race).transform("mean").ge(0.5),
            "増減が小さいレース": move.lt(move.median()), "増減が大きいレース": move.ge(move.median())}
    where = {}
    for name, m in cuts.items():
        m = m.to_numpy(bool)
        where[name] = {"races": int(race[m].nunique()), **P.brief(P.compare(rows.loc[m].reset_index(drop=True), v["base"][m], v["today"][m])[0])}
    report = seal({"schema": "stable-base2007-body-weight-after-v1", "code": file_sha(Path(__file__)), "market": market, "where": where}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({"id": "body-weight-today-after-2019-2025", "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
             "role": "diagnostic", "question": "what the body-weight candidate adds to the 10h and final win markets, and where it helps",
             "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2 + len(cuts), "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {k: [x["delta"], *x["ci95"]] for k, x in market.items() if k != "races"}},
             "decision": None, "source": "artifacts/stable-base2007/body-weight/after-v1", "approximate": False, "note": "after the confirmation; not for adoption"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    r = run(p.parse_args().output.resolve())
    for part in ("market", "where"):
        print(*(f"{k} {x}" for k, x in r[part].items()), sep="\n")
