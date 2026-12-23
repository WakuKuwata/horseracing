"""過去の食い違いの同時推定(gap_split の 3 列)が、v38 の持ち越し方(単純な平均の 4 列)より良いかを 2020〜25 年で測る(開発・採否には使わない)。

- 相手(base):v38 の形 = v36 の形に market_carry の 4 列を直接足したもの。
- 候補 replace:4 列の代わりに 3 列を直接足す。候補 both:4 列と 3 列の両方を直接足す。
- 足し方・重みの決め方は v38 の測定と同じ(採点する半期より前の、v36 の形の値の上だけで決める・罰則なし)。
- 対照 both_shuffled:both の 3 列だけをレースの中で馬どうし入れ替える。
- 採点:土台(S+K)の予測の上・2020-01〜2025-12 の 12 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定・候補ごと):どれか 1 つの指標で、base との差と対照との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、全体でも芝・ダート別でも、下端が 0 を超える指標がないこと。
  両方が満たしたら、1 着の差が小さい(良い)ほうの 1 つだけを確認に進める。

注意:この期間は何度も使った。固定の前に、2020〜25 年の「食い違い」を何 % 説明できるかを 7 通りの分け方で見ている
(4 列 10.4%・3 列に当たる合計 12.9%・両方 13.1%)。着順の成績は見ていない。

    live/.venv/bin/python -m scripts.stable_base2007.split_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.split_measure score --output artifacts/stable-base2007/gap-split/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import carry_measure as CM
from . import flow_measure as F
from . import gap_split as J
from . import place_stage as P
from . import second_stage_registered as R
from . import skb_measure as M
from . import skb_text as K
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/gap-split-develop-2020-2025.json"
CANDIDATES, CONTROL = ("replace", "both"), "both_shuffled"
ALL, LATE, HALVES = CM.ALL, CM.LATE, CM.HALVES
ID = "gap-split-over-v38-form-2020-2025"
CODE = (*CM.CODE, "scripts/stable_base2007/gap_split.py", "scripts/stable_base2007/split_measure.py")


def columns(data):
    f = pd.read_parquet(J.FILE)
    require((f.race_id.to_numpy() == data.race_id.astype(str).to_numpy()).all() and (f.horse_id.to_numpy() == data.horse_id.astype(str).to_numpy()).all(), "SPLIT_ROWS")
    four, three = CM.extra(data, "direct").fillna(0).to_numpy(float), f[J.COLUMNS].to_numpy(float)
    return {"base": four, "replace": three, "both": np.hstack([four, three]), CONTROL: np.hstack([four, M.shuffle(three, data.race_id.to_numpy())])}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "SPLIT_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-gap-split-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does splitting the past gaps jointly over horse, people and ground improve on v38's plain averages",
        "arms": {"candidates": list(CANDIDATES), "controls": [CONTROL], "reference": "base"}, "columns": J.COLUMNS, "prior": J.PRIOR, "noise": J.NOISE,
        "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            J.FILE, CM.G.PANEL, K.HOME / "features.parquet", *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in ALL))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/gap-split/measure-v1", "approximate": False,
        "note": "seen period; development only. How much of the gap itself is explained was looked at for 7 forms on 2020-2025 before freezing"})
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "SPLIT_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    x, key, learn = columns(data), pd.Index(R._key(data)), data.half.isin(ALL).to_numpy()
    rows = data.loc[learn].reset_index(drop=True)
    form = F.values(rows, "", ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    with ThreadPoolExecutor(4) as pool:
        w = dict(zip(x, pool.map(lambda a: CM.weights(rows, form, x[a][learn], HALVES), x), strict=True))
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out, arms = {}, ("base", *CANDIDATES, CONTROL)
    for name, t, prefix, halves in (("foundation_2020_2025", rows.loc[rows.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, at = F.values(t, prefix, halves, {"base": M.home("base")}, WM.text(t))["base"], key.get_indexer(R._key(t))
        require((at >= 0).all(), "SPLIT_ROWS")
        v = {a: CM.add(t, v36, x[a][at], {h: w[a][h] for h in halves}) for a in arms}
        out[name] = F.compared(t, v, arms)
        for a in CANDIDATES:
            out[name][a] |= {"versus_shuffled": P.compare(t, v[CONTROL], v[a])[0], "versus_v36": P.compare(t, v36, v[a])[0]}
    own, late = out["foundation_2020_2025"], out["registered_2024_2025"]
    improved = {a: M.passes(own[a], late[a]) for a in CANDIDATES}
    good = [a for a, m in improved.items() if m]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-gap-split-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id[rows.half.isin(HALVES)].nunique()),
                   "improved": improved, "chosen": chosen, "verdict": "CONTINUE" if good else "CLOSED",
                   "weights": {a: {h: [list(map(float, z)) for z in k] for h, k in w[a].items()} for a in w}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    r = score(a.output)
    print(r["verdict"], r["chosen"], r["improved"], r["races"])
    for name in ("foundation_2020_2025", "registered_2024_2025"):
        for arm, v in r[name].items():
            print(name, arm, *(f"\n   {k} {P.brief(x)}" for k, x in v.items() if k != "by_half"))
    for arm in CANDIDATES:
        print(arm, *(f"\n  {h} {P.brief(v)}" for h, v in r["foundation_2020_2025"][arm]["by_half"].items()))
        print(*(f"  {h} {np.round(z[0], 2)} {np.round(z[1], 2)}" for h, z in r["weights"][arm].items()), sep="\n")


if __name__ == "__main__":
    main()
