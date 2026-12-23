"""過去走 8 走を「今回との近さ」で重みづけして読む点数(run_pool)が、v38 の形より良いかを 2020〜25 年で測る(開発・採否には使わない)。

- 相手(base):v38 の形 = v36 の形に market_carry の 4 列を直接足したもの。
- 候補 pool:近さの重みを全部(9 つ)学ぶ。候補 plain:日数と何走前かだけで重みを決める(条件の近さを使わない=対照も兼ねる)。
- 足し方:4 列の重みと run_pool の係数を同時に学び、点数を v36 の形の値に直接足す(1 着は対数・2 着以内と 3 着以内はロジット。後の 2 つは同じ点数)。
  係数は採点する半期より前(2019-01〜)の v36 の形の値の上だけで決める。
- 対照 pool_shuffled:過去走の束をレースの中で馬どうし入れ替えて、同じように学び直す。
- 採点:土台(S+K)の予測の上・2020-01〜2025-12 の 12 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定・候補ごと):どれか 1 つの指標で、base との差と対照との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、全体でも芝・ダート別でも、下端が 0 を超える指標がないこと。
  両方が満たしたら、1 着の差が小さい(良い)ほうの 1 つだけを確認に進める。

注意:この期間は何度も使った。固定の前に見たのは、2019-01〜2020-06 で学んだときの当てはまり(学習に使ったレースの損失)と係数だけ。
縮め方はその後で、損失の減りの多くが当てはめすぎと見て、係数の大きさの見当から決めた(候補どうしの比較や学習外の採点はしていない)。

    live/.venv/bin/python -m scripts.stable_base2007.pool_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.pool_measure fit --arm pool --halves 2020-01 2020-07
    live/.venv/bin/python -m scripts.stable_base2007.pool_measure score --output artifacts/stable-base2007/run-pool/measure-v1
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

from . import carry_measure as CM
from . import flow_measure as F
from . import place_stage as P
from . import run_pool as RP
from . import second_stage_registered as R
from . import skb_after
from . import skb_measure as M
from . import skb_text as K
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/run-pool-develop-2020-2025.json"
CANDIDATES, CONTROL = ("pool", "plain"), "pool_shuffled"
ARMS = (*CANDIDATES, CONTROL)
ALL, LATE, HALVES = CM.ALL, CM.LATE, CM.HALVES
ID = "run-pool-over-v38-form-2020-2025"
CODE = (*CM.CODE, "scripts/stable_base2007/run_pool.py", "scripts/stable_base2007/pool_measure.py")


def material(data, arm):
    """The run tensors in the order of `data` (the foundation frame), and the carry columns."""
    keys = pd.read_parquet(RP.HOME / "rows.parquet")
    require(all((keys[c].to_numpy() == data[c].astype(str).to_numpy()).all() for c in keys), "POOL_ROWS")
    with np.load(RP.HOME / "tensors.npz") as z:
        t = tuple(z[k] for k in ("value", "known", "context", "there"))
    if arm == CONTROL:
        order = M.shuffle(np.arange(len(data)), data.race_id.to_numpy())
        t = tuple(x[order] for x in t)
    return t, CM.extra(data, "direct").fillna(0).to_numpy(float)


def learn(rows, form, t, x, *, conditional):
    """(win coefficients, place coefficients) from whole races with their v36-form values."""
    race, won = rows.race_id.to_numpy(), rows.win.to_numpy(float)
    win = RP.fit(t, x, RP.winner_loss(form[:, 0], won, race), len(pd.unique(race)), conditional=conditional)
    place = RP.fit(t, x, RP.place_loss(form[:, 2], rows.top3.to_numpy(float), race), len(rows), conditional=conditional)
    return win, place


def fit(arm, halves):
    data, _ = P.frame()
    t, x = material(data, arm)
    known = data.half.isin(ALL).to_numpy()
    rows = data.loc[known].reset_index(drop=True)
    form = F.values(rows, "", ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    t, x = tuple(a[known] for a in t), x[known]
    for half in halves:
        path = RP.HOME / "develop" / arm / f"{half}.json"
        require(not path.exists(), "POOL_FIT_EXISTS")
        m = rows.half.lt(half).to_numpy()
        win, place = learn(rows.loc[m].reset_index(drop=True), form[m], tuple(a[m] for a in t), x[m], conditional=arm != "plain")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"win": win.tolist(), "place": place.tolist()}))
        print(arm, half, int(m.sum()), flush=True)


def score_of(w, t, x):
    return x @ w[:x.shape[1]] + RP.predict(w[x.shape[1]:], t)


def add(rows, form, t, x, w):
    """The scores put on the v36-form values, each half with its own coefficients {half: (win, place)}."""
    s = np.full((len(rows), 2), np.nan)
    for half, pair in w.items():
        m = rows.half.eq(half).to_numpy()
        for i in (0, 1):
            s[m, i] = score_of(np.asarray(pair[i]), tuple(a[m] for a in t), x[m])
    require(np.isfinite(s).all(), "POOL_HALF_WITHOUT_WEIGHTS")
    return skb_after.direct(rows, form, pd.DataFrame(s, columns=["win", "top3"]), 1.0)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (RP.HOME / "develop").exists(), "POOL_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-run-pool-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does reading eight past runs with learned closeness to today's conditions improve the v38 form",
        "arms": {"candidates": list(CANDIDATES), "controls": [CONTROL], "reference": "base"}, "runs": RP.RUNS, "heads": RP.HEADS, "items": RP.ITEMS,
        "context": RP.CONTEXT, "spread": RP.SPREAD, "lag_days": K.LAG_DAYS, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            RP.HOME / "tensors.npz", RP.HOME / "rows.parquet", CM.G.PANEL, K.HOME / "features.parquet",
            *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in ALL))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-pool/measure-v1", "approximate": False,
        "note": "seen period; development only. Before freezing only the in-sample loss of one training window was looked at"})
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "POOL_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    key, known = pd.Index(R._key(data)), data.half.isin(ALL).to_numpy()
    made = {a: material(data, a) for a in ("pool", CONTROL)}
    made["plain"] = made["pool"]
    rows = data.loc[known].reset_index(drop=True)
    form = F.values(rows, "", ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    base = CM.weights(rows, form, made["pool"][1][known], HALVES)
    fits = {a: {h: json.loads((RP.HOME / "develop" / a / f"{h}.json").read_text()) for h in HALVES} for a in ARMS}
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out = {}
    for name, q, prefix, halves in (("foundation_2020_2025", rows.loc[rows.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, at = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], key.get_indexer(R._key(q))
        require((at >= 0).all(), "POOL_ROWS")
        v = {"base": CM.add(q, v36, made["pool"][1][at], {h: base[h] for h in halves})}
        for a in ARMS:
            t, x = made[a]
            v[a] = add(q, v36, tuple(z[at] for z in t), x[at], {h: (fits[a][h]["win"], fits[a][h]["place"]) for h in halves})
        out[name] = F.compared(q, v, ("base", *ARMS))
        for a in CANDIDATES:
            out[name][a] |= {"versus_shuffled": P.compare(q, v[CONTROL], v[a])[0]}
        out[name]["pool"]["versus_plain"] = P.compare(q, v["plain"], v["pool"])[0]
    own, late = out["foundation_2020_2025"], out["registered_2024_2025"]
    improved = {a: M.passes(own[a], late[a]) for a in CANDIDATES}
    good = [a for a, m in improved.items() if m]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-run-pool-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id[rows.half.isin(HALVES)].nunique()),
                   "improved": improved, "chosen": chosen, "verdict": "CONTINUE" if good else "CLOSED", "coefficients": fits, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves)
    else:
        r = score(a.output)
        print(r["verdict"], r["chosen"], r["improved"], r["races"])
        for name in ("foundation_2020_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(x)}" for k, x in v.items() if k != "by_half"))
        for arm in CANDIDATES:
            print(arm, *(f"\n  {h} {P.brief(v)}" for h, v in r["foundation_2020_2025"][arm]["by_half"].items()))


if __name__ == "__main__":
    main()
