"""馬体重の列(body_weight)を v36 の形に足すと良くなるかを、2019〜25 年で測る(開発・採否には使わない)。

- 相手(base):v36 の形 = v35 の段(156 列)+過去走の文章の点数 0.5 倍。今の土台にも段にも馬体重は 1 つも入っていない。
- 候補 past :段の入力に、前走までの体重の 6 列を足して学び直す(朝の予測に使える)。
- 候補 today:past に当日の体重の 6 列も足す(発走の約 60〜70 分前から使える)。
- 対照:past_shuffled・today_shuffled = 同じ列をレースの中で馬どうし入れ替える。列を増やしたことだけで動く分を見る。
- 文章の点数の足し方・段の重みは v36 のまま。どの段も、採点する半期より前の全部の半期(2011-01〜)だけで学ぶ。
- 採点:土台(S+K)の予測の上・2019-01〜2025-12 の 14 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定・候補ごと):どれか 1 つの指標で、base との差と自分の対照との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、全体でも芝・ダート別でも、下端が 0 を超える指標がないこと。
  満たした候補だけを確認に進める。列の取捨はしない。

    live/.venv/bin/python -m scripts.stable_base2007.weight_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.weight_measure fit --arm past --halves 2019-01 2019-07
    live/.venv/bin/python -m scripts.stable_base2007.weight_measure score --output artifacts/stable-base2007/body-weight/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import body_weight as W
from . import flow_measure as F
from . import place_stage as P
from . import second_stage as S
from . import second_stage_display, skb_confirm
from . import second_stage_registered as R
from . import skb_measure as M
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/body-weight-develop-2019-2025.json"
ARMS = ("past", "today", "past_shuffled", "today_shuffled")
HALVES, LATE = M.HALVES, M.LATE
ID = "body-weight-on-v36-form-2019-2025"
CODE = (*F.CODE, "scripts/stable_base2007/body_weight.py", "scripts/stable_base2007/weight_measure.py")


def extra(data, arm):
    name = arm.removesuffix("_shuffled")
    f = W.features(data, pd.read_parquet(W.HOME / "runs.parquet"), name)
    if arm != name:
        f[:] = M.shuffle(f.to_numpy(), data.race_id.to_numpy())
    return f


def fit(arm, halves, *, threads=5, home=W.HOME):
    data, _ = P.frame()
    f = extra(data, arm)
    data = pd.concat([data, f], axis=1)
    columns = [*P.confirm.inputs(), *f.columns]
    x = S.matrix(data, columns)
    params = {**S.PARAMS, **P.SHAPES[M.SHAPE]["params"], "objective": "binary", "num_threads": threads}
    keys = data[["race_date", "race_id", "horse_id", "horse_number", "half"]]
    for half in halves:
        test, earlier = data.half.eq(half).to_numpy(), data.half.lt(half).to_numpy()
        paths = {s: Path(home) / arm / "scores" / s / f"{half}.parquet" for s in ("win", M.SHAPE)}
        require(not any(p.exists() for p in paths.values()), "WEIGHT_SCORES_EXIST")
        for p in paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        add = second_stage_display.stage_add(data, columns, targets=(half,))
        out = keys.loc[test].copy()
        for head, label in zip(P.HEADS[1:], P.LABELS[1:], strict=True):
            sample = lgb.Dataset(x.loc[earlier], data.loc[earlier, label].to_numpy(float),
                                 init_score=P._logit(data.loc[earlier, head].to_numpy(float)))
            out[label] = lgb.train(params, sample, P.SHAPES[M.SHAPE]["rounds"]).predict(x.loc[test], raw_score=True)
        keys.loc[test].assign(win=add[test]).to_parquet(paths["win"])
        out.to_parquet(paths[M.SHAPE])
        print(arm, half, flush=True)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "WEIGHT_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-body-weight-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "selection", "question": "do body-weight columns (past runs / same day) improve the v36 form's stages",
        "arms": {"candidates": ["past", "today"], "controls": ["past_shuffled", "today_shuffled"], "reference": "base"},
        "columns": W.COLUMNS, "halves": list(HALVES), "mix": M.MIX, "weights": R.WEIGHTS, "text_weight": skb_confirm.WEIGHT,
        "rule": __doc__.split("続ける条件")[1].split("\n\n")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            W.HOME / "runs.parquet", K.HOME / "features.parquet",
            *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in HALVES))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": body["question"], "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2,
        "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/body-weight/measure-v1", "approximate": False, "note": "seen period; development only",
    })
    return body["protocol_sha"]


def text(rows, path=K.HOME / "features.parquet"):
    f = pd.read_parquet(path, columns=["race_id", "horse_id", *K.SCORES])
    f = f.set_index(R._key(f)).reindex(R._key(rows)).reset_index(drop=True)
    return pd.DataFrame({"win": f.skb_text_win_mean3, "top3": f.skb_text_top3_mean3})


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "WEIGHT_OUTPUT_EXISTS")
    data, _ = P.frame()
    rows = data.loc[data.half.isin(HALVES)].reset_index(drop=True)
    rows["track"] = rows.track_code.map({1: "turf", 2: "dirt"})
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    homes = {"base": M.home("base"), **{a: W.HOME / a for a in ARMS}}
    out = {}
    for name, t, prefix, halves in (("foundation_2019_2025", rows, "", HALVES), ("registered_2024_2025", registered, "new_", LATE)):
        v = F.values(t, prefix, halves, homes, text(t))
        out[name] = F.compared(t, v, ("base", *ARMS))
        every = np.ones(len(t), bool)
        for a, b in (("past", "past_shuffled"), ("today", "today_shuffled"), ("today", "past")):
            key = "versus_shuffled" if b.endswith("shuffled") else "versus_past"
            out[name][a][key] = P.compare(t.loc[every].reset_index(drop=True), v[b], v[a])[0]
    improved = {a: M.passes(out["foundation_2019_2025"][a], out["registered_2024_2025"][a]) for a in ("past", "today")}
    report = seal({"schema": "stable-base2007-body-weight-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id.nunique()),
                   "improved": improved, "verdict": "CONTINUE" if any(improved.values()) else "CLOSED", **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in ("past", "today")
                           for m, v in out["foundation_2019_2025"][a]["versus_base"].items()},
             "goes on: " + ", ".join(a for a, m in improved.items() if m) if any(improved.values()) else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=5)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["improved"], r["races"])
        for name in ("foundation_2019_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(x)}" for k, x in v.items() if k != "by_half"))
        for arm in ("past", "today"):
            print(arm, *(f"\n  {h} {P.brief(v)}" for h, v in r["foundation_2019_2025"][arm]["by_half"].items()))


if __name__ == "__main__":
    main()
