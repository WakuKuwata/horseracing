"""過去走のレースの流れ(JRDB の SRB から作った 18 列)を v36 の形に足すと良くなるかを、2019〜25 年で測る(開発・採否には使わない)。

- 18 列:`scripts/roi_loop/info_screen/srb.py` の 9 つの値(4 角での先頭との差・外を回った度合い・3〜4 角で詰めた差・流れ・
  流れや前残りの日に逆らった度合い・不利な馬場を通ったか)× 前走と近 3 走の平均。7 日以上前の平地の走だけ。1 走ごとの表から引く。
- 相手(base):v36 の形 = v35 の段(1 着の段 100 本+着内の段 200 本・156 列)+過去走の文章の点数 0.5 倍。
- 候補(flow):段の入力に 18 列を足して学び直す。文章の点数の足し方・段の重みは v36 のまま(選び直さない)。
- 対照(shuffled):18 列だけをレースの中で馬どうし入れ替える。列を増やしたことだけで動く分を見る。
- どの段も、採点する半期より前の全部の半期(2011-01〜)だけで学ぶ。
- 採点:土台(S+K)の予測の上・2019-01〜2025-12 の 14 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定):どれか 1 つの指標で、base との差と shuffled との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、全体でも芝・ダート別でも、下端が 0 を超える指標がないこと。満たさなければ打ち切る。

    live/.venv/bin/python -m scripts.stable_base2007.flow_measure check
    live/.venv/bin/python -m scripts.stable_base2007.flow_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.flow_measure fit --arm flow --halves 2019-01 2019-07
    live/.venv/bin/python -m scripts.stable_base2007.flow_measure score --output artifacts/stable-base2007/flow/measure-v1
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

from . import place_stage as P
from . import second_stage as S
from . import second_stage_display
from . import second_stage_registered as R
from . import skb_after, skb_confirm
from . import skb_measure as M
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/flow"
PROTOCOL = ROOT / "docs/validation-ledger/flow-develop-2019-2025.json"
SOURCE = ROOT / "artifacts/roi_loop/info_screen/srb"
RUN = ("gap4", "lane", "move", "shape", "ag_pace", "ag_race", "ag_day", "ag_lane4", "ag_straight")
COLUMNS = [f"r_{w}_{c}" for w in ("prev", "mean3") for c in RUN]
ARMS = ("base", "flow", "shuffled")
HALVES, LATE = M.HALVES, M.LATE
ID = "flow-on-v36-form-2019-2025"
CODE = (*skb_confirm.CODE, "scripts/stable_base2007/flow_measure.py", "scripts/roi_loop/info_screen/srb.py")


def extra(data, arm, lag=K.LAG_DAYS):
    """The 18 columns in the order of `data`: the last flat run at least `lag` days old, and the mean of the last three."""
    runs = pd.read_parquet(SOURCE / "runs.parquet").rename(columns={"race_date": "day"})
    runs = runs.sort_values(["horse_id", "day"], kind="stable").reset_index(drop=True)
    last, mean = K.last_and_mean(runs[list(RUN)].to_numpy(float), K.link(data.reset_index(drop=True), runs, lag))
    values = np.column_stack([last, mean]).astype("float32")
    if arm == "shuffled":
        values = M.shuffle(values, data.race_id.to_numpy())
    return pd.DataFrame(values, columns=COLUMNS, index=data.index)


def check():
    """Our rows against the other study's table (round 14), which was looked up another way; it lacks a single race of ours."""
    data, _ = P.frame()
    f = pd.read_parquet(SOURCE / "features.parquet", columns=["race_id", "horse_id", *COLUMNS])
    f.index = R._key(f)
    known = R._key(data).isin(f.index).to_numpy()
    want, have = f.loc[R._key(data)[known], COLUMNS].to_numpy(float), extra(data, "flow").to_numpy(float)
    require((np.isfinite(want) == np.isfinite(have[known])).all(), "FLOW_CHECK_MISSING")
    gap = float(np.nanmax(np.abs(want - have[known])))
    require(gap < 1e-5 and data.loc[~known, "race_id"].nunique() <= 1, f"FLOW_CHECK_VALUES: {gap}")
    return {"rows": len(data), "not_in_the_table": int((~known).sum()), "max_gap": gap,
            "known": {c: round(float(k), 3) for c, k in zip(COLUMNS, np.isfinite(have).mean(0), strict=True)}}


def fit(arm, halves, *, threads=4, home=HOME):
    require(arm in ARMS[1:], "FLOW_ARM")
    data, _ = P.frame()
    data = pd.concat([data, extra(data, arm)], axis=1)
    columns = [*P.confirm.inputs(), *COLUMNS]
    x = S.matrix(data, columns)
    params = {**S.PARAMS, **P.SHAPES[M.SHAPE]["params"], "objective": "binary", "num_threads": threads}
    keys = data[["race_date", "race_id", "horse_id", "horse_number", "half"]]
    for half in halves:
        test, earlier = data.half.eq(half).to_numpy(), data.half.lt(half).to_numpy()
        paths = {name: Path(home) / arm / "scores" / name / f"{half}.parquet" for name in ("win", M.SHAPE)}
        require(not any(p.exists() for p in paths.values()), "FLOW_SCORES_EXIST")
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
    require(not path.exists(), "FLOW_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-flow-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "selection", "question": "do the race-flow columns of past runs (SRB) improve the v36 form's stages",
        "arms": {"primary": "flow", "control": "shuffled", "reference": "base"}, "columns": COLUMNS, "halves": list(HALVES),
        "mix": M.MIX, "weights": R.WEIGHTS, "text_weight": skb_confirm.WEIGHT, "rule": __doc__.split("続ける条件")[1].split("\n\n")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            SOURCE / "runs.parquet", K.HOME / "features.parquet",
            *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in HALVES))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": body["question"], "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 1,
        "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/flow/measure-v1", "approximate": False,
        "note": "seen period; development only. The same columns improved another model (roi-loop round 14) on 2010-2026",
    })
    return body["protocol_sha"]


def protocol(path=PROTOCOL):
    p = json.loads(path.read_text())
    require(p == seal({k: v for k, v in p.items() if k != "protocol_sha"}, "protocol_sha"), "FLOW_PROTOCOL_SHA")
    changed = [f for part in ("files", "code") for f, sha in p[part].items() if file_sha(ROOT / f) != sha]
    require(not changed, f"FLOW_CHANGED: {changed}")
    return p


def values(rows, prefix, halves, homes, text):
    """{arm: n x 3}: the v36 form with each arm's stages. `text`: the two text scores, in the order of `rows`."""
    return {arm: skb_after.direct(rows, P.move(rows, prefix, P.attach(rows, M.SHAPE, halves, home), M.MIX)[1], text, skb_confirm.WEIGHT)
            for arm, home in homes.items()}


def compared(rows, v, arms=ARMS):
    part = lambda a, b, m: P.compare(rows.loc[m].reset_index(drop=True), v[b][m], v[a][m])[0]  # noqa: E731
    every, out = np.ones(len(rows), bool), {}
    for arm in arms[1:]:
        out[arm] = {"versus_base": part(arm, "base", every), **{t: part(arm, "base", rows.track.eq(t).to_numpy()) for t in ("turf", "dirt")},
                    "by_half": {h: part(arm, "base", rows.half.eq(h).to_numpy()) for h in sorted(rows.half.unique())}}
    if "shuffled" in arms:
        out["flow"]["versus_shuffled"] = part("flow", "shuffled", every)
    return out


def score(output):
    p, output = protocol(), Path(output).resolve()
    require(not output.exists(), "FLOW_OUTPUT_EXISTS")
    data, _ = P.frame()
    rows = data.loc[data.half.isin(HALVES)].reset_index(drop=True)
    rows["track"] = rows.track_code.map({1: "turf", 2: "dirt"})
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    f = pd.read_parquet(K.HOME / "features.parquet", columns=["race_id", "horse_id", *K.SCORES])
    f.index = R._key(f)
    homes = {"base": M.home("base"), "flow": HOME / "flow", "shuffled": HOME / "shuffled"}
    out = {}
    for name, t, prefix, halves in (("foundation_2019_2025", rows, "", HALVES), ("registered_2024_2025", registered, "new_", LATE)):
        text = f.reindex(R._key(t)).reset_index(drop=True)
        text = pd.DataFrame({"win": text.skb_text_win_mean3, "top3": text.skb_text_top3_mean3})
        out[name] = compared(t, values(t, prefix, halves, homes, text))
    improved = M.passes(out["foundation_2019_2025"]["flow"], out["registered_2024_2025"]["flow"])
    report = seal({"schema": "stable-base2007-flow-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id.nunique()),
                   "improved": improved, "verdict": "CONTINUE" if improved else "CLOSED", **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {m: [v["delta"], *v["ci95"]] for m, v in out["foundation_2019_2025"]["flow"]["versus_base"].items()},
             "goes on" if improved else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS[1:])
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=4)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "check":
        print(json.dumps(check()))
    elif a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        protocol()
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["improved"], r["races"])
        for name in ("foundation_2019_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, json.dumps({k: P.brief(x) for k, x in v.items() if k != "by_half"}, ensure_ascii=False))
        for h, v in r["foundation_2019_2025"]["flow"]["by_half"].items():
            print(h, P.brief(v))


if __name__ == "__main__":
    main()
