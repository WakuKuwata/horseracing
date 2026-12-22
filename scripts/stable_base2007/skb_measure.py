"""過去走の特記(skb_text)を v35 の段の入力に足すと良くなるかを、2019〜25 年で測る(開発・採否には使わない)。

- 相手(base):v35 と同じ形の段(1 着の段 100 本+着内の段 200 本・今の 156 列)。
- 候補:同じ段に列を足して学び直す。both = 項目+文章の点数(主)、items = 項目だけ(副)。
- 対照:shuffled = both の列だけをレースの中で馬どうし入れ替える。列を増やしたことだけで動く分を見る。
- どの段も、採点する半期より前の全部の半期(2011-01〜)だけで学ぶ。足す重みは v35 のまま(選び直さない)。
- 採点:土台(S+K)の予測の上・2019-01〜2025-12 の 14 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定):どれか 1 つの指標で、base との差と shuffled との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、芝・ダートを合わせた値でも別々でも、下端が 0 を超える指標がないこと。
  both も items も満たさなければ打ち切る。

    live/.venv/bin/python -m scripts.stable_base2007.skb_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.skb_measure fit --arm both --halves 2019-01 2019-07
    live/.venv/bin/python -m scripts.stable_base2007.skb_measure score --output artifacts/stable-base2007/skb-text/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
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
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/skb-text-develop-2019-2025.json"
HALVES = tuple(f"{y}-{m}" for y in range(2019, 2026) for m in ("01", "07"))
LATE = HALVES[-4:]
ARMS = ("base", "items", "both", "shuffled")
SHAPE = "long"
MIX = {"top2": {"a": 0.2, "b": 1.0}, "top3": {"a": 0.2, "b": 1.0}}  # v35
ID = "skb-text-on-v35-stages-2019-2025"
CODE = tuple(f"scripts/stable_base2007/{n}.py" for n in (
    "skb_measure", "skb_text", "place_stage", "second_stage", "second_stage_display", "second_stage_confirm",
    "second_stage_registered", "market_gap", "stage2", "develop", "candidates"))


def home(arm):
    return K.HOME / "arms" / arm


def shuffle(values, race, seed=20261222):
    """Row numbers that move whole rows between the horses of the same race."""
    mixed = pd.Series(np.random.default_rng(seed).random(len(race))).to_numpy()
    own = np.lexsort((np.arange(len(race)), race))
    other = np.lexsort((mixed, race))
    source = np.empty(len(race), int)
    source[own] = other
    require((np.asarray(race)[source] == np.asarray(race)).all(), "SKB_SHUFFLE_RACE")
    return values[source]


def table(arm):
    """The stage's rows with this arm's extra columns."""
    data, _ = P.frame()
    if arm == "base":
        return data, []
    names = K.COLUMNS["items" if arm == "items" else "both"]
    f = pd.read_parquet(K.HOME / "features.parquet", columns=["race_id", "horse_id", *names])
    require((R._key(f).to_numpy() == R._key(data).to_numpy()).all(), "SKB_FEATURE_ROWS")
    values = f[names].to_numpy("float32")
    if arm == "shuffled":
        values = shuffle(values, data.race_id.to_numpy())
    return pd.concat([data, pd.DataFrame(values, columns=names, index=data.index)], axis=1), names


def fit(arm, halves, threads=4):
    protocol()
    data, extra = table(arm)
    columns = [*P.confirm.inputs(), *extra]
    x = S.matrix(data, columns)
    params = {**S.PARAMS, **P.SHAPES[SHAPE]["params"], "objective": "binary", "num_threads": threads}
    keys = data[["race_date", "race_id", "horse_id", "horse_number", "half"]]
    for half in halves:
        test, earlier = data.half.eq(half).to_numpy(), data.half.lt(half).to_numpy()
        for name in ("win", SHAPE):
            (home(arm) / "scores" / name).mkdir(parents=True, exist_ok=True)
            require(not (home(arm) / "scores" / name / f"{half}.parquet").exists(), "SKB_SCORES_EXIST")
        add = second_stage_display.stage_add(data, columns, targets=(half,))
        keys.loc[test].assign(win=add[test]).to_parquet(home(arm) / "scores/win" / f"{half}.parquet")
        out = keys.loc[test].copy()
        for head, label in zip(P.HEADS[1:], P.LABELS[1:], strict=True):
            sample = lgb.Dataset(x.loc[earlier], data.loc[earlier, label].to_numpy(float),
                                 init_score=P._logit(data.loc[earlier, head].to_numpy(float)))
            out[label] = lgb.train(params, sample, P.SHAPES[SHAPE]["rounds"]).predict(x.loc[test], raw_score=True)
        out.to_parquet(home(arm) / "scores" / SHAPE / f"{half}.parquet")
        print(arm, half, flush=True)


def borrow():
    """The base arm from 2020 on is v35's own development: copy those scores instead of fitting them again."""
    for name in ("win", SHAPE):
        (home("base") / "scores" / name).mkdir(parents=True, exist_ok=True)
        for half in HALVES[2:]:
            shutil.copyfile(P.HOME / "scores" / name / f"{half}.parquet", home("base") / "scores" / name / f"{half}.parquet")


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "SKB_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-skb-text-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "selection", "question": "do JRDB comments on past runs (SKB) improve v35's stages",
        "arms": {"primary": "both", "secondary": "items", "control": "shuffled", "reference": "base"},
        "columns": K.COLUMNS, "words": {"paddock": K.PADDOCK, "leg": K.LEG, "race": K.RACE}, "lag_days": K.LAG_DAYS,
        "text_strength": K.strength(), "strength_chosen_on": "2013-2018", "halves": list(HALVES), "mix": MIX,
        "weights": R.WEIGHTS, "rule": __doc__.split("続ける条件")[1].split("\n\n")[0],
        "features": json.loads((K.HOME / "features.json").read_text()),
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": body["question"], "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2,
        "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/skb-text/measure-v1", "approximate": False,
        "note": "seen period; development only",
    })
    return body["protocol_sha"]


def protocol(path=PROTOCOL):
    p = json.loads(path.read_text())
    require(p == seal({k: v for k, v in p.items() if k != "protocol_sha"}, "protocol_sha"), "SKB_PROTOCOL_SHA")
    changed = [f for f, sha in p["code"].items() if file_sha(ROOT / f) != sha]
    require(not changed and file_sha(K.HOME / "features.parquet") == p["features"]["sha256"], f"SKB_CHANGED: {changed}")
    return p


def values(rows, prefix, halves):
    return {arm: P.move(rows, prefix, P.attach(rows, SHAPE, halves, home(arm)), MIX)[1] for arm in ARMS}


def compared(rows, v):
    part = lambda a, b, m: P.compare(rows.loc[m].reset_index(drop=True), v[b][m], v[a][m])[0]  # noqa: E731
    every = np.ones(len(rows), bool)
    out = {}
    for arm in ARMS[1:]:
        out[arm] = {"versus_base": part(arm, "base", every),
                    **{t: part(arm, "base", rows.track.eq(t).to_numpy()) for t in ("turf", "dirt")},
                    "by_half": {h: part(arm, "base", rows.half.eq(h).to_numpy()) for h in sorted(rows.half.unique())}}
        if arm != "shuffled":
            out[arm]["versus_shuffled"] = part(arm, "shuffled", every)
    return out


def passes(own, late):
    harm = any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
    return [] if harm else [m for m in R.METRICS if own["versus_base"][m]["ci95"][1] < 0
                            and own["versus_shuffled"][m]["ci95"][1] < 0 and late["versus_base"][m]["delta"] < 0]


def score(output):
    p, output = protocol(), Path(output).resolve()
    require(not output.exists(), "SKB_OUTPUT_EXISTS")
    data, _ = P.frame()
    rows = data.loc[data.half.isin(HALVES)].reset_index(drop=True)
    rows["track"] = rows.track_code.map({1: "turf", 2: "dirt"})
    require(rows.track.notna().all(), "SKB_TRACK")
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    own, late = compared(rows, values(rows, "", HALVES)), compared(registered, values(registered, "new_", LATE))
    improved = {arm: passes(own[arm], late[arm]) for arm in ("both", "items")}
    report = seal({"schema": "stable-base2007-skb-text-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id.nunique()),
                   "tracks": rows.groupby("track").race_id.nunique().to_dict(), "improved": improved,
                   "verdict": "CONTINUE" if any(improved.values()) else "CLOSED",
                   "foundation_2019_2025": own, "registered_2024_2025": late}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in ("both", "items") for m, v in own[a]["versus_base"].items()},
             "goes on" if any(improved.values()) else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("borrow")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=4)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "borrow":
        borrow()
    elif a.command == "fit":
        fit(a.arm, a.halves, a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["improved"], r["races"], r["tracks"])
        for name in ("foundation_2019_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, json.dumps({k: P.brief(x) for k, x in v.items() if k != "by_half"}, ensure_ascii=False))
        for h, v in r["foundation_2019_2025"]["both"]["by_half"].items():
            print(h, P.brief(v))


if __name__ == "__main__":
    main()
