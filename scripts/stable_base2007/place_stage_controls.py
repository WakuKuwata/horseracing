"""専用の段(place_stage)の対照。採点の後の点検で、採否には使わない。補正を通した 2022〜23 年の予測で測る。

- shuffled:156 列をレースの中で馬どうし入れ替えて学び、予測する(馬の情報を壊す)。改善は消えるはず。
- shape_only:入力を土台の 3 つの確率・その順位・頭数だけにする(目盛り合わせだけで説明できるか)。

    live/.venv/bin/python -m scripts.stable_base2007.place_stage_controls fit --control shuffled --half 2022-01
    live/.venv/bin/python -m scripts.stable_base2007.place_stage_controls report --output artifacts/stable-base2007/place-stage/controls-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import place_stage as P
from . import second_stage as S
from .build import require

SHAPE, MIX = "long", {"top2": {"a": 0.2, "b": 1.0}, "top3": {"a": 0.2, "b": 1.0}}  # develop-v1
CONTROLS = ("shuffled", "shape_only")
HALVES = P.PERIODS["development"][4:]


def inputs(data, control):
    if control == "shape_only":
        x = pd.DataFrame({h: data[h].astype("float32") for h in P.HEADS})
        for h in P.HEADS:
            x["rank_" + h] = data.groupby("race_id")[h].rank(ascending=False).astype("float32")
        x["runners"] = data.groupby("race_id").win.transform("size").astype("float32")
        return x
    x = S.matrix(data, P.confirm.inputs())
    mixed = pd.Series(np.random.default_rng(20261222).random(len(data))).groupby(data.race_id.to_numpy()).rank(method="first")
    place = pd.DataFrame({"race": data.race_id.to_numpy(), "mixed": mixed.to_numpy(), "row": np.arange(len(data))})
    own = place.sort_values("race", kind="stable").row.to_numpy()
    other = place.sort_values(["race", "mixed"], kind="stable").row.to_numpy()
    source = np.empty(len(data), int)
    source[own] = other
    require((data.race_id.to_numpy()[source] == data.race_id.to_numpy()).all(), "PLACE_CONTROL_RACE")
    return x.iloc[source].set_axis(data.index)


def fit(control, half, threads=4, home=P.HOME):
    path = Path(home) / "scores" / f"control-{control}" / f"{half}.parquet"
    require(control in CONTROLS and half in HALVES and not path.exists(), "PLACE_CONTROL_FIT")
    data, _ = P.frame()
    data = data.loc[data.half.le(half)].reset_index(drop=True)
    x = inputs(data, control)
    earlier, test = data.half.lt(half).to_numpy(), data.half.eq(half).to_numpy()
    out = data.loc[test, ["race_date", "race_id", "horse_id", "horse_number", "half"]].copy()
    params = {**S.PARAMS, **P.SHAPES[SHAPE]["params"], "objective": "binary", "num_threads": threads}
    for head, label in zip(P.HEADS[1:], P.LABELS[1:], strict=True):
        sample = lgb.Dataset(x.loc[earlier], data.loc[earlier, label].to_numpy(float),
                             init_score=P._logit(data.loc[earlier, head].to_numpy(float)))
        out[label] = lgb.train(params, sample, P.SHAPES[SHAPE]["rounds"]).predict(x.loc[test], raw_score=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)


def report(output, ledger=vl.LEDGER):
    output = Path(output).resolve()
    chain = P.chained()
    result = {}
    for name in (SHAPE, *(f"control-{c}" for c in CONTROLS)):
        add = P.attach(chain, name, HALVES)
        found = P.search(chain, "new_", add, np.ones(len(chain), bool))
        # the control's best case: v34's a = 0.8 plus whichever b is best on these very rows
        extra = {lab: {"a": 0.8, "b": float(min(P.GRID_B, key=lambda b, lab=lab: found[(lab, 0.8, b)]))} for lab in P.LABELS[1:]}
        result[name] = {"at_the_chosen_mix": P.compare(chain, *P.move(chain, "new_", add, MIX)[:2])[0],
                        "best_b_next_to_v34": {"mix": extra, "result": P.compare(chain, *P.move(chain, "new_", add, extra)[:2])[0]}}
    out = seal({"schema": "stable-base2007-place-stage-controls-v1", "scored": "2022-2023 chained (seen)", "result": result,
                "code": {f"scripts/stable_base2007/{n}.py": file_sha(P.ROOT / f"scripts/stable_base2007/{n}.py")
                         for n in ("place_stage", "place_stage_controls")}}, "report_sha")
    ArtifactStore(output).write_json("report.json", out)
    vl.note({"id": f"base2007-place-stage-{output.name}", "recorded": dt.date.today().isoformat(), "family": "stable-flat",
             "surfaces": ["turf", "dirt"], "role": "diagnostic", "question": "controls for the place stages: shuffled inputs, probability shape only",
             "periods": [{"from": "2022-01-01", "until": "2024-01-01"}], "comparisons": 2, "protocol": None, "frozen_before_scoring": False,
             "result": {"verdict": "OTHER", "label": None, "metrics": {
                 f"{c}:{m}": [v["delta"], *v["ci95"]] for c in CONTROLS
                 for m, v in result[f"control-{c}"]["best_b_next_to_v34"]["result"].items()}},
             "decision": None, "source": str(output.relative_to(P.ROOT)), "approximate": False,
             "note": "after the 2024-2026 score; not used for any choice"}, ledger)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--control", required=True, choices=CONTROLS)
    f.add_argument("--half", required=True)
    sub.add_parser("report").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "fit":
        fit(a.control, a.half)
        return
    for name, r in report(a.output)["result"].items():
        print(name, "chosen", P.brief(r["at_the_chosen_mix"]))
        print("   best b", r["best_b_next_to_v34"]["mix"], P.brief(r["best_b_next_to_v34"]["result"]))


if __name__ == "__main__":
    main()
