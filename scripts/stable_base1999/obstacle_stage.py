"""障害の K 入りの土台の後ろに「着順で学ぶ補正の段」を置く候補(2026-12-20)。

平地で合格した段(228・`stable_base2007.second_stage`)と同じ形を障害で試す。
- 土台は K 入り・1999 年からの表・学習も 1999 年から(`obstacle_develop` の `k` / table 1999 / history 1999)。
  2007〜10 年の取り置きで確かめるには、この形しか学習の年が足りない。
- 段の材料は、土台の「起点より前だけで学習した予測」と着順。material で 2003-01〜2017-07 の 30 起点を作り、
  2018-01〜2026-07 は開発の予測(`stable-obstacle1999/develop/k-t1999-h1999`)をそのまま使う。
  2007〜10 年の予測も作るが、ここでは採点しない(段の学習の材料としてだけ使う=当てはめの年と同じ扱い)。
- 段:土台の予測の対数を出発点にしたレース内 softmax で勝ち馬を学ぶ(`second_stage.fit`)。入力は土台の 132 列
  (75 列+K)。採点する半期 H の段は、H より前の半期の材料だけで学ぶ。
- 足し方は平地の確認と同じ(`second_stage_confirm.adjust`:重みは前の採点済みの半期で一番良かった値)。
- develop は既読の 2018〜26 年だけで採点し、台帳に selection として記録する。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage material --workers 6
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage develop --variant flat
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import second_stage as S
from scripts.stable_base2007 import second_stage_confirm as SC
from scripts.stable_obstacle2007 import develop as D

from . import obstacle_develop as OD

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-obstacle1999/stage"
MATERIAL = HOME / "material-v1"
DEVELOPMENT = ROOT / "artifacts/stable-obstacle1999/develop/k-t1999-h1999/predictions"
TABLE, HISTORY, FOUNDATION = "1999", "1999-01-01", "k"
MATERIAL_ANCHORS = tuple(dt.date(y, m, 1) for y in range(2003, 2018) for m in (1, 7))
KEYS, HEADS, LABELS = D.KEYS, D.HEADS, ("win", "top2", "top3")
FIRST_WEIGHTS = {"win": {"first": 0.5, "grid": [0.0, 1.5, 0.1]}, "place": {"first": 0.3, "grid": [0.0, 1.2, 0.1]}}
BASE_PARAMS = {k: v for k, v in S.PARAMS.items()}
VARIANTS = {
    "flat": {"rounds": 100, "params": {}},
    "mid": {"rounds": 100, "params": {"num_leaves": 15, "min_data_in_leaf": 100}},
    "small": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}},
    "small50": {"rounds": 50, "params": {"num_leaves": 7, "min_data_in_leaf": 50}},
    "small_recent8": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "recent": 8},
    "flat_recent8": {"rounds": 100, "params": {}, "recent": 8},
    "small_place": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "place": True},
    # as little material as the 2007-2010 window would have (8 halves at its start, 15 at its end)
    "small_place_recent8": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "place": True, "recent": 8},
    "small_place_recent12": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "place": True,
                             "recent": 12},
}
CODE = ("scripts/stable_base1999/obstacle_stage.py", "scripts/stable_base1999/obstacle_develop.py",
        "scripts/stable_obstacle2007/develop.py", "scripts/stable_base2007/second_stage.py",
        "scripts/stable_base2007/second_stage_confirm.py")


def require(condition, code):
    D.require(condition, code)


def material(output=MATERIAL, workers=6):
    """The K foundation's predictions for 2003-01..2017-07, each fitted before its half (as in development)."""
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_STAGE_MATERIAL_EXISTS")
    made = OD.predict(TABLE, HISTORY, FOUNDATION, MATERIAL_ANCHORS, workers)
    store = ArtifactStore(output)
    for key, (frame, _) in made.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    receipt = seal({
        "schema": "stable-obstacle1999-stage-material-v1", "table": TABLE, "history_from": HISTORY,
        "foundation": FOUNDATION, "anchors": [a.isoformat() for a in MATERIAL_ANCHORS],
        "fits": {k: i for k, (_, i) in made.items()},
        "files": {k: file_sha(output / f"predictions/{k}.parquet") for k in made},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "receipt_sha")
    store.write_json("receipt.json", receipt)
    return receipt


def _predictions():
    receipt = json.loads((MATERIAL / "receipt.json").read_text())
    require(receipt == seal({k: v for k, v in receipt.items() if k != "receipt_sha"}, "receipt_sha"), "OBSTACLE_STAGE_RECEIPT")
    files = [MATERIAL / f"predictions/{k}.parquet" for k in receipt["files"]]
    require(all(file_sha(f) == receipt["files"][f.stem] for f in files), "OBSTACLE_STAGE_MATERIAL_CHANGED")
    files += sorted(DEVELOPMENT.glob("*.parquet"))
    require(len({f.stem for f in files}) == len(files) == 48, "OBSTACLE_STAGE_HALVES")
    return pd.concat([pd.read_parquet(f).assign(half=f.stem[:7]) for f in files], ignore_index=True), receipt


def frame():
    """One row per horse: the foundation's prediction, its inputs (75 + K) and the finish labels."""
    pred, receipt = _predictions()
    rows, rows_receipt = D._load(OD.TABLES[TABLE])
    with patch.object(D.materials, "OUT", OD.MATERIALS[TABLE]):
        table = D._with_groups(rows, ("K",))
        columns = [*rows_receipt["numeric"], *D._columns("K")]
    data = pred.merge(table[[*KEYS, *LABELS, *columns]], on=KEYS, how="left", validate="one_to_one")
    require(data[list(LABELS)].notna().all().all(), "OBSTACLE_STAGE_LABELS")
    data = data.sort_values(["half", "race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    data["log_p"] = np.log(data.win_probability / data.groupby("race_id").win_probability.transform("sum"))
    return data, columns, rows, {"material": receipt["receipt_sha"], "rows": rows_receipt["receipt_sha"]}


def stage_scores(data, columns, halves, spec):
    """For each half in `halves`: a stage fitted on the earlier halves only (optionally the last `recent`), centred."""
    add = pd.Series(np.nan, index=data.index)
    gain = pd.Series(0.0, index=columns)
    every = sorted(data.half.unique())
    params = {**BASE_PARAMS, **spec["params"]}
    for half in halves:
        earlier = [h for h in every if h < half][-spec.get("recent", 10**6):]
        train = data.loc[data.half.isin(earlier)]
        model = S.fit(train, columns, rounds=spec["rounds"], params=params)
        test = data.half.eq(half)
        raw = pd.Series(model.predict(S.matrix(data.loc[test], columns), raw_score=True), index=data.index[test])
        add[test] = raw - raw.groupby(data.race_id[test]).transform("mean")
        gain += pd.Series(model.feature_importance("gain"), index=columns)
    return add, (gain / gain.sum()).sort_values(ascending=False)


def place_scores(data, columns, halves, spec, head, label):
    """A place stage: binary on the label, starting from the foundation's logit of `head`; not centred."""
    import lightgbm as lgb

    add = pd.Series(np.nan, index=data.index)
    every = sorted(data.half.unique())
    params = {**BASE_PARAMS, **spec["params"], "objective": "binary"}
    logit = np.log(data[head] / (1 - data[head]))
    for half in halves:
        earlier = data.half.isin([h for h in every if h < half][-spec.get("recent", 10**6):])
        sample = lgb.Dataset(S.matrix(data.loc[earlier], columns), data.loc[earlier, label].astype(float).to_numpy(),
                             init_score=logit[earlier].to_numpy())
        model = lgb.train(params, sample, spec["rounds"])
        test = data.half.eq(half)
        add[test] = model.predict(S.matrix(data.loc[test], columns), raw_score=True)
    return add


def with_place(data, cand, adds, weight):
    """Replace top2/top3 of `cand` by the place stages (logit + weight * score, race sums kept), order lifted."""
    out = cand.copy()
    scored = adds[HEADS[1]].notna()
    race = data.race_id[scored].to_numpy()
    for head in HEADS[1:]:
        p = data.loc[scored, head].to_numpy(float)
        moved = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + weight * adds[head][scored].to_numpy())))
        out[head] = S.keep_sum(moved, race, pd.Series(p).groupby(race).sum())
    out[HEADS[1]] = np.maximum(out[HEADS[1]].to_numpy(), out[HEADS[0]].to_numpy())
    out[HEADS[2]] = np.maximum(out[HEADS[2]].to_numpy(), out[HEADS[1]].to_numpy())
    return out


def fixed(data, add, weights):
    """The production form (`second_stage.apply`) with fixed weights, on the scored rows."""
    scored = add.notna()
    values = data.loc[scored, ["race_id", *HEADS]].reset_index(drop=True)
    out, counts = S.apply(values, add[scored].to_numpy(), dict(zip(HEADS, weights, strict=True)))
    return pd.concat([data.loc[scored, [*KEYS, "half"]].reset_index(drop=True), out], axis=1), counts


def _by_half(f):
    return {f"{h}-01": g.drop(columns="half").reset_index(drop=True) for h, g in f.groupby("half", sort=True)}


def develop(name, output, *, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_STAGE_OUTPUT_EXISTS")
    spec = VARIANTS[name]
    data, columns, rows, shas = frame()
    halves = [a.isoformat()[:7] for a in D.DEV_ANCHORS]
    add, gain = stage_scores(data, columns, halves, spec)
    scored = add.notna()
    base = data.loc[scored, ["race_date", *KEYS, "horse_number", "half", *HEADS]]
    cand, weights, crossed = SC.adjust(data, add, FIRST_WEIGHTS)
    result = {"chosen_weights": D.compare(rows, _by_half(base), _by_half(cand))}
    result["chosen_weights"]["weights"] = weights
    result["chosen_weights"]["raw_order_crossings"] = crossed
    for w in ((1.0, 0.8, 0.8), (0.5, 0.3, 0.3)):
        made, counts = fixed(data, add, w)
        result[f"fixed_{w[0]}_{w[1]}"] = {**D.compare(rows, _by_half(base), _by_half(made)), "apply": counts}
    if spec.get("place"):
        adds = {h: place_scores(data, columns, halves, spec, h, lab) for h, lab in zip(HEADS[1:], LABELS[1:], strict=True)}
        for weight in (1.0, 0.5):
            made = with_place(data, cand.reset_index(drop=True), adds, weight)
            result[f"place_stage_{weight}"] = D.compare(rows, _by_half(base), _by_half(made))
    store = ArtifactStore(output)
    store.write_parquet("scores.parquet", data.loc[scored, [*KEYS, "half"]].assign(score=add[scored].to_numpy()))
    report = seal({
        "schema": "stable-obstacle1999-stage-develop-v1", "stage": "development (seen 2018-2026; not for adoption)",
        "variant": {"name": name, **spec}, "foundation": {"table": TABLE, "history_from": HISTORY, "name": FOUNDATION},
        "inputs": len(columns), "shas": shas, "scored_halves": halves, "top_gain": gain.head(15).round(4).to_dict(),
        "code": {p: file_sha(ROOT / p) for p in CODE}, "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    pooled = result["chosen_weights"]["pooled"]
    vl.note({
        "id": f"obstacle1999-stage-develop-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-obstacle", "surfaces": ["obstacle"], "role": "selection",
        "question": f"development: outcome second stage ({name}) after the K foundation (1999 table, from 1999)",
        "periods": [{"from": halves[0] + "-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["chosen_weights"]["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in pooled.items()}},
        "decision": None, "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output),
        "approximate": False, "note": "obstacle second-stage development run (seen period); recorded automatically",
    }, ledger)
    return report


def brief(report):
    out = {"variant": report["variant"]["name"]}
    for key, r in report["result"].items():
        wins = [x["winner_nll"] for x in r["by_half"].values()]
        out[key] = {"verdict": r["verdict_development_only"],
                    **{m: [round(x["delta"], 5), [round(y, 5) for y in x["ci95"]]] for m, x in r["pooled"].items()},
                    "better_halves": f"{sum(w < 0 for w in wins)}/{len(wins)}"}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    m = sub.add_parser("material")
    m.add_argument("--workers", type=int, default=6)
    d = sub.add_parser("develop")
    d.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    d.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    if a.action == "material":
        print(json.dumps({k: v for k, v in material(workers=a.workers).items() if k in ("receipt_sha", "anchors")}))
        return
    output = a.output or HOME / "develop" / f"{a.variant}-v1"
    print(json.dumps(brief(develop(a.variant, output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
