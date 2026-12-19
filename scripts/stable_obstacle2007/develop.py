"""障害の安定予測の土台について、開発の段の比較をする(2026-12-18)。

- 土台は本番と同じ(stable_production_training._split + stable_obstacle_model._model・75 列・木 100 本・葉 13・学習は 2007 年から)。
  prepare は本番の読み込み(hurdle.base._load_data → hurdle.finalist._production_inputs)で作った表を 1 回保存し、
  2026-07 の起点で学習した model が本番の障害のモデル(a9b2ae…)とバイト一致することを確かめる。
- 候補は列を足す(materials の S・K)か、木の作りを変える。比べる相手は今の土台(control は差が厳密に 0)。
- 期間は既読の 2018〜2026 年(18 起点)。結果は方向の参考で、台帳に selection として記録する。
- 比べるのは土台の出力(v2〜v7 の補正の前)。画面の値は v8 = 土台 + v7 の補正。

    live/.venv/bin/python -m scripts.stable_obstacle2007.develop prepare
    live/.venv/bin/python -m scripts.stable_obstacle2007.develop run --candidate sk
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import turf_analogue as ta

from . import materials

hurdle = stp.hurdle
ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-obstacle2007/develop"
ROWS = HOME / "rows-v1"
KEYS = ["race_id", "horse_id"]
HEADS = ("win_probability", "top2_probability", "top3_probability")
PRODUCTION_MODEL_SHA = "a9b2ae0b9754"  # 本番の障害のモデル(2026-07 起点)の model_to_string の sha256 の先頭
DEV_FROM = dt.date(2018, 1, 1)
DEV_ANCHORS = tuple(dt.date(y, m, 1) for y in range(2018, 2027) for m in (1, 7))
SEEDS = (20261130, 11, 23, 37, 51)
BAG = {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def _material(group):
    receipt = json.loads((materials.OUT / f"{group}.json").read_text())
    path = materials.OUT / f"{group}.parquet"
    require(file_sha(path) == receipt["sha256"], f"OBSTACLE_MATERIAL_CHANGED: {group}")
    return pd.read_parquet(path)


def _columns(group):
    return [c for c in _material(group).columns if c.startswith("jrdb197_")]


NINKI = ("jrdb197_k_ninki_index",)
CANDIDATES = {
    "control": {},
    "k": {"groups": ("K",)},
    "s": {"groups": ("S",)},
    "sk": {"groups": ("S", "K")},
    "k_without_ninki": {"groups": ("K",), "drop": NINKI},
    "sk_without_ninki": {"groups": ("S", "K"), "drop": NINKI},
    "trees200": {"recipe": {"trees": 200}},
    "bag5": {"params": BAG, "seeds": SEEDS},
    "sk_bag5": {"groups": ("S", "K"), "params": BAG, "seeds": SEEDS},
}
_STATE = {}


def prepare(output=ROWS):
    """Save the production obstacle table once (all 75 inputs, labels and finish order)."""
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_ROWS_EXIST")
    pins = {}
    archive, morning, _control, recipe, _proof, receipts = hurdle.base._load_data(pins)
    archive, _ = hurdle.finalist._production_inputs(archive, morning, pins, receipts)
    numeric = [*hurdle.native.FEATURES, *hurdle.finalist.ARMS[hurdle.FINALIST]]
    keep = [*dict.fromkeys(["race_date", *KEYS, "horse_number", "finish_order", "win", "top2", "top3", *numeric])]
    rows = archive[keep].reset_index(drop=True)
    model, _ = _fit(rows, dt.date(2026, 7, 1), recipe, numeric, {})
    sha = hashlib.sha256(model.model_to_string().encode()).hexdigest()
    require(sha.startswith(PRODUCTION_MODEL_SHA), f"OBSTACLE_PRODUCTION_NOT_REPRODUCED: {sha[:12]}")
    output.mkdir(parents=True)
    rows.to_parquet(output / "rows.parquet", index=False)
    receipt = seal({"schema": "stable-obstacle2007-rows-v1", "rows": len(rows), "numeric": numeric, "recipe": recipe,
                    "rows_sha256": file_sha(output / "rows.parquet"), "production_model_2026_07_sha256": sha,
                    "race_date": [rows.race_date.min(), rows.race_date.max()]}, "receipt_sha")
    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return receipt


def _load(rows_dir=ROWS):
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    require(receipt == seal({k: v for k, v in receipt.items() if k != "receipt_sha"}, "receipt_sha"), "OBSTACLE_RECEIPT")
    require(file_sha(Path(rows_dir) / "rows.parquet") == receipt["rows_sha256"], "OBSTACLE_ROWS_CHANGED")
    return pd.read_parquet(Path(rows_dir) / "rows.parquet"), receipt


def _with_groups(rows, groups):
    out = rows
    for group in groups:
        table = _material(group).astype({k: rows[k].dtype for k in KEYS})
        out = out.merge(table, on=KEYS, how="left", validate="one_to_one")
    require(out[KEYS].equals(rows[KEYS]), "OBSTACLE_JOIN_CHANGED_ROWS")
    return out


def _fit(rows, anchor, recipe, numeric, params, seeds=(None,)):
    config = stp.policy()
    rules = stp.period(anchor, config)
    train, tune = stp._split(rows, "obstacle", rules, config, rows.race_date.max())
    ranking = hurdle.training.ranking
    before = dict(ranking.PARAMS)
    models = []
    try:
        for seed in seeds:
            ranking.PARAMS.update({**params, **({} if seed is None else {"seed": seed})})
            model, spec = hurdle.training._model(train, tune, recipe, numeric)
            models.append(model)
            ranking.PARAMS.clear()
            ranking.PARAMS.update(before)
    finally:
        ranking.PARAMS.clear()
        ranking.PARAMS.update(before)
    if len(models) > 1:
        model = _Mean(models)
        score = model.predict(hurdle.training._matrix(tune, numeric), raw_score=True, num_threads=1)
        spec["temperatures"] = hurdle.training.v7._temperatures(score, tune, "shared")
    return model, {**spec, "rules": rules, "trained": [train.race_date.min(), train.race_date.max()]}


class _Mean:
    def __init__(self, models):
        self.models = models

    def predict(self, matrix, **kwargs):
        return np.mean([m.predict(matrix, **kwargs) for m in self.models], axis=0)


def _init(rows_dir, name):
    rows, receipt = _load(rows_dir)
    c = CANDIDATES[name]
    rows = _with_groups(rows, c.get("groups", ()))
    numeric = [*receipt["numeric"], *[col for g in c.get("groups", ()) for col in _columns(g)
                                      if col not in c.get("drop", ())]]
    _STATE.update(rows=rows, numeric=numeric, recipe={**receipt["recipe"], **c.get("recipe", {})},
                  params=c.get("params", {}), seeds=c.get("seeds", (None,)))


@threadpool_limits.wrap(limits=1)
def fit_predict(anchor):
    rows = _STATE["rows"]
    model, spec = _fit(rows, anchor, _STATE["recipe"], _STATE["numeric"], _STATE["params"], _STATE["seeds"])
    rules = spec["rules"]
    held = rows.loc[rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])]
    p = hurdle.training._probabilities(model, held, spec)
    out = held[["race_date", *KEYS, "horse_number"]].reset_index(drop=True).assign(**{h: p[:, i] for i, h in enumerate(HEADS)})
    return anchor.isoformat(), out, {"trained": spec["trained"], "temperatures": list(spec["temperatures"])}


def _anchor(anchor):
    require(anchor >= DEV_FROM, "OBSTACLE_ANCHOR_BEFORE_DEVELOPMENT")
    return fit_predict(anchor)


def predict_all(rows_dir, name, anchors, workers, task=None):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(rows_dir, name)) as pool:
        return {key: (frame, info) for key, frame, info in pool.map(task or _anchor, anchors)}


def compare(rows, base, cand):
    frames = []
    for half, b in base.items():
        c = cand[half]
        require(b[KEYS].equals(c[KEYS]), "OBSTACLE_KEYS_DIFFER")
        frames.append(b.assign(half=half, **{f"c_{h}": c[h].to_numpy() for h in HEADS}))
    table = pd.concat(frames, ignore_index=True).merge(rows[[*KEYS, "win", "top2", "top3"]], on=KEYS, how="left",
                                                       validate="one_to_one")
    require(table[["win", "top2", "top3"]].notna().all().all(), "OBSTACLE_LABELS_MISSING")
    a, b = table[list(HEADS)].to_numpy(float), table[[f"c_{h}" for h in HEADS]].to_numpy(float)
    losses = ta.Losses(table)
    strata = table.groupby("race_date", sort=True).half.first().reindex(losses.days).to_numpy()
    out = {"pooled": ta.difference(losses, a, b, np.arange(len(losses.days)), strata)}
    out["verdict_development_only"] = ta.verdict(out["pooled"])
    out["by_half"] = {}
    for half in sorted(base):
        part = table.half.eq(half).to_numpy()
        sub = table.loc[part].reset_index(drop=True)
        sub_losses = ta.Losses(sub)
        out["by_half"][half] = {m: v["delta"] for m, v in ta.difference(
            sub_losses, a[part], b[part], np.arange(len(sub_losses.days)), np.zeros(len(sub_losses.days), int)).items()}
    out["races"] = int(table.race_id.nunique())
    return out


def _base(rows_dir, receipt, anchors, workers):
    folder = Path(rows_dir) / "base"
    missing = [a for a in anchors if not (folder / f"{a.isoformat()}.parquet").exists()]
    if missing:
        folder.mkdir(exist_ok=True)
        for key, (frame, _) in predict_all(rows_dir, "control", missing, workers).items():
            frame.to_parquet(folder / f"{key}.parquet", index=False)
    return {a.isoformat(): pd.read_parquet(folder / f"{a.isoformat()}.parquet") for a in anchors}


def run(name, output, *, rows_dir=ROWS, anchors=DEV_ANCHORS, workers=6, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_OUTPUT_EXISTS")
    require(name in CANDIDATES, f"OBSTACLE_UNKNOWN_CANDIDATE: {name}")
    require(all(a >= DEV_FROM for a in anchors), "OBSTACLE_ANCHOR_BEFORE_DEVELOPMENT")
    rows, receipt = _load(rows_dir)
    base = _base(rows_dir, receipt, anchors, workers)
    made = predict_all(rows_dir, name, anchors, workers)
    cand = {k: f for k, (f, _) in made.items()}
    result = compare(rows, base, cand)
    store = ArtifactStore(output)
    for key, frame in cand.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    report = seal({
        "schema": "stable-obstacle2007-develop-v1", "stage": "development (seen 2018-2026; not for adoption)",
        "candidate": {"name": name, **{k: (list(v) if isinstance(v, tuple) else v)
                                        for k, v in CANDIDATES[name].items()}},
        "rows_receipt_sha": receipt["receipt_sha"], "anchors": [a.isoformat() for a in anchors],
        "fits": {k: i for k, (_, i) in made.items()},
        "code": {p: file_sha(ROOT / p) for p in ("scripts/stable_obstacle2007/develop.py",
                                                  "scripts/stable_obstacle2007/materials.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    last = min(max(stp.period(a, stp.policy())["next_anchor"] for a in anchors),
               (dt.date.fromisoformat(rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    vl.note({
        "id": f"obstacle2007-develop-{name}-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-obstacle", "surfaces": ["obstacle"], "role": "selection",
        "question": f"development: obstacle foundation {name} vs the production obstacle foundation",
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output),
        "approximate": False, "note": "obstacle development run (seen period); recorded automatically",
    }, ledger)
    return report


def summary(name, result):
    wins = [x["winner_nll"] for x in result["by_half"].values()]
    return {"candidate": name, "verdict": result["verdict_development_only"], "races": result["races"],
            **{m: [round(x["delta"], 5), [round(y, 5) for y in x["ci95"]]] for m, x in result["pooled"].items()},
            "better_halves": f"{sum(w < 0 for w in wins)}/{len(wins)}"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    r.add_argument("--output", type=Path)
    r.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    if a.action == "prepare":
        print(json.dumps({k: v for k, v in prepare().items() if k != "numeric"}, ensure_ascii=False))
        return
    output = a.output or HOME / "runs" / f"{a.candidate}-v1"
    print(json.dumps(summary(a.candidate, run(a.candidate, output, workers=a.workers)["result"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
