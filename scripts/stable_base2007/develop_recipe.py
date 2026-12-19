"""開発の段で、情報ではなく「作り方」を変えた土台を、S+K 入りの土台(develop/runs/jrdb_sk-v1)と比べる(2026-12-18)。

列は S+K 入り(jrdb_sk)で固定し、変えるのは 1 つだけ:木の設定・学習の始まり・目的の重み・時間の重み・種を変えた平均。
学習・校正・予測は本番の関数(stp._split・stp._fit_flat・flat._predict)をそのまま呼ぶ。何も変えない control は相手と差が厳密に 0。
既読の 2019〜2026 年なので、結果は方向の参考(採否には使わない)。台帳に selection として 1 件ずつ記録する。

    live/.venv/bin/python -m scripts.stable_base2007.develop_recipe --variant trees164_lr03 \
        --output artifacts/stable-base2007/develop/recipe/trees164_lr03-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import develop, develop_over

stp, flat = develop.stp, develop.flat
BASE = "jrdb_sk"
ROWS = vl.ROOT / "artifacts/stable-base2007/develop/rows-v1"
REFERENCE = vl.ROOT / "artifacts/stable-base2007/develop/runs/jrdb_sk-v1"
SEEDS = (20261130, 11, 23, 37, 51)  # 1 本目は本番の種
# 本番の土台:82 本・葉 15・学習率 0.06・葉の最小 180・L2 10・学習は 2016 年から(開発の相手は 2008 年から)。
VARIANTS = {
    "control": {},
    "trees164_lr03": {"recipe": {"trees": 164, "learning_rate": 0.03}},
    "trees160": {"recipe": {"trees": 160}},
    "trees240": {"recipe": {"trees": 240}},
    "trees320": {"recipe": {"trees": 320}},
    "trees330_lr03": {"recipe": {"trees": 330, "learning_rate": 0.03}},
    "history2007": {"history_from": "2007-01-01"},
    "history2007_trees240": {"history_from": "2007-01-01", "recipe": {"trees": 240}},
    "leaves31": {"recipe": {"num_leaves": 31}},
    "leaves31_trees160": {"recipe": {"num_leaves": 31, "trees": 160}},
    "leaf100": {"recipe": {"min_data_in_leaf": 100}},
    "history2011": {"history_from": "2011-01-01"},
    "history2016": {"history_from": "2016-01-01"},
    "winner_first": {"objective": "winner_first"},
    "place_first": {"objective": "place_first"},
    # 目的の重み(1 着:2 着:3 着の段)を直接指定する。1 着と着内を別のモデルにする案の材料。
    "winner_6": {"weights": (6, 1, 1)},
    "winner_only": {"weights": (1, 0, 0)},
    "place_only": {"weights": (0, 1, 1)},
    "winner_first_trees160": {"objective": "winner_first", "recipe": {"trees": 160}},
    "winner_first_trees240": {"objective": "winner_first", "recipe": {"trees": 240}},
    "halflife6": {"half_life": 6},
    "bag5": {"params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}, "seeds": SEEDS},
    "bag5_trees240": {"recipe": {"trees": 240},
                      "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}, "seeds": SEEDS},
    "winner_first_trees240_bag5": {"objective": "winner_first", "recipe": {"trees": 240},
                                   "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1},
                                   "seeds": SEEDS},
    # 間引き(列 0.7・行 0.8)だけで種は 1 本。種の平均の効き目と間引きの効き目を分けるため。
    "sub_trees240": {"recipe": {"trees": 240},
                     "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}},
    "bag5_trees400": {"recipe": {"trees": 400},
                      "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}, "seeds": SEEDS},
    "bag5_trees600": {"recipe": {"trees": 600},
                      "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}, "seeds": SEEDS},
    "winner_first_trees400_bag5": {"objective": "winner_first", "recipe": {"trees": 400},
                                   "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1},
                                   "seeds": SEEDS},
    "bag5_trees160": {"recipe": {"trees": 160},
                      "params": {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}, "seeds": SEEDS},
}
_STATE = {}


class _Mean:
    """Average of the raw scores of several boosters (same columns, same category maps)."""

    def __init__(self, models):
        self.models = models

    def predict(self, matrix, **kwargs):
        return np.mean([m.predict(matrix, **kwargs) for m in self.models], axis=0)


@contextmanager
def _params(extra):
    params = flat.refinement.rank.PARAMS
    before = dict(params)
    params.update(extra)
    try:
        yield
    finally:
        params.clear()
        params.update(before)


def _init(rows_dir, variant):
    develop._init(rows_dir, BASE)
    _STATE.update(variant=VARIANTS[variant])


@threadpool_limits.wrap(limits=1)
def _anchor(anchor):
    develop.require(anchor >= develop.DEV_FROM, "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    return fit_predict(anchor)


@threadpool_limits.wrap(limits=1)
def fit_predict(anchor):
    """Fit the loaded variant at one anchor and predict its held half. No window guard: callers decide which
    anchors are allowed (development: 2019+ through _anchor; stage 1: the frozen window only)."""
    v, rows, contract = _STATE["variant"], develop._STATE["rows"], develop._STATE["contract"]
    contract = {**contract, "recipe": {**contract["recipe"], **v.get("recipe", {})}}
    config = {**stp.policy(), "history_from": {"flat": v.get("history_from", develop.HISTORY_FROM),
                                               "obstacle": "2007-01-01"}}
    rules = stp.period(anchor, config)
    train, tune = stp._split(rows, "flat", rules, config, rows.race_date.max())
    ranker = flat.refinement
    objective = None
    if "weights" in v:
        ranker.OBJECTIVES["_variant"] = tuple(v["weights"])  # この作業プロセスの中だけ
    if "objective" in v or "half_life" in v or "weights" in v:
        kind = "_variant" if "weights" in v else v.get("objective", "reference_residual")
        objective = ranker._weighted_objective(train, kind, v.get("half_life"), anchor.year)
    models = []
    for seed in v.get("seeds", (None,)):
        with _params({**v.get("params", {}), **({} if seed is None else {"seed": seed})}):
            model, spec = stp._fit_flat(train, tune, contract, anchor, objective=objective)
        models.append(model)
    if len(models) > 1:
        model = _Mean(models)
        score = model.predict(design_matrix(tune, spec), raw_score=True, num_threads=1)
        spec["temperatures"] = ranker._temperatures(score + ranker._offset(tune), tune, "stage")
    held = flat._order(rows.loc[rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])])
    out = flat._predict(model, held, spec)
    return anchor.isoformat(), out, {"trained_from": train.race_date.min(), "trained_through": train.race_date.max(),
                                    "temperatures": spec["temperatures"]}


def run(variant, output, *, rows_dir=ROWS, reference=REFERENCE, anchors=develop.DEV_ANCHORS, workers=6,
        ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    develop.require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    develop.require(variant in VARIANTS, f"RECIPE_UNKNOWN_VARIANT: {variant}")
    develop.require(all(a >= develop.DEV_FROM for a in anchors), "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    rows, receipt = develop._load(rows_dir)
    ref_report, ref = develop_over._reference(reference, receipt, anchors)
    develop.require(ref_report["candidate"]["name"] == BASE, "RECIPE_REFERENCE_IS_NOT_SK")
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(rows_dir, variant)) as pool:
        made = {key: (frame, info) for key, frame, info in pool.map(_anchor, anchors)}
    result = develop.compare(rows, ref, {k: f for k, (f, _) in made.items()})
    store = ArtifactStore(output)
    for key, (frame, _) in made.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    last = min(last, (dt.date.fromisoformat(rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    report = seal({
        "schema": "stable-base2007-develop-recipe-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "variant": {"name": variant, **{k: (list(x) if isinstance(x, tuple) else x) for k, x in VARIANTS[variant].items()}},
        "columns": BASE, "reference": {"name": BASE, "report_sha": ref_report["report_sha"]},
        "rows_receipt_sha": receipt["receipt_sha"], "anchors": [a.isoformat() for a in anchors],
        "fits": {k: info for k, (_, info) in made.items()},
        "code": {p: file_sha(vl.ROOT / p) for p in (
            "scripts/stable_base2007/develop.py", "scripts/stable_base2007/develop_recipe.py",
            "scripts/stable_base2007/candidates.py", "scripts/stable_rollover221/turf_analogue.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    vl.note({
        "id": f"base2007-develop-recipe-{variant}-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": f"development: base + {BASE} with recipe variant {variant} vs base + {BASE}",
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(vl.ROOT) if output.is_relative_to(vl.ROOT) else output),
        "approximate": False, "note": "development run of a recipe variant (seen period); recorded automatically",
    }, ledger)
    return report


RECIPES = vl.ROOT / "artifacts/stable-base2007/develop/recipe"


def _predictions(name, anchors):
    folder = RECIPES / f"{name}-v1"
    report = json.loads((folder / "report.json").read_text())
    develop.require(report == seal({k: v for k, v in report.items() if k != "report_sha"}, "report_sha"),
                    "RECIPE_SPLIT_REPORT")
    return report, {a.isoformat(): pd.read_parquet(folder / f"predictions/{a.isoformat()}.parquet") for a in anchors}


def split(win_from, place_from, output, *, rows_dir=ROWS, reference=REFERENCE, anchors=develop.DEV_ANCHORS,
          ledger=vl.LEDGER, today=None):
    """1 着の確率を win_from の土台から、2 着以内・3 着以内を place_from の土台から取った形を、S+K の土台と比べる。
    1 着が 2 着以内を上回る馬の数を記録し、1 万分の 1 を超えたら止める。"""
    output = Path(output).resolve()
    develop.require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    rows, receipt = develop._load(rows_dir)
    ref_report, ref = develop_over._reference(reference, receipt, anchors)
    win_report, win = _predictions(win_from, anchors)
    place_report, place = _predictions(place_from, anchors)
    keys = flat.KEYS
    combined, crossed = {}, 0
    for a in ref:
        w, p = win[a], place[a]
        develop.require(w[keys].equals(p[keys]) and w[keys].equals(ref[a][keys]), "RECIPE_SPLIT_KEYS")
        frame = p.assign(win_probability=w.win_probability.to_numpy())
        crossed += int((frame.win_probability > frame.top2_probability + 1e-12).sum())
        combined[a] = frame
    # 測るだけなら大小の崩れは損失に関係しないが、多ければ形として採れないので止める(1 万分の 1 まで)。
    total = sum(len(f) for f in combined.values())
    develop.require(crossed <= total * 1e-4, f"RECIPE_SPLIT_ORDER_BROKEN: {crossed} of {total}")
    result = develop.compare(rows, ref, combined)
    store = ArtifactStore(output)
    for key, frame in combined.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    name = f"split:{win_from}+{place_from}"
    report = seal({
        "schema": "stable-base2007-develop-recipe-split-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "win_from": {"name": win_from, "report_sha": win_report["report_sha"]},
        "place_from": {"name": place_from, "report_sha": place_report["report_sha"]},
        "reference": {"name": BASE, "report_sha": ref_report["report_sha"]},
        "rows_receipt_sha": receipt["receipt_sha"], "anchors": [a.isoformat() for a in anchors],
        "win_above_top2_rows": crossed,
        "code": {p: file_sha(vl.ROOT / p) for p in ("scripts/stable_base2007/develop.py",
                                                     "scripts/stable_base2007/develop_recipe.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    last = min(last, (dt.date.fromisoformat(rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    vl.note({
        "id": f"base2007-develop-recipe-split-{win_from}-{place_from}-{output.name}",
        "recorded": (today or dt.date.today()).isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "selection", "question": f"development: {name} vs base + {BASE}",
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(vl.ROOT) if output.is_relative_to(vl.ROOT) else output),
        "approximate": False, "note": "win head from one recipe, place heads from another (seen period)",
    }, ledger)
    return report


def _summary(name, result):
    wins = [x["winner_nll"] for x in result["by_half"].values()]
    return {"variant": name, "verdict": result["verdict_development_only"],
            **{m: [round(x["delta"], 5), [round(y, 5) for y in x["ci95"]]] for m, x in result["pooled"].items()},
            "turf": round(result["turf"]["winner_nll"]["delta"], 5),
            "dirt": round(result["dirt"]["winner_nll"]["delta"], 5),
            "better_halves": f"{sum(w < 0 for w in wins)}/{len(wins)}"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=sorted(VARIANTS))
    p.add_argument("--split", nargs=2, metavar=("WIN_FROM", "PLACE_FROM"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    if a.split:
        print(json.dumps(_summary("split:" + "+".join(a.split), split(*a.split, a.output)["result"])))
        return
    print(json.dumps(_summary(a.variant, run(a.variant, a.output, workers=a.workers)["result"])))


if __name__ == "__main__":
    main()
