"""開発の段で、確定の市場の確率を「教師」にも使って学習した土台を、S+K 入りの土台(develop/runs/jrdb_sk-v1)と比べる(2026-12-20)。

入力は S+K 入り(jrdb_sk)のまま変えない。同じレースのオッズは入力に入れず、学習の行(起点より前)の教師にだけ使う。
土台の目的(3 段の Plackett–Luce)の各段の正解を、着順の 0/1 から「alpha × 市場の確率 + (1 − alpha) × 着順」に替える。

- stages="win" :1 着の段だけ替える(2 着・3 着の段は着順のまま)。
- stages="all" :3 段とも替える(2 着・3 着の段は、残った馬の中で市場の確率を配り直す)。
- alpha=0 は今の作りと同じ(相手と差が厳密に 0=道具の確認)。
- 確定オッズが欠けるレースは着順だけで学ぶ。

学習・校正・予測は本番の関数(stp._split・stp._fit_flat・flat._predict)をそのまま呼ぶ。校正(温度)は着順で合わせる。
既読の 2019〜2026 年なので、結果は方向の参考(採否には使わない)。台帳に selection として 1 件ずつ記録する。

    live/.venv/bin/python -m scripts.stable_base2007.develop_teacher --variant teacher05 \\
        --output artifacts/stable-base2007/develop/teacher/teacher05-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import develop, develop_over, develop_recipe

stp, flat = develop.stp, develop.flat
BASE, ROWS, REFERENCE = develop_recipe.BASE, develop_recipe.ROWS, develop_recipe.REFERENCE
PANEL = vl.ROOT / "artifacts/roi_loop/winplace/panel.parquet"
MARKET = "fin_win"  # 確定の単勝オッズ(教師にだけ使う)
SUB = {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}
VARIANTS = {
    "teacher00": {"teacher": {"alpha": 0.0, "stages": "win"}},  # 道具の確認:今の作りと同じになる
    "teacher05": {"teacher": {"alpha": 0.5, "stages": "win"}},
    "teacher10": {"teacher": {"alpha": 1.0, "stages": "win"}},
    "teacher05_all": {"teacher": {"alpha": 0.5, "stages": "all"}},
    "teacher10_all": {"teacher": {"alpha": 1.0, "stages": "all"}},
    "teacher05_trees240": {"teacher": {"alpha": 0.5, "stages": "win"}, "recipe": {"trees": 240}},
    "teacher10_trees240": {"teacher": {"alpha": 1.0, "stages": "win"}, "recipe": {"trees": 240}},
}
_STATE = {}


def market(rows, panel=PANEL, column=MARKET):
    """Market probability per row (price never enters the inputs): 1/odds shared within the race; NaN for the whole
    race when any of its rows has no valid price."""
    prices = pd.read_parquet(panel, columns=["race_id", "horse_number", column])
    prices = prices.astype({"race_id": rows.race_id.dtype, "horse_number": rows.horse_number.dtype})
    odds = rows[["race_id", "horse_number"]].merge(prices, on=["race_id", "horse_number"], how="left",
                                                   validate="one_to_one")[column].to_numpy(float)
    inverse = pd.Series(1.0 / np.where(odds > 0, odds, np.nan), index=rows.index)
    complete = inverse.notna().groupby(rows.race_id).transform("all")
    return (inverse / inverse.groupby(rows.race_id).transform("sum")).where(complete)


def objective(train, q, alpha, stages="win", weights=(1, 1, 1)):
    """The foundation's three-stage objective with soft targets: alpha * market + (1 - alpha) * finish order."""
    ranker = flat.refinement
    ranks, counts, starts, layout = ranker.rank._stage_layout(train)
    q = np.asarray(q, float)
    develop.require(len(q) == len(train) and stages in ("win", "all") and 0 <= alpha <= 1, "TEACHER_SHAPE")
    known = np.repeat(~np.isnan(np.add.reduceat(q, starts)), counts)
    share = np.where(known, alpha, 0.0)
    weights = np.array(weights, float) / np.sum(weights)
    targets = []
    for step, (risk, winner) in enumerate(layout):
        target = winner.astype(float)
        if step == 0 or stages == "all":
            left = np.where(risk & known, q, 0.0)
            total = np.repeat(np.add.reduceat(left, starts), counts)
            soft = np.divide(left, total, out=np.zeros_like(left), where=total > 0)
            target = share * soft + (1 - share) * target
        targets.append(target)

    def loss(scores, dataset):
        develop.require(np.array_equal(dataset.get_label(), ranks), "TEACHER_LABEL_ORDER_CHANGED")
        grad, hess = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, _), target, weight in zip(layout, targets, weights, strict=True):
            p = ranker.rank._stage_prob(scores, risk, counts, starts)
            grad += weight * (p - target)
            hess += weight * p * (1 - p)
        return grad, np.maximum(hess, ranker.rank.race.PROFILE["hessian_floor"])

    return ranks, loss


def _init(rows_dir, variant):
    develop._init(rows_dir, BASE)
    rows = develop._STATE["rows"]
    develop.require(MARKET not in rows.columns and not any("fin_" in c for c in develop._STATE["contract"]["numeric"]),
                    "TEACHER_PRICE_IN_INPUTS")
    _STATE.update(variant=VARIANTS[variant], q=market(rows))


@threadpool_limits.wrap(limits=1)
def _anchor(anchor):
    develop.require(anchor >= develop.DEV_FROM, "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    return fit_predict(anchor)


@threadpool_limits.wrap(limits=1)
def fit_predict(anchor):
    """Fit the loaded variant at one anchor and predict its held half (no window guard; callers decide)."""
    v, rows, contract = _STATE["variant"], develop._STATE["rows"], develop._STATE["contract"]
    contract = {**contract, "recipe": {**contract["recipe"], **v.get("recipe", {})}}
    config = {**stp.policy(), "history_from": {"flat": develop.HISTORY_FROM, "obstacle": "2007-01-01"}}
    rules = stp.period(anchor, config)
    train, tune = stp._split(rows, "flat", rules, config, rows.race_date.max())
    develop.require(train.race_date.max() < rules["anchor"], "TEACHER_LABEL_FROM_THE_FUTURE")
    q = _STATE["q"].loc[train.index].to_numpy()
    teacher = v["teacher"]
    goal = objective(train, q, teacher["alpha"], teacher["stages"])
    ranker, models = flat.refinement, []
    for seed in v.get("seeds", (None,)):
        with develop_recipe._params({**v.get("params", {}), **({} if seed is None else {"seed": seed})}):
            model, spec = stp._fit_flat(train, tune, contract, anchor, objective=goal)
        models.append(model)
    if len(models) > 1:
        model = develop_recipe._Mean(models)
        score = model.predict(design_matrix(tune, spec), raw_score=True, num_threads=1)
        spec["temperatures"] = ranker._temperatures(score + ranker._offset(tune), tune, "stage")
    held = flat._order(rows.loc[rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])])
    out = flat._predict(model, held, spec)
    return anchor.isoformat(), out, {"trained_from": train.race_date.min(), "trained_through": train.race_date.max(),
                                    "temperatures": spec["temperatures"],
                                    "train_rows_with_market": float(np.mean(~np.isnan(q)))}


def run(variant, output, *, rows_dir=ROWS, reference=REFERENCE, anchors=develop.DEV_ANCHORS, workers=6,
        ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    develop.require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    develop.require(variant in VARIANTS, f"TEACHER_UNKNOWN_VARIANT: {variant}")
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
        "schema": "stable-base2007-develop-teacher-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "variant": {"name": variant, **VARIANTS[variant]}, "teacher_price": MARKET,
        "columns": BASE, "reference": {"name": BASE, "report_sha": ref_report["report_sha"]},
        "rows_receipt_sha": receipt["receipt_sha"], "panel_sha256": file_sha(PANEL),
        "anchors": [a.isoformat() for a in anchors], "fits": {k: info for k, (_, info) in made.items()},
        "code": {p: file_sha(vl.ROOT / p) for p in (
            "scripts/stable_base2007/develop.py", "scripts/stable_base2007/develop_recipe.py",
            "scripts/stable_base2007/develop_teacher.py", "scripts/stable_base2007/candidates.py",
            "scripts/stable_rollover221/turf_analogue.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    vl.note({
        "id": f"base2007-develop-teacher-{variant}-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": f"development: base + {BASE} trained with the final market as a soft target ({variant}) vs base + {BASE}",
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(vl.ROOT) if output.is_relative_to(vl.ROOT) else output),
        "approximate": False, "note": "development run of a market-teacher variant (seen period); recorded automatically",
    }, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    print(json.dumps(develop_recipe._summary(a.variant, run(a.variant, a.output, workers=a.workers)["result"])))


if __name__ == "__main__":
    main()
