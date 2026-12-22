"""障害の土台で、学習の始まりを 2007 年より前に延ばす候補を開発の期間で測る(2026-12-20・既読なので方向の参考だけ)。

- 表は 2 つ:今の表(`stable-obstacle2007/develop/rows-v1`・2007 年から)と 1999 年からの表
  (`stable-obstacle1999/v1/develop/rows-v1`)。材料(S・K)もそれぞれの表のもの。
- 学習の始まり(`stp.policy()["history_from"]["obstacle"]`、本番は 2007-01-01)を、予測を作るプロセスの中だけで替える。
- 作り方は `stable_obstacle2007.develop` と同じ(`_fit`・`fit_predict`)。名前は `develop.CANDIDATES` に、
  ここの `VARIANTS`(K 入りで木を増やす形)を足したもの。
- 比べる相手は今の K 入りの土台の開発の予測(`stable-obstacle2007/develop/runs/k-v1`・今の表・2007 年から)。
  今の表・2007 年から・k で通すと差が厳密に 0 になることを最初に確かめる。
- 起点は 2018-01〜2026-07 の 18(既読)。台帳に selection として記録する。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_develop --table 1999 --history-from 1999-01-01 \\
        --variant k --output artifacts/stable-obstacle1999/develop/k-t1999-h1999
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_obstacle2007 import develop as D

ROOT = vl.ROOT
TABLES = {"2007": D.ROWS, "1999": ROOT / "artifacts/stable-obstacle1999/v1/develop/rows-v1"}
MATERIALS = {"2007": D.materials.OUT, "1999": ROOT / "artifacts/stable-obstacle1999/materials"}
REFERENCE = D.HOME / "runs/k-v1"
VARIANTS = {
    "k_trees200": {"groups": ("K",), "recipe": {"trees": 200}},
    "k_trees300": {"groups": ("K",), "recipe": {"trees": 300}},
}


def require(condition, code):
    D.require(condition, code)


def _candidates():
    return {**D.CANDIDATES, **VARIANTS}


def _init(table, history_from, variant):
    """Process-local: the table's materials, the training start, and the extra variants. Never in the main process."""
    D.materials.OUT = MATERIALS[table]
    config = stp.policy()
    config = {**config, "history_from": {**config["history_from"], "obstacle": history_from}}
    stp.policy = lambda: config
    D.CANDIDATES = _candidates()
    D._init(TABLES[table], variant)


def predict(table, history_from, variant, anchors, workers):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(table, history_from, variant)) as pool:
        return {key: (frame, info) for key, frame, info in pool.map(D.fit_predict, anchors)}


def _reference(anchors):
    folder = REFERENCE / "predictions"
    return {a.isoformat(): pd.read_parquet(folder / f"{a.isoformat()}.parquet") for a in anchors}


def run(table, history_from, variant, output, *, anchors=D.DEV_ANCHORS, workers=1, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE1999_DEV_OUTPUT_EXISTS")
    require(table in TABLES and variant in _candidates(), "OBSTACLE1999_DEV_UNKNOWN")
    require(all(a >= D.DEV_FROM for a in anchors), "OBSTACLE_ANCHOR_BEFORE_DEVELOPMENT")
    require(history_from <= "2007-01-01", "OBSTACLE1999_DEV_HISTORY")
    rows, _ = D._load(D.ROWS)  # labels: the same races and labels in both tables from 2007 (checked on keys below)
    _, receipt = D._load(TABLES[table])
    made = predict(table, history_from, variant, anchors, workers)
    cand = {k: f for k, (f, _) in made.items()}
    reference = _reference(anchors)
    for key, frame in cand.items():
        require(frame[D.KEYS].equals(reference[key][D.KEYS]), f"OBSTACLE1999_DEV_KEYS: {key}")
    result = D.compare(rows, reference, cand)
    store = ArtifactStore(output)
    for key, frame in cand.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    definition = {k: (list(v) if isinstance(v, tuple) else v) for k, v in _candidates()[variant].items()}
    report = seal({
        "schema": "stable-obstacle1999-develop-v1", "stage": "development (seen 2018-2026; not for adoption)",
        "table": table, "rows_receipt_sha": receipt["receipt_sha"], "history_from": history_from,
        "variant": {"name": variant, **definition}, "reference": str(REFERENCE.relative_to(ROOT)),
        "anchors": [a.isoformat() for a in anchors], "fits": {k: i for k, (_, i) in made.items()},
        "code": {p: file_sha(ROOT / p) for p in ("scripts/stable_base1999/obstacle_develop.py",
                                                  "scripts/stable_obstacle2007/develop.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    vl.note({
        "id": f"obstacle1999-develop-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-obstacle", "surfaces": ["obstacle"], "role": "selection",
        "question": (f"development: obstacle foundation {variant} on the {table} table trained from {history_from} "
                     "vs the K foundation (current table, from 2007)"),
        "periods": [{"from": anchors[0].isoformat(), "until": last}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [x["delta"], *x["ci95"]] for m, x in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output),
        "approximate": False, "note": "obstacle history-extension development run (seen period); recorded automatically",
    }, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, choices=sorted(TABLES))
    p.add_argument("--history-from", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    report = run(a.table, a.history_from, a.variant, a.output, workers=a.workers)
    print(json.dumps(D.summary(a.variant, report["result"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
