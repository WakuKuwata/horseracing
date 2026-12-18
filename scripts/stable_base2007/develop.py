"""二段の判定の開発の段:候補を、既読の 2019〜2026 年で土台と比べる(2026-12-17)。

- prepare:2007 年からの土台の表に、本番と同じ時計の 2 列を足した行を 1 度だけ作る(`rows.parquet`・sha を封じる)。
- run:候補 1 つを、半年ごとの起点(既定 2019-01〜2026-07 の 16 起点)で土台と比べる。
  - 学習・校正は本番の関数(`stable_production_training._split`・`_fit_flat`)。学習の始まりは 2008-01-01
    (手順の案 v0 の第 1 段と同じ)。土台の予測は起点ごとに 1 度だけ作って使い回す。
  - 採点するのは起点からの半年の行だけ。**2019 年より前の起点は拒否する**(評価窓 2013〜2018 年を守る)。
  - 指標・区間・判定は 221 と同じ(勝ち馬 NLL・2 着以内/3 着以内の生 BCE・半期の中で開催日を引き直す 95% 区間)。
  - 結果は「開発(既読)」の参考。採否には使わない。台帳に selection として 1 件ずつ記録する。

    live/.venv/bin/python -m scripts.stable_base2007.develop prepare --table artifacts/stable-base2007/v1 --output artifacts/stable-base2007/develop/rows-v1
    live/.venv/bin/python -m scripts.stable_base2007.develop run --rows artifacts/stable-base2007/develop/rows-v1 --candidate noise_control --output artifacts/stable-base2007/develop/runs/noise_control-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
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

from . import build, candidates, reproduce

flat = stp.flat
HISTORY_FROM = "2008-01-01"
DEV_FROM = dt.date(2019, 1, 1)
DEV_ANCHORS = tuple(dt.date(y, m, 1) for y in range(2019, 2027) for m in (1, 7))
SURFACES = {1: "turf", 2: "dirt"}
LABELS = ("win", "top2", "top3")
_STATE = {}


def require(condition, code):
    build.require(condition, code)


def prepare(table, output):
    output = Path(output).resolve()
    require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    contract, forms, _adoption, columns = reproduce._contract_and_forms()
    table_rows = pd.read_parquet(Path(table) / "refinement/features.parquet")
    rows = reproduce._with_clock(table_rows, forms, columns)
    labels = flat._order(table_rows[[*flat.KEYS, *LABELS]])
    require(labels[flat.KEYS].equals(rows[flat.KEYS]), "DEVELOP_LABEL_KEYS")
    rows = rows.assign(**{k: labels[k].to_numpy() for k in LABELS if k not in rows})
    store = ArtifactStore(output)
    path = store.write_parquet("rows.parquet", rows)
    receipt = seal({
        "schema": "stable-base2007-develop-rows-v1",
        "table_report_sha": json.loads((Path(table) / "report.json").read_text())["report_sha"],
        "rows_sha256": file_sha(path),
        "contract": contract,
        "first_day": rows.race_date.min(), "last_day": rows.race_date.max(), "rows": len(rows),
    }, "receipt_sha")
    store.write_json("receipt.json", receipt)
    return receipt


def _load(rows_dir):
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    require(receipt == seal({k: v for k, v in receipt.items() if k != "receipt_sha"}, "receipt_sha"), "DEVELOP_RECEIPT")
    path = Path(rows_dir) / "rows.parquet"
    require(file_sha(path) == receipt["rows_sha256"], "DEVELOP_ROWS_CHANGED")
    return pd.read_parquet(path), receipt


def _init(rows_dir, name):
    rows, receipt = _load(rows_dir)
    contract = receipt["contract"]
    if name is not None:
        candidate = candidates.CANDIDATES[name]
        made = candidate.make(rows)
        require(made[flat.KEYS].equals(rows[flat.KEYS]) and set(candidate.columns) <= set(made.columns)
                and not set(candidate.columns) & set(contract["numeric"])
                and set(candidate.drops) <= set(contract["numeric"]), "DEVELOP_CANDIDATE_SHAPE")
        rows = made
        kept = [c for c in contract["numeric"] if c not in candidate.drops]
        contract = {**contract, "numeric": [*kept, *candidate.columns]}
    _STATE.update(rows=rows, contract=contract)


def _anchor(anchor):
    require(anchor >= DEV_FROM, "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    return fit_predict(anchor)


@threadpool_limits.wrap(limits=1)
def fit_predict(anchor):
    """Fit the base recipe (plus the loaded candidate) at one anchor and predict its held half. No window guard:
    callers decide which anchors are allowed (development: 2019+; stage 1: the frozen window only)."""
    rows, contract = _STATE["rows"], _STATE["contract"]
    config = {**stp.policy(), "history_from": {"flat": HISTORY_FROM, "obstacle": "2007-01-01"}}
    rules = stp.period(anchor, config)
    train, tune = stp._split(rows, "flat", rules, config, rows.race_date.max())
    model, spec = stp._fit_flat(train, tune, contract, anchor)
    held = rows.loc[rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])]
    held = flat._order(held)
    out = flat._predict(model, held, spec)
    return anchor.isoformat(), out, {
        "trained_from": train.race_date.min(), "trained_through": train.race_date.max(),
        "calibrated_through": tune.race_date.max(), "held_races": int(held.race_id.nunique()),
    }


def _predict_all(rows_dir, name, anchors, workers, task=None):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(rows_dir, name)) as pool:
        return {key: (frame, info) for key, frame, info in pool.map(task or _anchor, anchors)}


def _base(rows_dir, receipt, anchors, workers):
    """Base predictions per anchor, made once per rows receipt and reused by every candidate."""
    folder = Path(rows_dir) / "base"
    missing = [a for a in anchors if not (folder / f"{a.isoformat()}.parquet").exists()]
    if missing:
        folder.mkdir(exist_ok=True)
        for key, (frame, info) in _predict_all(rows_dir, None, missing, workers).items():
            frame.to_parquet(folder / f"{key}.parquet", index=False)
            (folder / f"{key}.json").write_text(json.dumps(info, indent=1) + "\n")
    return {a.isoformat(): pd.read_parquet(folder / f"{a.isoformat()}.parquet") for a in anchors}


def compare(rows, base, cand):
    """Pooled and per-slice differences, candidate - base (negative = candidate better)."""
    keys = flat.KEYS
    frames = []
    for anchor, b in base.items():
        c = cand[anchor]
        require(b[keys].equals(c[keys]), "DEVELOP_KEYS_DIFFER")
        frames.append(b.assign(half=anchor, **{f"c_{h}": c[h].to_numpy() for h in flat.HEADS}))
    table = pd.concat(frames, ignore_index=True)
    labels = rows[[*keys, "win", "top2", "top3", "track_code"]]
    table = flat._order(table.merge(labels, on=keys, how="left", validate="one_to_one"))
    require(table[["win", "top2", "top3"]].notna().all().all(), "DEVELOP_LABELS_MISSING")
    a = table[flat.HEADS].to_numpy(float)
    b = table[[f"c_{h}" for h in flat.HEADS]].to_numpy(float)
    losses = ta.Losses(table)
    day_half = table.groupby("race_date", sort=True).half.first()
    strata = day_half.reindex(losses.days).to_numpy()
    out = {"pooled": ta.difference(losses, a, b, np.arange(len(losses.days)), strata)}
    out["verdict_development_only"] = ta.verdict(out["pooled"])
    for code, name in SURFACES.items():
        part = table.track_code.eq(code).to_numpy()
        sub = table.loc[part].reset_index(drop=True)
        sub_losses = ta.Losses(sub)
        sub_strata = sub.groupby("race_date", sort=True).half.first().reindex(sub_losses.days).to_numpy()
        out[name] = ta.difference(sub_losses, a[part], b[part], np.arange(len(sub_losses.days)), sub_strata)
    out["by_half"] = {}
    for half in sorted(base):
        part = table.half.eq(half).to_numpy()
        sub = table.loc[part].reset_index(drop=True)
        sub_losses = ta.Losses(sub)
        out["by_half"][half] = {m: v["delta"] for m, v in ta.difference(
            sub_losses, a[part], b[part], np.arange(len(sub_losses.days)),
            np.zeros(len(sub_losses.days), int)).items()}
    return out


def run(rows_dir, name, output, *, anchors=DEV_ANCHORS, workers=6, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    require(name in candidates.CANDIDATES, f"DEVELOP_UNKNOWN_CANDIDATE: {name}")
    require(all(a >= DEV_FROM for a in anchors), "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    rows, receipt = _load(rows_dir)
    base = _base(rows_dir, receipt, anchors, workers)
    cand = {k: f for k, (f, _info) in _predict_all(rows_dir, name, anchors, workers).items()}
    result = compare(rows, base, cand)
    store = ArtifactStore(output)
    for key, frame in cand.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    candidate = candidates.CANDIDATES[name]
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    last = min(last, (dt.date.fromisoformat(rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    report = seal({
        "schema": "stable-base2007-develop-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "candidate": {"name": name, "columns": list(candidate.columns), "drops": list(candidate.drops),
                      "first_year": candidate.first_year,
                      "note": candidate.note},
        "rows_receipt_sha": receipt["receipt_sha"],
        "anchors": [a.isoformat() for a in anchors], "history_from": HISTORY_FROM,
        "code": {p: file_sha(vl.ROOT / p) for p in (
            "scripts/stable_base2007/develop.py", "scripts/stable_base2007/candidates.py",
            "scripts/stable_rollover221/turf_analogue.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    day = (today or dt.date.today()).isoformat()
    entry = {
        "id": f"base2007-develop-{name}-{output.name}", "recorded": day, "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "selection",
        "question": f"development: base + {name}", "periods": [{"from": anchors[0].isoformat(), "until": last}],
        "comparisons": 1, "protocol": None, "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [v["delta"], *v["ci95"]] for m, v in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(vl.ROOT) if output.is_relative_to(vl.ROOT) else output),
        "approximate": False, "note": "development run (seen period); recorded automatically",
    }
    vl.note(entry, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--table", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--rows", type=Path, required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    if args.action == "prepare":
        print(json.dumps({k: v for k, v in prepare(args.table, args.output).items() if k != "contract"}, indent=1))
    else:
        report = run(args.rows, args.candidate, args.output, workers=args.workers)
        res = report["result"]
        print(json.dumps({"verdict_development_only": res["verdict_development_only"],
                          "pooled": {m: [round(v["delta"], 6), [round(x, 6) for x in v["ci95"]]]
                                     for m, v in res["pooled"].items()}}, indent=1))


if __name__ == "__main__":
    main()
