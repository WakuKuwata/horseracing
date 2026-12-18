"""開発の段で、候補を「土台」ではなく既にある別の候補の予測(既定は S+K の jrdb_sk-v1)と比べる(2026-12-18)。

S+K は 1 月に本番(X27)へ入る予定なので、次の候補の上乗せは S+K の上で測る。
学習・予測・指標・区間は develop.py とまったく同じ。相手の予測は develop.run の出力(predictions/*.parquet)を読む。
相手と同じ候補を流すと差は厳密に 0 になるはず(対照)。

    live/.venv/bin/python -m scripts.stable_base2007.develop_over --rows artifacts/stable-base2007/develop/rows-v1 \
        --reference artifacts/stable-base2007/develop/runs/jrdb_sk-v1 --candidate sk_m1 \
        --output artifacts/stable-base2007/develop/over-sk/sk_m1-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import candidates, develop

stp = develop.stp


def _reference(folder, receipt, anchors):
    report = json.loads((Path(folder) / "report.json").read_text())
    develop.require(report == seal({k: v for k, v in report.items() if k != "report_sha"}, "report_sha"),
                    "OVER_REFERENCE_REPORT")
    develop.require(report["rows_receipt_sha"] == receipt["receipt_sha"], "OVER_REFERENCE_OTHER_ROWS")
    develop.require(report["anchors"] == [a.isoformat() for a in anchors], "OVER_REFERENCE_OTHER_ANCHORS")
    preds = {a.isoformat(): pd.read_parquet(Path(folder) / f"predictions/{a.isoformat()}.parquet") for a in anchors}
    return report, preds


def run(rows_dir, name, reference, output, *, anchors=develop.DEV_ANCHORS, workers=6, ledger=vl.LEDGER,
        today=None):
    output = Path(output).resolve()
    develop.require(not output.exists(), "DEVELOP_OUTPUT_EXISTS")
    develop.require(name in candidates.CANDIDATES, f"DEVELOP_UNKNOWN_CANDIDATE: {name}")
    develop.require(all(a >= develop.DEV_FROM for a in anchors), "DEVELOP_ANCHOR_IN_EVALUATION_WINDOW")
    rows, receipt = develop._load(rows_dir)
    ref_report, ref = _reference(reference, receipt, anchors)
    cand = {k: f for k, (f, _info) in develop._predict_all(rows_dir, name, anchors, workers).items()}
    result = develop.compare(rows, ref, cand)
    store = ArtifactStore(output)
    for key, frame in cand.items():
        store.write_parquet(f"predictions/{key}.parquet", frame)
    candidate = candidates.CANDIDATES[name]
    ref_name = ref_report["candidate"]["name"]
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    last = min(last, (dt.date.fromisoformat(rows.race_date.max()) + dt.timedelta(days=1)).isoformat())
    report = seal({
        "schema": "stable-base2007-develop-over-v1",
        "stage": "development (seen 2019-2026; not for adoption)",
        "candidate": {"name": name, "columns": list(candidate.columns), "drops": list(candidate.drops),
                      "first_year": candidate.first_year, "note": candidate.note},
        "reference": {"name": ref_name, "report_sha": ref_report["report_sha"], "folder": str(reference)},
        "rows_receipt_sha": receipt["receipt_sha"],
        "anchors": [a.isoformat() for a in anchors], "history_from": develop.HISTORY_FROM,
        "code": {p: file_sha(vl.ROOT / p) for p in (
            "scripts/stable_base2007/develop.py", "scripts/stable_base2007/develop_over.py",
            "scripts/stable_base2007/candidates.py", "scripts/stable_rollover221/turf_analogue.py")},
        "result": result,
    }, "report_sha")
    store.write_json("report.json", report)
    entry = {
        "id": f"base2007-develop-over-{ref_name}-{name}-{output.name}",
        "recorded": (today or dt.date.today()).isoformat(), "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "selection",
        "question": f"development: base + {name} vs base + {ref_name}",
        "periods": [{"from": anchors[0].isoformat(), "until": last}],
        "comparisons": 1, "protocol": None, "frozen_before_scoring": False,
        "result": {"verdict": result["verdict_development_only"], "label": None,
                   "metrics": {m: [v["delta"], *v["ci95"]] for m, v in result["pooled"].items()}},
        "decision": None, "source": str(output.relative_to(vl.ROOT) if output.is_relative_to(vl.ROOT) else output),
        "approximate": False, "note": "development run over another candidate (seen period); recorded automatically",
    }
    vl.note(entry, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    report = run(a.rows, a.candidate, a.reference, a.output, workers=a.workers)
    pooled = report["result"]["pooled"]
    print(json.dumps({"verdict": report["result"]["verdict_development_only"],
                      **{m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in pooled.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
