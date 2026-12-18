"""連鎖(年次版の土台の後にかける補正の層)が、S+K 入りの土台をどれだけ良くしているかの診断(2026-12-18)。

第 2 段のやり直しの帳票(芝:stage2_chain の turf-chain-v1・ダート:第 2 段の帳票)には、
土台の値(連鎖の前:*_raw)と画面の値(連鎖の後)が、今(v24)と S+K 入りの 2 通りとも入っている。
次の 4 つを 2026 年(既読)で比べる。採否には使わない(方向を決める参考)。台帳には selection として 1 件だけ記録する。

- chain_on_now:今の土台 → 今の画面(連鎖が今の土台に足しているもの)
- chain_on_sk:S+K の土台 → S+K の画面(連鎖が S+K 入りの土台に足しているもの)
- sk_root_vs_now_display:今の画面 → S+K の土台だけ(連鎖を通さない)
- sk_display_vs_now_display:今の画面 → S+K の画面(第 2 段のやり直しの主の比較と同じ)

差は右から左を引く(負なら右が良い)。区間は stage2.compare(半期の中で開催日を引き直す 95%)。

    live/.venv/bin/python -m scripts.stable_base2007.chain_diagnostic --output artifacts/stable-base2007/stage2/chain-diagnostic-v1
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

from . import stage2, stage2_chain

ROOT = stage2_chain.ROOT
TURF = ROOT / "artifacts/stable-base2007/stage2/turf-chain-v1"
HEADS = stage2_chain.HEADS
KEEP = [*stage2_chain.KEYS, "win", "top2", "top3", "half", "track"]
PAIRS = {
    "chain_on_now": ("now_raw", "now"),
    "chain_on_sk": ("cand_raw", "cand"),
    "sk_root_vs_now_display": ("now", "cand_raw"),
    "sk_display_vs_now_display": ("now", "cand"),
}


def _pair(table, left, right):
    out = table[KEEP].copy()
    for h in HEADS:
        out[f"now_{h}"] = table[f"{left}_{h}"].to_numpy(float)
        out[f"cand_{h}"] = table[f"{right}_{h}"].to_numpy(float)
    return out


def _brief(result):
    return {m: [round(v["delta"], 6), [round(x, 6) for x in v["ci95"]]] for m, v in result.items()}


def run(output, *, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    stage2_chain.require(not output.exists(), "CHAIN_DIAGNOSTIC_OUTPUT_EXISTS")
    turf, turf_receipt = stage2_chain._chain_tape(TURF)
    _, _, dirt = stage2_chain._stage2_tapes()
    tables = {"turf": turf, "dirt": dirt, "both": pd.concat([turf, dirt], ignore_index=True)}
    result = {}
    for name, (left, right) in PAIRS.items():
        result[name] = {}
        for surface, table in tables.items():
            pair = _pair(table, left, right)
            result[name][surface] = stage2.compare(pair)
            for half in stage2.ANCHORS:
                part = pair.loc[pair.half.eq(half)]
                result[name][f"{surface}_half_{half}"] = stage2.compare(part)
    report = seal({
        "schema": "stable-base2007-chain-diagnostic-v1",
        "stage": "diagnostic (seen 2026; direction only, not for adoption)",
        "pairs": {k: {"from": a, "to": b} for k, (a, b) in PAIRS.items()},
        "turf_tape_sha": turf_receipt["tape_sha"],
        "races": {"turf": int(turf.race_id.nunique()), "dirt": int(dirt.race_id.nunique())},
        "code": {p: file_sha(ROOT / p) for p in ("scripts/stable_base2007/chain_diagnostic.py",
                                                 "scripts/stable_base2007/stage2.py",
                                                 "scripts/stable_base2007/stage2_chain.py")},
        "result": result,
    }, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    both = result["chain_on_sk"]["both"]
    vl.note({
        "id": f"stage2-chain-diagnostic-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": "diagnostic: how much the correction graph adds on top of the S+K foundation (and on the current one)",
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": len(PAIRS),
        "protocol": None, "frozen_before_scoring": False,
        "result": {"verdict": stage2.ta.verdict(both), "label": "SEEN",
                   "metrics": {m: [v["delta"], *v["ci95"]] for m, v in both.items()}},
        "decision": None, "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output),
        "approximate": False, "note": "diagnostic on the stage 2 tapes (seen period); metrics are chain_on_sk pooled",
    }, ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    report = run(a.output)
    for name, parts in report["result"].items():
        print(name, json.dumps({s: _brief(parts[s]) for s in ("both", "turf", "dirt")}))


if __name__ == "__main__":
    main()
