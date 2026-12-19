"""障害の土台の候補を、v2〜v7 の補正を通した後(画面の値の段)で、今の土台より悪くしないかを確かめる(第 2 段・2026-12-19)。

- 第 1 段(confirm.py・2011〜14 年)で土台の出力が IMPROVES・CLEAN だった候補 1 つが対象。
- 補正の道は、今の土台(v8)を本番に入れたときの過去の検証(stable_goal_hurdle_early_archive の v2・2019〜20 年・244 レース)
  の再生をそのまま使う。補正の係数はその年より前の年だけで、当時と同じに作り、今の土台と候補の土台に同じ係数をかける
  (本番も、土台を替えても補正の係数は凍結のまま)。
- 今の土台(develop の control)の 2019〜20 年の予測は、その検証の halfyear_v1 とバイト一致する。補正の後の 7 段すべてが
  記録の halfyear_v2〜v7 とバイト一致することを、採点の前に確かめる(PARITY)。
- 判定は 7 段目(v7 = 画面の値の段):NO_HARM は 3 つの目標の 95% 区間の下限がすべて 0 以下。改善は記録するが主張しない
  (2019〜20 年は選ぶのに使った既読の期間)。比べる数は 1。

    live/.venv/bin/python -m scripts.stable_obstacle2007.stage2 draft --candidate k --output docs/validation-ledger/stage2-obstacle-k-2019-2020.json
    live/.venv/bin/python -m scripts.stable_obstacle2007.stage2 freeze --protocol ...
    live/.venv/bin/python -m scripts.stable_obstacle2007.stage2 run --protocol ... --output artifacts/stable-obstacle2007/stage2/k-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_goal_hurdle_early_archive as archive
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import turf_analogue as ta

from . import confirm, develop
from .develop import require

ROOT = vl.ROOT
SCHEMA = "stable-obstacle2007-stage2-protocol-v1"
YEARS = archive.source.TEST
RECORD = archive.OUT / "archived-predictions.parquet"
RECORD_REPORT = archive.OUT / "report.json"
STAGES = archive.STAGES
CODE = ("scripts/stable_obstacle2007/stage2.py", *confirm.CODE,
        "scripts/jrdb_archive200/stable_goal_hurdle_early_archive.py",
        "scripts/jrdb_archive200/stable_goal_hurdle_early_archive_inputs.py",
        "scripts/jrdb_archive200/stable_goal_hurdle_early_layers.py",
        "scripts/jrdb_archive200/stable_goal_hurdle_early_middle.py")


def _anchors():
    return [dt.date(y, m, 1) for y in YEARS for m in (1, 7)]


def _foundations(name):
    """{anchor: frame} for the control (rows-v1/base cache) or a development run (runs/<name>-v1)."""
    folder = develop.ROWS / "base" if name == confirm.BASE else develop.HOME / "runs" / f"{name}-v1" / "predictions"
    return {a.isoformat(): folder / f"{a.isoformat()}.parquet" for a in _anchors()}


def draft(candidate, output):
    require(candidate in develop.CANDIDATES and candidate != confirm.BASE, f"OBSTACLE_UNKNOWN_CANDIDATE: {candidate}")
    files = {n: {k: _relative_sha(p) for k, p in _foundations(n).items()} for n in (confirm.BASE, candidate)}
    first = [e for e in vl.read()["entries"] if e["id"] == f"confirm-stable-obstacle-2011-2014-{candidate}"]
    require(first and first[0]["result"] and first[0]["result"]["verdict"] == "IMPROVES", "OBSTACLE_STAGE1_NOT_PASSED")
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "stage1": {"ledger_entry": first[0]["id"], "protocol_sha": first[0]["protocol"]},
        "years": list(YEARS), "period": {"from": f"{YEARS[0]}-01-01", "until": f"{YEARS[-1] + 1}-01-01"},
        "candidates": [{"name": candidate, "definition": confirm._definition(candidate)}],
        "base": {"name": confirm.BASE, "definition": confirm._definition(confirm.BASE)},
        "foundations": files,
        "record": {"predictions_sha": file_sha(RECORD), "report_sha": json.loads(RECORD_REPORT.read_text())["report_sha"]},
        "chain": ("stable_goal_hurdle_early_archive v2 replay: v2-v7 coefficients refitted on earlier years only, "
                  "the same coefficients for both foundations; parity with the recorded halfyear_v1..v7 is required"),
        "decision_stage": "v7", "comparisons": 1,
        "interval": {"method": "paired difference, days resampled with replacement within each half-year",
                     "two_sided_level": 0.95, "draws": ta.DRAWS, "seed": ta.SEED},
        "metrics": list(ta.METRICS),
        "verdict": "NO_HARM if all three lower bounds <= 0 at v7; else HARM. Improvement is recorded but not claimed "
                   "(2019-2020 is a seen development period)",
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "OBSTACLE_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def _relative_sha(path):
    return {"path": confirm._relative(path), "sha256": file_sha(path)}


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "OBSTACLE_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["comparisons"] == 1, "OBSTACLE_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "OBSTACLE_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "OBSTACLE_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"OBSTACLE_CODE_CHANGED: {changed}")
    for files in protocol["foundations"].values():
        for item in files.values():
            require(file_sha(ROOT / item["path"]) == item["sha256"], f"OBSTACLE_FOUNDATION_CHANGED: {item['path']}")
    require(file_sha(RECORD) == protocol["record"]["predictions_sha"], "OBSTACLE_RECORD_CHANGED")


def _aligned(rows, files):
    frame = pd.concat([pd.read_parquet(ROOT / f["path"]) for f in files.values()], ignore_index=True)
    joined = rows[["race_id", "horse_id"]].merge(frame.astype({"race_id": rows.race_id.dtype,
                                                                "horse_id": rows.horse_id.dtype}),
                                                  on=["race_id", "horse_id"], how="left", validate="one_to_one")
    require(joined[list(develop.HEADS)].notna().all().all(), "OBSTACLE_FOUNDATION_ROWS")
    return joined[list(develop.HEADS)].to_numpy(float)


@threadpool_limits.wrap(limits=1)
def _chains(protocol):
    """Replay the recorded chronology; return {year: (rows, control stages, candidate stages, fallbacks equal)}."""
    pins = {}
    profile, root, held, _ = archive._read_inputs(ArtifactStore(archive.source.OUT.resolve()), pins)
    history, clocks = archive._archive_history(pins)
    early_years, _ = archive.early.fit_predict(profile, root, history, clocks, years=YEARS,
                                               training_first=archive.source.YEARS[0])
    projected = archive.middle.project(profile, history)
    _, p6, parameters, _ = archive._middle_folds(early_years, projected)
    book = archive.v7.study.CollateralBook(history)
    (cand,) = protocol["candidates"]
    out = {}
    for year in YEARS:
        earlier = early_years[year]
        learn6, pred6, _ = archive._fit_archive({y: f for y, f in p6.items() if y < year},
                                                archive._cutoff(year, earlier.rows))
        panel, design = archive._collateral_design(learn6, pred6, book)
        collateral = archive.v7.study.scoring._fit(panel, design, archive.v7.RECIPE["objective"],
                                                   archive.v7.RECIPE["penalty"])
        support, shift = parameters[year]
        arms = {}
        for name in (confirm.BASE, cand["name"]):
            raw = _aligned(earlier.rows, protocol["foundations"][name])
            arms[name] = archive._alternate(earlier, raw, projected, support, shift, collateral, book)
        same_support = (arms[confirm.BASE][1] == arms[cand["name"]][1]
                        and arms[confirm.BASE][2] == arms[cand["name"]][2])
        out[year] = (earlier.rows, arms[confirm.BASE][0], arms[cand["name"]][0], same_support)
    return out


def _parity(chains):
    record = pd.read_parquet(RECORD)
    for year, (rows, control, _, _) in chains.items():
        part = record.loc[record.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        require(part[["race_id", "horse_id"]].equals(rows[["race_id", "horse_id"]].reset_index(drop=True)),
                f"OBSTACLE_PARITY_ROWS: {year}")
        for stage in STAGES:
            expected = part[[f"halfyear_{stage}_{h}" for h in develop.HEADS]].to_numpy(float)
            require(np.array_equal(expected, control[stage]), f"OBSTACLE_PARITY: {year} {stage}")
    return True


def _frames(chains, stage, arm):
    out = {}
    for _, (rows, control, cand, _) in chains.items():
        values = (control if arm == "control" else cand)[stage]
        frame = rows[["race_date", "race_id", "horse_id", "horse_number"]].reset_index(drop=True).assign(
            **{h: values[:, i] for i, h in enumerate(develop.HEADS)})
        for half, part in frame.groupby(np.where(frame.race_date.str[5:7] < "07", frame.race_date.str[:4] + "-01-01",
                                                 frame.race_date.str[:4] + "-07-01")):
            out[half] = part.reset_index(drop=True)
    return out


def _verdict(pooled):
    return "NO_HARM" if all(pooled[m]["ci95"][0] <= 0 for m in ta.METRICS) else "HARM"


def run(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_OUTPUT_EXISTS")
    rows, _ = develop._load()
    (cand,) = protocol["candidates"]
    chains = _chains(protocol)
    _parity(chains)
    require(all(same for *_, same in chains.values()), "OBSTACLE_CANDIDATE_SUPPORT_DRIFT")
    entry = {
        "id": f"stage2-obstacle-{cand['name']}-{YEARS[0]}-{YEARS[-1]}", "recorded": (today or dt.date.today()).isoformat(),
        "family": confirm.FAMILY, "surfaces": [confirm.SURFACE], "role": "confirmation",
        "question": (f"stage 2: obstacle foundation + {cand['name']} through the v2-v7 corrections (displayed level, v7) "
                     f"vs the production foundation through the same corrections, {protocol['period']['from']}.."
                     f"{protocol['period']['until']}"),
        "periods": [protocol["period"]], "comparisons": 1, "protocol": protocol["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": confirm._relative(output),
        "approximate": False,
        "note": "no-harm check on seen halves; registered after the parity gate and before any score was computed",
    }
    vl.register(entry, ledger)
    by_stage = {s: develop.compare(rows, _frames(chains, s, "control"), _frames(chains, s, "candidate"))
                for s in STAGES}
    primary = by_stage[protocol["decision_stage"]]["pooled"]
    verdict = _verdict(primary)
    store = ArtifactStore(output)
    tape = []
    for _, (rows_y, control, c, _) in chains.items():
        tape.append(rows_y[["race_date", "race_id", "horse_id", "horse_number"]].reset_index(drop=True).assign(
            **{f"{arm}_{s}_{h}": v[s][:, i] for arm, v in (("control", control), ("candidate", c))
               for s in STAGES for i, h in enumerate(develop.HEADS)}))
    store.write_parquet("predictions.parquet", pd.concat(tape, ignore_index=True))
    report = seal({
        "schema": "stable-obstacle2007-stage2-report-v1", "protocol_sha": protocol["protocol_sha"],
        "candidate": cand["name"], "parity": "control v1..v7 bit-identical to the recorded halfyear_v1..v7",
        "verdict": verdict,
        "stages": {s: {"verdict_rule_applied": _verdict(r["pooled"]), "pooled": r["pooled"], "by_half": r["by_half"],
                       "races": r["races"]} for s, r in by_stage.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    vl.close(entry["id"], "IMPROVES" if verdict == "NO_HARM" and all(primary[m]["ci95"][1] < 0 for m in ta.METRICS)
             else "OTHER" if verdict == "NO_HARM" else "HARM",
             {m: [v["delta"], *v["ci95"]] for m, v in primary.items()},
             f"stage 2 at the displayed level {verdict} (no-harm check; seen period, improvement not claimed)", ledger)
    return report


def parity(candidate):
    """Before freezing: replay the chain and check the control parity only (no score is computed)."""
    protocol = {"candidates": [{"name": candidate}],
                "foundations": {n: {k: _relative_sha(p) for k, p in _foundations(n).items()}
                                for n in (confirm.BASE, candidate)}}
    chains = _chains(protocol)
    _parity(chains)
    return {"parity": True, "same_support": all(same for *_, same in chains.values()),
            "rows": {str(y): len(r) for y, (r, *_) in chains.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--candidate", required=True)
    d.add_argument("--output", required=True)
    q = sub.add_parser("parity")
    q.add_argument("--candidate", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    u = sub.add_parser("run")
    u.add_argument("--protocol", required=True)
    u.add_argument("--output", required=True)
    a = parser.parse_args(argv)
    if a.command == "draft":
        print(json.dumps({"candidate": draft(a.candidate, a.output)["candidates"][0]["name"]}))
    elif a.command == "parity":
        print(json.dumps(parity(a.candidate)))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        rep = run(a.protocol, a.output)
        print(json.dumps({"verdict": rep["verdict"], **{
            s: {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in r["pooled"].items()}
            for s, r in rep["stages"].items() if s in ("v1", "v7")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
