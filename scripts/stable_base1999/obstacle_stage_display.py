"""障害の補正の段を、本番の形の土台(K 入り・2007 年からの表)に載せ、v2〜v7 の補正の後(画面の値)で
悪くしないかを確かめる(第 2 段・2026-12-20・利用者「確認に進める」)。

- 第 1 段(`obstacle_stage_confirm`・2011〜17 年)で IMPROVES だった形 1 つ(small_place)が対象。選び直さない。
- 土台は本番に入れる O10 と同じ作り(K 入り・2007 年からの表・学習も 2007 年から)。段の材料は、その土台の
  起点より前だけで学習した予測と着順:2009-01〜2017-07 は prepare で作り、2018 年以降は開発の予測
  (`stable-obstacle2007/develop/runs/k-v1`)を使う。
- 段を足す半期は 2011-01〜2020-07。1 着の重みは確認と同じ決まり(2011-01 に 0.5 から始め、前の半期で一番良かった値)。
  2019〜20 年の段の値だけを、補正の道に流す。
- 補正の道は K の第 2 段(`stable_obstacle2007.stage2`)と同じ再生(v8 採用時の検証 v2・2019〜20 年・244 レース)。
  係数はその年より前の年だけで作り、両方の土台に同じ係数をかける。
  採点の前に 2 つを確かめる:今の土台の 7 段が記録とバイト一致すること、K の土台の 7 段が K の第 2 段の記録とバイト一致すること。
- 比べるのは K の土台 → 補正 と、K の土台+段 → 補正。判定は 7 段目(v7):3 つの下限がすべて 0 以下なら NO_HARM。
  2019〜20 年は既読なので、改善は記録するが主張しない。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_display prepare
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_display parity
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_display draft --output docs/validation-ledger/stage2-obstacle-stage-2019-2020.json
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_display freeze --protocol ...
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_display run --protocol ... --output ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import second_stage_confirm as SC
from scripts.stable_obstacle2007 import develop as D
from scripts.stable_obstacle2007 import stage2 as S2
from scripts.stable_rollover221 import turf_analogue as ta

from . import obstacle_develop as OD
from . import obstacle_stage as O
from . import obstacle_stage_confirm as OC

ROOT = vl.ROOT
SCHEMA = "stable-obstacle1999-stage-display-protocol-v1"
HOME = ROOT / "artifacts/stable-obstacle2007/stage-display"
MATERIAL = HOME / "material-v1"
FOUNDATION = HOME / "foundation-v1"
DEVELOPMENT = D.HOME / "runs/k-v1/predictions"
K_STAGE2 = ROOT / "artifacts/stable-obstacle2007/stage2/k-v1/predictions.parquet"
TABLE, HISTORY = "2007", "2007-01-01"
MATERIAL_ANCHORS = tuple(dt.date(y, m, 1) for y in range(2009, 2018) for m in (1, 7))
STAGE_HALVES = tuple(f"{y}-{m}" for y in range(2011, 2021) for m in ("01", "07"))
CHAIN_HALVES = tuple(f"{y}-{m}" for y in S2.YEARS for m in ("01", "07"))
BASE, CANDIDATE = "k", "k_stage"
CODE = (*OC.CODE, "scripts/stable_base1999/obstacle_stage_display.py", *S2.CODE)


def require(condition, code):
    D.require(condition, code)


def prepare(workers=6):
    """The K foundation (2007 table) before 2018, then the stage on top of it; writes the 2019-2020 candidate values."""
    require(not MATERIAL.exists() and not FOUNDATION.exists(), "OBSTACLE_STAGE_DISPLAY_EXISTS")
    made = OD.predict(TABLE, HISTORY, "k", MATERIAL_ANCHORS, workers)
    store = ArtifactStore(MATERIAL)
    for key, (part, _) in made.items():
        store.write_parquet(f"predictions/{key}.parquet", part)
    store.write_json("receipt.json", seal({
        "schema": "stable-obstacle2007-stage-display-material-v1", "table": TABLE, "history_from": HISTORY,
        "anchors": [a.isoformat() for a in MATERIAL_ANCHORS], "fits": {k: i for k, (_, i) in made.items()},
        "files": {k: file_sha(MATERIAL / f"predictions/{k}.parquet") for k in made}}, "receipt_sha"))
    data, columns = frame()
    spec = O.VARIANTS[OC.CANDIDATE["development_variant"]]
    add, _ = O.stage_scores(data, columns, STAGE_HALVES, spec)
    cand, weights, _ = SC.adjust(data, add, {"win": OC.CANDIDATE["win_weights"], "place": O.FIRST_WEIGHTS["place"]})
    adds = {h: O.place_scores(data, columns, STAGE_HALVES, spec, h, lab)
            for h, lab in zip(O.HEADS[1:], O.LABELS[1:], strict=True)}
    made = O.with_place(data, cand.reset_index(drop=True), adds, OC.CANDIDATE["place_stage"]["weight"])
    rows = data.loc[add.notna(), ["race_date", *O.KEYS, "horse_number"]].reset_index(drop=True)
    require(rows[O.KEYS].equals(made[O.KEYS]), "OBSTACLE_STAGE_DISPLAY_ROWS")
    out = ArtifactStore(FOUNDATION)
    for half in CHAIN_HALVES:
        part = made.half.eq(half).to_numpy()
        out.write_parquet(f"predictions/{half}-01.parquet",
                          rows.loc[part].reset_index(drop=True).assign(**{h: made.loc[part, h].to_numpy() for h in O.HEADS}))
    receipt = seal({"schema": "stable-obstacle2007-stage-display-foundation-v1", "candidate": OC.CANDIDATE,
                    "stage_halves": list(STAGE_HALVES), "win_weights": weights[O.HEADS[0]],
                    "note": "win weights chosen as in the confirmation; 2011-2018 losses were read for that only"},
                   "receipt_sha")
    out.write_json("receipt.json", receipt)
    return receipt


def frame():
    receipt = json.loads((MATERIAL / "receipt.json").read_text())
    files = [MATERIAL / f"predictions/{k}.parquet" for k in receipt["files"]]
    require(all(file_sha(f) == receipt["files"][f.stem] for f in files), "OBSTACLE_STAGE_DISPLAY_MATERIAL")
    files += sorted(DEVELOPMENT.glob("*.parquet"))
    require(len({f.stem for f in files}) == len(files) == 36, "OBSTACLE_STAGE_DISPLAY_HALVES")
    pred = pd.concat([pd.read_parquet(f).assign(half=f.stem[:7]) for f in files], ignore_index=True)
    rows, rows_receipt = D._load(OD.TABLES[TABLE])
    table = D._with_groups(rows, ("K",))
    columns = [*rows_receipt["numeric"], *D._columns("K")]
    data = pred.merge(table[[*O.KEYS, *O.LABELS, *columns]], on=O.KEYS, how="left", validate="one_to_one")
    require(data[list(O.LABELS)].notna().all().all(), "OBSTACLE_STAGE_DISPLAY_LABELS")
    data = data.sort_values(["half", "race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    data["log_p"] = np.log(data.win_probability / data.groupby("race_id").win_probability.transform("sum"))
    return data, columns


def _foundations():
    k = {a.isoformat(): DEVELOPMENT / f"{a.isoformat()}.parquet" for a in S2._anchors()}
    stage = {a.isoformat(): FOUNDATION / f"predictions/{a.isoformat()}.parquet" for a in S2._anchors()}
    return {name: {key: S2._relative_sha(p) for key, p in files.items()} for name, files in
            ((S2.confirm.BASE, S2._foundations(S2.confirm.BASE)), (BASE, k), (CANDIDATE, stage))}


def _chains(foundations):
    """Two replays (control and K; control and K + stage): both parity gates, then {year: (rows, K, K + stage)}."""
    first = S2._chains({"candidates": [{"name": BASE}], "foundations": foundations})
    second = S2._chains({"candidates": [{"name": CANDIDATE}], "foundations": foundations})
    S2._parity(first)
    S2._parity(second)
    record = pd.read_parquet(K_STAGE2)
    for year, (rows, _, k, _) in first.items():
        part = record.loc[record.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        require(part[["race_id", "horse_id"]].equals(rows[["race_id", "horse_id"]].reset_index(drop=True)),
                f"OBSTACLE_K_PARITY_ROWS: {year}")
        for stage in S2.STAGES:
            expected = part[[f"candidate_{stage}_{h}" for h in D.HEADS]].to_numpy(float)
            require(np.array_equal(expected, k[stage]), f"OBSTACLE_K_PARITY: {year} {stage}")
    same = {y: (first[y][3], second[y][3]) for y in first}
    return {y: (first[y][0], first[y][2], second[y][2]) for y in first}, same


def parity():
    chains, same = _chains(_foundations())
    return {"parity": True, "same_support": {str(y): v for y, v in same.items()},
            "rows": {str(y): len(c[0]) for y, c in chains.items()}}


def draft(output):
    output = Path(output)
    require(not output.exists(), "OBSTACLE_PROTOCOL_EXISTS")
    first = [e for e in vl.read()["entries"] if e["id"] == "confirm-stable-obstacle-2011-2017-obstacle-stage-small-place"]
    require(first and first[0]["result"]["verdict"] == "IMPROVES", "OBSTACLE_STAGE1_NOT_PASSED")
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "stage1": {"ledger_entry": first[0]["id"], "protocol_sha": first[0]["protocol"]},
        "candidate": OC.CANDIDATE, "base": "the K foundation (2007 table, trained from 2007; the O10 recipe)",
        "foundations": _foundations(),
        "foundation_receipt_sha": json.loads((FOUNDATION / "receipt.json").read_text())["receipt_sha"],
        "years": list(S2.YEARS), "period": {"from": f"{S2.YEARS[0]}-01-01", "until": f"{S2.YEARS[-1] + 1}-01-01"},
        "chain": "stable_obstacle2007.stage2 replay; parity of control with the record and of K with the K stage-2 record",
        "decision_stage": "v7", "comparisons": 1,
        "interval": {"method": "paired difference, days resampled with replacement within each half-year",
                     "two_sided_level": 0.95, "draws": ta.DRAWS, "seed": ta.SEED},
        "metrics": list(ta.METRICS),
        "verdict": "NO_HARM if all three lower bounds <= 0 at v7; else HARM. Improvement is recorded but not claimed "
                   "(2019-2020 is a seen development period)",
        "code": {p: file_sha(ROOT / p) for p in dict.fromkeys(CODE)},
    }
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["comparisons"] == 1, "OBSTACLE_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "OBSTACLE_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "OBSTACLE_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"OBSTACLE_CODE_CHANGED: {changed}")
    require(protocol["candidate"] == json.loads(json.dumps(OC.CANDIDATE)), "OBSTACLE_STAGE_CANDIDATE_CHANGED")
    require(protocol["foundations"] == _foundations(), "OBSTACLE_FOUNDATION_CHANGED")


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["frozen"] is False, "OBSTACLE_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in dict.fromkeys(CODE)})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def _frames(chains, stage, arm):
    out = {}
    for rows, k, cand in chains.values():
        values = (k if arm == BASE else cand)[stage]
        frame_ = rows[["race_date", "race_id", "horse_id", "horse_number"]].reset_index(drop=True).assign(
            **{h: values[:, i] for i, h in enumerate(D.HEADS)})
        for half, part in frame_.groupby(np.where(frame_.race_date.str[5:7] < "07", frame_.race_date.str[:4] + "-01-01",
                                                  frame_.race_date.str[:4] + "-07-01")):
            out[half] = part.reset_index(drop=True)
    return out


def run(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_OUTPUT_EXISTS")
    rows, _ = D._load()
    chains, same = _chains(protocol["foundations"])
    entry = {
        "id": f"stage2-obstacle-stage-small-place-{S2.YEARS[0]}-{S2.YEARS[-1]}",
        "recorded": (today or dt.date.today()).isoformat(), "family": "stable-obstacle", "surfaces": ["obstacle"],
        "role": "confirmation",
        "question": ("stage 2: K foundation + outcome second stage through the v2-v7 corrections (displayed level, v7) vs "
                     f"the K foundation through the same corrections, {protocol['period']['from']}..{protocol['period']['until']}"),
        "periods": [protocol["period"]], "comparisons": 1, "protocol": protocol["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT)), "approximate": False,
        "note": "no-harm check on seen halves; registered after both parity gates and before any score was computed",
    }
    vl.register(entry, ledger)
    by_stage = {s: D.compare(rows, _frames(chains, s, BASE), _frames(chains, s, CANDIDATE)) for s in S2.STAGES}
    primary = by_stage[protocol["decision_stage"]]["pooled"]
    verdict = S2._verdict(primary)
    store = ArtifactStore(output)
    store.write_parquet("predictions.parquet", pd.concat([
        r[["race_date", "race_id", "horse_id", "horse_number"]].reset_index(drop=True).assign(
            **{f"{arm}_{s}_{h}": v[s][:, i] for arm, v in ((BASE, k), (CANDIDATE, c))
               for s in S2.STAGES for i, h in enumerate(D.HEADS)}) for r, k, c in chains.values()], ignore_index=True))
    report = seal({
        "schema": "stable-obstacle1999-stage-display-report-v1", "protocol_sha": protocol["protocol_sha"],
        "parity": "control v1..v7 = recorded halfyear; K v1..v7 = K stage-2 record (bit for bit)",
        "same_support": {str(y): v for y, v in same.items()}, "verdict": verdict,
        "stages": {s: {"verdict_rule_applied": S2._verdict(r["pooled"]), "pooled": r["pooled"], "by_half": r["by_half"],
                       "races": r["races"]} for s, r in by_stage.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    vl.close(entry["id"], "IMPROVES" if verdict == "NO_HARM" and all(primary[m]["ci95"][1] < 0 for m in ta.METRICS)
             else "OTHER" if verdict == "NO_HARM" else "HARM",
             {m: [v["delta"], *v["ci95"]] for m, v in primary.items()},
             f"stage 2 at the displayed level {verdict} (no-harm check; seen period, improvement not claimed)", ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("--workers", type=int, default=6)
    sub.add_parser("parity")
    sub.add_parser("draft").add_argument("--output", required=True)
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    r = sub.add_parser("run")
    r.add_argument("--protocol", required=True)
    r.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.action == "prepare":
        print(json.dumps({k: v for k, v in prepare(a.workers).items() if k in ("receipt_sha", "win_weights")}))
    elif a.action == "parity":
        print(json.dumps(parity()))
    elif a.action == "draft":
        print(json.dumps({"years": draft(a.output)["years"]}))
    elif a.action == "freeze":
        print(freeze(a.protocol))
    else:
        rep = run(a.protocol, a.output)
        print(json.dumps({"verdict": rep["verdict"], **{
            s: {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in r["pooled"].items()}
            for s, r in rep["stages"].items() if s in ("v1", "v4", "v7")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
