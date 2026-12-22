"""障害の補正の段を、形を 1 つに固定して 2011〜17 年で 1 回だけ確かめる(2026-12-20・利用者「A で進める」)。

候補(開発 2018〜26 年で選んだ形。ここでは選び直さない・`obstacle_stage` の small_place):
- 相手は K 入りの土台(1999 年からの表・学習も 1999 年から)の予測。どれも起点より前だけで学習した値
  (`stable-obstacle1999/stage/material-v1`)。
- 1 着:勝ち馬を学ぶ段(葉 7・葉の最小 50・100 本・土台の対数から始めるレース内 softmax)。重みは半期ごとに、
  それより前の採点済みの半期で一番良かった値(初め 0.5・0〜1.5)。
- 2 着以内・3 着以内:それぞれのラベルで学ぶ二値の段(同じ木・土台のロジットから始める)を重み 0.5 で足し、
  レースの合計を足す前に戻す。最後に 1 着 ≤ 2 着以内 ≤ 3 着以内 になるよう下から持ち上げる。
- 段は採点する半期より前の半期の材料(2003-01 から)だけで学ぶ。入力は土台の 132 列。オッズは使わない。

採点は開発と同じ(`stable_obstacle2007.develop.compare`:日を半期ごとに復元抽出・3 つの目標の上端がすべて 0 未満で IMPROVES)。
2011〜14 年は K の確認(取り置き 2 つ・上限 1 回)に、2015〜17 年は以前の確認に使った期間。この候補を選ぶのには
使っていない。台帳の札の決まりでは CLEAN と出るが、取り置きを 2 回目に使うので SEEN として扱う。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_confirm rehearse
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_confirm draft --output docs/validation-ledger/confirm-obstacle-stage-2011-2017.json
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_confirm freeze --protocol ...
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_stage_confirm run --protocol ... --output ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import second_stage_confirm as SC
from scripts.stable_obstacle2007 import develop as D

from . import obstacle_stage as O

ROOT = vl.ROOT
SCHEMA = "stable-obstacle1999-stage-confirmation-protocol-v1"
WINDOW = {"from": "2011-01-01", "until": "2018-01-01"}
HALVES = tuple(f"{y}-{m}" for y in range(2011, 2018) for m in ("01", "07"))
CANDIDATE = {
    "name": "obstacle-stage-small-place", "development_variant": "small_place",
    "win_stage": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "base_params": O.BASE_PARAMS,
                  "objective": "race softmax on the winner, init log p"},
    "place_stage": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}, "objective": "binary on top2 / top3, init logit p",
                    "weight": 0.5, "race_sums": "kept (second_stage.keep_sum)"},
    "win_weights": O.FIRST_WEIGHTS["win"], "training": "every material half before the scored half (from 2003-01)",
    "order": "after the shift, top2 = max(top2, win) and top3 = max(top3, top2)",
}
CODE = (*O.CODE, "scripts/stable_base1999/obstacle_stage_confirm.py", "scripts/stable_rollover221/turf_analogue.py",
        "scripts/validation_ledger.py")


def require(condition, code):
    D.require(condition, code)


def evaluate(halves):
    spec = O.VARIANTS[CANDIDATE["development_variant"]]
    require(spec["place"] and "recent" not in spec and spec["rounds"] == CANDIDATE["win_stage"]["rounds"]
            and spec["params"] == CANDIDATE["win_stage"]["params"] == CANDIDATE["place_stage"]["params"], "OBSTACLE_STAGE_SPEC")
    data, columns, rows, shas = O.frame()
    add, gain = O.stage_scores(data, columns, halves, spec)
    base = data.loc[add.notna(), ["race_date", *O.KEYS, "horse_number", "half", *O.HEADS]]
    cand, weights, crossed = SC.adjust(data, add, {"win": CANDIDATE["win_weights"], "place": O.FIRST_WEIGHTS["place"]})
    adds = {h: O.place_scores(data, columns, halves, spec, h, lab) for h, lab in zip(O.HEADS[1:], O.LABELS[1:], strict=True)}
    made = O.with_place(data, cand.reset_index(drop=True), adds, CANDIDATE["place_stage"]["weight"])
    result = D.compare(rows, O._by_half(base), O._by_half(made))
    return {"shas": shas, "scored_halves": sorted(base.half.unique()), "scored_rows": len(made),
            "win_weights": weights[O.HEADS[0]], "top_gain": gain.head(15).round(4).to_dict(), "result": result}, made


def rehearse():
    """The same path on the development period: must give the development numbers of small_place / place_stage_0.5."""
    made, _ = evaluate([a.isoformat()[:7] for a in D.DEV_ANCHORS])
    dev = json.loads((O.HOME / "develop/small_place-v1/report.json").read_text())["result"]["place_stage_0.5"]["pooled"]
    now = made["result"]["pooled"]
    require(all(now[m]["delta"] == dev[m]["delta"] and now[m]["ci95"] == dev[m]["ci95"] for m in dev), "OBSTACLE_STAGE_REHEARSAL")
    return {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in now.items()}


def draft(output):
    output = Path(output)
    require(not output.exists(), "OBSTACLE_STAGE_PROTOCOL_EXISTS")
    receipt = json.loads((O.MATERIAL / "receipt.json").read_text())
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation", "candidate": CANDIDATE,
        "base": "the K foundation (1999 table, trained from 1999), each half fitted before its anchor",
        "material": {"path": str(O.MATERIAL.relative_to(ROOT)), "receipt_sha": receipt["receipt_sha"]},
        "window": WINDOW, "scored_halves": list(HALVES), "comparisons": 1,
        "interval": "stable_obstacle2007.develop.compare: days resampled with replacement within each half-year, 95%",
        "metrics": ["winner_nll", "top2_bce", "top3_bce"],
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "if_improves": "the candidate goes on to the displayed-level check (after v2-v7) and a production design; "
                       "otherwise it is not adopted",
        "prior_use_of_the_window": "2011-2014: the K confirmation (reservations stable-obstacle-2011-2012 and 2013-2014, "
                                   "max 1 use, used); 2015-2017: earlier obstacle confirmations. Never used to choose "
                                   "this candidate. Treated as SEEN whatever the ledger label says.",
        "development": "chosen on 2018-2026 (seen): docs/plan/stable-obstacle-accuracy-20261218.md section 8",
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["role"] == "confirmation" and protocol["comparisons"] == 1,
            "OBSTACLE_STAGE_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "OBSTACLE_STAGE_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "OBSTACLE_STAGE_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"OBSTACLE_STAGE_CODE_CHANGED: {changed}")
    require(protocol["candidate"] == json.loads(json.dumps(CANDIDATE)), "OBSTACLE_STAGE_CANDIDATE_CHANGED")
    receipt = json.loads((O.MATERIAL / "receipt.json").read_text())
    require(protocol["material"]["receipt_sha"] == receipt["receipt_sha"], "OBSTACLE_STAGE_MATERIAL_CHANGED")


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["frozen"] is False, "OBSTACLE_STAGE_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(), code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def _entry(protocol, day, source):
    return {
        "id": f"confirm-stable-obstacle-2011-2017-{protocol['candidate']['name']}", "recorded": day,
        "family": "stable-obstacle", "surfaces": ["obstacle"], "role": "confirmation",
        "question": ("confirmation: an outcome-fitted second stage (win) and place stages on top of the K foundation vs "
                     "the K foundation on 2011-2017 (one form fixed on 2018-2026)"),
        "periods": [dict(WINDOW)], "comparisons": 1, "protocol": protocol["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": source, "approximate": False,
        "note": "registered by obstacle_stage_confirm.run before any score was computed; 2011-2014 reservations were "
                "already used once by the K confirmation, so a pass is treated as SEEN",
    }


def run(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_STAGE_OUTPUT_EXISTS")
    entry = _entry(protocol, (today or dt.date.today()).isoformat(), str(output.relative_to(ROOT)))
    require(all(e["id"] != entry["id"] for e in vl.read(ledger)["entries"]), "OBSTACLE_STAGE_ALREADY_SCORED")
    vl.register(entry, ledger)
    made, cand = evaluate(list(HALVES))
    require(made["scored_halves"] == list(HALVES), "OBSTACLE_STAGE_WINDOW")
    report = seal({"schema": "stable-obstacle1999-stage-confirmation-report-v1", "protocol_sha": protocol["protocol_sha"],
                   **made}, "report_sha")
    store = ArtifactStore(output)
    store.write_parquet("predictions.parquet", cand)
    store.write_json("report.json", report)
    pooled, verdict = made["result"]["pooled"], made["result"]["verdict_development_only"]
    label = vl.close(entry["id"], verdict, {m: [v["delta"], *v["ci95"]] for m, v in pooled.items()},
                     "goes on to the displayed-level check (treated as SEEN)" if verdict == "IMPROVES" else "not adopted",
                     ledger)
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("rehearse")
    sub.add_parser("draft").add_argument("--output", required=True)
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    r = sub.add_parser("run")
    r.add_argument("--protocol", required=True)
    r.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.action == "rehearse":
        print(json.dumps(rehearse()))
    elif a.action == "draft":
        print(json.dumps({"scored_halves": draft(a.output)["scored_halves"]}))
    elif a.action == "freeze":
        print(freeze(a.protocol))
    else:
        report, label = run(a.protocol, a.output)
        r = report["result"]
        print(json.dumps({"verdict": r["verdict_development_only"], "ledger_label": label,
                          **{m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in r["pooled"].items()},
                          "by_half_winner": {h: round(v["winner_nll"], 4) for h, v in r["by_half"].items()},
                          "races": r["races"], "last_win_weight": list(report["win_weights"].values())[-1]}))


if __name__ == "__main__":
    main()
