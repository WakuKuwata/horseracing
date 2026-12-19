"""窓 B で MARGINAL だった作り方の候補を、別の未読の期間で 1 回だけ確かめる(confirmation・2026-12-18)。

- 候補は窓 B の第 1 段の報告が第 2 段へ送ったもの 1 つだけ(ここで選び直さない)。比べる数は 1・区間は 95%。
- 期間は台帳の取り置き(reserve で登録)。安定予測の平地で一度も採点していない期間に限る。
- 採点・判定・組み合わせの形の扱いは stage1_recipe と同じ。窓 B の手順(stage1_recipe.py)は書き換えない。

    live/.venv/bin/python -m scripts.stable_base2007.stage1_recipe_confirm reserve --from 2011-01-01 --until 2013-01-01 --reason ...
    live/.venv/bin/python -m scripts.stable_base2007.stage1_recipe_confirm draft --reservation stable-flat-2011-2012 \\
        --stage1-protocol docs/validation-ledger/stage1-window-b.json \\
        --stage1-report artifacts/stable-base2007/stage1/window-b-recipe-v1/report.json \\
        --output docs/validation-ledger/confirm-recipe-2011-2012.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal

from . import develop, develop_recipe, stage1, stage1_recipe
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-recipe-confirmation-protocol-v1"
CODE = (*stage1_recipe.CODE, "scripts/stable_base2007/stage1_recipe_confirm.py")


def reserve(start, until, reason, *, ledger=vl.LEDGER, today=None):
    """Reserve a never-scored flat period for one confirmation (before anything is scored on it)."""
    state = vl.read(ledger)
    rid = f"stable-flat-{start[:4]}-{int(until[:4]) - 1}"
    require(all(r["id"] != rid for r in state["reservations"]), "CONFIRM_RESERVATION_EXISTS")
    for surface in ("turf", "dirt"):
        st = vl.status(state, "stable-flat", surface, start, until)
        require(st["clean"] and not any(st["halves"].values()) and not st["reserved"], f"CONFIRM_PERIOD_USED: {surface}")
    state["reservations"].append({
        "id": rid, "family": "stable-flat", "surfaces": ["turf", "dirt"], "from": start, "until": until,
        "reserved_on": (today or dt.date.today()).isoformat(), "max_uses": 1, "reason": reason,
    })
    vl.write(state, ledger)
    return rid


def draft(reservation_id, stage1_protocol, stage1_report, output, *, rows_dir=develop_recipe.ROWS, draws=20000,
          seed=20261219, ledger=vl.LEDGER):
    state = vl.read(ledger)
    (item,) = (r for r in state["reservations"] if r["id"] == reservation_id)
    start, until = dt.date.fromisoformat(item["from"]), dt.date.fromisoformat(item["until"])
    anchors = [dt.date(y, m, 1) for y in range(start.year, until.year) for m in (1, 7)]
    anchors = [a for a in anchors if start <= a < until]
    report = json.loads(Path(stage1_report).read_text())
    require(report == seal({k: v for k, v in report.items() if k != "report_sha"}, "report_sha"), "CONFIRM_STAGE1_REPORT")
    first = json.loads(Path(stage1_protocol).read_text())
    stage1_recipe.check(first)
    require(first["protocol_sha"] == report["protocol_sha"], "CONFIRM_STAGE1_PROTOCOL_MISMATCH")
    chosen = report["stage2_candidate"]
    require(chosen is not None, "CONFIRM_NOTHING_TO_CONFIRM")
    (fixed,) = [c for c in first["candidates"] if c["name"] == chosen]
    text = f"split={fixed['win']}+{fixed['place']}" if fixed["win"] != fixed["place"] else fixed["win"]
    candidate = stage1_recipe._candidate(text)
    require(candidate == fixed, "CONFIRM_CANDIDATE_MISMATCH")
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "window": {"reservation": item["id"], "from": item["from"], "until": item["until"]},
        "anchors": [a.isoformat() for a in anchors],
        "columns": develop_recipe.BASE,
        "base": {"variant": stage1_recipe.BASE_VARIANT, "definition": stage1_recipe._variant(stage1_recipe.BASE_VARIANT)},
        "rows": {"path": stage1._relative(rows_dir), "receipt_sha": receipt["receipt_sha"]},
        "confirms": {"stage1_protocol": stage1._relative(stage1_protocol),
                     "stage1_report": stage1._relative(stage1_report), "stage1_report_sha": report["report_sha"],
                     "stage1_protocol_sha": report["protocol_sha"]},
        "candidates": [candidate],
        "max_win_above_top2_share": stage1_recipe.MAX_CROSSED,
        "comparisons": 1,
        "interval": {"method": "paired difference, days resampled with replacement within each half-year",
                     "two_sided_level": 0.95, "draws": draws, "seed": seed},
        "metrics": list(stage1.METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "note": "history from 2008: the first anchors train on few years (2011-01: results 2008-2009, calibration 2010)",
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "STAGE1_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE1_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["role"] == "confirmation", "STAGE1_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "STAGE1_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "STAGE1_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"STAGE1_CODE_CHANGED: {changed}")
    require(protocol["base"]["definition"] == stage1_recipe._variant(stage1_recipe.BASE_VARIANT),
            "STAGE1_RECIPE_BASE_CHANGED")
    (c,) = protocol["candidates"]
    for name, definition in c["variants"].items():
        require(stage1_recipe._variant(name) == definition, f"STAGE1_CANDIDATE_CHANGED: {c['name']} ({name})")
    require(protocol["comparisons"] == 1, "STAGE1_K")


def _entry(protocol, day, source):
    window, (c,) = protocol["window"], protocol["candidates"]
    return {
        "id": f"confirm-{window['reservation']}-recipe-{c['name']}", "recorded": day, "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": (f"confirmation: base + {protocol['columns']} built as {c['name']} vs the current recipe on "
                     f"{window['from']}..{window['until']} (stage 1 window B was IMPROVES but MARGINAL)"),
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": source, "approximate": False,
        "note": "registered by stage1_recipe_confirm.run before any score was computed",
    }


def run(protocol_path, output, *, workers=6, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    window = protocol["window"]
    state = vl.read(ledger)
    (item,) = (r for r in state["reservations"] if r["id"] == window["reservation"])
    require(len(vl.reservation_uses(state, item)) < item["max_uses"], "STAGE1_WINDOW_ALREADY_USED")
    for surface in ("turf", "dirt"):
        require(vl.status(state, "stable-flat", surface, window["from"], window["until"])["clean"], "STAGE1_WINDOW_SEEN")
    anchors = [dt.date.fromisoformat(a) for a in protocol["anchors"]]
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    require(all(window["from"] <= a.isoformat() < window["until"] for a in anchors) and last <= window["until"],
            "STAGE1_ANCHORS")
    rows_dir = ROOT / protocol["rows"]["path"]
    rows, receipt = develop._load(rows_dir)
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"], "STAGE1_ROWS_CHANGED")
    output = Path(output).resolve()
    require(not output.exists(), "STAGE1_OUTPUT_EXISTS")
    entry = _entry(protocol, (today or dt.date.today()).isoformat(), stage1._relative(output))
    vl.register(entry, ledger)
    (c,) = protocol["candidates"]
    store = ArtifactStore(output)
    made = {}
    for name in [stage1_recipe.BASE_VARIANT, *sorted(c["variants"])]:
        made[name] = stage1_recipe._predict(rows_dir, name, anchors, workers)
        for key, (frame, _) in made[name].items():
            store.write_parquet(f"predictions/{name}/{key}.parquet", frame)
    base = {k: f for k, (f, _) in made[stage1_recipe.BASE_VARIANT].items()}
    cand, crossed, total = stage1_recipe._combine(made[c["win"]], made[c["place"]])
    result = stage1.score(rows, base, cand, protocol["interval"])
    result["win_above_top2_rows"], result["rows"] = crossed, total
    if crossed > total * protocol["max_win_above_top2_share"]:
        result["verdict"] = "HARM"
    report = seal({
        "schema": "stable-base2007-recipe-confirmation-report-v1", "protocol_sha": protocol["protocol_sha"],
        "anchors": [a.isoformat() for a in anchors], "candidate": c["name"], "result": result,
        "fits": {n: {k: i for k, (_, i) in m.items()} for n, m in made.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    vl.close(entry["id"], result["verdict"], {m: [v["delta"], *v["interval"]] for m, v in result["pooled"].items()},
             "confirmed" if result["verdict"] == "IMPROVES" else "not confirmed", ledger)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reserve")
    r.add_argument("--from", dest="start", required=True)
    r.add_argument("--until", required=True)
    r.add_argument("--reason", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--reservation", required=True)
    d.add_argument("--stage1-protocol", required=True)
    d.add_argument("--stage1-report", required=True)
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    u = sub.add_parser("run")
    u.add_argument("--protocol", required=True)
    u.add_argument("--output", required=True)
    u.add_argument("--workers", type=int, default=6)
    a = parser.parse_args(argv)
    if a.command == "reserve":
        print(reserve(a.start, a.until, a.reason))
    elif a.command == "draft":
        out = draft(a.reservation, a.stage1_protocol, a.stage1_report, a.output)
        print(json.dumps({"anchors": out["anchors"], "candidate": out["candidates"][0]["name"]}))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        rep = run(a.protocol, a.output, workers=a.workers)
        res = rep["result"]
        print(json.dumps({"candidate": rep["candidate"], "verdict": res["verdict"],
                          **{m: [round(v["delta"], 5), [round(x, 5) for x in v["interval"]]]
                             for m, v in res["pooled"].items()},
                          "turf": round(res["turf"]["winner_nll"]["delta"], 5),
                          "dirt": round(res["dirt"]["winner_nll"]["delta"], 5),
                          "by_year": res["by_year"], "win_above_top2_rows": res["win_above_top2_rows"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
