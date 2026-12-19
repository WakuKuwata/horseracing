"""障害の土台の候補を、未読の取り置きの期間で 1 回だけ確かめる(confirmation・2026-12-19)。

- 候補は開発(2018〜2026 年・develop.py)で選んだもの 1 つだけ(ここで選び直さない)。比べる数は 1・区間は 95%。
- 期間は台帳の取り置き(reserve で登録・いくつかを続けて 1 つの窓にしてよい)。障害で一度も採点していない期間に限る。
- 相手は今の土台(develop の control)。学習の作り(2007 年から・校正は直近 1 年・半年ごと)は本番と同じで、
  早い起点ほど学習の年が少ない(2011-01 の起点は 2007〜09 年で学習・2010 年で校正)。
- 採点は develop.compare と同じ(日を半期ごとに復元抽出・3 つの目標・上端がすべて 0 未満なら IMPROVES)。
- 比べるのは土台の出力(v2〜v7 の補正の前)。画面の値に入れるには、補正の後での確かめが別に要る。

    live/.venv/bin/python -m scripts.stable_obstacle2007.confirm reserve --from 2011-01-01 --until 2013-01-01 --reason ...
    live/.venv/bin/python -m scripts.stable_obstacle2007.confirm draft --candidate k \\
        --reservations stable-obstacle-2011-2012 stable-obstacle-2013-2014 \\
        --output docs/validation-ledger/confirm-obstacle-k-2011-2014.json
    live/.venv/bin/python -m scripts.stable_obstacle2007.confirm freeze --protocol ...
    live/.venv/bin/python -m scripts.stable_obstacle2007.confirm run --protocol ... --output ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import turf_analogue as ta

from . import develop
from .develop import require

ROOT = vl.ROOT
FAMILY, SURFACE = "stable-obstacle", "obstacle"
SCHEMA = "stable-obstacle2007-confirmation-protocol-v1"
BASE = "control"
CODE = ("scripts/stable_obstacle2007/confirm.py", "scripts/stable_obstacle2007/develop.py",
        "scripts/stable_obstacle2007/materials.py", "scripts/stable_rollover221/turf_analogue.py",
        "scripts/jrdb_archive200/stable_production_training.py", "scripts/validation_ledger.py")


def _relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _definition(name):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in develop.CANDIDATES[name].items()}


def reserve(start, until, reason, *, ledger=vl.LEDGER, today=None):
    """Reserve a never-scored obstacle period for one confirmation (before anything is scored on it)."""
    state = vl.read(ledger)
    rid = f"{FAMILY}-{start[:4]}-{int(until[:4]) - 1}"
    require(all(r["id"] != rid for r in state["reservations"]), "OBSTACLE_RESERVATION_EXISTS")
    st = vl.status(state, FAMILY, SURFACE, start, until)
    require(st["clean"] and not any(st["halves"].values()) and not st["reserved"], "OBSTACLE_PERIOD_USED")
    state["reservations"].append({
        "id": rid, "family": FAMILY, "surfaces": [SURFACE], "from": start, "until": until,
        "reserved_on": (today or dt.date.today()).isoformat(), "max_uses": 1, "reason": reason,
    })
    vl.write(state, ledger)
    return rid


def _window(state, reservation_ids):
    items = []
    for rid in reservation_ids:
        (item,) = (r for r in state["reservations"] if r["id"] == rid)
        require(item["family"] == FAMILY and SURFACE in item["surfaces"], f"OBSTACLE_RESERVATION_FAMILY: {rid}")
        items.append(item)
    items.sort(key=lambda r: r["from"])
    require(all(a["until"] == b["from"] for a, b in zip(items, items[1:])), "OBSTACLE_RESERVATIONS_NOT_CONTIGUOUS")
    return items, items[0]["from"], items[-1]["until"]


def draft(candidate, reservation_ids, output, *, rows_dir=develop.ROWS, ledger=vl.LEDGER):
    require(candidate in develop.CANDIDATES and candidate != BASE, f"OBSTACLE_UNKNOWN_CANDIDATE: {candidate}")
    state = vl.read(ledger)
    items, start, until = _window(state, reservation_ids)
    first, last = dt.date.fromisoformat(start), dt.date.fromisoformat(until)
    anchors = [dt.date(y, m, 1) for y in range(first.year, last.year) for m in (1, 7)]
    anchors = [a for a in anchors if first <= a < last]
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "window": {"reservations": [r["id"] for r in items], "from": start, "until": until},
        "anchors": [a.isoformat() for a in anchors],
        "base": {"name": BASE, "definition": _definition(BASE)},
        "candidates": [{"name": candidate, "definition": _definition(candidate)}],
        "rows": {"path": _relative(rows_dir), "receipt_sha": receipt["receipt_sha"]},
        "materials": {g: json.loads((develop.materials.OUT / f"{g}.json").read_text())["sha256"]
                      for g in develop.CANDIDATES[candidate].get("groups", ())},
        "comparisons": 1,
        "interval": {"method": "paired difference, days resampled with replacement within each half-year",
                     "two_sided_level": 0.95, "draws": ta.DRAWS, "seed": ta.SEED},
        "metrics": list(ta.METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "selected_from": "development 2018-2026 (develop.py; 6 column candidates, recorded as selection entries)",
        "note": ("history from 2007 as in production: the first anchors train on few years "
                 "(2011-01: results 2007-2009, calibration 2010)"),
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "OBSTACLE_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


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
    require(protocol["schema"] == SCHEMA and protocol["role"] == "confirmation", "OBSTACLE_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "OBSTACLE_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "OBSTACLE_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"OBSTACLE_CODE_CHANGED: {changed}")
    require(protocol["base"]["definition"] == _definition(BASE), "OBSTACLE_BASE_CHANGED")
    (c,) = protocol["candidates"]
    require(c["definition"] == _definition(c["name"]), f"OBSTACLE_CANDIDATE_CHANGED: {c['name']}")
    for group, sha in protocol["materials"].items():
        require(json.loads((develop.materials.OUT / f"{group}.json").read_text())["sha256"] == sha,
                f"OBSTACLE_MATERIAL_CHANGED: {group}")
    require(protocol["comparisons"] == 1, "OBSTACLE_K")
    require(protocol["interval"]["draws"] == ta.DRAWS and protocol["interval"]["seed"] == ta.SEED, "OBSTACLE_INTERVAL")


def _entry(protocol, day, source):
    window, (c,) = protocol["window"], protocol["candidates"]
    return {
        "id": f"confirm-{FAMILY}-{window['from'][:4]}-{int(window['until'][:4]) - 1}-{c['name']}",
        "recorded": day, "family": FAMILY, "surfaces": [SURFACE], "role": "confirmation",
        "question": (f"confirmation: obstacle foundation + {c['name']} vs the production obstacle foundation on "
                     f"{window['from']}..{window['until']} (development 2018-2026 was IMPROVES)"),
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": source, "approximate": False,
        "note": f"registered by stable_obstacle2007.confirm.run before any score was computed; "
                f"uses reservations {', '.join(window['reservations'])}",
    }


def _by_year(rows, base, cand):
    out = {}
    for year in sorted({k[:4] for k in base}):
        keys = [k for k in base if k.startswith(year)]
        part = develop.compare(rows, {k: base[k] for k in keys}, {k: cand[k] for k in keys})
        out[year] = {"races": part["races"], **{m: round(v["delta"], 5) for m, v in part["pooled"].items()}}
    return out


def run(protocol_path, output, *, workers=6, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    window = protocol["window"]
    state = vl.read(ledger)
    items, start, until = _window(state, window["reservations"])
    require((start, until) == (window["from"], window["until"]), "OBSTACLE_WINDOW_CHANGED")
    for item in items:
        require(len(vl.reservation_uses(state, item)) < item["max_uses"], f"OBSTACLE_WINDOW_ALREADY_USED: {item['id']}")
    require(vl.status(state, FAMILY, SURFACE, start, until)["clean"], "OBSTACLE_WINDOW_SEEN")
    anchors = [dt.date.fromisoformat(a) for a in protocol["anchors"]]
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    require(all(start <= a.isoformat() < until for a in anchors) and last <= until, "OBSTACLE_ANCHORS")
    rows_dir = ROOT / protocol["rows"]["path"]
    rows, receipt = develop._load(rows_dir)
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"], "OBSTACLE_ROWS_CHANGED")
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE_OUTPUT_EXISTS")
    entry = _entry(protocol, (today or dt.date.today()).isoformat(), _relative(output))
    vl.register(entry, ledger)
    (c,) = protocol["candidates"]
    store = ArtifactStore(output)
    made = {}
    for name in (BASE, c["name"]):
        made[name] = develop.predict_all(rows_dir, name, anchors, workers, task=develop.fit_predict)
        for key, (frame, _) in made[name].items():
            store.write_parquet(f"predictions/{name}/{key}.parquet", frame)
    base = {k: f for k, (f, _) in made[BASE].items()}
    cand = {k: f for k, (f, _) in made[c["name"]].items()}
    result = develop.compare(rows, base, cand)
    result["verdict"] = result.pop("verdict_development_only")
    result["by_year"] = _by_year(rows, base, cand)
    report = seal({
        "schema": "stable-obstacle2007-confirmation-report-v1", "protocol_sha": protocol["protocol_sha"],
        "anchors": [a.isoformat() for a in anchors], "candidate": c["name"], "result": result,
        "fits": {n: {k: i for k, (_, i) in m.items()} for n, m in made.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    vl.close(entry["id"], result["verdict"], {m: [v["delta"], *v["ci95"]] for m, v in result["pooled"].items()},
             "confirmed" if result["verdict"] == "IMPROVES" else "not confirmed", ledger)
    return report


def rehearse(candidate, output, *, start="2019-01-01", until="2021-01-01", workers=6, today=None):
    """Run the whole tool on a seen development window with a ledger copy (the real ledger is not touched).

    The copy drops the obstacle entries so the window looks clean; the candidate's predictions must equal
    the development run bit for bit."""
    output = Path(output).resolve()
    output.mkdir(parents=True)
    ledger = output / "ledger.json"
    state = vl.read(vl.LEDGER)
    state["entries"] = [e for e in state["entries"] if e["family"] != FAMILY]
    state["reservations"] = [r for r in state["reservations"] if r["family"] != FAMILY]
    vl.write(state, ledger)
    rid = reserve(start, until, "rehearsal on a seen window (ledger copy)", ledger=ledger, today=today)
    draft(candidate, [rid], output / "protocol.json", ledger=ledger)
    freeze(output / "protocol.json", today=today)
    report = run(output / "protocol.json", output / "run", workers=workers, ledger=ledger, today=today)
    develop_run = develop.HOME / "runs" / f"{candidate}-v1" / "predictions"
    same = {}
    for key in report["anchors"]:
        mine = pd.read_parquet(output / "run" / "predictions" / candidate / f"{key}.parquet")
        theirs = pd.read_parquet(develop_run / f"{key}.parquet")
        same[key] = bool(mine.equals(theirs))
    require(all(same.values()), f"OBSTACLE_REHEARSAL_DIFFERS: {same}")
    return {"verdict": report["result"]["verdict"], "same_as_development": same,
            "ledger_entries": len(vl.read(ledger)["entries"]) - len(state["entries"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reserve")
    r.add_argument("--from", dest="start", required=True)
    r.add_argument("--until", required=True)
    r.add_argument("--reason", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--candidate", required=True)
    d.add_argument("--reservations", nargs="+", required=True)
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    u = sub.add_parser("run")
    u.add_argument("--protocol", required=True)
    u.add_argument("--output", required=True)
    u.add_argument("--workers", type=int, default=6)
    h = sub.add_parser("rehearse")
    h.add_argument("--candidate", required=True)
    h.add_argument("--output", required=True)
    h.add_argument("--workers", type=int, default=6)
    a = parser.parse_args(argv)
    if a.command == "reserve":
        print(reserve(a.start, a.until, a.reason))
    elif a.command == "draft":
        out = draft(a.candidate, a.reservations, a.output)
        print(json.dumps({"anchors": out["anchors"], "window": out["window"]}))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    elif a.command == "rehearse":
        print(json.dumps(rehearse(a.candidate, a.output, workers=a.workers)))
    else:
        rep = run(a.protocol, a.output, workers=a.workers)
        res = rep["result"]
        print(json.dumps({"candidate": rep["candidate"], "verdict": res["verdict"], "races": res["races"],
                          **{m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]]
                             for m, v in res["pooled"].items()},
                          "by_year": res["by_year"],
                          "better_halves": sum(v["winner_nll"] < 0 for v in res["by_half"].values())},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
