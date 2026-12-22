"""取り置き stable-flat-2007-2010 で、作り方の候補 1 つを 1 回だけ確かめる(confirmation・2026-12-19)。

- 行は 1999 年からの表(`artifacts/stable-base1999/develop/rows-v1`)、S+K は 1999 年からの材料
  (`artifacts/stable-base1999/materials`)。列は S+K 入りの土台と同じ。
- 両方の側とも学習の始まりは同じ(手順に書く)。違うのは作り方(`develop_recipe.VARIANTS` の名前 1 つ)だけ。
- 起点は 2007-01〜2010-07 の 8 つ。学習・校正・予測は本番の関数(`develop_recipe.fit_predict`)。
- 採点・区間・判定は第 1 段と同じ(`stable_base2007.stage1.score`・3 目標の上端がすべて 0 未満で IMPROVES)。
- 手順は draft → (利用者の承認)→ freeze → run。run は採点の前に台帳へ confirmation を登録し、採点の後に閉じる。
  rehearse は起点 1 つで両方の側の学習と予測が通ることだけを確かめる(ラベルを読まず、点数を出さない)。

    live/.venv/bin/python -m scripts.stable_base1999.confirm draft --candidate trees240 \\
        --output docs/validation-ledger/confirm-base1999-2007-2010.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import develop, develop_recipe, stage1

from . import develop_history as dh

ROOT = vl.ROOT
SCHEMA = "stable-base1999-confirmation-protocol-v1"
RESERVATION = "stable-flat-2007-2010"
BASE_VARIANT = "control"
CODE = (*stage1.CODE, "scripts/stable_base2007/develop_recipe.py", "scripts/stable_base1999/develop_history.py",
        "scripts/stable_base1999/confirm.py")


def require(condition, code):
    develop.require(condition, code)


def _relative(path):
    return stage1._relative(path)


def draft(candidate, output, *, history_from="1999-01-01", reservation=RESERVATION, draws=20000, seed=20261219,
          ledger=vl.LEDGER, note=""):
    """Write the unfrozen protocol (no score is computed)."""
    require(candidate in develop_recipe.VARIANTS and candidate != BASE_VARIANT, f"CONFIRM_UNKNOWN_VARIANT: {candidate}")
    require("history_from" not in develop_recipe.VARIANTS[candidate], "CONFIRM_VARIANT_SETS_HISTORY")
    state = vl.read(ledger)
    (item,) = (r for r in state["reservations"] if r["id"] == reservation)
    start, until = dt.date.fromisoformat(item["from"]), dt.date.fromisoformat(item["until"])
    anchors = [dt.date(y, m, 1) for y in range(start.year, until.year) for m in (1, 7)]
    anchors = [a for a in anchors if start <= a < until]
    require(dt.date.fromisoformat(history_from) < anchors[0] - dt.timedelta(days=730), "CONFIRM_HISTORY_TOO_SHORT")
    _, receipt = develop._load(dh.TABLES["1999"])
    _, materials_sha = dh._materials()
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "window": {"reservation": item["id"], "from": item["from"], "until": item["until"]},
        "anchors": [a.isoformat() for a in anchors],
        "columns": develop_recipe.BASE,
        "history_from": history_from,
        "base": {"variant": BASE_VARIANT, "definition": develop_recipe.VARIANTS[BASE_VARIANT]},
        "candidate": {"variant": candidate, "definition": _plain(develop_recipe.VARIANTS[candidate])},
        "rows": {"path": _relative(dh.TABLES["1999"]), "receipt_sha": receipt["receipt_sha"]},
        "materials": {"path": _relative(dh.MATERIALS), "receipt_sha": materials_sha},
        "comparisons": 1,
        "interval": {"method": "paired difference, days resampled with replacement within each half-year",
                     "two_sided_level": 0.95, "draws": draws, "seed": seed},
        "metrics": list(stage1.METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "note": note,
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "CONFIRM_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def _plain(definition):
    return json.loads(json.dumps(definition))


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "CONFIRM_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["role"] == "confirmation", "CONFIRM_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "CONFIRM_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "CONFIRM_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"CONFIRM_CODE_CHANGED: {changed}")
    require(protocol["base"]["definition"] == develop_recipe.VARIANTS[BASE_VARIANT], "CONFIRM_BASE_CHANGED")
    c = protocol["candidate"]
    require(c["definition"] == _plain(develop_recipe.VARIANTS[c["variant"]]), "CONFIRM_CANDIDATE_CHANGED")
    require(protocol["comparisons"] == 1, "CONFIRM_K")
    _, receipt = develop._load(ROOT / protocol["rows"]["path"])
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"], "CONFIRM_ROWS_CHANGED")
    require(dh._materials()[1] == protocol["materials"]["receipt_sha"], "CONFIRM_MATERIALS_CHANGED")


def _predict(variant, history_from, anchors, workers):
    with ProcessPoolExecutor(workers, initializer=dh._init, initargs=("1999", history_from, variant)) as pool:
        return {key: (frame, info) for key, frame, info in pool.map(develop_recipe.fit_predict, anchors)}


def _entry(protocol, day, source):
    window, c = protocol["window"], protocol["candidate"]
    return {
        "id": f"confirm-{window['reservation']}-{c['variant']}", "recorded": day, "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": (f"confirmation: base + {protocol['columns']} built as {c['variant']} vs the current recipe, "
                     f"both trained from {protocol['history_from']} on the 1999 table, on "
                     f"{window['from']}..{window['until']}"),
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": source, "approximate": False,
        "note": "registered by stable_base1999.confirm.run before any score was computed",
    }


def _anchors(protocol):
    window = protocol["window"]
    anchors = [dt.date.fromisoformat(a) for a in protocol["anchors"]]
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    require(all(window["from"] <= a.isoformat() < window["until"] for a in anchors) and last <= window["until"],
            "CONFIRM_ANCHORS")
    return anchors


def rehearse(protocol_path, *, workers=1):
    """Fit and predict both arms at the first anchor only. Reads no label and computes no score."""
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol, frozen=protocol["frozen"])
    first = _anchors(protocol)[:1]
    keys = develop.flat.KEYS
    out = {}
    for name in (BASE_VARIANT, protocol["candidate"]["variant"]):
        ((key, (frame, info)),) = _predict(name, protocol["history_from"], first, workers).items()
        out[name] = (frame, info)
    (b, bi), (c, ci) = out.values()
    require(b[keys].equals(c[keys]) and len(b) > 0, "CONFIRM_REHEARSAL_KEYS")
    require(not b[list(develop.flat.HEADS)].isna().any().any() and not c[list(develop.flat.HEADS)].isna().any().any(),
            "CONFIRM_REHEARSAL_MISSING")
    return {"anchor": first[0].isoformat(), "rows": len(b), "races": int(b.race_id.nunique()),
            "base_fit": bi, "candidate_fit": ci,
            "same_predictions": bool(b[list(develop.flat.HEADS)].equals(c[list(develop.flat.HEADS)]))}


def run(protocol_path, output, *, workers=6, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    window = protocol["window"]
    state = vl.read(ledger)
    (item,) = (r for r in state["reservations"] if r["id"] == window["reservation"])
    require(len(vl.reservation_uses(state, item)) < item["max_uses"], "CONFIRM_WINDOW_ALREADY_USED")
    for surface in ("turf", "dirt"):
        require(vl.status(state, "stable-flat", surface, window["from"], window["until"])["clean"], "CONFIRM_WINDOW_SEEN")
    anchors = _anchors(protocol)
    rows, _ = develop._load(ROOT / protocol["rows"]["path"])
    output = Path(output).resolve()
    require(not output.exists(), "CONFIRM_OUTPUT_EXISTS")
    entry = _entry(protocol, (today or dt.date.today()).isoformat(), _relative(output))
    vl.register(entry, ledger)
    store = ArtifactStore(output)
    made = {}
    for name in (BASE_VARIANT, protocol["candidate"]["variant"]):
        made[name] = _predict(name, protocol["history_from"], anchors, workers)
        for key, (frame, _) in made[name].items():
            store.write_parquet(f"predictions/{name}/{key}.parquet", frame)
    base = {k: f for k, (f, _) in made[BASE_VARIANT].items()}
    cand = {k: f for k, (f, _) in made[protocol["candidate"]["variant"]].items()}
    result = stage1.score(rows, base, cand, protocol["interval"])
    report = seal({
        "schema": "stable-base1999-confirmation-report-v1", "protocol_sha": protocol["protocol_sha"],
        "anchors": [a.isoformat() for a in anchors], "candidate": protocol["candidate"]["variant"], "result": result,
        "fits": {n: {k: i for k, (_, i) in m.items()} for n, m in made.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    vl.close(entry["id"], result["verdict"], {m: [v["delta"], *v["interval"]] for m, v in result["pooled"].items()},
             "confirmed" if result["verdict"] == "IMPROVES" else "not confirmed", ledger)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--candidate", required=True)
    d.add_argument("--history-from", default="1999-01-01")
    d.add_argument("--note", default="")
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    h = sub.add_parser("rehearse")
    h.add_argument("--protocol", required=True)
    h.add_argument("--workers", type=int, default=1)
    u = sub.add_parser("run")
    u.add_argument("--protocol", required=True)
    u.add_argument("--output", required=True)
    u.add_argument("--workers", type=int, default=6)
    a = parser.parse_args(argv)
    if a.command == "draft":
        out = draft(a.candidate, a.output, history_from=a.history_from, note=a.note)
        print(json.dumps({"anchors": out["anchors"], "candidate": out["candidate"]["variant"]}))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    elif a.command == "rehearse":
        print(json.dumps(rehearse(a.protocol, workers=a.workers), ensure_ascii=False, default=str))
    else:
        rep = run(a.protocol, a.output, workers=a.workers)
        res = rep["result"]
        print(json.dumps({"candidate": rep["candidate"], "verdict": res["verdict"],
                          **{m: [round(v["delta"], 5), [round(x, 5) for x in v["interval"]]]
                             for m, v in res["pooled"].items()},
                          "turf": round(res["turf"]["winner_nll"]["delta"], 5),
                          "dirt": round(res["dirt"]["winner_nll"]["delta"], 5),
                          "by_year": res["by_year"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
