"""二段の判定の第 1 段(作り方の候補):固定した候補の束を、取り置いた評価窓で 1 回だけ採点する(2026-12-18)。

列は S+K 入り(jrdb_sk)で固定し、相手は今の作り方(develop_recipe の control=S+K の土台と差が厳密に 0)。
候補は develop_recipe の作り方 1 つ、または「1 着は作り方 A から・2 着以内と 3 着以内は作り方 B から」の組み合わせ。
採点・区間・判定は stage1 と同じ(半期の中で日を引き直す・Bonferroni・3 つの目標の上端がすべて 0 未満で IMPROVES)。

- draft:固定前の protocol を書く(採点はしない)。freeze:利用者の承認の後だけ固定する。
- run:採点の前に台帳へ decision を登録し、採点の後に閉じる。窓の取り置きは 1 回で使い切る。
- rehearse:既読の 2019〜2021 年を窓の代わりに使い、台帳の写しに書く(道具の通しの確認だけ。採否に使わない)。

    live/.venv/bin/python -m scripts.stable_base2007.stage1_recipe draft --reservation stable-flat-2016-2018 \\
        --candidate split=winner_first_trees240_bag5+bag5_trees240 --candidate bag5_trees240 \\
        --output docs/validation-ledger/protocols/stage1-recipe-2016-2018.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal

from . import develop, develop_recipe, stage1
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-stage1-recipe-protocol-v1"
BASE_VARIANT = "control"
CODE = (
    "scripts/stable_base2007/stage1_recipe.py", "scripts/stable_base2007/stage1.py",
    "scripts/stable_base2007/develop_recipe.py", "scripts/stable_base2007/develop.py",
    "scripts/stable_base2007/candidates.py", "scripts/stable_base2007/build.py",
    "scripts/stable_rollover221/turf_analogue.py", "scripts/validation_ledger.py",
    "scripts/jrdb_archive200/stable_production_training.py",
)
MAX_CROSSED = 1e-4  # 1 着が 2 着以内を上回る馬の割合の上限(組み合わせの形)


def _variant(name):
    require(name in develop_recipe.VARIANTS, f"STAGE1_RECIPE_UNKNOWN_VARIANT: {name}")
    return {k: (list(x) if isinstance(x, tuple) else x) for k, x in develop_recipe.VARIANTS[name].items()}


def parse(text):
    """'bag5_trees240' (one recipe for all three heads) or 'split=WIN+PLACE' (win head from WIN, the rest from PLACE)."""
    if text.startswith("split="):
        win, _, place = text[len("split="):].partition("+")
        require(win and place and win != place, f"STAGE1_RECIPE_BAD_SPLIT: {text}")
        return {"name": f"split-{win}-{place}", "win": win, "place": place}
    return {"name": text, "win": text, "place": text}


def _candidate(text):
    c = parse(text)
    return {**c, "variants": {v: _variant(v) for v in sorted({c["win"], c["place"]})}}


def draft(reservation_id, texts, output, *, rows_dir=develop_recipe.ROWS, draws=20000, seed=20261218):
    """Write the unfrozen protocol for one bundle (no score is computed)."""
    ledger = vl.read()
    (item,) = (r for r in ledger["reservations"] if r["id"] == reservation_id)
    start, until = dt.date.fromisoformat(item["from"]), dt.date.fromisoformat(item["until"])
    anchors = [dt.date(y, m, 1) for y in range(start.year, until.year) for m in (1, 7)]
    anchors = [a for a in anchors if start <= a < until]
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    cands = [_candidate(t) for t in texts]
    k = len(cands)
    require(1 <= k <= 4 and len({c["name"] for c in cands}) == k, "STAGE1_BUNDLE")
    require(all(c["win"] != BASE_VARIANT or c["place"] != BASE_VARIANT for c in cands), "STAGE1_RECIPE_BASE_AS_CANDIDATE")
    protocol = {
        "schema": SCHEMA,
        "frozen": False, "frozen_on": None,
        "window": {"reservation": item["id"], "from": item["from"], "until": item["until"]},
        "anchors": [a.isoformat() for a in anchors],
        "columns": develop_recipe.BASE,
        "base": {"variant": BASE_VARIANT, "definition": _variant(BASE_VARIANT),
                 "note": "S+K columns with the current recipe (82 trees, 15 leaves, lr 0.06, min leaf 180, "
                         "weights 1:1:1, history from 2008, one seed)"},
        "rows": {"path": stage1._relative(rows_dir), "receipt_sha": receipt["receipt_sha"]},
        "candidates": cands,
        "max_win_above_top2_share": MAX_CROSSED,
        "comparisons": k,
        "interval": {
            "method": "paired difference, days resampled with replacement within each half-year",
            "two_sided_level": 1 - 0.05 / k, "draws": draws, "seed": seed,
        },
        "metrics": list(stage1.METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE; "
                   "a split candidate whose win head exceeds its top2 head on more than the share above is HARM",
        "if_several_improve": "stage 2 takes the one with the lowest winner_nll point; the others are recorded only",
        "supporting_only": ["turf", "dirt", "by_year (points only)"],
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "STAGE1_PROTOCOL_EXISTS")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    """Freeze a draft (after the user approves it). Seals protocol_sha; never run after scoring."""
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE1_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA, "STAGE1_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "STAGE1_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "STAGE1_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"STAGE1_CODE_CHANGED: {changed}")
    require(protocol["base"]["definition"] == _variant(BASE_VARIANT), "STAGE1_RECIPE_BASE_CHANGED")
    for c in protocol["candidates"]:
        for name, definition in c["variants"].items():
            require(_variant(name) == definition, f"STAGE1_CANDIDATE_CHANGED: {c['name']} ({name})")
    require(protocol["comparisons"] == len(protocol["candidates"]), "STAGE1_K")


def _predict(rows_dir, variant, anchors, workers):
    with ProcessPoolExecutor(workers, initializer=develop_recipe._init, initargs=(rows_dir, variant)) as pool:
        return {key: (frame, info) for key, frame, info in pool.map(develop_recipe.fit_predict, anchors)}


def _combine(win, place):
    keys = develop.flat.KEYS
    out, crossed, total = {}, 0, 0
    for a, (p, _) in place.items():
        w = win[a][0]
        require(w[keys].equals(p[keys]), "STAGE1_RECIPE_SPLIT_KEYS")
        frame = p.assign(win_probability=w.win_probability.to_numpy())
        crossed += int((frame.win_probability > frame.top2_probability + 1e-12).sum())
        total += len(frame)
        out[a] = frame
    return out, crossed, total


def _entries(protocol, day):
    window = protocol["window"]
    return [{
        "id": f"stage1-{window['reservation']}-recipe-{c['name']}", "recorded": day, "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "decision",
        "question": (f"stage 1: base + {protocol['columns']} built as {c['name']} vs the current recipe on "
                     f"{window['from']}..{window['until']} (bundle of {protocol['comparisons']})"),
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": protocol["comparisons"],
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": None, "approximate": False, "note": "registered by stage1_recipe.run before any score was computed",
    } for c in protocol["candidates"]]


def _execute(protocol, rows_dir, output, anchors, ledger, workers, today):
    output = Path(output).resolve()
    require(not output.exists(), "STAGE1_OUTPUT_EXISTS")
    rows, receipt = develop._load(rows_dir)
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"], "STAGE1_ROWS_CHANGED")
    day = (today or dt.date.today()).isoformat()
    entries = _entries(protocol, day)
    for entry in entries:
        entry["source"] = stage1._relative(output)
        vl.register(entry, ledger)
    store = ArtifactStore(output)
    made = {}
    for name in [BASE_VARIANT, *sorted({v for c in protocol["candidates"] for v in c["variants"]})]:
        made[name] = _predict(rows_dir, name, anchors, workers)
        for key, (frame, _) in made[name].items():
            store.write_parquet(f"predictions/{name}/{key}.parquet", frame)
    base = {k: f for k, (f, _) in made[BASE_VARIANT].items()}
    results = {}
    for c in protocol["candidates"]:
        cand, crossed, total = _combine(made[c["win"]], made[c["place"]])
        r = stage1.score(rows, base, cand, protocol["interval"])
        r["win_above_top2_rows"], r["rows"] = crossed, total
        if crossed > total * protocol["max_win_above_top2_share"]:
            r["verdict"] = "HARM"
        results[c["name"]] = r
    passed = [n for n, r in results.items() if r["verdict"] == "IMPROVES"]
    chosen = min(passed, key=lambda n: results[n]["pooled"]["winner_nll"]["delta"]) if passed else None
    report = seal({
        "schema": "stable-base2007-stage1-recipe-report-v1", "protocol_sha": protocol["protocol_sha"],
        "anchors": [a.isoformat() for a in anchors], "results": results, "stage2_candidate": chosen,
        "fits": {n: {k: i for k, (_, i) in m.items()} for n, m in made.items()},
    }, "report_sha")
    store.write_json("report.json", report)
    for entry, c in zip(entries, protocol["candidates"], strict=True):
        r = results[c["name"]]
        vl.close(entry["id"], r["verdict"], {m: [v["delta"], *v["interval"]] for m, v in r["pooled"].items()},
                 f"stage 2 candidate: {chosen}" if c["name"] == chosen else "not taken to stage 2", ledger)
    return report


def run(protocol_path, output, *, workers=6, ledger=vl.LEDGER, today=None):
    """Score the frozen bundle on its window once."""
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    window = protocol["window"]
    state = vl.read(ledger)
    (item,) = (r for r in state["reservations"] if r["id"] == window["reservation"])
    require(len(vl.reservation_uses(state, item)) < item["max_uses"], "STAGE1_WINDOW_ALREADY_USED")
    for surface in ("turf", "dirt"):
        require(vl.status(state, "stable-flat", surface, window["from"], window["until"])["clean"], "STAGE1_WINDOW_SEEN")
    anchors = [dt.date.fromisoformat(a) for a in protocol["anchors"]]
    require(all(window["from"] <= a.isoformat() < window["until"] for a in anchors), "STAGE1_ANCHORS")
    last = max(stp.period(a, stp.policy())["next_anchor"] for a in anchors)
    require(last <= window["until"], "STAGE1_SCORES_PAST_WINDOW")
    return _execute(protocol, ROOT / protocol["rows"]["path"], output, anchors, ledger, workers, today)


def rehearse(protocol_path, output, *, workers=6, today=None):
    """Run the whole flow on seen 2019-2021 anchors with a copy of the ledger (tool check only)."""
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol, frozen=False)
    rehearsal = seal({**{k: v for k, v in protocol.items() if k != "protocol_sha"}, "frozen": "rehearsal",
                      "window": {"reservation": "rehearsal-2019-2021", "from": "2019-01-01", "until": "2022-01-01"},
                      "anchors": [a.isoformat() for a in stage1.REHEARSAL_ANCHORS]}, "protocol_sha")
    output = Path(output).resolve()
    copy = output.with_name(output.name + "-ledger.json")
    require(not copy.exists(), "STAGE1_REHEARSAL_LEDGER_EXISTS")
    shutil.copyfile(vl.LEDGER, copy)
    return _execute(rehearsal, ROOT / protocol["rows"]["path"], output, stage1.REHEARSAL_ANCHORS, copy, workers,
                    today)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--reservation", required=True)
    d.add_argument("--candidate", action="append", required=True)
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    for name in ("run", "rehearse"):
        r = sub.add_parser(name)
        r.add_argument("--protocol", required=True)
        r.add_argument("--output", required=True)
        r.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "draft":
        out = draft(args.reservation, args.candidate, args.output)
        print(json.dumps({"anchors": out["anchors"], "comparisons": out["comparisons"],
                          "candidates": [c["name"] for c in out["candidates"]]}))
    elif args.command == "freeze":
        print(freeze(args.protocol))
    else:
        report = (run if args.command == "run" else rehearse)(args.protocol, args.output, workers=args.workers)
        print(json.dumps({"stage2_candidate": report["stage2_candidate"], "results": {
            n: {"verdict": r["verdict"], **{m: [round(v["delta"], 5), [round(x, 5) for x in v["interval"]]]
                                            for m, v in r["pooled"].items()},
                "turf": round(r["turf"]["winner_nll"]["delta"], 5), "dirt": round(r["dirt"]["winner_nll"]["delta"], 5),
                "win_above_top2_rows": r["win_above_top2_rows"]}
            for n, r in report["results"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
