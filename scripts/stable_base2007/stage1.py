"""二段の判定の第 1 段:固定した候補の束を、取り置いた評価窓で 1 回だけ採点する。

- protocol(JSON)は freeze で固定する(利用者の承認の後だけ)。固定の前は run を拒否する。
- run は採点の前に台帳へ decision を登録し、採点の後に閉じる。窓の取り置きは 1 回で使い切る。
- rehearse は既読の 2019〜2021 年を窓の代わりに使い、台帳の写しに書く(道具の通しの確認だけ。採否に使わない)。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import turf_analogue as ta

from . import candidates, develop
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-stage1-protocol-v1"
CODE = (
    "scripts/stable_base2007/stage1.py", "scripts/stable_base2007/develop.py", "scripts/stable_base2007/candidates.py",
    "scripts/stable_base2007/materials.py", "scripts/stable_base2007/reproduce.py", "scripts/stable_base2007/build.py",
    "scripts/stable_rollover221/turf_analogue.py", "scripts/validation_ledger.py",
    "scripts/jrdb_archive200/stable_production_training.py",
    "scripts/jrdb_archive200/stable_goal_dirt_new_peer_composition.py",
)
REHEARSAL_ANCHORS = tuple(dt.date(y, m, 1) for y in (2019, 2020, 2021) for m in (1, 7))
METRICS = ta.METRICS


def _materials(names):
    pins = {}
    for name in names:
        c = candidates.CANDIDATES[name]
        if any(col.startswith("jrdb197_s_") for col in c.columns):
            pins["S"] = candidates.JRDB197["S"][1]
        if any(col.startswith("jrdb197_k_") for col in c.columns):
            pins["K"] = candidates.JRDB197["K"][1]
        if set(c.columns) & set(candidates.UKC_AGE):
            pins["ukc_age"] = file_sha(candidates.MATERIALS / "ukc_age.parquet")
    return pins


def _relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def draft(rows_dir, reservation_id, names, output, *, draws=20000, seed=20261217):
    """Write the unfrozen protocol for one bundle (no score is computed)."""
    ledger = vl.read()
    (item,) = (r for r in ledger["reservations"] if r["id"] == reservation_id)
    start, until = dt.date.fromisoformat(item["from"]), dt.date.fromisoformat(item["until"])
    anchors = [dt.date(y, m, 1) for y in range(start.year, until.year) for m in (1, 7)]
    anchors = [a for a in anchors if start <= a < until]
    receipt = json.loads((Path(rows_dir) / "receipt.json").read_text())
    k = len(names)
    require(1 <= k <= 4 and len(set(names)) == k and all(n in candidates.CANDIDATES for n in names), "STAGE1_BUNDLE")
    protocol = {
        "schema": SCHEMA,
        "frozen": False, "frozen_on": None,
        "window": {"reservation": item["id"], "from": item["from"], "until": item["until"]},
        "anchors": [a.isoformat() for a in anchors],
        "history_from": develop.HISTORY_FROM,
        "base": "small-leaves-v1 through stable_production_training._split/_fit_flat; v2 release numeric + 2 clock columns",
        "rows": {"path": _relative(rows_dir), "receipt_sha": receipt["receipt_sha"]},
        "candidates": [
            {"name": n, "columns": list(candidates.CANDIDATES[n].columns), "drops": list(candidates.CANDIDATES[n].drops),
             "note": candidates.CANDIDATES[n].note} for n in names
        ],
        "materials": _materials(names),
        "comparisons": k,
        "interval": {
            "method": "paired difference, days resampled with replacement within each half-year",
            "two_sided_level": 1 - 0.05 / k, "draws": draws, "seed": seed,
        },
        "metrics": list(METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "if_several_improve": "stage 2 takes the one with the lowest winner_nll point; the others are recorded only",
        "supporting_only": ["turf", "dirt", "by_year (points only)"],
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "STAGE1_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    """Freeze a draft (after the user approves it). Seals protocol_sha; never run after scoring."""
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE1_NOT_A_DRAFT")
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE}, materials=_materials(
                        [c["name"] for c in protocol["candidates"]]))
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
    names = [c["name"] for c in protocol["candidates"]]
    require(_materials(names) == protocol["materials"], "STAGE1_MATERIALS_CHANGED")
    for c in protocol["candidates"]:
        live = candidates.CANDIDATES[c["name"]]
        require(list(live.columns) == c["columns"] and list(live.drops) == c["drops"], f"STAGE1_CANDIDATE_CHANGED: {c['name']}")
    require(protocol["comparisons"] == len(names), "STAGE1_K")


def _draws(strata, n, seed):
    columns, rng = [], np.random.default_rng(seed)
    for value in sorted(set(strata)):
        index = np.flatnonzero(strata == value)
        columns.append(index[rng.integers(len(index), size=(n, len(index)))])
    return np.concatenate(columns, axis=1)


def difference(losses, a, b, strata, interval):
    """Pooled b - a (negative = b better) with the Bonferroni-adjusted two-sided interval."""
    ua, ub = losses.units(a), losses.units(b)
    n = len(losses.days)
    pick = _draws(strata, interval["draws"], interval["seed"])
    tail = (1 - interval["two_sided_level"]) / 2
    out = {}
    for m in METRICS:
        (la, day), (lb, _) = ua[m], ub[m]
        delta = np.bincount(day, weights=lb - la, minlength=n)
        count = np.bincount(day, minlength=n).astype(float)
        base = np.bincount(day, weights=la, minlength=n)
        sample = delta[pick].sum(axis=1) / count[pick].sum(axis=1)
        lo, hi = np.quantile(sample, (tail, 1 - tail)).tolist()
        out[m] = {"baseline": float(base.sum() / count.sum()), "delta": float(delta.sum() / count.sum()),
                  "interval": [lo, hi], "units": int(count.sum()), "days": int(n)}
    return out


def verdict(result):
    if all(result[m]["interval"][1] < 0 for m in METRICS):
        return "IMPROVES"
    if any(result[m]["interval"][0] > 0 for m in METRICS):
        return "HARM"
    return "INCONCLUSIVE"


def _table(rows, base, cand):
    keys = develop.flat.KEYS
    frames = []
    for anchor, b in base.items():
        c = cand[anchor]
        require(b[keys].equals(c[keys]), "STAGE1_KEYS_DIFFER")
        frames.append(b.assign(half=anchor, **{f"c_{h}": c[h].to_numpy() for h in develop.flat.HEADS}))
    table = pd.concat(frames, ignore_index=True)
    labels = rows[[*keys, *develop.LABELS, "track_code"]]
    table = develop.flat._order(table.merge(labels, on=keys, how="left", validate="one_to_one"))
    require(table[list(develop.LABELS)].notna().all().all(), "STAGE1_LABELS_MISSING")
    return table


def score(rows, base, cand, interval):
    table = _table(rows, base, cand)
    heads = develop.flat.HEADS
    a, b = table[heads].to_numpy(float), table[[f"c_{h}" for h in heads]].to_numpy(float)

    def part(mask):
        sub = table.loc[mask].reset_index(drop=True)
        losses = ta.Losses(sub)
        strata = sub.groupby("race_date", sort=True).half.first().reindex(losses.days).to_numpy()
        return difference(losses, a[mask], b[mask], strata, interval)

    everything = np.ones(len(table), bool)
    out = {"pooled": part(everything)}
    out["verdict"] = verdict(out["pooled"])
    for code, name in develop.SURFACES.items():
        out[name] = part(table.track_code.eq(code).to_numpy())
    out["by_year"] = {
        year: {m: v["delta"] for m, v in part(table.race_date.str[:4].eq(year).to_numpy()).items()}
        for year in sorted(table.race_date.str[:4].unique())
    }
    return out


def _entries(protocol, day):
    window = protocol["window"]
    return [{
        "id": f"stage1-{window['reservation']}-{c['name']}", "recorded": day, "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "decision",
        "question": f"stage 1: base + {c['name']} on {window['from']}..{window['until']} (bundle of {protocol['comparisons']})",
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": protocol["comparisons"],
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": None, "approximate": False, "note": "registered by stage1.run before any score was computed",
    } for c in protocol["candidates"]]


def _execute(protocol, rows_dir, output, anchors, ledger, workers, today):
    output = Path(output).resolve()
    require(not output.exists(), "STAGE1_OUTPUT_EXISTS")
    rows, receipt = develop._load(rows_dir)
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"], "STAGE1_ROWS_CHANGED")
    day = (today or dt.date.today()).isoformat()
    entries = _entries(protocol, day)
    for entry in entries:
        entry["source"] = _relative(output)
        vl.register(entry, ledger)
    task = develop.fit_predict
    base = {k: f for k, (f, _i) in develop._predict_all(rows_dir, None, anchors, workers, task).items()}
    store = ArtifactStore(output)
    for key, frame in base.items():
        store.write_parquet(f"predictions/base/{key}.parquet", frame)
    results = {}
    for c in protocol["candidates"]:
        cand = {k: f for k, (f, _i) in develop._predict_all(rows_dir, c["name"], anchors, workers, task).items()}
        for key, frame in cand.items():
            store.write_parquet(f"predictions/{c['name']}/{key}.parquet", frame)
        results[c["name"]] = score(rows, base, cand, protocol["interval"])
    passed = [n for n, r in results.items() if r["verdict"] == "IMPROVES"]
    chosen = min(passed, key=lambda n: results[n]["pooled"]["winner_nll"]["delta"]) if passed else None
    report = seal({
        "schema": "stable-base2007-stage1-report-v1", "protocol_sha": protocol["protocol_sha"],
        "anchors": [a.isoformat() for a in anchors], "results": results, "stage2_candidate": chosen,
    }, "report_sha")
    store.write_json("report.json", report)
    for entry, c in zip(entries, protocol["candidates"], strict=True):
        r = results[c["name"]]
        vl.close(entry["id"], r["verdict"], {m: [v["delta"], *v["interval"]] for m, v in r["pooled"].items()},
                 f"stage 2 candidate: {chosen}" if c["name"] == chosen else "not taken to stage 2", ledger)
    return report


def run(protocol_path, output, *, workers=4, ledger=vl.LEDGER, today=None):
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


def rehearse(protocol_path, output, *, workers=4, today=None):
    """Run the whole flow on seen 2019-2021 anchors with a copy of the ledger (tool check only)."""
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol, frozen=False)
    rehearsal = seal({**{k: v for k, v in protocol.items() if k != "protocol_sha"}, "frozen": "rehearsal",
                      "window": {"reservation": "rehearsal-2019-2021", "from": "2019-01-01", "until": "2022-01-01"},
                      "anchors": [a.isoformat() for a in REHEARSAL_ANCHORS]}, "protocol_sha")
    output = Path(output).resolve()
    copy = output.with_name(output.name + "-ledger.json")
    require(not copy.exists(), "STAGE1_REHEARSAL_LEDGER_EXISTS")
    shutil.copyfile(vl.LEDGER, copy)
    return _execute(rehearsal, ROOT / protocol["rows"]["path"], output, REHEARSAL_ANCHORS, copy, workers, today)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--rows", required=True)
    d.add_argument("--reservation", required=True)
    d.add_argument("--candidates", nargs="+", required=True)
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    for name in ("run", "rehearse"):
        r = sub.add_parser(name)
        r.add_argument("--protocol", required=True)
        r.add_argument("--output", required=True)
        r.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "draft":
        out = draft(args.rows, args.reservation, args.candidates, args.output)
        print(json.dumps({"anchors": out["anchors"], "comparisons": out["comparisons"]}))
    elif args.command == "freeze":
        print(freeze(args.protocol))
    else:
        report = (run if args.command == "run" else rehearse)(args.protocol, args.output, workers=args.workers)
        print(json.dumps({"stage2_candidate": report["stage2_candidate"], "verdicts": {
            n: r["verdict"] for n, r in report["results"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
