"""土台の後ろに置く「着順で学ぶ補正の段」を、形を 1 つに固定して 2012〜18 年で 1 回だけ確かめる(2026-12-20)。

候補(開発 2019〜26 年で 1 つに決めた形。ここでは選び直さない):
- 相手は S+K 入りの土台の予測(起点より前だけで学習した値。第 1 段・確認の帳票に 2011〜18 年分がある)。
- 補正の段は market_gap.second_stage(teacher="outcome"・100 本):土台の予測の対数を出発点にしたレース内 softmax。
  入力は土台と同じ 156 列。半期ごとに、それより前の半期の「土台の予測と着順」だけで学ぶ(最初の 2 半期は学習だけ)。
- 足す重みは半期ごとに、それより前の採点済みの半期で一番良かった値(1 着:初め 0.5・0〜1.5/2 着以内と 3 着以内:初め 0.3・0〜1.2)。
- 2 着以内・3 着以内は確率のロジットに足す。足した後、1 着 ≤ 2 着以内 ≤ 3 着以内 になるよう下から持ち上げる。
- 同じレースのオッズはどこにも使わない。

採点・区間・判定は stage1 と同じ(半期の中で日を引き直す 95%・3 つの目標の上端がすべて 0 未満で IMPROVES)。
2012〜18 年は別の候補の判定に 1〜2 回使った期間(取り置きとしては使用済み)なので、合格しても札は SEEN になる。

    live/.venv/bin/python -m scripts.stable_base2007.second_stage_confirm rehearse --output artifacts/stable-base2007/second-stage/rehearsal-v1
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_confirm draft --output docs/validation-ledger/confirm-second-stage-2012-2018.json
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_confirm freeze --protocol docs/validation-ledger/confirm-second-stage-2012-2018.json
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_confirm run --protocol ... --output artifacts/stable-base2007/second-stage/confirm-2012-2018-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import candidates, develop, market_gap, stage1
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-second-stage-confirmation-protocol-v1"
ROWS = ROOT / "artifacts/stable-base2007/develop/rows-v1"
# S+K の土台の予測(どれも同じ行の表・同じ道具で、起点より前だけで学習した値)
SOURCES = (
    "artifacts/stable-base2007/stage1/confirm-recipe-2011-2012-v1/predictions/control",
    "artifacts/stable-base2007/stage1/window-a-v1/predictions/jrdb_sk",
    "artifacts/stable-base2007/stage1/window-b-recipe-v1/predictions/control",
)
DEVELOPMENT = ("artifacts/stable-base2007/develop/runs/jrdb_sk-v1/predictions",)
CANDIDATE = {
    "name": "second-stage-outcome-100", "teacher": "outcome", "rounds": 100, "inputs": "own",
    "params": {k: v for k, v in market_gap.PARAMS.items() if k not in ("objective", "num_threads")},
    "training_halves_before_first_score": 2,
    "weights": {"win": {"first": 0.5, "grid": [0.0, 1.5, 0.1]}, "place": {"first": 0.3, "grid": [0.0, 1.2, 0.1]}},
    "order": "after the shift, top2 = max(top2, win) and top3 = max(top3, top2)",
}
CODE = (
    "scripts/stable_base2007/second_stage_confirm.py", "scripts/stable_base2007/market_gap.py",
    "scripts/stable_base2007/stage1.py", "scripts/stable_base2007/develop.py", "scripts/stable_base2007/candidates.py",
    "scripts/stable_rollover221/turf_analogue.py", "scripts/validation_ledger.py",
)
KEYS, HEADS = develop.flat.KEYS, develop.flat.HEADS


def _files(sources):
    files = sorted(f for s in sources for f in glob.glob(str(ROOT / s / "*.parquet")))
    require(files and len({Path(f).name for f in files}) == len(files), "SECOND_STAGE_SOURCES")
    return files


def frame(files):
    """The foundation's predictions with the foundation's own inputs and the finish order; one row per horse."""
    pred = pd.concat([pd.read_parquet(f).assign(half=Path(f).stem[:7]) for f in files], ignore_index=True)
    rows, receipt = develop._load(ROWS)
    made = candidates.CANDIDATES["jrdb_sk"].make(rows)
    data = pred.merge(made, on=KEYS, how="left", validate="one_to_one")
    require(data[list(develop.LABELS)].notna().all().all(), "SECOND_STAGE_LABELS_MISSING")
    data = data.sort_values(["half", "race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    data["log_p"] = np.log(data.win_probability / data.groupby("race_id").win_probability.transform("sum"))
    return data, rows, receipt


def inputs():
    contract = json.loads((ROWS / "receipt.json").read_text())["contract"]
    return [*contract["numeric"], *candidates.CANDIDATES["jrdb_sk"].columns, *market_gap.SMALL_CATS]


def _grid(spec):
    low, high, step = spec["grid"]
    return np.round(np.arange(low, high + step / 2, step), 2)


def _bce(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def adjust(data, add, spec=None):
    """Apply the stage to the three heads with weights chosen on earlier scored halves only."""
    spec = spec or CANDIDATE["weights"]
    scored = add.notna()
    halves = sorted(data.half[scored].unique())
    logit = {h: np.log(data[h] / (1 - data[h])) for h in HEADS[1:]}
    label = dict(zip(HEADS, develop.LABELS, strict=True))

    def moved(head, weight, mask):
        if head == HEADS[0]:
            score = (data.log_p + weight * add)[mask]
            peak = score.groupby(data.race_id[mask]).transform("max")
            e = np.exp(score - peak)
            return e / e.groupby(data.race_id[mask]).transform("sum")
        return 1 / (1 + np.exp(-(logit[head] + weight * add)[mask]))

    def loss(head, weight, mask):
        if head == HEADS[0]:
            return market_gap.nll(data, data.log_p + weight * add, mask)[0]
        return _bce(moved(head, weight, mask), data.loc[mask, label[head]].astype(float))

    out = data.loc[scored, [*KEYS, "half"]].copy()
    weights = {}
    for head in HEADS:
        kind = spec["win"] if head == HEADS[0] else spec["place"]
        chosen, grid, parts = kind["first"], _grid(kind), []
        weights[head] = {}
        for half in halves:
            mask = scored & data.half.eq(half)
            weights[head][half] = chosen
            parts.append(moved(head, chosen, mask))
            seen = scored & data.half.le(half)
            chosen = float(min(grid, key=lambda w, head=head, seen=seen: loss(head, w, seen)))
        out[head] = pd.concat(parts).reindex(out.index)
    win, top2, top3 = (out[h].to_numpy() for h in HEADS)
    crossed = {"win_above_top2": int((win > top2 + 1e-12).sum()), "top2_above_top3": int((top2 > top3 + 1e-12).sum())}
    out[HEADS[1]] = np.maximum(top2, win)
    out[HEADS[2]] = np.maximum(out[HEADS[1]].to_numpy(), top3)
    return out, weights, crossed


def evaluate(files, interval):
    data, rows, receipt = frame(files)
    report, add = market_gap.second_stage(data, inputs(), CANDIDATE["teacher"], CANDIDATE["rounds"])
    cand, weights, crossed = adjust(data, add)
    base = data.loc[add.notna(), [*KEYS, "half", *HEADS]]
    by_half = lambda f: {h: g.drop(columns="half").reset_index(drop=True) for h, g in f.groupby("half", sort=True)}  # noqa: E731
    result = stage1.score(rows, by_half(base), by_half(cand), interval)
    return {"rows_receipt_sha": receipt["receipt_sha"], "trained_halves_only": sorted(data.half[add.isna()].unique()),
            "scored_halves": sorted(cand.half.unique()), "scored_rows": len(cand), "weights": weights,
            "raw_order_crossings": crossed, "stage_gain_share": report["top_gain"], "result": result}, cand


def _interval(draws=20000, seed=20261220):
    return {"method": "paired difference, days resampled with replacement within each half-year",
            "two_sided_level": 0.95, "draws": draws, "seed": seed}


def draft(output):
    files = _files(SOURCES)
    halves = [Path(f).stem[:7] for f in files]
    receipt = json.loads((ROWS / "receipt.json").read_text())
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "candidate": CANDIDATE, "columns": "jrdb_sk",
        "base": "the S+K foundation's own predictions (current recipe, history from 2008), each fitted before its anchor",
        "sources": {str(Path(f).relative_to(ROOT)): file_sha(f) for f in files},
        "trained_halves_only": halves[:CANDIDATE["training_halves_before_first_score"]],
        "scored_halves": halves[CANDIDATE["training_halves_before_first_score"]:],
        "window": {"from": "2012-01-01", "until": "2019-01-01"},
        "rows": {"path": stage1._relative(ROWS), "receipt_sha": receipt["receipt_sha"]},
        "comparisons": 1, "interval": _interval(), "metrics": list(stage1.METRICS),
        "verdict": "IMPROVES if all three upper bounds < 0; HARM if any lower bound > 0; otherwise INCONCLUSIVE",
        "if_improves": "the candidate goes on to the displayed-level check and a production design; otherwise it is not adopted",
        "prior_use_of_the_window": "2011-2018 was scored once or twice for other candidates (S+K columns, recipe variants); "
                                   "never for this candidate. A pass is labelled SEEN by the ledger.",
        "development": "chosen on 2019-2026 (seen): docs/plan/stable-accuracy-candidates-20261218.md section 11",
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    require(protocol["scored_halves"][0] == "2012-01" and protocol["scored_halves"][-1] == "2018-07"
            and len(protocol["scored_halves"]) == 14, "SECOND_STAGE_WINDOW")
    output = Path(output)
    require(not output.exists(), "STAGE1_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def check(protocol, *, frozen=True):
    require(protocol["schema"] == SCHEMA and protocol["role"] == "confirmation", "STAGE1_SCHEMA")
    if frozen:
        require(protocol["frozen"] is True, "STAGE1_PROTOCOL_NOT_FROZEN")
        body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
        require(seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "STAGE1_PROTOCOL_SHA")
        changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
        require(not changed, f"STAGE1_CODE_CHANGED: {changed}")
    require(protocol["candidate"] == json.loads(json.dumps(CANDIDATE)), "SECOND_STAGE_CANDIDATE_CHANGED")
    moved = [p for p, sha in protocol["sources"].items() if file_sha(ROOT / p) != sha]
    require(not moved, f"SECOND_STAGE_SOURCES_CHANGED: {moved}")
    require(protocol["comparisons"] == 1, "STAGE1_K")


def freeze(path, today=None):
    """Freeze a draft (after the user approves it)."""
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE1_NOT_A_DRAFT")
    check(protocol, frozen=False)
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def _entry(protocol, day, source):
    window = protocol["window"]
    return {
        "id": f"confirm-stable-flat-2012-2018-{protocol['candidate']['name']}", "recorded": day,
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": (f"confirmation: an outcome-fitted second stage on top of the S+K foundation vs the S+K foundation on "
                     f"{window['from']}..{window['until']} (one form fixed on 2019-2026)"),
        "periods": [{"from": window["from"], "until": window["until"]}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": source, "approximate": False,
        "note": "registered by second_stage_confirm.run before any score was computed; the window was used before "
                "for other candidates",
    }


def _write(output, report, cand):
    store = ArtifactStore(output)
    for half, part in cand.groupby("half", sort=True):
        store.write_parquet(f"predictions/{half}.parquet", part.drop(columns="half").reset_index(drop=True))
    store.write_json("report.json", report)


def run(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    """Score the frozen candidate on 2012-2018 once."""
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    output = Path(output).resolve()
    require(not output.exists(), "STAGE1_OUTPUT_EXISTS")
    entry = _entry(protocol, (today or dt.date.today()).isoformat(), stage1._relative(output))
    require(all(e["id"] != entry["id"] for e in vl.read(ledger)["entries"]), "SECOND_STAGE_ALREADY_SCORED")
    vl.register(entry, ledger)
    made, cand = evaluate([str(ROOT / p) for p in protocol["sources"]], protocol["interval"])
    require(made["scored_halves"] == protocol["scored_halves"] and made["rows_receipt_sha"] == protocol["rows"]["receipt_sha"],
            "SECOND_STAGE_WINDOW")
    report = seal({"schema": "stable-base2007-second-stage-confirmation-report-v1",
                   "protocol_sha": protocol["protocol_sha"], **made}, "report_sha")
    _write(output, report, cand)
    pooled = made["result"]["pooled"]
    verdict = made["result"]["verdict"]
    label = vl.close(entry["id"], verdict, {m: [v["delta"], *v["interval"]] for m, v in pooled.items()},
                     "goes on to the displayed-level check" if verdict == "IMPROVES" else "not adopted", ledger)
    return report, label


def rehearse(output, *, ledger=vl.LEDGER, today=None):
    """The same code path on the development period (seen 2019-2026); recorded as a selection entry."""
    output = Path(output).resolve()
    require(not output.exists(), "STAGE1_OUTPUT_EXISTS")
    made, cand = evaluate(_files(DEVELOPMENT), _interval())
    report = seal({"schema": "stable-base2007-second-stage-development-report-v1", "candidate": CANDIDATE, **made},
                  "report_sha")
    _write(output, report, cand)
    pooled = made["result"]["pooled"]
    vl.note({
        "id": f"base2007-develop-{CANDIDATE['name']}-{output.name}", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": "development: an outcome-fitted second stage on top of the S+K foundation vs the S+K foundation",
        "periods": [{"from": "2020-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": made["result"]["verdict"], "label": None,
                   "metrics": {m: [v["delta"], *v["interval"]] for m, v in pooled.items()}},
        "decision": None, "source": stage1._relative(output), "approximate": False,
        "note": "the form fixed for the 2012-2018 confirmation (seen period)",
    }, ledger)
    return report, None


def _brief(report, label):
    r = report["result"]
    return {"verdict": r["verdict"], "label": label,
            **{m: [round(v["delta"], 5), [round(x, 5) for x in v["interval"]]] for m, v in r["pooled"].items()},
            "turf": round(r["turf"]["winner_nll"]["delta"], 5), "dirt": round(r["dirt"]["winner_nll"]["delta"], 5),
            "by_year_winner": {y: round(v["winner_nll"], 5) for y, v in r["by_year"].items()},
            "raw_order_crossings": report["raw_order_crossings"], "scored_rows": report["scored_rows"],
            "last_weights": {h: list(w.values())[-1] for h, w in report["weights"].items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("draft", "rehearse"):
        sub.add_parser(name).add_argument("--output", required=True)
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    r = sub.add_parser("run")
    r.add_argument("--protocol", required=True)
    r.add_argument("--output", required=True)
    a = parser.parse_args(argv)
    if a.command == "draft":
        out = draft(a.output)
        print(json.dumps({"scored_halves": out["scored_halves"], "trained_halves_only": out["trained_halves_only"]}))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        report, label = run(a.protocol, a.output) if a.command == "run" else rehearse(a.output)
        print(json.dumps(_brief(report, label), ensure_ascii=False))


if __name__ == "__main__":
    main()
