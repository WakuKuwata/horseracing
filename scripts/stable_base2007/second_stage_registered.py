"""着順で学ぶ補正の段を、いま登録されている予測(平地 v33・障害 v9)に足しても効くかを過去のレースで測る(2026-12-22)。

補正の段は v24 の系統の値で合格した(second_stage_confirm・second_stage_display)。その後、本番は別の系統の補正
(v29〜v33・障害 v9)に替わった。どちらも過去の予測の外れから学ぶので、効き目が重なって消えていないかを確かめる。

- 相手:market_progress が作った「半期ごとの時系列外の、登録版と同じ形の予測」(2024-01〜2026-11-01)。
- 平地(主):段は X28 と同じ形。半期ごとに、それより前の全部の半期(2011-01〜)の S+K の土台の予測と着順だけで学ぶ。
  足し方も X28 と同じ(second_stage.apply・重みは 1.0/0.8/0.8 に固定・レースの合計を戻す)。
- 障害(参考):O11 と同じ形の 3 本の段を、同じ重み(0.6/0.5/0.5)で登録版の値に足す。本番の案は土台に足してから
  補正を通すので、置く場所が違う。331 レースしかない。
- 7 頭以下のレースの「3 着以内」は、登録版の予測も着順も 2 着以内と同じ(market_progress のまま)。
- 判定:平地の 3 つの指標の 95% 区間の上端がすべて 0 未満で、芝・ダートのどちらにも下端が 0 を超える指標がなければ
  REMAINS。そうでなければ GONE。2024〜26 年は、段の形も登録版の補正も選ぶのに使った期間なので、確認ではない。

    live/.venv/bin/python -m scripts.stable_base2007.second_stage_registered selfcheck
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_registered freeze --protocol docs/validation-ledger/second-stage-registered-2024-2026.json
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_registered score --protocol ... --output artifacts/stable-base2007/second-stage/registered-2024-2026-v1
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
from scripts.stable_base1999 import obstacle_stage
from scripts.stable_obstacle2007 import o11_stage

from . import second_stage, second_stage_display, stage2
from . import second_stage_confirm as confirm
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-second-stage-registered-protocol-v1"
TAPE = ROOT / "artifacts/jrdb-morning-dataset/market-progress-v1"
TARGETS = ("2024-01", "2024-07", "2025-01", "2025-07", "2026-01", "2026-07")
HEADS = second_stage.HEADS
LABELS = ("win", "top2", "top3")
WEIGHTS = dict(zip(HEADS, (1.0, 0.8, 0.8), strict=True))  # X28
OBSTACLE_WEIGHTS = o11_stage.WEIGHTS  # O11
OBSTACLE_SPEC = "small_place"
CURVE = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
METRICS = stage2.ta.METRICS
ID = "second-stage-on-registered-v33-2024-2026"
CODE = (
    "scripts/stable_base2007/second_stage_registered.py", "scripts/stable_base2007/second_stage.py",
    "scripts/stable_base2007/second_stage_display.py", "scripts/stable_base2007/second_stage_confirm.py",
    "scripts/stable_base2007/market_gap.py", "scripts/stable_base2007/stage2.py", "scripts/stable_base2007/develop.py",
    "scripts/stable_base2007/candidates.py", "scripts/stable_rollover221/turf_analogue.py",
    "scripts/stable_base1999/obstacle_stage.py", "scripts/stable_base1999/obstacle_develop.py",
    "scripts/stable_obstacle2007/develop.py", "scripts/stable_obstacle2007/o11_stage.py", "scripts/validation_ledger.py",
)


def half_of(day):
    return f"{day[:4]}-{'01' if int(day[5:7]) < 7 else '07'}"


def tape():
    """The registered chain's walk-forward values (new_*) and those of the chain before 12-20 (old_*)."""
    proof = json.loads((TAPE / "report.json").read_text())
    require(proof == seal({k: v for k, v in proof.items() if k != "report_sha"}, "report_sha"), "REGISTERED_TAPE_REPORT")
    require(proof["predictions"] == file_sha(TAPE / "adopted.parquet") and proof["prices"] == file_sha(TAPE / "prices.parquet"),
            "REGISTERED_TAPE_FILES")
    raw = pd.read_parquet(TAPE / "adopted.parquet")
    out = pd.DataFrame({k: raw[k].astype(str) for k in ("race_date", "race_id", "horse_id")})
    out["horse_number"] = raw.horse_number.astype(int).to_numpy()
    out["track"] = raw.surface.astype(str).to_numpy()
    out["half"] = [half_of(d) for d in out.race_date]
    for label, name in zip(LABELS, ("win", "top2", "place"), strict=True):
        out[label] = raw[name].astype(int).to_numpy()
    for arm in ("new", "old"):
        for head, name in zip(HEADS, ("win", "top2", "place"), strict=True):
            out[f"{arm}_{head}"] = raw[f"{arm}_{name}"].to_numpy(float)
    require(sorted(out.half.unique()) == list(TARGETS), "REGISTERED_TAPE_HALVES")
    out = out.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    return out, {k: proof[k] for k in ("report_sha", "predictions", "prices")}


def _key(frame):
    return frame.race_id.astype(str) + "#" + frame.horse_id.astype(str)


def pair(table, arm, moved):
    """now = the arm as it is, cand = the arm with the stage (`moved`: n x 3 in table order)."""
    out = table[["race_date", "race_id", "horse_id", "horse_number", "half", "track", *LABELS]].copy()
    for i, h in enumerate(HEADS):
        out[f"now_{h}"] = table[f"{arm}_{h}"].to_numpy(float)
        out[f"cand_{h}"] = np.asarray(moved)[:, i]
    return out


def add_flat(table, arm, score, weights=None):
    values = pd.DataFrame({h: table[f"{arm}_{h}"].to_numpy(float) for h in HEADS})
    values["race_id"] = table.race_id.to_numpy()
    moved, counts = second_stage.apply(values, score, WEIGHTS if weights is None else weights)
    return moved[list(HEADS)].to_numpy(float), counts


def add_obstacle(table, arm, score, weights=None):
    return o11_stage.apply(table[[f"{arm}_{h}" for h in HEADS]].to_numpy(float), table.race_id.to_numpy(), score, weights)


def flat_scores(files):
    data, _, receipt = confirm.frame([str(ROOT / f) for f in files])
    add = second_stage_display.stage_add(data, confirm.inputs(), targets=TARGETS)
    hit = add.notna()
    return pd.Series(add[hit].to_numpy(float), index=_key(data.loc[hit])), receipt["receipt_sha"]


def obstacle_scores():
    data, columns, _, shas = obstacle_stage.frame()
    spec = obstacle_stage.VARIANTS[OBSTACLE_SPEC]
    add = {HEADS[0]: obstacle_stage.stage_scores(data, columns, TARGETS, spec)[0]}
    for h, label in zip(HEADS[1:], LABELS[1:], strict=True):
        add[h] = obstacle_stage.place_scores(data, columns, TARGETS, spec, h, label)
    hit = add[HEADS[0]].notna()
    return {h: pd.Series(s[hit].to_numpy(float), index=_key(data.loc[hit])) for h, s in add.items()}, shas


def take(table, scores, *, centred):
    """The scores in table order: exactly the same horses, and (win score) centred within each race."""
    keys = _key(table)
    require(scores.index.is_unique and set(scores.index) == set(keys), "REGISTERED_STAGE_ROWS")
    out = scores.reindex(keys).to_numpy(float)
    if centred:
        require(np.abs(pd.Series(out).groupby(table.race_id.to_numpy()).mean()).max() < 1e-9, "REGISTERED_STAGE_FIELD")
    return out


def verdict(pooled, surfaces):
    improves = all(pooled[m]["ci95"][1] < 0 for m in METRICS)
    harm = any(s[m]["ci95"][0] > 0 for s in surfaces.values() for m in METRICS)
    return "REMAINS" if improves and not harm else "GONE"


def overlap(table, score):
    """How much the stage moves the win values in the same direction as the registered chain already did."""
    chain = np.log(table[f"new_{HEADS[0]}"] / table[f"old_{HEADS[0]}"])
    chain = chain - chain.groupby(table.race_id).transform("mean")
    return {t: {"correlation": float(np.corrcoef(chain[m], score[m])[0, 1]), "sd_chain": float(chain[m].std()),
                "sd_stage": float(np.std(score[m]))}
            for t in ("turf", "dirt") for m in [table.track.eq(t).to_numpy()]}


def gap_groups(pairs):
    """Races with every 10:00 price: groups fixed by the registered values (> 1.5x / < 2/3 of the market's share)."""
    prices = pd.read_parquet(TAPE / "prices.parquet")
    odds = pd.Series(prices.odds10_win.to_numpy(float), index=_key(prices))
    t = pairs.assign(odds=odds.reindex(_key(pairs)).to_numpy())
    t = t.loc[t.odds.notna().groupby(t.race_id).transform("all")]
    q = 1 / t.odds
    q = q / q.groupby(t.race_id).transform("sum")
    now = t[f"now_{HEADS[0]}"]
    out = {"races": int(t.race_id.nunique())}
    for name, m in (("model_high", now > 1.5 * q), ("near", (now <= 1.5 * q) & (now >= q * 2 / 3)), ("model_low", now < q * 2 / 3)):
        out[name] = {"horses": int(m.sum()), "market": float(q[m].mean()), "now": float(now[m].mean()),
                     "with_stage": float(t.loc[m, f"cand_{HEADS[0]}"].mean()), "won": float(t.loc[m, "win"].mean())}
    return out


def selfcheck():
    """Mechanics only: a zero stage must give every value back; no stage is fitted and nothing is scored."""
    table, shas = tape()
    flat, jump = table.loc[table.track.ne("obstacle")], table.loc[table.track.eq("obstacle")]
    zero = {h: np.zeros(len(jump)) for h in HEADS}
    for part, moved in ((flat, add_flat(flat, "new", np.zeros(len(flat)))[0]), (jump, add_obstacle(jump, "new", zero)[0])):
        require(np.abs(moved - part[[f"new_{h}" for h in HEADS]].to_numpy(float)).max() < 1e-12, "REGISTERED_SELFCHECK")
        require(all(abs(v["delta"]) < 1e-12 for v in stage2.compare(pair(part, "new", moved)).values()), "REGISTERED_SELFCHECK")
    return {"tape": shas, "races": {k: int(v) for k, v in table.groupby("track").race_id.nunique().items()}}


def _files():
    files = [str(Path(f).relative_to(ROOT)) for f in sorted(confirm._files(second_stage_display.SOURCES), key=lambda f: Path(f).name)]
    require([Path(f).stem[:7] for f in files][0] == "2011-01" and len(files) == 32, "REGISTERED_SOURCES")
    return files


def freeze(path, today=None):
    path = Path(path)
    require(not path.exists(), "REGISTERED_PROTOCOL_EXISTS")
    _, shas = tape()
    protocol = seal({
        "schema": SCHEMA, "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "decision",
        "question": "does the outcome-fitted second stage still help on top of the registered chain (flat v33, obstacle v9)",
        "tape": shas, "halves": list(TARGETS), "stage": confirm.CANDIDATE, "weights": WEIGHTS,
        "obstacle": {"variant": OBSTACLE_SPEC, "weights": OBSTACLE_WEIGHTS, "role": "supporting only"},
        "primary": "registered + stage vs registered, turf and dirt pooled, 2024-01..2026-11-01",
        "interval": "95%, days resampled within each half (turf_analogue.difference)",
        "verdict": "REMAINS if all three pooled upper bounds < 0 and no metric on turf or dirt has a lower bound > 0; else GONE",
        "if_remains": "rebuild the stage's wiring on the registered chain; otherwise the stage is closed",
        "supporting": ["turf", "dirt", "each half", "the chain before 12-20 + stage", "smaller and larger weights",
                       "market-gap groups", "overlap with the registered chain", "obstacle v9 + O11 stage"],
        "prior_use": "2024-2026 was used to choose the stage's form and every registered correction; not a confirmation",
        "sources": {f: file_sha(ROOT / f) for f in _files()}, "comparisons": 1,
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol):
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is True
            and seal({k: v for k, v in protocol.items() if k != "protocol_sha"}, "protocol_sha") == protocol, "REGISTERED_NOT_FROZEN")
    changed = [p for part in ("code", "sources") for p, sha in protocol[part].items() if file_sha(ROOT / p) != sha]
    require(not changed, f"REGISTERED_INPUT_CHANGED: {changed}")
    require(protocol["weights"] == WEIGHTS and protocol["comparisons"] == 1, "REGISTERED_FORM")


def score(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    table, shas = tape()
    require(shas == protocol["tape"], "REGISTERED_TAPE_CHANGED")
    output = Path(output).resolve()
    require(not output.exists(), "REGISTERED_OUTPUT_EXISTS")
    vl.register({
        "id": ID, "recorded": (today or dt.date.today()).isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "decision", "question": protocol["question"], "periods": [{"from": "2024-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "seen period; registered before any score was computed",
    }, ledger)
    flat = table.loc[table.track.ne("obstacle")].reset_index(drop=True)
    jump = table.loc[table.track.eq("obstacle")].reset_index(drop=True)

    by_key, rows_sha = flat_scores(protocol["sources"])
    s = take(flat, by_key, centred=True)
    moved, counts = add_flat(flat, "new", s)
    main = pair(flat, "new", moved)
    pooled = stage2.compare(main)
    surfaces = {t: stage2.compare(main.loc[main.track.eq(t)]) for t in ("turf", "dirt")}
    supporting = {
        "by_half": {h: stage2.compare(main.loc[main.half.eq(h)]) for h in TARGETS},
        "before_chain_plus_stage": stage2.compare(pair(flat, "old", add_flat(flat, "old", s)[0])),
        "weight_curve": {str(w): stage2.compare(pair(flat, "new", add_flat(flat, "new", s, {h: w * WEIGHTS[h] for h in HEADS})[0]))
                         for w in CURVE},
        "overlap": overlap(flat, s), "gap_groups": gap_groups(main),
    }
    jump_scores, jump_shas = obstacle_scores()
    js = {h: take(jump, v, centred=h == HEADS[0]) for h, v in jump_scores.items()}
    jump_moved, jump_counts = add_obstacle(jump, "new", js)
    jump_pair = pair(jump, "new", jump_moved)
    supporting["obstacle"] = {"result": stage2.compare(jump_pair), "apply": jump_counts, "shas": jump_shas,
                              "before_chain_plus_stage": stage2.compare(pair(jump, "old", add_obstacle(jump, "old", js)[0]))}
    report = seal({"schema": "stable-base2007-second-stage-registered-report-v1", "protocol_sha": protocol["protocol_sha"],
                   "verdict": verdict(pooled, surfaces), "primary": pooled, **surfaces, "supporting": supporting,
                   "apply": counts, "rows_receipt_sha": rows_sha, "races": int(flat.race_id.nunique())}, "report_sha")
    store = ArtifactStore(output)
    store.write_parquet("flat.parquet", main.assign(score=s))
    store.write_parquet("obstacle.parquet", jump_pair)
    store.write_json("report.json", report)
    remains = report["verdict"] == "REMAINS"
    vl.close(ID, "IMPROVES" if remains else "NOT_CONFIRMED", {m: [v["delta"], *v["ci95"]] for m, v in pooled.items()},
             "the stage still helps on the registered chain; rebuild its wiring" if remains else "the stage is closed", ledger)
    return report


def _brief(result):
    return {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in result.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    s = sub.add_parser("score")
    s.add_argument("--protocol", required=True)
    s.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "selfcheck":
        print(json.dumps(selfcheck()))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        r = score(a.protocol, a.output)
        extra = r["supporting"]
        print(json.dumps({
            "verdict": r["verdict"], "primary": _brief(r["primary"]), "turf": _brief(r["turf"]), "dirt": _brief(r["dirt"]),
            "by_half": {h: _brief(v) for h, v in extra["by_half"].items()},
            "before_chain": _brief(extra["before_chain_plus_stage"]),
            "curve": {w: _brief(v) for w, v in extra["weight_curve"].items()}, "overlap": extra["overlap"],
            "gap": extra["gap_groups"], "obstacle": _brief(extra["obstacle"]["result"]),
            "obstacle_before": _brief(extra["obstacle"]["before_chain_plus_stage"]), "apply": r["apply"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
