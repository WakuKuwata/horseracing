"""着順で学ぶ補正の段を、画面の値(土台の後の連鎖を通った値)の後ろに置いても害がないかを 2026 年で確かめる(2026-12-20)。

補正の段は 2012〜18 年の確認(second_stage_confirm)で合格した形のまま。確認は連鎖の前の土台の値で比べた。
画面の確率は連鎖の後の値なので、第 2 段のやり直し(stage2_chain)と同じ帳票(2026 年・芝は連鎖の後・ダートは補正の後)で比べる。

- 補正の段:2026 年の各半期について、それより前の全部の半期(2011-01〜)の「S+K の土台の予測(起点より前だけで学習)と着順」で学ぶ。
  学ぶ相手は開発の土台(stable_base2007)の予測。画面の値そのものでは学ばない(過去の年の画面の値は S+K 入りでは無いため)。
- 足し方:1 着は画面の値の対数に、2 着以内・3 着以内はロジットに足す。重みは確認と同じ決め方
  (前半は決め打ち 1 着 0.5・着内 0.3、後半は前半の画面の値で一番良かった値)。
- 主:S+K の画面(cand)+補正の段 対 S+K の画面。芝とダートを合わせ、両方の半期。
  NO_HARM は 3 つの指標の 95% 区間の下限がすべて 0 以下。改善は記録するが主張しない(2026 年は使用済みで、
  この候補でも 2019 年以降で学んだ段を重み 0.3〜1.0 で一度見ている)。
- 参考:芝・ダート・半期ごと、今の画面(now=S+K なし)に足した場合、連鎖の前の値に足した場合。

    live/.venv/bin/python -m scripts.stable_base2007.second_stage_display selfcheck
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_display draft --output docs/validation-ledger/second-stage-display-2026.json
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_display freeze --protocol docs/validation-ledger/second-stage-display-2026.json
    live/.venv/bin/python -m scripts.stable_base2007.second_stage_display score --protocol ... --output artifacts/stable-base2007/second-stage/display-2026-v1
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

from . import chain_diagnostic, market_gap, stage2, stage2_chain
from . import second_stage_confirm as confirm
from .build import require

ROOT = vl.ROOT
SCHEMA = "stable-base2007-second-stage-display-protocol-v1"
TARGETS = ("2026-01", "2026-07")
SOURCES = (*confirm.SOURCES, *confirm.DEVELOPMENT)
ARMS = {"cand": "S+K display (after the chain)", "now": "current display (v24 lineage, no S+K)",
        "cand_raw": "S+K foundation before the chain", "now_raw": "current foundation before the chain"}
CODE = (
    "scripts/stable_base2007/second_stage_display.py", "scripts/stable_base2007/second_stage_confirm.py",
    "scripts/stable_base2007/market_gap.py", "scripts/stable_base2007/stage2_chain.py", "scripts/stable_base2007/stage2.py",
    "scripts/stable_base2007/chain_diagnostic.py", "scripts/stable_base2007/develop.py",
    "scripts/stable_base2007/candidates.py", "scripts/stable_rollover221/turf_analogue.py", "scripts/validation_ledger.py",
)
KEYS, HEADS = confirm.KEYS, confirm.HEADS
JOIN = ["race_id", "horse_number"]
KEEP = [*stage2_chain.KEYS, "win", "top2", "top3", "half", "track"]


def stage_add(data, columns, targets=TARGETS):
    """The stage's score for each target half, fitted on every earlier half of `data` (sorted by half, then day)."""
    out = pd.Series(np.nan, index=data.index)
    for target in targets:
        part = data.loc[data.half.le(target)]
        earlier = sorted(part.half[part.half.lt(target)].unique())
        require(len(earlier) >= 2 and part.half.eq(target).any(), f"SECOND_STAGE_DISPLAY_HISTORY: {target}")
        # second_stage fits the third half on the two before it: all earlier halves become those two
        names = np.where(part.half.eq(target), "2-target", np.where(part.half.eq(earlier[0]), "0-first", "1-earlier"))
        _, add = market_gap.second_stage(part.assign(half=names), columns, confirm.CANDIDATE["teacher"],
                                         confirm.CANDIDATE["rounds"])
        add.index = part.index
        hit = part.index[part.half.eq(target)]
        require(add[hit].notna().all() and add.drop(hit).isna().all(), "SECOND_STAGE_DISPLAY_FIT")
        out[hit] = add[hit]
    return out


def tapes():
    turf, turf_receipt = stage2_chain._chain_tape(chain_diagnostic.TURF)
    protocol, _, dirt = stage2_chain._stage2_tapes()
    columns = [*KEEP, *(f"{arm}_{h}" for arm in ARMS for h in HEADS)]
    table = pd.concat([turf[columns], dirt[columns]], ignore_index=True)
    return table, {"turf_chain": turf_receipt["tape_sha"], "dirt": protocol["tapes"]["dirt"]}


def _key(frame):
    return frame.race_id.astype(str) + "#" + frame.horse_number.astype(int).astype(str)


def on_display(table, add_by_key, arm):
    """`arm`'s values with the stage added (weights as in the confirmation); returns the now/cand table and the weights."""
    data = table[["race_id", "horse_number"]].copy()
    data["race_id"] = data.race_id.astype(str)
    data["half"] = table.half.astype(str).str[:7].to_numpy()
    for h, label in zip(HEADS, ("win", "top2", "top3"), strict=True):
        data[h] = table[f"{arm}_{h}"].to_numpy(float)
        data[label] = table[label].astype(int).to_numpy()
    for k in KEYS:
        if k not in data:
            data[k] = table[k].to_numpy()
    data["log_p"] = np.log(data[HEADS[0]] / data.groupby("race_id")[HEADS[0]].transform("sum"))
    add = pd.Series(_key(table).map(add_by_key).to_numpy(float), index=data.index)
    require(add.notna().all(), "SECOND_STAGE_DISPLAY_ROWS_WITHOUT_STAGE")
    require((add.groupby(data.race_id).transform("mean").abs() < 1e-9).all(), "SECOND_STAGE_DISPLAY_FIELD_MISMATCH")
    moved, weights, crossed = confirm.adjust(data, add)
    require(moved.index.equals(data.index), "SECOND_STAGE_DISPLAY_ORDER")
    out = table[KEEP].copy()
    for h in HEADS:
        out[f"now_{h}"] = data[h].to_numpy(float)
        out[f"cand_{h}"] = moved[h].to_numpy(float)
    return out, weights, crossed


def _stage_by_key(sources):
    data, _, receipt = confirm.frame([str(ROOT / p) for p in sources])
    add = stage_add(data, confirm.inputs())
    hit = add.notna()
    return dict(zip(_key(data.loc[hit]), add[hit], strict=True)), receipt, int(hit.sum())


def _files():
    return [str(Path(f).relative_to(ROOT)) for f in sorted(confirm._files(SOURCES), key=lambda f: Path(f).name)]


def selfcheck():
    """Mechanics only: a zero stage must leave every arm unchanged (difference exactly 0); no stage is fitted."""
    table, _ = tapes()
    zero = dict.fromkeys(_key(table), 0.0)
    out = {}
    for arm in ARMS:
        pair, _, crossed = on_display(table, zero, arm)
        gap = max(float(np.abs(pair[f"cand_{h}"] - pair[f"now_{h}"]).max()) for h in HEADS)
        result = stage2.compare(pair)
        require(gap < 1e-12 and all(abs(v["delta"]) < 1e-12 for v in result.values()), f"SECOND_STAGE_DISPLAY_SELFCHECK: {arm}")
        out[arm] = {"max_gap": gap, "raw_order_crossings": crossed}
    return {"rows": len(table), "races": int(table.race_id.nunique()), "arms": out}


def draft(output):
    table, tape_shas = tapes()
    files = _files()
    halves = [Path(f).stem[:7] for f in files]
    require(halves[0] == "2011-01" and halves[-2:] == list(TARGETS) and len(halves) == 32, "SECOND_STAGE_DISPLAY_SOURCES")
    receipt = json.loads((confirm.ROWS / "receipt.json").read_text())
    confirmed = json.loads((ROOT / "docs/validation-ledger/confirm-second-stage-2012-2018.json").read_text())
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None, "role": "confirmation",
        "why": "the 2012-2018 confirmation compared before the correction chain; the displayed probabilities are after it",
        "candidate": confirm.CANDIDATE, "confirmed_by": confirmed["protocol_sha"],
        "stage_training": "for each 2026 half: every earlier half from 2011-01 of the S+K foundation's own predictions "
                          "(each fitted before its anchor) and the finish order; never the displayed values",
        "apply": "win: log of the displayed value + weight * stage, softmax within race; top2/top3: logit + weight * stage; "
                 "then top2 = max(top2, win), top3 = max(top3, top2)",
        "weights": "as in the confirmation: 2026-01 uses the fixed first weights; 2026-07 uses the best on the 2026-01 "
                   "displayed values",
        "primary": "cand (S+K display) + stage vs cand, turf after the chain and dirt pooled, both halves",
        "interval": "95%, days resampled within each half (turf_analogue.difference)",
        "verdict": "NO_HARM if all three lower bounds <= 0; else HARM. Improvement is recorded but not claimed",
        "supporting": ["turf", "dirt", "each half", *(f"{arm} + stage vs {arm}" for arm in ("now", "cand_raw", "now_raw"))],
        "prior_looks": "2026 is a seen period. A stage fitted on 2019+ only was already added to these displayed values at "
                       "weights 0.3-1.0 (docs/plan/stable-accuracy-candidates-20261218.md section 11.2: winner NLL "
                       "-0.0057 to -0.0098 on cand)",
        "sources": {f: file_sha(ROOT / f) for f in files},
        "tapes": tape_shas, "rows_on_tapes": len(table), "races_on_tapes": int(table.race_id.nunique()),
        "rows": {"path": str(confirm.ROWS.relative_to(ROOT)),
                 "receipt_sha": receipt["receipt_sha"]},
        "comparisons": 1,
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    output = Path(output)
    require(not output.exists(), "SECOND_STAGE_DISPLAY_PROTOCOL_EXISTS")
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    protocol = json.loads(Path(path).read_text())
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "SECOND_STAGE_DISPLAY_NOT_A_DRAFT")
    protocol.update(frozen=True, frozen_on=(today or dt.date.today()).isoformat(),
                    code={p: file_sha(ROOT / p) for p in CODE})
    protocol = seal(protocol, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def check(protocol):
    body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is True
            and seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "SECOND_STAGE_DISPLAY_NOT_FROZEN")
    changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
    require(not changed, f"SECOND_STAGE_DISPLAY_CODE_CHANGED: {changed}")
    require(protocol["candidate"] == json.loads(json.dumps(confirm.CANDIDATE)), "SECOND_STAGE_CANDIDATE_CHANGED")
    moved = [p for p, sha in protocol["sources"].items() if file_sha(ROOT / p) != sha]
    require(not moved, f"SECOND_STAGE_SOURCES_CHANGED: {moved}")
    require(protocol["comparisons"] == 1, "STAGE1_K")


def score(protocol_path, output, *, ledger=vl.LEDGER, today=None):
    protocol = json.loads(Path(protocol_path).read_text())
    check(protocol)
    table, tape_shas = tapes()
    require(tape_shas == protocol["tapes"], "SECOND_STAGE_DISPLAY_TAPES_CHANGED")
    output = Path(output).resolve()
    require(not output.exists(), "SECOND_STAGE_DISPLAY_OUTPUT_EXISTS")
    entry = {
        "id": "second-stage-outcome-100-display-2026", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": "the outcome-fitted second stage added after the correction chain does not harm the 2026 displayed "
                    "values (S+K display)",
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "no-harm check on a seen period; registered before the stage was fitted for 2026 with the full history",
    }
    require(all(e["id"] != entry["id"] for e in vl.read(ledger)["entries"]), "SECOND_STAGE_DISPLAY_ALREADY_SCORED")
    vl.register(entry, ledger)
    by_key, receipt, fitted_rows = _stage_by_key(protocol["sources"])
    require(receipt["receipt_sha"] == protocol["rows"]["receipt_sha"] and fitted_rows == len(table),
            "SECOND_STAGE_DISPLAY_ROWS")
    pairs, weights, crossings = {}, {}, {}
    for arm in ARMS:
        pairs[arm], weights[arm], crossings[arm] = on_display(table, by_key, arm)
    primary = stage2.compare(pairs["cand"])
    verdict = stage2.no_harm(primary)
    main = pairs["cand"]
    supporting = {
        "turf": stage2.compare(main.loc[main.track.eq("turf")]), "dirt": stage2.compare(main.loc[main.track.eq("dirt")]),
        **{f"half_{a}": stage2.compare(main.loc[main.half.eq(a)]) for a in stage2.ANCHORS},
        **{f"{arm}_plus_stage": stage2.compare(pairs[arm]) for arm in ("now", "cand_raw", "now_raw")},
    }
    report = seal({"schema": "stable-base2007-second-stage-display-report-v1", "protocol_sha": protocol["protocol_sha"],
                   "verdict": verdict, "primary": primary, "supporting": supporting, "weights": weights,
                   "raw_order_crossings": crossings,
                   "races": {t: int(main.loc[main.track.eq(t)].race_id.nunique()) for t in ("turf", "dirt")}}, "report_sha")
    store = ArtifactStore(output)
    store.write_parquet("cand-plus-stage.parquet", main)
    store.write_json("report.json", report)
    metrics = stage2.ta.METRICS
    vl.close(entry["id"], "IMPROVES" if verdict == "NO_HARM" and all(primary[m]["ci95"][1] < 0 for m in metrics)
             else "OTHER" if verdict == "NO_HARM" else "HARM",
             {m: [v["delta"], *v["ci95"]] for m, v in primary.items()},
             f"second stage at the displayed level {verdict} (no-harm check; seen period, improvement not claimed)", ledger)
    return report


def _brief(result):
    return {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in result.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("draft").add_argument("--output", required=True)
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    s = sub.add_parser("score")
    s.add_argument("--protocol", required=True)
    s.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "selfcheck":
        print(json.dumps(selfcheck()))
    elif a.command == "draft":
        out = draft(a.output)
        print(json.dumps({"tapes": out["tapes"], "sources": len(out["sources"]), "rows": out["rows_on_tapes"]}))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        r = score(a.protocol, a.output)
        print(json.dumps({"verdict": r["verdict"], "primary": _brief(r["primary"]),
                          "supporting": {k: _brief(v) for k, v in r["supporting"].items()},
                          "weights": r["weights"]["cand"], "races": r["races"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
