"""第 2 段のやり直し:芝を画面と同じ段(土台の後の v7→v10/v13→v14→v15→v16 の連鎖)まで通して比べる。

第 2 段(`stage2.py`)の芝は、連鎖の前の土台の値(`turf_analogue` の M の final = 本番の芝の土台)で比べた。
ダートは既に連鎖の後(v24 の専門家の連鎖後の保存物とビット一致)で比べている。画面の確率は連鎖の後の値なので、
芝の now(X26 の土台)と cand(S+K の木の土台)を、2026 年の芝の連鎖に通して比べ直す。

- tape:第 2 段の芝の帳票の now・cand を、`stable_goal_annual_turf_v16._inject`(2026 年は
  `stable_goal_batch100_turf_latest._extended_calendar` で足す)に通す。点数は出さない。
  - 照合:公開の根を通すと署名済みの 2026 年の v16 の値と一致すること。now の根が署名済みの本番の芝の土台の根と
    一致すること(最後の 1 ビットまで・1e-12 以下)。now・cand・公開の根のどれも差し込みの代わりの値(held)が 0 であること。
  - 連鎖の材料は 2026-11-02 まで。対象は連鎖の行(1,362 レース)だけ。
- draft / freeze:手順を帳票に結びつけて固定する(点数の前)。
- score:台帳に登録してから採点する。主:芝(連鎖の後)とダート(第 2 段の帳票・連鎖の後)を合わせ、両方の半期。
  NO_HARM は 3 つの指標の 95% 区間の下限がすべて 0 以下。改善は記録するが主張しない(使用済みの期間)。

    live/.venv/bin/python -m scripts.stable_base2007.stage2_chain tape --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.stage2_chain draft --tape <tape の出力> --output docs/validation-ledger/stage2-chain-v24-sk.json
    live/.venv/bin/python -m scripts.stable_base2007.stage2_chain freeze --protocol docs/validation-ledger/stage2-chain-v24-sk.json
    live/.venv/bin/python -m scripts.stable_base2007.stage2_chain score --protocol <固定した手順> --tape <tape の出力> --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_archive200 import stable_goal_batch100_turf_latest as latest
from scripts.jrdb_morning184.common import file_sha, seal

from . import stage2
from .build import require

ROOT = vl.ROOT
annual, flat = latest.annual, latest.flat
KEYS, HEADS = annual.KEYS, annual.HEADS
YEAR = latest.YEAR
STAGE2_PROTOCOL = ROOT / "docs/validation-ledger/stage2-v24-sk.json"
STAGE2_TURF = ROOT / "artifacts/stable-base2007/stage2/turf-v1"
STAGE2_DIRT = ROOT / "artifacts/stable-base2007/stage2/dirt-v1"
SCHEMA = "stable-base2007-stage2-chain-protocol-v1"
CODE = (
    "scripts/stable_base2007/stage2_chain.py", "scripts/stable_base2007/stage2.py",
    "scripts/jrdb_archive200/stable_goal_annual_turf_v16.py", "scripts/jrdb_archive200/stable_goal_batch100_turf_latest.py",
    "scripts/stable_rollover221/turf_analogue.py", "scripts/validation_ledger.py",
)
ROOT_GAP = 1e-12


def _cols(prefix):
    return [f"{prefix}_{h}" for h in HEADS]


def _stage2_tapes():
    protocol = stage2.c_read(STAGE2_PROTOCOL)
    turf, turf_receipt = stage2._tape(STAGE2_TURF, "turf")
    dirt, dirt_receipt = stage2._tape(STAGE2_DIRT, "dirt")
    require(protocol["frozen"] is True and turf_receipt["tape_sha"] == protocol["tapes"]["turf"]
            and dirt_receipt["tape_sha"] == protocol["tapes"]["dirt"], "STAGE2_CHAIN_STAGE2_TAPES")
    for frame in (turf, dirt):
        for k in KEYS:
            frame[k] = frame[k].astype(str)
    return protocol, turf, dirt


@threadpool_limits.wrap(limits=1)
def tape(output):
    """now / cand through the 2026 turf graph; no score is computed here."""
    output = Path(output).resolve()
    require(not output.exists(), "STAGE2_CHAIN_OUTPUT_EXISTS")
    protocol, turf, _ = _stage2_tapes()
    pins = {}
    with latest._extended_calendar():
        manifest, ancestry, _, v13 = annual._ancestry(pins)
        matches, census, _ = annual._frozen_inputs(pins, ancestry)
        target = annual._year(matches, YEAR).reset_index(drop=True)
        canonical = annual._public_roots(pins)
        sources, history, form, cards = annual._annual_reference(manifest, ancestry, v13, pins)
    joined = target[KEYS].astype(str).merge(turf, on=KEYS, how="left", validate="one_to_one")
    require(joined[_cols("now")].notna().all().all(), "STAGE2_CHAIN_TARGET_NOT_IN_STAGE2_TAPE")
    source = sources[YEAR]
    public_root = annual._forecast(flat._join(target[KEYS], canonical[YEAR], HEADS))
    public, public_held, _ = annual._inject(target, source, history, form, cards, canonical[YEAR], public_root)
    expected = flat._join(target[KEYS], annual._year(ancestry["v16"], YEAR), HEADS)
    public_gap = annual._assert_vectors(public, annual._forecast(expected))
    signed_root = annual._forecast(target, latest.trial.frozen.BOTH)
    roots = {arm: joined[_cols(arm)].to_numpy(float) for arm in ("now", "cand")}
    root_gap = float(np.abs(roots["now"] - signed_root).max())
    require(root_gap <= ROOT_GAP, "STAGE2_CHAIN_NOW_ROOT_IS_NOT_THE_DEPLOYED_FOUNDATION")
    corrected, held = {}, {"public": public_held}
    for arm, root in roots.items():
        corrected[arm], held[arm], _ = annual._inject(target, source, history, form, cards, canonical[YEAR], root)
    require(all(not stage["held_by_race"] for stats in held.values() for stage in stats.values()),
            "STAGE2_CHAIN_HELD_FIELDS")
    rows = joined[[*KEYS, "win", "top2", "top3", "half", "track"]].copy()
    for arm in ("now", "cand"):
        rows[_cols(arm)] = corrected[arm]
        rows[_cols(f"{arm}_raw")] = roots[arm]
    values = rows[[*_cols("now"), *_cols("cand")]].to_numpy(float)
    require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(), "STAGE2_CHAIN_VALUES")
    store = ArtifactStore(output)
    path = store.write_parquet("turf-chain-tape.parquet", rows)
    receipt = seal({
        "schema": "stable-base2007-stage2-chain-tape-v1",
        "stage2_protocol_sha": protocol["protocol_sha"],
        "tape_sha256": file_sha(path),
        "races": int(rows.race_id.nunique()), "runners": len(rows),
        "first": rows.race_date.min(), "last": rows.race_date.max(),
        "stage2_turf_races_not_in_graph": int(turf.loc[turf.race_date.le(rows.race_date.max())].race_id.nunique()
                                              - rows.race_id.nunique()),
        "census": census[YEAR],
        "checks": {
            "public_root_vs_signed_v16_max_gap": public_gap,
            "now_root_vs_signed_deployed_root_max_gap": root_gap,
            "held_fields": 0,
            "fields_changed": {arm: {stage: stats["fields_changed"] for stage, stats in held[arm].items()}
                               for arm in held},
        },
        "source_pins": pins,
        "code": {p: file_sha(ROOT / p) for p in CODE},
        "scores_computed": False,
    }, "tape_sha")
    store.write_json("turf-chain-tape.json", receipt)
    return receipt


def _chain_tape(folder):
    folder = Path(folder).resolve()
    receipt = stage2.c_read(folder / "turf-chain-tape.json")
    require(seal({k: v for k, v in receipt.items() if k != "tape_sha"}, "tape_sha")["tape_sha"] == receipt["tape_sha"]
            and receipt["scores_computed"] is False
            and receipt["tape_sha256"] == file_sha(folder / "turf-chain-tape.parquet"), "STAGE2_CHAIN_TAPE_RECEIPT")
    return pd.read_parquet(folder / "turf-chain-tape.parquet"), receipt


def draft(tape_dir, output):
    _, receipt = _chain_tape(tape_dir)
    stage2_protocol = stage2.c_read(STAGE2_PROTOCOL)
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None,
        "stage2_protocol_sha": stage2_protocol["protocol_sha"],
        "why": "stage 2 scored turf before the v7-v16 graph that the displayed probabilities go through; dirt was "
               "already after its correction graph (bitwise equal to the v24 exposure expert's corrected tape)",
        "candidate": "v24 + S+K (87 columns) in the base trees only (stage 2 plan 1), unchanged",
        "turf": "stage 2 turf now/cand roots through the 2026 turf v16 graph (stable_goal_annual_turf_v16._inject, "
                "2026 added as in stable_goal_batch100_turf_latest); rows: the graph's 2026 fields through 2026-11-01",
        "dirt": "stage 2 dirt tape as scored (after the correction graph), unchanged",
        "comparison": "candidate - now, turf after the graph and dirt pooled, both halves",
        "interval": "95%, days resampled within each half (turf_analogue.difference)",
        "verdict": "NO_HARM if all three lower bounds <= 0; else HARM. Improvement is recorded but not claimed "
                   "(seen period). This re-measures the stage 2 decision; it does not replace the stage 2 record",
        "supporting": ["turf after the graph", "turf before the graph on the same rows", "dirt", "each half"],
        "tapes": {"turf_chain": receipt["tape_sha"], "dirt": stage2_protocol["tapes"]["dirt"]},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    Path(output).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    protocol = stage2.c_read(path)
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE2_CHAIN_NOT_A_DRAFT")
    protocol = seal({**protocol, "frozen": True, "frozen_on": (today or dt.date.today()).isoformat()}, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def score(protocol_path, tape_dir, output, *, ledger=vl.LEDGER, today=None):
    protocol = stage2.c_read(protocol_path)
    body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is True
            and seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "STAGE2_CHAIN_PROTOCOL_NOT_FROZEN")
    changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
    require(not changed, f"STAGE2_CHAIN_CODE_CHANGED: {changed}")
    turf, receipt = _chain_tape(tape_dir)
    _, _, dirt = _stage2_tapes()
    require(receipt["tape_sha"] == protocol["tapes"]["turf_chain"], "STAGE2_CHAIN_TAPE_NOT_THE_FROZEN_ONE")
    output = Path(output).resolve()
    require(not output.exists(), "STAGE2_CHAIN_OUTPUT_EXISTS")
    entry = {
        "id": "stage2-chain-v24-plus-sk-2026", "recorded": (today or dt.date.today()).isoformat(),
        "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": "stage 2 re-measured at the displayed level: v24 + S+K does not harm 2026 H1/H2 with turf "
                    "after the v7-v16 graph",
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "re-measure of stage2-v24-plus-sk-2026 (turf was scored before the graph); registered before scoring",
    }
    vl.register(entry, ledger)
    columns = [*KEYS, "win", "top2", "top3", "half", "track", *_cols("now"), *_cols("cand")]
    both = pd.concat([turf[columns], dirt[columns]], ignore_index=True)
    primary = stage2.compare(both)
    verdict = stage2.no_harm(primary)
    before = turf.drop(columns=[*_cols("now"), *_cols("cand")]).rename(
        columns={f"{a}_raw_{h}": f"{a}_{h}" for a in ("now", "cand") for h in HEADS})
    supporting = {
        "turf_after_graph": stage2.compare(turf[columns]),
        "turf_before_graph_same_rows": stage2.compare(before[columns]),
        "dirt": stage2.compare(dirt[columns]),
        **{f"half_{a}": stage2.compare(both.loc[both.half.eq(a)]) for a in stage2.ANCHORS},
    }
    report = seal({"schema": "stable-base2007-stage2-chain-report-v1", "protocol_sha": protocol["protocol_sha"],
                   "verdict": verdict, "primary": primary, "supporting": supporting,
                   "races": {"turf": int(turf.race_id.nunique()), "dirt": int(dirt.race_id.nunique())}}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    metrics = stage2.ta.METRICS
    vl.close(entry["id"], "IMPROVES" if verdict == "NO_HARM" and all(primary[m]["ci95"][1] < 0 for m in metrics)
             else "OTHER" if verdict == "NO_HARM" else "HARM",
             {m: [v["delta"], *v["ci95"]] for m, v in primary.items()},
             f"stage 2 at the displayed level {verdict} (no-harm check; seen period, improvement not claimed)", ledger)
    return report


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tape")
    t.add_argument("--output", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--tape", required=True)
    d.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    s = sub.add_parser("score")
    s.add_argument("--protocol", required=True)
    s.add_argument("--tape", required=True)
    s.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "tape":
        print(json.dumps(tape(a.output)["checks"], indent=1))
    elif a.command == "draft":
        print(json.dumps(draft(a.tape, a.output)["tapes"]))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        report = score(a.protocol, a.tape, a.output)
        print(json.dumps({"verdict": report["verdict"], "primary": {
            m: [round(v["delta"], 6), [round(x, 6) for x in v["ci95"]]] for m, v in report["primary"].items()}}))


if __name__ == "__main__":
    main()
