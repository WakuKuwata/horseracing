"""二段の判定の第 2 段(案 1):第 1 段の合格(S+K)を v24 の土台の木に足し、2026 年で悪くならないかを確かめる。

v24 の「同じ時期の版」と、その土台の木だけに S+K(87 列)を足して同じ起点で学び直したものを比べる。
- 芝:`turf_analogue` の M(木 2 本 + 同じ時期の v3・v4 の層 + 埋め込み)。候補は木 2 本だけ学び直す。
  木は `stable_goal_turf_long_graph_train.train` と同じ行・同じ区間・同じ設計で学習する。
- ダート:J4 の C(記録の v24 = 根 v21 + 方向の専門家 + 出走経験の専門家)。候補は根 v21 の 2 本だけ学び直す。
  根は `stable_goal_annual_dirt_v21_body_load_latest._fit` と同じ行・同じ区間・同じ契約で学習する。
  両方に J4 と同じ年ごとの補正を通す(2025 年の行は候補も C の値にし、2026 年の係数をそろえる)。
- 照合(点数の前):S+K を足さずに学び直すと、保存済みの木とバイト一致すること。今の腕が記録・本番と一致すること。
- 起点は 2026-01-01 と 2026-07-01(後半は 11-01 まで)。どちらも既読の期間なので、悪くならないことだけを見る。

    live/.venv/bin/python -m scripts.stable_base2007.stage2 tape --part turf --output <dir>
    live/.venv/bin/python -m scripts.stable_base2007.stage2 tape --part dirt --output <dir>
    live/.venv/bin/python -m scripts.stable_base2007.stage2 score --protocol <frozen json> --turf <dir> --dirt <dir> --output <dir>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import j4_extension as j4
from scripts.stable_rollover221 import turf_analogue as ta

from . import candidates
from .build import require

ROOT = vl.ROOT
ANCHORS = ("2026-01-01", "2026-07-01")
NEXT = {"2026-01-01": "2026-07-01", "2026-07-01": "2027-01-01"}
GROUPS = ("S", "K")
HEADS = ta.HEADS
SCHEMA = "stable-base2007-stage2-protocol-v1"
CODE = (
    "scripts/stable_base2007/stage2.py", "scripts/stable_base2007/candidates.py",
    "scripts/stable_rollover221/turf_analogue.py", "scripts/stable_rollover221/j4_extension.py",
    "scripts/validation_ledger.py",
)


def sk_columns():
    return [*candidates._columns("S"), *candidates._columns("K")]


def with_sk(rows):
    """Left-join S+K on (race_id, horse_id); row order and keys unchanged."""
    out = rows
    for group in GROUPS:
        table = candidates._jrdb197(group).astype({k: rows[k].dtype for k in candidates.JOIN})
        out = out.merge(table, on=candidates.JOIN, how="left", validate="one_to_one")
    require(len(out) == len(rows) and out[candidates.JOIN].equals(rows[candidates.JOIN].reset_index(drop=True)),
            "STAGE2_SK_JOIN_CHANGED_ROWS")
    return out


def extended(spec):
    require(not set(sk_columns()) & set(spec["numeric"]), "STAGE2_SK_ALREADY_IN_SPEC")
    return {**spec, "numeric": [*spec["numeric"], *sk_columns()]}


def _same_tree(a, b):
    return a.model_to_string() == b.model_to_string()


# ---------------------------------------------------------------- turf
@threadpool_limits.wrap(limits=1)
def turf_tape(output):
    graph = ta.graph
    pins = {}
    manifest = c_read(ta.COMPONENTS)
    rows, _witness, parts = ta._load(manifest, pins)
    features = ta._deployed_checks(parts, pins)
    read = ta.flat.production._doc
    plan = read(ta.LONG / "registration.json", "registration_sha", pins)
    inputs = read(ta.LONG / "inputs.json", "input_sha", pins)
    training = ta.flat.production._table(ta.LONG / "long-rival-training.parquet",
                                         inputs["files"]["long-rival-training.parquet"], pins)
    schedule = graph.v4.train.policy()
    pair = {**schedule, "history_from": {**schedule["history_from"], "flat": plan["candidate_training_start"]}}
    horizon = training.race_date.max()
    folds = {r["anchor"]: r for r in plan["folds"]}
    training_sk = with_sk(training)
    blocks, checks = [], {}
    for anchor in ANCHORS:
        rules = folds[anchor]
        day = dt.date.fromisoformat(anchor)
        learn, tune = graph.v4.train._split(training, "flat", rules, pair, horizon)
        learn_sk, tune_sk = graph.v4.train._split(training_sk, "flat", rules, pair, horizon)
        require(learn[ta.KEYS].equals(learn_sk[ta.KEYS]) and tune[ta.KEYS].equals(tune_sk[ta.KEYS]), "STAGE2_TURF_SPLIT")
        require(learn_sk.race_date.max() < anchor and tune_sk.race_date.max() < anchor, "STAGE2_TURF_AS_OF")
        trunk = {}
        for stream in graph.v2.STREAMS:
            saved_tree, saved_spec = parts[anchor]["trunk"][stream]
            tree, spec = graph.v4.train._fit_flat(learn, tune, plan["architecture"][stream], day)
            require(_same_tree(tree, saved_tree) and spec == saved_spec, f"STAGE2_TURF_REFIT_PARITY {anchor} {stream}")
            trunk[stream] = graph.v4.train._fit_flat(learn_sk, tune_sk, extended(plan["architecture"][stream]), day)
            print(anchor, stream, "turf trunk: parity ok, S+K refit done", flush=True)
        target = rows.loc[rows.race_date.ge(anchor) & rows.race_date.lt(NEXT[anchor])].reset_index(drop=True)
        target_sk = with_sk(target)
        now = ta._arm(target, parts[anchor], parts[anchor], parts[anchor], features)
        cand = ta._arm(target_sk, {"trunk": trunk}, parts[anchor], parts[anchor], features)
        if anchor == "2026-07-01":
            paths = {name: ta.shadow.OUT / name for name in ta.runtime.MODEL_PINS}
            sizes = ta.flat.refinement.odds.sizes_from_ids(target.race_id.to_numpy())
            require(np.array_equal(ta.runtime._forecasts(target, sizes, paths), now["final"]), "STAGE2_TURF_PRODUCTION_PARITY")
        frame = target[[*ta.KEYS, "win", "top2", "top3"]].assign(half=anchor, track="turf")
        for arm, values in (("now", now["final"]), ("cand", cand["final"])):
            frame = frame.assign(**{f"{arm}_{h}": values[:, i] for i, h in enumerate(HEADS)})
        blocks.append(frame)
        checks[anchor] = {"races": int(target.race_id.nunique()), "rows": len(target), "trunk_refit_bitwise": True,
                          "training_rows": len(learn), "calibration_rows": len(tune),
                          "production_blend_bitwise": anchor == "2026-07-01"}
    return _write(output, "turf", pd.concat(blocks, ignore_index=True), checks, pins)


# ---------------------------------------------------------------- dirt
def _dirt_context():
    wf = j4.wf
    import shutil
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="stage2-dirt-register-") as scratch:
        shutil.copy2(j4.ARCHIVE / "registration.json", Path(scratch) / "registration.json")
        _, context, frozen, protocol = wf._register(ArtifactStore(Path(scratch).resolve()))
    plan, eligible, schedule, contract, current_spec, comparisons, pins = context
    report = j4.flat.production._doc(j4.ARCHIVE / "report.json", "report_sha", pins)
    require(report["report_sha"] == j4.ARCHIVE_REPORT_SHA, "STAGE2_DIRT_ARCHIVE")
    archived = {n: j4.flat.production._table(j4.ARCHIVE / n, report["files"][n], pins) for n in ("raw.parquet", "corrected.parquet")}
    windows = {w["anchor"]: w for w in plan["windows"]}
    return plan, eligible, schedule, contract, current_spec, comparisons, pins, protocol, report, archived, windows


@threadpool_limits.wrap(limits=1)
def dirt_tape(output):
    wf = j4.wf
    peer, train, flat, reference = wf.peer, wf.train, wf.flat, wf.reference
    plan, eligible, schedule, contract, current_spec, comparisons, pins, protocol, report, archived, windows = _dirt_context()
    base, through, learning, target, _ = reference._inputs(plan, eligible, schedule, contract, pins)
    names = [*peer.FEATURES, *wf.exact.v20.NEW, *wf.exact.july.AGE]
    raw = archived["raw.parquet"]
    frame = raw[[*j4.KEYS, *j4.LABELS]].assign(**{f"C_{h}": raw[f"{j4.V24}_{h}"] for h in HEADS})
    cand_parts, checks = [], {}
    for anchor in ANCHORS:
        window = windows[anchor]
        fit, components = comparisons[anchor]
        split = train._split(base, "flat", window, schedule, through)
        learned, calibrated = (flat._join(rows, learning, names) for rows in split)
        require(len(learned) == fit["train_rows"] and len(calibrated) == fit["calibration_rows"]
                and learned.race_date.max() == fit["train_last"] and calibrated.race_date.max() == fit["calibration_last"],
                "STAGE2_DIRT_TRAIN_SCOPE")
        day = dt.date.fromisoformat(anchor)
        old = reference._models(components)
        again = peer._fit_components(learned, calibrated, current_spec, day, pins)
        for role, (tree, spec) in again.items():
            require(_same_tree(tree, old[role][0]) and spec == old[role][1], f"STAGE2_DIRT_REFIT_PARITY {anchor} {role}")
        root = peer._fit_components(with_sk(learned), with_sk(calibrated), extended(current_spec), day, pins)
        print(anchor, "dirt root: parity ok, S+K refit done", flush=True)
        rows = with_sk(wf.exact.fitting._rows_for_fold(target, window))
        now, _ = j4._chain(rows, anchor, window, plan, base, learning, through, schedule, comparisons, protocol, report, pins)
        expected = wf.exact.fitting._rows_for_fold(raw, window).reset_index(drop=True)
        cols = [*j4.KEYS, *j4.LABELS, *j4._cols(j4.V24)]
        pd.testing.assert_frame_equal(now[cols].reset_index(drop=True), expected[cols], check_exact=True, check_dtype=False)
        original = reference._models

        def only_root(bundle, _root=root, _components=components, _original=original):
            # The direction specialist is loaded through the same function: replace the root bundle only.
            return _root if bundle is _components else _original(bundle)

        with patch.object(reference, "_models", only_root):
            cand, _ = j4._chain(rows, anchor, window, plan, base, learning, through, schedule, comparisons, protocol, report, pins)
        require(cand[j4.KEYS].equals(now[j4.KEYS]), "STAGE2_DIRT_KEYS")
        cand_parts.append(cand[j4.KEYS].assign(**{f"D_{h}": cand[f"{j4.V24}_{h}"].to_numpy(float) for h in HEADS}))
        checks[anchor] = {"races": int(rows.race_id.nunique()), "rows": len(rows), "root_refit_bitwise": True,
                          "current_chain_bitwise_equal_to_archive": True,
                          "training_rows": len(learned), "calibration_rows": len(calibrated)}
    frame = frame.merge(pd.concat(cand_parts, ignore_index=True), on=j4.KEYS, how="left", validate="one_to_one")
    scored = frame.race_date.ge(ANCHORS[0])
    require(frame.loc[scored, j4._cols("D")].notna().all().all(), "STAGE2_DIRT_COVERAGE")
    for h in HEADS:  # 2025 の行は採点しない。候補も C の値にして 2026 年の補正の係数をそろえる(J4 と同じ)
        frame.loc[~scored, f"D_{h}"] = frame.loc[~scored, f"C_{h}"]
    with patch.object(wf.exact, "ARMS", ("C", "D")), patch.object(wf.exact, "CONTROL", "C"):
        corrected = wf.exact._correct(frame, pins)
    gap = float(np.abs(corrected[j4._cols("C")].to_numpy(float)
                       - archived["corrected.parquet"][j4._cols(j4.V24)].to_numpy(float)).max())
    require(gap <= 1e-12, "STAGE2_DIRT_CORRECTED_PARITY")
    pd.testing.assert_frame_equal(corrected[j4.KEYS].reset_index(drop=True), frame[j4.KEYS].reset_index(drop=True),
                                  check_exact=True, check_dtype=False)
    mask = scored.to_numpy()
    out = frame.loc[mask, [*j4.KEYS, *j4.OUTCOMES]].reset_index(drop=True)
    out["half"] = j4._half(out.race_date)
    out["track"] = "dirt"
    for arm, src in (("now", "C"), ("cand", "D")):
        out = out.assign(**{f"{arm}_{h}": corrected[f"{src}_{h}"].to_numpy(float)[mask] for h in HEADS},
                         **{f"{arm}_raw_{h}": frame[f"{src}_{h}"].to_numpy(float)[mask] for h in HEADS})
    checks["corrected_C_max_abs_gap_to_archive"] = gap
    return _write(output, "dirt", flat._order(out.reset_index(drop=True)), checks, pins)


# ---------------------------------------------------------------- shared
def c_read(path):
    return json.loads(Path(path).read_text())


def _write(output, part, frame, checks, pins):
    values = frame[[f"{a}_{h}" for a in ("now", "cand") for h in HEADS]].to_numpy(float)
    require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
            and set(frame.half) == set(ANCHORS) and not frame.duplicated(ta.KEYS).any(), "STAGE2_TAPE_VALUES")
    store = ArtifactStore(Path(output).resolve())
    path = store.write_parquet(f"{part}-tape.parquet", frame)
    return store.write_json(f"{part}-tape.json", seal({
        "schema": f"stable-base2007-stage2-{part}-tape-v1", "tape_sha256": file_sha(path),
        "sk_columns": sk_columns(), "sk_sources": {g: candidates.JRDB197[g][1] for g in GROUPS},
        "checks": checks, "code": {p: file_sha(ROOT / p) for p in CODE},
        "source_pins": {k: v for k, v in pins.items()}, "scores_computed": False,
    }, "tape_sha"))


def _tape(folder, part):
    folder = Path(folder).resolve()
    receipt = c_read(folder / f"{part}-tape.json")
    require(seal({k: v for k, v in receipt.items() if k != "tape_sha"}, "tape_sha")["tape_sha"] == receipt["tape_sha"]
            and receipt["scores_computed"] is False
            and receipt["tape_sha256"] == file_sha(folder / f"{part}-tape.parquet"), f"STAGE2_TAPE_RECEIPT {part}")
    return pd.read_parquet(folder / f"{part}-tape.parquet"), receipt


def compare(table, interval_level=0.95):
    """cand - now (negative = candidate better), days resampled within each half."""
    table = ta.flat._order(table.reset_index(drop=True))
    losses = ta.Losses(table)
    strata = pd.Series(table.half.to_numpy()[losses.starts]).groupby(losses.race_day).first().sort_index().to_numpy()
    a = table[[f"now_{h}" for h in HEADS]].to_numpy(float)
    b = table[[f"cand_{h}" for h in HEADS]].to_numpy(float)
    require(interval_level == 0.95, "STAGE2_LEVEL")
    return ta.difference(losses, a, b, np.arange(len(losses.days)), strata)


def no_harm(result):
    return "NO_HARM" if all(result[m]["ci95"][0] <= 0 for m in ta.METRICS) else "HARM"


def score(protocol_path, turf_dir, dirt_dir, output, *, ledger=vl.LEDGER, today=None):
    protocol = c_read(protocol_path)
    body = {k: v for k, v in protocol.items() if k != "protocol_sha"}
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is True
            and seal(body, "protocol_sha")["protocol_sha"] == protocol["protocol_sha"], "STAGE2_PROTOCOL_NOT_FROZEN")
    changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
    require(not changed, f"STAGE2_CODE_CHANGED: {changed}")
    turf, turf_receipt = _tape(turf_dir, "turf")
    dirt, dirt_receipt = _tape(dirt_dir, "dirt")
    require(turf_receipt["tape_sha"] == protocol["tapes"]["turf"] and dirt_receipt["tape_sha"] == protocol["tapes"]["dirt"],
            "STAGE2_TAPES_NOT_THE_FROZEN_ONES")
    output = Path(output).resolve()
    require(not output.exists(), "STAGE2_OUTPUT_EXISTS")
    day = (today or dt.date.today()).isoformat()
    entry = {
        "id": "stage2-v24-plus-sk-2026", "recorded": day, "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "confirmation", "question": "stage 2: v24 + S+K in the base trees (plan 1) does not harm 2026 H1/H2",
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1,
        "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "no-harm check on seen halves; registered before scoring",
    }
    vl.register(entry, ledger)
    columns = [*ta.KEYS, "win", "top2", "top3", "half", "track", *[f"{a}_{h}" for a in ("now", "cand") for h in HEADS]]
    both = pd.concat([turf[columns], dirt[columns]], ignore_index=True)
    primary = compare(both)
    verdict = no_harm(primary)
    supporting = {
        "turf": compare(turf[columns]), "dirt": compare(dirt[columns]),
        **{f"half_{a}": compare(both.loc[both.half.eq(a)]) for a in ANCHORS},
        "dirt_before_correction": compare(dirt.drop(columns=[f"{x}_{h}" for x in ("now", "cand") for h in HEADS]).rename(
            columns={f"{x}_raw_{h}": f"{x}_{h}" for x in ("now", "cand") for h in HEADS})[columns]),
    }
    report = seal({"schema": "stable-base2007-stage2-report-v1", "protocol_sha": protocol["protocol_sha"],
                   "verdict": verdict, "primary": primary, "supporting": supporting,
                   "races": {"turf": int(turf.race_id.nunique()), "dirt": int(dirt.race_id.nunique())}}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(entry["id"], "IMPROVES" if verdict == "NO_HARM" and all(primary[m]["ci95"][1] < 0 for m in ta.METRICS)
             else "OTHER" if verdict == "NO_HARM" else "HARM",
             {m: [v["delta"], *v["ci95"]] for m, v in primary.items()},
             f"stage 2 {verdict} (no-harm check; seen period, improvement not claimed)", ledger)
    return report


def draft(turf_dir, dirt_dir, output):
    """The stage-2 protocol, pinned to the built tapes (their checks passed; no score computed)."""
    _, turf = _tape(turf_dir, "turf")
    _, dirt = _tape(dirt_dir, "dirt")
    protocol = {
        "schema": SCHEMA, "frozen": False, "frozen_on": None,
        "stage1_protocol_sha": c_read(ROOT / "docs/validation-ledger/stage1-window-a.json")["protocol_sha"],
        "candidate": "v24 + S+K (87 columns) in the base trees only (plan 1); dirt peer make-up is already in v24",
        "trees_refitted": {"turf": "the 2 trunk streams", "dirt": "the 2 root v21 components"},
        "kept": "v3/v4 layers, category embedding, direction and exposure specialists: same-anchor records",
        "anchors": list(ANCHORS), "scored_until": "2026-11-01",
        "comparison": "candidate - same-anchor v24 (turf M; dirt C after the shared annual correction)",
        "interval": "95%, days resampled within each half (turf_analogue.difference)",
        "verdict": "NO_HARM if all three lower bounds <= 0 (turf and dirt pooled, both halves); else HARM. "
                   "Improvement is recorded but not claimed (seen period)",
        "tapes": {"turf": turf["tape_sha"], "dirt": dirt["tape_sha"]},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }
    Path(output).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol


def freeze(path, today=None):
    protocol = c_read(path)
    require(protocol["schema"] == SCHEMA and protocol["frozen"] is False, "STAGE2_NOT_A_DRAFT")
    protocol = seal({**protocol, "frozen": True, "frozen_on": (today or dt.date.today()).isoformat()}, "protocol_sha")
    Path(path).write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tape")
    t.add_argument("--part", choices=["turf", "dirt"], required=True)
    t.add_argument("--output", required=True)
    for name in ("draft", "score"):
        s = sub.add_parser(name)
        if name == "score":
            s.add_argument("--protocol", required=True)
        s.add_argument("--turf", required=True)
        s.add_argument("--dirt", required=True)
        s.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    a = p.parse_args(argv)
    if a.command == "tape":
        print((turf_tape if a.part == "turf" else dirt_tape)(a.output))
    elif a.command == "draft":
        print(json.dumps(draft(a.turf, a.dirt, a.output)["tapes"]))
    elif a.command == "freeze":
        print(freeze(a.protocol))
    else:
        report = score(a.protocol, a.turf, a.dirt, a.output)
        print(json.dumps({"verdict": report["verdict"], "primary": {
            m: [round(v["delta"], 6), [round(x, 6) for x in v["ci95"]]] for m, v in report["primary"].items()}}))


if __name__ == "__main__":
    main()
