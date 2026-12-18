"""224 X27 の木 4 本(2026-07 起点・S+K 入り)を作って保存する(本番には触らない)。

第 2 段(`stage2.py`)の候補の 7 月の半期と同じ学習を、7 月の起点だけもう一度行い、木をファイルに書く。
- 芝:`all_rival_and_pace`・`both_rival_sources` の 2 本。
- ダート:根 v21 の `control`・`decisive_result_weight` の 2 本。
照合(書く前):S+K を足さずに学び直すと、本番の置き場の木と同じバイトになること。
照合 2(書いた後):書いた木をファイルから読み直して第 2 段の候補の値を計算し直すと、
凍結した第 2 段の帳票(7 月の半期)とビット一致すること。

    live/.venv/bin/python -m scripts.stable_base2007.x27_trees turf --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.x27_trees dirt --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import j4_extension as j4
from scripts.stable_rollover221 import turf_analogue as ta

from . import candidates, stage2
from .build import require

ROOT = stage2.ROOT
ANCHOR = "2026-07-01"
HEADS = stage2.HEADS
TAPES = {"turf": ROOT / "artifacts/stable-base2007/stage2/turf-v1",
         "dirt": ROOT / "artifacts/stable-base2007/stage2/dirt-v1"}
CODE = ("scripts/stable_base2007/x27_trees.py", *stage2.CODE)


def _write_model(store, folder, tree, spec):
    paths = (store.write_bytes(f"{folder}/model.txt", tree.model_to_string().encode()),
             store.write_json(f"{folder}/model-inputs.json", spec))
    return {str(p.relative_to(store.root)): file_sha(p) for p in paths}


def _read_model(folder):
    folder = Path(folder)
    return lgb.Booster(model_file=str(folder / "model.txt")), json.loads((folder / "model-inputs.json").read_text())


def _same_bytes(tree, spec, folder):
    folder = Path(folder)
    return (tree.model_to_string().encode() == (folder / "model.txt").read_bytes()
            and canonical_json(spec) + b"\n" == (folder / "model-inputs.json").read_bytes())


def _tape_half(part):
    tape, receipt = stage2._tape(TAPES[part], part)
    return tape.loc[tape.half.eq(ANCHOR)].reset_index(drop=True), receipt


# ---------------------------------------------------------------- turf
@threadpool_limits.wrap(limits=1)
def turf_trees(output):
    graph = ta.graph
    pins = {}
    manifest = stage2.c_read(ta.COMPONENTS)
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
    rules = {r["anchor"]: r for r in plan["folds"]}[ANCHOR]
    day = dt.date.fromisoformat(ANCHOR)
    learn, tune = graph.v4.train._split(training, "flat", rules, pair, horizon)
    learn_sk, tune_sk = graph.v4.train._split(stage2.with_sk(training), "flat", rules, pair, horizon)
    require(learn[ta.KEYS].equals(learn_sk[ta.KEYS]) and tune[ta.KEYS].equals(tune_sk[ta.KEYS]), "X27_TURF_SPLIT")
    require(learn_sk.race_date.max() < ANCHOR and tune_sk.race_date.max() < ANCHOR, "X27_TURF_AS_OF")
    deployed = routes.flat_annual_release_path(ROOT).parent / "turf"
    store = ArtifactStore(Path(output).resolve())
    files, checks = {}, {}
    for stream in graph.v2.STREAMS:
        prefix = f"{graph.CANDIDATE}/{stream}"
        saved_tree, saved_spec = parts[ANCHOR]["trunk"][stream]
        tree, spec = graph.v4.train._fit_flat(learn, tune, plan["architecture"][stream], day)
        require(stage2._same_tree(tree, saved_tree) and spec == saved_spec and _same_bytes(tree, spec, deployed / prefix),
                f"X27_TURF_REFIT_PARITY {stream}")
        sk_tree, sk_spec = graph.v4.train._fit_flat(learn_sk, tune_sk, stage2.extended(plan["architecture"][stream]), day)
        files.update(_write_model(store, f"turf/{prefix}", sk_tree, sk_spec))
        checks[stream] = {"refit_without_sk_equals_deployed_bytes": True, "trees": sk_tree.num_trees(),
                          "features": len(sk_tree.feature_name())}
        print(stream, "turf: parity ok, S+K tree written", flush=True)
    loaded = {s: _read_model(store.root / f"turf/{graph.CANDIDATE}/{s}") for s in graph.v2.STREAMS}
    target = rows.loc[rows.race_date.ge(ANCHOR) & rows.race_date.lt(stage2.NEXT[ANCHOR])].reset_index(drop=True)
    cand = ta._arm(stage2.with_sk(target), {"trunk": loaded}, parts[ANCHOR], parts[ANCHOR], features)["final"]
    tape, receipt = _tape_half("turf")
    require(tape[ta.KEYS].equals(target[ta.KEYS]), "X27_TURF_TAPE_KEYS")
    require(all(np.array_equal(cand[:, i], tape[f"cand_{h}"].to_numpy(float)) for i, h in enumerate(HEADS)),
            "X27_TURF_TAPE_PARITY")
    checks["reloaded_equals_stage2_tape"] = {"rows": len(tape), "races": int(tape.race_id.nunique()), "bitwise": True}
    return _receipt(store, "turf", files, checks, receipt, pins,
                    {"training_rows": len(learn), "calibration_rows": len(tune)})


# ---------------------------------------------------------------- dirt
@threadpool_limits.wrap(limits=1)
def dirt_trees(output):
    wf = j4.wf
    peer, train, flat, reference = wf.peer, wf.train, wf.flat, wf.reference
    plan, eligible, schedule, contract, current_spec, comparisons, pins, protocol, report, _archived, windows = \
        stage2._dirt_context()
    base, through, learning, target, _ = reference._inputs(plan, eligible, schedule, contract, pins)
    names = [*peer.FEATURES, *wf.exact.v20.NEW, *wf.exact.july.AGE]
    window = windows[ANCHOR]
    fit, components = comparisons[ANCHOR]
    learned, calibrated = (flat._join(r, learning, names) for r in train._split(base, "flat", window, schedule, through))
    require(len(learned) == fit["train_rows"] and len(calibrated) == fit["calibration_rows"], "X27_DIRT_TRAIN_SCOPE")
    day = dt.date.fromisoformat(ANCHOR)
    old = reference._models(components)
    again = peer._fit_components(learned, calibrated, current_spec, day, pins)
    deployed = routes.flat_ukc_age_release_path(ROOT).parent / "dirt"
    for role, (tree, spec) in again.items():
        require(stage2._same_tree(tree, old[role][0]) and spec == old[role][1] and _same_bytes(tree, spec, deployed / role),
                f"X27_DIRT_REFIT_PARITY {role}")
    root = peer._fit_components(stage2.with_sk(learned), stage2.with_sk(calibrated),
                                stage2.extended(current_spec), day, pins)
    store = ArtifactStore(Path(output).resolve())
    files, checks = {}, {}
    for role, (tree, spec) in root.items():
        files.update(_write_model(store, f"dirt/{role}", tree, spec))
        checks[role] = {"refit_without_sk_equals_deployed_bytes": True, "trees": tree.num_trees(),
                        "features": len(tree.feature_name())}
    print("dirt: parity ok, S+K roots written", flush=True)
    loaded = {role: _read_model(store.root / f"dirt/{role}") for role in root}
    rows = stage2.with_sk(wf.exact.fitting._rows_for_fold(target, window))
    original = reference._models

    def only_root(bundle, _components=components, _original=original):
        return loaded if bundle is _components else _original(bundle)

    with patch.object(reference, "_models", only_root):
        cand, _ = j4._chain(rows, ANCHOR, window, plan, base, learning, through, schedule, comparisons, protocol,
                            report, pins)
    tape, receipt = _tape_half("dirt")
    got = cand[j4.KEYS].assign(**{h: cand[f"{j4.V24}_{h}"].to_numpy(float) for h in HEADS})
    got = got.merge(tape[[*j4.KEYS, *(f"cand_raw_{h}" for h in HEADS)]], on=j4.KEYS, how="inner", validate="one_to_one")
    require(len(got) == len(tape), "X27_DIRT_TAPE_KEYS")
    require(all(np.array_equal(got[h].to_numpy(float), got[f"cand_raw_{h}"].to_numpy(float)) for h in HEADS),
            "X27_DIRT_TAPE_PARITY")
    checks["reloaded_equals_stage2_tape"] = {"rows": len(tape), "races": int(tape.race_id.nunique()), "bitwise": True}
    return _receipt(store, "dirt", files, checks, receipt, pins,
                    {"training_rows": len(learned), "calibration_rows": len(calibrated)})


# ---------------------------------------------------------------- shared
def _receipt(store, part, files, checks, tape_receipt, pins, scope):
    return store.write_json(f"{part}-trees.json", seal({
        "schema": f"stable-base2007-x27-{part}-trees-v1", "anchor": ANCHOR, "files": files, "checks": checks,
        "scope": scope, "sk_columns": stage2.sk_columns(),
        "sk_sources": {g: candidates.JRDB197[g][1] for g in stage2.GROUPS},
        "stage2_tape_sha": tape_receipt["tape_sha"], "code": {p: file_sha(ROOT / p) for p in CODE},
        "source_pins": dict(pins), "serving_changed": False,
    }, "trees_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("turf", "dirt"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print({"turf": turf_trees, "dirt": dirt_trees}[args.part](args.output), flush=True)


if __name__ == "__main__":
    main()
