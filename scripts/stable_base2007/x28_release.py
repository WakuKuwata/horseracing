"""228 X28(`jrdb-stable-pl-flat-sk-stage-2027h1-v28`):X27 の画面の値に、着順で学ぶ補正の段を足した版(本番には未結線)。

確認(2012〜18 年 IMPROVES・SEEN)と、画面の値での確認(2026 年 NO_HARM)、利用者の決定(2026-12-20「推奨で作り始める」)による。
本番で使うのは、J8 の配線のパッチを当て、利用者の承認を得て採用記録を書いたあとだけ。

作り:
- 段のモデル:S+K 入りの開発の土台の予測(起点より前だけで学習した値・2011-01〜2026-11-01 の 32 半期)と着順で学ぶ。
  式は `second_stage.fit`。2 回学習して同じファイルになることを確かめてから書く。
- 予測:X27(`x27_release.predict`)をそのまま呼ぶ。その間、X27 が S+K を足した行(芝・ダート)を横から受け取り、
  段の点数を出す。X27 の値・記録は変えない。
- 足し方:X27 の画面の値(v2〜v16 の連鎖の後)に `second_stage.apply`(重み 1 着 1.0・着内 0.8・合計を戻す)。

    live/.venv/bin/python -m scripts.stable_base2007.x28_release prepare --x27 <X27 のフォルダ> --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.x28_release check1 --release <X28 のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import second_stage

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-sk-stage-2027h1-v28"
PARENT_MODEL = "jrdb-stable-pl-flat-sk-2027h1-v27"
SCHEMA = "stable-base2007-x28-v1"
KEYS = ["race_id", "horse_id"]
HEADS = second_stage.HEADS
STAGE_FILE = "stage.txt"
WEIGHTS = {HEADS[0]: 1.0, HEADS[1]: 0.8, HEADS[2]: 0.8}
WEIGHT_RULE = ("best on the earlier scored halves at the displayed level (win 0-1.5, place 0-1.2, step 0.1); "
               "2027h1: both 2026 halves, stages fitted before each half")
EVIDENCE = {
    "confirm-report.json": ROOT / "artifacts/stable-base2007/second-stage/confirm-2012-2018-v1/report.json",
    "display-report.json": ROOT / "artifacts/stable-base2007/second-stage/display-2026-v1/report.json",
}
EVIDENCE_PINS = {
    "confirm_protocol_sha": "6d9ed30a83bae7b9133b9db93eaed979104edeb8f84a02951e245e8e707b6cdb",
    "confirm_verdict": "IMPROVES",
    "display_protocol_sha": "407f52a03600e8540b3783c4b25fdd479db9d0a555001f49d3680ee4814399cb",
    "display_verdict": "NO_HARM",
}
DECISION = {"date": "2026-12-20", "by": "user", "choice": "推奨で作り始める",
            "context": "U1 = A (X27 first, X28 switched in later on a non-race weekday); U2 = weights by the rule "
                       "(1.0 / 0.8 / 0.8); spec 228 §11."}
COMPONENT_POSITION = ("after X27's displayed values (after the v2-v16 chain): win log + w*s, top2/top3 logit + w*s, "
                      "per-race sums restored; X27 itself is unchanged")
CODE = ("scripts/stable_base2007/x28_release.py", "scripts/stable_base2007/second_stage.py")
FIELDS = {
    "schema", "model", "parent_model", "parent_release_sha", "base_release_sha", "valid_window", "files", "stage",
    "columns", "categories",
    "weights", "weight_rule", "material", "evidence", "decision", "component_position",
    "target_market_prices_used", "code_sha", "release_sha",
}


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(folder):
    confirm = c.sealed(c.read(Path(folder) / "confirm-report.json"), "report_sha")
    display = c.sealed(c.read(Path(folder) / "display-report.json"), "report_sha")
    found = {"confirm_protocol_sha": confirm["protocol_sha"], "confirm_verdict": confirm["result"]["verdict"],
             "display_protocol_sha": display["protocol_sha"], "display_verdict": display["verdict"]}
    c.require(found == EVIDENCE_PINS, "X28_EVIDENCE")
    return {**found, "confirm_report_sha": confirm["report_sha"], "display_report_sha": display["report_sha"]}


def _material():
    """The stage's training material and what proves each file was predicted from before its half."""
    from . import second_stage_confirm as confirm
    from . import second_stage_display as display

    files = display._files()
    data, _, receipt = confirm.frame([str(ROOT / f) for f in files])
    proof = []
    for name in files:
        path = ROOT / name
        anchor = path.stem
        report = c.sealed(c.read(next(p for p in path.parents if (p / "report.json").exists()) / "report.json"), "report_sha")
        part = pd.read_parquet(path, columns=["race_date"]).race_date.astype(str)
        later = [a for a in report["anchors"] if a > anchor]
        c.require(anchor in report["anchors"] and part.min() >= anchor and (not later or part.max() < min(later)),
                  f"X28_MATERIAL_NOT_FROM_BEFORE_ITS_HALF: {name}")
        proof.append({"file": name, "sha256": c.file_sha(path), "anchor": anchor, "rows": len(part),
                      "first": part.min(), "last": part.max(), "report_sha": report["report_sha"]})
    c.require(len(data) == sum(p["rows"] for p in proof), "X28_MATERIAL_ROWS")
    return data, confirm.inputs(), proof, receipt["receipt_sha"]


def prepare(output, *, x27_folder):
    output = Path(output).resolve()
    c.require(not output.exists(), "X28_OUTPUT_EXISTS")
    parent = c.sealed(c.read(Path(x27_folder) / "manifest.json"), "release_sha")
    c.require(parent["model"] == PARENT_MODEL, "X28_PARENT")
    data, columns, proof, rows_receipt = _material()
    c.require(set(columns) - set(second_stage.CATEGORIES) <= {*parent["sk_columns"], *data.columns}
              and set(parent["sk_columns"]) <= set(columns), "X28_COLUMNS")
    model = second_stage.fit(data, columns)
    text = model.model_to_string()
    c.require(second_stage.fit(data, columns).model_to_string() == text, "X28_STAGE_NOT_REPRODUCIBLE")
    store = ArtifactStore(output)
    store.write_bytes(STAGE_FILE, text.encode())
    for name, source in EVIDENCE.items():
        store.write_bytes(name, source.read_bytes())
    files = {str(p.relative_to(store.root)): c.file_sha(p) for p in sorted(store.root.rglob("*")) if p.is_file()}
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"],
        "base_release_sha": parent["base_release_sha"], "valid_window": parent["valid_window"], "files": files,
        "stage": {"rounds": second_stage.ROUNDS, "params": second_stage.PARAMS, "trees": model.num_trees(),
                  "sha256": hashlib.sha256(text.encode()).hexdigest()},
        "columns": columns, "categories": dict(zip(second_stage.CATEGORIES, model.pandas_categorical, strict=True)),
        "weights": WEIGHTS, "weight_rule": WEIGHT_RULE,
        "material": {"files": proof, "rows": len(data), "halves": len(proof), "first": proof[0]["first"],
                     "last": max(p["last"] for p in proof), "rows_receipt_sha": rows_receipt,
                     "races_with_one_winner": int(data.win.groupby(data.race_id).sum().eq(1).sum())},
        "evidence": _evidence(store.root), "decision": DECISION, "component_position": COMPONENT_POSITION,
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    path = store.write_json("manifest.json", record)
    load(output, parent=parent)
    return path


def load(folder, *, parent=None, selected=None):
    """Verify an X28 folder (and that it stands on `parent`, an X27 record); return (record, model)."""
    folder = Path(folder).resolve()
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    on_disk = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} - {"manifest.json"}
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and record["parent_model"] == PARENT_MODEL
        and (selected is None or selected["release_sha"] == record["release_sha"])
        and (parent is None or (parent["model"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"]
                                and parent["base_release_sha"] == record["base_release_sha"]
                                and parent["valid_window"] == record["valid_window"]))
        and on_disk == set(record["files"])
        and all(c.file_sha(folder / name) == digest for name, digest in record["files"].items())
        and record["files"][STAGE_FILE] == record["stage"]["sha256"]
        and record["stage"]["rounds"] == second_stage.ROUNDS and record["stage"]["params"] == second_stage.PARAMS
        and len(record["columns"]) == 156 and len(set(record["columns"])) == 156
        and record["weights"] == WEIGHTS and record["weight_rule"] == WEIGHT_RULE
        and record["evidence"] == _evidence(folder) and record["decision"] == DECISION
        and record["component_position"] == COMPONENT_POSITION
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "X28_RELEASE_BINDING",
    )
    model = lgb.Booster(model_file=str(folder / STAGE_FILE))
    c.require(model.num_trees() == record["stage"]["trees"]
              and dict(zip(second_stage.CATEGORIES, model.pandas_categorical, strict=True)) == record["categories"],
              "X28_STAGE_FILE")
    return record, model


# ---------------------------------------------------------------- serving
@contextlib.contextmanager
def capture(frames):
    """Inside: every frame X27 joins S+K onto (the turf card, the dirt rows) is also appended to `frames`."""
    from . import x27_release

    original = x27_release.join_sk

    def join_sk(frame, sk):
        out = original(frame, sk)
        frames.append(out)
        return out

    with patch.object(x27_release, "join_sk", join_sk):
        yield


def stage_scores(record, model, frames):
    """The stage's score for every runner X27 predicted, from the rows X27 gave its trees."""
    c.require(frames and all(set(record["columns"]) <= set(f.columns) and set(KEYS) <= set(f.columns) for f in frames),
              "X28_STAGE_INPUT_COLUMNS")
    rows = pd.concat([f[[*KEYS, *record["columns"]]] for f in frames], ignore_index=True)
    rows = rows.astype({k: "string" for k in KEYS})
    c.require(not rows.duplicated(KEYS).any(), "X28_STAGE_INPUT_DUPLICATE")
    score, unseen = second_stage.scores(model, rows, record["columns"])
    out = rows[KEYS].assign(stage_score=score.to_numpy())
    proof = {"runners": len(out), "races": int(out.race_id.nunique()), "frames": len(frames),
             "unseen_category_share": unseen,
             "inputs_sha": hashlib.sha256(pd.util.hash_pandas_object(
                 second_stage.matrix(rows, record["columns"]).astype({n: "string" for n in second_stage.CATEGORIES}),
                 index=False).to_numpy().tobytes()).hexdigest(),
             "scores_sha": hashlib.sha256(np.ascontiguousarray(out.stage_score.to_numpy()).tobytes()).hexdigest()}
    return out, proof


def predict(folder, release, *args, parent_record, **kwargs):
    """X27's own prediction (unchanged), plus the stage's scores for the same runners.

    `args`/`kwargs` go to `x27_release.predict` as they are. Returns (values, x27 proof, scores, stage proof)."""
    from . import x27_release

    record, model = load(folder, parent=parent_record, selected=release)
    frames = []
    with capture(frames):
        values, proof = x27_release.predict(*args, **kwargs)
    c.require(proof["release_sha"] == record["parent_release_sha"], "X28_PARENT_RELEASE")
    scores, stage_proof = stage_scores(record, model, frames)
    return values, proof, scores, c.seal({**stage_proof, "release_sha": record["release_sha"],
                                          "parent_foundation_sha": proof["foundation_sha"],
                                          "weights": record["weights"], "target_market_prices_used": False},
                                         "stage_sha")


def displayed(record, parent_values, scores):
    """X28's values from X27's displayed values (KEYS + the three heads, flat runners) and the stage's scores."""
    c.require(set(KEYS) | set(HEADS) <= set(parent_values.columns), "X28_PARENT_VALUES")
    left = parent_values[KEYS].astype("string").reset_index(drop=True)
    joined = left.merge(scores.astype({k: "string" for k in KEYS}), on=KEYS, how="left", validate="one_to_one")
    c.require(joined.stage_score.notna().all() and len(scores) == len(parent_values), "X28_RUNNERS_DIFFER_FROM_PARENT")
    score = joined.stage_score - joined.stage_score.groupby(joined.race_id).transform("mean")
    values = parent_values[[*KEYS, *HEADS]].reset_index(drop=True)
    out, stats = second_stage.apply(values.assign(race_id=left.race_id), score.to_numpy(), record["weights"])
    out.index = parent_values.index
    return out, stats


def _race_inputs_sha(rows, columns):
    return hashlib.sha256(pd.util.hash_pandas_object(
        second_stage.matrix(rows, columns).astype({n: "string" for n in second_stage.CATEGORIES}),
        index=False).to_numpy().tobytes()).hexdigest()


def publish(root, selected, parent_activation, day, cutoff, frames, *, clock, folder, parent_folder):
    """Write X28 for every race X27 has a forecast for and X28 has none (create-once). X27's files are only read.

    1. The stage's scores of the rows X27 predicted in this run are recorded per race first (`stage/<race>.json`,
       create-once: the same race scored again must give the same record).
    2. Every race with an X27 forecast and no X28 forecast gets one from X27's written values and its recorded score,
       so a run that stopped between the two steps is completed by the next run.
    Returns the number of races written."""
    from horseracing_eval import stable_forecast as serving

    parent_record = c.sealed(c.read(Path(parent_folder) / "manifest.json"), "release_sha")
    record, model = load(folder, parent=parent_record, selected=selected)
    c.require(parent_activation["model_version"] == PARENT_MODEL
              and parent_activation["release_sha"] == record["parent_release_sha"]
              and record["valid_window"][0] <= day.isoformat() < record["valid_window"][1], "X28_PUBLISH_BINDING")
    directory = serving.artifact_root(root) / day.isoformat() / MODEL
    parent_directory = serving.artifact_root(root) / day.isoformat() / PARENT_MODEL
    store = ArtifactStore(directory)
    if frames:
        scores, run_proof = stage_scores(record, model, frames)
        rows = pd.concat([f[[*KEYS, *record["columns"]]] for f in frames], ignore_index=True)
        for race_id, mine in scores.groupby("race_id", sort=False):
            store.write_json(f"stage/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": cutoff.isoformat(),
                "release_sha": record["release_sha"],
                "inputs_sha": _race_inputs_sha(rows.loc[mine.index], record["columns"]),
                "horses": [{"horse_id": h, "stage_score": float(s)}
                           for h, s in zip(mine.horse_id, mine.stage_score, strict=True)],
            }, "stage_record_sha"))
        run = c.seal({**run_proof, "release_sha": record["release_sha"], "input_as_of": cutoff.isoformat()}, "run_sha")
        store.write_json(f"stage-runs/{run['run_sha']}.json", run)
    written, missing, proofs = 0, [], {}
    for source in sorted(parent_directory.glob("*.json")) if parent_directory.is_dir() else ():
        race_id = source.stem
        target = serving.forecast_path(root, day, race_id, model=MODEL)
        if target.exists():
            continue
        computed = clock()
        value = serving.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"],
                  "X28_PARENT_FORECAST_BINDING")
        if not (directory / "stage" / f"{race_id}.json").exists():
            missing.append(race_id)
            continue
        stage = c.sealed(c.read(directory / "stage" / f"{race_id}.json"), "stage_record_sha")
        c.require(stage["race_id"] == race_id and stage["release_sha"] == record["release_sha"]
                  and stage["input_as_of"] == value["input_as_of"]
                  and sorted(h["horse_id"] for h in stage["horses"]) == sorted(h["horse_id"] for h in value["horses"]),
                  "X28_STAGE_RECORD_DIFFERS_FROM_PARENT")
        field = pd.DataFrame(value["horses"]).assign(race_id=race_id)
        scores = pd.DataFrame(stage["horses"]).assign(race_id=race_id)
        out, stats = displayed(record, field, scores)
        inputs = proofs.get(value["input_sha"])
        if inputs is None:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = proofs[value["input_sha"]] = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"},
                "release_sha": record["release_sha"], "parent_model": PARENT_MODEL,
                "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "second_stage": {"release_sha": record["release_sha"], "stage_sha256": record["stage"]["sha256"],
                                 "weights": record["weights"], "scores": "stage/<race_id>.json"},
                "target_market_prices_used": False,
            }, "input_sha")
            store.write_json(f"inputs/{inputs['input_sha']}.json", inputs)
        horses = [{**row, **{h: float(out.loc[i, h]) for h in HEADS}} for i, row in enumerate(value["horses"])]
        new = c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"},
                      "model_version": MODEL, "release_sha": record["release_sha"], "input_sha": inputs["input_sha"],
                      "computed_at": computed.isoformat(), "horses": horses}, "forecast_sha")
        serving.validate_forecast(new, day, race_id, now=computed)
        store.write_json(f"applied/{race_id}.json", c.seal({
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"],
            "stage_record_sha": stage["stage_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]),
        }, "applied_sha"))
        store.write_json(f"{race_id}.json", new)
        written += 1
    c.require(not missing, "X28_STAGE_RECORD_MISSING")  # a bare code: the scheduler shows only those
    return written


def publish_through(publish_parent, root, selected, parent_activation, day, cutoff, *, clock, folder, parent_folder):
    """The generator's entry (J8): run X27's own publication (which writes v16 and then X27), then X28 on top."""
    frames = []
    with capture(frames):
        result = publish_parent()
    try:
        written = publish(root, selected, parent_activation, day, cutoff, frames, clock=clock, folder=folder,
                          parent_folder=parent_folder)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # e.g. a LightGBM error: the scheduler only expects the kinds above
        raise RuntimeError(f"X28_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "parent_races_written": result["races_written"]}


# ---------------------------------------------------------------- 照合 1
def check1(folder):
    """The release's own functions rebuild the frozen 2026 displayed-level check (before the sums are restored)."""
    from . import second_stage_display as display

    record, _ = load(folder)
    data, columns, _, _ = _material()
    c.require(columns == record["columns"], "X28_CHECK1_COLUMNS")
    table, _ = display.tapes()
    report = c.sealed(c.read(EVIDENCE["display-report.json"]), "report_sha")
    frozen = pd.read_parquet(EVIDENCE["display-report.json"].parent / "cand-plus-stage.parquet")
    c.require(frozen[display.KEEP].reset_index(drop=True).equals(table[display.KEEP].reset_index(drop=True)),
              "X28_CHECK1_TAPE_ORDER")
    key = display._key(table)
    half = table.half.astype(str).str[:7]
    values = pd.DataFrame({"race_id": table.race_id.astype(str), **{h: table[f"cand_{h}"].to_numpy(float) for h in HEADS}})
    rebuilt = pd.DataFrame(index=table.index, columns=list(HEADS), dtype=float)
    production = rebuilt.copy()
    kept = 0
    for target in display.TARGETS:
        model = second_stage.fit(data.loc[data.half.lt(target)], columns)
        rows = data.loc[data.half.eq(target)]
        score, _ = second_stage.scores(model, rows, columns)
        by_key = dict(zip(display._key(rows), score, strict=True))
        hit = half.eq(target).to_numpy()
        s = key[hit].map(by_key).to_numpy(float)
        c.require(np.isfinite(s).all(), "X28_CHECK1_ROWS")
        verified = {h: report["weights"]["cand"][h][target] for h in HEADS}
        rebuilt.loc[hit], _ = second_stage.apply(values.loc[hit], s, verified, keep_sums=False)
        production.loc[hit], stats = second_stage.apply(values.loc[hit], s, record["weights"])
        kept += stats["races_kept_as_parent"]
    gap = {h: float(np.abs(rebuilt[h].to_numpy() - frozen[f"cand_{h}"].to_numpy()).max()) for h in HEADS}
    sums = {h: [float(x) for x in production[h].groupby(values.race_id).sum().agg(["min", "max"])] for h in HEADS}
    c.require(max(gap.values()) <= 1e-12, f"X28_CHECK1_VALUES: {gap}")
    return {"rows": len(table), "races": int(values.race_id.nunique()), "max_gap_to_frozen_report": gap,
            "production_form": {"sums": sums, "races_kept_as_parent": kept,
                                "order_ok": bool((production[HEADS[0]] <= production[HEADS[1]] + 1e-12).all()
                                                 and (production[HEADS[1]] <= production[HEADS[2]] + 1e-12).all())}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--x27", required=True)
    a.add_argument("--output", required=True)
    sub.add_parser("check1").add_argument("--release", required=True)
    args = p.parse_args(argv)
    if args.command == "prepare":
        record = c.read(prepare(args.output, x27_folder=args.x27))
        print(json.dumps({"release_sha": record["release_sha"], "stage": record["stage"]["sha256"],
                          "material": {k: v for k, v in record["material"].items() if k != "files"}}))
    else:
        print(json.dumps(check1(args.release)))


if __name__ == "__main__":
    main()
