"""v37(`jrdb-stable-pl-flat-body-weight-v37`)の一式と計算。朝の版(v29〜v36)の一覧には入らず、別の置き場に書く。

確認で固定した形(docs/validation-ledger/body-weight-confirm-2012-2018-2026.json):
v33 の値 → 1 着の段と着内の段(入力は v35 と同じ 156 列+体重 12 列で学び直したもの)→ 過去走の文章の点数(v36 の記録のまま)。
足し方は v34・v35・v36 の本番の関数をそのまま使う。順序が崩れるレースは一つ前の値に戻す(本番と同じ扱い)。オッズは使わない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage, x28_release
from scripts.stable_place_stage import bundle as place
from scripts.stable_text_stage import bundle as comments

from . import weight

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-body-weight-v37"
PARENT_MODEL, STAGE_MODEL, BASE_MODEL = comments.MODEL, comments.STAGE_MODEL, comments.BASE_MODEL
SCHEMA = "stable-weight-stage-v1"
HEADS = second_stage.HEADS
MODELS = {"win": "win.txt", "top2": "top2.txt", "top3": "top3.txt"}
RUNS_FILE, EVIDENCE_FILE = "runs.parquet", "confirm-report.json"
EVIDENCE_SHA = "389702cf071c1b803820eefe88e246ae5893e02f2d90991a48344c0297db8f05"
FILES = {*MODELS.values(), RUNS_FILE, EVIDENCE_FILE}
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "files", "columns", "weights", "mix",
          "text_weight", "runs_through", "trained_through", "fit_sha", "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_weight_stage/{n}.py" for n in ("__init__", "weight", "bundle")) + (
    "scripts/stable_text_stage/formula.py", "scripts/stable_text_stage/text.py", "scripts/stable_text_stage/bundle.py",
    "scripts/stable_place_stage/formula.py", "scripts/stable_place_stage/bundle.py", "scripts/stable_base2007/second_stage.py",
    "scripts/stable_base2007/x28_release.py")


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES", "WEIGHT_STAGE_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, fitted, parent):
    """One half-year's bundle on `parent` (the v36 record of that half). `fitted`: the folder `release fit` wrote."""
    output, fitted = Path(output).resolve(), Path(fitted).resolve()
    fit = c.sealed(c.read(fitted / "fit.json"), "fit_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL
              and all(c.file_sha(fitted / n) == sha for n, sha in fit["files"].items()), "WEIGHT_STAGE_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (fitted / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"],
        "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "columns": fit["columns"], "weights": x28_release.WEIGHTS,
        "mix": place.MIX, "text_weight": comments.WEIGHT, "runs_through": fit["runs"]["through"],
        "trained_through": fit["material"]["last"], "fit_sha": fit["fit_sha"], "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1), parent["release_sha"])
    return record


def load(folder, day, parent_release_sha):
    """Verify one half's bundle for `day`; it only ever stands on the v36 record it names. Returns (record, folder)."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and record["parent_model"] == PARENT_MODEL and record["parent_release_sha"] == parent_release_sha
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and dt.date.fromisoformat(record["trained_through"]) <= day - dt.timedelta(days=8)
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and len(record["columns"]) == len(set(record["columns"])) == 168 and record["columns"][-12:] == weight.COLUMNS
        and record["weights"] == x28_release.WEIGHTS and record["mix"] == place.MIX and record["text_weight"] == comments.WEIGHT
        and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "WEIGHT_STAGE_BINDING",
    )
    return record, folder


def boosters(folder):
    return {label: lgb.Booster(model_file=str(Path(folder) / name)) for label, name in MODELS.items()}


def scores(record, models, rows):
    """{label: score per row}. `rows`: whole races with race_id, horse_id and the 168 columns."""
    c.require(set(record["columns"]) <= set(rows.columns) and not rows.duplicated(["race_id", "horse_id"]).any(), "WEIGHT_STAGE_ROWS")
    return {label: second_stage.scores(m, rows, record["columns"])[0] for label, m in models.items()}


def displayed(record, base, score, note):
    """One race. `base`: v33's horses; `score`: {horse_id: {win, top2, top3}}; `note`: v36's text record -> the horses to write."""
    frame, ids = pd.DataFrame(base).assign(race_id="race"), [h["horse_id"] for h in base]
    c.require(sorted(score) == sorted(ids) and len(set(ids)) == len(ids), "WEIGHT_STAGE_RUNNERS")
    stage = pd.DataFrame({"race_id": "race", "horse_id": ids, "stage_score": [score[h]["win"] for h in ids]})
    first, kept_win = x28_release.displayed(record, frame, stage)
    now = [{**row, **{h: float(first.loc[i, h]) for h in HEADS}} for i, row in enumerate(base)]
    own = [{"horse_id": h, "top2": score[h]["top2"], "top3": score[h]["top3"]} for h in ids]
    second, kept_place = place.displayed(record, base, now, stage.to_dict("records"), own)
    out, kept_text = comments.displayed(record["text_weight"], second, note)
    return out, {"win": kept_win["races_kept_as_parent"], "place": kept_place["races_kept_as_parent"], "text": kept_text["races_kept_as_parent"]}
