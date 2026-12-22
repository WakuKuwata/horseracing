"""平地 v35(`jrdb-stable-pl-flat-place-stage-v35`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v34 までを今のまま書いてから、v34 と同じ行(v34 が木に渡した 156 列)に専用の段を当て、2 着以内・3 着以内だけを替える。
  1 着・馬の並び・締切・発走時刻は v34 の予測のまま。v34 の計算は変えない(段の行を横から受け取るだけ)。
- 失敗しても v34 以下の予測は残り、次の実行が残りを埋める。v33 までは書けていて段だけが欠けているとき、次の実行は
  1 回目と同じ締切・同じ資料で行を作り直す(`waiting`・`retry_cutoff`。v34 の段の失敗もこれで埋まる)。点数は、行が v34 の段の記録と同じ(inputs_sha)ときだけ使う。
- 登録は v29〜v34 と同じ半期ごとの置き場。親の v34 の版を名指しする。当日のオッズは使わない。
"""

from __future__ import annotations

import contextlib
import datetime as dt
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage, x28_release
from scripts.stable_rollover2027 import stage_release

from . import formula

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-place-stage-v35"
PARENT_MODEL, BASE_MODEL = stage_release.MODEL, stage_release.PARENT_MODEL
SCHEMA = "stable-place-stage-v1"
KEYS, HEADS, PLACE = ["race_id", "horse_id"], formula.HEADS, formula.PLACE
MODELS = {label: f"{label}.txt" for label in PLACE}
EVIDENCE_FILE = "registered-report.json"
EVIDENCE_SHA = "046b98d6618a8a7e686ee9bdb2fc9d3c3e7994b9c446d5dd287b5e8a9bb4eca4"
MIX = {label: {"a": 0.2, "b": 1.0} for label in PLACE}  # fixed in development (docs/validation-ledger/place-stage-registered-…)
FILES = {*MODELS.values(), EVIDENCE_FILE}
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files",
          "columns", "mix", "trained_through", "fit_sha", "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_place_stage/{n}.py" for n in ("__init__", "formula", "bundle")) + (
    "scripts/stable_rollover2027/stage_release.py", "scripts/stable_base2007/second_stage.py",
    "scripts/stable_base2007/x28_release.py")


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "ADDS", "PLACE_STAGE_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, fitted, parent):
    """One half-year's bundle on `parent` (the v34 record of that half). `fitted`: the folder `release fit` wrote."""
    output, fitted = Path(output).resolve(), Path(fitted).resolve()
    fit = c.sealed(c.read(fitted / "fit.json"), "fit_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL and fit["columns"] == parent["columns"]
              and all(c.file_sha(fitted / n) == sha for n, sha in fit["files"].items()), "PLACE_STAGE_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (fitted / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"],
        "base_release_sha": parent["base_release_sha"], "files": {n: c.file_sha(output / n) for n in sorted(FILES)},
        "columns": fit["columns"], "mix": MIX, "trained_through": fit["material"]["last"], "fit_sha": fit["fit_sha"],
        "evidence_sha": _evidence(output / EVIDENCE_FILE), "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, {label: model})."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and dt.date.fromisoformat(record["trained_through"]) <= day - dt.timedelta(days=8)
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and len(record["columns"]) == len(set(record["columns"])) == 156
        and not set(record["columns"]) & set(stage_release.x27_release.sk_serving.SAME_RACE_ODDS)
        and record["mix"] == MIX and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "PLACE_STAGE_BINDING",
    )
    return record, {label: lgb.Booster(model_file=str(folder / name)) for label, name in MODELS.items()}


# ---------------------------------------------------------------- a morning whose stage failed
def waiting(root, day, now):
    """Races that have v33 but not every stage above it that serves the day: {race: v33's input_as_of}. Usually empty."""
    active = s.release_for(root, day, now=now)
    models = {PARENT_MODEL: (PARENT_MODEL,), MODEL: (PARENT_MODEL, MODEL)}.get(active and active["model_version"], ())
    out = {}
    for path in sorted((s.artifact_root(root) / day.isoformat() / BASE_MODEL).glob("*.json")) if models else ():
        if all(s.forecast_path(root, day, path.stem, model=m).exists() for m in models):
            continue
        value = s.read_forecast(path, day, path.stem, now=now)
        if now < dt.datetime.fromisoformat(value["post_at"]):
            out[path.stem] = value["input_as_of"]
    return out


def retry_cutoff(root, day, cutoff, now):
    """The first run's cutoff when a stage is still missing on its forecasts, so the next run computes the same rows
    from the same sources. Otherwise `cutoff`."""
    stamps = set(waiting(root, day, now).values())
    first = dt.datetime.fromisoformat(stamps.pop()) if len(stamps) == 1 else cutoff
    return min(first, cutoff)


# ---------------------------------------------------------------- serving
@contextlib.contextmanager
def capture(seen):
    """Inside: the rows v34 scores (with its 156 columns) are kept in `seen`; v34's result is untouched."""
    original = stage_release.scores

    def kept(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out[1].copy())
        return out

    with patch.object(stage_release, "scores", kept):
        yield


def race_scores(record, models, rows):
    """{race: {"inputs_sha", "horses": [{horse_id, top2, top3}]}} from the captured rows."""
    c.require(set(record["columns"]) <= set(rows.columns), "PLACE_STAGE_COLUMNS")
    rows = rows.astype({k: "string" for k in KEYS}).reset_index(drop=True)
    c.require(not rows.duplicated(KEYS).any(), "PLACE_STAGE_ROWS")
    values = pd.DataFrame({label: second_stage.scores(m, rows, record["columns"])[0] for label, m in models.items()})
    return {str(race): {"inputs_sha": x28_release._race_inputs_sha(mine, record["columns"]),
                        "horses": [{"horse_id": str(h), **{k: float(v) for k, v in values.loc[i].items()}}
                                   for i, h in mine.horse_id.items()]}
            for race, mine in rows.groupby("race_id", sort=False)}


def displayed(record, base, now, stage, place):
    """One race: v33's and v34's horses, v34's stage record and this one's scores -> the horses to write."""
    ids = [h["horse_id"] for h in now]
    c.require([h["horse_id"] for h in base] == ids and len(set(ids)) == len(ids), "PLACE_STAGE_FIELD")
    win = pd.Series({h["horse_id"]: h["stage_score"] for h in stage}).reindex(ids)
    own = pd.DataFrame(place).set_index("horse_id").reindex(ids)
    c.require(len(stage) == len(place) == len(ids) and win.notna().all() and own.notna().all().all(), "PLACE_STAGE_RUNNERS")
    centre = win.groupby(["race"] * len(win)).transform("mean")  # the same arithmetic as v34's `displayed`
    out, stats = formula.apply(pd.DataFrame(base).assign(race_id="race"), pd.DataFrame(now),
                               {"win": win - centre, **{k: own[k] for k in PLACE}}, record["mix"])
    return [{**row, **{h: float(out.loc[i, h]) for h in HEADS}} for i, row in enumerate(now)], stats


def publish(root, active, parent, day, seen, *, clock):
    """Write v35 for every race that has a v34 forecast and no v35 one (create-once; the files below are only read)."""
    folder = s.place_stage_path(root, day, "manifest").parent
    record, models = load(folder, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "PLACE_STAGE_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    store, fresh = ArtifactStore(base / MODEL), {}
    for rows in seen:
        fresh |= race_scores(record, models, rows)
    written, missing, proofs = 0, [], {}
    for source in sorted((base / PARENT_MODEL).glob("*.json")):
        race_id, computed = source.stem, clock()
        if s.forecast_path(root, day, race_id, model=MODEL).exists():
            continue
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        below = s.read_forecast(base / BASE_MODEL / f"{race_id}.json", day, race_id, now=computed)
        applied = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        stage = c.sealed(c.read(source.parent / "stage" / f"{race_id}.json"), "stage_record_sha")
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"]
                  and applied["forecast_sha"] == value["forecast_sha"]
                  and applied["parent_forecast_sha"] == below["forecast_sha"]
                  and applied["stage_record_sha"] == stage["stage_record_sha"], "PLACE_STAGE_PARENT_FORECAST")
        path = store.path(f"place/{race_id}.json")
        if not path.exists():
            mine = fresh.get(race_id)
            if mine is None or mine["inputs_sha"] != stage["inputs_sha"]:
                missing.append(race_id)  # not the rows v34 was made from: never mixed
                continue
            store.write_json(f"place/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": value["input_as_of"],
                "release_sha": record["release_sha"], **mine}, "place_record_sha"))
        place = c.sealed(c.read(path), "place_record_sha")
        c.require(place["race_id"] == race_id and place["release_sha"] == record["release_sha"]
                  and place["inputs_sha"] == stage["inputs_sha"], "PLACE_STAGE_RECORD")
        horses, stats = displayed(record, below["horses"], value["horses"], stage["horses"], place["horses"])
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"],
                "parent_input_sha": raw["input_sha"],
                "place_stage": {"models": {k: record["files"][n] for k, n in MODELS.items()}, "mix": record["mix"],
                                "scores": "place/<race_id>.json"},
                "target_market_prices_used": False,
            }, "input_sha")
            store.write_json(f"inputs/{inputs['input_sha']}.json", inputs)
            proofs[value["input_sha"]] = inputs["input_sha"]
        new = c.seal({
            **{k: v for k, v in value.items() if k != "forecast_sha"}, "model_version": MODEL,
            "release_sha": record["release_sha"], "input_sha": proofs[value["input_sha"]],
            "computed_at": computed.isoformat(), "horses": horses,
        }, "forecast_sha")
        s.validate_forecast(new, day, race_id, now=computed)
        store.write_json(f"{race_id}.json", new)
        store.write_json(f"applied/{race_id}.json", c.seal({
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"],
            "base_forecast_sha": below["forecast_sha"], "stage_record_sha": stage["stage_record_sha"],
            "place_record_sha": place["place_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]),
        }, "applied_sha"))
        written += 1
    c.require(not missing, "PLACE_STAGE_RECORD_MISSING")
    return written


def publish_through(publish_parent, root, active, parent, day, *, clock):
    """The generator's entry: v34's own publication first (unchanged), then v35 on top of what it wrote."""
    seen = []
    with capture(seen):
        result = publish_parent()
    try:
        written = publish(root, active, parent, day, seen, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # e.g. a LightGBM error: the scheduler only expects the kinds above
        raise RuntimeError(f"PLACE_STAGE_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "stage_races_written": result["races_written"]}
