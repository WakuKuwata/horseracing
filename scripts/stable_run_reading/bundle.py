"""平地 v42(`jrdb-stable-pl-flat-run-reading-v42`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v40 までを今のまま書いてから、過去走の読み方を深くした版を書く。測ったとおり、土台は **v36 の値**で、そこに
  「v38 の食い違いの 4 列(封印済みの記録)× 新しい重み + 40 項目の足し算の点数 + 木の点数」を 1 回で足す
  (4 列の重みと足し算の係数は同時に学び直したもの。v38・v40 の重みとは別)。
- 足し方は v36・v38・v40 と同じ関数(formula)。順序が崩れるレース、過去走が読めない朝は v40 の値のまま(理由を残す)。
- それ以外の失敗では v40 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
- 登録は v29〜v40 と同じ半期ごとの置き場。親の v40 の版を名指しする。当日のオッズは使わない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_run_pool import bundle as pool
from scripts.stable_run_pool import runs

from . import reading

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-run-reading-v42"
PARENT_MODEL, CARRY_MODEL, UNDER_MODEL, BASE_MODEL = pool.MODEL, pool.PARENT_MODEL, pool.UNDER_MODEL, pool.BASE_MODEL  # v40, v38, v36, v33
ABOVE = (*pool.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-run-reading-stage-v1"
EVIDENCE_FILE, RUNS_FILE, CELLS_FILE, PREDICTED_FILE, MODEL_FILE = "confirm-report.json", "runs.parquet", "cells.parquet", "forecasts.parquet", "model.json"
TREES = {k: f"trees-{k}.txt" for k in reading.KINDS}
FILES = {EVIDENCE_FILE, RUNS_FILE, CELLS_FILE, PREDICTED_FILE, MODEL_FILE, *TREES.values()}
EVIDENCE_SHA = "cd4deaa472ef5dcae26a1334f0187a1f3373cd3da8dd0b2ea99e10c8b6b12514"
# The coefficients and trees fixed before the confirmation (docs/validation-ledger/run-deep-confirm-2012-2018-2026.json) and the items' scale.
# model.json names the two tree files by their content.
MODEL_SHA = "7b103f4518939569879d46a03395e043e78a8e98689afb092ebb0404421d0f9c"
RULE = {"runs": runs.RUNS, "heads": runs.HEADS, "lag_days": runs.LAG_DAYS, "clip": runs.CLIP, "items": reading.ITEMS, "context": runs.CONTEXT,
        "today": reading.TODAY, "rival_shrink": reading.SHRINK, "carry_columns": pool.RULE["carry_columns"]}
BIND = pool.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "under_release_sha", "base_release_sha", "files", "rule",
          "runs_through", "forecasts_through", "material_sha", "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_run_reading/{n}.py" for n in ("__init__", "reading", "bundle")) + pool.CODE


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES" and report["arm"] == "both", "RUN_READING_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, material, parent):
    """One half-year's bundle on `parent` (the v40 record of that half). `material`: the folder `release material` wrote."""
    output, material = Path(output).resolve(), Path(material).resolve()
    made = c.sealed(c.read(material / "material.json"), "material_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL
              and all(c.file_sha(material / n) == sha for n, sha in made["files"].items()), "RUN_READING_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (material / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "under_release_sha": parent["under_release_sha"],
        "base_release_sha": parent["base_release_sha"], "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "rule": RULE,
        "runs_through": made["runs_through"], "forecasts_through": made["forecasts_through"], "material_sha": made["material_sha"],
        "evidence_sha": _evidence(output / EVIDENCE_FILE), "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, {model, boosters, runs, cells, forecasts})."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["files"][MODEL_FILE] == MODEL_SHA and record["rule"] == RULE
        and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "RUN_READING_BINDING",
    )
    model = c.read(folder / MODEL_FILE)
    table, cells, predicted = (pd.read_parquet(folder / n) for n in (RUNS_FILE, CELLS_FILE, PREDICTED_FILE))
    size = runs.CARRY + runs.HEADS * (len(runs.CONTEXT) + 1 + len(reading.ITEMS))
    c.require(all(len(model["weights"][k]) == size and model["trees"][k] in (None, record["files"][TREES[k]]) for k in reading.KINDS)
              and set(model["scale"]) == set(reading.ITEMS)
              and list(table) == reading.FIELDS and table.day.max() == pd.Timestamp(record["runs_through"])
              and list(cells) == reading.CELLS and not cells.duplicated(reading.CELL).any()
              and list(predicted) == runs.PREDICTED and predicted.day.min() > table.day.max()
              and predicted.day.max() == pd.Timestamp(record["forecasts_through"])
              and not predicted.duplicated(["race_id", "horse_id"]).any(), "RUN_READING_RUNS")
    boosters = {k: None if model["trees"][k] is None else lgb.Booster(model_file=str(folder / TREES[k])) for k in reading.KINDS}
    c.require(all(b is None or b.num_feature() == len(reading.ITEMS) + len(runs.CONTEXT) + len(reading.TODAY) for b in boosters.values()), "RUN_READING_TREES")
    return record, {"model": model, "boosters": boosters, "runs": table, "cells": cells, "forecasts": predicted}


# ---------------------------------------------------------------- a morning whose stage failed
def waiting(root, day, now):
    """Races that have v33 but not every version above it that serves the day: {race: v33's input_as_of}. Usually empty."""
    active = s.release_for(root, day, now=now)
    version = active and active["model_version"]
    models = ABOVE[:ABOVE.index(version) + 1] if version in ABOVE else ()
    out = {}
    for path in sorted((s.artifact_root(root) / day.isoformat() / BASE_MODEL).glob("*.json")) if models else ():
        if all(s.forecast_path(root, day, path.stem, model=m).exists() for m in models):
            continue
        value = s.read_forecast(path, day, path.stem, now=now)
        if now < dt.datetime.fromisoformat(value["post_at"]):
            out[path.stem] = value["input_as_of"]
    return out


def retry_cutoff(root, day, cutoff, now):
    """The first run's cutoff when a version is still missing on its forecasts, so the next run computes the same rows
    from the same sources. Otherwise `cutoff`."""
    stamps = set(waiting(root, day, now).values())
    first = dt.datetime.fromisoformat(stamps.pop()) if len(stamps) == 1 else cutoff
    return min(first, cutoff)


# ---------------------------------------------------------------- serving
def sources(record, own, horses, day, cutoff):
    """The past runs of `horses` usable on `day`, the days lacking something and the files read. Never raises for a bad file:
    then `reason` says why nothing is moved that day."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=runs.LAG_DAYS)
    try:
        new, missing, files = reading.recent(ROOT, after, until, cutoff, own["forecasts"], own["cells"])
        table = reading.typed(pd.concat([own["runs"], new], ignore_index=True)) if len(new) else own["runs"]
        past = reading.Followers(table).past(horses, day)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"past": None, "missing": {}, "files": [], "reason": c.safe_reason(error)}
    return {"past": past, "missing": missing, "files": files, "reason": None}


def race_note(found, people, gaps, day, own):
    """One race: what each runner's past adds (`win`, `top3`), or why the race stays at v40.
    `people`: the runners' cards (horse, jockey, IDM, distance, track); `gaps`: v38's carry record of the race."""
    ids = people.horse_id.tolist()
    reason = found["reason"] or gaps["reason"]
    if reason:
        return {"reason": reason, "horses": [{"horse_id": h, "runs": [], "win": 0.0, "top3": 0.0} for h in ids]}
    race = {"track_code": int(people.track_code.iloc[0]), "distance": float(people.distance.iloc[0]), "venue": people.race_id.iloc[0][4:6],
            "level": float(people.idm.astype(float).mean()), "size": len(people)}
    c.require(people[["track_code", "distance", "race_id"]].drop_duplicates().shape[0] == 1 and race["track_code"] in (1, 2), "RUN_READING_RACE")
    carried = {h["horse_id"]: h for h in gaps["horses"]}
    x = np.array([[carried[h][k] or 0.0 for k in RULE["carry_columns"]] for h in ids])
    added, trees, days = reading.race_scores(people[["horse_id", "jockey_id"]], race, day, found["past"], own["model"], own["boosters"])
    carry = {k: x @ np.asarray(own["model"]["weights"][k][:runs.CARRY]) for k in reading.KINDS}
    return {"reason": None, "race": race, "horses": [
        {"horse_id": h, "jockey_id": str(people.jockey_id.iloc[i]), "runs": days[i], **{f"added_{k}": float(v[i]) for k, v in added.items()},
         **{f"trees_{k}": float(v[i]) for k, v in trees.items()},
         **{k: float(carry[k][i] + added[k][i] + trees[k][i]) for k in reading.KINDS}} for i, h in enumerate(ids)]}


def publish(root, active, parent, day, rows, *, clock):
    """Write v42 for every race that has a v40 forecast and no v42 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day."""
    folder = s.run_reading_path(root, day, "manifest").parent
    record, own = load(folder, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "RUN_READING_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    cards = rows[["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id")})
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in sorted((base / PARENT_MODEL).glob("*.json")):
        race_id, computed = source.stem, clock()
        if s.forecast_path(root, day, race_id, model=MODEL).exists():
            continue
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        under = s.read_forecast(base / UNDER_MODEL / source.name, day, race_id, now=computed)
        applied = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        pooled = c.sealed(c.read(source.parent / "past" / f"{race_id}.json"), "past_record_sha")
        gaps = c.sealed(c.read(base / CARRY_MODEL / "carry" / f"{race_id}.json"), "carry_record_sha")
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"]
                  and under["release_sha"] == record["under_release_sha"] and applied["forecast_sha"] == value["forecast_sha"]
                  and applied["under_forecast_sha"] == under["forecast_sha"] and applied["past_record_sha"] == pooled["past_record_sha"]
                  and pooled["carry_record_sha"] == gaps["carry_record_sha"]
                  and under["input_as_of"] == value["input_as_of"], "RUN_READING_PARENT_FORECAST")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        if as_of not in found:
            found[as_of] = sources(record, own, set(cards.horse_id), day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"past/{race_id}.json")
        if not path.exists():
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id")
            c.require(people.index.is_unique and sorted(people.index) == sorted(ids), "RUN_READING_CARDS")
            store.write_json(f"past/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                "carry_record_sha": gaps["carry_record_sha"],
                **race_note(found[as_of], people.loc[ids].reset_index(), gaps, day, own)}, "past_record_sha"))
        mine = c.sealed(c.read(path), "past_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of
                  and mine["carry_record_sha"] == gaps["carry_record_sha"], "RUN_READING_RECORD")
        horses, stats = pool.displayed(under["horses"], value["horses"], mine)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "run_reading_stage": {**{k: record["files"][f] for k, f in (("runs", RUNS_FILE), ("cells", CELLS_FILE), ("forecasts", PREDICTED_FILE), ("model", MODEL_FILE))},
                                   "runs_through": record["runs_through"], "past_days": found[as_of]["files"],
                                   "missing_days": {d.isoformat(): why for d, why in sorted(found[as_of]["missing"].items())},
                                   "reason": found[as_of]["reason"], "scores": "past/<race_id>.json"},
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
            "under_forecast_sha": under["forecast_sha"], "past_record_sha": mine["past_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]), "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v40's own publication first (unchanged), then v42 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"RUN_READING_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "run_pool_races_written": result["races_written"]}
