"""平地 v38(`jrdb-stable-pl-flat-past-gap-v38`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v36 までを今のまま書いてから、書かれた v36 の予測を読み、過去の「市場と予測の食い違い」の 4 列の重みつきの和を足して別の版として書く。
  足し方は v36 の文章の点数と同じ関数(formula)。順序が崩れるレースは v36 の値のまま。
- 過去の成績が読めない朝は、v36 の値のまま v38 として書く(理由を残す)。
- それ以外の失敗では v36 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`。v34〜v36 の失敗もこれで埋まる)。
- 登録は v29〜v36 と同じ半期ごとの置き場。親の v36 の版を名指しする。当日のオッズは使わない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_text_stage import bundle as comments

from . import gaps

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-past-gap-v38"
PARENT_MODEL, BASE_MODEL = comments.MODEL, comments.BASE_MODEL
ABOVE = (*comments.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-carry-stage-v1"
EVIDENCE_FILE, RUNS_FILE, PREDICTED_FILE = "confirm-report.json", "gaps.parquet", "forecasts.parquet"
EVIDENCE_SHA = "f2cdf52f3049f3c810ac185610f09991bac556bc7892ad0246403569c7016059"
FILES = {EVIDENCE_FILE, RUNS_FILE, PREDICTED_FILE}
# Fixed before the confirmation and scored once (docs/validation-ledger/market-carry-confirm-2012-2018-2026.json).
WEIGHTS = {"win": [0.10972331141410634, 0.11280180636083494, 0.3267132731320442, 0.36007961625290064],
           "top3": [0.08107510092378029, 0.10495737145337064, 0.22431350741549913, 0.3589255031845217]}
RULE = {"columns": gaps.COLUMNS, "lag_days": gaps.LAG_DAYS, "window_days": gaps.WINDOW, "shrink": gaps.SHRINK, "runs": gaps.RUNS}
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "weights", "rule",
          "runs_through", "forecasts_through", "material_sha", "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_carry_stage/{n}.py" for n in ("__init__", "gaps", "bundle")) + (
    "scripts/stable_text_stage/bundle.py", "scripts/stable_text_stage/text.py", "scripts/stable_text_stage/formula.py",
    "scripts/stable_base2007/second_stage.py")


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES", "CARRY_STAGE_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, material, parent):
    """One half-year's bundle on `parent` (the v36 record of that half). `material`: the folder `release material` wrote."""
    output, material = Path(output).resolve(), Path(material).resolve()
    made = c.sealed(c.read(material / "material.json"), "material_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL
              and all(c.file_sha(material / n) == sha for n, sha in made["files"].items()), "CARRY_STAGE_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (material / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "weights": WEIGHTS, "rule": RULE,
        "runs_through": made["runs_through"], "forecasts_through": made["forecasts_through"], "material_sha": made["material_sha"],
        "evidence_sha": _evidence(output / EVIDENCE_FILE), "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, runs, forecasts before v33)."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["weights"] == WEIGHTS and record["rule"] == RULE
        and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "CARRY_STAGE_BINDING",
    )
    runs, predicted = pd.read_parquet(folder / RUNS_FILE), pd.read_parquet(folder / PREDICTED_FILE)
    c.require(list(runs) == gaps.FIELDS and runs.day.max() == pd.Timestamp(record["runs_through"]) and np.isfinite(runs.gap).all()
              and list(predicted) == gaps.PREDICTED and predicted.day.min() > runs.day.max()
              and predicted.day.max() == pd.Timestamp(record["forecasts_through"])
              and not predicted.duplicated(["race_id", "horse_id"]).any(), "CARRY_STAGE_RUNS")
    return record, runs, predicted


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
def sources(record, runs, predicted, day, cutoff):
    """Every past run usable on `day`, the days left out and the files read. Never raises for a bad file:
    then `reason` says why nothing is moved that day."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=gaps.LAG_DAYS)
    try:
        new, missing, files = gaps.recent(ROOT, after, until, cutoff, predicted)
        table = pd.concat([runs, new], ignore_index=True) if len(new) else runs
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"runs": runs, "missing": {}, "files": [], "reason": c.safe_reason(error)}
    return {"runs": table, "missing": missing, "files": files, "reason": None}


def race_carry(found, people, day):
    """One race: each runner's four columns and what they add (0 where nothing is known), or why the race is not moved."""
    ids = people.horse_id.tolist()
    if found["reason"]:
        return {"reason": found["reason"], "horses": [{"horse_id": h, "runs": [], "win": 0.0, "top3": 0.0} for h in ids]}
    values, days = gaps.columns(people.reset_index(drop=True), day, found["runs"])
    x = values.fillna(0.0)
    add = {k: x.to_numpy() @ np.array(w) for k, w in WEIGHTS.items()}
    return {"reason": None, "horses": [
        {"horse_id": h, "jockey_id": str(people.jockey_id.iloc[i]), "trainer_id": str(people.trainer_id.iloc[i]), "runs": days[i],
         **{k: None if np.isnan(values.at[i, k]) else float(values.at[i, k]) for k in gaps.COLUMNS}, **{k: float(add[k][i]) for k in add}}
        for i, h in enumerate(ids)]}


def displayed(now, mine):
    """One race: the horses of the version below and the carry record -> the horses to write (v36's own adding function, weight 1)."""
    return comments.displayed(1.0, now, mine)


def publish(root, active, parent, day, rows, *, clock):
    """Write v38 for every race that has a v36 forecast and no v38 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day (the jockey and trainer of every runner)."""
    folder = s.carry_stage_path(root, day, "manifest").parent
    record, runs, predicted = load(folder, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "CARRY_STAGE_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    cards = rows[["race_id", "horse_id", "jockey_id", "trainer_id"]].astype(str)
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in sorted((base / PARENT_MODEL).glob("*.json")):
        race_id, computed = source.stem, clock()
        if s.forecast_path(root, day, race_id, model=MODEL).exists():
            continue
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        applied = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"]
                  and applied["forecast_sha"] == value["forecast_sha"], "CARRY_STAGE_PARENT_FORECAST")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        if as_of not in found:
            found[as_of] = sources(record, runs, predicted, day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"carry/{race_id}.json")
        if not path.exists():
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id")
            c.require(people.index.is_unique and sorted(people.index) == sorted(ids), "CARRY_STAGE_CARDS")
            store.write_json(f"carry/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                **race_carry(found[as_of], people.loc[ids].reset_index(), day)}, "carry_record_sha"))
        mine = c.sealed(c.read(path), "carry_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of,
                  "CARRY_STAGE_RECORD")
        horses, stats = displayed(value["horses"], mine)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "carry_stage": {"runs": record["files"][RUNS_FILE], "forecasts": record["files"][PREDICTED_FILE],
                                "runs_through": record["runs_through"], "weights": record["weights"], "past_days": found[as_of]["files"],
                                "missing_days": {d.isoformat(): why for d, why in sorted(found[as_of]["missing"].items())},
                                "reason": found[as_of]["reason"], "columns": "carry/<race_id>.json"},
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
            "carry_record_sha": mine["carry_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]), "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v36's own publication first (unchanged), then v38 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"CARRY_STAGE_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "text_races_written": result["races_written"]}
