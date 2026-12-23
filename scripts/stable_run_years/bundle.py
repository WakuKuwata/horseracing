"""平地 v44(`jrdb-stable-pl-flat-run-years-v44`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 中身・近さ・足し方・土台(v36 の値)は v42 とまったく同じ。違うのは、2012〜25 年で学び直した係数と木(400 本まで)だけ。
  だから一式には係数・木・根拠だけを入れ、過去走の表・平均のもと・予測の表は、親の v42 の一式から読む(親の版を名指しする)。
- v42 までを今のまま書いてから v44 を書く。順序が崩れるレース、過去走が読めない朝は v42 の値のまま(理由を残す)。
- それ以外の失敗では v42 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。当日のオッズは使わない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import lightgbm as lgb
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_run_pool import bundle as pool
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import bundle as deep
from scripts.stable_run_reading import reading

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-run-years-v44"
PARENT_MODEL, CARRY_MODEL, UNDER_MODEL, BASE_MODEL = deep.MODEL, deep.CARRY_MODEL, deep.UNDER_MODEL, deep.BASE_MODEL  # v42, v38, v36, v33
ABOVE = (*deep.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-run-years-stage-v1"
EVIDENCE_FILE, MODEL_FILE, TREES = deep.EVIDENCE_FILE, deep.MODEL_FILE, deep.TREES
FILES = {EVIDENCE_FILE, MODEL_FILE, *TREES.values()}
EVIDENCE_SHA = "8dfb22f5a2a0cfbf9b2cdc229bd287a517d129fc33ff3ffa1c47fa464a83997c"
# The coefficients and trees fixed before the confirmation (docs/validation-ledger/run-years-confirm-2026.json), on v42's own scale.
# model.json names the two tree files by their content.
MODEL_SHA = "d285c6f5a54a55f9faeeb0298ffe224863ae6c5bda1d9ffaf1a3e71e757ebde5"
BIND = pool.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "under_release_sha", "base_release_sha", "files", "rule",
          "material_sha", "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_run_years/{n}.py" for n in ("__init__", "bundle")) + deep.CODE


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES", "RUN_YEARS_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, material, parent):
    """One half-year's bundle on `parent` (the v42 record of that half). `material`: the folder `release material` wrote."""
    output, material = Path(output).resolve(), Path(material).resolve()
    made = c.sealed(c.read(material / "material.json"), "material_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL and set(made["files"]) == FILES
              and all(c.file_sha(material / n) == sha for n, sha in made["files"].items()), "RUN_YEARS_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (material / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "under_release_sha": parent["under_release_sha"],
        "base_release_sha": parent["base_release_sha"], "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "rule": deep.RULE,
        "material_sha": made["material_sha"], "evidence_sha": _evidence(output / EVIDENCE_FILE), "target_market_prices_used": False,
        "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, {model, boosters})."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["files"][MODEL_FILE] == MODEL_SHA and record["rule"] == deep.RULE
        and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "RUN_YEARS_BINDING",
    )
    model = c.read(folder / MODEL_FILE)
    size = runs.CARRY + runs.HEADS * (len(runs.CONTEXT) + 1 + len(reading.ITEMS))
    c.require(all(len(model["weights"][k]) == size and model["trees"][k] == record["files"][TREES[k]] for k in reading.KINDS)
              and set(model["scale"]) == set(reading.ITEMS), "RUN_YEARS_MODEL")
    boosters = {k: lgb.Booster(model_file=str(folder / TREES[k])) for k in reading.KINDS}
    c.require(all(b.num_feature() == len(reading.ITEMS) + len(runs.CONTEXT) + len(reading.TODAY) for b in boosters.values()), "RUN_YEARS_TREES")
    return record, {"model": model, "boosters": boosters}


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
def publish(root, active, parent, day, rows, *, clock):
    """Write v44 for every race that has a v42 forecast and no v44 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day."""
    record, own = load(s.run_years_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "RUN_YEARS_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    if not todo:
        return 0
    tables, past = deep.load(s.run_reading_path(root, day, "manifest").parent, parent, day)  # v42's runs, cells and forecasts
    cards = rows[["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id")})
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        under = s.read_forecast(base / UNDER_MODEL / source.name, day, race_id, now=computed)
        applied = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        read = c.sealed(c.read(source.parent / "past" / f"{race_id}.json"), "past_record_sha")
        gaps = c.sealed(c.read(base / CARRY_MODEL / "carry" / f"{race_id}.json"), "carry_record_sha")
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"]
                  and under["release_sha"] == record["under_release_sha"] and applied["forecast_sha"] == value["forecast_sha"]
                  and applied["under_forecast_sha"] == under["forecast_sha"] and applied["past_record_sha"] == read["past_record_sha"]
                  and read["carry_record_sha"] == gaps["carry_record_sha"]
                  and under["input_as_of"] == value["input_as_of"], "RUN_YEARS_PARENT_FORECAST")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        if as_of not in found:
            found[as_of] = deep.sources(tables, past, set(cards.horse_id), day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"past/{race_id}.json")
        if not path.exists():
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id")
            c.require(people.index.is_unique and sorted(people.index) == sorted(ids), "RUN_YEARS_CARDS")
            store.write_json(f"past/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                "carry_record_sha": gaps["carry_record_sha"],
                **deep.race_note(found[as_of], people.loc[ids].reset_index(), gaps, day, own)}, "past_record_sha"))
        mine = c.sealed(c.read(path), "past_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of
                  and mine["carry_record_sha"] == gaps["carry_record_sha"]
                  and (mine["reason"] or read["reason"] or [h["runs"] for h in mine["horses"]] == [h["runs"] for h in read["horses"]]), "RUN_YEARS_RECORD")
        horses, stats = pool.displayed(under["horses"], value["horses"], mine)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "run_years_stage": {"model": record["files"][MODEL_FILE], "past_days": found[as_of]["files"],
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
    """The generator's entry: v42's own publication first (unchanged), then v44 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"RUN_YEARS_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "run_reading_races_written": result["races_written"]}
