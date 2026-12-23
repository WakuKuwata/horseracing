"""平地 v46(`jrdb-stable-pl-flat-market-miss-v46`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v44 の 1 着に、前夜に作られた補正の値(miss.py)を、確認の前に固定した重みで足す。着内は v44 と同じ。
- v44 までを今のまま書いてから v46 を書く。補正の値が無い朝・合わないレース・順序が崩れるレースは v44 の値のまま(理由を残す)。
- それ以外の失敗では v44 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。新しい取得も学習もない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_run_years import bundle as years

from . import miss

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-market-miss-v46"
PARENT_MODEL, BASE_MODEL = years.MODEL, years.BASE_MODEL  # v44, v33
ABOVE = (*years.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-market-miss-stage-v1"
EVIDENCE_FILE = "evidence.json"
FILES = {EVIDENCE_FILE}
EVIDENCE_SHA = "92eb1c31aa283d3d4cdfd8541befc600a5630759809a3c01722eb60fbe7b0dc6"
# Fixed before the confirmation (docs/validation-ledger/market-miss-confirm-2012-2018-2026.json); the evidence carries the same two numbers.
WEIGHTS = {"power": 0.943376896294367, "score": 0.27559158321922034}
RULE = {"form": "winner ~ parent_winner^power * exp(score * f), sum kept; top 2 and top 3 stay", **WEIGHTS,
        "f": miss.VERSION, "columns_sha": miss.COLUMNS_SHA, "limit": miss.LIMIT, "otherwise": "parent"}
BIND = years.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_market_miss/{n}.py" for n in ("__init__", "miss", "bundle")) + years.CODE


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES" and report["weights"]["mix"] == [*WEIGHTS.values()],
              "MARKET_MISS_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, evidence, parent):
    """One half-year's bundle on `parent` (the v44 record of that half). `evidence`: the confirmation's report."""
    output = Path(output).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "MARKET_MISS_PREPARE")
    store = ArtifactStore(output)
    store.write_bytes(EVIDENCE_FILE, Path(evidence).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "rule": RULE, "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return the record."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["rule"] == RULE and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "MARKET_MISS_BINDING",
    )
    return record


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
def publish(root, active, parent, day, *, clock):
    """Write v46 for every race that has a v44 forecast and no v46 one (create-once; the files below are only read)."""
    record = load(s.market_miss_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "MARKET_MISS_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"], "MARKET_MISS_PARENT_FORECAST")
        as_of = value["input_as_of"]
        if as_of not in found:
            found[as_of] = miss.source(day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"miss/{race_id}.json")
        if not path.exists():
            store.write_json(f"miss/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                **miss.race_note(found[as_of], race_id, value["horses"])}, "miss_record_sha"))
        mine = c.sealed(c.read(path), "miss_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of, "MARKET_MISS_RECORD")
        horses, kept = miss.displayed(value["horses"], mine, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "market_miss_stage": {"files": found[as_of]["files"], "reason": found[as_of]["reason"], "scores": "miss/<race_id>.json"},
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
            "miss_record_sha": mine["miss_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, *, clock):
    """The generator's entry: v44's own publication first (unchanged), then v46 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"MARKET_MISS_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "run_years_races_written": result["races_written"]}
