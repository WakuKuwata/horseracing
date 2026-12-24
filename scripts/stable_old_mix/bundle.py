"""平地 v54(`jrdb-stable-pl-flat-old-mix-v54`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 親は v50。v44 の 3 つの確率に、v50 の 2 つの点数と、前夜に計算した旧 6 モデル平均(night.py)を、確認の前に固定した重みで一度に足し直す(old.py)。
- 点数は v50 が書いた封印済みの記録を使い、解き直さない。朝は旧モデルを動かさない(前夜の記録を読むだけ)。当日のオッズは使わない。
- v50 までを今のまま書いてから v54 を書く。前夜の記録が無い朝・合わないレース・順序が崩れるレースは v50 の値のまま(理由を残す)。
- それ以外の失敗では v50 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_people_stage import bundle as below

from . import old

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-old-mix-v54"
PARENT_MODEL, FORM_MODEL, BASE_MODEL = below.MODEL, below.FORM_MODEL, below.BASE_MODEL  # v50, v44, v33
ABOVE = (*below.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-old-mix-v1"
EVIDENCE_FILE = "evidence.json"
FILES = {EVIDENCE_FILE}
EVIDENCE_SHA = "3694a50926bc84456d1f96848ea01aaa7f5179094d458c8dedd13c73ac16844d"
# Fixed before the confirmation (docs/validation-ledger/old-mix-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# [what multiplies v44's own log or logit, v48's score, v50's score, the old models' log chance]
WEIGHTS = {"win": [-0.22957924972327948, -0.22510295082807508, 0.5002080919031847, 0.1841518164231583], "top3": [-0.2157677256412269, -0.25760245584162467, 0.5997477504887483, 0.16444251654839087]}
RULE = {"form": "v44's log(win) and logit(top2), logit(top3) moved by own scale, both scores of v50 and the old models' log chance, sums kept",
        "weights": WEIGHTS, "models": old.MODELS_SHA, "otherwise": "parent"}
BIND = below.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = (*(f"scripts/stable_old_mix/{n}.py" for n in ("__init__", "old", "bundle")), *below.CODE)


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES"
              and report["weights"]["mix"] == [*WEIGHTS.values()], "OLD_MIX_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, evidence, parent):
    """One half-year's bundle on `parent` (the v50 record of that half). `evidence`: the confirmation's report."""
    output = Path(output).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "OLD_MIX_PREPARE")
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
        "OLD_MIX_BINDING",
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
    """Write v54 for every race that has a v50 forecast and no v54 one (create-once; the files below are only read)."""
    record = load(s.old_mix_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "OLD_MIX_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        first = s.read_forecast(s.forecast_path(root, day, race_id, model=FORM_MODEL), day, race_id, now=computed)
        note = c.sealed(c.read(source.parent / "people" / f"{race_id}.json"), "people_record_sha")
        moved = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        as_of = value["input_as_of"]
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == note["release_sha"] == record["parent_release_sha"]
                  and first["model_version"] == FORM_MODEL and first["input_as_of"] == note["input_as_of"] == as_of and note["race_id"] == race_id
                  and moved["forecast_sha"] == value["forecast_sha"] and moved["form_forecast_sha"] == first["forecast_sha"]
                  and moved["people_record_sha"] == note["people_record_sha"], "OLD_MIX_PARENT_FORECAST")
        if as_of not in found:
            found[as_of] = old.source(day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"mix/{race_id}.json")
        if not path.exists():
            store.write_json(f"mix/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                "people_record_sha": note["people_record_sha"], **old.race_note(found[as_of], race_id, value["horses"])}, "mix_record_sha"))
        mine = c.sealed(c.read(path), "mix_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of
                  and mine["people_record_sha"] == note["people_record_sha"], "OLD_MIX_RECORD")
        horses, kept = old.displayed(value["horses"], first["horses"], note, mine, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "old_mix_stage": {"files": found[as_of]["files"], "reason": found[as_of]["reason"], "scores": "mix/<race_id>.json"},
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
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"], "form_forecast_sha": first["forecast_sha"],
            "mix_record_sha": mine["mix_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": old.reason(note, mine),
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, *, clock):
    """The generator's entry: v50's own publication first (unchanged), then v54 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"OLD_MIX_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "people_races_written": result["races_written"]}
