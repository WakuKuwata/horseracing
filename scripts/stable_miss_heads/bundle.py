"""平地 v58(`jrdb-stable-pl-flat-miss-heads-v58`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 親は v56。v44 の 3 つの確率に、v50 の 2 つの点数・旧モデル・ネットの点数と、前夜に作られた補正の値 f(specs/242)を、確認の前に固定した重みで
  一度に足し直す(heads.py)。
- 点数は v50・v54・v56 が書いた封印済みの記録を使い、計算し直さない。新しい取得も学習もない。当日のオッズは使わない。
- v56 までを今のまま書いてから v58 を書く。補正の値が無い朝・合わないレース・順序が崩れるレースは v56 の値のまま(理由を残す)。
- それ以外の失敗では v56 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_market_miss import miss
from scripts.stable_race_net import bundle as below

from . import heads

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-miss-heads-v58"
PARENT_MODEL, MIX_MODEL, PEOPLE_MODEL, FORM_MODEL, BASE_MODEL = below.MODEL, below.PARENT_MODEL, below.PEOPLE_MODEL, below.FORM_MODEL, below.BASE_MODEL  # v56, v54, v50, v44, v33
ABOVE = (*below.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-miss-heads-v2"
EVIDENCE_FILE = "evidence.json"
FILES = {EVIDENCE_FILE}
EVIDENCE_SHA = "64a848f134f3059c4580e4f765b547dadc21424a36a81d0afa54587609a931a1"
# Fixed before the confirmation (docs/validation-ledger/race-net-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# net: [v44's own log or logit, v48's score, v50's score, f, the old models' log chance, the net's score]. runs (no old models): the first four.
# alone (nobody has run in the period): [v44's own log or logit, f].
WEIGHTS = {"net": {"win": [-0.7845776702888505, -0.5269212568414269, 0.7118465625478466, 0.434433585628088, 0.16457237329967742, 0.6227719557872817],
                    "top3": [-0.5846519387656802, -0.3713484391150364, 0.7404545656168462, 0.23042695736174568, 0.10513960347498376, 0.3986618434659819]},
           "runs": {"win": [-0.1644705720365075, -0.20013172422689401, 0.7440078743876246, 0.3532134120196132],
                     "top3": [-0.15714481771103933, -0.18980241291970018, 0.7681856300702928, 0.28987439431883155]},
           "alone": {"win": [-0.05662310370563284, 0.2755915832192203],
                      "top3": [-0.03954218042040775, 0.22966538675309806]}}
RULE = {"form": "v44's log(win) and logit(top2), logit(top3) moved by own scale, both scores of v50, f, the old models' log chance and the net's score, sums kept", "weights": WEIGHTS,
        "f": miss.VERSION, "columns_sha": miss.COLUMNS_SHA, "limit": miss.LIMIT, "otherwise": "parent"}
BIND = below.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = (*(f"scripts/stable_miss_heads/{n}.py" for n in ("__init__", "heads", "bundle")),
        *(f"scripts/stable_market_miss/{n}.py" for n in ("__init__", "miss")), *below.CODE)


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES"
              and [report["weights"]["f_net"], *(report["weights_below"][k] for k in ("one", "one_alone"))] == [[*w.values()] for w in WEIGHTS.values()], "MISS_HEADS_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, evidence, parent):
    """One half-year's bundle on `parent` (the v56 record of that half). `evidence`: the confirmation's report."""
    output = Path(output).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "MISS_HEADS_PREPARE")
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
        "MISS_HEADS_BINDING",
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
    """Write v58 for every race that has a v56 forecast and no v58 one (create-once; the files below are only read)."""
    record = load(s.miss_heads_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "MISS_HEADS_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        first = s.read_forecast(s.forecast_path(root, day, race_id, model=FORM_MODEL), day, race_id, now=computed)
        moved = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        own = c.sealed(c.read(source.parent / "net" / f"{race_id}.json"), "net_record_sha")
        mix = c.sealed(c.read(base / MIX_MODEL / "mix" / f"{race_id}.json"), "mix_record_sha")
        note = c.sealed(c.read(base / PEOPLE_MODEL / "people" / f"{race_id}.json"), "people_record_sha")
        as_of = value["input_as_of"]
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == own["release_sha"] == record["parent_release_sha"]
                  and first["model_version"] == FORM_MODEL and own["race_id"] == mix["race_id"] == note["race_id"] == race_id
                  and first["input_as_of"] == own["input_as_of"] == mix["input_as_of"] == note["input_as_of"] == as_of
                  and moved["forecast_sha"] == value["forecast_sha"] and moved["form_forecast_sha"] == first["forecast_sha"]
                  and moved["net_record_sha"] == own["net_record_sha"] and own["mix_record_sha"] == mix["mix_record_sha"]
                  and mix["people_record_sha"] == note["people_record_sha"], "MISS_HEADS_PARENT_FORECAST")
        if as_of not in found:
            found[as_of] = miss.source(day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"miss/{race_id}.json")
        if not path.exists():
            store.write_json(f"miss/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                "net_record_sha": own["net_record_sha"], **miss.race_note(found[as_of], race_id, value["horses"])}, "miss_record_sha"))
        mine = c.sealed(c.read(path), "miss_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of
                  and mine["net_record_sha"] == own["net_record_sha"], "MISS_HEADS_RECORD")
        horses, kept = heads.displayed(value["horses"], first["horses"], note, mix, own, mine, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "miss_heads_stage": {"files": found[as_of]["files"], "reason": found[as_of]["reason"], "scores": "miss/<race_id>.json"},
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
            "miss_record_sha": mine["miss_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept,
            **dict(zip(("form", "reason"), heads.choice(note, mix, own, mine), strict=True)),
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, *, clock):
    """The generator's entry: v56's own publication first (unchanged), then v58 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"MISS_HEADS_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "race_net_races_written": result["races_written"]}
