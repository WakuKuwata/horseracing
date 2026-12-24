"""平地 v48(`jrdb-stable-pl-flat-ability-v48`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v44 の 3 つの確率に、全部の馬の過去走を一度に解いた能力の点数(ability.py)を、確認の前に固定した重みで足す。
- 過去走は、v42 の一式にある表と、その後に常駐の保存へ届いた成績だけを読む(v44 と同じ材料・新しい取得も学習もない)。当日のオッズは使わない。
- v44 までを今のまま書いてから v48 を書く。過去走が読めない朝・走った馬がいないレース・順序が崩れるレースは v44 の値のまま(理由を残す)。
- それ以外の失敗では v44 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
"""


from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_run_pool import runs
from scripts.stable_run_years import bundle as years

from . import ability

ROOT = c.ROOT
ARCHIVE = ROOT  # where the finished races are read from (another place only in the tests)
MODEL = "jrdb-stable-pl-flat-ability-v48"
PARENT_MODEL, BASE_MODEL = years.MODEL, years.BASE_MODEL  # v44, v33
ABOVE = (*years.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-ability-stage-v1"
EVIDENCE_FILE = "evidence.json"
FILES = {EVIDENCE_FILE}
EVIDENCE_SHA = "20115122125fe57263486752581d06a3f5d18884355425ac618be971cb99e3b8"
# Fixed before the confirmation (docs/validation-ledger/ability-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# [what multiplies the present value's own log or logit, what multiplies the score]
WEIGHTS = {"win": [-0.09522558591734664, 0.37373576805000375], "top3": [-0.08161388728223778, 0.42298439693120077]}
RULE = {"form": "log(win) and logit(top2), logit(top3) moved by own scale and score, sums kept", "weights": WEIGHTS, "lag_days": ability.LAG,
        "span_days": ability.SPAN, "half_days": ability.HALF, "horse": ability.HORSE, "surface": ability.SURFACE, "otherwise": "parent"}
BIND = years.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_ability_stage/{n}.py" for n in ("__init__", "ability", "bundle")) + years.CODE


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES" and report["weights"]["ability"] == [*WEIGHTS.values()],
              "ABILITY_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, evidence, parent):
    """One half-year's bundle on `parent` (the v44 record of that half). `evidence`: the confirmation's report."""
    output = Path(output).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "ABILITY_PREPARE")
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
        "ABILITY_BINDING",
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
def sources(record, own, day, cutoff):
    """The day's solved strengths, the days lacking something and the files read. Never raises for a bad file: then `reason` says
    why nothing is moved that day. `record`, `own`: v42's bundle (its table of runs and its forecasts)."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=ability.LAG)
    try:
        new, missing, files = runs.recent(ARCHIVE, after, until, cutoff, own["forecasts"])
        columns = ["day", "race_id", "horse_id", "track_code", "time_gap"]
        table = pd.concat([own["runs"][columns], new[columns]], ignore_index=True) if len(new) else own["runs"]
        return {"solved": ability.solve(table, day), "missing": missing, "files": files, "reason": None}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"solved": None, "missing": {}, "files": [], "reason": c.safe_reason(error)}


def race_note(found, race_id, ids, track_code):
    """The record of one race: every runner's score and number of runs, or the reason why there is none."""
    score, count = ([0.0] * len(ids), [0] * len(ids)) if found["reason"] else ability.race_scores(found["solved"], ids, track_code)
    return {"reason": found["reason"] or (None if any(count) else "ABILITY_NO_PAST_RUNS"), "track_code": int(track_code),
            "horses": [{"horse_id": h, "runs": int(n), "ability": float(v)} for h, n, v in zip(ids, count, score, strict=True)]}


def publish(root, active, parent, day, rows, *, clock):
    """Write v48 for every race that has a v44 forecast and no v48 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day."""
    record = load(s.ability_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "ABILITY_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    if not todo:
        return 0
    under = s.run_years_parent_for(root, day, now=clock())
    c.require(under["model_version"] == years.PARENT_MODEL and under["release_sha"] == parent["parent_release_sha"], "ABILITY_RUNS_RELEASE")
    table, own = years.deep.load(s.run_reading_path(root, day, "manifest").parent, under, day)  # v42's runs and forecasts
    cards = rows[["race_id", "horse_id", "track_code"]].astype({k: str for k in ("race_id", "horse_id")})
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"], "ABILITY_PARENT_FORECAST")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        if as_of not in found:
            found[as_of] = sources(table, own, day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"ability/{race_id}.json")
        if not path.exists():
            mine = cards.loc[cards.race_id.eq(race_id)]
            c.require(sorted(mine.horse_id) == sorted(ids) and mine.track_code.nunique() == 1, "ABILITY_CARDS")
            store.write_json(f"ability/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                **race_note(found[as_of], race_id, ids, int(mine.track_code.iloc[0]))}, "ability_record_sha"))
        mine = c.sealed(c.read(path), "ability_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of, "ABILITY_RECORD")
        horses, kept = ability.displayed(value["horses"], mine, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "ability_stage": {"runs": table["files"][years.deep.RUNS_FILE], "past_days": found[as_of]["files"],
                                  "missing_days": {d.isoformat(): why for d, why in sorted(found[as_of]["missing"].items())},
                                  "reason": found[as_of]["reason"], "scores": "ability/<race_id>.json"},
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
            "ability_record_sha": mine["ability_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v44's own publication first (unchanged), then v48 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"ABILITY_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "run_years_races_written": result["races_written"]}
