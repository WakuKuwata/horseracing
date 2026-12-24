"""平地 v50(`jrdb-stable-pl-flat-people-v50`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 親は v48。v44 の 3 つの確率に、v48 の点数と、騎手と調教師を切り離して解いた点数(people.py)を、確認の前に固定した重みで一度に足し直す。
- 過去走は v48 と同じ(v42 の一式の表 + その後に常駐の保存へ届いた成績)。過去走の調教師だけは表にないので、この一式に持つ。
  今回の騎手と調教師は、朝の出馬表のもの。新しい取得も学習もない。当日のオッズは使わない。
- v48 までを今のまま書いてから v50 を書く。過去走が読めない朝・走った馬がいないレース・順序が崩れるレースは v48 の値のまま(理由を残す)。
- それ以外の失敗では v48 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_scrape.jrdb.decode import decode_field
from horseracing_scrape.jrdb.layout.sed import LAYOUT as SED_LAYOUT
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_ability_stage import bundle as below
from scripts.stable_run_pool import runs
from scripts.stable_text_stage.text import SED_RECORD, _records

from . import people

years = below.years

ROOT = c.ROOT
ARCHIVE = ROOT  # where the finished races are read from (another place only in the tests)
MODEL = "jrdb-stable-pl-flat-people-v50"
PARENT_MODEL, FORM_MODEL, BASE_MODEL = below.MODEL, below.PARENT_MODEL, below.BASE_MODEL  # v48, v44, v33
ABOVE = (*below.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-people-stage-v1"
EVIDENCE_FILE, TRAINERS_FILE = "evidence.json", "trainers.parquet"
FILES = {EVIDENCE_FILE, TRAINERS_FILE}
KEY, TRAINERS = ["race_id", "horse_id"], ["race_id", "horse_id", "trainer_id"]
EVIDENCE_SHA = "3a41edaa12b1f29159d585684eb1c1b5489008a0d337312906bd45d2db11950e"
# Fixed before the confirmation (docs/validation-ledger/ability-people-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# [what multiplies v44's own log or logit, what multiplies v48's score, what multiplies this score]
WEIGHTS = {"win": [-0.12826486314976893, -0.18596216971142293, 0.6554626369303731],
           "top3": [-0.1173378288383313, -0.1848715194902421, 0.7141980060289638]}
RULE = {"form": "v44's log(win) and logit(top2), logit(top3) moved by own scale and both scores, sums kept", "weights": WEIGHTS, "lag_days": people.LAG,
        "span_days": people.SPAN, "half_days": people.HALF, "horse": people.HORSE, "surface": people.SURFACE, "jockey": people.JOCKEY,
        "trainer": people.TRAINER, "otherwise": "parent"}
BIND = below.BIND
SED_TRAINER = next(f for f in SED_LAYOUT.fields if f.name == "trainer_code")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_people_stage/{n}.py" for n in ("__init__", "people", "bundle")) + below.CODE


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES" and report["weights"]["people"] == [*WEIGHTS.values()],
              "PEOPLE_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, evidence, trainers, parent):
    """One half-year's bundle on `parent` (the v48 record of that half). `evidence`: the confirmation's report; `trainers`: who trained the horse
    in every run of v42's table."""
    output = Path(output).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "PEOPLE_PREPARE")
    store = ArtifactStore(output)
    store.write_bytes(EVIDENCE_FILE, Path(evidence).read_bytes())
    trainers[TRAINERS].to_parquet(store.path(TRAINERS_FILE), index=False)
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
    """Verify one half's bundle against its activation (or its own record); return (record, the trainers of the past runs)."""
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
        "PEOPLE_BINDING",
    )
    trainers = pd.read_parquet(folder / TRAINERS_FILE)
    c.require(list(trainers) == TRAINERS and trainers.notna().all(axis=None) and not trainers.duplicated(KEY).any(), "PEOPLE_TRAINERS")
    return record, trainers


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
def trainers_of(raw, day):
    """(race, horse, trainer) of every runner of one day's results."""
    return [(race, horse, f"jrdb:trainer:{decode_field(line, SED_TRAINER, 0)}") for race, horse, line in _records(raw, SED_RECORD, day, "SED") if horse]


def finished_trainers(after, until, cutoff):
    """Who trained each runner in the results saved after the bundle's table: the same files as runs.recent reads."""
    out = []
    for day, member in sorted(runs._saved(ARCHIVE, after, until, cutoff)["SED"].items()):
        try:
            out += trainers_of(member.raw, day)
        except (ValueError, RuntimeError, UnicodeError):  # the day is lacking in runs.recent as well
            continue
    return pd.DataFrame(out, columns=TRAINERS)


def with_trainers(table, trainers):
    """The runs with the trainer beside them; every run must have one."""
    t = table.merge(trainers.drop_duplicates(KEY), on=KEY, how="left", validate="one_to_one")
    c.require(t.trainer_id.notna().all(), "PEOPLE_TRAINER_MISSING")
    return t


def sources(record, own, trainers, day, cutoff):
    """The day's solution, the days lacking something and the files read. Never raises for a bad file: then `reason` says
    why nothing is moved that day. `record`, `own`: v42's bundle (its table of runs and its forecasts)."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=people.LAG)
    try:
        new, missing, files = runs.recent(ARCHIVE, after, until, cutoff, own["forecasts"])
        columns = [k for k in people.COLUMNS if k != "trainer_id"]
        table = people.window(own["runs"][columns], day)
        table = pd.concat([table, new[columns]], ignore_index=True) if len(new) else table
        known = pd.concat([trainers, finished_trainers(after, until, cutoff)], ignore_index=True) if len(new) else trainers
        return {"solved": people.solve(with_trainers(table, known), day), "missing": missing, "files": files, "reason": None}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"solved": None, "missing": {}, "files": [], "reason": c.safe_reason(error)}


def race_note(found, race_id, cards, under):
    """The record of one race: both scores of every runner, who rides and trains it, or the reason why there is none.
    `cards`: the runners in the forecast's order; `under`: v48's own record of the race."""
    track, reason = under["track_code"], under["reason"] or found["reason"]
    c.require([h["horse_id"] for h in under["horses"]] == cards.horse_id.tolist(), "PEOPLE_RUNNERS")
    score, count = ([0.0] * len(cards), [h["runs"] for h in under["horses"]]) if reason else people.race_scores(found["solved"], cards, track)
    c.require([h["runs"] for h in under["horses"]] == [int(n) for n in count], "PEOPLE_RUNS_DIFFER")  # the same runs as v48 read
    return {"reason": reason, "track_code": track,
            "horses": [{"horse_id": h["horse_id"], "jockey_id": j, "trainer_id": t, "runs": h["runs"], "ability": h["ability"], "people": float(v)}
                       for h, j, t, v in zip(under["horses"], cards.jockey_id, cards.trainer_id, score, strict=True)]}


def publish(root, active, parent, day, rows, *, clock):
    """Write v50 for every race that has a v48 forecast and no v50 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day."""
    record, trainers = load(s.people_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "PEOPLE_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    if not todo:
        return 0
    form, under = s.ability_parent_for(root, day, now=clock()), s.run_years_parent_for(root, day, now=clock())
    c.require(form["model_version"] == FORM_MODEL and form["release_sha"] == parent["parent_release_sha"]
              and under["model_version"] == years.PARENT_MODEL and under["release_sha"] == form["parent_release_sha"], "PEOPLE_RUNS_RELEASE")
    table, own = years.deep.load(s.run_reading_path(root, day, "manifest").parent, under, day)  # v42's runs and forecasts
    cards = rows[[*KEY, *people.PEOPLE]].fillna("?").astype(str)
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        first = s.read_forecast(s.forecast_path(root, day, race_id, model=FORM_MODEL), day, race_id, now=computed)
        note = c.sealed(c.read(source.parent / "ability" / f"{race_id}.json"), "ability_record_sha")
        moved = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == note["release_sha"] == record["parent_release_sha"]
                  and first["release_sha"] == form["release_sha"] and first["input_as_of"] == note["input_as_of"] == as_of and note["race_id"] == race_id
                  and moved["forecast_sha"] == value["forecast_sha"] and moved["parent_forecast_sha"] == first["forecast_sha"]
                  and moved["ability_record_sha"] == note["ability_record_sha"], "PEOPLE_PARENT_FORECAST")
        if as_of not in found:
            found[as_of] = sources(table, own, trainers, day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"people/{race_id}.json")
        if not path.exists():
            mine = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id", drop=False)
            c.require(sorted(mine.horse_id) == sorted(ids), "PEOPLE_CARDS")
            store.write_json(f"people/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                "ability_record_sha": note["ability_record_sha"], **race_note(found[as_of], race_id, mine.loc[ids], note)}, "people_record_sha"))
        mine = c.sealed(c.read(path), "people_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"] and mine["input_as_of"] == as_of
                  and mine["ability_record_sha"] == note["ability_record_sha"], "PEOPLE_RECORD")
        horses, kept = people.displayed(value["horses"], first["horses"], mine, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "people_stage": {"runs": table["files"][years.deep.RUNS_FILE], "trainers": record["files"][TRAINERS_FILE], "past_days": found[as_of]["files"],
                                 "missing_days": {d.isoformat(): why for d, why in sorted(found[as_of]["missing"].items())},
                                 "reason": found[as_of]["reason"], "scores": "people/<race_id>.json"},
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
            "people_record_sha": mine["people_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v48's own publication first (unchanged), then v50 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"PEOPLE_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "ability_races_written": result["races_written"]}
