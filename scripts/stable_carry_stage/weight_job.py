"""v39 の当日の仕事(1 分ごとに 1 回)。今の v37 の仕事をそのまま行い、書かれた v37 の値に朝の v38 と同じ食い違いの記録を足して v39 を書く。

    live/.venv/bin/python -m scripts.stable_carry_stage.weight_job cycle

- v38 が動いていない日(止めた日も)は、v37 の仕事だけをする(今の stable_weight_stage.job と同じ)。
- v38 の日の v37 は、v38 の親の v36 を朝の予測として作る。朝の予測・モデルの登録・本番 DB には何も書かない。
- 足し方・重みは v38 と同じ。過去のオッズも馬体重もここでは読まない(封印済みの 2 つの記録だけを読む)。

置き場 <HOME>/<日>/<race>.json(封印した予測・一度だけ書く)。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_weight_stage import bundle as weight_bundle
from scripts.stable_weight_stage import job as weight_job

from . import bundle

ROOT = c.ROOT
HOME = ROOT / "artifacts/source-exclusive180/stable-forecast-weight-carry"
MODEL, WEIGHT_MODEL = "jrdb-stable-pl-flat-body-weight-gap-v39", weight_bundle.MODEL
SCHEMA = "stable-weight-carry-stage-v1"
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "weight_model", "weight_release_sha", "code_sha", "release_sha"}
CODE = ("scripts/stable_carry_stage/weight_job.py", *bundle.CODE, "scripts/stable_weight_stage/job.py", *weight_bundle.CODE)


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def manifest(parent, weighed):
    """The record of one half: v38's and v37's records of the same half."""
    c.require(parent["model"] == bundle.MODEL and weighed["model"] == WEIGHT_MODEL and weighed["parent_release_sha"] == parent["parent_release_sha"]
              and all(parent[k] == weighed[k] for k in ("anchor", "valid_until")), "WEIGHT_CARRY_PARENTS")
    return c.seal({"schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"], "parent_model": bundle.MODEL,
                   "parent_release_sha": parent["release_sha"], "weight_model": WEIGHT_MODEL, "weight_release_sha": weighed["release_sha"],
                   "code_sha": _code_sha()}, "release_sha")


def load(folder, day, parent_release_sha):
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    c.require(set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL and record["parent_model"] == bundle.MODEL
              and record["parent_release_sha"] == parent_release_sha and record["weight_model"] == WEIGHT_MODEL
              and record["anchor"] <= day.isoformat() < record["valid_until"] and record["code_sha"] == _code_sha(), "WEIGHT_CARRY_BINDING")
    return record


def carried(day, race_id, value, record, now):
    """One race: the sealed v37 forecast `value` + v38's own carry record of the race -> the sealed v39 forecast."""
    base = s.artifact_root(ROOT) / day.isoformat() / bundle.MODEL
    morning = s.read_forecast(base / f"{race_id}.json", day, race_id, now=now)
    applied = c.sealed(c.read(base / "applied" / f"{race_id}.json"), "applied_sha")
    mine = c.sealed(c.read(base / "carry" / f"{race_id}.json"), "carry_record_sha")
    c.require(value["model_version"] == WEIGHT_MODEL and value["release_sha"] == record["weight_release_sha"]
              and morning["release_sha"] == record["parent_release_sha"] and applied["forecast_sha"] == morning["forecast_sha"]
              and applied["parent_forecast_sha"] == value["parent_forecast_sha"] and applied["carry_record_sha"] == mine["carry_record_sha"]
              and mine["race_id"] == race_id and value["race_date"] == day.isoformat() and value["post_at"] == morning["post_at"]
              and [(h["horse_id"], h["horse_number"]) for h in value["horses"]] == [(h["horse_id"], h["horse_number"]) for h in morning["horses"]],
              "WEIGHT_CARRY_CHAIN")
    horses, stats = bundle.displayed(value["horses"], mine)
    out = c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, "model_version": MODEL, "release_sha": record["release_sha"],
                  "parent_model": bundle.MODEL, "parent_release_sha": record["parent_release_sha"], "parent_forecast_sha": morning["forecast_sha"],
                  "weight_forecast_sha": value["forecast_sha"], "carry_record_sha": mine["carry_record_sha"], "computed_at": now.isoformat(),
                  "kept": {**value["kept"], "carry": stats["races_kept_as_parent"]}, "horses": horses}, "forecast_sha")
    s.validate_forecast(c.seal({**{k: v for k, v in morning.items() if k != "forecast_sha"}, "horses": horses}, "forecast_sha"), day, race_id, now=now)
    return out


def cycle(day, folder, *, home=HOME, weight_home=weight_job.HOME, release=None, clock=lambda: dt.datetime.now(dt.UTC), **kwargs):
    """One call. `folder`: v37's bundle that serves the day; `release`: v39's (default: the activated one, if any)."""
    now = clock()
    active = s.release_for(ROOT, day, now=now)
    if active is None or active["model_version"] != bundle.MODEL:
        return weight_job.cycle(day, folder, home=weight_home, clock=clock, **kwargs)
    with patch.object(s, "release_for", s.carry_stage_parent_for):  # v37 stands on the v36 below v38, as before
        out = weight_job.cycle(day, folder, home=weight_home, clock=clock, **kwargs)
    release = release or weight_job.serving(home, day)
    done, out["carried"] = Path(home) / day.isoformat(), []
    todo = [p for p in sorted((Path(weight_home) / day.isoformat()).glob("20*.json")) if not (done / p.name).exists()]
    if release is None or not todo:
        return out
    record, store = load(release, day, active["release_sha"]), ArtifactStore(done)
    for path in todo:
        value = c.sealed(c.read(path), "forecast_sha")
        now = clock()
        if now >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        try:
            made = carried(day, path.stem, value, record, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:  # one race never stops the others
            out.setdefault("waiting", {})[path.stem] = c.safe_reason(error)
            continue
        store.write_json(path.name, made)
        out["carried"].append(path.stem)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cycle",))
    p.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    day = now.astimezone(s.JST).date()
    folder = weight_job.serving(weight_job.HOME, day)
    if folder is None or not (s.artifact_root(ROOT) / day.isoformat() / weight_bundle.PARENT_MODEL).is_dir():
        return
    try:
        with c.lock(weight_job.HOME / "cycle.lock"):  # the same lock as the v37 job: never both at once
            out = cycle(day, folder)
    except c.AutomationNotReady as error:
        out = {"status": "NOT_READY", "reason": str(error)}
    if out.get("written") or out.get("carried") or out["status"] not in ("READY", "DAY_OVER"):
        print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
