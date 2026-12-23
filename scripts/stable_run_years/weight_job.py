"""v45 の当日の仕事(1 分ごとに 1 回)。今の v37・v39・v41・v43 の仕事をそのまま行い、書かれた v37 の値に朝の v44 と同じ記録を足して v45 を書く。

    live/.venv/bin/python -m scripts.stable_run_years.weight_job cycle

- v44 が動いていない日(止めた日も)は、v43 の仕事だけをする(今の stable_run_reading.weight_job と同じ)。
- v44 の日の v37〜v43 は、v44 の親の v42 の日と同じように作る。朝の予測・モデルの登録・本番 DB には何も書かない。
- 足し方・重みは v44 と同じ。過去走もオッズも馬体重もここでは読まない(封印済みの記録だけを読む)。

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
from scripts.stable_run_reading import weight_job as below
from scripts.stable_weight_stage import job as weight_job

from . import bundle

ROOT = c.ROOT
HOME = ROOT / "artifacts/source-exclusive180/stable-forecast-weight-years"
MODEL, WEIGHT_MODEL, READING_MODEL = "jrdb-stable-pl-flat-body-weight-run-years-v45", below.WEIGHT_MODEL, below.MODEL  # v45, v37, v43
SCHEMA = "stable-weight-years-stage-v1"
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "weight_model", "weight_release_sha", "reading_model",
          "reading_release_sha", "code_sha", "release_sha"}
CODE = ("scripts/stable_run_years/weight_job.py", *bundle.CODE, *(p for p in below.CODE if p not in bundle.CODE))


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def manifest(parent, reading):
    """The record of one half: v44's and v43's records of the same half (v43 names v42 and v37)."""
    c.require(parent["model"] == bundle.MODEL and reading["model"] == READING_MODEL and reading["parent_release_sha"] == parent["parent_release_sha"]
              and reading["weight_model"] == WEIGHT_MODEL and all(parent[k] == reading[k] for k in ("anchor", "valid_until")), "WEIGHT_YEARS_PARENTS")
    return c.seal({"schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"], "parent_model": bundle.MODEL,
                   "parent_release_sha": parent["release_sha"], "weight_model": WEIGHT_MODEL, "weight_release_sha": reading["weight_release_sha"],
                   "reading_model": READING_MODEL, "reading_release_sha": reading["release_sha"], "code_sha": _code_sha()}, "release_sha")


def load(folder, day, parent_release_sha):
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    c.require(set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL and record["parent_model"] == bundle.MODEL
              and record["parent_release_sha"] == parent_release_sha and record["weight_model"] == WEIGHT_MODEL and record["reading_model"] == READING_MODEL
              and record["anchor"] <= day.isoformat() < record["valid_until"] and record["code_sha"] == _code_sha(), "WEIGHT_YEARS_BINDING")
    return record


def longer(day, race_id, value, read, record, now):
    """One race: the sealed v37 `value` and v43 `read` + v44's own record of the race -> the sealed v45 forecast."""
    base = s.artifact_root(ROOT) / day.isoformat() / bundle.MODEL
    morning = s.read_forecast(base / f"{race_id}.json", day, race_id, now=now)
    applied = c.sealed(c.read(base / "applied" / f"{race_id}.json"), "applied_sha")
    mine = c.sealed(c.read(base / "past" / f"{race_id}.json"), "past_record_sha")
    runners = lambda v: [(h["horse_id"], h["horse_number"]) for h in v["horses"]]  # noqa: E731
    c.require(value["model_version"] == WEIGHT_MODEL and value["release_sha"] == record["weight_release_sha"]
              and read["model_version"] == READING_MODEL and read["release_sha"] == record["reading_release_sha"]
              and read["weight_forecast_sha"] == value["forecast_sha"] and read["carry_record_sha"] == mine["carry_record_sha"]
              and morning["release_sha"] == record["parent_release_sha"] and applied["forecast_sha"] == morning["forecast_sha"]
              and applied["parent_forecast_sha"] == read["parent_forecast_sha"] and applied["under_forecast_sha"] == value["parent_forecast_sha"]
              and applied["past_record_sha"] == mine["past_record_sha"] and mine["race_id"] == race_id
              and value["race_date"] == day.isoformat() and value["post_at"] == morning["post_at"]
              and runners(value) == runners(morning) == runners(read), "WEIGHT_YEARS_CHAIN")
    horses, stats = bundle.pool.displayed(value["horses"], read["horses"], mine)
    out = c.seal({**{k: v for k, v in read.items() if k != "forecast_sha"}, "model_version": MODEL, "release_sha": record["release_sha"],
                  "parent_model": bundle.MODEL, "parent_release_sha": record["parent_release_sha"], "parent_forecast_sha": morning["forecast_sha"],
                  "reading_forecast_sha": read["forecast_sha"], "past_record_sha": mine["past_record_sha"], "computed_at": now.isoformat(),
                  "kept": {**read["kept"], "years": stats["races_kept_as_parent"]}, "horses": horses}, "forecast_sha")
    s.validate_forecast(c.seal({**{k: v for k, v in morning.items() if k != "forecast_sha"}, "horses": horses}, "forecast_sha"), day, race_id, now=now)
    return out


def cycle(day, folder, *, home=HOME, weight_home=weight_job.HOME, reading_home=below.HOME, release=None, clock=lambda: dt.datetime.now(dt.UTC), **kwargs):
    """One call. `folder`: v37's bundle that serves the day; `release`: v45's (default: the activated one, if any)."""
    now = clock()
    active = s.release_for(ROOT, day, now=now)
    if active is None or active["model_version"] != bundle.MODEL:
        return below.cycle(day, folder, home=reading_home, weight_home=weight_home, clock=clock, **kwargs)
    with patch.object(s, "release_for", s.run_years_parent_for):  # v37 to v43 stand on the v42 below v44, as before
        out = below.cycle(day, folder, home=reading_home, weight_home=weight_home, clock=clock, **kwargs)
    release = release or weight_job.serving(home, day)
    done, read, out["longer"] = Path(home) / day.isoformat(), Path(reading_home) / day.isoformat(), []
    todo = [p for p in sorted(read.glob("20*.json")) if not (done / p.name).exists()]
    if release is None or not todo:
        return out
    record, store = load(release, day, active["release_sha"]), ArtifactStore(done)
    for path in todo:
        under = c.sealed(c.read(path), "forecast_sha")
        now = clock()
        if now >= dt.datetime.fromisoformat(under["post_at"]):
            continue
        try:
            value = c.sealed(c.read(Path(weight_home) / day.isoformat() / path.name), "forecast_sha")
            made = longer(day, path.stem, value, under, record, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:  # one race never stops the others
            out.setdefault("waiting", {})[path.stem] = c.safe_reason(error)
            continue
        store.write_json(path.name, made)
        out["longer"].append(path.stem)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cycle",))
    p.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    day = now.astimezone(s.JST).date()
    folder = weight_job.serving(weight_job.HOME, day)
    if folder is None or not (s.artifact_root(ROOT) / day.isoformat() / bundle.UNDER_MODEL).is_dir():
        return
    try:
        with c.lock(weight_job.HOME / "cycle.lock"):  # the same lock as the jobs of v37 to v43: never two at once
            out = cycle(day, folder)
    except c.AutomationNotReady as error:
        out = {"status": "NOT_READY", "reason": str(error)}
    if any(out.get(k) for k in ("written", "carried", "pooled", "deepened", "longer")) or out["status"] not in ("READY", "DAY_OVER"):
        print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
