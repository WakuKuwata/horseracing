"""v43 の当日の仕事(1 分ごとに 1 回)。今の v37・v39・v41 の仕事をそのまま行い、書かれた v37 の値に朝の v42 と同じ記録を足して v43 を書く。

    live/.venv/bin/python -m scripts.stable_run_reading.weight_job cycle

- v42 が動いていない日(止めた日も)は、v41 の仕事だけをする(今の stable_run_pool.weight_job と同じ)。
- v42 の日の v37・v39・v41 は、v42 の親の v40 の日と同じように作る。朝の予測・モデルの登録・本番 DB には何も書かない。
- 足し方・重みは v42 と同じ。過去走もオッズも馬体重もここでは読まない(封印済みの記録だけを読む)。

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
from scripts.stable_run_pool import weight_job as below
from scripts.stable_weight_stage import job as weight_job

from . import bundle

ROOT = c.ROOT
HOME = ROOT / "artifacts/source-exclusive180/stable-forecast-weight-reading"
MODEL, WEIGHT_MODEL, POOL_MODEL = "jrdb-stable-pl-flat-body-weight-run-reading-v43", below.WEIGHT_MODEL, below.MODEL  # v43, v37, v41
SCHEMA = "stable-weight-reading-stage-v1"
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "weight_model", "weight_release_sha", "pool_model",
          "pool_release_sha", "code_sha", "release_sha"}
CODE = ("scripts/stable_run_reading/weight_job.py", *bundle.CODE, *(p for p in below.CODE if p not in bundle.CODE))


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def manifest(parent, pool):
    """The record of one half: v42's and v41's records of the same half (v41 names v40 and v37)."""
    c.require(parent["model"] == bundle.MODEL and pool["model"] == POOL_MODEL and pool["parent_release_sha"] == parent["parent_release_sha"]
              and pool["weight_model"] == WEIGHT_MODEL and all(parent[k] == pool[k] for k in ("anchor", "valid_until")), "WEIGHT_READING_PARENTS")
    return c.seal({"schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"], "parent_model": bundle.MODEL,
                   "parent_release_sha": parent["release_sha"], "weight_model": WEIGHT_MODEL, "weight_release_sha": pool["weight_release_sha"],
                   "pool_model": POOL_MODEL, "pool_release_sha": pool["release_sha"], "code_sha": _code_sha()}, "release_sha")


def load(folder, day, parent_release_sha):
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    c.require(set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL and record["parent_model"] == bundle.MODEL
              and record["parent_release_sha"] == parent_release_sha and record["weight_model"] == WEIGHT_MODEL and record["pool_model"] == POOL_MODEL
              and record["anchor"] <= day.isoformat() < record["valid_until"] and record["code_sha"] == _code_sha(), "WEIGHT_READING_BINDING")
    return record


def deepened(day, race_id, value, pool, record, now):
    """One race: the sealed v37 `value` and v41 `pool` + v42's own record of the race -> the sealed v43 forecast."""
    base = s.artifact_root(ROOT) / day.isoformat() / bundle.MODEL
    morning = s.read_forecast(base / f"{race_id}.json", day, race_id, now=now)
    applied = c.sealed(c.read(base / "applied" / f"{race_id}.json"), "applied_sha")
    mine = c.sealed(c.read(base / "past" / f"{race_id}.json"), "past_record_sha")
    runners = lambda v: [(h["horse_id"], h["horse_number"]) for h in v["horses"]]  # noqa: E731
    c.require(value["model_version"] == WEIGHT_MODEL and value["release_sha"] == record["weight_release_sha"]
              and pool["model_version"] == POOL_MODEL and pool["release_sha"] == record["pool_release_sha"]
              and pool["weight_forecast_sha"] == value["forecast_sha"] and pool["carry_record_sha"] == mine["carry_record_sha"]
              and morning["release_sha"] == record["parent_release_sha"] and applied["forecast_sha"] == morning["forecast_sha"]
              and applied["parent_forecast_sha"] == pool["parent_forecast_sha"] and applied["under_forecast_sha"] == value["parent_forecast_sha"]
              and applied["past_record_sha"] == mine["past_record_sha"] and mine["race_id"] == race_id
              and value["race_date"] == day.isoformat() and value["post_at"] == morning["post_at"]
              and runners(value) == runners(morning) == runners(pool), "WEIGHT_READING_CHAIN")
    horses, stats = bundle.pool.displayed(value["horses"], pool["horses"], mine)
    out = c.seal({**{k: v for k, v in pool.items() if k != "forecast_sha"}, "model_version": MODEL, "release_sha": record["release_sha"],
                  "parent_model": bundle.MODEL, "parent_release_sha": record["parent_release_sha"], "parent_forecast_sha": morning["forecast_sha"],
                  "pool_forecast_sha": pool["forecast_sha"], "past_record_sha": mine["past_record_sha"], "computed_at": now.isoformat(),
                  "kept": {**pool["kept"], "reading": stats["races_kept_as_parent"]}, "horses": horses}, "forecast_sha")
    s.validate_forecast(c.seal({**{k: v for k, v in morning.items() if k != "forecast_sha"}, "horses": horses}, "forecast_sha"), day, race_id, now=now)
    return out


def cycle(day, folder, *, home=HOME, weight_home=weight_job.HOME, pool_home=below.HOME, release=None, clock=lambda: dt.datetime.now(dt.UTC), **kwargs):
    """One call. `folder`: v37's bundle that serves the day; `release`: v43's (default: the activated one, if any)."""
    now = clock()
    active = s.release_for(ROOT, day, now=now)
    if active is None or active["model_version"] != bundle.MODEL:
        return below.cycle(day, folder, home=pool_home, weight_home=weight_home, clock=clock, **kwargs)
    with patch.object(s, "release_for", s.run_reading_parent_for):  # v37, v39 and v41 stand on the v40 below v42, as before
        out = below.cycle(day, folder, home=pool_home, weight_home=weight_home, clock=clock, **kwargs)
    release = release or weight_job.serving(home, day)
    done, pools, out["deepened"] = Path(home) / day.isoformat(), Path(pool_home) / day.isoformat(), []
    todo = [p for p in sorted(pools.glob("20*.json")) if not (done / p.name).exists()]
    if release is None or not todo:
        return out
    record, store = load(release, day, active["release_sha"]), ArtifactStore(done)
    for path in todo:
        pool = c.sealed(c.read(path), "forecast_sha")
        now = clock()
        if now >= dt.datetime.fromisoformat(pool["post_at"]):
            continue
        try:
            value = c.sealed(c.read(Path(weight_home) / day.isoformat() / path.name), "forecast_sha")
            made = deepened(day, path.stem, value, pool, record, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:  # one race never stops the others
            out.setdefault("waiting", {})[path.stem] = c.safe_reason(error)
            continue
        store.write_json(path.name, made)
        out["deepened"].append(path.stem)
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
        with c.lock(weight_job.HOME / "cycle.lock"):  # the same lock as the v37, v39 and v41 jobs: never two at once
            out = cycle(day, folder)
    except c.AutomationNotReady as error:
        out = {"status": "NOT_READY", "reason": str(error)}
    if out.get("written") or out.get("carried") or out.get("pooled") or out.get("deepened") or out["status"] not in ("READY", "DAY_OVER"):
        print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
