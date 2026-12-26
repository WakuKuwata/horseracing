"""v61 の当日の仕事(1 分ごとに 1 回)。今の v37〜v57 の仕事をそのまま行い、書かれた v45 の値に、朝の v60 と同じ点数・旧モデルの値・2 本のネットの点数を足して v61 を書く。

    live/.venv/bin/python -m scripts.stable_rival_net.weight_job cycle

- v60 が動いていない日(止めた日も)は、v57 までの仕事だけをする(今の stable_race_net.weight_job と同じ)。
- v60 の日の v37〜v57 は、v60 の親の v56 の日と同じように作る。足せないレースは v57 の値のまま。朝の予測・モデルの登録・本番 DB には何も書かない。
- 足し方・重みは v60 と同じ。過去走もオッズも馬体重もここでは読まない(朝に封印された記録だけを読む)。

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
from scripts.stable_race_net import weight_job as below
from scripts.stable_weight_stage import job as weight_job

from . import bundle, rivals

ROOT = c.ROOT
HOME = ROOT / "artifacts/source-exclusive180/stable-forecast-weight-rival-net"
MODEL, WEIGHT_MODEL, FORM_MODEL, NET_MODEL = "jrdb-stable-pl-flat-body-weight-rival-net-v61", below.WEIGHT_MODEL, below.FORM_MODEL, below.MODEL  # v61, v37, v45, v57
SCHEMA = "stable-weight-rival-net-v1"
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "weight_model", "weight_release_sha", "net_model",
          "net_release_sha", "code_sha", "release_sha"}
CODE = ("scripts/stable_rival_net/weight_job.py", *bundle.CODE, *(p for p in below.CODE if p not in bundle.CODE))


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def manifest(parent, under):
    """The record of one half: v60's and v57's records of the same half (v57 names v56, v55 and v37)."""
    c.require(parent["model"] == bundle.MODEL and under["model"] == NET_MODEL and under["parent_release_sha"] == parent["parent_release_sha"]
              and under["weight_model"] == WEIGHT_MODEL and all(parent[k] == under[k] for k in ("anchor", "valid_until")), "WEIGHT_RIVAL_NET_PARENTS")
    return c.seal({"schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"], "parent_model": bundle.MODEL,
                   "parent_release_sha": parent["release_sha"], "weight_model": WEIGHT_MODEL, "weight_release_sha": under["weight_release_sha"],
                   "net_model": NET_MODEL, "net_release_sha": under["release_sha"], "code_sha": _code_sha()}, "release_sha")


def load(folder, day, parent_release_sha):
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    c.require(set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL and record["parent_model"] == bundle.MODEL
              and record["parent_release_sha"] == parent_release_sha and record["weight_model"] == WEIGHT_MODEL and record["net_model"] == NET_MODEL
              and record["anchor"] <= day.isoformat() < record["valid_until"] and record["code_sha"] == _code_sha(), "WEIGHT_RIVAL_NET_BINDING")
    return record


def moved(day, race_id, value, form, record, now):
    """One race: the sealed v57 `value` + the sealed v45 `form` it stands on + v50's, v54's, v56's and v60's own records of the race -> the sealed v61 forecast."""
    folder = s.artifact_root(ROOT) / day.isoformat()
    base = folder / bundle.MODEL
    morning = s.read_forecast(base / f"{race_id}.json", day, race_id, now=now)
    applied = c.sealed(c.read(base / "applied" / f"{race_id}.json"), "applied_sha")
    own = c.sealed(c.read(base / "rivals" / f"{race_id}.json"), "rivals_record_sha")
    first = c.sealed(c.read(folder / bundle.PARENT_MODEL / "net" / f"{race_id}.json"), "net_record_sha")
    mix = c.sealed(c.read(folder / bundle.MIX_MODEL / "mix" / f"{race_id}.json"), "mix_record_sha")
    note = c.sealed(c.read(folder / bundle.PEOPLE_MODEL / "people" / f"{race_id}.json"), "people_record_sha")
    runners = lambda v: [(h["horse_id"], h["horse_number"]) for h in v["horses"]]  # noqa: E731
    c.require(value["model_version"] == NET_MODEL and value["release_sha"] == record["net_release_sha"]
              and morning["release_sha"] == record["parent_release_sha"] and applied["forecast_sha"] == morning["forecast_sha"]
              and applied["parent_forecast_sha"] == value["parent_forecast_sha"] and applied["rivals_record_sha"] == own["rivals_record_sha"]
              and form["model_version"] == FORM_MODEL and form["forecast_sha"] == value["years_forecast_sha"]
              and own["net_record_sha"] == first["net_record_sha"] == value["net_record_sha"]
              and first["mix_record_sha"] == mix["mix_record_sha"] == value["mix_record_sha"]
              and applied["form_forecast_sha"] == form["parent_forecast_sha"]
              and mix["people_record_sha"] == note["people_record_sha"] == value["people_record_sha"]
              and all(t["race_id"] == race_id for t in (own, first, mix, note)) and value["race_date"] == day.isoformat() and value["post_at"] == morning["post_at"]
              and runners(value) == runners(morning) == runners(form), "WEIGHT_RIVAL_NET_CHAIN")
    horses, kept = rivals.displayed(value["horses"], form["horses"], note, mix, first, own, bundle.WEIGHTS)
    out = c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, "model_version": MODEL, "release_sha": record["release_sha"],
                  "parent_model": bundle.MODEL, "parent_release_sha": record["parent_release_sha"], "parent_forecast_sha": morning["forecast_sha"],
                  "net_forecast_sha": value["forecast_sha"], "rivals_record_sha": own["rivals_record_sha"], "computed_at": now.isoformat(),
                  "kept": {**value["kept"], "rivals": int(kept)}, "horses": horses}, "forecast_sha")
    s.validate_forecast(c.seal({**{k: v for k, v in morning.items() if k != "forecast_sha"}, "horses": horses}, "forecast_sha"), day, race_id, now=now)
    return out


def cycle(day, folder, *, home=HOME, weight_home=weight_job.HOME, net_home=below.HOME, mix_home=below.below.HOME, people_home=below.below.below.HOME,
          ability_home=below.below.below.below.HOME, years_home=below.below.below.below.below.HOME, release=None, clock=lambda: dt.datetime.now(dt.UTC), **kwargs):
    """One call. `folder`: v37's bundle that serves the day; `release`: v61's (default: the activated one, if any)."""
    now = clock()
    under = {"home": net_home, "mix_home": mix_home, "people_home": people_home, "weight_home": weight_home, "ability_home": ability_home, "years_home": years_home, "clock": clock, **kwargs}
    active = s.release_for(ROOT, day, now=now)
    if active is None or active["model_version"] != bundle.MODEL:
        return below.cycle(day, folder, **under)
    with patch.object(s, "release_for", s.rival_net_parent_for):  # v37 to v57 stand on the v56 below v60, as before
        out = below.cycle(day, folder, **under)
    release = release or weight_job.serving(home, day)
    done, read, out["rivalled"] = Path(home) / day.isoformat(), Path(net_home) / day.isoformat(), []
    todo = [p for p in sorted(read.glob("20*.json")) if not (done / p.name).exists()]
    if release is None or not todo:
        return out
    record, store = load(release, day, active["release_sha"]), ArtifactStore(done)
    for path in todo:
        value = c.sealed(c.read(path), "forecast_sha")
        now = clock()
        if now >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        try:
            form = c.sealed(c.read(Path(years_home) / day.isoformat() / path.name), "forecast_sha")
            made = moved(day, path.stem, value, form, record, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:  # one race never stops the others
            out.setdefault("waiting", {})[path.stem] = c.safe_reason(error)
            continue
        store.write_json(path.name, made)
        out["rivalled"].append(path.stem)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cycle",))
    p.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    day = now.astimezone(s.JST).date()
    folder = weight_job.serving(weight_job.HOME, day)
    if folder is None or not (s.artifact_root(ROOT) / day.isoformat() / bundle.below.below.below.years.UNDER_MODEL).is_dir():
        return
    try:
        with c.lock(weight_job.HOME / "cycle.lock"):  # the same lock as the jobs of v37 to v57: never two at once
            out = cycle(day, folder)
    except c.AutomationNotReady as error:
        out = {"status": "NOT_READY", "reason": str(error)}
    if any(out.get(k) for k in ("written", "carried", "pooled", "deepened", "longer", "solved", "apart", "mixed", "netted", "rivalled")) or out["status"] not in ("READY", "DAY_OVER"):
        print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
