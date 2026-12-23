"""v39(馬体重 + 過去の食い違い)の一式・再生・登録・停止。本番に書くのは activate と stop だけで、利用者の承認のあとに使う。

- stage:2 つの半期の記録。親は v38 の一式と、本番の v37 の一式。学習はしない。
- replay:過去の開催日を写しの置き場で朝から通す(朝の v38 → 封印済みの受領が届くたびに v37 → v39)。
  v37 の値が、v38 のないときの再生(stable_weight_stage の replay-v1)と 1 レースも違わないことも見る。
- 画面の変更は display.patch、常駐は jp.horseracing.stable-weight37.plist(同じ名前の置き換え)。手順は specs/236。

    live/.venv/bin/python -m scripts.stable_carry_stage.weight_release replay december 2026-12-20 --staged ... --output ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_weight_stage import bundle as weight_bundle
from scripts.stable_weight_stage import job as v37
from scripts.stable_weight_stage import weight

from . import bundle, release, weight_job

ROOT = c.ROOT
STAGED_V37 = ROOT / "artifacts/stable-weight-stage/staging-v1"
KNOWN_V37 = ROOT / "artifacts/stable-weight-stage/replay-v1"
HALVES = tuple(release.HALVES)


def stage(output, *, v38):
    output = Path(output).resolve()
    c.require(not output.exists(), "WEIGHT_CARRY_OUTPUT_EXISTS")
    out = {}
    for half in HALVES:
        parent, weighed = (c.sealed(c.read(Path(f) / half / m / "manifest.json"), "release_sha")
                           for f, m in ((v38, bundle.MODEL), (STAGED_V37, weight_job.WEIGHT_MODEL)))
        record = weight_job.manifest(parent, weighed)
        ArtifactStore(output / half / weight_job.MODEL).write_json("manifest.json", record)
        weight_job.load(output / half / weight_job.MODEL, dt.date.fromisoformat(record["anchor"]), parent["release_sha"])
        out[half] = record["release_sha"]
    return out


def _staged(staged):
    return {h: c.sealed(c.read(Path(staged).resolve() / h / weight_job.MODEL / "manifest.json"), "release_sha")["release_sha"] for h in HALVES}


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, v38):
    """v38's replay up to its morning publication, then the day's job inside the same disposable folder."""
    staged, out = Path(staged).resolve(), {}

    def rest_of_day(target, half, step, again):
        morning = s.artifact_root(ROOT) / target.isoformat()
        before = r2027._digest_tree(morning)

        def rows_again(*_):  # the shifted day has no saved collection of its own: the same call again
            real, seen = s.artifact_root(ROOT), []
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp).resolve() / "stable-forecast"
                shutil.copytree(real, copy, ignore=lambda path, names: [n for n in names if Path(path) == real and n.startswith("20")])
                with patch.object(s, "artifact_root", lambda _: copy), weight_bundle.place.capture(seen):
                    again()
                first = {p.stem: json.loads(p.read_text())["horses"] for p in (copy / target.isoformat() / weight_bundle.BASE_MODEL).glob("*.json")}
            return pd.concat(seen, ignore_index=True), first

        def receipts(service, race_id, _, field, seen_by, read=weight.published):
            value, why = read(service, str(day.year) + race_id[4:], day, field, seen_by - step)
            return value and {**value, **{k: (dt.datetime.fromisoformat(value[k]) + step).isoformat() for k in ("observed_at", "committed_at")}}, why

        def recent(root, after, until, cutoff, read=weight.recent):
            table, files = read(root, after, until - step, cutoff - step)
            return table.assign(day=pd.to_datetime(table.day) + step), files

        marks = [dt.datetime.fromisoformat(c.read(p)["committed_at"]) + step
                 for p in (v37.SERVICE / day.isoformat() / "automatic184").glob("prediction-*/compute-receipt.committed.json")]
        marks = sorted({m.replace(second=0, microsecond=0) + dt.timedelta(minutes=1) for m in marks})
        dawn = max(dt.datetime.fromisoformat(json.loads(p.read_text())["computed_at"]) for p in (morning / bundle.MODEL).glob("*.json"))
        folder, mine = STAGED_V37 / half / weight_job.WEIGHT_MODEL, staged / half / weight_job.MODEL
        with tempfile.TemporaryDirectory() as tmp, patch.object(weight, "published", receipts), patch.object(weight, "recent", recent):
            home, below = Path(tmp).resolve() / "v39", Path(tmp).resolve() / "v37"

            def call(at, **kwargs):
                return weight_job.cycle(target, folder, home=home, weight_home=below, release=mine, clock=lambda: at, **kwargs)

            first = call(dawn + dt.timedelta(minutes=1), rows_of=v37.regenerate if mode == "december" else rows_again)
            c.require(first["status"] == "READY" and not first["written"] and not first["carried"], f"WEIGHT_CARRY_REPLAY_MORNING {first}")
            same_minute = True
            for at in marks:
                got = call(at)
                same_minute &= sorted(got["written"]) == sorted(got["carried"])
            files = r2027._digest_tree(home)
            again_ = [call(at) for at in marks[::max(1, len(marks) // 10)]]
            c.require(r2027._digest_tree(home) == files and not any(o["carried"] for o in again_), "WEIGHT_CARRY_SECOND_PASS_WROTE")
            c.require(r2027._digest_tree(morning) == before, "WEIGHT_CARRY_MORNING_FILES_CHANGED")
            made, weighed = ({p.stem: c.sealed(c.read(p), "forecast_sha") for p in (h / target.isoformat()).glob("20*.json")} for h in (home, below))
            parent = {p.stem: json.loads(p.read_text()) for p in (morning / bundle.MODEL).glob("*.json")}
        known = c.sealed(c.read(KNOWN_V37 / f"{mode}-{day}.json"), "report_sha")["values"]
        values = {r: c.digest(v["horses"]) for r, v in sorted(weighed.items())}
        c.require(values == known and same_minute and made.keys() == weighed.keys(), "WEIGHT_CARRY_V37_VALUES")
        heads = weight_bundle.HEADS
        c.require(all(h[heads[0]] <= h[heads[1]] <= h[heads[2]] for v in made.values() for h in v["horses"])
                  and all(v["parent_forecast_sha"] == parent[r]["forecast_sha"] for r, v in made.items()), "WEIGHT_CARRY_REPLAY_VALUES")

        def change(other):
            d = {h: np.concatenate([[abs(a[h] - b[h]) for a, b in zip(v["horses"], other[r]["horses"], strict=True)] for r, v in made.items()]) for h in heads}
            return {h: [float(x.mean()), float(x.max())] for h, x in d.items()}

        out.update({"races": len(parent), "written": len(made), "v37_equal_to_its_own_replay": len(values), "calls": len(marks),
                    "values": {r: c.digest(v["horses"]) for r, v in sorted(made.items())},
                    "from_v37": change(weighed), "from_v38": change(parent), "kept": sum(v["kept"]["carry"] for v in made.values())})
        return {"written": len(made)}

    release.replay(mode, day, v38, rest_of_day=rest_of_day)
    return {"mode": mode, "day": day.isoformat(), **out}


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = {("december", "2026-12-19"), ("december", "2026-12-20"), ("shifted", "2026-12-20")}


def _tools():
    return weight_job._code_sha() | {"display.patch": c.file_sha(Path(__file__).resolve().parent / "display.patch")}


def preflight(staged, replays, output):
    seen = {}
    for path in sorted(Path(replays).resolve().glob("*.json")):
        r = c.sealed(c.read(path), "report_sha")
        c.require(r["code"] == weight_job._code_sha() and r["staged"] == _staged(staged) and r["written"] > 0, "WEIGHT_CARRY_REPLAY_IS_OLD")
        seen[r["mode"], r["day"]] = r["report_sha"]
    c.require(REQUIRED <= set(seen), "WEIGHT_CARRY_REPLAYS_MISSING")
    value = c.seal({"tools": _tools(), "staged": _staged(staged), "replays": sorted(seen.values())}, "report_sha")
    c.write(Path(output).resolve(), value, immutable=True)
    return value


def activate(staged, report, effective, *, home=None, now=None):
    """Both halves from `effective` (the second from its own anchor), over the v38 that serves then. Repeating it is harmless."""
    home, now, out = Path(home or weight_job.HOME), now or dt.datetime.now(dt.UTC), {}
    value = c.sealed(c.read(Path(report).resolve()), "report_sha")
    c.require(value["tools"] == _tools() and value["staged"] == _staged(staged), "WEIGHT_CARRY_PREFLIGHT_IS_OLD")
    c.require(now.astimezone(s.JST).date() < effective, "WEIGHT_CARRY_EFFECTIVE_DATE")
    with c.lock(home / "activation.lock"):
        for half in HALVES:
            source = Path(staged).resolve() / half / weight_job.MODEL
            anchor = c.read(source / "manifest.json")["anchor"]
            first = max(effective, dt.date.fromisoformat(anchor))
            parent = s.release_for(ROOT, first, now=now)
            c.require(parent and parent["model_version"] == bundle.MODEL, "WEIGHT_CARRY_V38")
            record = weight_job.load(source, first, parent["release_sha"])
            r2027._copy(source, home / "releases" / anchor)
            r2027._record(home / "releases" / anchor / "active.json", c.seal({
                "model_version": weight_job.MODEL, "release_sha": record["release_sha"], "parent_release_sha": parent["release_sha"],
                "effective_date": first.isoformat(), "valid_until": record["valid_until"], "activated_at": now.isoformat()}, "active_sha"))
            c.require(v37.serving(home, first) == home / "releases" / anchor, "WEIGHT_CARRY_ROUTE")
            out[first.isoformat()] = record["release_sha"]
    return out


def stop(day, *, home=None, now=None):
    """From `day` (today is allowed): no v39 is made or shown; the screen keeps the morning v38."""
    home, now, out = Path(home or weight_job.HOME), now or dt.datetime.now(dt.UTC), []
    with c.lock(home / "activation.lock"):
        for path in sorted((home / "releases").glob("*/active.json")):
            if not path.with_name("stop.json").exists():
                c.write(path.with_name("stop.json"), c.seal({"active_sha": c.sealed(c.read(path), "active_sha")["active_sha"],
                                                             "stop_from": day.isoformat(), "stopped_at": now.isoformat()}, "stop_sha"), immutable=True)
                out.append(path.parent.name)
    c.require(out, "WEIGHT_CARRY_NOTHING_TO_STOP")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("stage")
    q.add_argument("--v38", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("replay")
    q.add_argument("mode", choices=("december", "shifted"))
    q.add_argument("day", type=dt.date.fromisoformat)
    for name in ("staged", "v38", "output"):
        q.add_argument(f"--{name}", required=True)
    q = sub.add_parser("preflight")
    for name in ("staged", "replays", "output"):
        q.add_argument(f"--{name}", required=True)
    q = sub.add_parser("activate")
    q.add_argument("--staged", required=True)
    q.add_argument("--report", required=True)
    q.add_argument("--effective", type=dt.date.fromisoformat, required=True)
    sub.add_parser("stop").add_argument("day", type=dt.date.fromisoformat)
    a = p.parse_args(argv)
    if a.command == "stage":
        out = stage(a.output, v38=a.v38)
    elif a.command == "replay":
        c.require(not Path(a.output).exists(), "WEIGHT_CARRY_OUTPUT_EXISTS")
        out = replay(a.mode, a.day, a.staged, a.v38)
        c.write(Path(a.output).resolve(), c.seal({**out, "staged": _staged(a.staged), "code": weight_job._code_sha()}, "report_sha"), immutable=True)
    elif a.command == "preflight":
        out = preflight(a.staged, a.replays, a.output)
    elif a.command == "activate":
        out = activate(a.staged, a.report, a.effective)
    else:
        out = stop(a.day)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
