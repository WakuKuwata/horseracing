"""v61(馬体重入りの v45 + v60 と同じ点数・旧モデルの値・2 本のネットの点数)の一式・再生・登録・停止。本番に書くのは activate と stop だけで、利用者の承認のあとに使う。

- stage:2 つの半期の記録。親は v60 の一式と、本番の v57 の一式。学習はしない。
- replay:過去の開催日を写しの置き場で朝から通す(朝の v60 → 封印済みの受領が届くたびに v37 → … → v55 → v57 → v61)。236 の再生の手順を
  そのまま使い、v57(と下の版)の値が、v60 のないときの再生と 1 レースも違わないことも見る。
- 画面の変更は display.patch、常駐は jp.horseracing.stable-weight37.plist(同じ名前の置き換え)。手順は specs/252。

    live/.venv/bin/python -m scripts.stable_rival_net.weight_release replay december 2026-12-20 --staged ... --v60 ... --output ...
"""


from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_carry_stage import weight_release as day_replay
from scripts.stable_old_mix import weight_job as v55
from scripts.stable_old_mix import weight_release as v55_release
from scripts.stable_race_net import weight_job as v57
from scripts.stable_race_net import weight_release as below
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_people_stage import weight_release as v51_release
from scripts.stable_run_pool import weight_job as v41
from scripts.stable_run_pool import weight_release as v41_release
from scripts.stable_run_reading import weight_release as v43_release
from scripts.stable_run_years import weight_job as v45
from scripts.stable_run_years import weight_release as v45_release
from scripts.stable_weight_stage import job as v37

from . import bundle, release, weight_job

ROOT = c.ROOT
STAGED_V57 = ROOT / "artifacts/stable-race-net/weight-staging-v1"
KNOWN_V57 = ROOT / "artifacts/stable-race-net/weight-replay-v1"
HALVES = tuple(release.HALVES)


def stage(output, *, v60):
    output = Path(output).resolve()
    c.require(not output.exists(), "WEIGHT_RIVAL_NET_OUTPUT_EXISTS")
    out = {}
    for half in HALVES:
        parent, under = (c.sealed(c.read(Path(f) / half / m / "manifest.json"), "release_sha")
                          for f, m in ((v60, bundle.MODEL), (STAGED_V57, weight_job.NET_MODEL)))
        record = weight_job.manifest(parent, under)
        ArtifactStore(output / half / weight_job.MODEL).write_json("manifest.json", record)
        weight_job.load(output / half / weight_job.MODEL, dt.date.fromisoformat(record["anchor"]), parent["release_sha"])
        out[half] = record["release_sha"]
    return out


def _staged(staged):
    return {h: c.sealed(c.read(Path(staged).resolve() / h / weight_job.MODEL / "manifest.json"), "release_sha")["release_sha"] for h in HALVES}


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, v60):
    """236's own replay of a day, with v60's morning under it and v61's job in place of v39's."""
    half, lower, spread = "2026H2" if mode == "december" else "2027H1", {}, []

    def cycle(target, folder, *, home, **kwargs):
        """v61's job as 236's replay calls it: v39 to v57 beside it, from their own bundles. `carried` is what that replay counts."""
        gaps, pools, deep, longer, solved, apart, mixed, beside = (Path(home).with_name(n) for n in ("v39-own", "v41-own", "v43-own", "v45-own", "v49-own", "v51-own", "v55-own", "v57-own"))
        own = {gaps: v41_release.STAGED_V39 / half / v41.GAP_MODEL, pools: v43_release.STAGED_V41 / half / v41.MODEL,
               deep: v45_release.STAGED_V43 / half / v45.READING_MODEL, longer: v51_release.below.STAGED_V45 / half / v45.MODEL,
               solved: v51_release.STAGED_V49 / half / v51_release.weight_job.ABILITY_MODEL, apart: v55_release.STAGED_V51 / half / v55.PEOPLE_MODEL,
               mixed: below.STAGED_V55 / half / v55.MODEL, beside: STAGED_V57 / half / v57.MODEL}
        with patch.object(v37, "serving", lambda where, _: own.get(Path(where))):
            out = weight_job.cycle(target, folder, home=home, net_home=beside, mix_home=mixed, people_home=apart, ability_home=solved, years_home=longer, reading_home=deep, pool_home=pools,
                                   gap_home=gaps, **kwargs)
        c.require(sorted(out["rivalled"]) == sorted(out["netted"]) == sorted(out["mixed"]) == sorted(out["apart"]) == sorted(out["solved"]) == sorted(out["longer"]) == sorted(out["carried"]), f"WEIGHT_RIVAL_NET_LATE {out}")
        for path in sorted((beside / target.isoformat()).glob("20*.json")):
            if path.stem not in lower:
                lower[path.stem] = c.sealed(c.read(path), "forecast_sha")
                mine = c.sealed(c.read(Path(home) / target.isoformat() / path.name), "forecast_sha")
                c.require(mine["net_forecast_sha"] == lower[path.stem]["forecast_sha"], "WEIGHT_RIVAL_NET_BELOW")
                spread.extend(abs(a["win_probability"] - b["win_probability"]) for a, b in zip(mine["horses"], lower[path.stem]["horses"], strict=True))
        return out

    names = SimpleNamespace(MODEL=weight_job.MODEL, WEIGHT_MODEL=weight_job.WEIGHT_MODEL, cycle=cycle)
    morning = SimpleNamespace(MODEL=bundle.MODEL)
    whole = SimpleNamespace(replay=release.replay)
    with patch.object(day_replay, "weight_job", names), patch.object(day_replay, "bundle", morning), patch.object(day_replay, "release", whole):
        out = day_replay.replay(mode, day, staged, v60)
    known = c.sealed(c.read(KNOWN_V57 / f"{mode}-{day}.json"), "report_sha")["values"]
    c.require({r: c.digest(v["horses"]) for r, v in sorted(lower.items())} == known, "WEIGHT_RIVAL_NET_V57_VALUES")
    out["from_v60"] = out.pop("from_v38")
    return {**out, "v57_equal_to_its_own_replay": len(known), "win_change_from_v57": [sum(spread) / len(spread), max(spread)]}


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED


def _tools():
    return weight_job._code_sha() | {"display.patch": c.file_sha(Path(__file__).resolve().parent / "display.patch")}


def preflight(staged, replays, output):
    seen = {}
    for path in sorted(Path(replays).resolve().glob("*.json")):
        r = c.sealed(c.read(path), "report_sha")
        c.require(r["code"] == weight_job._code_sha() and r["staged"] == _staged(staged) and r["written"] > 0, "WEIGHT_RIVAL_NET_REPLAY_IS_OLD")
        seen[r["mode"], r["day"]] = r["report_sha"]
    c.require(REQUIRED <= set(seen), "WEIGHT_RIVAL_NET_REPLAYS_MISSING")
    value = c.seal({"tools": _tools(), "staged": _staged(staged), "replays": sorted(seen.values())}, "report_sha")
    c.write(Path(output).resolve(), value, immutable=True)
    return value


def activate(staged, report, effective, *, home=None, now=None):
    """Both halves from `effective` (the second from its own anchor), over the v60 that serves then. Repeating it is harmless."""
    home, now, out = Path(home or weight_job.HOME), now or dt.datetime.now(dt.UTC), {}
    value = c.sealed(c.read(Path(report).resolve()), "report_sha")
    c.require(value["tools"] == _tools() and value["staged"] == _staged(staged), "WEIGHT_RIVAL_NET_PREFLIGHT_IS_OLD")
    c.require(now.astimezone(s.JST).date() < effective, "WEIGHT_RIVAL_NET_EFFECTIVE_DATE")
    with c.lock(home / "activation.lock"):
        for half in HALVES:
            source = Path(staged).resolve() / half / weight_job.MODEL
            anchor = c.read(source / "manifest.json")["anchor"]
            first = max(effective, dt.date.fromisoformat(anchor))
            parent = s.release_for(ROOT, first, now=now)
            c.require(parent and parent["model_version"] == bundle.MODEL, "WEIGHT_RIVAL_NET_V60")
            record = weight_job.load(source, first, parent["release_sha"])
            r2027._copy(source, home / "releases" / anchor)
            r2027._record(home / "releases" / anchor / "active.json", c.seal({
                "model_version": weight_job.MODEL, "release_sha": record["release_sha"], "parent_release_sha": parent["release_sha"],
                "effective_date": first.isoformat(), "valid_until": record["valid_until"], "activated_at": now.isoformat()}, "active_sha"))
            c.require(v37.serving(home, first) == home / "releases" / anchor, "WEIGHT_RIVAL_NET_ROUTE")
            out[first.isoformat()] = record["release_sha"]
    return out


def stop(day, *, home=None, now=None):
    """From `day` (today is allowed): no v61 is made; the screen keeps the morning v60."""
    return below.stop(day, home=home or weight_job.HOME, now=now)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("stage")
    q.add_argument("--v60", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("replay")
    q.add_argument("mode", choices=("december", "shifted"))
    q.add_argument("day", type=dt.date.fromisoformat)
    for name in ("staged", "v60", "output"):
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
        out = stage(a.output, v60=a.v60)
    elif a.command == "replay":
        c.require(not Path(a.output).exists(), "WEIGHT_RIVAL_NET_OUTPUT_EXISTS")
        out = replay(a.mode, a.day, a.staged, a.v60)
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
