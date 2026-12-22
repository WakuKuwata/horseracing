"""Read-only check of live version selection, artifacts and previously saved predictions."""

import argparse
import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from horseracing_api.routers.stable_forecast import load_verified_forecast
from .deploy import ROOT, c, s, runtime, release, j3, PINS


def check(folder):
    now = dt.datetime.now(dt.UTC)
    report = c.sealed(c.read(folder / "preflight.json"), "report_sha")
    effective = dt.date.fromisoformat(report["effective"])
    plan = release.check()
    verify = release.verify(now.astimezone(s.JST).date())
    c.require(
        not plan["stale_pins"] and verify["status"] == "VERIFIED",
        "HURDLE_FIELD_RUNTIME_CHECK",
    )
    settings = c.sealed(c.read(release.SETTINGS), "settings_sha")
    c.require(
        all(settings["code_hashes"][p] == c.file_sha(p) for p in PINS),
        "HURDLE_FIELD_PINS",
    )
    routes = {}
    for stamp in [
        "2026-12-20",
        "2026-12-21",
        "2026-12-22",
        "2026-12-26",
        "2026-12-27",
        "2026-12-31",
        "2027-01-01",
    ]:
        day = dt.date.fromisoformat(stamp)
        active = s.obstacle_release_for(ROOT, day, now=now)
        routes[stamp] = j3._route(day, now)
        if effective <= day < dt.date(2027, 1, 1):
            c.require(
                routes[stamp] == (s.DIRT_ROLLING_MODEL, s.OBSTACLE_FIELD_MODEL)
                and active["release_sha"] == report["release_sha"],
                "HURDLE_FIELD_ROUTE",
            )
            dest = s.obstacle_field_path(ROOT, day, "manifest").parent
            runtime.load(dest, active, day)
        else:
            c.require(
                active["model_version"]
                == (
                    s.OBSTACLE_HALFYEAR_MODEL
                    if day < effective
                    else s.OBSTACLE_COLLATERAL_MODEL
                ),
                "HURDLE_FIELD_BOUNDARY",
            )
    for stamp, record in report["results"].items():
        day = dt.date.fromisoformat(stamp)
        saved = j3._saved_day(s.artifact_root(ROOT), day)[s.OBSTACLE_HALFYEAR_MODEL]
        before = {}
        for race, v in saved.items():
            api, reason = load_verified_forecast(
                SimpleNamespace(
                    race_date=day, post_time=dt.datetime.fromisoformat(v["post_at"])
                ),
                race,
                now=now,
                obstacle=True,
            )
            c.require(reason is None and api == v, "HURDLE_FIELD_SAVED_DRIFT")
            before[race] = api["horses"]
        c.require(
            c.digest(before) == record["parent_output_sha"], "HURDLE_FIELD_PARENT_SHA"
        )
    result = c.seal(
        dict(
            at=now.isoformat(),
            routes=routes,
            check=plan,
            result=verify,
            release_sha=report["release_sha"],
            preflight_sha=report["report_sha"],
            past_days_verified=len(report["results"]),
        ),
        "report_sha",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = check(args.folder)
    if args.record:
        c.write(args.folder / "postdeploy.json", result, immutable=True)
    print(result)
