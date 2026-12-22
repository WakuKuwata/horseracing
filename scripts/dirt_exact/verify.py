"""Read back dated artifacts, parent selection and earlier API forecasts."""

import argparse
import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from horseracing_api.routers.stable_forecast import load_verified_forecast
from .deploy import ROOT, c, s, runtime, release, j3, PINS, publisher_hashes


def check(folder):
    now = dt.datetime.now(dt.UTC)
    preflight = c.sealed(c.read(folder / "preflight.json"), "report_sha")
    effective = dt.date.fromisoformat(preflight["effective"])
    settings = c.sealed(c.read(release.SETTINGS), "settings_sha")
    plan = release.check()
    verify = release.verify(now.astimezone(s.JST).date())
    c.require(
        not plan["stale_pins"]
        and verify["status"] == "VERIFIED"
        and all(settings["code_hashes"][k] == c.file_sha(k) for k in PINS)
        and preflight["wiring"] == publisher_hashes(),
        "DIRT_EXACT_CODE",
    )
    previous = c.sealed(
        c.read(
            ROOT
            / "artifacts/jrdb-morning-dataset/dirt-podium-release-20261221/fit/postdeploy.json"
        ),
        "report_sha",
    )
    routes = {}
    for stamp, (old, obstacle) in previous["routes"].items():
        day = dt.date.fromisoformat(stamp)
        routes[stamp] = j3._route(day, now)
        expected = old
        if effective <= day < dt.date(2027, 1, 1):
            active = s.release_for(ROOT, day, now=now)
            expected = s.DIRT_EXACT_MODEL
            c.require(
                active["release_sha"] == preflight["release_sha"]
                and active["parent_model"] == old,
                "DIRT_EXACT_PARENT_DRIFT",
            )
            runtime.load(s.dirt_exact_path(ROOT, day, "manifest").parent, active, day)
        c.require(routes[stamp] == (expected, obstacle), "DIRT_EXACT_ROUTE")
    routes[str(effective)] = j3._route(effective, now)
    c.require(routes[str(effective)][0] == s.DIRT_EXACT_MODEL, "DIRT_EXACT_FIRST_DAY")
    count = 0
    for stamp in preflight["results"]:
        day = dt.date.fromisoformat(stamp)
        data = j3._saved_day(s.artifact_root(ROOT), day)
        for model in j3._route(day, now):
            for race, value in data[model].items():
                reply, reason = load_verified_forecast(
                    SimpleNamespace(
                        race_date=day,
                        post_time=dt.datetime.fromisoformat(value["post_at"]),
                    ),
                    race,
                    now=now,
                    obstacle=model in s.OBSTACLE_MODELS,
                )
                c.require(reason is None and reply == value, "DIRT_EXACT_SAVED_DRIFT")
                count += 1
    return c.seal(
        dict(
            at=now.isoformat(),
            routes=routes,
            check=plan,
            result=verify,
            release_sha=preflight["release_sha"],
            preflight_sha=preflight["report_sha"],
            saved=count,
        ),
        "report_sha",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = check(args.folder)
    if args.record:
        c.write(args.folder / "postdeploy.json", result, immutable=True)
    print({k: v for k, v in result.items() if k != "check"})
