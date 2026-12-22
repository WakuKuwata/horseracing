"""Replay and install the dated hurdle podium over the active half-year model."""

import argparse
import datetime as dt
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release
from scripts.stable_rollover221 import j3_release as j3


from . import runtime, train

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
KIND = "OBSTACLE_FIELD_JOINT_10_V1"
PINS = tuple(
    str(HERE / name) for name in ("__init__.py", "runtime.py", "model.py", "history.py")
) + (str(Path(runtime.a.__file__).resolve()),)
PATCH = HERE / "wiring.patch"
BASE = HERE / "before.txt"
AFTER = HERE / "after.txt"


def patch_set():
    original = release._patch_set
    return patch.object(
        release,
        "_patch_set",
        lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind),
    )


@contextmanager
def wiring():
    if not release._matches(BASE):
        c.require(hasattr(s, "OBSTACLE_FIELD_MODEL"), "OBSTACLE_FIELD_WIRING_UNKNOWN")
        yield
        return
    with patch.object(j3, "BASE_SHAS", BASE), j3.live_patch(PATCH, AFTER):
        yield


def publisher_hashes():
    hashes = {name: c.file_sha(ROOT / name) for name in j3.MODULES}
    return j3._shas(AFTER) if hashes == j3._shas(BASE) else hashes


def rollback(folder):
    root = s.artifact_root(ROOT) / "releases" / s.OBSTACLE_FIELD_MODEL
    c.require(not any(root.glob("*/active.json")), "OBSTACLE_FIELD_ALREADY_ACTIVE")
    c.require(
        c.sealed(c.read(folder / "wiring" / "release.json"), "release_sha")["kind"]
        == KIND,
        "OBSTACLE_FIELD_WRONG_ROLLBACK",
    )
    with patch_set():
        return release.rollback(folder / "wiring")


def apply(folder):
    report = c.sealed(c.read(folder / "preflight.json"), "report_sha")
    with wiring():
        validate(folder, dt.date.fromisoformat(report["effective"]))
    with patch_set():
        return release._patch_release(
            folder / "wiring",
            today=None,
            kind=KIND,
            allow_meeting_day=False,
            settings_extra=PINS,
        )


def manifest(folder, day, now):
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    parent = s.obstacle_parent_for(ROOT, day, now=now)
    c.require(
        parent
        and parent["model_version"] == s.OBSTACLE_HALFYEAR_MODEL
        and parent["valid_until"] == fit["valid_until"]
        and parent["release_sha"]
        == "43cc7be14c7559a792cde6794c454ea1b6602e21e6d62ef3c9fbb37b55074588"
        and all(c.file_sha(path) == sha for path, sha in fit["sources"].items())
        and fit["trainer_sha"] == c.file_sha(train.__file__),
        "OBSTACLE_FIELD_UNVERIFIED_PARENT_OR_FIT",
    )
    return c.seal(
        dict(
            model=s.OBSTACLE_FIELD_MODEL,
            anchor=fit["anchor"],
            valid_until=fit["valid_until"],
            fit_sha=fit["fit_sha"],
            runtime_sha=c.file_sha(runtime.__file__),
            model_year=day.year,
            track_code=s.OBSTACLE_TRACK_CODE,
            target_market_prices_used=False,
            parent_model=parent["model_version"],
            parent_release_sha=parent["release_sha"],
            base_release_sha=parent["base_release_sha"],
        ),
        "release_sha",
    )


def marker(record, day, now):
    c.require(
        now.astimezone(s.JST).date() < day
        and record["anchor"] <= day.isoformat() < record["valid_until"],
        "OBSTACLE_FIELD_EFFECTIVE_DATE",
    )
    return c.seal(
        dict(
            model_version=record["model"],
            activated_at=now.isoformat(),
            effective_date=day.isoformat(),
            **{k: record[k] for k in runtime.BIND},
        ),
        "active_sha",
    )


def install(folder, record, day, now):
    dest = s.obstacle_field_path(ROOT, day, "manifest").parent
    active = marker(record, day, now)
    c.require(
        not any(p.is_symlink() for p in (dest, *dest.parents))
        and not (dest / "active.json").exists()
        and not (dest / "stop.json").exists(),
        "OBSTACLE_FIELD_OCCUPIED",
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("history.parquet", "fit.json", "manifest.json"):
        path = dest / name
        if not path.exists():
            with path.open("xb") as writer, (folder / name).open("rb") as reader:
                shutil.copyfileobj(reader, writer)
        c.require(
            c.file_sha(path) == c.file_sha(folder / name),
            "OBSTACLE_FIELD_INSTALL_CONFLICT",
        )
    runtime.load(dest, active, day)
    c.write(dest / "active.json", active, immutable=True)
    c.require(
        s.obstacle_release_for(ROOT, day, now=now) == active, "OBSTACLE_FIELD_ROUTE"
    )
    return active


def replay(folder, record, day, mutate):
    real = s.artifact_root(ROOT)
    saved = j3._saved_day(real, day)
    parent = record["parent_model"]
    child = s.OBSTACLE_FIELD_MODEL
    settings = c.sealed(c.read(j3.rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory
        and c.file_sha(collection) == state["collection_file_sha"],
        "OBSTACLE_FIELD_COLLECTION",
    )
    stamps = {item["input_as_of"] for item in saved[parent].values()}
    c.require(len(stamps) == 1, "OBSTACLE_FIELD_CLOCK")
    now = dt.datetime.fromisoformat(stamps.pop())
    posts = {
        rid: dt.datetime.fromisoformat(v["post_at"]) for rid, v in saved[parent].items()
    }
    members = forecast._member_subset(collection.parent, now, required=False)
    members = {k: members[k] for k in sorted(forecast.morning.KINDS)}
    rows, declared = forecast._forecast_rows(
        day, members, now, posts, now, (s.OBSTACLE_TRACK_CODE,)
    )
    if mutate:
        rows = rows.assign(
            **runtime.v8.ODDS_PROBE, jra_place_odds=77.1, odds10_place=19.9
        )
    proof = {}
    predict = runtime.predict

    def run(*args, **kwargs):
        output, report = predict(*args, **kwargs)
        proof.update(report)
        return output, report

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(
            real,
            root,
            ignore=lambda path, names: [
                n
                for n in names
                if n.endswith(".lock")
                or (Path(path) == real and n.startswith("20"))
                or (Path(path) == real / "releases" and n == child)
            ],
        )
        with (
            patch.object(s, "artifact_root", lambda root_arg: root),
            patch.object(runtime, "predict", run),
        ):
            # The parent may itself have been registered the day before this replay.
            activation = dt.datetime.combine(day, dt.time.min, s.JST) - dt.timedelta(
                seconds=1
            )
            install(folder, record, day, activation)
            result = forecast._publish_obstacle(
                day, rows, posts, declared, members, now, now, lambda: now
            )
            c.require(
                result["races_written"] == len(posts)
                and result["model_version"] == child,
                f"OBSTACLE_FIELD_REPLAY {result}",
            )
            written = j3._saved_day(root, day)
            prior = {k: v["horses"] for k, v in saved[parent].items()}
            c.require(
                prior == {k: v["horses"] for k, v in written[parent].items()}
                and not proof["field_held"],
                "OBSTACLE_FIELD_PARENT_DRIFT",
            )
            outputs = {}
            from horseracing_api.routers.stable_forecast import load_verified_forecast

            for race, post in posts.items():
                value, reason = load_verified_forecast(
                    SimpleNamespace(race_date=day, post_time=post),
                    race,
                    now=now + dt.timedelta(hours=1),
                    obstacle=True,
                )
                c.require(
                    reason is None and value == written[child][race],
                    "OBSTACLE_FIELD_API",
                )
                outputs[race] = value["horses"]
                c.require(
                    value["model_version"] == child
                    and (outputs[race] != prior[race])
                    == (proof["field_two"][race] > 0),
                    "OBSTACLE_FIELD_APPLICATION",
                )
            return dict(
                races=len(posts),
                runners=len(rows),
                two=proof["field_two"],
                joint=proof["field_joint"],
                last=proof["field_history_last"],
                output_sha=c.digest(outputs),
                parent_output_sha=c.digest(prior),
                collection_sha=state["collection_file_sha"],
            )


def worker(folder, record, day, mutate):
    with wiring():
        return replay(folder, record, day, mutate)


def preflight(folder, day, days):
    with wiring():
        record = manifest(folder, day, dt.datetime.now(dt.UTC))
        c.write(folder / "manifest.json", record, immutable=True)
        results = {}
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = {
                (d, mutate): pool.submit(worker, folder, record, d, mutate)
                for d in days
                for mutate in (False, True)
            }
            for d in days:
                normal = jobs[d, False].result()
                c.require(normal == jobs[d, True].result(), "OBSTACLE_FIELD_ODDS_DRIFT")
                results[d.isoformat()] = normal
                print(d, normal, flush=True)
        c.require(
            len(results) >= 2
            and any(r["joint"] for r in results.values())
            and any(not r["joint"] for r in results.values()),
            "OBSTACLE_FIELD_REPLAY_REQUIRED",
        )
        c.write(
            folder / "preflight.json",
            c.seal(
                dict(
                    release_sha=record["release_sha"],
                    effective=day.isoformat(),
                    results=results,
                    odds_invariant=True,
                    wiring=publisher_hashes(),
                ),
                "report_sha",
            ),
            immutable=True,
        )


def validate(folder, day):
    now = dt.datetime.now(dt.UTC)
    report = c.sealed(c.read(folder / "preflight.json"), "report_sha")
    record = manifest(folder, day, now)
    c.require(
        report["release_sha"] == record["release_sha"]
        and report["effective"] == day.isoformat()
        and report["odds_invariant"]
        and len(report["results"]) >= 2
        and report["wiring"] == publisher_hashes()
        and not release.check()["stale_pins"],
        "OBSTACLE_FIELD_PREFLIGHT",
    )
    c.require(
        s.obstacle_release_for(ROOT, day, now=now)["release_sha"]
        == record["parent_release_sha"],
        "OBSTACLE_FIELD_ROUTE_CHANGED",
    )
    return record, now


def activate(folder, day):
    with j3._activation_locks():
        record, now = validate(folder, day)
        settings = c.sealed(c.read(release.SETTINGS), "settings_sha")
        c.require(
            all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS)
            and publisher_hashes()
            == {name: c.file_sha(ROOT / name) for name in j3.MODULES},
            "OBSTACLE_FIELD_RUNTIME_NOT_DEPLOYED",
        )
        return install(folder, record, day, now)


def stop(day):
    with j3._activation_locks():
        now = dt.datetime.now(dt.UTC)
        active = s.obstacle_release_for(ROOT, day, now=now)
        c.require(
            active
            and active["model_version"] == s.OBSTACLE_FIELD_MODEL
            and now.astimezone(s.JST).date() < day,
            "OBSTACLE_FIELD_STOP_DATE",
        )
        value = c.seal(
            dict(
                active_sha=active["active_sha"],
                stopped_at=now.isoformat(),
                stop_from=day.isoformat(),
            ),
            "stop_sha",
        )
        c.write(s.obstacle_field_path(ROOT, day, "stop"), value, immutable=True)
        c.require(
            s.obstacle_release_for(ROOT, day, now=now)["release_sha"]
            == active["parent_release_sha"],
            "OBSTACLE_FIELD_STOP_FAILED",
        )
        return value


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["preflight", "apply", "activate", "stop", "rollback"]
    )
    p.add_argument("folder", type=Path)
    p.add_argument("effective", type=dt.date.fromisoformat)
    p.add_argument("days", nargs="*", type=dt.date.fromisoformat)
    args = p.parse_args()
    folder = args.folder.resolve()
    if args.action == "preflight":
        preflight(folder, args.effective, args.days)
    elif args.action == "apply":
        print(apply(folder)["settings_sha_after"])
    elif args.action == "rollback":
        print(rollback(folder))
    elif args.action == "activate":
        print(activate(folder, args.effective))
    else:
        print(stop(args.effective))
