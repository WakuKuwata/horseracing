"""Preflight, install and date-bound the approved rolling turf release."""

import datetime as dt
from contextlib import nullcontext
from types import SimpleNamespace
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
import shutil
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as s, stable_slots
from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover221 import j3_release as j3
from scripts.native_refresh206 import release as release
from . import runtime, train

HERE = Path(__file__).resolve().parent
ROOT = c.ROOT
KIND = "TURF_ROLLING_ALL3_V1"


def patch_set():
    files = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
    original = release._patch_set
    return patch.object(
        release, "_patch_set", lambda kind: files if kind == KIND else original(kind)
    )


def rollback(folder):
    root = s.artifact_root(ROOT) / "releases" / s.TURF_ROLLING_MODEL
    c.require(not any(root.glob("*/active.json")), "TURF_ROLLING_ALREADY_ACTIVE")
    c.require(
        c.sealed(c.read(folder / "wiring" / "release.json"), "release_sha")["kind"]
        == KIND,
        "TURF_ROLLING_WRONG_ROLLBACK",
    )
    with patch_set():
        return release.rollback(folder / "wiring")


def apply(folder):
    with patch_set():
        return release._patch_release(
            folder / "wiring",
            today=None,
            kind=KIND,
            allow_meeting_day=False,
            settings_extra=tuple(
                str(HERE / name) for name in ("__init__.py", "runtime.py")
            ),
        )


def manifest(folder, day, now):
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    parent = s.flat_parent_for(ROOT, day, now=now)
    expected = s.FLAT_EXPOSURE_SPECIALIST_MODEL
    if fit["anchor"] == "2027-01-01":
        from scripts.stable_rollover221 import v24_extension as x26

        expected = x26.MODEL
        c.require(
            parent
            and parent["model_version"] == expected
            and fit["inputs"]["covered_through"] == fit["cutoff"],
            "TURF_ROLLING_X26_NOT_READY",
        )
        x26.load(ROOT, parent, s.turf_clock_profile_activation(ROOT, now=now))
    c.require(
        parent
        and parent["model_version"] == expected
        and parent["valid_until"] == fit["valid_until"]
        and fit["trainer_sha"] == c.file_sha(train.__file__)
        and fit["validation"] == train.evidence(),
        "TURF_ROLLING_UNVERIFIED_PARENT_OR_FIT",
    )
    return c.seal(
        dict(
            model=s.TURF_ROLLING_MODEL,
            anchor=fit["anchor"],
            valid_until=fit["valid_until"],
            fit_sha=fit["fit_sha"],
            runtime_sha=c.file_sha(runtime.__file__),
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
        "TURF_ROLLING_EFFECTIVE_DATE",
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
    dest = s.turf_rolling_path(ROOT, day, "manifest").parent
    active = marker(record, day, now)
    runtime.load(folder, active, day)
    c.require(
        not any(p.is_symlink() for p in (dest, *dest.parents))
        and not (dest / "active.json").exists()
        and not (dest / "stop.json").exists(),
        "TURF_ROLLING_OCCUPIED",
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("ledger.parquet", "fit.json", "manifest.json"):
        path = dest / name
        if not path.exists():
            with path.open("xb") as writer, (folder / name).open("rb") as reader:
                shutil.copyfileobj(reader, writer)
        c.require(
            c.file_sha(path) == c.file_sha(folder / name),
            "TURF_ROLLING_INSTALL_CONFLICT",
        )
    runtime.load(dest, active, day)
    c.write(dest / "active.json", active, immutable=True)
    c.require(s.release_for(ROOT, day, now=now) == active, "TURF_ROLLING_ROUTE")
    return active


def replay(folder, record, day, mutate):
    real = s.artifact_root(ROOT)
    saved = j3._saved_day(real, day)
    parent = record["parent_model"]
    child = s.TURF_ROLLING_MODEL
    settings = c.sealed(c.read(j3.rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory
        and c.file_sha(collection) == state["collection_file_sha"],
        "TURF_ROLLING_COLLECTION",
    )
    stamps = {item["input_as_of"] for item in saved[parent].values()}
    c.require(len(stamps) == 1, "TURF_ROLLING_CLOCK")
    now = dt.datetime.fromisoformat(stamps.pop())
    obstacle = s.obstacle_release_for(ROOT, day, now=now)["model_version"]
    original = forecast._forecast_rows
    tracks = {}
    proof = {}
    correct = runtime.correct

    def run(*args, **kwargs):
        output, report = correct(*args, **kwargs)
        proof.update(report)
        return output, report

    def cards(*args, **kwargs):
        rows, count = original(*args, **kwargs)
        tracks.update(rows.groupby("race_id").track_code.first().to_dict())
        if mutate:
            rows = rows.assign(
                win_odds=111.1,
                place_odds=77.0,
                jra_win_odds=222.0,
                jra_place_odds=80.0,
                jra_place_odds_low=50.0,
                jra_place_odds_high=66.0,
                place_odds_min=20.0,
                place_odds_max=33.0,
                odds10_win=25.0,
            )
        return rows, count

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
        # Reuse the already published, immutable ancestor files. The v24 chain
        # must still be evaluated from scratch to obtain the current parent.
        for name in saved:
            if name not in (child, parent) and name not in s.OBSTACLE_MODELS:
                source = real / day.isoformat() / name
                shutil.copytree(source, root / day.isoformat() / name)
        with (
            patch.object(s, "artifact_root", lambda root_arg: root),
            patch.object(
                forecast,
                "import_module",
                side_effect=RuntimeError("shadow disabled in replay"),
            ),
            patch.object(forecast, "_forecast_rows", cards),
            patch.object(runtime, "correct", run),
        ):
            install(folder, record, day, now - dt.timedelta(days=1))
            result = forecast.publish(
                day,
                collection.parent,
                clock=lambda: now,
                runs=Path(settings["artifact_root"]),
            )
            c.require(
                result["races_written"] == len(saved[parent]),
                f"TURF_ROLLING_REPLAY {result}",
            )
            written = j3._saved_day(root, day)
            for model in (parent, obstacle):
                before = {k: v["horses"] for k, v in saved.get(model, {}).items()}
                after = {k: v["horses"] for k, v in written.get(model, {}).items()}
                c.require(before == after, f"TURF_ROLLING_EXISTING_DRIFT {model}")
            turf = {r for r, v in tracks.items() if v == 1}
            c.require(
                turf and set(proof["applied"]) == turf and not proof["held"],
                f"TURF_ROLLING_FALLBACK {proof.get('held')}",
            )
            outputs = {}
            for race, prior in saved[parent].items():
                forecast_read = stable_slots.read_probability(
                    ROOT, day, race, now=now + dt.timedelta(hours=1)
                )
                from horseracing_api.routers.stable_forecast import (
                    load_verified_forecast,
                )

                api_value, reason = load_verified_forecast(
                    SimpleNamespace(
                        race_date=day,
                        post_time=dt.datetime.fromisoformat(prior["post_at"]),
                    ),
                    race,
                    now=now + dt.timedelta(hours=1),
                    obstacle=False,
                )
                c.require(
                    reason is None and api_value == forecast_read,
                    "TURF_ROLLING_API_MISMATCH",
                )
                outputs[race] = forecast_read["horses"]
                c.require(
                    forecast_read["model_version"] == child
                    and (outputs[race] != prior["horses"]) == (race in turf),
                    "TURF_ROLLING_SURFACE",
                )
            return dict(
                turf=len(turf),
                dirt=len(outputs) - len(turf),
                obstacle=len(saved.get(obstacle, {})),
                output_sha=c.digest(outputs),
                collection_sha=state["collection_file_sha"],
            )


def wiring():
    # After J5 activation use the running, pinned publisher. Only an initial
    # preflight before v29 installation needs the in-process code overlay.
    if hasattr(s, "TURF_ROLLING_MODEL"):
        return nullcontext()
    return j3.live_patch(HERE / "wiring.patch", HERE / "after.txt")


def publisher_hashes():
    if j3.tree(HERE / "after.txt") == "base":
        return j3._shas(HERE / "after.txt")
    return {name: c.file_sha(ROOT / name) for name in j3.MODULES}


def worker(folder, record, day, mutate):
    with wiring():
        return replay(folder, record, day, mutate)


def preflight(folder, day, days):
    with wiring():
        record = manifest(folder, day, dt.datetime.now(dt.UTC))
        c.write(folder / "manifest.json", record, immutable=True)
        results = {}
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs = {
                (d, mutate): pool.submit(worker, folder, record, d, mutate)
                for d in days
                for mutate in (False, True)
            }
            for d in days:
                normal = jobs[d, False].result()
                c.require(normal == jobs[d, True].result(), "TURF_ROLLING_ODDS_DRIFT")
                results[d.isoformat()] = normal
                print(d, normal, flush=True)
        c.require(len(results) >= 2, "TURF_ROLLING_REPLAY_REQUIRED")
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


def activate(folder, day):
    with j3._activation_locks():
        now = dt.datetime.now(dt.UTC)
        report = c.sealed(c.read(folder / "preflight.json"), "report_sha")
        record = manifest(folder, day, now)
        c.require(
            report["release_sha"] == record["release_sha"]
            and report["effective"] == day.isoformat()
            and report["odds_invariant"]
            and len(report["results"]) >= 2
            and report["wiring"]
            == {name: c.file_sha(ROOT / name) for name in j3.MODULES}
            and not release.check()["stale_pins"],
            "TURF_ROLLING_PREFLIGHT",
        )
        c.require(
            s.release_for(ROOT, day, now=now)["release_sha"]
            == record["parent_release_sha"],
            "TURF_ROLLING_ROUTE_CHANGED",
        )
        return install(folder, record, day, now)


def stop(day):
    with j3._activation_locks():
        now = dt.datetime.now(dt.UTC)
        active = s.turf_rolling_for(ROOT, day, now=now)
        c.require(
            active and now.astimezone(s.JST).date() < day, "TURF_ROLLING_STOP_DATE"
        )
        value = c.seal(
            dict(
                active_sha=active["active_sha"],
                stopped_at=now.isoformat(),
                stop_from=day.isoformat(),
            ),
            "stop_sha",
        )
        c.write(s.turf_rolling_path(ROOT, day, "stop"), value, immutable=True)
        c.require(
            s.release_for(ROOT, day, now=now)["release_sha"]
            == active["parent_release_sha"],
            "TURF_ROLLING_STOP_FAILED",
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
        c.sealed(c.read(folder / "preflight.json"), "report_sha")
        print(apply(folder)["settings_sha_after"])
    elif args.action == "rollback":
        print(rollback(folder))
    elif args.action == "activate":
        print(activate(folder, args.effective))
    else:
        print(stop(args.effective))
