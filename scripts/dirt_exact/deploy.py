"""Replay and install the individual second and third heads over v32."""

import argparse
import datetime as dt
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from horseracing_eval import stable_forecast as s, stable_slots

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release
from scripts.stable_rollover221 import j3_release as j3
from scripts.turf_rolling import deploy as turf

from scripts.dirt_rolling import deploy as dirt
from scripts.turf_podium import deploy as podium
from scripts.dirt_podium import deploy as parent_deploy
from . import runtime, train

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
KIND = "DIRT_EXACT_DIRECT_FIXED_10_V1"
PINS = tuple(
    str(HERE / name)
    for name in ("__init__.py", "runtime.py", "model.py", "features.py")
)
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
        c.require(hasattr(s, "DIRT_EXACT_MODEL"), "DIRT_EXACT_WIRING_UNKNOWN")
        yield
        return
    with patch.object(j3, "BASE_SHAS", BASE), j3.live_patch(PATCH, AFTER):
        yield


def publisher_hashes():
    hashes = {name: c.file_sha(ROOT / name) for name in j3.MODULES}
    return j3._shas(AFTER) if hashes == j3._shas(BASE) else hashes


def rollback(folder):
    root = s.artifact_root(ROOT) / "releases" / s.DIRT_EXACT_MODEL
    c.require(not any(root.glob("*/active.json")), "DIRT_EXACT_ALREADY_ACTIVE")
    c.require(
        c.sealed(c.read(folder / "wiring" / "release.json"), "release_sha")["kind"]
        == KIND,
        "DIRT_EXACT_WRONG_ROLLBACK",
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
    parent = s.dirt_exact_parent_for(ROOT, day, now=now)
    c.require(
        parent
        and parent["model_version"] == s.DIRT_PODIUM_MODEL
        and parent["valid_until"] == fit["valid_until"]
        and parent["anchor"] == fit["anchor"]
        and fit["trainer_sha"] == c.file_sha(train.__file__)
        and fit["odds_invariant"]
        and fit["recipe"] == runtime.model.RECIPE
        and parent["release_sha"]
        == "e8d175b20dd9b95c80c4eb67bad864a93b625f24814a6429ff9630a3dd60a434",
        "DIRT_EXACT_UNVERIFIED_PARENT_OR_FIT",
    )
    return c.seal(
        dict(
            model=s.DIRT_EXACT_MODEL,
            anchor=fit["anchor"],
            valid_until=fit["valid_until"],
            fit_sha=fit["fit_sha"],
            runtime_sha=c.file_sha(runtime.__file__),
            features_sha=c.file_sha(HERE / "features.py"),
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
        "DIRT_EXACT_EFFECTIVE_DATE",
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
    dest = s.dirt_exact_path(ROOT, day, "manifest").parent
    active = marker(record, day, now)
    c.require(
        not any(p.is_symlink() for p in (dest, *dest.parents))
        and not (dest / "active.json").exists()
        and not (dest / "stop.json").exists(),
        "DIRT_EXACT_OCCUPIED",
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("fit.json", "manifest.json"):
        path = dest / name
        if not path.exists():
            with path.open("xb") as writer, (folder / name).open("rb") as reader:
                shutil.copyfileobj(reader, writer)
        c.require(
            c.file_sha(path) == c.file_sha(folder / name),
            "DIRT_EXACT_INSTALL_CONFLICT",
        )
    runtime.load(dest, active, day)
    c.write(dest / "active.json", active, immutable=True)
    c.require(s.release_for(ROOT, day, now=now) == active, "DIRT_EXACT_ROUTE")
    return active


def replay(folder, record, day, mutate):
    real = s.artifact_root(ROOT)
    saved = j3._saved_day(real, day)
    parent = record["parent_model"]
    child = s.DIRT_EXACT_MODEL
    turf_manifest = c.sealed(
        c.read(s.turf_rolling_path(ROOT, day, "manifest")), "release_sha"
    )
    base = turf_manifest["parent_model"]
    dirt_manifest = c.sealed(
        c.read(s.dirt_rolling_path(ROOT, day, "manifest")), "release_sha"
    )
    parent_manifest = c.sealed(
        c.read(s.dirt_podium_path(ROOT, day, "manifest")), "release_sha"
    )
    turf_podium_manifest = c.sealed(
        c.read(s.turf_podium_path(ROOT, day, "manifest")), "release_sha"
    )
    pending = c.read(s.dirt_rolling_path(ROOT, day, "pending"))
    c.require(
        turf_manifest["release_sha"] == dirt_manifest["parent_release_sha"]
        and dirt_manifest["release_sha"] == turf_podium_manifest["parent_release_sha"]
        and turf_podium_manifest["release_sha"] == parent_manifest["parent_release_sha"]
        and parent_manifest["release_sha"] == record["parent_release_sha"],
        "DIRT_EXACT_TURF_BINDING",
    )
    settings = c.sealed(c.read(j3.rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory
        and c.file_sha(collection) == state["collection_file_sha"],
        "DIRT_EXACT_COLLECTION",
    )
    stamps = {item["input_as_of"] for item in saved[base].values()}
    c.require(len(stamps) == 1, "DIRT_EXACT_CLOCK")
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
        for name in saved:
            if name not in (
                child,
                parent,
                base,
                s.TURF_ROLLING_MODEL,
                s.DIRT_ROLLING_MODEL,
                s.TURF_PODIUM_MODEL,
            ):
                shutil.copytree(
                    real / day.isoformat() / name, root / day.isoformat() / name
                )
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
            # The v29 through v32 releases did not exist on the two archived December mornings.
            # Shift their active markers in the disposable copy only.
            earlier = now - dt.timedelta(days=1)
            c.write(
                s.turf_rolling_path(ROOT, day, "active"),
                turf.marker(turf_manifest, day, earlier),
            )
            c.write(
                s.dirt_rolling_path(ROOT, day, "active"),
                dirt.marker(dirt_manifest, day, earlier, pending=pending),
            )
            c.write(
                s.turf_podium_path(ROOT, day, "active"),
                podium.marker(turf_podium_manifest, day, earlier),
            )
            c.write(
                s.dirt_podium_path(ROOT, day, "active"),
                parent_deploy.marker(parent_manifest, day, earlier),
            )
            install(folder, record, day, earlier)
            result = forecast.publish(
                day,
                collection.parent,
                clock=lambda: now,
                runs=Path(settings["artifact_root"]),
            )
            c.require(
                result["races_written"] == len(saved[base]),
                f"DIRT_EXACT_REPLAY {result}",
            )
            written = j3._saved_day(root, day)
            for model in (base, obstacle):
                before = {k: v["horses"] for k, v in saved.get(model, {}).items()}
                after = {k: v["horses"] for k, v in written.get(model, {}).items()}
                c.require(before == after, f"DIRT_EXACT_EXISTING_DRIFT {model}")
            prior = {k: v["horses"] for k, v in written[parent].items()}
            c.require(prior.keys() == saved[base].keys(), "DIRT_EXACT_PARENT_FIELDS")
            if day in (dt.date(2026, 12, 19), dt.date(2026, 12, 20)):
                previous = c.sealed(
                    c.read(
                        ROOT
                        / "artifacts/jrdb-morning-dataset/dirt-podium-release-20261221/fit/preflight.json"
                    ),
                    "report_sha",
                )
                c.require(
                    previous["release_sha"] == parent_manifest["release_sha"]
                    and previous["results"][day.isoformat()]["output_sha"]
                    == c.digest(prior),
                    "DIRT_EXACT_PARENT_DRIFT",
                )
            turf_ids = {r for r, v in tracks.items() if v == 1}
            dirt_ids = {r for r, v in tracks.items() if v == 2}
            eligible = {r for r in dirt_ids if len(prior[r]) >= 8}
            c.require(
                eligible and set(proof["applied"]) == eligible and not proof["held"],
                f"DIRT_EXACT_APPLICATION {proof.get('held')}",
            )
            outputs = {}
            for race, snapshot in saved[base].items():
                forecast_read = stable_slots.read_probability(
                    ROOT, day, race, now=now + dt.timedelta(hours=1)
                )
                from horseracing_api.routers.stable_forecast import (
                    load_verified_forecast,
                )

                api_value, reason = load_verified_forecast(
                    SimpleNamespace(
                        race_date=day,
                        post_time=dt.datetime.fromisoformat(snapshot["post_at"]),
                    ),
                    race,
                    now=now + dt.timedelta(hours=1),
                    obstacle=False,
                )
                c.require(
                    reason is None and api_value == forecast_read,
                    "DIRT_EXACT_API_MISMATCH",
                )
                outputs[race] = forecast_read["horses"]
                c.require(
                    forecast_read["model_version"] == child
                    and (outputs[race] != prior[race]) == (race in eligible)
                    and (race in turf_ids or race in dirt_ids),
                    "DIRT_EXACT_SURFACE",
                )
            c.require(
                all(
                    [
                        (h["horse_id"], h["horse_number"], h["win_probability"])
                        for h in outputs[rid]
                    ]
                    == [
                        (h["horse_id"], h["horse_number"], h["win_probability"])
                        for h in prior[rid]
                    ]
                    for rid in dirt_ids
                ),
                "DIRT_EXACT_WIN_DRIFT",
            )
            return dict(
                win_unchanged=True,
                dirt_runners=sum(len(prior[r]) for r in eligible),
                turf=len(turf_ids),
                dirt=len(dirt_ids),
                applied=len(eligible),
                obstacle=len(saved.get(obstacle, {})),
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
        if (folder / "manifest.json").exists():
            c.require(
                c.read(folder / "manifest.json") == record,
                "DIRT_EXACT_MANIFEST_CHANGED",
            )
        else:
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
                c.require(normal == jobs[d, True].result(), "DIRT_EXACT_ODDS_DRIFT")
                results[d.isoformat()] = normal
                print(d, normal, flush=True)
        c.require(len(results) >= 2, "DIRT_EXACT_REPLAY_REQUIRED")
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
        and all(
            r["win_unchanged"] and r["applied"] > 0 for r in report["results"].values()
        )
        and report["wiring"] == publisher_hashes()
        and not release.check()["stale_pins"],
        "DIRT_EXACT_PREFLIGHT",
    )
    c.require(
        s.release_for(ROOT, day, now=now)["release_sha"]
        == record["parent_release_sha"],
        "DIRT_EXACT_ROUTE_CHANGED",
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
            "DIRT_EXACT_RUNTIME_NOT_DEPLOYED",
        )
        return install(folder, record, day, now)


def stop(day):
    with j3._activation_locks():
        now = dt.datetime.now(dt.UTC)
        active = s.dirt_exact_for(ROOT, day, now=now)
        c.require(active and now.astimezone(s.JST).date() < day, "DIRT_EXACT_STOP_DATE")
        value = c.seal(
            dict(
                active_sha=active["active_sha"],
                stopped_at=now.isoformat(),
                stop_from=day.isoformat(),
            ),
            "stop_sha",
        )
        c.write(s.dirt_exact_path(ROOT, day, "stop"), value, immutable=True)
        c.require(
            s.release_for(ROOT, day, now=now)["release_sha"]
            == active["parent_release_sha"],
            "DIRT_EXACT_STOP_FAILED",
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
