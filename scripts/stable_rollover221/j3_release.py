"""221 J3: H25・O9 を本番の振り分けと生成に配線するパッチ、その照合、入れ方と止め方。

パッチ(`j3-wiring.patch`)は朝の設定に束縛された 2 ファイルだけを変える。作業ツリーのファイルは編集しない。
- 振り分け(`eval/.../stable_forecast.py`):H25・O9 の版名、期間つきの採用記録(2027-01-01〜07-01 の内側)、
  封印つきの停止記録(その日以降だけ親の v16・v7 に戻す)、親の一致と 2026 年版との重なりの拒否。
- 生成(`scripts/jrdb_archive200/stable_forecast.py`):H25 は親の v16 を先に書いてから H25 を書く。O9 は v8 と同じく
  親の v7 を先に書く。H25・O9 の計算は `h25_release`・`o9_release` を、本番の置き場の検査済みのフォルダで呼ぶ。

道具(本番に書くものは、利用者の承認のあとだけ):
- replay:パッチを当てたソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を
  一時の置き場で走らせる(本番の置き場・作業ツリーには書かない)。2026-07 起点の部品で組んだ H25・O9 を、
  一時の採用記録で選ばせ、振り分け・書く順番・書いた予測と保存済みの予測の一致・API とスロットの読み・停止記録を確かめる。
  `--break-h25` は H25 の配布物を壊して、v16 が残り H25 が書かれないことを確かめる。
- plan:今の状態(パッチ・固定・配布物・採用記録)を読むだけで示す。
- apply:206 の封印つきの張り替えで、パッチと固定の張り替えを一体で入れる(非開催日・承認が要る)。
- install / activate / stop:配布物を置き場に置く、期間つきの採用記録を書く、停止記録を書く(承認が要る)。

    live/.venv/bin/python -m scripts.stable_rollover221.j3_release replay --staged <rehearsal stage の出力> --day 2026-12-13 --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_rollover221.j3_release plan
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as serving
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c

from . import h25_release, o9_release, rehearsal

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j3-wiring.patch"
BASE_SHAS = HERE / "j3-wiring.base-sha256.txt"
AFTER_SHAS = HERE / "j3-wiring.after-sha256.txt"
KIND = "STABLE_ROLLOVER221_J3_V1"
SERVING_FILE = "eval/src/horseracing_eval/stable_forecast.py"
FORECAST_FILE = "scripts/jrdb_archive200/stable_forecast.py"
MODULES = {SERVING_FILE: "horseracing_eval.stable_forecast", FORECAST_FILE: "scripts.jrdb_archive200.stable_forecast"}
# Loaded by the patched generation (h25_release / o9_release and what they import from this package, and the
# training policy H25/O9 derive their period from): pinned in the morning settings with the patch. Once applied,
# editing any of these stops the morning job like the other bound files: later work goes in new files.
RUNTIME_PINS = tuple(
    HERE / f"{name}.py"
    for name in ("__init__", "dirt_fit", "flat_rows", "h25_release", "o9_release", "obstacle_rows", "packet",
                 "turf_extension")
) + (ROOT / "scripts/jrdb_archive200/stable_production_training.py",)
H25, O9 = h25_release.MODEL, o9_release.MODEL
WINDOW = ("2027-01-01", "2027-07-01")
FLAT_PARENT_FIELD, OBSTACLE_PARENT_FIELD = "turf_clock_profile_release_sha", "obstacle_collateral_release_sha"
# 2026 generations whose activations are left out of the replay root (their windows end 2027-01-01).
REPLAY_DROPPED = (
    "flat-annual-active.json", "flat-peer-active.json", "flat-connection-active.json",
    "flat-connection-history-active.json", "flat-ukc-age-active.json", "flat-turn-specialist-active.json",
    "flat-exposure-specialist-active.json", "obstacle-halfyear-active.json",
)
FLAT_PARENTS = rehearsal.FLAT_VERSIONS - {serving.FLAT_ANNUAL_MODEL}
OBSTACLE_PARENTS = {
    serving.OBSTACLE_MODEL, serving.OBSTACLE_IDM_MODEL, serving.OBSTACLE_CLOCK_MODEL, serving.OBSTACLE_FORM_MODEL,
    serving.OBSTACLE_SUPPORT_MODEL, serving.OBSTACLE_SHIFT_MODEL, serving.OBSTACLE_COLLATERAL_MODEL,
}


def _shas(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        sha, name = line.split("  ", 1)
        out[name] = sha
    return out


def tree(after=None):
    """'base' (unpatched), 'patched', or 'other' (neither list matches). `after`: another wiring's list (J5)."""
    now = {name: c.file_sha(ROOT / name) for name in MODULES}
    if now == _shas(after or AFTER_SHAS):
        return "patched"
    return "base" if now == _shas(BASE_SHAS) else "other"


def patched_sources(patch_file=None, after=None):
    """The two patched files, made from the base bytes in a temporary folder (the working tree is not touched)."""
    c.require(tree(after) == "base", "J3_BASE_DIFFERS")
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODULES:
            target = Path(tmp) / name
            target.parent.mkdir(parents=True)
            target.write_bytes((ROOT / name).read_bytes())
        subprocess.run(["git", "apply", str(patch_file or PATCH)], cwd=tmp, check=True, capture_output=True)
        out = {name: (Path(tmp) / name).read_bytes() for name in MODULES}
    c.require(
        {name: __import__("hashlib").sha256(raw).hexdigest() for name, raw in out.items()} == _shas(after or AFTER_SHAS),
        "J3_PATCH_RESULT_DIFFERS",
    )
    return {name: raw.decode() for name, raw in out.items()}


@contextlib.contextmanager
def live_patch(patch_file=None, after=None):
    """Re-execute the patched sources into the live module objects of this process only (and back afterwards)."""
    if tree(after) == "patched":  # applied: the live modules already are the patched ones
        yield
        return
    sources = patched_sources(patch_file, after)
    loaded = []
    try:
        for name in (SERVING_FILE, FORECAST_FILE):
            module = importlib.import_module(MODULES[name])
            loaded.append((name, module))
            exec(compile(sources[name], str(ROOT / name), "exec"), module.__dict__)  # noqa: S102
        yield
    finally:
        for name, module in reversed(loaded):
            exec(compile((ROOT / name).read_text(), str(ROOT / name), "exec"), module.__dict__)  # noqa: S102


def activation_record(model, release, parent, parent_field, *, now, effective, valid_until, window=WINDOW,
                      track_code=None):
    """A sealed period-bounded activation (the form the patched serving reads)."""
    effective, valid_until = dt.date.fromisoformat(effective), dt.date.fromisoformat(valid_until)
    c.require(
        effective > now.astimezone(serving.JST).date()
        and window[0] <= effective.isoformat() < valid_until.isoformat() <= window[1]
        and release["release_sha"] and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"],
        "J3_ACTIVATION_RECORD",
    )
    value = {
        "model_version": model,
        "release_sha": release["release_sha"],
        "base_release_sha": release["base_release_sha"],
        parent_field: parent["release_sha"],
        "activated_at": now.isoformat(),
        "effective_date": effective.isoformat(),
        "valid_until": valid_until.isoformat(),
    }
    if track_code is not None:
        value["track_code"] = track_code
    return c.seal(value, "active_sha")


def stop_record(activation, *, now, stop_from):
    stop_from = dt.date.fromisoformat(stop_from)
    c.require(stop_from >= now.astimezone(serving.JST).date(), "J3_STOP_IN_THE_PAST")
    return c.seal(
        {
            "model_version": activation["model_version"],
            "release_sha": activation["release_sha"],
            "stop_from": stop_from.isoformat(),
            "stopped_at": now.isoformat(),
        },
        "stop_sha",
    )


def _write_new(path, value):
    """Create-once JSON write (a record that exists is never replaced)."""
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------------------------------- replay


def _replay_root(real, tmp, staged):
    """A temporary artifact root: activation files (without the 2026 v17-v24 and v8 ones), releases and the other
    folders copied (the readers refuse symlinks), the staged H25/O9 copied in under their release names.
    Date folders are left out."""
    tmp.mkdir(parents=True)
    for entry in sorted(real.iterdir()):
        name = entry.name
        if name[:2] == "20" or name.endswith(".lock") or name in REPLAY_DROPPED:
            continue
        if entry.is_file():
            (tmp / name).write_bytes(entry.read_bytes())
        else:
            shutil.copytree(entry, tmp / name, ignore=shutil.ignore_patterns("*.lock"))
    shutil.copytree(staged / "h25", tmp / "releases" / H25)
    shutil.copytree(staged / "o9", tmp / "releases" / O9)


def _saved_day(real, day):
    out = {}
    for folder in sorted(p for p in (real / day.isoformat()).iterdir() if p.is_dir() and p.name != "inputs"):
        out[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return out


def _route(day, now):
    flat = serving.release_for(ROOT, day, now=now)
    obstacle = serving.obstacle_release_for(ROOT, day, now=now)
    return (flat or {}).get("model_version"), (obstacle or {}).get("model_version")


def replay(staged, day, output, *, break_h25=False):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists(), "J3_REPLAY_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    _replay_root(real, tmp, staged)
    saved = _saved_day(real, day)
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
        "J3_REPLAY_COLLECTION_NOT_PROVEN",
    )
    as_of = {item["input_as_of"] for item in saved[serving.FLAT_ANNUAL_MODEL].values()}
    c.require(len(as_of) == 1, "J3_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    activated = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
    window = (rehearsal.REHEARSAL_ANCHOR, "2027-01-01")
    order, checks = [], {}

    def recorder(original, position):
        def write(*args, **kwargs):
            order.append(args[position])
            return original(*args, **kwargs)
        return write

    def no_shadow(name, package=None):
        raise RuntimeError("shadow components are not run in the replay")

    with (
        live_patch(),
        rehearsal.rehearsal_anchor(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(serving, "HALFYEAR_2027H1_FROM", window[0]),
        patch.object(serving, "HALFYEAR_2027H1_UNTIL", window[1]),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
    ):
        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        h25_record = c.sealed(c.read(tmp / "releases" / H25 / "manifest.json"), "release_sha")
        o9_record = c.sealed(c.read(tmp / "releases" / O9 / "manifest.json"), "release_sha")
        flat_active = activation_record(
            H25, h25_record, stock, FLAT_PARENT_FIELD, now=activated, effective=day.isoformat(),
            valid_until=window[1], window=window,
        )
        obstacle_active = activation_record(
            O9, o9_record, collateral, OBSTACLE_PARENT_FIELD, now=activated, effective=day.isoformat(),
            valid_until=window[1], window=window, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        _write_new(serving.flat_halfyear_2027h1_activation_path(ROOT), flat_active)
        _write_new(serving.obstacle_halfyear_2027h1_activation_path(ROOT), obstacle_active)
        checks["route"] = {
            "day": _route(day, now),
            "day_before": _route(day - dt.timedelta(days=1), now),
            "valid_until": _route(dt.date.fromisoformat(window[1]), now),
        }
        if break_h25:
            broken = {**h25_record, "component_position": "broken for the replay"}
            (tmp / "releases" / H25 / "manifest.json").write_text(json.dumps(c.seal(broken, "release_sha")))
        try:
            result = forecast.publish(day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]))
            error = None
        except Exception as exc:  # the broken replay expects the flat error to surface
            result, error = None, f"{type(exc).__name__}: {c.safe_reason(exc)}"
        later = now + dt.timedelta(hours=1)
        reads = {"flat": {}, "obstacle": {}}
        for race in sorted(set().union(*(set(v) for v in saved.values()))):
            for kind, read in (
                ("flat", lambda r: stable_slots.read_probability(ROOT, day, r, now=later)),
                ("obstacle", lambda r: serving.read_forecast(
                    serving.forecast_path(ROOT, day, r, model=_route(day, later)[1] or serving.MODEL), day, r, now=later,
                )),
            ):
                try:
                    reads[kind][race] = read(race)["model_version"]
                except Exception as exc:
                    reads[kind][race] = f"error: {c.safe_reason(exc)}"
        stop_reads = {}
        if not break_h25:
            for path, active in (
                (serving.flat_halfyear_2027h1_stop_path(ROOT), flat_active),
                (serving.obstacle_halfyear_2027h1_stop_path(ROOT), obstacle_active),
            ):
                _write_new(path, stop_record(active, now=later, stop_from=day.isoformat()))
            checks["route"]["stopped"] = _route(day, later)
            for race in sorted(saved[serving.FLAT_ANNUAL_MODEL]):
                try:
                    stop_reads[race] = stable_slots.read_probability(ROOT, day, race, now=later)["model_version"]
                except Exception as exc:
                    stop_reads[race] = f"error: {c.safe_reason(exc)}"
            checks["route"]["stopped_next_day"] = _route(day + dt.timedelta(days=1), later)
    written = {}
    folders = (tmp / day.isoformat()).iterdir() if (tmp / day.isoformat()).is_dir() else ()
    for folder in sorted(p for p in folders if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error,
                  break_h25, h25_record, o9_record)


def _equal(ours, theirs, *fields):
    return {name: sum(ours[r][name] == theirs[r][name] for r in ours if r in theirs) for name in fields}


def _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error, break_h25,
           h25_record, o9_record):
    failures = []
    has_obstacle = serving.OBSTACLE_HALFYEAR_MODEL in saved
    flat_races = set(saved[serving.FLAT_ANNUAL_MODEL])
    obstacle_races = set(saved.get(serving.OBSTACLE_HALFYEAR_MODEL, {}))
    expected = {m for m in FLAT_PARENTS if m in saved} | ({H25} if not break_h25 else set())
    if has_obstacle:
        expected |= {m for m in OBSTACLE_PARENTS if m in saved} | {O9}
    if set(written) != expected:
        failures.append({"models": sorted(set(written) ^ expected)})
    compared = {}
    for model, files in written.items():
        if model in (H25, O9):
            reference = saved[serving.FLAT_ANNUAL_MODEL if model == H25 else serving.OBSTACLE_HALFYEAR_MODEL]
            release = h25_record if model == H25 else o9_record
            item = {"races": len(files), "saved_races": len(reference), **_equal(files, reference, "horses"),
                    "own_release_sha": sum(f["release_sha"] == release["release_sha"] for f in files.values())}
            ok = item["races"] == item["saved_races"] == item["horses"] == item["own_release_sha"] > 0
        else:
            reference = saved.get(model, {})
            item = {"races": len(files), "saved_races": len(reference),
                    **_equal(files, reference, "horses", "input_sha", "release_sha")}
            ok = (item["races"] == item["saved_races"] == item["horses"] == item["input_sha"]
                  == item["release_sha"] > 0)
        compared[model] = item
        if not ok:
            failures.append({"model": model, **item})
    first = {m: order.index(m) for m in set(order)}
    last = {m: len(order) - 1 - order[::-1].index(m) for m in set(order)}
    if H25 in first and not all(last[m] < first[H25] for m in FLAT_PARENTS if m in last):
        failures.append({"order": "H25 written before a v16-chain model"})
    if O9 in first and not all(last[m] < first[O9] for m in OBSTACLE_PARENTS if m in last):
        failures.append({"order": "O9 written before a v7-chain model"})
    route = checks["route"]
    if (route["day"] != (H25, O9) or route["day_before"] != (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL)
            or route["valid_until"] != (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL)):
        failures.append({"route": route})
    if break_h25:
        if error is None and (result or {}).get("status") == "STABLE_FORECAST_READY":
            failures.append({"broken_h25_not_surfaced": result})
        if any(reads["flat"].get(r, "").startswith("jrdb") for r in flat_races):
            failures.append({"broken_h25_flat_reads": reads["flat"]})
    else:
        if error is not None:
            failures.append({"publish_error": error})
        if any(reads["flat"].get(r) != H25 for r in flat_races):
            failures.append({"flat_reads": reads["flat"]})
        if route.get("stopped") != (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL) or route.get(
            "stopped_next_day"
        ) != (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL):
            failures.append({"stop_route": route})
        if not stop_reads or any(v != serving.TURF_CLOCK_PROFILE_MODEL for v in stop_reads.values()):
            failures.append({"stop_reads": stop_reads})
    if has_obstacle and any(reads["obstacle"].get(r) != O9 for r in obstacle_races):
        failures.append({"obstacle_reads": {r: reads["obstacle"].get(r) for r in obstacle_races}})
    report = c.seal(
        {
            "schema": "stable-rollover221-j3-replay-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "break_h25": break_h25,
            "patch": {"patch_sha": c.file_sha(PATCH), "after": _shas(AFTER_SHAS)},
            "staged": {k: c.file_sha(staged / k / "manifest.json") for k in ("h25", "o9")},
            "publish": result,
            "publish_error": error,
            "route": checks["route"],
            "write_order": order,
            "written_vs_saved": compared,
            "reads": reads,
            "stop_reads": stop_reads,
            "substitutions": [
                "patched sources executed in this process only",
                f"H25/O9 ANCHOR and the serving window -> {rehearsal.REHEARSAL_ANCHOR}..2027-01-01",
                "turf extension window -> its trained period (after the real record is verified)",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8; releases linked)",
                "shadow components not run",
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J3_REPLAY_NOT_ACCEPTED: {path}")
    return path


# ---------------------------------------------------------------------------------------------------- plan


def plan(*, now=None):
    """Read-only: patch state, pins, installed releases, activation and stop records, routing at the window's edges."""
    now = now or dt.datetime.now(dt.UTC)
    settings = c.read(rehearsal.SETTINGS)
    pins = settings["code_hashes"]
    out = {
        "tree": tree(),
        "patch_sha": c.file_sha(PATCH),
        "settings_pins": {
            str(p.relative_to(ROOT)): (
                "missing" if str(p) not in pins else "current" if pins[str(p)] == c.file_sha(p) else "stale"
            )
            for p in (*(ROOT / name for name in MODULES), *RUNTIME_PINS)
        },
        "releases_installed": {
            m: (serving.artifact_root(ROOT) / "releases" / m / "manifest.json").exists() for m in (H25, O9)
        },
    }
    if out["tree"] == "patched":
        for name in ("flat_halfyear_2027h1", "obstacle_halfyear_2027h1"):
            out[f"{name}_activation"] = (
                getattr(serving, f"{name}_activation_path")(ROOT).exists(),
                getattr(serving, f"{name}_stop_path")(ROOT).exists(),
            )
        out["route"] = {d: _route(dt.date.fromisoformat(d), now) for d in ("2027-01-04", "2027-06-30", "2027-07-01")}
    return out


# ---------------------------------------------------------------------------------------------------- production
# Each of these writes production state: run only after the user's approval, in the order
# apply (non-meeting day) -> restart the API -> install -> activate. `stop` is the way back once a forecast was served.


def _release_module():
    from scripts.native_refresh206 import release as R  # noqa: N812

    original = R._patch_set
    if getattr(original, "j3_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j3_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """The patch and the re-pin, all or nothing under 206's locks (non-meeting day; the runtime modules are pinned)."""
    c.require(tree() == "base", "J3_BASE_DIFFERS")
    R = _release_module()  # noqa: N806
    return R._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def rollback(out, *, today=None):
    """Only while no H25/O9 activation exists (after one, stop instead)."""
    c.require(
        tree() == "patched"
        and not serving.flat_halfyear_2027h1_activation_path(ROOT).exists()
        and not serving.obstacle_halfyear_2027h1_activation_path(ROOT).exists(),
        "J3_ROLLBACK_AFTER_ACTIVATION",
    )
    return _release_module().rollback(out, today=today)


@contextlib.contextmanager
def _activation_locks():
    from scripts.jrdb_archive200 import stable_goal_annual_hurdle_activate as transaction

    settings = c.read(rehearsal.SETTINGS)
    with (
        transaction._wait_for_scheduler(Path(settings["artifact_root"]) / "scheduler.lock"),
        c.lock(serving.artifact_root(ROOT) / "activation.lock"),
    ):
        yield


def _verify_installed(model, folder, now):
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    if model == H25:
        parent = serving.turf_clock_profile_activation(ROOT, now=now)
        c.require(parent is not None, "J3_PARENT_V16_NOT_ACTIVE")
        h25_release.load(ROOT, record, parent, folder=folder)
    else:
        o9_release.verify_release(ROOT, record, directory=folder)
    return record


def install(model, staged, *, now=None):
    """Copy a verified staged release folder to releases/<model>/ (create-once) and verify it there."""
    c.require(tree() == "patched" and model in (H25, O9), "J3_INSTALL_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    target = serving.artifact_root(ROOT) / "releases" / model
    with _activation_locks():
        c.require(not target.exists(), "J3_RELEASE_ALREADY_INSTALLED")
        _verify_installed(model, Path(staged).resolve(), now)
        shutil.copytree(Path(staged).resolve(), target)
        record = _verify_installed(model, target, now)
    return {"model": model, "release_sha": record["release_sha"], "folder": str(target)}


def activate(model, effective, *, now=None):
    """Write the period-bounded activation for H25 or O9 (effective after today, valid until the half-year ends)."""
    c.require(tree() == "patched" and model in (H25, O9), "J3_ACTIVATE_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    flat = model == H25
    path = (serving.flat_halfyear_2027h1_activation_path if flat else serving.obstacle_halfyear_2027h1_activation_path)(ROOT)
    route = 0 if flat else 1
    parent_model = serving.TURF_CLOCK_PROFILE_MODEL if flat else serving.OBSTACLE_COLLATERAL_MODEL
    day = dt.date.fromisoformat(effective)
    with _activation_locks():
        c.require(not path.exists(), "J3_ACTIVATION_EXISTS")
        record = _verify_installed(model, serving.artifact_root(ROOT) / "releases" / model, now)
        parent = (serving.turf_clock_profile_activation if flat else serving.obstacle_collateral_activation)(ROOT, now=now)
        c.require(parent is not None and _route(day, now)[route] == parent_model, "J3_PARENT_NOT_ROUTED")
        value = activation_record(
            model, record, parent, FLAT_PARENT_FIELD if flat else OBSTACLE_PARENT_FIELD, now=now,
            effective=effective, valid_until=WINDOW[1], track_code=None if flat else serving.OBSTACLE_TRACK_CODE,
        )
        _write_new(path, value)
        try:
            later = now + dt.timedelta(seconds=1)
            c.require(
                _route(day, later)[route] == model
                and _route(day - dt.timedelta(days=1), later)[route] == parent_model
                and _route(dt.date.fromisoformat(WINDOW[1]), later)[route] == parent_model,
                "J3_ACTIVATION_PROBE",
            )
        except BaseException:
            path.unlink()
            raise
    return value


def stop(model, stop_from, *, now=None):
    """From stop_from on (today or later), route back to the parent; earlier days keep the release."""
    c.require(tree() == "patched" and model in (H25, O9), "J3_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    flat = model == H25
    route = 0 if flat else 1
    parent_model = serving.TURF_CLOCK_PROFILE_MODEL if flat else serving.OBSTACLE_COLLATERAL_MODEL
    active = (serving.flat_halfyear_2027h1_activation if flat else serving.obstacle_halfyear_2027h1_activation)(ROOT, now=now)
    path = (serving.flat_halfyear_2027h1_stop_path if flat else serving.obstacle_halfyear_2027h1_stop_path)(ROOT)
    with _activation_locks():
        c.require(active is not None and not path.exists(), "J3_STOP_PRECONDITION")
        value = stop_record(active, now=now, stop_from=stop_from)
        _write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        day = dt.date.fromisoformat(stop_from)
        c.require(_route(day, later)[route] == parent_model, "J3_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--break-h25", action="store_true")
    sub.add_parser("plan")
    for name in ("apply", "rollback"):
        a = sub.add_parser(name)
        a.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("install")
    i.add_argument("--model", choices=("h25", "o9"), required=True)
    i.add_argument("--staged", type=Path, required=True)
    a = sub.add_parser("activate")
    a.add_argument("--model", choices=("h25", "o9"), required=True)
    a.add_argument("--effective", required=True)
    s = sub.add_parser("stop")
    s.add_argument("--model", choices=("h25", "o9"), required=True)
    s.add_argument("--from", dest="stop_from", required=True)
    args = p.parse_args(argv)
    model = {"h25": H25, "o9": O9}.get(getattr(args, "model", None))
    if args.action == "replay":
        result = replay(args.staged, args.day, args.output, break_h25=args.break_h25)
    elif args.action == "plan":
        result = plan()
    elif args.action == "apply":
        result = apply(args.out)
    elif args.action == "rollback":
        result = rollback(args.out)
    elif args.action == "install":
        result = install(model, args.staged)
    elif args.action == "activate":
        result = activate(model, args.effective)
    else:
        result = stop(model, args.stop_from)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
