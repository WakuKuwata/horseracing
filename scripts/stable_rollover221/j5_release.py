"""221 J5: J3 の配線に X26(2026-07 版 v24 の延長)を足したパッチ、その照合、入れ方と止め方。

パッチ(`j5-wiring.patch`)は J3 と同じ 2 ファイルを同じ base から変える。中身は J3 の全部と、`j5_wiring_edits` の追加分。
J3 と J5 はどちらか一方だけを当てる(base が同じなので、両方は当たらない)。

道具(本番に書くものは、利用者の承認のあとだけ):
- patch:J3 を当てたソースに追加分を当てて、`j5-wiring.patch` と after の sha 一覧を作る(開発用)。
- stage:X26 を照合用の使える期間(2026-07-01〜2027-01-01)で作り、J3 の照合で使った O9 を写す。
- replay:パッチを当てたソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を
  一時の置き場で走らせる。X26 と O9 を一時の採用記録で選ばせ、振り分け・書く順番・書いた予測と保存済みの
  予測の一致(X26 は保存済みの v24 とビット一致)・スロットの読み・停止記録を確かめる。
  `--break-x26` は X26 の配布物を壊して、v16 が残り X26 が書かれないことを確かめる。
- plan / apply / rollback / install / activate / stop:J3 と同じ(版は H25・X26・O9)。

    live/.venv/bin/python -m scripts.stable_rollover221.j5_release stage --o9 <J3 の stage の o9> --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_rollover221.j5_release replay --staged <stage の出力> --day 2026-12-13 --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as serving
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c

from . import h25_release, j3_release as j3, j5_wiring_edits, o9_release, rehearsal, v24_extension

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j5-wiring.patch"
AFTER_SHAS = HERE / "j5-wiring.after-sha256.txt"
KIND = "STABLE_ROLLOVER221_J5_V1"
RUNTIME_PINS = (*j3.RUNTIME_PINS, HERE / "v24_extension.py")
H25, X26, O9 = h25_release.MODEL, v24_extension.MODEL, o9_release.MODEL
FLAT = (H25, X26)
WINDOW = j3.WINDOW
REHEARSAL_WINDOW = (rehearsal.REHEARSAL_ANCHOR, "2027-01-01")
FLAT_PARENT_FIELD, OBSTACLE_PARENT_FIELD = j3.FLAT_PARENT_FIELD, j3.OBSTACLE_PARENT_FIELD


def tree():
    return j3.tree(AFTER_SHAS)


def live_patch():
    return j3.live_patch(PATCH, AFTER_SHAS)


def patch_text():
    """J3's patched sources plus the J5 edits, as one patch against the same base: (patch, after list)."""
    c.require(j3.tree() == "base", "J5_BASE_DIFFERS")
    sources = j3.patched_sources()
    edits = {j3.SERVING_FILE: j5_wiring_edits.SERVING, j3.FORECAST_FILE: j5_wiring_edits.FORECAST}
    chunks, after = [], []
    for name in (j3.SERVING_FILE, j3.FORECAST_FILE):
        base = (ROOT / name).read_text()
        new = j5_wiring_edits.apply_edits(sources[name], edits[name])
        chunks.extend(difflib.unified_diff(
            base.splitlines(keepends=True), new.splitlines(keepends=True), f"a/{name}", f"b/{name}", n=3,
        ))
        after.append(f"{hashlib.sha256(new.encode()).hexdigest()}  {name}\n")
    return "".join(chunks), "".join(after)


def build_patch():
    """Development: write `j5-wiring.patch` and its after list, then check the patch applies to the base."""
    text, after = patch_text()
    PATCH.write_text(text)
    AFTER_SHAS.write_text(after)
    c.require(j3.patched_sources(PATCH, AFTER_SHAS) is not None, "J5_PATCH_DOES_NOT_APPLY")
    return {"patch_sha": c.file_sha(PATCH), "after": j3._shas(AFTER_SHAS)}


@contextlib.contextmanager
def rehearsal_window():
    """The replay's check substitutions: X26's window and the turf extension's window become 2026-07..2027-01.
    The four lifted date checks keep their real end (2027-07-01)."""
    with (
        rehearsal.rehearsal_anchor(),
        patch.object(v24_extension, "VALID_FROM", REHEARSAL_WINDOW[0]),
        patch.object(v24_extension, "VALID_UNTIL", REHEARSAL_WINDOW[1]),
    ):
        yield


def stage(output, *, o9, turf=rehearsal.EXTENSION, now=None):
    output = Path(output).resolve()
    c.require(not output.exists(), "J5_STAGE_OUTPUT_EXISTS")
    now = now or dt.datetime.combine(dt.date(2026, 12, 13), dt.time(7), serving.JST)
    parent = serving.turf_clock_profile_activation(ROOT, now=now)
    c.require(parent is not None, "J5_PARENT_V16")
    with rehearsal_window():
        flat = v24_extension.prepare(ROOT, output / "x26", parent, turf_dir=turf)
    shutil.copytree(Path(o9).resolve(), output / "o9")
    return {"x26": str(flat), "o9": str(output / "o9" / "manifest.json")}


# ---------------------------------------------------------------------------------------------------- replay


def _replay_root(real, tmp, staged):
    tmp.mkdir(parents=True)
    for entry in sorted(real.iterdir()):
        name = entry.name
        if name[:2] == "20" or name.endswith(".lock") or name in j3.REPLAY_DROPPED:
            continue
        if entry.is_file():
            (tmp / name).write_bytes(entry.read_bytes())
        else:
            shutil.copytree(entry, tmp / name, ignore=shutil.ignore_patterns("*.lock"))
    shutil.copytree(staged / "x26", tmp / "releases" / X26)
    shutil.copytree(staged / "o9", tmp / "releases" / O9)


def replay(staged, day, output, *, break_x26=False):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists(), "J5_REPLAY_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    _replay_root(real, tmp, staged)
    saved = j3._saved_day(real, day)
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
        "J5_REPLAY_COLLECTION_NOT_PROVEN",
    )
    as_of = {item["input_as_of"] for item in saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL].values()}
    c.require(len(as_of) == 1, "J5_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    activated = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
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
        rehearsal_window(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(serving, "HALFYEAR_2027H1_FROM", REHEARSAL_WINDOW[0]),
        patch.object(serving, "HALFYEAR_2027H1_UNTIL", REHEARSAL_WINDOW[1]),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
    ):
        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        x26_record = c.sealed(c.read(tmp / "releases" / X26 / "manifest.json"), "release_sha")
        o9_record = c.sealed(c.read(tmp / "releases" / O9 / "manifest.json"), "release_sha")
        flat_active = j3.activation_record(
            X26, x26_record, stock, FLAT_PARENT_FIELD, now=activated, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        obstacle_active = j3.activation_record(
            O9, o9_record, collateral, OBSTACLE_PARENT_FIELD, now=activated, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        j3._write_new(serving.flat_extended_2027h1_activation_path(ROOT), flat_active)
        j3._write_new(serving.obstacle_halfyear_2027h1_activation_path(ROOT), obstacle_active)
        checks["route"] = {
            "day": j3._route(day, now),
            "day_before": j3._route(day - dt.timedelta(days=1), now),
            "valid_until": j3._route(dt.date.fromisoformat(REHEARSAL_WINDOW[1]), now),
        }
        if break_x26:
            broken = {**x26_record, "component_position": "broken for the replay"}
            (tmp / "releases" / X26 / "manifest.json").write_text(json.dumps(c.seal(broken, "release_sha")))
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
                    serving.forecast_path(ROOT, day, r, model=j3._route(day, later)[1] or serving.MODEL),
                    day, r, now=later,
                )),
            ):
                try:
                    reads[kind][race] = read(race)["model_version"]
                except Exception as exc:
                    reads[kind][race] = f"error: {c.safe_reason(exc)}"
        stop_reads = {}
        if not break_x26:
            for path, active in (
                (serving.flat_extended_2027h1_stop_path(ROOT), flat_active),
                (serving.obstacle_halfyear_2027h1_stop_path(ROOT), obstacle_active),
            ):
                j3._write_new(path, j3.stop_record(active, now=later, stop_from=day.isoformat()))
            checks["route"]["stopped"] = j3._route(day, later)
            for race in sorted(saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL]):
                try:
                    stop_reads[race] = stable_slots.read_probability(ROOT, day, race, now=later)["model_version"]
                except Exception as exc:
                    stop_reads[race] = f"error: {c.safe_reason(exc)}"
            checks["route"]["stopped_next_day"] = j3._route(day + dt.timedelta(days=1), later)
    written = {}
    folders = (tmp / day.isoformat()).iterdir() if (tmp / day.isoformat()).is_dir() else ()
    for folder in sorted(p for p in folders if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error,
                  break_x26, x26_record, o9_record)


def _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error, break_x26,
           x26_record, o9_record):
    failures = []
    parent = (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL)
    has_obstacle = serving.OBSTACLE_HALFYEAR_MODEL in saved
    flat_races = set(saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL])
    obstacle_races = set(saved.get(serving.OBSTACLE_HALFYEAR_MODEL, {}))
    expected = {m for m in j3.FLAT_PARENTS if m in saved} - {
        serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL, serving.FLAT_CONNECTION_HISTORY_MODEL,
        serving.FLAT_UKC_AGE_MODEL, serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
    } | ({X26} if not break_x26 else set())
    if has_obstacle:
        expected |= {m for m in j3.OBSTACLE_PARENTS if m in saved} | {O9}
    if set(written) != expected:
        failures.append({"models": sorted(set(written) ^ expected)})
    compared = {}
    for model, files in written.items():
        if model in (X26, O9):
            reference = saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL if model == X26 else serving.OBSTACLE_HALFYEAR_MODEL]
            release = x26_record if model == X26 else o9_record
            item = {"races": len(files), "saved_races": len(reference), **j3._equal(files, reference, "horses"),
                    "own_release_sha": sum(f["release_sha"] == release["release_sha"] for f in files.values())}
            ok = item["races"] == item["saved_races"] == item["horses"] == item["own_release_sha"] > 0
        else:
            reference = saved.get(model, {})
            item = {"races": len(files), "saved_races": len(reference),
                    **j3._equal(files, reference, "horses", "input_sha", "release_sha")}
            ok = (item["races"] == item["saved_races"] == item["horses"] == item["input_sha"]
                  == item["release_sha"] > 0)
        compared[model] = item
        if not ok:
            failures.append({"model": model, **item})
    first = {m: order.index(m) for m in set(order)}
    last = {m: len(order) - 1 - order[::-1].index(m) for m in set(order)}
    flat_parents = expected - {X26, O9, *j3.OBSTACLE_PARENTS}
    if X26 in first and not all(last[m] < first[X26] for m in flat_parents if m in last):
        failures.append({"order": "X26 written before a v16-chain model"})
    if O9 in first and not all(last[m] < first[O9] for m in j3.OBSTACLE_PARENTS if m in last):
        failures.append({"order": "O9 written before a v7-chain model"})
    route = checks["route"]
    if route["day"] != (X26, O9) or route["day_before"] != parent or route["valid_until"] != parent:
        failures.append({"route": route})
    if break_x26:
        if error is None and (result or {}).get("status") == "STABLE_FORECAST_READY":
            failures.append({"broken_x26_not_surfaced": result})
        if any(reads["flat"].get(r, "").startswith("jrdb") for r in flat_races):
            failures.append({"broken_x26_flat_reads": reads["flat"]})
    else:
        if error is not None:
            failures.append({"publish_error": error})
        if any(reads["flat"].get(r) != X26 for r in flat_races):
            failures.append({"flat_reads": reads["flat"]})
        if route.get("stopped") != parent or route.get("stopped_next_day") != parent:
            failures.append({"stop_route": route})
        if not stop_reads or any(v != serving.TURF_CLOCK_PROFILE_MODEL for v in stop_reads.values()):
            failures.append({"stop_reads": stop_reads})
    if has_obstacle and any(reads["obstacle"].get(r) != O9 for r in obstacle_races):
        failures.append({"obstacle_reads": {r: reads["obstacle"].get(r) for r in obstacle_races}})
    report = c.seal(
        {
            "schema": "stable-rollover221-j5-replay-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "break_x26": break_x26,
            "patch": {"patch_sha": c.file_sha(PATCH), "after": j3._shas(AFTER_SHAS)},
            "staged": {k: c.file_sha(staged / k / "manifest.json") for k in ("x26", "o9")},
            "publish": result,
            "publish_error": error,
            "route": checks["route"],
            "write_order": order,
            "written_vs_saved": compared,
            "reads": reads,
            "stop_reads": stop_reads,
            "substitutions": [
                "patched sources executed in this process only",
                f"X26 window, O9 ANCHOR, the serving window and the turf extension window -> {REHEARSAL_WINDOW}",
                "the four lifted date checks keep their real end (2027-07-01)",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8)",
                "shadow components not run",
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J5_REPLAY_NOT_ACCEPTED: {path}")
    return path


# ---------------------------------------------------------------------------------------------------- operations


def plan(*, now=None):
    """Read-only: patch state, pins, installed releases, activation and stop records, routing at the window's edges."""
    now = now or dt.datetime.now(dt.UTC)
    pins = c.read(rehearsal.SETTINGS)["code_hashes"]
    out = {
        "tree": tree(),
        "j3_tree": j3.tree(),
        "patch_sha": c.file_sha(PATCH),
        "settings_pins": {
            str(p.relative_to(ROOT)): (
                "missing" if str(p) not in pins else "current" if pins[str(p)] == c.file_sha(p) else "stale"
            )
            for p in (*(ROOT / name for name in j3.MODULES), *RUNTIME_PINS)
        },
        "releases_installed": {
            m: (serving.artifact_root(ROOT) / "releases" / m / "manifest.json").exists() for m in (H25, X26, O9)
        },
    }
    if out["tree"] == "patched":
        for name in ("flat_halfyear_2027h1", "flat_extended_2027h1", "obstacle_halfyear_2027h1"):
            out[f"{name}_activation"] = (
                getattr(serving, f"{name}_activation_path")(ROOT).exists(),
                getattr(serving, f"{name}_stop_path")(ROOT).exists(),
            )
        out["route"] = {d: j3._route(dt.date.fromisoformat(d), now) for d in ("2027-01-04", "2027-06-30", "2027-07-01")}
    return out


def _release_module():
    R = j3._release_module()  # noqa: N806
    original = R._patch_set
    if getattr(original, "j5_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, j3.BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j5_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """The patch and the re-pin, all or nothing under 206's locks (non-meeting day; the runtime modules are pinned)."""
    c.require(tree() == "base", "J5_BASE_DIFFERS")
    return _release_module()._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def _paths(model):
    if model == X26:
        return serving.flat_extended_2027h1_activation_path(ROOT), serving.flat_extended_2027h1_stop_path(ROOT)
    if model == H25:
        return serving.flat_halfyear_2027h1_activation_path(ROOT), serving.flat_halfyear_2027h1_stop_path(ROOT)
    return serving.obstacle_halfyear_2027h1_activation_path(ROOT), serving.obstacle_halfyear_2027h1_stop_path(ROOT)


def rollback(out, *, today=None):
    """Only while no H25/X26/O9 activation exists (after one, stop instead)."""
    c.require(tree() == "patched" and not any(_paths(m)[0].exists() for m in (H25, X26, O9)), "J5_ROLLBACK_AFTER_ACTIVATION")
    return _release_module().rollback(out, today=today)


def _verify_installed(model, folder, now):
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    if model in FLAT:
        parent = serving.turf_clock_profile_activation(ROOT, now=now)
        c.require(parent is not None, "J5_PARENT_V16_NOT_ACTIVE")
        (v24_extension if model == X26 else h25_release).load(ROOT, record, parent, folder=folder)
    else:
        o9_release.verify_release(ROOT, record, directory=folder)
    return record


def install(model, staged, *, now=None):
    c.require(tree() == "patched" and model in (H25, X26, O9), "J5_INSTALL_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    target = serving.artifact_root(ROOT) / "releases" / model
    with j3._activation_locks():
        c.require(not target.exists(), "J5_RELEASE_ALREADY_INSTALLED")
        _verify_installed(model, Path(staged).resolve(), now)
        shutil.copytree(Path(staged).resolve(), target)
        record = _verify_installed(model, target, now)
    return {"model": model, "release_sha": record["release_sha"], "folder": str(target)}


def activate(model, effective, *, now=None):
    """Write the period-bounded activation (effective after today, valid until the half-year ends)."""
    c.require(tree() == "patched" and model in (H25, X26, O9), "J5_ACTIVATE_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    flat = model in FLAT
    path, _ = _paths(model)
    route = 0 if flat else 1
    parent_model = serving.TURF_CLOCK_PROFILE_MODEL if flat else serving.OBSTACLE_COLLATERAL_MODEL
    day = dt.date.fromisoformat(effective)
    with j3._activation_locks():
        c.require(not path.exists(), "J5_ACTIVATION_EXISTS")
        record = _verify_installed(model, serving.artifact_root(ROOT) / "releases" / model, now)
        parent = (serving.turf_clock_profile_activation if flat else serving.obstacle_collateral_activation)(ROOT, now=now)
        c.require(parent is not None and j3._route(day, now)[route] == parent_model, "J5_PARENT_NOT_ROUTED")
        value = j3.activation_record(
            model, record, parent, FLAT_PARENT_FIELD if flat else OBSTACLE_PARENT_FIELD, now=now,
            effective=effective, valid_until=WINDOW[1], track_code=None if flat else serving.OBSTACLE_TRACK_CODE,
        )
        j3._write_new(path, value)
        try:
            later = now + dt.timedelta(seconds=1)
            c.require(
                j3._route(day, later)[route] == model
                and j3._route(day - dt.timedelta(days=1), later)[route] == parent_model
                and j3._route(dt.date.fromisoformat(WINDOW[1]), later)[route] == parent_model,
                "J5_ACTIVATION_PROBE",
            )
        except BaseException:
            path.unlink()
            raise
    return value


def stop(model, stop_from, *, now=None):
    """From stop_from on (today or later), route back to the parent; earlier days keep the release."""
    c.require(tree() == "patched" and model in (H25, X26, O9), "J5_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    flat = model in FLAT
    route = 0 if flat else 1
    parent_model = serving.TURF_CLOCK_PROFILE_MODEL if flat else serving.OBSTACLE_COLLATERAL_MODEL
    reader = {X26: serving.flat_extended_2027h1_activation, H25: serving.flat_halfyear_2027h1_activation,
              O9: serving.obstacle_halfyear_2027h1_activation}[model]
    active = reader(ROOT, now=now)
    _, path = _paths(model)
    with j3._activation_locks():
        c.require(active is not None and not path.exists(), "J5_STOP_PRECONDITION")
        value = j3.stop_record(active, now=now, stop_from=stop_from)
        j3._write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        c.require(j3._route(dt.date.fromisoformat(stop_from), later)[route] == parent_model, "J5_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    s = sub.add_parser("stage")
    s.add_argument("--o9", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--break-x26", action="store_true")
    sub.add_parser("plan")
    for name in ("apply", "rollback"):
        a = sub.add_parser(name)
        a.add_argument("--out", type=Path, required=True)
    models = {"h25": H25, "x26": X26, "o9": O9}
    i = sub.add_parser("install")
    i.add_argument("--model", choices=tuple(models), required=True)
    i.add_argument("--staged", type=Path, required=True)
    a = sub.add_parser("activate")
    a.add_argument("--model", choices=tuple(models), required=True)
    a.add_argument("--effective", required=True)
    t = sub.add_parser("stop")
    t.add_argument("--model", choices=tuple(models), required=True)
    t.add_argument("--from", dest="stop_from", required=True)
    args = p.parse_args(argv)
    model = models.get(getattr(args, "model", None))
    if args.action == "patch":
        result = build_patch()
    elif args.action == "stage":
        result = stage(args.output, o9=args.o9)
    elif args.action == "replay":
        result = replay(args.staged, args.day, args.output, break_x26=args.break_x26)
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
