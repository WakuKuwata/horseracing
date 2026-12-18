"""224 J6: J5 の配線に X27(S+K の木の版)を足したパッチ、その照合、入れ方・切り替え方・止め方。

パッチ(`j6-wiring.patch`)は J5 を当てた後の 2 ファイル(`j5-wiring.after-sha256.txt`)を土台にする。
中身は `j6_wiring_edits` の追加分だけ。1 月(J5 が入った後)に 206 の張り替えで当てる。

道具(本番に書くものは、利用者の承認のあとだけ):
- patch:J5 の後のソースに追加分を当てて `j6-wiring.patch` と after の sha 一覧を作る(開発用)。
- stage:J5 の照合用の X26・O9 を写し、その X26 に結びつけた照合用の X27 を作る(期間 2026-07〜2027-01)。
- replay:J6 のソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を一時の置き場で
  走らせる。前々日に X26 を有効にし、当日から X26 を止めて X27 を有効にした記録で選ばせ、振り分け
  (当日 X27・前日 X26・前々日と期限日 v16)、書く順(v16 の後に X27)、v2〜v16 と保存済みの予測の一致、
  X27 の値、読み、X27 の停止記録(当日・翌日は v16)を確かめる。
  `--swap-back` は X27 の木を本番の木に戻して走らせ、書いた X27 が保存済みの v24 と馬の確率まで一致することを確かめる。
- plan / apply / rollback / install / switch / stop:
  - apply:J5 が当たった状態から J6 へ(206 の張り替え・非開催日・承認が要る)。rollback は X27 の採用記録がない間だけ。
  - install:X27 の配布物を置き場に置く(X26 が置かれていること)。
  - switch:その日から X26 を止め、同じ日から X27 を有効にする(2 つの記録を一体で書く)。
  - stop:その日から X27 を止める(親の v16 に戻る。X26 には戻らない)。

    live/.venv/bin/python -m scripts.stable_base2007.j6_release stage --j5 <j5 stage の出力> --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.j6_release replay --staged <stage の出力> --day 2026-12-13 --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import importlib
import json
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
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import j5_release as j5
from scripts.stable_rollover221 import rehearsal, v24_extension

from . import j6_wiring_edits, x27_release

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j6-wiring.patch"
AFTER_SHAS = HERE / "j6-wiring.after-sha256.txt"
BASE_SHAS = j5.AFTER_SHAS
KIND = "STABLE_BASE2007_J6_V1"
RUNTIME_PINS = (
    *j5.RUNTIME_PINS,
    HERE / "__init__.py", HERE / "x27_release.py", HERE / "sk_serving.py",
    *(ROOT / f"scripts/jrdb_loop_probe197/{n}.py" for n in ("common", "features_k", "features_s")),
)
X26, X27, O9 = v24_extension.MODEL, x27_release.MODEL, j5.O9
WINDOW = j5.WINDOW
REHEARSAL_WINDOW = j5.REHEARSAL_WINDOW
FLAT_PARENT_FIELD = j3.FLAT_PARENT_FIELD
PARENT = (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL)
NAMES = (j3.SERVING_FILE, j3.FORECAST_FILE)


def tree():
    """'j6' (J6 applied), 'j5' (J5 applied, J6 not), 'base' (neither), or 'other'."""
    now = {name: c.file_sha(ROOT / name) for name in NAMES}
    for state, path in (("j6", AFTER_SHAS), ("j5", j5.AFTER_SHAS), ("base", j3.BASE_SHAS)):
        if path.exists() and now == j3._shas(path):
            return state
    return "other"


def _j5_sources():
    state = tree()
    if state == "j5":
        return {name: (ROOT / name).read_text() for name in NAMES}
    c.require(state == "base", f"J6_TREE_{state.upper()}")
    return j3.patched_sources(j5.PATCH, j5.AFTER_SHAS)


def sources():
    """The two files with J6: the J5 sources plus the J6 edits."""
    j5_text = _j5_sources()
    edits = {j3.SERVING_FILE: j6_wiring_edits.SERVING, j3.FORECAST_FILE: j6_wiring_edits.FORECAST}
    return {name: j6_wiring_edits.apply_edits(j5_text[name], edits[name]) for name in NAMES}


def build_patch():
    """Development: write `j6-wiring.patch` (J5 after -> J6) and its after list; check it applies to the J5 bytes."""
    before, after = _j5_sources(), sources()
    chunks, shas = [], []
    for name in NAMES:
        chunks.extend(difflib.unified_diff(
            before[name].splitlines(keepends=True), after[name].splitlines(keepends=True),
            f"a/{name}", f"b/{name}", n=3,
        ))
        shas.append(f"{hashlib.sha256(after[name].encode()).hexdigest()}  {name}\n")
    PATCH.write_text("".join(chunks))
    AFTER_SHAS.write_text("".join(shas))
    with tempfile.TemporaryDirectory() as tmp:
        for name in NAMES:
            target = Path(tmp) / name
            target.parent.mkdir(parents=True)
            target.write_text(before[name])
        subprocess.run(["git", "apply", str(PATCH)], cwd=tmp, check=True, capture_output=True)
        made = {name: hashlib.sha256((Path(tmp) / name).read_bytes()).hexdigest() for name in NAMES}
    c.require(
        {name: hashlib.sha256(before[name].encode()).hexdigest() for name in NAMES} == j3._shas(BASE_SHAS)
        and made == j3._shas(AFTER_SHAS),
        "J6_PATCH_DOES_NOT_APPLY",
    )
    return {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)}


@contextlib.contextmanager
def live_patch():
    """Re-execute the J6 sources into the live module objects of this process only (and back afterwards)."""
    if tree() == "j6":
        yield
        return
    text = sources()
    c.require({n: hashlib.sha256(text[n].encode()).hexdigest() for n in NAMES} == j3._shas(AFTER_SHAS),
              "J6_SOURCES_DIFFER_FROM_AFTER_LIST")
    loaded = []
    try:
        for name in NAMES:
            module = importlib.import_module(j3.MODULES[name])
            loaded.append((name, module))
            exec(compile(text[name], str(ROOT / name), "exec"), module.__dict__)  # noqa: S102
        yield
    finally:
        for name, module in reversed(loaded):
            exec(compile((ROOT / name).read_text(), str(ROOT / name), "exec"), module.__dict__)  # noqa: S102


# ---------------------------------------------------------------------------------------------------- stage / replay


def stage(output, *, j5_staged, now=None):
    output = Path(output).resolve()
    c.require(not output.exists(), "J6_STAGE_OUTPUT_EXISTS")
    now = now or dt.datetime.combine(dt.date(2026, 12, 13), dt.time(7), serving.JST)
    parent = serving.turf_clock_profile_activation(ROOT, now=now)
    c.require(parent is not None, "J6_PARENT_V16")
    for name in ("x26", "o9"):
        shutil.copytree(Path(j5_staged).resolve() / name, output / name)
    with j5.rehearsal_window():
        x27 = x27_release.prepare(
            ROOT, output / "x27", parent, x26_folder=output / "x26",
            turf_trees=ROOT / "artifacts/stable-base2007/x27/turf-trees-v1",
            dirt_trees=ROOT / "artifacts/stable-base2007/x27/dirt-trees-v1",
        )
    return {"x26": str(output / "x26" / "manifest.json"), "o9": str(output / "o9" / "manifest.json"), "x27": str(x27)}


@contextlib.contextmanager
def _swap_back(enabled):
    """X27 with the deployed trees (the X26 turf copy and the v21 dirt root): its foundation equals X26's."""
    if not enabled:
        yield
        return
    turf_files, dirt_roots = x27_release._turf_files, x27_release._dirt_roots
    with (
        patch.object(x27_release, "_turf_files", lambda folder: turf_files(v24_extension.release_path(ROOT).parent)),
        patch.object(x27_release, "_dirt_roots",
                     lambda folder: dirt_roots(serving.flat_ukc_age_release_path(ROOT).parent)),
    ):
        yield


def replay(staged, day, output, *, swap_back=False):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists(), "J6_REPLAY_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    j5._replay_root(real, tmp, staged)
    shutil.copytree(staged / "x27", tmp / "releases" / X27)
    saved = j3._saved_day(real, day)
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
              "J6_REPLAY_COLLECTION_NOT_PROVEN")
    as_of = {item["input_as_of"] for item in saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL].values()}
    c.require(len(as_of) == 1, "J6_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    first = dt.datetime.combine(day - dt.timedelta(days=2), dt.time(12), serving.JST)
    second = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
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
        j5.rehearsal_window(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(serving, "HALFYEAR_2027H1_FROM", REHEARSAL_WINDOW[0]),
        patch.object(serving, "HALFYEAR_2027H1_UNTIL", REHEARSAL_WINDOW[1]),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
        _swap_back(swap_back),
    ):
        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        records = {m: c.sealed(c.read(tmp / "releases" / m / "manifest.json"), "release_sha") for m in (X26, X27, O9)}
        x26_active = j3.activation_record(
            X26, records[X26], stock, FLAT_PARENT_FIELD, now=first, effective=(day - dt.timedelta(days=1)).isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        x27_active = j3.activation_record(
            X27, records[X27], stock, FLAT_PARENT_FIELD, now=second, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        o9_active = j3.activation_record(
            O9, records[O9], collateral, j3.OBSTACLE_PARENT_FIELD, now=second, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        baseline = j3._route(day - dt.timedelta(days=2), now)  # before any 2027 record (v16, or older before v16)
        j3._write_new(serving.flat_extended_2027h1_activation_path(ROOT), x26_active)
        j3._write_new(serving.flat_extended_2027h1_stop_path(ROOT),
                      j3.stop_record(x26_active, now=second, stop_from=day.isoformat()))
        j3._write_new(serving.flat_sk_2027h1_activation_path(ROOT), x27_active)
        j3._write_new(serving.obstacle_halfyear_2027h1_activation_path(ROOT), o9_active)
        checks["route"] = {
            "day": j3._route(day, now),
            "day_before": j3._route(day - dt.timedelta(days=1), now),
            "two_days_before": j3._route(day - dt.timedelta(days=2), now),
            "two_days_before_without_records": baseline,
            "valid_until": j3._route(dt.date.fromisoformat(REHEARSAL_WINDOW[1]), now),
        }
        try:
            result = forecast.publish(day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]))
            error = None
        except Exception as exc:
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
        j3._write_new(serving.flat_sk_2027h1_stop_path(ROOT), j3.stop_record(x27_active, now=later, stop_from=day.isoformat()))
        checks["route"]["stopped"] = j3._route(day, later)
        checks["route"]["stopped_next_day"] = j3._route(day + dt.timedelta(days=1), later)
        stop_reads = {}
        for race in sorted(saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL]):
            try:
                stop_reads[race] = stable_slots.read_probability(ROOT, day, race, now=later)["model_version"]
            except Exception as exc:
                stop_reads[race] = f"error: {c.safe_reason(exc)}"
    written = {}
    folders = (tmp / day.isoformat()).iterdir() if (tmp / day.isoformat()).is_dir() else ()
    for folder in sorted(p for p in folders if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error, swap_back,
                  records)


def _judge(store, day, now, staged, saved, written, order, checks, reads, stop_reads, result, error, swap_back,
           records):
    failures = []
    has_obstacle = serving.OBSTACLE_HALFYEAR_MODEL in saved
    v24 = saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL]
    flat_races, obstacle_races = set(v24), set(saved.get(serving.OBSTACLE_HALFYEAR_MODEL, {}))
    flat_parents = {m for m in j3.FLAT_PARENTS if m in saved} - {
        serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL, serving.FLAT_CONNECTION_HISTORY_MODEL,
        serving.FLAT_UKC_AGE_MODEL, serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
    }
    expected = flat_parents | {X27}
    if has_obstacle:
        expected |= {m for m in j3.OBSTACLE_PARENTS if m in saved} | {O9}
    if set(written) != expected:
        failures.append({"models": sorted(set(written) ^ expected)})
    compared = {}
    for model, files in written.items():
        if model in (X27, O9):
            reference = v24 if model == X27 else saved[serving.OBSTACLE_HALFYEAR_MODEL]
            item = {"races": len(files), "saved_races": len(reference), **j3._equal(files, reference, "horses"),
                    "own_release_sha": sum(f["release_sha"] == records[model]["release_sha"] for f in files.values())}
            whole = item["races"] == item["saved_races"] == item["own_release_sha"] > 0
            if model == X27 and not swap_back:
                ok = whole and item["horses"] < item["races"]  # the S+K trees change the probabilities
            else:
                ok = whole and item["horses"] == item["races"]
        else:
            reference = saved.get(model, {})
            item = {"races": len(files), "saved_races": len(reference),
                    **j3._equal(files, reference, "horses", "input_sha", "release_sha")}
            ok = item["races"] == item["saved_races"] == item["horses"] == item["input_sha"] == item["release_sha"] > 0
        compared[model] = item
        if not ok:
            failures.append({"model": model, **item})
    first = {m: order.index(m) for m in set(order)}
    last = {m: len(order) - 1 - order[::-1].index(m) for m in set(order)}
    if X27 not in first or not all(last[m] < first[X27] for m in flat_parents if m in last):
        failures.append({"order": "X27 missing or written before a v16-chain model"})
    route = checks["route"]
    if (route["day"] != (X27, O9) or route["day_before"] != (X26, PARENT[1])
            or route["two_days_before"] != route["two_days_before_without_records"] or route["valid_until"] != PARENT):
        failures.append({"route": route})
    if error is not None:
        failures.append({"publish_error": error})
    if any(reads["flat"].get(r) != X27 for r in flat_races):
        failures.append({"flat_reads": reads["flat"]})
    if route["stopped"] != (PARENT[0], O9) or route["stopped_next_day"] != (PARENT[0], O9):
        failures.append({"stop_route": route})
    if not stop_reads or any(v != serving.TURF_CLOCK_PROFILE_MODEL for v in stop_reads.values()):
        failures.append({"stop_reads": stop_reads})
    if has_obstacle and any(reads["obstacle"].get(r) != O9 for r in obstacle_races):
        failures.append({"obstacle_reads": {r: reads["obstacle"].get(r) for r in obstacle_races}})
    x27_values = [h for f in written.get(X27, {}).values() for h in f.get("horses", [])]
    report = c.seal(
        {
            "schema": "stable-base2007-j6-replay-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "swap_back": swap_back,
            "patch": {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)},
            "staged": {k: c.file_sha(staged / k / "manifest.json") for k in ("x26", "x27", "o9")},
            "publish": result,
            "publish_error": error,
            "route": route,
            "write_order": order,
            "written_vs_saved": compared,
            "x27_horses": len(x27_values),
            "reads": reads,
            "stop_reads": stop_reads,
            "substitutions": [
                "J6 sources (J5 + J6 edits) executed in this process only",
                f"X26/X27 window, O9 ANCHOR, the serving window and the turf extension window -> {REHEARSAL_WINDOW}",
                "the four lifted date checks keep their real end (2027-07-01)",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8)",
                "shadow components not run",
                *(["X27 trees -> the deployed trees (swap-back)"] if swap_back else []),
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J6_REPLAY_NOT_ACCEPTED: {path}")
    return path


# ---------------------------------------------------------------------------------------------------- operations


def plan(*, now=None):
    """Read-only: patch state, pins, installed releases, activation and stop records, routing."""
    now = now or dt.datetime.now(dt.UTC)
    pins = c.read(rehearsal.SETTINGS)["code_hashes"]
    out = {
        "tree": tree(),
        "patch_sha": c.file_sha(PATCH),
        "settings_pins": {
            str(p.relative_to(ROOT)): (
                "missing" if str(p) not in pins else "current" if pins[str(p)] == c.file_sha(p) else "stale"
            )
            for p in (*(ROOT / name for name in NAMES), *RUNTIME_PINS)
        },
        "releases_installed": {
            m: (serving.artifact_root(ROOT) / "releases" / m / "manifest.json").exists() for m in (X26, X27, O9)
        },
    }
    if out["tree"] == "j6":
        for name in ("flat_extended_2027h1", "flat_sk_2027h1"):
            out[f"{name}_activation"] = (
                getattr(serving, f"{name}_activation_path")(ROOT).exists(),
                getattr(serving, f"{name}_stop_path")(ROOT).exists(),
            )
        today = now.astimezone(serving.JST).date()
        out["route"] = {d.isoformat(): j3._route(d, now)
                        for d in (today, today + dt.timedelta(days=1), dt.date.fromisoformat(WINDOW[1]))}
    return out


def _release_module():
    R = j5._release_module()  # noqa: N806
    original = R._patch_set
    if getattr(original, "j6_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j6_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """J5 -> J6 and the re-pin, all or nothing under 206's locks (non-meeting day; X27's modules are pinned)."""
    c.require(tree() == "j5", "J6_NEEDS_J5_APPLIED")
    return _release_module()._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def rollback(out, *, today=None):
    """Back to J5, only while no X27 activation exists (after one, stop instead)."""
    c.require(tree() == "j6" and not serving.flat_sk_2027h1_activation_path(ROOT).exists(), "J6_ROLLBACK_AFTER_ACTIVATION")
    return _release_module().rollback(out, today=today)


def _parent(now):
    parent = serving.turf_clock_profile_activation(ROOT, now=now)
    c.require(parent is not None, "J6_PARENT_V16_NOT_ACTIVE")
    return parent


def install(staged, *, now=None):
    c.require(tree() == "j6", "J6_INSTALL_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    target = serving.artifact_root(ROOT) / "releases" / X27
    with j3._activation_locks():
        c.require(not target.exists(), "J6_RELEASE_ALREADY_INSTALLED")
        record = c.sealed(c.read(Path(staged).resolve() / "manifest.json"), "release_sha")
        x27_release.load(ROOT, record, _parent(now), folder=Path(staged).resolve())
        shutil.copytree(Path(staged).resolve(), target)
        x27_release.load(ROOT, record, _parent(now), folder=target)
    return {"model": X27, "release_sha": record["release_sha"], "folder": str(target)}


def switch(effective, *, now=None):
    """From `effective` (after today): stop X26 and activate X27, written together; both removed if the probe fails."""
    c.require(tree() == "j6", "J6_SWITCH_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    day = dt.date.fromisoformat(effective)
    x26_active_path, x26_stop_path = serving.flat_extended_2027h1_activation_path(ROOT), serving.flat_extended_2027h1_stop_path(ROOT)
    x27_path = serving.flat_sk_2027h1_activation_path(ROOT)
    with j3._activation_locks():
        c.require(not x27_path.exists() and not x26_stop_path.exists(), "J6_SWITCH_RECORDS_EXIST")
        x26 = serving.flat_extended_2027h1_activation(ROOT, now=now)
        c.require(x26 is not None and x26["effective_date"] < effective < x26["valid_until"], "J6_X26_NOT_ACTIVE_BEFORE")
        c.require(j3._route(day - dt.timedelta(days=1), now)[0] == X26 and j3._route(day, now)[0] == X26,
                  "J6_X26_NOT_ROUTED")
        parent = _parent(now)
        record, _, _, _ = x27_release.load(ROOT, c.sealed(c.read(serving.flat_sk_2027h1_release_path(ROOT)), "release_sha"),
                                           parent)
        stop_value = j3.stop_record(x26, now=now, stop_from=effective)
        value = j3.activation_record(X27, record, parent, FLAT_PARENT_FIELD, now=now, effective=effective,
                                     valid_until=WINDOW[1])
        j3._write_new(x26_stop_path, stop_value)
        try:
            j3._write_new(x27_path, value)
            later = now + dt.timedelta(seconds=1)
            c.require(
                j3._route(day, later)[0] == X27
                and j3._route(day - dt.timedelta(days=1), later)[0] == X26
                and j3._route(dt.date.fromisoformat(WINDOW[1]), later)[0] == PARENT[0],
                "J6_SWITCH_PROBE",
            )
        except BaseException:
            x27_path.unlink(missing_ok=True)
            x26_stop_path.unlink()
            raise
    c.require(x26_active_path.exists(), "J6_X26_ACTIVATION_KEPT")
    return {"x26_stop": stop_value, "x27_activation": value}


def stop(stop_from, *, now=None):
    """From stop_from on (today or later), route back to v16; earlier days keep X27."""
    c.require(tree() == "j6", "J6_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    active = serving.flat_sk_2027h1_activation(ROOT, now=now)
    path = serving.flat_sk_2027h1_stop_path(ROOT)
    with j3._activation_locks():
        c.require(active is not None and not path.exists(), "J6_STOP_PRECONDITION")
        value = j3.stop_record(active, now=now, stop_from=stop_from)
        j3._write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        c.require(j3._route(dt.date.fromisoformat(stop_from), later)[0] == PARENT[0], "J6_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    s = sub.add_parser("stage")
    s.add_argument("--j5", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--swap-back", action="store_true")
    sub.add_parser("plan")
    for name in ("apply", "rollback"):
        a = sub.add_parser(name)
        a.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("install")
    i.add_argument("--staged", type=Path, required=True)
    w = sub.add_parser("switch")
    w.add_argument("--effective", required=True)
    t = sub.add_parser("stop")
    t.add_argument("--from", dest="stop_from", required=True)
    args = p.parse_args(argv)
    if args.action == "patch":
        result = build_patch()
    elif args.action == "stage":
        result = stage(args.output, j5_staged=args.j5)
    elif args.action == "replay":
        result = replay(args.staged, args.day, args.output, swap_back=args.swap_back)
    elif args.action == "plan":
        result = plan()
    elif args.action == "apply":
        result = apply(args.out)
    elif args.action == "rollback":
        result = rollback(args.out)
    elif args.action == "install":
        result = install(args.staged)
    elif args.action == "switch":
        result = switch(args.effective)
    else:
        result = stop(args.stop_from)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
