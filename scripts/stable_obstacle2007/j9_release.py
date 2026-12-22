"""229 J9: J7 の配線に O11(O10 の土台の後ろに補正の段を入れた版)を足したパッチ、その照合、入れ方・有効にし方・止め方。

パッチ(`j9-wiring.patch`)は J7 を当てた後の 2 ファイル(`j7-wiring.after-sha256.txt`)を土台にする。中身は
`j9_wiring_edits` の追加分だけ。J7 が入り O10 が動いた後に、206 の張り替えで当てる(非開催日・承認が要る)。
J8(X28)も J6 の後を土台にしているので、J8 を先に当てた場合はこのパッチを J8 の後に作り直す(このファイルは
J7 の後だけを受け付ける)。

道具(本番に書くものは、利用者の承認のあとだけ):
- patch:J7 の後のソースに追加分を当てて `j9-wiring.patch` と after の sha 一覧を作る(開発用)。
- replay:J9 のソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を一時の置き場で
  走らせる。当日から O10 と O11 を有効にした記録で選ばせ、次を確かめる。
  振り分け(当日 O11・前日と期限日 v7)、書く順(v7 まで → O10 → O11)、親の各版が保存済みの予測と一致すること、
  O10 の値が J7 の再生で書いた O10 とビット一致すること(与えたとき)、O11 の値(全レースで O10 と違う・自分の
  release_sha)、読み、O11 の停止(当日から O10)、O10 の停止(O11 も使われず v7)。
- plan / apply / rollback / install / activate / stop:
  - apply:J7 が当たった状態から J9 へ(206 の張り替え)。rollback は O11 の採用記録がない間だけ。
  - install:O11 の配布物を置き場に置く(親 O10 が置かれていること)。activate:その日から O11 を有効にする
    (O10 がその日に使われていること)。stop:その日から O11 を止める(O10 に戻る)。

    live/.venv/bin/python -m scripts.stable_obstacle2007.j9_release patch
    live/.venv/bin/python -m scripts.stable_obstacle2007.j9_release replay --staged <o11 stage> --parent <o10 stage> \
        --day 2026-12-13 --output <空> [--o10-reference <J7 の再生の出力>]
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
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import rehearsal

from . import j7_release as j7
from . import j9_wiring_edits, o10_release, o11_release

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j9-wiring.patch"
AFTER_SHAS = HERE / "j9-wiring.after-sha256.txt"
BASE_SHAS = j7.AFTER_SHAS
KIND = "STABLE_OBSTACLE2007_J9_V1"
RUNTIME_PINS = tuple(dict.fromkeys((
    *j7.RUNTIME_PINS,
    HERE / "o11_release.py", HERE / "o11_stage.py", ROOT / "scripts/stable_base2007/second_stage.py",
    # o10_training (loaded by O10 at serving time) imports these two at module load; J7's list does not name them.
    HERE / "develop.py", HERE / "materials.py",
)))
O11, O10, O9 = o11_release.MODEL, o10_release.MODEL, j7.O9
WINDOW = j7.WINDOW
REHEARSAL_WINDOW = j7.REHEARSAL_WINDOW
PARENT = j7.PARENT
NAMES = j7.NAMES
REPLAY_FLAT_DROPPED = j7.REPLAY_FLAT_DROPPED
O11_PARENT_FIELD = "obstacle_k_2027h1_release_sha"


def tree():
    """'j9', 'j7', 'j6', 'j5', 'base' or 'other'."""
    if AFTER_SHAS.exists() and {n: c.file_sha(ROOT / n) for n in NAMES} == j3._shas(AFTER_SHAS):
        return "j9"
    return j7.tree()


def _j7_sources():
    if tree() == "j7":
        return {name: (ROOT / name).read_text() for name in NAMES}
    return j7.sources()  # from J6, J5 or the base (j7 checks which)


def sources():
    """The two files with J9: the J7 sources plus the J9 edits."""
    base = _j7_sources()
    edits = {j3.SERVING_FILE: j9_wiring_edits.SERVING, j3.FORECAST_FILE: j9_wiring_edits.FORECAST}
    return {name: j9_wiring_edits.apply_edits(base[name], edits[name]) for name in NAMES}


def build_patch():
    """Development: write `j9-wiring.patch` (J7 after -> J9) and its after list; check it applies to the J7 bytes."""
    before, after = _j7_sources(), sources()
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
        "J9_PATCH_DOES_NOT_APPLY",
    )
    return {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)}


@contextlib.contextmanager
def live_patch():
    """Re-execute the J9 sources into the live module objects of this process only (and back afterwards)."""
    if tree() == "j9":
        yield
        return
    text = sources()
    c.require({n: hashlib.sha256(text[n].encode()).hexdigest() for n in NAMES} == j3._shas(AFTER_SHAS),
              "J9_SOURCES_DIFFER_FROM_AFTER_LIST")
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


# ---------------------------------------------------------------------------------------------------- replay


def _replay_root(real, tmp, staged, parent_staged):
    j7._replay_root(real, tmp, parent_staged)  # the copied root with the staged O10 under its release name
    shutil.copytree(staged, tmp / "releases" / O11)


def _broken(*args, **kwargs):
    raise RuntimeError("O11 broken on purpose in the replay")


def replay(staged, parent_staged, day, output, *, o10_reference=None, break_o11=False):
    staged, parent_staged, output = (Path(p).resolve() for p in (staged, parent_staged, output))
    c.require(not output.exists(), "J9_REPLAY_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    _replay_root(real, tmp, staged, parent_staged)
    saved = j3._saved_day(real, day)
    c.require(serving.OBSTACLE_HALFYEAR_MODEL in saved, "J9_REPLAY_DAY_WITHOUT_OBSTACLE")
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
              "J9_REPLAY_COLLECTION_NOT_PROVEN")
    as_of = {item["input_as_of"] for item in saved[serving.OBSTACLE_HALFYEAR_MODEL].values()}
    c.require(len(as_of) == 1, "J9_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    before = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
    order, checks, timing = [], {}, {}

    def recorder(original, position):
        def write(*args, **kwargs):
            order.append(args[position])
            return original(*args, **kwargs)
        return write

    def no_shadow(name, package=None):
        raise RuntimeError("shadow components are not run in the replay")

    def timed(function):
        def call(*args, **kwargs):
            started = dt.datetime.now(dt.UTC)
            try:
                return function(*args, **kwargs)
            finally:
                timing.setdefault(function.__module__.rsplit(".", 1)[-1], []).append(
                    (dt.datetime.now(dt.UTC) - started).total_seconds())
        return call

    with (
        live_patch(),
        j7._window(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
        patch.object(o10_release, "predict", timed(o10_release.predict)),
        patch.object(o11_release, "predict", timed(_broken if break_o11 else o11_release.predict)),
    ):
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        parent_record = c.sealed(c.read(tmp / "releases" / O10 / "manifest.json"), "release_sha")
        record = c.sealed(c.read(tmp / "releases" / O11 / "manifest.json"), "release_sha")
        o10_active = j3.activation_record(
            O10, parent_record, collateral, j3.OBSTACLE_PARENT_FIELD, now=before, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        active = j3.activation_record(
            O11, record, o10_active, O11_PARENT_FIELD, now=before, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        baseline = j3._route(day, now)
        j3._write_new(serving.obstacle_k_2027h1_activation_path(ROOT), o10_active)
        only_o10 = j3._route(day, now)
        j3._write_new(serving.obstacle_k_stage_2027h1_activation_path(ROOT), active)
        checks["route"] = {
            "day": j3._route(day, now),
            "day_only_o10_record": only_o10,
            "day_before": j3._route(day - dt.timedelta(days=1), now),
            "day_without_records": baseline,
            "valid_until": j3._route(dt.date.fromisoformat(REHEARSAL_WINDOW[1]), now),
        }
        try:
            result = forecast.publish(day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]))
            error = None
        except Exception as exc:
            result, error = None, f"{type(exc).__name__}: {c.safe_reason(exc)}"
        later = now + dt.timedelta(hours=1)
        reads = {}
        for race in sorted(saved[serving.OBSTACLE_HALFYEAR_MODEL]):
            try:
                reads[race] = serving.read_forecast(
                    serving.forecast_path(ROOT, day, race, model=j3._route(day, later)[1] or serving.MODEL),
                    day, race, now=later,
                )["model_version"]
            except Exception as exc:
                reads[race] = f"error: {c.safe_reason(exc)}"
        # O11 with a parent field that names another O10 is refused.
        stage_path = serving.obstacle_k_stage_2027h1_activation_path(ROOT)
        stage_path.unlink()
        wrong = {k: v for k, v in active.items() if k != "active_sha"} | {O11_PARENT_FIELD: "0" * 64}
        j3._write_new(stage_path, c.seal(wrong, "active_sha"))
        try:
            j3._route(day, later)
            checks["wrong_parent"] = "routed (not refused)"
        except Exception as exc:
            checks["wrong_parent"] = c.safe_reason(exc)
        stage_path.unlink()
        j3._write_new(stage_path, active)
        # Stops: O11 from the day -> O10; then O10 from the day too -> v7 (O11 is not used without O10).
        j3._write_new(serving.obstacle_k_stage_2027h1_stop_path(ROOT),
                      j3.stop_record(active, now=later, stop_from=day.isoformat()))
        checks["route"]["o11_stopped"] = j3._route(day, later)
        checks["route"]["o11_stopped_next_day"] = j3._route(day + dt.timedelta(days=1), later)
        serving.obstacle_k_stage_2027h1_stop_path(ROOT).unlink()
        j3._write_new(serving.obstacle_k_2027h1_stop_path(ROOT),
                      j3.stop_record(o10_active, now=later, stop_from=day.isoformat()))
        checks["route"]["o10_stopped"] = j3._route(day, later)
    written = {}
    folders = (tmp / day.isoformat()).iterdir() if (tmp / day.isoformat()).is_dir() else ()
    for folder in sorted(p for p in folders if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    reference = None
    if o10_reference is not None:
        folder = Path(o10_reference).resolve() / "root" / "stable-forecast" / day.isoformat() / O10
        reference = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return _judge(store, day, now, staged, parent_staged, saved, written, order, checks, reads, result, error,
                  record, parent_record, reference, timing, break_o11)


def _judge(store, day, now, staged, parent_staged, saved, written, order, checks, reads, result, error,
           record, parent_record, reference, timing, break_o11=False):
    failures = []
    v8 = saved[serving.OBSTACLE_HALFYEAR_MODEL]
    flat_parents = {m for m in j3.FLAT_PARENTS if m in saved} - REPLAY_FLAT_DROPPED
    obstacle_parents = {m for m in j3.OBSTACLE_PARENTS if m in saved}
    expected = flat_parents | obstacle_parents | {O10} | (set() if break_o11 else {O11})
    if set(written) != expected:
        failures.append({"models": sorted(set(written) ^ expected)})
    compared = {}
    for model, files in written.items():
        if model in (O10, O11):
            own = record if model == O11 else parent_record
            item = {"races": len(files), "saved_races": len(v8), **j3._equal(files, v8, "horses"),
                    "own_release_sha": sum(f["release_sha"] == own["release_sha"] for f in files.values())}
            ok = item["races"] == item["saved_races"] == item["own_release_sha"] > 0 and item["horses"] == 0
            if model == O11:
                item["equal_to_o10"] = j3._equal(files, written.get(O10, {}), "horses")
                ok = ok and item["equal_to_o10"]["horses"] == 0
            elif reference is not None:
                item["equal_to_j7_replay"] = j3._equal(files, reference, "horses", "input_sha", "release_sha")
                ok = ok and len(reference) == len(files) == item["equal_to_j7_replay"]["horses"] \
                    == item["equal_to_j7_replay"]["input_sha"] == item["equal_to_j7_replay"]["release_sha"]
        else:
            reference_files = saved.get(model, {})
            item = {"races": len(files), "saved_races": len(reference_files),
                    **j3._equal(files, reference_files, "horses", "input_sha", "release_sha")}
            ok = item["races"] == item["saved_races"] == item["horses"] == item["input_sha"] == item["release_sha"] > 0
        compared[model] = item
        if not ok:
            failures.append({"model": model, **item})
    first = {m: order.index(m) for m in set(order)}
    last = {m: len(order) - 1 - order[::-1].index(m) for m in set(order)}
    if break_o11:
        status = (result or {}).get("obstacle_forecast", {})
        if O10 not in first or O11 in first or status.get("status") == "STABLE_OBSTACLE_READY":
            failures.append({"broken_o11": {"order": order, "obstacle_forecast": status}})
    elif (O11 not in first or O10 not in first
            or not all(last[m] < first[O10] for m in obstacle_parents if m in last) or not last[O10] < first[O11]):
        failures.append({"order": "O11/O10 missing or written out of order (v1-v7, then O10, then O11)"})
    route = checks["route"]
    if (route["day"] != (PARENT[0], O11) or route["day_only_o10_record"] != (PARENT[0], O10)
            or route["day_before"] != PARENT or route["day_without_records"] != PARENT or route["valid_until"] != PARENT):
        failures.append({"route": route})
    if (route["o11_stopped"] != (PARENT[0], O10) or route["o11_stopped_next_day"] != (PARENT[0], O10)
            or route["o10_stopped"] != PARENT):
        failures.append({"stop_route": route})
    if "STABLE_OBSTACLE_K_STAGE_2027H1_PARENT_RELEASE_CHANGED" not in checks["wrong_parent"]:
        failures.append({"wrong_parent": checks["wrong_parent"]})
    if error is not None:
        failures.append({"publish_error": error})
    if not break_o11 and any(reads.get(r) != O11 for r in v8):
        failures.append({"obstacle_reads": reads})
    report = c.seal(
        {
            "schema": "stable-obstacle2007-j9-replay-v1",
            "break_o11": break_o11,
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "patch": {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)},
            "staged_manifest_sha": c.file_sha(staged / "manifest.json"),
            "parent_manifest_sha": c.file_sha(parent_staged / "manifest.json"),
            "publish": result,
            "publish_error": error,
            "route": route,
            "wrong_parent": checks["wrong_parent"],
            "write_order": order,
            "written_vs_saved": compared,
            "reads": reads,
            "seconds": timing,
            "substitutions": [
                "J9 sources (J5 + J6 + J7 + J9 edits) executed in this process only",
                f"O10 ANCHOR and the serving window -> {REHEARSAL_WINDOW}",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8)",
                "shadow components not run",
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J9_REPLAY_NOT_ACCEPTED: {path}")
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
        "release_installed": {m: (serving.artifact_root(ROOT) / "releases" / m / "manifest.json").exists()
                              for m in (O10, O11)},
    }
    if out["tree"] == "j9":
        out["o11_activation"] = (serving.obstacle_k_stage_2027h1_activation_path(ROOT).exists(),
                                 serving.obstacle_k_stage_2027h1_stop_path(ROOT).exists())
        today = now.astimezone(serving.JST).date()
        out["route"] = {d.isoformat(): j3._route(d, now)
                        for d in (today, today + dt.timedelta(days=1), dt.date.fromisoformat(WINDOW[1]))}
    return out


def _release_module():
    R = j7._release_module()  # noqa: N806
    original = R._patch_set
    if getattr(original, "j9_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j9_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """J7 -> J9 and the re-pin, all or nothing under 206's locks (non-meeting day; O11's modules are pinned)."""
    c.require(tree() == "j7", "J9_NEEDS_J7_APPLIED")
    return _release_module()._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def rollback(out, *, today=None):
    """Back to J7, only while no O11 activation exists (after one, stop instead)."""
    c.require(tree() == "j9" and not serving.obstacle_k_stage_2027h1_activation_path(ROOT).exists(),
              "J9_ROLLBACK_AFTER_ACTIVATION")
    return _release_module().rollback(out, today=today)


def install(staged, *, now=None):
    c.require(tree() == "j9", "J9_INSTALL_PRECONDITION")
    target = serving.artifact_root(ROOT) / "releases" / O11
    parent_folder = serving.obstacle_k_2027h1_release_path(ROOT).parent
    with j3._activation_locks():
        c.require(not target.exists(), "J9_RELEASE_ALREADY_INSTALLED")
        record = c.sealed(c.read(Path(staged).resolve() / "manifest.json"), "release_sha")
        o11_release.verify(ROOT, record, directory=Path(staged).resolve(), parent_directory=parent_folder)
        shutil.copytree(Path(staged).resolve(), target)
        o11_release.verify(ROOT, record, directory=target, parent_directory=parent_folder)
    return {"model": O11, "release_sha": record["release_sha"], "folder": str(target)}


def activate(effective, *, now=None):
    """From `effective` (after today) to the end of the half-year; O10 must be routed on that day."""
    c.require(tree() == "j9", "J9_ACTIVATE_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    path, day = serving.obstacle_k_stage_2027h1_activation_path(ROOT), dt.date.fromisoformat(effective)
    with j3._activation_locks():
        c.require(not path.exists(), "J9_ACTIVATION_EXISTS")
        record = c.sealed(c.read(serving.obstacle_k_stage_2027h1_release_path(ROOT)), "release_sha")
        o11_release.verify(ROOT, record)
        parent = serving.obstacle_k_2027h1_activation(ROOT, now=now)
        c.require(parent is not None and j3._route(day, now)[1] == O10, "J9_PARENT_NOT_ROUTED")
        value = j3.activation_record(O11, record, parent, O11_PARENT_FIELD, now=now, effective=effective,
                                     valid_until=parent["valid_until"], track_code=serving.OBSTACLE_TRACK_CODE)
        j3._write_new(path, value)
        try:
            later = now + dt.timedelta(seconds=1)
            c.require(
                j3._route(day, later)[1] == O11
                and j3._route(day - dt.timedelta(days=1), later)[1] == j3._route(day - dt.timedelta(days=1), now)[1]
                and j3._route(dt.date.fromisoformat(WINDOW[1]), later)[1] == PARENT[1],
                "J9_ACTIVATION_PROBE",
            )
        except BaseException:
            path.unlink()
            raise
    return value


def stop(stop_from, *, now=None):
    """From stop_from on (today or later), route back to O10; earlier days keep O11."""
    c.require(tree() == "j9", "J9_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    active = serving.obstacle_k_stage_2027h1_activation(ROOT, now=now)
    path = serving.obstacle_k_stage_2027h1_stop_path(ROOT)
    with j3._activation_locks():
        c.require(active is not None and not path.exists(), "J9_STOP_PRECONDITION")
        value = j3.stop_record(active, now=now, stop_from=stop_from)
        j3._write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        c.require(j3._route(dt.date.fromisoformat(stop_from), later)[1] != O11, "J9_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--parent", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--o10-reference", type=Path)
    r.add_argument("--break-o11", action="store_true", help="O11 raises: O10 (and v1-v7) must stay written")
    sub.add_parser("plan")
    for name in ("apply", "rollback"):
        a = sub.add_parser(name)
        a.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("install")
    i.add_argument("--staged", type=Path, required=True)
    v = sub.add_parser("activate")
    v.add_argument("--effective", required=True)
    t = sub.add_parser("stop")
    t.add_argument("--from", dest="stop_from", required=True)
    args = p.parse_args(argv)
    if args.action == "patch":
        result = build_patch()
    elif args.action == "replay":
        result = replay(args.staged, args.parent, args.day, args.output, o10_reference=args.o10_reference,
                        break_o11=args.break_o11)
    elif args.action == "plan":
        result = plan()
    elif args.action == "apply":
        result = apply(args.out)
    elif args.action == "rollback":
        result = rollback(args.out)
    elif args.action == "install":
        result = install(args.staged)
    elif args.action == "activate":
        result = activate(args.effective)
    else:
        result = stop(args.stop_from)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
