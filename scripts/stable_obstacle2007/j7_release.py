"""225 J7: J6 の配線に O10(障害の土台を K 入りにした版)を足したパッチ、その照合、入れ方・有効にし方・止め方。

パッチ(`j7-wiring.patch`)は J6 を当てた後の 2 ファイル(`j6-wiring.after-sha256.txt`)を土台にする。中身は
`j7_wiring_edits` の追加分だけ。J6 が入った後に、206 の張り替えで当てる(非開催日・承認が要る)。
J6 を当てないと決めた場合は、J5 の後を土台に作り直す(このファイルは J6 の後だけを受け付ける)。

道具(本番に書くものは、利用者の承認のあとだけ):
- patch:J6 の後のソースに追加分を当てて `j7-wiring.patch` と after の sha 一覧を作る(開発用)。
- replay:J7 のソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を一時の置き場で
  走らせる。当日から O10 を有効にした記録で選ばせ、次を確かめる。
  振り分け(当日 O10・前日と期限日 v7)、書く順(v7 までを書いてから O10)、親の各版が保存済みの予測と一致すること、
  O10 の値(K で v8 と違う・全レース・自分の release_sha)、読み、O9 と重なる日の拒否、O10 の停止記録(当日・翌日は v7)。
- plan / apply / rollback / install / activate / stop:
  - apply:J6 が当たった状態から J7 へ(206 の張り替え)。rollback は O10 の採用記録がない間だけ。
  - install:O10 の配布物を置き場に置く。activate:その日から O10 を有効にする(決定 A:O9 は有効にしない)。
  - stop:その日から O10 を止める(親の v7 に戻る。O9 には戻らない)。

    live/.venv/bin/python -m scripts.stable_obstacle2007.j7_release patch
    live/.venv/bin/python -m scripts.stable_obstacle2007.j7_release replay --staged <o10_release stage の出力> --day 2026-12-13 --output <空>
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
from scripts.stable_base2007 import j6_release as j6
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import rehearsal

from . import j7_wiring_edits, o10_release

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j7-wiring.patch"
AFTER_SHAS = HERE / "j7-wiring.after-sha256.txt"
BASE_SHAS = j6.AFTER_SHAS
KIND = "STABLE_OBSTACLE2007_J7_V1"
RUNTIME_PINS = (
    *j6.RUNTIME_PINS,
    HERE / "__init__.py", HERE / "o10_release.py", HERE / "o10_training.py",
)
O10, O9 = o10_release.MODEL, j6.O9
WINDOW = j6.WINDOW
REHEARSAL_WINDOW = j6.REHEARSAL_WINDOW
PARENT = (serving.TURF_CLOCK_PROFILE_MODEL, serving.OBSTACLE_COLLATERAL_MODEL)
NAMES = j6.NAMES
REPLAY_FLAT_DROPPED = {
    serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL, serving.FLAT_CONNECTION_HISTORY_MODEL,
    serving.FLAT_UKC_AGE_MODEL, serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
}


def tree():
    """'j7', 'j6', 'j5', 'base' or 'other'."""
    if AFTER_SHAS.exists() and {n: c.file_sha(ROOT / n) for n in NAMES} == j3._shas(AFTER_SHAS):
        return "j7"
    return j6.tree()


def _j6_sources():
    if tree() == "j6":
        return {name: (ROOT / name).read_text() for name in NAMES}
    return j6.sources()  # from J5 or the base (j6 checks which)


def sources():
    """The two files with J7: the J6 sources plus the J7 edits."""
    base = _j6_sources()
    edits = {j3.SERVING_FILE: j7_wiring_edits.SERVING, j3.FORECAST_FILE: j7_wiring_edits.FORECAST}
    return {name: j7_wiring_edits.apply_edits(base[name], edits[name]) for name in NAMES}


def build_patch():
    """Development: write `j7-wiring.patch` (J6 after -> J7) and its after list; check it applies to the J6 bytes."""
    before, after = _j6_sources(), sources()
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
        "J7_PATCH_DOES_NOT_APPLY",
    )
    return {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)}


@contextlib.contextmanager
def live_patch():
    """Re-execute the J7 sources into the live module objects of this process only (and back afterwards)."""
    if tree() == "j7":
        yield
        return
    text = sources()
    c.require({n: hashlib.sha256(text[n].encode()).hexdigest() for n in NAMES} == j3._shas(AFTER_SHAS),
              "J7_SOURCES_DIFFER_FROM_AFTER_LIST")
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


def _replay_root(real, tmp, staged):
    """A temporary artifact root: activations (without the 2026 v17-v24 and v8 ones), releases and other folders
    copied; the staged O10 copied in under its release name. Date folders are left out."""
    tmp.mkdir(parents=True)
    for entry in sorted(real.iterdir()):
        name = entry.name
        if name[:2] == "20" or name.endswith(".lock") or name in j3.REPLAY_DROPPED:
            continue
        if entry.is_file():
            (tmp / name).write_bytes(entry.read_bytes())
        else:
            shutil.copytree(entry, tmp / name, ignore=shutil.ignore_patterns("*.lock"))
    shutil.copytree(staged, tmp / "releases" / O10)


@contextlib.contextmanager
def _window():
    """The replay's substitutions: O10's anchor and the serving window become 2026-07..2027-01."""
    with (
        o10_release.rehearsal_anchor(),
        patch.object(serving, "HALFYEAR_2027H1_FROM", REHEARSAL_WINDOW[0]),
        patch.object(serving, "HALFYEAR_2027H1_UNTIL", REHEARSAL_WINDOW[1]),
    ):
        yield


def replay(staged, day, output):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists(), "J7_REPLAY_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    _replay_root(real, tmp, staged)
    saved = j3._saved_day(real, day)
    c.require(serving.OBSTACLE_HALFYEAR_MODEL in saved, "J7_REPLAY_DAY_WITHOUT_OBSTACLE")
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
              "J7_REPLAY_COLLECTION_NOT_PROVEN")
    as_of = {item["input_as_of"] for item in saved[serving.OBSTACLE_HALFYEAR_MODEL].values()}
    c.require(len(as_of) == 1, "J7_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    before = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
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
        _window(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
    ):
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        record = c.sealed(c.read(tmp / "releases" / O10 / "manifest.json"), "release_sha")
        active = j3.activation_record(
            O10, record, collateral, j3.OBSTACLE_PARENT_FIELD, now=before, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        baseline = j3._route(day, now)
        j3._write_new(serving.obstacle_k_2027h1_activation_path(ROOT), active)
        checks["route"] = {
            "day": j3._route(day, now),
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
        # O9 on the same day is refused (decision A: O9 stays inactive; a record for both must stop the route).
        o9_path = serving.obstacle_halfyear_2027h1_activation_path(ROOT)
        o9_value = {k: v for k, v in active.items() if k != "active_sha"}
        j3._write_new(o9_path, c.seal({**o9_value, "model_version": O9}, "active_sha"))
        try:
            j3._route(day, later)
            checks["overlap"] = "routed (not refused)"
        except Exception as exc:
            checks["overlap"] = c.safe_reason(exc)
        o9_path.unlink()
        j3._write_new(serving.obstacle_k_2027h1_stop_path(ROOT), j3.stop_record(active, now=later, stop_from=day.isoformat()))
        checks["route"]["stopped"] = j3._route(day, later)
        checks["route"]["stopped_next_day"] = j3._route(day + dt.timedelta(days=1), later)
    written = {}
    folders = (tmp / day.isoformat()).iterdir() if (tmp / day.isoformat()).is_dir() else ()
    for folder in sorted(p for p in folders if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return _judge(store, day, now, staged, saved, written, order, checks, reads, result, error, record)


def _judge(store, day, now, staged, saved, written, order, checks, reads, result, error, record):
    failures = []
    v8 = saved[serving.OBSTACLE_HALFYEAR_MODEL]
    flat_parents = {m for m in j3.FLAT_PARENTS if m in saved} - REPLAY_FLAT_DROPPED
    obstacle_parents = {m for m in j3.OBSTACLE_PARENTS if m in saved}
    expected = flat_parents | obstacle_parents | {O10}
    if set(written) != expected:
        failures.append({"models": sorted(set(written) ^ expected)})
    compared = {}
    for model, files in written.items():
        if model == O10:
            item = {"races": len(files), "saved_races": len(v8), **j3._equal(files, v8, "horses"),
                    "own_release_sha": sum(f["release_sha"] == record["release_sha"] for f in files.values())}
            # The K foundation changes the probabilities of every race.
            ok = item["races"] == item["saved_races"] == item["own_release_sha"] > 0 and item["horses"] == 0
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
    if O10 not in first or not all(last[m] < first[O10] for m in obstacle_parents if m in last):
        failures.append({"order": "O10 missing or written before a v7-chain model"})
    route = checks["route"]
    if (route["day"] != (PARENT[0], O10) or route["day_before"] != PARENT
            or route["day_without_records"] != PARENT or route["valid_until"] != PARENT):
        failures.append({"route": route})
    if route["stopped"] != PARENT or route["stopped_next_day"] != PARENT:
        failures.append({"stop_route": route})
    if "STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP" not in checks["overlap"]:
        failures.append({"overlap": checks["overlap"]})
    if error is not None:
        failures.append({"publish_error": error})
    if any(reads.get(r) != O10 for r in v8):
        failures.append({"obstacle_reads": reads})
    report = c.seal(
        {
            "schema": "stable-obstacle2007-j7-replay-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "patch": {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)},
            "staged_manifest_sha": c.file_sha(staged / "manifest.json"),
            "publish": result,
            "publish_error": error,
            "route": route,
            "overlap": checks["overlap"],
            "write_order": order,
            "written_vs_saved": compared,
            "reads": reads,
            "substitutions": [
                "J7 sources (J5 + J6 + J7 edits) executed in this process only",
                f"O10 ANCHOR and the serving window -> {REHEARSAL_WINDOW}",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8)",
                "shadow components not run",
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J7_REPLAY_NOT_ACCEPTED: {path}")
    return path


# ---------------------------------------------------------------------------------------------------- operations


def plan(*, now=None):
    """Read-only: patch state, pins, installed release, activation and stop records, routing."""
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
        "release_installed": (serving.artifact_root(ROOT) / "releases" / O10 / "manifest.json").exists(),
    }
    if out["tree"] == "j7":
        out["o10_activation"] = (serving.obstacle_k_2027h1_activation_path(ROOT).exists(),
                                 serving.obstacle_k_2027h1_stop_path(ROOT).exists())
        today = now.astimezone(serving.JST).date()
        out["route"] = {d.isoformat(): j3._route(d, now)
                        for d in (today, today + dt.timedelta(days=1), dt.date.fromisoformat(WINDOW[1]))}
    return out


def _release_module():
    R = j6._release_module()  # noqa: N806
    original = R._patch_set
    if getattr(original, "j7_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j7_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """J6 -> J7 and the re-pin, all or nothing under 206's locks (non-meeting day; O10's modules are pinned)."""
    c.require(tree() == "j6", "J7_NEEDS_J6_APPLIED")
    return _release_module()._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def rollback(out, *, today=None):
    """Back to J6, only while no O10 activation exists (after one, stop instead)."""
    c.require(tree() == "j7" and not serving.obstacle_k_2027h1_activation_path(ROOT).exists(), "J7_ROLLBACK_AFTER_ACTIVATION")
    return _release_module().rollback(out, today=today)


def install(staged, *, now=None):
    c.require(tree() == "j7", "J7_INSTALL_PRECONDITION")
    target = serving.artifact_root(ROOT) / "releases" / O10
    with j3._activation_locks():
        c.require(not target.exists(), "J7_RELEASE_ALREADY_INSTALLED")
        record = c.sealed(c.read(Path(staged).resolve() / "manifest.json"), "release_sha")
        o10_release.verify_release(ROOT, record, directory=Path(staged).resolve())
        shutil.copytree(Path(staged).resolve(), target)
        o10_release.verify_release(ROOT, record, directory=target)
    return {"model": O10, "release_sha": record["release_sha"], "folder": str(target)}


def activate(effective, *, now=None):
    """From `effective` (after today) to the end of the half-year; O9 must not be active (decision A)."""
    c.require(tree() == "j7", "J7_ACTIVATE_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    path, day = serving.obstacle_k_2027h1_activation_path(ROOT), dt.date.fromisoformat(effective)
    with j3._activation_locks():
        c.require(not path.exists() and not serving.obstacle_halfyear_2027h1_activation_path(ROOT).exists(),
                  "J7_ACTIVATION_EXISTS")
        record = c.sealed(c.read(serving.obstacle_k_2027h1_release_path(ROOT)), "release_sha")
        o10_release.verify_release(ROOT, record, directory=serving.obstacle_k_2027h1_release_path(ROOT).parent)
        parent = serving.obstacle_collateral_activation(ROOT, now=now)
        c.require(parent is not None and j3._route(day, now)[1] == PARENT[1], "J7_PARENT_NOT_ROUTED")
        value = j3.activation_record(O10, record, parent, j3.OBSTACLE_PARENT_FIELD, now=now, effective=effective,
                                     valid_until=WINDOW[1], track_code=serving.OBSTACLE_TRACK_CODE)
        j3._write_new(path, value)
        try:
            later = now + dt.timedelta(seconds=1)
            c.require(
                j3._route(day, later)[1] == O10
                and j3._route(day - dt.timedelta(days=1), later)[1] == PARENT[1]
                and j3._route(dt.date.fromisoformat(WINDOW[1]), later)[1] == PARENT[1],
                "J7_ACTIVATION_PROBE",
            )
        except BaseException:
            path.unlink()
            raise
    return value


def stop(stop_from, *, now=None):
    """From stop_from on (today or later), route back to v7; earlier days keep O10."""
    c.require(tree() == "j7", "J7_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    active = serving.obstacle_k_2027h1_activation(ROOT, now=now)
    path = serving.obstacle_k_2027h1_stop_path(ROOT)
    with j3._activation_locks():
        c.require(active is not None and not path.exists(), "J7_STOP_PRECONDITION")
        value = j3.stop_record(active, now=now, stop_from=stop_from)
        j3._write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        c.require(j3._route(dt.date.fromisoformat(stop_from), later)[1] == PARENT[1], "J7_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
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
        result = replay(args.staged, args.day, args.output)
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
