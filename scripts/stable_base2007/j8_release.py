"""228 J8: J6 の配線に X28(X27 + 着順で学ぶ補正の段)を足したパッチ、その照合、入れ方・切り替え方・止め方。

パッチ(`j8-wiring.patch`)は J6 を当てた後の 2 ファイル(`j6-wiring.after-sha256.txt`)を土台にする。
中身は `j8_wiring_edits` の追加分だけ。J6 が入った後に 206 の張り替えで当てる(非開催日・承認が要る)。

道具(本番に書くものは、利用者の承認のあとだけ):
- patch:J6 の後のソースに追加分を当てて `j8-wiring.patch` と after の sha 一覧を作る(開発用)。
- stage:J6 の照合用の X26・O9・X27 を写し、その X27 に結びつけた照合用の X28 を作る(期間 2026-07〜2027-01)。
- replay:J8 のソースを 1 つのプロセスの中だけで読み込み、保存済みの朝の入力で本番の `publish` を一時の置き場で走らせる。
  前々日に X26、当日から X26 を止めて X27、同じ当日から X28 を有効にした記録で選ばせ、次を確かめる(spec 228 §5 照合 3):
  振り分け(当日 X28・前日 X26・期限日 v16)、書く順(v16 → X27 → X28)、v2〜v16 が保存済みと一致、
  X27 が J6 の再生で書いたものとバイト一致(`--j6-replay`)、X28 の値が同じ行にオフラインの道具を当てた値と一致、
  合計 1・2・3 と順序、読み、もう一度走らせても何も変わらないこと、X28 の停止(X27 に戻る)、X27 の停止(v16 に戻る)。
  `--zero-weight`:重みを 0 にして走らせ、X28 が X27 と馬の確率までビット一致することを確かめる。
  `--break score|apply`:段の点数、または足す所で 1 回目を失敗させ、v16 と X27 が残ること、
  `apply` では 2 回目の実行で X28 が埋まることを確かめる。
- plan / apply / rollback / install / switch / stop:
  - apply:J6 が当たった状態から J8 へ。rollback は X28 の採用記録がない間だけ。
  - install:X28 の配布物を置き場に置く(X27 が置かれていること)。
  - switch:その日から X28 を有効にする(X27 の記録は変えない)。
  - stop:その日から X28 を止める(X27 に戻る)。

    live/.venv/bin/python -m scripts.stable_base2007.j8_release stage --j6 <j6 stage の出力> --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.j8_release replay --staged <stage の出力> --day 2026-12-13 --output <空のフォルダ>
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

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_eval import stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import j5_release as j5
from scripts.stable_rollover221 import rehearsal

from . import j6_release as j6
from . import j8_wiring_edits, second_stage, x28_release

ROOT = c.ROOT
HERE = Path(__file__).resolve().parent
PATCH = HERE / "j8-wiring.patch"
AFTER_SHAS = HERE / "j8-wiring.after-sha256.txt"
BASE_SHAS = j6.AFTER_SHAS
KIND = "STABLE_BASE2007_J8_V1"
RUNTIME_PINS = (*j6.RUNTIME_PINS, HERE / "x28_release.py", HERE / "second_stage.py")
X26, X27, X28, O9 = j6.X26, j6.X27, x28_release.MODEL, j6.O9
WINDOW = j6.WINDOW
REHEARSAL_WINDOW = j6.REHEARSAL_WINDOW
PARENT_FIELD = "flat_sk_2027h1_release_sha"
PARENT = j6.PARENT
NAMES = j6.NAMES
HEADS = second_stage.HEADS
OFFLINE_TOLERANCE = 1e-12
ACTIVE, STOP, RELEASE = (f"flat_sk_stage_2027h1_{k}_path" for k in ("activation", "stop", "release"))


def tree():
    """'j8' (J8 applied), 'j6', 'j5', 'base' or 'other'."""
    if AFTER_SHAS.exists() and {name: c.file_sha(ROOT / name) for name in NAMES} == j3._shas(AFTER_SHAS):
        return "j8"
    return j6.tree()


def _j6_sources():
    state = tree()
    if state == "j6":
        return {name: (ROOT / name).read_text() for name in NAMES}
    c.require(state in ("base", "j5"), f"J8_TREE_{state.upper()}")
    return j6.sources()


def sources():
    """The two files with J8: the J6 sources plus the J8 edits."""
    j6_text = _j6_sources()
    edits = {j3.SERVING_FILE: j8_wiring_edits.SERVING, j3.FORECAST_FILE: j8_wiring_edits.FORECAST}
    return {name: j8_wiring_edits.apply_edits(j6_text[name], edits[name]) for name in NAMES}


def build_patch():
    """Development: write `j8-wiring.patch` (J6 after -> J8) and its after list; check it applies to the J6 bytes."""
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
        "J8_PATCH_DOES_NOT_APPLY",
    )
    return {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)}


@contextlib.contextmanager
def live_patch():
    """Re-execute the J8 sources into the live module objects of this process only (and back afterwards)."""
    if tree() == "j8":
        yield
        return
    text = sources()
    c.require({n: hashlib.sha256(text[n].encode()).hexdigest() for n in NAMES} == j3._shas(AFTER_SHAS),
              "J8_SOURCES_DIFFER_FROM_AFTER_LIST")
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


def stage(output, *, j6_staged):
    """Copy the J6 rehearsal releases and prepare a rehearsal X28 on that X27 (same stage material as the real one)."""
    output = Path(output).resolve()
    c.require(not output.exists(), "J8_STAGE_OUTPUT_EXISTS")
    for name in ("x26", "o9", "x27"):
        shutil.copytree(Path(j6_staged).resolve() / name, output / name)
    x28 = x28_release.prepare(output / "x28", x27_folder=output / "x27")
    return {name: str(output / name / "manifest.json") for name in ("x26", "o9", "x27")} | {"x28": str(x28)}


def _snapshot(folder):
    return {str(p.relative_to(folder)): c.file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def _offline(record, model, frames, parent_files):
    """X28's values from the rows X27 gave its trees and X27's written forecasts, with the plain functions."""
    rows = pd.concat([f[[*x28_release.KEYS, *record["columns"]]] for f in frames], ignore_index=True)
    score, _ = second_stage.scores(model, rows, record["columns"])
    by_horse = dict(zip(zip(rows.race_id.astype(str), rows.horse_id.astype(str), strict=True), score, strict=True))
    out = {}
    for race_id, value in parent_files.items():
        field = pd.DataFrame(value["horses"]).assign(race_id=race_id)
        s = np.array([by_horse[race_id, h] for h in field.horse_id])
        made, _ = second_stage.apply(field, s - s.mean(), record["weights"])
        out[race_id] = made
    return out


def replay(staged, day, output, *, zero_weight=False, break_at=None, j6_replay=None):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists() and break_at in (None, "score", "apply") and not (zero_weight and break_at),
              "J8_REPLAY_ARGUMENTS")
    store = ArtifactStore(output)
    real = serving.artifact_root(ROOT)
    tmp = store.path("root") / "stable-forecast"
    j5._replay_root(real, tmp, staged)
    shutil.copytree(staged / "x27", tmp / "releases" / X27)
    shutil.copytree(staged / "x28", tmp / "releases" / X28)
    saved = j3._saved_day(real, day)
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
              "J8_REPLAY_COLLECTION_NOT_PROVEN")
    as_of = {item["input_as_of"] for item in saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL].values()}
    c.require(len(as_of) == 1, "J8_REPLAY_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    first = dt.datetime.combine(day - dt.timedelta(days=2), dt.time(12), serving.JST)
    second = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(12), serving.JST)
    order, checks, captured, runs = [], {}, [], []

    def recorder(original, position):
        def write(*args, **kwargs):
            order.append(args[position])
            return original(*args, **kwargs)
        return write

    def no_shadow(name, package=None):
        raise RuntimeError("shadow components are not run in the replay")

    real_publish, real_scores, real_apply = x28_release.publish, x28_release.stage_scores, second_stage.apply
    broken = {"left": 1 if break_at else 0}

    def publish_x28(root, selected, parent_activation, the_day, cutoff, frames, **kwargs):
        captured.extend(frames)
        order.append(X28)
        return real_publish(root, selected, parent_activation, the_day, cutoff, frames, **kwargs)

    def scores(*args, **kwargs):
        if break_at == "score" and broken["left"]:
            broken["left"] -= 1
            raise ValueError("J8_REPLAY_BROKEN_SCORE")
        return real_scores(*args, **kwargs)

    def apply(values, score, weights, **kwargs):
        if break_at == "apply" and broken["left"]:
            broken["left"] -= 1
            raise ValueError("J8_REPLAY_BROKEN_APPLY")
        if zero_weight:
            weights = dict.fromkeys(weights, 0.0)
        return real_apply(values, score, weights, **kwargs)

    def run():
        try:
            result = forecast.publish(day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]))
            runs.append({"result": result, "error": None})
        except Exception as exc:
            runs.append({"result": None, "error": f"{type(exc).__name__}: {c.safe_reason(exc)}"})
        return _snapshot(tmp / day.isoformat()) if (tmp / day.isoformat()).is_dir() else {}

    def flat_reads(at):
        out = {}
        for race in sorted(saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL]):
            try:
                out[race] = stable_slots.read_probability(ROOT, day, race, now=at)["model_version"]
            except Exception as exc:
                out[race] = f"error: {c.safe_reason(exc)}"
        return out

    with (
        live_patch(),
        j5.rehearsal_window(),
        patch.object(serving, "artifact_root", lambda root: tmp),
        patch.object(serving, "HALFYEAR_2027H1_FROM", REHEARSAL_WINDOW[0]),
        patch.object(serving, "HALFYEAR_2027H1_UNTIL", REHEARSAL_WINDOW[1]),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(forecast, "_write_forecasts", recorder(forecast._write_forecasts, 3)),
        patch.object(forecast, "_write_obstacle_forecast", recorder(forecast._write_obstacle_forecast, 4)),
        patch.object(x28_release, "publish", publish_x28),
        patch.object(x28_release, "stage_scores", scores),
        patch.object(second_stage, "apply", apply),
    ):
        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        collateral = serving.obstacle_collateral_activation(ROOT, now=now)
        records = {m: c.sealed(c.read(tmp / "releases" / m / "manifest.json"), "release_sha")
                   for m in (X26, X27, X28, O9)}
        x26_active = j3.activation_record(
            X26, records[X26], stock, j6.FLAT_PARENT_FIELD, now=first, effective=(day - dt.timedelta(days=1)).isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        x27_active = j3.activation_record(
            X27, records[X27], stock, j6.FLAT_PARENT_FIELD, now=second, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        x28_active = j3.activation_record(
            X28, records[X28], x27_active, PARENT_FIELD, now=second, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW,
        )
        o9_active = j3.activation_record(
            O9, records[O9], collateral, j3.OBSTACLE_PARENT_FIELD, now=second, effective=day.isoformat(),
            valid_until=REHEARSAL_WINDOW[1], window=REHEARSAL_WINDOW, track_code=serving.OBSTACLE_TRACK_CODE,
        )
        baseline = j3._route(day - dt.timedelta(days=2), now)
        j3._write_new(serving.flat_extended_2027h1_activation_path(ROOT), x26_active)
        j3._write_new(serving.flat_extended_2027h1_stop_path(ROOT),
                      j3.stop_record(x26_active, now=second, stop_from=day.isoformat()))
        j3._write_new(serving.flat_sk_2027h1_activation_path(ROOT), x27_active)
        checks["route_without_x28"] = j3._route(day, now)
        j3._write_new(getattr(serving, ACTIVE)(ROOT), x28_active)
        j3._write_new(serving.obstacle_halfyear_2027h1_activation_path(ROOT), o9_active)
        checks["route"] = {
            "day": j3._route(day, now),
            "day_before": j3._route(day - dt.timedelta(days=1), now),
            "two_days_before": j3._route(day - dt.timedelta(days=2), now),
            "two_days_before_without_records": baseline,
            "valid_until": j3._route(dt.date.fromisoformat(REHEARSAL_WINDOW[1]), now),
            "day_without_x28_record": checks.pop("route_without_x28"),
        }
        later = now + dt.timedelta(hours=1)
        after_first = run()
        reads_after_first = flat_reads(later)
        after_second = run()
        reads = {"flat": flat_reads(later), "obstacle": {}}
        for race in sorted(saved.get(serving.OBSTACLE_HALFYEAR_MODEL, {})):
            try:
                reads["obstacle"][race] = serving.read_forecast(
                    serving.forecast_path(ROOT, day, race, model=j3._route(day, later)[1] or serving.MODEL),
                    day, race, now=later,
                )["model_version"]
            except Exception as exc:
                reads["obstacle"][race] = f"error: {c.safe_reason(exc)}"
        j3._write_new(getattr(serving, STOP)(ROOT), j3.stop_record(x28_active, now=later, stop_from=day.isoformat()))
        checks["route"]["x28_stopped"] = j3._route(day, later)
        checks["route"]["x28_stopped_next_day"] = j3._route(day + dt.timedelta(days=1), later)
        x28_stop_reads = flat_reads(later)
        j3._write_new(serving.flat_sk_2027h1_stop_path(ROOT), j3.stop_record(x27_active, now=later, stop_from=day.isoformat()))
        checks["route"]["x27_stopped_too"] = j3._route(day, later)
        x27_stop_reads = flat_reads(later)
        record, model = x28_release.load(tmp / "releases" / X28, parent=records[X27])
    written = {}
    for folder in sorted(p for p in (tmp / day.isoformat()).iterdir() if p.is_dir() and p.name != "inputs"):
        written[folder.name] = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    offline = _offline(record, model, captured, written.get(X27, {})) if captured and not zero_weight else {}
    return _judge(store, day, now, staged, saved, written, order, checks, runs, after_first, after_second,
                  reads_after_first, reads, x28_stop_reads, x27_stop_reads, records, offline, captured,
                  zero_weight, break_at, j6_replay)


def _judge(store, day, now, staged, saved, written, order, checks, runs, after_first, after_second,
           reads_after_first, reads, x28_stop_reads, x27_stop_reads, records, offline, captured,
           zero_weight, break_at, j6_replay):
    failures = []
    v24 = saved[serving.FLAT_EXPOSURE_SPECIALIST_MODEL]
    flat_races = set(v24)
    has_obstacle = serving.OBSTACLE_HALFYEAR_MODEL in saved
    flat_parents = {m for m in j3.FLAT_PARENTS if m in saved} - {
        serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL, serving.FLAT_CONNECTION_HISTORY_MODEL,
        serving.FLAT_UKC_AGE_MODEL, serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
    }
    expected = flat_parents | {X27} | (set() if break_at == "score" else {X28})
    if has_obstacle:
        expected |= {m for m in j3.OBSTACLE_PARENTS if m in saved} | {O9}
    made = {m for m, files in written.items() if files}  # a folder without a forecast is not a written model
    if made != expected:
        failures.append({"models": sorted(made ^ expected)})
    compared = {}
    for model in sorted(flat_parents):  # v2-v16: what the day's own run saved
        files, reference = written.get(model, {}), saved.get(model, {})
        item = {"races": len(files), "saved_races": len(reference),
                **j3._equal(files, reference, "horses", "input_sha", "release_sha")}
        compared[model] = item
        if not item["races"] == item["saved_races"] == item["horses"] == item["input_sha"] == item["release_sha"] > 0:
            failures.append({"model": model, **item})
    x27_files, x28_files = written.get(X27, {}), written.get(X28, {})
    if set(x27_files) != flat_races or any(f["release_sha"] != records[X27]["release_sha"] for f in x27_files.values()):
        failures.append({"x27": {"races": len(x27_files), "saved_races": len(flat_races)}})
    x27_same = None
    if j6_replay is not None:  # X27 with X28 on top is byte-for-byte X27 without it
        folder = Path(j6_replay).resolve() / "root" / "stable-forecast"
        c.require(c.file_sha(folder / "releases" / X27 / "manifest.json") == c.file_sha(staged / "x27" / "manifest.json"),
                  "J8_REPLAY_J6_REPLAY_HAS_ANOTHER_X27")
        theirs = _snapshot(folder / day.isoformat() / X27)
        mine = _snapshot(store.path("root") / "stable-forecast" / day.isoformat() / X27)
        x27_same = {"files": len(mine), "j6_files": len(theirs), "identical": mine == theirs}
        if not (mine == theirs and len(mine) > len(flat_races)):
            failures.append({"x27_vs_j6_replay": x27_same})
    x28 = {"races": len(x28_files), "own_release_sha": 0, "equals_x27": 0, "compared_with_offline": 0,
           "max_gap_to_offline": 0.0, "kept_as_parent": 0, "max_sum_error": 0.0, "order_or_range_broken": 0,
           "max_abs_win_change": 0.0}
    for race_id, value in x28_files.items():
        parent = x27_files[race_id]
        mine = pd.DataFrame(value["horses"])
        theirs = pd.DataFrame(parent["horses"])
        x28["own_release_sha"] += value["release_sha"] == records[X28]["release_sha"]
        same = (list(mine.horse_id) == list(theirs.horse_id) and list(mine.horse_number) == list(theirs.horse_number)
                and all(np.array_equal(mine[h].to_numpy(), theirs[h].to_numpy()) for h in HEADS))
        x28["equals_x27"] += same
        if race_id in offline:
            x28["compared_with_offline"] += 1
            x28["max_gap_to_offline"] = max(x28["max_gap_to_offline"], *(
                float(np.abs(mine[h].to_numpy() - offline[race_id][h].to_numpy()).max()) for h in HEADS))
        values = mine[list(HEADS)].to_numpy()
        x28["max_sum_error"] = max(x28["max_sum_error"], float(np.abs(values.sum(axis=0) - (1, 2, 3)).max()))
        x28["order_or_range_broken"] += bool(
            (values[:, 0] > values[:, 1]).any() or (values[:, 1] > values[:, 2]).any()
            or (values < 0).any() or (values > 1).any())
        x28["max_abs_win_change"] = max(
            x28["max_abs_win_change"], float(np.abs(mine[HEADS[0]] - theirs[HEADS[0]]).max()))
        other = {k: v for k, v in value.items() if k not in ("horses", "model_version", "release_sha", "input_sha", "forecast_sha")}
        if other != {k: parent[k] for k in other}:
            failures.append({"x28_other_fields": race_id})
    applied = store.path("root") / "stable-forecast" / day.isoformat() / X28 / "applied"
    x28["kept_as_parent"] = sum(json.loads(p.read_text())["kept_as_parent"] for p in applied.glob("*.json")) if applied.is_dir() else 0
    stage_rows = {(str(r), str(h)) for f in captured for r, h in zip(f.race_id, f.horse_id, strict=True)}
    x27_rows = {(r, h["horse_id"]) for r, f in x27_files.items() for h in f["horses"]}
    x28["stage_rows"], x28["x27_rows"] = len(stage_rows), len(x27_rows)
    route = checks["route"]
    first, second = runs

    def failed(run):  # with an obstacle race on the day, `publish` reports the flat failure instead of raising
        return run["error"] is not None or run["result"]["status"] == "STABLE_FORECAST_UNAVAILABLE"

    def reason(run):
        return run["error"] or run["result"].get("reason", "")
    if break_at == "score":
        # the rows X27 gave its trees are gone after the run, so the day's X28 stays missing until X28 is stopped
        ok = (failed(first) and failed(second) and "X28_STAGE_RECORD_MISSING" in reason(second)
              and not x28_files and after_first == after_second
              and all(str(v).startswith("error") for v in reads["flat"].values()))
        if not ok:
            failures.append({"break_score": {"runs": runs, "x28_races": len(x28_files)}})
    else:
        whole = x28["races"] == len(flat_races) == x28["own_release_sha"] and set(x28_files) == flat_races
        if not (whole and x28["max_sum_error"] <= 1e-8 and not x28["order_or_range_broken"]
                and stage_rows == x27_rows):
            failures.append({"x28": x28})
        if zero_weight:
            if x28["equals_x27"] != x28["races"]:
                failures.append({"zero_weight_differs_from_x27": x28})
        elif not (x28["compared_with_offline"] == x28["races"] and x28["max_gap_to_offline"] <= OFFLINE_TOLERANCE
                  and x28["equals_x27"] < x28["races"]):
            failures.append({"x28_vs_offline": x28})
        if any(reads["flat"].get(r) != X28 for r in flat_races):
            failures.append({"flat_reads": reads["flat"]})
        if break_at == "apply":
            if not (failed(first) and not failed(second) and second["result"]["races_written"] == len(flat_races)
                    and all(str(v).startswith("error") for v in reads_after_first.values())
                    and not any(k.startswith(f"{X28}/") and k.count("/") == 1 for k in after_first)):
                failures.append({"break_apply": runs})
        else:
            if not (not failed(first) and first["result"]["races_written"] == len(flat_races)
                    and first["result"]["status"] == "STABLE_FORECAST_READY"):
                failures.append({"first_run": first})
            if not (not failed(second) and second["result"]["races_written"] == 0 and after_first == after_second):
                failures.append({"second_run_changed_something": second})
    position = {m: [i for i, v in enumerate(order) if v == m] for m in set(order)}
    if not (X27 in position and all(max(position[m]) < min(position[X27]) for m in flat_parents if m in position)
            and X28 in position and max(position[X27]) < max(position[X28])):
        failures.append({"order": order})
    if (route["day"] != (X28, O9) or route["day_before"] != (X26, PARENT[1])
            or route["day_without_x28_record"][0] != X27
            or route["two_days_before"] != route["two_days_before_without_records"] or route["valid_until"] != PARENT):
        failures.append({"route": route})
    if route["x28_stopped"] != (X27, O9) or route["x28_stopped_next_day"] != (X27, O9):
        failures.append({"x28_stop_route": route})
    if not x28_stop_reads or any(v != X27 for v in x28_stop_reads.values()):
        failures.append({"x28_stop_reads": x28_stop_reads})
    if route["x27_stopped_too"] != (PARENT[0], O9):
        failures.append({"x27_stop_route": route})
    if not x27_stop_reads or any(v != serving.TURF_CLOCK_PROFILE_MODEL for v in x27_stop_reads.values()):
        failures.append({"x27_stop_reads": x27_stop_reads})
    if has_obstacle and any(reads["obstacle"].get(r) != O9 for r in saved[serving.OBSTACLE_HALFYEAR_MODEL]):
        failures.append({"obstacle_reads": reads["obstacle"]})
    report = c.seal(
        {
            "schema": "stable-base2007-j8-replay-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "zero_weight": zero_weight,
            "break_at": break_at,
            "patch": {"patch_sha": c.file_sha(PATCH), "base": j3._shas(BASE_SHAS), "after": j3._shas(AFTER_SHAS)},
            "staged": {k: c.file_sha(staged / k / "manifest.json") for k in ("x26", "x27", "x28", "o9")},
            "runs": runs,
            "route": route,
            "write_order": order,
            "written_vs_saved": compared,
            "x27_vs_j6_replay": x27_same,
            "x28": x28,
            "reads_after_first_run": sorted(set(reads_after_first.values())),
            "reads": {k: sorted(set(v.values())) for k, v in reads.items()},
            "x28_stop_reads": sorted(set(x28_stop_reads.values())),
            "x27_stop_reads": sorted(set(x27_stop_reads.values())),
            "files_after_first_run": len(after_first),
            "second_run_left_every_file_as_it_was": after_first == after_second,
            "substitutions": [
                "J8 sources (J5 + J6 + J8 edits) executed in this process only",
                f"X26/X27/X28 window, O9 ANCHOR, the serving window and the turf extension window -> {REHEARSAL_WINDOW}",
                "artifact root -> a temporary copy (activations copied without v17-v24 and v8)",
                "shadow components not run",
                *(["second-stage weights -> 0"] if zero_weight else []),
                *([f"first call of the stage's {break_at} raises"] if break_at else []),
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"J8_REPLAY_NOT_ACCEPTED: {path}")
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
            m: (serving.artifact_root(ROOT) / "releases" / m / "manifest.json").exists() for m in (X26, X27, X28, O9)
        },
    }
    if out["tree"] == "j8":
        for name in ("flat_extended_2027h1", "flat_sk_2027h1", "flat_sk_stage_2027h1"):
            out[f"{name}_activation"] = (
                getattr(serving, f"{name}_activation_path")(ROOT).exists(),
                getattr(serving, f"{name}_stop_path")(ROOT).exists(),
            )
        today = now.astimezone(serving.JST).date()
        out["route"] = {d.isoformat(): j3._route(d, now)
                        for d in (today, today + dt.timedelta(days=1), dt.date.fromisoformat(WINDOW[1]))}
    return out


def _release_module():
    R = j6._release_module()  # noqa: N806
    original = R._patch_set
    if getattr(original, "j8_kind", None) != KIND:
        def patch_set(kind):
            return (PATCH, BASE_SHAS, AFTER_SHAS) if kind == KIND else original(kind)
        patch_set.j8_kind = KIND
        R._patch_set = patch_set
    return R


def apply(out, *, today=None):
    """J6 -> J8 and the re-pin, all or nothing under 206's locks (non-meeting day; X28's modules are pinned)."""
    c.require(tree() == "j6", "J8_NEEDS_J6_APPLIED")
    return _release_module()._patch_release(
        out, today=today, kind=KIND, allow_meeting_day=False, settings_extra=tuple(map(str, RUNTIME_PINS)),
    )


def rollback(out, *, today=None):
    """Back to J6, only while no X28 activation exists (after one, stop instead)."""
    c.require(tree() == "j8" and not getattr(serving, ACTIVE)(ROOT).exists(), "J8_ROLLBACK_AFTER_ACTIVATION")
    return _release_module().rollback(out, today=today)


def _installed_parent():
    return c.sealed(c.read(serving.flat_sk_2027h1_release_path(ROOT)), "release_sha")


def install(staged, *, now=None):
    c.require(tree() == "j8", "J8_INSTALL_PRECONDITION")
    target = getattr(serving, RELEASE)(ROOT).parent
    with j3._activation_locks():
        c.require(not target.exists(), "J8_RELEASE_ALREADY_INSTALLED")
        record, _ = x28_release.load(Path(staged).resolve(), parent=_installed_parent())
        shutil.copytree(Path(staged).resolve(), target)
        x28_release.load(target, parent=_installed_parent(), selected=record)
    return {"model": X28, "release_sha": record["release_sha"], "folder": str(target)}


def switch(effective, *, now=None):
    """From `effective` (after today): activate X28 on top of X27. X27's records are not touched."""
    c.require(tree() == "j8", "J8_SWITCH_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    day = dt.date.fromisoformat(effective)
    path = getattr(serving, ACTIVE)(ROOT)
    with j3._activation_locks():
        c.require(not path.exists(), "J8_SWITCH_RECORD_EXISTS")
        x27 = serving.flat_sk_2027h1_activation(ROOT, now=now)
        c.require(x27 is not None and x27["effective_date"] <= effective < x27["valid_until"]
                  and j3._route(day, now)[0] == X27, "J8_X27_NOT_ROUTED")
        record, _ = x28_release.load(getattr(serving, RELEASE)(ROOT).parent, parent=_installed_parent())
        value = j3.activation_record(X28, record, x27, PARENT_FIELD, now=now, effective=effective,
                                     valid_until=x27["valid_until"])
        before = j3._route(day - dt.timedelta(days=1), now)[0]
        j3._write_new(path, value)
        try:
            later = now + dt.timedelta(seconds=1)
            c.require(
                j3._route(day, later)[0] == X28
                and j3._route(day - dt.timedelta(days=1), later)[0] == before
                and j3._route(dt.date.fromisoformat(WINDOW[1]), later)[0] == PARENT[0],
                "J8_SWITCH_PROBE",
            )
        except BaseException:
            path.unlink()
            raise
    return {"x28_activation": value}


def stop(stop_from, *, now=None):
    """From stop_from on (today or later), route back to X27; earlier days keep X28."""
    c.require(tree() == "j8", "J8_STOP_PRECONDITION")
    now = now or dt.datetime.now(dt.UTC)
    active = getattr(serving, "flat_sk_stage_2027h1_activation")(ROOT, now=now)
    path = getattr(serving, STOP)(ROOT)
    with j3._activation_locks():
        c.require(active is not None and not path.exists(), "J8_STOP_PRECONDITION")
        value = j3.stop_record(active, now=now, stop_from=stop_from)
        j3._write_new(path, value)
        later = now + dt.timedelta(seconds=1)
        c.require(j3._route(dt.date.fromisoformat(stop_from), later)[0] == X27, "J8_STOP_PROBE")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    s = sub.add_parser("stage")
    s.add_argument("--j6", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--zero-weight", action="store_true")
    r.add_argument("--break", dest="break_at", choices=("score", "apply"))
    r.add_argument("--j6-replay", type=Path)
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
        result = stage(args.output, j6_staged=args.j6)
    elif args.action == "replay":
        result = replay(args.staged, args.day, args.output, zero_weight=args.zero_weight, break_at=args.break_at,
                        j6_replay=args.j6_replay)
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
