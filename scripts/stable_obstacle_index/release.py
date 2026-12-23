"""障害 v10(v9 の土台に当日の JRDB の指数を足したもの)の、照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23・specs/237)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- check:一式の土台の木が、測定に使った値と同じ予測を出すか。段の関数が、測定の v9 の段と同じ値を出すか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は本番の v9 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる。
  december=その日のまま・extension=年の境目を 12-14 に置き換えて延長の記録で・shifted=2027-01-10 に日付をずらす。
  平地は止めて障害だけを走らせる(パッチは平地の行に触らない)。`flat` は平地も含めた 1 日を v38 の再生で走らせ、値が変わらないことを見る。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_obstacle_index.release stage --output artifacts/stable-obstacle-index/staging-v1
    live/.venv/bin/python -m scripts.stable_obstacle_index.release replay december 2026-12-20 --staged ... --output ...
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import json
import shutil
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_carry_stage import release as carry
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027

from . import bundle, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_OBSTACLE_INDEX_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
INDEX, FIELD = bundle.MODEL, bundle.PARENT_MODEL
WORK = ROOT / "artifacts/stable-obstacle2007"
MODEL = WORK / "o11/o10-staging-202607-v1"
STAGE1, ON_V9 = WORK / "confirm/k-2011-2014-v1/report.json", WORK / "on-v9/run-v1/report.json"
EXTENSION = ROOT / "artifacts/stable-rollover2027/rehearsal-v1"  # the extension's bundles for the moved boundary
HALVES = {"2026H2": chain.TRAINED_DAY, "2027H1": dt.date(2027, 1, 1)}
DAYS = ("2026-12-06", "2026-12-12", "2026-12-13", "2026-12-19", "2026-12-20")
FAULTS = ("index", "converge", "parent")


# ---------------------------------------------------------------- the measured values against the bundle
def check(output, *, folder):
    """The staged tree on the measured rows, and this package's layer on the measured v8-level values of 2026-H2."""
    from scripts.hurdle_rolling import runtime
    from scripts.stable_obstacle2007 import develop as D
    from scripts.stable_obstacle2007 import on_v9 as V

    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    model, spec = bundle._open(folder, record)
    rows, _ = D._load()
    rows = D._with_groups(rows, ("K",))
    rows = rows.loc[rows.race_date.ge(bundle.TRAINED)].reset_index(drop=True)
    p = D.hurdle.training._probabilities(model, rows, spec)
    want = rows[D.KEYS].merge(pd.read_parquet(D.HOME / f"runs/k-v1/predictions/{bundle.TRAINED}.parquet"), on=D.KEYS, validate="one_to_one")
    c.require(len(want) == len(rows) and np.array_equal(p, want[list(D.HEADS)].to_numpy(float)), "OBSTACLE_INDEX_CHECK_TREE")

    values = pd.read_parquet(V.VALUES / "values.parquet")
    values = values.loc[values.race_date.ge(bundle.TRAINED)].reset_index(drop=True)
    from scripts.hurdle_rolling.train import study

    panel = pd.read_parquet(study.pool.OUT / "panel.parquet")
    size = panel.groupby("race_id").race_id.transform("size")
    panel = panel.assign(joken_code=panel.op.map({0: "A3", 1: "OP"}), field_size=size)
    card = values[["race_id", "horse_number"]].merge(panel, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    where = s.obstacle_field_path(ROOT, chain.TRAINED_DAY, "manifest")
    fit, ledger = runtime.load(where.parent, c.sealed(c.read(where), "release_sha"), chain.TRAINED_DAY)
    ledger, gaps = bundle.anchors.prepare(ledger), {}
    for arm in ("control", "k"):
        base, measured = (values[[f"{level}_{arm}_{h}" for h in V.HEADS]].to_numpy(float) for level in ("v8", "v9"))
        made, notes = bundle.layer(card.drop(columns=["op"]), base, fit, ledger)
        gaps[arm] = float(np.abs(made - measured).max())
        c.require(gaps[arm] < 1e-9 and not notes["field_not_converged"] and not notes["field_held"], f"OBSTACLE_INDEX_CHECK_LAYER {gaps}")
    value = c.seal({"runners": len(rows), "races": int(rows.race_id.nunique()), "tree_equal_to_measured": True, "layer_gap": gaps,
                    "code": bundle._code_sha()}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


# ---------------------------------------------------------------- the patch
def build_patch():
    chunks, before, after = [], [], []
    for name, edits in ((j3.SERVING_FILE, wiring_edits.SERVING), (j3.FORECAST_FILE, wiring_edits.FORECAST)):
        old = (ROOT / name).read_text()
        new = r2027.wiring_edits.apply_edits(old, edits)
        chunks.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}", n=3))
        before.append(f"{hashlib.sha256(old.encode()).hexdigest()}  {name}\n")
        after.append(f"{hashlib.sha256(new.encode()).hexdigest()}  {name}\n")
    for path, lines in ((PATCH, chunks), (BASE, before), (AFTER, after)):
        path.write_text("".join(lines))
    with wiring():
        c.require((s.OBSTACLE_INDEX_MODEL, s.OBSTACLE_FIELD_MODEL) == (INDEX, FIELD), "OBSTACLE_INDEX_NAMES")
    return {"patch_sha": c.file_sha(PATCH), "after": j3._shas(AFTER)}


@contextlib.contextmanager
def wiring():
    """The patched sources inside this process only (nothing to do once the patch is applied)."""
    if tree() == "patched":
        yield
        return
    with patch.object(j3, "BASE_SHAS", BASE), j3.live_patch(PATCH, AFTER):
        yield


def tree():
    now = {name: c.file_sha(TREE / name) for name in j3.MODULES}
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "RUN_POOL_MODEL")):  # v40's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "OBSTACLE_INDEX_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def _beside(folder):
    return Path(folder).with_name(Path(folder).name + "-rehearsal")


def stage(output, *, rehearsal=False):
    """Both halves on the live v9 records; `rehearsal`: only the extension's, on the bundles of the moved boundary."""
    output = Path(output).resolve()
    c.require(not output.exists(), "OBSTACLE_INDEX_OUTPUT_EXISTS")
    parents = {half: s.obstacle_field_path(ROOT, day, "manifest") for half, day in HALVES.items()}
    if rehearsal:
        parents = {"2027H1": EXTENSION / "2027H1" / FIELD / "manifest.json"}
    for half, path in parents.items():
        bundle.prepare(output / half / INDEX, model=MODEL, stage1=STAGE1, on_v9=ON_V9, parent=c.sealed(c.read(path), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v9 record it names must be the one that serves that day."""
    folder = s.obstacle_index_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / INDEX, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now, track_code=record["track_code"])
    bundle.load(folder, active, day)
    parent = s.obstacle_index_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == FIELD and parent["release_sha"] == record["parent_release_sha"], "OBSTACLE_INDEX_V9")
    active = r2027._record(folder / "active.json", active)
    c.require(s.obstacle_release_for(ROOT, day, now=now) == active, "OBSTACLE_INDEX_ROUTE")
    return active


def _stop(day, now):
    """Back to v9 from `day`. (The 2027 extension as a whole is stopped with the carry's own `stop extension`, after this.)"""
    c.require(now.astimezone(s.JST).date() < day, "OBSTACLE_INDEX_STOP_DATE")
    active, stop = s.obstacle_index_path(ROOT, day, "active"), s.obstacle_index_path(ROOT, day, "stop")
    c.require(active.exists() and not stop.exists(), "OBSTACLE_INDEX_NOTHING_TO_STOP")
    value = c.sealed(c.read(active), "active_sha")
    c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()}, "stop_sha"), immutable=True)
    return value["model_version"]


# ---------------------------------------------------------------- replay
def _fault(kind):
    """`index`: the K columns cannot be made. `converge`: v9's joint step fails under v10. `parent`: it fails under v9."""
    if kind == "index":
        return patch.object(bundle, "indices", side_effect=ValueError("INDEX_BROKEN_ON_PURPOSE"))
    module = bundle.layer_model if kind == "converge" else bundle.runtime.model
    original, state = module.predict, {"in_layer": False}
    layer = bundle.layer

    def inside(*args):
        state["in_layer"] = True
        try:
            return layer(*args)
        finally:
            state["in_layer"] = False

    def broken(*args):
        if state["in_layer"] == (kind == "converge"):
            raise ValueError(bundle.NOT_CONVERGED[0])
        return original(*args)

    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(bundle, "layer", inside))
    stack.enter_context(patch.object(module, "predict", broken))
    return stack


def replay(mode, day, staged, *, mutate=False, zero=False, fault=None):
    """One morning's obstacle races in a disposable copy of the forecast folder. Returns what was written and checked."""
    staged, real = Path(staged).resolve(), s.artifact_root(ROOT)
    saved = {m: f for m, f in j3._saved_day(real, day).items() if m in s.OBSTACLE_MODELS and f}
    collection, runs = r2027._source(day)
    stamps = {f["input_as_of"] for f in saved[s.OBSTACLE_HALFYEAR_MODEL].values()}
    c.require(len(stamps) == 1, "OBSTACLE_INDEX_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(stamps.pop())
    earlier, target = now - dt.timedelta(hours=12), dt.date(2027, 1, 10) if mode == "shifted" else day
    step = dt.timedelta(days=(target - day).days)
    later, first = now + step + dt.timedelta(hours=1), HALVES["2027H1"] if mode == "shifted" else day
    make, reason = forecast._forecast_rows, c.safe_reason

    def cards(*args, **kwargs):
        rows, count = make(*args, **kwargs)
        return (rows.assign(**r2027.ODDS) if mutate else rows), count

    def loud(error):
        if not fault:
            traceback.print_exception(error)
        return reason(error)

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(real, root, ignore=lambda path, names: [
            n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
        for path in {*root.glob(f"releases/{INDEX}/*/*.json"), *root.glob("releases/*/2027-01-01/active.json")}:
            path.unlink()  # after the release: the copy starts from the records before it
        stack.enter_context(wiring())
        if mode == "extension":
            stack.enter_context(r2027.substituted())
        stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
        stack.enter_context(patch.object(forecast, "import_module", side_effect=RuntimeError("no shadow in the replay")))
        stack.enter_context(patch.object(forecast, "_forecast_rows", cards))
        stack.enter_context(patch.object(forecast.common, "safe_reason", loud))
        stack.enter_context(patch.object(forecast, "_publish_flat", lambda *a, **k: {"status": "LEFT_OUT", "races_written": 0}))
        half = "2026H2" if mode == "december" else "2027H1"
        if mode == "december":
            r2027._activate_july(day, earlier, root)
        else:
            if mode == "extension":
                for name in j3.REPLAY_DROPPED:  # the 2026 generations end where the extension starts
                    if name != "obstacle-halfyear-active.json":
                        (root / name).unlink()
                path = s.obstacle_halfyear_activation_path(ROOT)
                path.write_text(json.dumps(c.seal({**c.read(path), "valid_until": r2027.BOUNDARY.isoformat()}, "active_sha")))
                r2027.install(EXTENSION, "2027H1", target)
            r2027._activate_extension(first, earlier)
        if zero:  # v9's own foundation: then v10 must be v9, bit for bit
            v8_folder, use = s.obstacle_halfyear_release_path(ROOT).parent, Path(tmp).resolve() / "zero"
            shutil.copytree(staged / half / INDEX, use / half / INDEX)
            for name in (bundle.MODEL_FILE, bundle.SPEC_FILE):
                shutil.copyfile(v8_folder / name, use / half / INDEX / name)
            manifest = use / half / INDEX / "manifest.json"
            files = {n: c.file_sha(use / half / INDEX / n) for n in bundle.FILES}
            stack.enter_context(patch.object(bundle, "K_COLUMNS", []))
            stack.enter_context(patch.object(bundle, "MODEL_SHA", files[bundle.MODEL_FILE]))
            stack.enter_context(patch.object(bundle, "_open", _open_without_index))
            manifest.write_text(json.dumps(c.seal({**c.read(manifest), "files": files, "k_columns": []}, "release_sha")))
            staged = use
        _activate(staged, half, first, earlier)
        if mode == "shifted":
            stack.enter_context(r2027._moved(target))
        clock, broken = now, None
        if fault:
            with _fault(fault):
                broken = forecast.publish(day, collection, clock=lambda: now, runs=runs)["obstacle_forecast"]
            wrote = j3._saved_day(root, target)
            parents, own = len(wrote.get(FIELD, {})), len(wrote.get(INDEX, {}))
            races = len(saved[s.OBSTACLE_HALFYEAR_MODEL])
            c.require((parents, own) == {"index": (races, 0), "converge": (races, races), "parent": (0, races)}[fault],
                      f"OBSTACLE_INDEX_FAULT {fault} {parents} {own} {broken}")
            clock = now + dt.timedelta(minutes=5)
        result = forecast.publish(day, collection, clock=lambda: clock, runs=runs)["obstacle_forecast"]
        written, files = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
        forecast.publish(day, collection, clock=lambda: clock, runs=runs)
        c.require(r2027._digest_tree(root / target.isoformat()) == files, "OBSTACLE_INDEX_SECOND_RUN_CHANGED_FILES")
        return {"mode": mode, "day": day.isoformat(), "target": target.isoformat(), "mutate": mutate, "zero": zero, "fault": fault,
                "broken_run": broken, "result": result, "saved": {m: c.digest(r2027._horses(f)) for m, f in sorted(saved.items())},
                **_judge(root, target, written, saved, later, zero)}


def _open_without_index(folder, record):
    c.require(all(c.file_sha(Path(folder) / n) == sha for n, sha in record["files"].items()), "OBSTACLE_INDEX_ZERO")
    return bundle.lgb.Booster(model_file=str(Path(folder) / bundle.MODEL_FILE)), c.read(Path(folder) / bundle.SPEC_FILE)


def _judge(root, target, written, saved, later, zero):
    from horseracing_api.routers.stable_forecast import load_verified_forecast

    parent, child = r2027._horses(written[FIELD]), r2027._horses(written[INDEX])
    c.require(child.keys() == parent.keys() and len(child) == len(saved[s.OBSTACLE_HALFYEAR_MODEL]), "OBSTACLE_INDEX_RACES")
    heads, move, first = s.PROBABILITIES, 0.0, 0
    for race in child:
        c.require([h["horse_id"] for h in child[race]] == [h["horse_id"] for h in parent[race]], "OBSTACLE_INDEX_HORSES")
        a, b = (np.array([[h[k] for k in heads] for h in v[race]]) for v in (child, parent))
        c.require(np.isfinite(a).all() and (np.diff(a, axis=1) >= -1e-12).all() and np.allclose(a.sum(0)[:3], b.sum(0)[:3], atol=1e-9), "OBSTACLE_INDEX_VALUES")
        move, first = max(move, float(np.abs(a - b).max())), first + int(a[:, 0].argmax() != b[:, 0].argmax())
        value = written[INDEX][race]
        shown, why = load_verified_forecast(SimpleNamespace(race_date=target, post_time=dt.datetime.fromisoformat(value["post_at"])), race, now=later, obstacle=True)
        c.require(why is None and shown["model_version"] == INDEX and shown["horses"] == child[race], f"OBSTACLE_INDEX_API {why}")
    c.require((child == parent) == zero, "OBSTACLE_INDEX_CHANGE")
    proof = [c.sealed(c.read(p), "input_sha")["predictor"] for p in (root / target.isoformat() / INDEX / "inputs").glob("*.json")]
    out = {"races": len(child), "runners": sum(map(len, child.values())), "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items()) if m in s.OBSTACLE_MODELS},
           "max_change": move, "favourite_changed": first, "runners_with_index": [p.get("runners_with_index") for p in proof],
           "field_two": [p["field_two"] for p in proof], "not_converged": [p["field_not_converged"] for p in proof], "history_last": [p["field_history_last"] for p in proof]}
    stop_day = target + dt.timedelta(days=1)
    _stop(stop_day, later)
    c.require(s.obstacle_release_for(ROOT, stop_day, now=later)["model_version"] == FIELD
              and s.obstacle_release_for(ROOT, target, now=later)["model_version"] == INDEX, "OBSTACLE_INDEX_STOP")
    return out


def flat(day, output):
    """v38's own replay of a whole day under this patch: every version must be what production's files write."""
    with wiring():
        out = carry.replay("december", day, carry_staged())
    known = c.sealed(c.read(FLAT_KNOWN / f"december-{day}.json"), "report_sha")
    c.require(out["values"] == known["values"] and out["race_values"] == known["race_values"], "OBSTACLE_INDEX_FLAT_CHANGED")
    return {"mode": "flat", "day": day.isoformat(), "values": out["values"], "versions": len(out["values"])}


FLAT_KNOWN = ROOT / "artifacts/stable-carry-stage/replay-v1"


def carry_staged():
    return ROOT / "artifacts/stable-carry-stage/staging-v1"


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = {*(("december", d, "") for d in DAYS), ("december", "2026-12-20", "zero"), ("december", "2026-12-20", "mutate"),
            *(("december", "2026-12-20", f) for f in FAULTS), ("extension", "2026-12-19", ""), ("extension", "2026-12-20", ""),
            ("extension", "2026-12-20", "zero"), ("shifted", "2026-12-20", ""), ("flat", "2026-12-20", "")}
V9_CHECK = ROOT / "artifacts/jrdb-morning-dataset/hurdle-field-release-20261221/fit/preflight.json"


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    return r2027._staged(_beside(Path(staged).resolve()) if mode == "extension" else Path(staged).resolve())


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v9 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER) and report["staged"] == report_staged(staged, report["mode"]),
                  "OBSTACLE_INDEX_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], report.get("fault") or next((f for f in ("mutate", "zero") if report.get(f)), "")] = report
    c.require(REQUIRED <= set(seen), f"OBSTACLE_INDEX_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "OBSTACLE_INDEX_CHECK_IS_OLD")
    v9, same = c.sealed(c.read(V9_CHECK), "report_sha")["results"], {}
    for (mode, day, flag), report in sorted(seen.items()):
        if mode == "flat":
            continue
        values, plain = report["values"], seen["december", day, ""]["values"]
        if mode != "shifted":
            c.require(all(values[m] == sha for m, sha in report["saved"].items()) and values[FIELD] == plain[FIELD]
                      and (day not in v9 or values[FIELD] == v9[day]["output_sha"]), f"OBSTACLE_INDEX_LOWER {mode} {day} {flag}")
            same[f"{mode} {day} {flag}".strip()] = len(report["saved"]) + 1
            c.require(flag in ("zero", "converge") or values[INDEX] == plain[INDEX], f"OBSTACLE_INDEX_OWN {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "versions_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "OBSTACLE_INDEX_PREFLIGHT_IS_OLD")


def plan(staged):
    """Read only: what is on the disk now."""
    now = dt.datetime.now(dt.UTC)
    return {"tree": tree(), "pins": r206.check(allow_meeting_day=True)["stale_pins"], "staged": r2027._staged(staged),
            "serving_now": {d: s.obstacle_release_for(ROOT, dt.date.fromisoformat(d), now=now)["model_version"] for d in ("2026-12-26", "2027-01-05")}}


def apply(folder, staged, report, *, today=None):
    _checked(report, staged)
    with patch_set():
        return r206._patch_release(Path(folder) / "wiring", today=today, kind=KIND, allow_meeting_day=False, settings_extra=PINS)


def rollback(folder, *, today=None):
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{INDEX}/*/active.json")), "OBSTACLE_INDEX_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v10 from `effective`, and from 2027-01-01 on the extension's v9. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "OBSTACLE_INDEX_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "OBSTACLE_INDEX_EFFECTIVE_DATE")
    with j3._activation_locks():
        _activate(staged, "2026H2", effective, now)
        _activate(staged, "2027H1", first, now)
    return {d.isoformat(): s.obstacle_release_for(ROOT, d, now=now)["model_version"] for d in (effective, first)}


def stop(day):
    with j3._activation_locks():
        return _stop(day, dt.datetime.now(dt.UTC))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    sub.add_parser("stage").add_argument("--output", type=Path, required=True)
    a = sub.add_parser("check")
    a.add_argument("--staged", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("replay")
    a.add_argument("mode", choices=("december", "extension", "shifted", "flat"))
    a.add_argument("day", type=dt.date.fromisoformat)
    a.add_argument("--staged", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--mutate", action="store_true")
    a.add_argument("--zero", action="store_true")
    a.add_argument("--fault", choices=FAULTS)
    a = sub.add_parser("preflight")
    for name in ("replays", "staged", "check", "output"):
        a.add_argument(f"--{name}", type=Path, required=True)
    sub.add_parser("plan").add_argument("--staged", type=Path, required=True)
    for name in ("apply", "activate"):
        a = sub.add_parser(name)
        a.add_argument("--staged", type=Path, required=True)
        a.add_argument("--report", type=Path, required=True)
        if name == "apply":
            a.add_argument("--output", type=Path, required=True)
        else:
            a.add_argument("--effective", type=dt.date.fromisoformat, required=True)
    sub.add_parser("rollback").add_argument("--output", type=Path, required=True)
    sub.add_parser("stop").add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "stage":
        out = stage(args.output)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), rehearsal=True)}
    elif args.action == "check":
        out = check(args.output, folder=args.staged / "2026H2" / INDEX)
    elif args.action == "preflight":
        out = preflight(args.replays, args.staged, args.check, args.output)
    elif args.action == "plan":
        out = plan(args.staged)
    elif args.action == "apply":
        out = apply(args.output, args.staged, args.report)
    elif args.action == "activate":
        out = activate(args.staged, args.report, args.effective)
    elif args.action == "rollback":
        out = rollback(args.output)
    elif args.action == "stop":
        out = stop(args.day)
    else:
        c.require(not args.output.exists(), "OBSTACLE_INDEX_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = flat(args.day, args.output) if args.mode == "flat" else replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fault=args.fault)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
