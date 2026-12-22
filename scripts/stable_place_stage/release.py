"""平地 v35(v34 + 着内専用の段)の、学習・配線のパッチ・一式・照合・入れ方・止め方(2026-12-22)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- fit:専用の段を 2 本(2 着以内・3 着以内)、v34 の段と同じ学習データで 1 回ずつ学ぶ(2 回目が同じになることも見る)。
- check:式と学習が、合格した採点(place_stage_registered)と同じ値を出すか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は本番の v34 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(形は stable_rollover2027.release と同じ)。
  december = 今の本番 + v35 / extension = 切り替わりを 12-14 に置き換えて延長の一式で / shifted = 日付を 2027 年にずらして。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_place_stage.release fit --output artifacts/stable-place-stage/fit-v1
    live/.venv/bin/python -m scripts.stable_place_stage.release replay december 2026-12-20 --staged ... --output ...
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
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_base2007 import x28_release
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027

from . import bundle, formula, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_PLACE_STAGE_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
PLACE, STAGE, V33 = bundle.MODEL, bundle.PARENT_MODEL, s.DIRT_EXACT_MODEL
EVIDENCE = ROOT / "artifacts/stable-base2007/place-stage/registered-2024-2026-v1"
HALVES = {"2026H2": chain.TRAINED_DAY, "2027H1": dt.date.fromisoformat(chain.FROM)}
STAGED_V34 = ROOT / "artifacts/stable-rollover2027/staging-v1"
REHEARSED_V34 = ROOT / "artifacts/stable-rollover2027/rehearsal-v1"


# ---------------------------------------------------------------- the two models
def fit(output):
    output = Path(output).resolve()
    c.require(not output.exists(), "PLACE_STAGE_OUTPUT_EXISTS")
    data, columns, proof, rows_sha = x28_release._material()
    store, trees = ArtifactStore(output), {}
    for head, label in zip(formula.HEADS[1:], formula.PLACE, strict=True):
        text = formula.fit(data, columns, head, label).model_to_string()
        c.require(formula.fit(data, columns, head, label).model_to_string() == text, "PLACE_STAGE_NOT_REPRODUCIBLE")
        store.write_bytes(bundle.MODELS[label], text.encode())
        trees[label] = text.count("\nTree=")
    store.write_bytes(bundle.EVIDENCE_FILE, (EVIDENCE / "report.json").read_bytes())
    value = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "trees": trees, "columns": list(columns),
        "params": formula.PARAMS, "rounds": formula.ROUNDS,
        "material": {"files": proof, "rows": len(data), "first": proof[0]["first"], "last": max(p["last"] for p in proof),
                     "rows_receipt_sha": rows_sha},
        "code": {p: c.file_sha(ROOT / p) for p in ("scripts/stable_place_stage/formula.py", "scripts/stable_base2007/second_stage.py")},
    }, "fit_sha")
    store.write_json("fit.json", value)
    return {"fit_sha": value["fit_sha"], "rows": len(data), "last": value["material"]["last"], "trees": trees}


def check(output, *, half="2026-07"):
    """The serving formula and training against the scores and values the registered result was measured with."""
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import second_stage as S
    from scripts.stable_base2007 import second_stage_registered as R

    table, _ = R.tape()
    flat = table.loc[table.track.ne("obstacle")].reset_index(drop=True)
    pair = pd.read_parquet(EVIDENCE / "flat.parquet")
    c.require((R._key(pair).to_numpy() == R._key(flat).to_numpy()).all(), "PLACE_STAGE_CHECK_ROWS")
    base = pd.DataFrame({h: flat["new_" + h].to_numpy(float) for h in formula.HEADS}).assign(race_id=flat.race_id.to_numpy())
    now, _ = S.apply(base, pair.score_win.to_numpy(), R.WEIGHTS)
    out, stats = formula.apply(base, now, {k: pair[f"score_{k}"] for k in ("win", *formula.PLACE)}, bundle.MIX)
    gap = float(np.abs(out.to_numpy() - pair[[f"cand_{h}" for h in formula.HEADS]].to_numpy(float)).max())
    flat_zero, _ = formula.apply(base, now, {k: pair[f"score_{k}"] for k in ("win", *formula.PLACE)},
                                 {k: {"a": R.WEIGHTS[formula.HEADS[1]], "b": 0.0} for k in formula.PLACE})
    data, columns, _, _ = x28_release._material()
    part = data.loc[data.half.le(half)].reset_index(drop=True)
    saved = pd.read_parquet(P.HOME / "scores/long" / f"{half}.parquet")
    test = part.half.eq(half).to_numpy()
    c.require((saved.horse_id.astype(str).to_numpy() == part.horse_id[test].astype(str).to_numpy()).all(), "PLACE_STAGE_CHECK_HALF")
    scores = {}
    for head, label in zip(formula.HEADS[1:], formula.PLACE, strict=True):
        model = formula.fit(part, columns, head, label, earlier=part.half.lt(half))
        raw = model.predict(S.matrix(part, columns).loc[test], raw_score=True)
        scores[label] = float(np.abs(raw - saved[label].to_numpy()).max())
    value = c.seal({"values_max_gap": gap, "kept": stats, "weights_of_v34_give_v34": bool((flat_zero.to_numpy() == now.to_numpy()).all()),
                    "half": half, "score_max_gap": scores, "code": {p: c.file_sha(ROOT / p) for p in bundle.CODE}}, "report_sha")
    c.require(gap < 1e-9 and value["weights_of_v34_give_v34"] and max(scores.values()) < 1e-9
              and stats["races_kept_as_parent"] == 49, f"PLACE_STAGE_CHECK {value}")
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
    for path, text in ((PATCH, chunks), (BASE, before), (AFTER, after)):
        path.write_text("".join(text))
    with wiring():
        c.require(s.PLACE_STAGE_MODEL == PLACE and s.OUTCOME_STAGE_MODEL == STAGE, "PLACE_STAGE_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "TEXT_STAGE_MODEL")):
        return "patched"  # by this patch, or by specs/232's on top of it
    c.require(now == j3._shas(BASE), "PLACE_STAGE_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, fitted, v34=STAGED_V34):
    output = Path(output).resolve()
    c.require(not output.exists(), "PLACE_STAGE_OUTPUT_EXISTS")
    for half in HALVES:
        parent = c.sealed(c.read(Path(v34) / half / STAGE / "manifest.json"), "release_sha")
        bundle.prepare(output / half / PLACE, fitted=fitted, parent=parent)
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v34 record it names must be the one that serves that day."""
    folder = s.place_stage_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / PLACE, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.place_stage_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == STAGE and parent["release_sha"] == record["parent_release_sha"], "PLACE_STAGE_V34")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "PLACE_STAGE_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `place`: back to v34. `stage`: back to v33. `extension`: all of 2027-H1, back to v16 / v7."""
    c.require(now.astimezone(s.JST).date() < day, "PLACE_STAGE_STOP_DATE")
    out, active, stop = [], s.place_stage_path(ROOT, day, "active"), s.place_stage_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "place":
        out += r2027._stop(what, day, now)
    c.require(out, "PLACE_STAGE_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, *, mutate=False, zero=False, fail=False):
    """One run in a disposable copy of the forecast folder. Returns what was written and checked."""
    staged, real = Path(staged).resolve(), s.artifact_root(ROOT)
    v34 = REHEARSED_V34 if mode == "extension" else STAGED_V34
    saved = j3._saved_day(real, day)
    collection, runs = r2027._source(day)
    stamps = {item["input_as_of"] for item in saved[r2027.OLD].values()}
    c.require(len(stamps) == 1, "PLACE_STAGE_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(stamps.pop())
    earlier = now - dt.timedelta(days=1)
    target = dt.date(2027, 1, 10) if mode == "shifted" else day
    first = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day
    later = now + dt.timedelta(days=(target - day).days, hours=2)
    half = "2026H2" if mode == "december" else "2027H1"
    rows_of, reason = forecast._forecast_rows, c.safe_reason

    def cards(*args, **kwargs):
        rows, count = rows_of(*args, **kwargs)
        return (rows.assign(**r2027.ODDS) if mutate else rows), count

    def loud(error):  # the generator keeps only a short code; the replay also shows where it came from
        if not fail:
            traceback.print_exception(error)
        return reason(error)

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(real, root, ignore=lambda path, names: [
            n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
        for path in {*(p for m in (STAGE, PLACE) for p in root.glob(f"releases/{m}/*/active.json")),
                     *root.glob("releases/*/2027-01-01/active.json")}:
            path.unlink()  # the copy starts from the records before v34
        if mode == "extension":  # its own v34 and extension bundles, not the live ones
            for path in root.glob("releases/*/2027-01-01"):
                shutil.rmtree(path)
        stack.enter_context(wiring())
        if mode == "extension":
            stack.enter_context(r2027.substituted())
        stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
        stack.enter_context(patch.object(forecast, "import_module", side_effect=RuntimeError("no shadow in the replay")))
        stack.enter_context(patch.object(forecast, "_forecast_rows", cards))
        stack.enter_context(patch.object(forecast.common, "safe_reason", loud))
        if mode == "december":
            for name in saved:  # everything below v24 is already written, as when a morning run is repeated
                if name != r2027.OLD and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(real / day.isoformat() / name, root / day.isoformat() / name)
            r2027._activate_july(day, earlier, root)
            r2027.install(v34, half, day)
        else:
            if mode == "extension":
                for name in j3.REPLAY_DROPPED:  # the 2026 generations end where the extension starts
                    if name != "obstacle-halfyear-active.json":
                        (root / name).unlink()
                path = s.obstacle_halfyear_activation_path(ROOT)
                path.write_text(json.dumps(c.seal({**c.read(path), "valid_until": r2027.BOUNDARY.isoformat()}, "active_sha")))
            r2027.install(v34, half, target)
            r2027._activate_extension(first, earlier)
        r2027._activate_stage(first, earlier)
        if zero:
            same = {k: {"a": 0.8, "b": 0.0} for k in bundle.PLACE}
            stack.enter_context(patch.object(bundle, "MIX", same))
            copy = Path(tmp).resolve() / "zero"
            shutil.copytree(staged / half / PLACE, copy / half / PLACE)
            manifest = copy / half / PLACE / "manifest.json"
            manifest.write_text(json.dumps(c.seal({**c.read(manifest), "mix": same}, "release_sha")))
            staged = copy
        _activate(staged, half, first, earlier)
        if mode == "shifted":
            stack.enter_context(r2027._moved(target))
        clocks = iter([now, *(earlier.astimezone(s.JST).replace(hour=9, minute=m) + dt.timedelta(days=1) for m in (0, 5))])
        last, breaks = next(clocks), []
        if fail:  # first v34's scoring, then (at 09:00, the scheduler's second call) v35's; the third run completes both
            breaks = [(bundle.stage_release, "scores", V33, STAGE), (bundle, "race_scores", STAGE, PLACE)]
        for module, name, there, absent in breaks:
            with patch.object(module, name, side_effect=ValueError("PLACE_STAGE_BROKEN_ON_PURPOSE")):
                result = forecast.publish(day, collection, clock=lambda at=last: at, runs=runs)
            wrote = j3._saved_day(root, target)
            c.require(not result.get("races_written") and not wrote.get(absent)
                      and len(wrote[there]) == len(saved[r2027.OLD]), f"PLACE_STAGE_BROKEN_PARENT_LOST {name} {result}")
            last = next(clocks)
        result = forecast.publish(day, collection, clock=lambda: last, runs=runs)
        written, files = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
        c.require(result["races_written"] == len(saved[r2027.OLD]), f"PLACE_STAGE_REPLAY {result}")
        forecast.publish(day, collection, clock=lambda: last, runs=runs)
        c.require(r2027._digest_tree(root / target.isoformat()) == files, "PLACE_STAGE_SECOND_RUN_CHANGED_FILES")
        parent, child = r2027._horses(written[STAGE]), r2027._horses(written[PLACE])
        reads = r2027._reads(target, written[PLACE], later)
        c.require(child.keys() == parent.keys() and len(child) == len(saved[r2027.OLD])
                  and all(v["model_version"] == PLACE and v["horses"] == child[k] for k, v in reads.items()), "PLACE_STAGE_READS")
        shift, other = dict.fromkeys(formula.HEADS, 0.0), set(formula.HEADS)
        for race in child:
            for a, b in zip(child[race], parent[race], strict=True):
                c.require({k: v for k, v in a.items() if k not in other} == {k: v for k, v in b.items() if k not in other}, "PLACE_STAGE_HORSE")
                for h in formula.HEADS:
                    shift[h] = max(shift[h], abs(a[h] - b[h]))
        c.require(shift[formula.HEADS[0]] == 0 and (child == parent) == zero, "PLACE_STAGE_VALUES")
        applied = [json.loads(p.read_text()) for p in (root / target.isoformat() / PLACE / "applied").glob("*.json")]
        c.require(len(applied) == len(child), "PLACE_STAGE_APPLIED")
        out = {
            "mode": mode, "day": day.isoformat(), "target": target.isoformat(), "mutate": mutate, "zero": zero, "fail": fail,
            "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
            "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())},
            "saved": {m: c.digest(r2027._horses(f)) for m, f in sorted(saved.items())},
            "max_change": shift, "kept_as_parent": sum(a["kept_as_parent"] for a in applied),
        }
        stop_day = target + dt.timedelta(days=1)
        _stop("place", stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == STAGE
                  and s.release_for(ROOT, target, now=later)["model_version"] == PLACE, "PLACE_STAGE_STOP")
        s.place_stage_path(ROOT, stop_day, "stop").unlink()
        _stop("stage" if mode == "december" else "extension", stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (V33 if mode == "december" else s.TURF_CLOCK_PROFILE_MODEL)
                  and s.release_for(ROOT, target, now=later)["model_version"] == PLACE, "PLACE_STAGE_STOP_ALL")
        return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = r2027.REQUIRED
KNOWN = ROOT / "artifacts/stable-rollover2027/postdeploy-v1"  # the same days by the production files with v34


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v34 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "PLACE_STAGE_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), "PLACE_STAGE_REPLAYS_MISSING")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == {p: c.file_sha(ROOT / p) for p in bundle.CODE}, "PLACE_STAGE_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{'shifted' if mode == 'shifted' else 'december'}-{day}.json"), "report_sha")["values"]
        shared = [m for m in report["values"] if m in known and m != PLACE]
        c.require({STAGE, V33, s.OBSTACLE_FIELD_MODEL} <= set(shared)
                  and all(report["values"][m] == known[m] for m in shared), f"PLACE_STAGE_V34_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(shared)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["values"]
        c.require(flag == "zero" or report["values"][PLACE] == plain[PLACE], f"PLACE_STAGE_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v34's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(staged.with_name(staged.name + "-rehearsal") if mode == "extension" else staged)


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "PLACE_STAGE_PREFLIGHT_IS_OLD")


def plan(staged):
    """Read only: what is on the disk now."""
    now = dt.datetime.now(dt.UTC)
    return {"tree": tree(), "pins": r206.check(allow_meeting_day=True)["stale_pins"], "staged": r2027._staged(staged),
            "serving_now": {d: s.release_for(ROOT, dt.date.fromisoformat(d), now=now)["model_version"]
                            for d in ("2026-12-26", "2027-01-05")}}


def apply(folder, staged, report, *, today=None):
    _checked(report, staged)
    with patch_set():
        return r206._patch_release(Path(folder) / "wiring", today=today, kind=KIND, allow_meeting_day=False, settings_extra=PINS)


def rollback(folder, *, today=None):
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{PLACE}/*/active.json")), "PLACE_STAGE_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v35 from `effective`, and from 2027-01-01 on the extension's v34. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "PLACE_STAGE_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "PLACE_STAGE_EFFECTIVE_DATE")
    with j3._activation_locks():
        _activate(staged, "2026H2", effective, now)
        _activate(staged, "2027H1", first, now)
    return {d.isoformat(): s.release_for(ROOT, d, now=now)["model_version"] for d in (effective, first)}


def stop(what, day):
    with j3._activation_locks():
        return _stop(what, day, dt.datetime.now(dt.UTC))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    for name in ("fit", "check"):
        sub.add_parser(name).add_argument("--output", type=Path, required=True)
    a = sub.add_parser("stage")
    a.add_argument("--fitted", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True, help="also writes <output>-rehearsal for the extension replay")
    a = sub.add_parser("replay")
    a.add_argument("mode", choices=("december", "extension", "shifted"))
    a.add_argument("day", type=dt.date.fromisoformat)
    a.add_argument("--staged", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    for flag in ("mutate", "zero", "fail"):
        a.add_argument(f"--{flag}", action="store_true")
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
    a = sub.add_parser("stop")
    a.add_argument("what", choices=("place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "fit":
        out = fit(args.output)
    elif args.action == "check":
        out = check(args.output)
    elif args.action == "stage":
        out = stage(args.output, fitted=args.fitted)
        with r2027.substituted():
            out |= {"rehearsal": stage(args.output.resolve().with_name(args.output.name + "-rehearsal"), fitted=args.fitted, v34=REHEARSED_V34)}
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
        out = stop(args.what, args.day)
    else:
        c.require(not args.output.exists(), "PLACE_STAGE_OUTPUT_EXISTS")
        source = args.staged.resolve()
        if args.mode == "extension":
            source = source.with_name(source.name + "-rehearsal")
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"),
                immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
