"""v34(v33 + 補正の段)と 2027 年前半の延長の、配線のパッチ・一式・照合・入れ方・止め方(2026-12-22)。

本番に書くのは apply / rollback / install / activate / stop だけで、利用者の承認のあとに使う。

- patch:今の本番の 2 ファイルに `wiring_edits` を当てて `wiring.patch` と前後の sha 一覧を作る(開発用)。
- stage:配布物の一式を作る。`2026H2/`(v34・親は今の v33)と `2027H1/`(X26・v29〜v33・v9 の延長と v34)。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる。
  - december:今の本番 + v34。v33 以下が今の本番の照合の値と一致すること、v34 がその上の段の値であること。
  - extension:切り替わりの日を 2026-12-14 に置き換え、延長の一式で走らせる。今の本番とビット一致すること。
  - shifted:日付だけを 2027 年にずらし、置き換えなしの本物の一式で走らせる。日付で拒む所が残っていないこと。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_rollover2027.release stage --output artifacts/stable-rollover2027/staging-v1
    live/.venv/bin/python -m scripts.stable_rollover2027.release replay december 2026-12-20 --staged ... --output ...
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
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

import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_eval import stable_slots

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import v24_extension

from . import chain_extension as chain
from . import stage_release, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_ROLLOVER2027_V1"
PINS = tuple(str(ROOT / p) for p in dict.fromkeys((
    "scripts/stable_rollover2027/__init__.py", *chain.CODE, *stage_release.CODE,
    "scripts/stable_rollover221/__init__.py", "scripts/stable_rollover221/v24_extension.py",
    "scripts/stable_rollover221/turf_extension.py", "scripts/stable_base2007/__init__.py",
)))
X28 = ROOT / "artifacts/stable-base2007/x28/x28-staging-v2"
X27 = ROOT / "artifacts/stable-base2007/x27/x27-staging-v4"
X26 = ROOT / "artifacts/stable-rollover221/x26-staging-v1"
H2, H1 = (chain.TRAINED, chain.TRAINED_UNTIL), (chain.FROM, chain.UNTIL)
STAGE = stage_release.MODEL
ODDS = dict(win_odds=111.1, place_odds=77.0, jra_win_odds=222.0, jra_place_odds=80.0, jra_place_odds_low=50.0,
            jra_place_odds_high=66.0, place_odds_min=20.0, place_odds_max=33.0, odds10_win=25.0)
CHAIN = (s.TURF_ROLLING_MODEL, s.DIRT_ROLLING_MODEL, s.TURF_PODIUM_MODEL, s.DIRT_PODIUM_MODEL, s.DIRT_EXACT_MODEL)
OLD = s.FLAT_EXPOSURE_SPECIALIST_MODEL


# ---------------------------------------------------------------- the patch
def build_patch():
    chunks, before, after = [], [], []
    for name, edits in ((j3.SERVING_FILE, wiring_edits.SERVING), (j3.FORECAST_FILE, wiring_edits.FORECAST)):
        old = (ROOT / name).read_text()
        new = wiring_edits.apply_edits(old, edits)
        chunks.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}", n=3))
        before.append(f"{hashlib.sha256(old.encode()).hexdigest()}  {name}\n")
        after.append(f"{hashlib.sha256(new.encode()).hexdigest()}  {name}\n")
    for path, text in ((PATCH, chunks), (BASE, before), (AFTER, after)):
        path.write_text("".join(text))
    with wiring():
        c.require(s.OUTCOME_STAGE_MODEL == STAGE and s.FLAT_EXTENDED_MODEL == chain.X26 == v24_extension.MODEL,
                  "ROLLOVER2027_NAMES")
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
    state = {json.dumps(j3._shas(BASE), sort_keys=True): "base", json.dumps(j3._shas(AFTER), sort_keys=True): "patched"}
    found = state.get(json.dumps(now, sort_keys=True))
    if found is None and all(hasattr(s, n) for n in ("OUTCOME_STAGE_MODEL", "PLACE_STAGE_MODEL")):
        return "patched"  # specs/231 is wired on top of this patch
    c.require(found is not None, "ROLLOVER2027_TREE_UNKNOWN")
    return found


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, x26=X26):
    output = Path(output).resolve()
    c.require(not output.exists(), "ROLLOVER2027_OUTPUT_EXISTS")
    july = c.sealed(c.read(s.dirt_exact_path(ROOT, chain.TRAINED_DAY, "manifest")), "release_sha")
    stage_release.prepare(output / "2026H2" / STAGE, x28=X28, x27=X27, parent=july, anchor=H2[0], valid_until=H2[1])
    chain.prepare(output / "2027H1", x26=x26)
    extended = c.sealed(c.read(output / "2027H1" / s.DIRT_EXACT_MODEL / "manifest.json"), "release_sha")
    stage_release.prepare(output / "2027H1" / STAGE, x28=X28, x27=X27, parent=extended,
                          anchor=extended["anchor"], valid_until=extended["valid_until"])
    return {str(p.parent.relative_to(output)): c.read(p)["release_sha"] for p in sorted(output.glob("*/*/manifest.json"))}


def _paths():
    return {**{m: p for m, p, _ in chain.layers()}, STAGE: s.outcome_stage_path}


def _copy(source, target):
    c.require(not any(p.is_symlink() for p in (target, *target.parents)), "ROLLOVER2027_SYMLINK")
    for path in sorted(p for p in Path(source).rglob("*") if p.is_file()):
        to = target / path.relative_to(source)
        to.parent.mkdir(parents=True, exist_ok=True)
        if not to.exists():
            with to.open("xb") as writer, path.open("rb") as reader:
                shutil.copyfileobj(reader, writer)
        c.require(c.file_sha(to) == c.file_sha(path), "ROLLOVER2027_INSTALL_CONFLICT")


def install(staged, half, day):
    """Put one half's bundles where the readers look (inactive until `activate`). `day`: any day of that half."""
    staged, paths = Path(staged).resolve() / half, _paths()
    for source in sorted(p for p in staged.iterdir() if p.is_dir()):
        if source.name == chain.X26:
            _copy(source, s.flat_extended_path(ROOT, day, "manifest").parent / "bundle")
        else:
            _copy(source, paths[source.name](ROOT, day, "manifest").parent)


def _record(path, value):
    """Create-once; a repeated activation keeps the record that is there if it names the same release."""
    if path.exists():
        there = c.sealed(c.read(path), "active_sha")
        c.require({k: v for k, v in there.items() if k not in ("activated_at", "active_sha")}
                  == {k: v for k, v in value.items() if k not in ("activated_at", "active_sha")}, "ROLLOVER2027_ACTIVE_CONFLICT")
        return there
    c.write(path, value, immutable=True)
    return value


def _activate_stage(day, now):
    folder = s.outcome_stage_path(ROOT, day, "manifest").parent
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    stage_release.load(folder, active, day)
    parent = s.outcome_stage_parent_for(ROOT, day, now=now)
    c.require(parent and parent["release_sha"] == record["parent_release_sha"], "ROLLOVER2027_STAGE_PARENT")
    active = _record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "ROLLOVER2027_STAGE_ROUTE")
    return active


def _activate_extension(day, now):
    """Bottom to top, each step checked by the reader before the next is written."""
    folder = s.flat_extended_path(ROOT, day, "manifest").parent
    x26 = c.sealed(c.read(folder / "bundle/manifest.json"), "release_sha")
    v24_extension.load(ROOT, x26, s.turf_clock_profile_activation(ROOT, now=now), folder=folder / "bundle")
    window = {"anchor": chain.FROM, "valid_until": chain.UNTIL}
    _record(folder / "active.json", chain.marker(x26, day, now, **window))
    v8 = c.sealed(c.read(s.obstacle_halfyear_release_path(ROOT)), "release_sha")
    _record(s.obstacle_extended_path(ROOT, day, "active"), chain.marker(
        {**v8, "parent_model": s.OBSTACLE_COLLATERAL_MODEL}, day, now, **window, track_code=s.OBSTACLE_TRACK_CODE,
        obstacle_collateral_release_sha=v8["parent_release_sha"]))
    for model, path, _ in chain.layers():
        record = c.sealed(c.read(path(ROOT, day, "manifest")), "release_sha")
        _, july, july_active = chain.trained(ROOT, path)
        extra = {"pending_sha": july_active["pending_sha"]} if model == s.DIRT_ROLLING_MODEL else {}
        extra |= {"track_code": record["track_code"]} if model == s.OBSTACLE_FIELD_MODEL else {}
        active = chain.marker(record, day, now, **extra)
        chain._verified(path(ROOT, day, "manifest").parent, active, model, july)
        _record(path(ROOT, day, "active"), active)
    flat, obstacle = s.outcome_stage_parent_for(ROOT, day, now=now), s.obstacle_release_for(ROOT, day, now=now)
    c.require(flat["model_version"] == s.DIRT_EXACT_MODEL and obstacle["model_version"] == s.OBSTACLE_FIELD_MODEL,
              "ROLLOVER2027_EXTENSION_ROUTE")
    return flat, obstacle


def _stop(what, day, now):
    """Top to bottom. `stage`: back to v33. `extension`: everything of 2027-H1, back to v16 / v7."""
    c.require(now.astimezone(s.JST).date() < day, "ROLLOVER2027_STOP_DATE")
    paths = [s.outcome_stage_path]
    if what == "extension":
        c.require(chain.FROM <= day.isoformat() < chain.UNTIL, "ROLLOVER2027_STOP_WINDOW")
        paths += [p for _, p, _ in reversed(chain.layers())] + [s.obstacle_extended_path, s.flat_extended_path]
    out = []
    for path in paths:
        active = path(ROOT, day, "active")
        if not active.exists() or path(ROOT, day, "stop").exists():
            continue
        value = c.sealed(c.read(active), "active_sha")
        c.write(path(ROOT, day, "stop"), c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(),
                                               "stop_from": day.isoformat()}, "stop_sha"), immutable=True)
        out.append(value["model_version"])
    c.require(out, "ROLLOVER2027_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
BOUNDARY = dt.date(2026, 12, 14)  # the extension replay's stand-in for 2027-01-01
SHIFT_DAYS = 21


@contextlib.contextmanager
def substituted():
    """The extension replay: the half-year turns on BOUNDARY instead of 2027-01-01; nothing else is relaxed."""
    original, end = s.turf_rolling_window, dt.date(2027, 1, 1)

    def window(day):
        return (BOUNDARY, end) if BOUNDARY <= day < end else original(day)

    with (j3.rehearsal.rehearsal_anchor(), patch.object(s, "turf_rolling_window", window),
          patch.object(chain, "FROM", BOUNDARY.isoformat()), patch.object(chain, "UNTIL", end.isoformat()),
          patch.object(chain, "TRAINED_DAY", BOUNDARY - dt.timedelta(days=1)),
          patch.object(v24_extension, "VALID_FROM", chain.TRAINED), patch.object(v24_extension, "VALID_UNTIL", end.isoformat())):
        yield


def _source(day):
    settings = c.sealed(c.read(j3.rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
              "ROLLOVER2027_COLLECTION")
    return collection.parent, Path(settings["artifact_root"])


def _horses(files):
    return {race: value["horses"] for race, value in sorted(files.items())}


def _reads(day, saved, now):
    """What the slots and the API read for each saved race."""
    from horseracing_api.routers.stable_forecast import load_verified_forecast

    out = {}
    for race, value in saved.items():
        read = stable_slots.read_probability(ROOT, day, race, now=now)
        shown, reason = load_verified_forecast(
            SimpleNamespace(race_date=day, post_time=dt.datetime.fromisoformat(value["post_at"])), race, now=now, obstacle=False)
        c.require(reason is None and shown == read, "ROLLOVER2027_API_DIFFERS")
        out[race] = read
    return out


def _digest_tree(folder):
    return {str(p.relative_to(folder)): c.file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def _redated(member, target):
    """One day's file with the race keys' year and the card's own date moved to `target` (memory only)."""
    lines = member.raw.split(b"\r\n")
    if member.kind != "UKC":  # a UKC line is a horse, not a race
        old = f"{member.day:%y}".encode()
        for i, line in enumerate(lines):
            if len(line) < 16:
                continue
            c.require(line[2:4] == old, "ROLLOVER2027_SHIFT_KEY")
            line = line[:2] + f"{target:%y}".encode() + line[4:]
            if member.kind == "BAC":
                c.require(line[8:16] == f"{member.day:%Y%m%d}".encode(), "ROLLOVER2027_SHIFT_DATE")
                line = line[:8] + f"{target:%Y%m%d}".encode() + line[16:]
            lines[i] = line
    raw = b"\r\n".join(lines)
    return dataclasses.replace(member, day=target, raw=raw, raw_sha256=hashlib.sha256(raw).hexdigest())


@contextlib.contextmanager
def _moved(target):
    """The shifted replay: the generator's top-level calls get every date moved to `target` (and the race ids' year)."""
    flat, obstacle = forecast._publish_flat, forecast._publish_obstacle

    def move(original, name):
        def call(day, rows, posts, declared, members, cutoff, now, clock, **kwargs):
            if day == target:
                return original(day, rows, posts, declared, members, cutoff, now, clock, **kwargs)
            step = dt.timedelta(days=(target - day).days)

            def rid(value):
                return str(target.year) + value[4:]

            # A horse is a year older on 1 January.
            rows = rows.assign(age=rows.age + target.year - day.year,
                               race_date=pd.Series(target.isoformat(), rows.index, dtype=rows.race_date.dtype),
                               race_id=rows.race_id.map(rid).astype(rows.race_id.dtype))
            members = {k: _redated(m, target) for k, m in members.items()}
            with chain.extended(ROOT, target):
                return forecast.__dict__[name](
                    target, rows, {rid(k): v + step for k, v in posts.items()}, {rid(k): v for k, v in declared.items()},
                    members, cutoff + step, now + step, lambda: clock() + step, **kwargs)
        return call

    with (patch.object(forecast, "_publish_flat", move(flat, "_publish_flat")),
          patch.object(forecast, "_publish_obstacle", move(obstacle, "_publish_obstacle"))):
        yield


def _activate_july(day, now, real):
    """v29-v33 and v9 were activated on 12-22/23; in the copy their own records start on the replayed day."""
    for model, path, _ in chain.layers():
        folder = path(ROOT, chain.TRAINED_DAY, "active")
        active = c.sealed(c.read(real / folder.relative_to(s.artifact_root(ROOT))), "active_sha")
        extra = {k: active[k] for k in ("pending_sha", "track_code") if k in active}
        folder.write_text(json.dumps(chain.marker({**active, "model": model}, day, now, **extra)))


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False):
    """One run in a disposable copy of the forecast folder. Returns what was written and checked."""
    staged, real = Path(staged).resolve(), s.artifact_root(ROOT)
    saved = j3._saved_day(real, day)
    collection, runs = _source(day)
    stamps = {item["input_as_of"] for item in saved[OLD].values()}
    c.require(len(stamps) == 1, "ROLLOVER2027_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(stamps.pop())
    earlier = now - dt.timedelta(days=1)
    target = dt.date(2027, 1, 10) if mode == "shifted" else day
    later = now + dt.timedelta(days=(target - day).days, hours=1)
    original = forecast._forecast_rows

    def cards(*args, **kwargs):
        rows, count = original(*args, **kwargs)
        return (rows.assign(**ODDS) if mutate else rows), count

    reason = c.safe_reason

    def loud(error):  # the generator keeps only a short code; the replay also shows where it came from
        if not fail:
            traceback.print_exception(error)
        return reason(error)

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(real, root, ignore=lambda path, names: [
            n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
        for path in {*root.glob(f"releases/{STAGE}/*/active.json"), *root.glob("releases/*/2027-01-01/active.json")}:
            path.unlink()  # after the release: the copy starts from the records before it
        stack.enter_context(wiring())
        if mode == "extension":
            stack.enter_context(substituted())
        stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
        stack.enter_context(patch.object(forecast, "import_module", side_effect=RuntimeError("no shadow in the replay")))
        stack.enter_context(patch.object(forecast, "_forecast_rows", cards))
        stack.enter_context(patch.object(forecast.common, "safe_reason", loud))
        if mode == "december":
            for name in saved:  # everything below v24 is already written, as when a morning run is repeated
                if name != OLD and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(real / day.isoformat() / name, root / day.isoformat() / name)
            _activate_july(day, earlier, root)
            install(staged, "2026H2", day)
        else:
            if mode == "extension":
                for name in j3.REPLAY_DROPPED:  # the 2026 generations end where the extension starts
                    if name != "obstacle-halfyear-active.json":
                        (root / name).unlink()
                path = s.obstacle_halfyear_activation_path(ROOT)
                record = c.read(path)
                path.write_text(json.dumps(c.seal({**record, "valid_until": BOUNDARY.isoformat()}, "active_sha")))
            install(staged, "2027H1", target)
            first = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day
            _activate_extension(first, earlier)
        if zero:
            stack.enter_context(patch.object(stage_release, "WEIGHTS", dict.fromkeys(stage_release.HEADS, 0.0)))
            manifest = s.outcome_stage_path(ROOT, target, "manifest")
            manifest.write_text(json.dumps(c.seal({**c.read(manifest), "weights": stage_release.WEIGHTS}, "release_sha")))
        _activate_stage(first if mode == "shifted" else day, earlier)
        if mode == "shifted":
            stack.enter_context(_moved(target))
        broken = contextlib.nullcontext()
        if fail:
            broken = patch.object(stage_release.x28_release, "displayed", side_effect=ValueError("STAGE_BROKEN_ON_PURPOSE"))
        with broken:
            result = forecast.publish(day, collection, clock=lambda: now, runs=runs)
        c.require((not result.get("races_written")) == fail, f"ROLLOVER2027_REPLAY {result}")
        first_written = j3._saved_day(root, target)
        if fail:
            c.require(STAGE not in first_written or not first_written[STAGE], "ROLLOVER2027_BROKEN_STAGE_WROTE")
            c.require(len(first_written[s.DIRT_EXACT_MODEL]) == len(saved[OLD]), "ROLLOVER2027_BROKEN_PARENT_LOST")
            result = forecast.publish(day, collection, clock=lambda: now, runs=runs)  # the next run completes it
        written, files = j3._saved_day(root, target), _digest_tree(root / target.isoformat())
        c.require(result["races_written"] == len(saved[OLD]), f"ROLLOVER2027_REPLAY {result}")
        forecast.publish(day, collection, clock=lambda: now, runs=runs)
        c.require(_digest_tree(root / target.isoformat()) == files, "ROLLOVER2027_SECOND_RUN_CHANGED_FILES")
        parent, child = _horses(written[s.DIRT_EXACT_MODEL]), _horses(written[STAGE])
        reads = _reads(target, written[STAGE], later)
        c.require(child.keys() == parent.keys() and len(child) == len(saved[OLD])
                  and all(v["model_version"] == STAGE and v["horses"] == child[k] for k, v in reads.items()), "ROLLOVER2027_READS")
        order = all(h["win_probability"] <= h["top2_probability"] <= h["top3_probability"] for r in child.values() for h in r)
        shift = [abs(a["win_probability"] - b["win_probability"]) for r in child for a, b in zip(child[r], parent[r], strict=True)]
        c.require(order and (child == parent) == zero, "ROLLOVER2027_STAGE_VALUES")
        applied = [json.loads(p.read_text()) for p in (root / target.isoformat() / STAGE / "applied").glob("*.json")]
        proof = next(iter((root / target.isoformat() / STAGE / "stage-runs").glob("*.json")))
        dirt = [json.loads(p.read_text())["dirt_rolling"] for p in (root / target.isoformat() / s.DIRT_ROLLING_MODEL / "inputs").glob("*.json")]
        errors = None
        if mode == "december":  # what January will read back from the saved forecasts = what the July release froze
            frozen = c.read(s.dirt_rolling_path(ROOT, day, "manifest").parent / "pending.json")
            before, after = str(day - dt.timedelta(days=1)), day + dt.timedelta(days=1)
            read_back = chain.recorded_errors(ROOT, before, after)[day.isoformat()]
            known = day.isoformat() in frozen  # only the days after the July release's last settled one

            def by_horse(rows):
                return sorted(rows, key=lambda row: (row["race_id"], row["horse_id"]))

            errors = {"rows": len(read_back), "same_as_frozen": by_horse(read_back) == by_horse(frozen[day.isoformat()]) if known else None}
            c.require(errors["same_as_frozen"] is not False, "ROLLOVER2027_ERRORS_DIFFER_FROM_FROZEN")
        out = {
            "errors_read_back": errors, "mode": mode, "day": day.isoformat(), "target": target.isoformat(), "mutate": mutate, "zero": zero, "fail": fail,
            "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
            "values": {m: c.digest(_horses(f)) for m, f in sorted(written.items())},
            "saved": {m: c.digest(_horses(f)) for m, f in sorted(saved.items())},
            "stage": {"max_win_change": max(shift), "kept_as_parent": sum(a["kept_as_parent"] for a in applied),
                      **{k: v for k, v in json.loads(proof.read_text()).items() if k in ("runners", "inputs_sha", "scores_sha")}},
            "dirt": {k: dirt[0][k] for k in ("anchor", "cutoff", "settled_days", "held")},
        }
        stop_day = target + dt.timedelta(days=1)
        _stop("stage", stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == s.DIRT_EXACT_MODEL
                  and s.release_for(ROOT, target, now=later)["model_version"] == STAGE, "ROLLOVER2027_STAGE_STOP")
        if mode != "december":
            _stop("extension", stop_day, later)
            c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == s.TURF_CLOCK_PROFILE_MODEL
                      and s.obstacle_release_for(ROOT, stop_day, now=later)["model_version"] == s.OBSTACLE_COLLATERAL_MODEL
                      and s.release_for(ROOT, target, now=later)["model_version"] == STAGE, "ROLLOVER2027_EXTENSION_STOP")
        return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = {("december", "2026-12-19", ""), ("december", "2026-12-20", ""), ("extension", "2026-12-19", ""),
            ("extension", "2026-12-20", ""), ("extension", "2026-12-20", "mutate"), ("extension", "2026-12-20", "zero"),
            ("extension", "2026-12-20", "fail"), ("shifted", "2026-12-20", "")}
SAVED_CHECKS = {s.DIRT_EXACT_MODEL: "dirt-exact-release-20261222", s.OBSTACLE_FIELD_MODEL: "hurdle-field-release-20261221"}


def preflight(replays, staged, output):
    """Every required replay, by the present patch and tools, against today's production values."""
    reports, seen = [c.sealed(c.read(p), "report_sha") for p in sorted(Path(replays).glob("*.json"))], {}
    for report in reports:
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER), "ROLLOVER2027_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), "ROLLOVER2027_REPLAYS_MISSING")
    checked = {}
    for (mode, day, flag), report in sorted(seen.items()):
        if mode == "shifted":
            continue
        for model, folder in SAVED_CHECKS.items():
            known = c.sealed(c.read(ROOT / "artifacts/jrdb-morning-dataset" / folder / "fit/preflight.json"), "report_sha")
            if day in known["results"]:
                c.require(report["values"][model] == known["results"][day]["output_sha"], f"ROLLOVER2027_VALUES {mode} {day} {model}")
                checked[f"{mode} {day} {flag} {model}".replace("  ", " ")] = report["values"][model]
        for model, value in report["saved"].items():
            c.require(report["values"].get(model, value) == value, f"ROLLOVER2027_SAVED_VALUES {mode} {day} {model}")
        plain = seen["december", day, ""]["values"]
        c.require(flag == "zero" or report["values"][STAGE] == plain[STAGE], f"ROLLOVER2027_STAGE_VALUES {mode} {day}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": _staged(staged), "equal_to_production": checked,
                    "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def _staged(folder):
    return {str(p.parent.relative_to(folder)): c.sealed(c.read(p), "release_sha")["release_sha"]
            for p in sorted(Path(folder).glob("*/*/manifest.json"))}


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == _staged(staged),
              "ROLLOVER2027_PREFLIGHT_IS_OLD")


def plan(staged):
    """Read only: what is on the disk now."""
    now = dt.datetime.now(dt.UTC)
    return {"tree": tree(), "pins": r206.check(allow_meeting_day=True)["stale_pins"], "staged": _staged(staged),
            "serving_now": {d: s.release_for(ROOT, dt.date.fromisoformat(d), now=now)["model_version"]
                            for d in ("2026-12-26", "2027-01-05")}}


def apply(folder, staged, report, *, today=None):
    _checked(report, staged)
    with patch_set():
        return r206._patch_release(Path(folder) / "wiring", today=today, kind=KIND, allow_meeting_day=False, settings_extra=PINS)


def rollback(folder, *, today=None):
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{STAGE}/*/active.json"))
              and not any((s.artifact_root(ROOT) / "releases").glob("*/2027-01-01/active.json")), "ROLLOVER2027_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v34 from `effective`; the whole 2027-H1 chain from 2027-01-01. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS),
              "ROLLOVER2027_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), dt.date.fromisoformat(chain.FROM)
    c.require(now.astimezone(s.JST).date() < effective < first, "ROLLOVER2027_EFFECTIVE_DATE")
    with j3._activation_locks():
        install(staged, "2026H2", effective)
        _activate_stage(effective, now)
        install(staged, "2027H1", first)
        _activate_extension(first, now)
        _activate_stage(first, now)
    return {d.isoformat(): s.release_for(ROOT, d, now=now)["model_version"] for d in (effective, first)}


def stop(what, day):
    with j3._activation_locks():
        return _stop(what, day, dt.datetime.now(dt.UTC))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    a = sub.add_parser("stage")
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--rehearsal", action="store_true", help="for the extension replay: the boundary moved to 2026-12-14")
    a = sub.add_parser("replay")
    a.add_argument("mode", choices=("december", "extension", "shifted"))
    a.add_argument("day", type=dt.date.fromisoformat)
    a.add_argument("--staged", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    for flag in ("mutate", "zero", "fail"):
        a.add_argument(f"--{flag}", action="store_true")
    a = sub.add_parser("preflight")
    for name in ("replays", "staged", "output"):
        a.add_argument(f"--{name}", type=Path, required=True)
    a = sub.add_parser("plan")
    a.add_argument("--staged", type=Path, required=True)
    for name in ("apply", "activate"):
        a = sub.add_parser(name)
        a.add_argument("--staged", type=Path, required=True)
        a.add_argument("--report", type=Path, required=True)
        if name == "apply":
            a.add_argument("--output", type=Path, required=True)
        else:
            a.add_argument("--effective", type=dt.date.fromisoformat, required=True)
    a = sub.add_parser("rollback")
    a.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("stop")
    a.add_argument("what", choices=("stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "stage":
        with substituted() if args.rehearsal else contextlib.nullcontext():
            x26 = X26
            if args.rehearsal:
                x26 = args.output.resolve().with_name(args.output.name + "-x26")
                stock = s.turf_clock_profile_activation(ROOT, now=dt.datetime.now(dt.UTC))
                v24_extension.prepare(ROOT, x26, stock, turf_dir=X26 / "turf")
            out = stage(args.output, x26=x26)
    elif args.action == "preflight":
        out = preflight(args.replays, args.staged, args.output)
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
        c.require(not args.output.exists(), "ROLLOVER2027_OUTPUT_EXISTS")
        out = replay(args.mode, args.day, args.staged, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER)}, "report_sha"),
                immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
