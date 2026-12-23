"""平地 v38(v36 + 過去の食い違いの持ち越し)の、材料・照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- backfill:v33 が本番に入る前の開催日の予測を、使い捨ての写しの中で作り直す(1 日ずつ)。
  12-06 以降は v33。それより前は v33 の土台に入っている過去データが新しすぎて使えないので、12-05 に本番だった v16。
- material:2026-11-01 までの食い違いの表(確認と同じ値)、backfill の予測の表、確認の報告書を 1 つの置き場にまとめる。
- check:列と足し方が、合格した確認(carry_confirm)と同じ値を出すか。保存した v33 から読む道が、表から読む道と同じか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は本番の v36 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(形は stable_text_stage.release と同じ)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_carry_stage.release backfill 2026-12-13 --output artifacts/stable-carry-stage/backfill-v1
    live/.venv/bin/python -m scripts.stable_carry_stage.release replay december 2026-12-20 --staged ... --output ...
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import io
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
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_text_stage import release as below

from . import bundle, gaps, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_CARRY_STAGE_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
CARRY, TEXT, V33, V16 = bundle.MODEL, bundle.PARENT_MODEL, bundle.BASE_MODEL, s.TURF_CLOCK_PROFILE_MODEL
STUDY = ROOT / "artifacts/stable-base2007/market-carry"
STAGED_V36 = ROOT / "artifacts/stable-text-stage/staging-v1"
HALVES = below.HALVES
OLD_DAYS = ("2026-11-21", "2026-11-22", "2026-11-23", "2026-11-28", "2026-11-29", "2026-11-30", "2026-12-05")
NEW_DAYS = ("2026-12-06", "2026-12-12", "2026-12-13", "2026-12-19", "2026-12-20")


# ---------------------------------------------------------------- the forecasts of the days before v33 was in service
def backfill(day, output):
    """That morning's own cards through the production generator in a disposable copy: v33, or v16 before 12-06."""
    model, real = (V33 if day.isoformat() in NEW_DAYS else V16), s.artifact_root(ROOT)
    c.require(day.isoformat() in OLD_DAYS + NEW_DAYS, "CARRY_STAGE_BACKFILL_DAY")
    saved = j3._saved_day(real, day) if (real / day.isoformat()).is_dir() else {}
    collection, runs = r2027._source(day)
    stamps = {f["input_as_of"] for f in saved.get(V16, {}).values()}
    if stamps:
        c.require(len(stamps) == 1, "CARRY_STAGE_SEVERAL_RUNS")
        now = dt.datetime.fromisoformat(stamps.pop())
    else:
        found = forecast._member_subset(collection, dt.datetime.now(dt.UTC), required=False)
        now = max(dt.datetime.fromisoformat(m.available_at) for m in found.values()) + dt.timedelta(minutes=1)
    c.require(now.astimezone(s.JST).date() == day and now.astimezone(s.JST).hour < 9, "CARRY_STAGE_BACKFILL_TIME")
    earlier = now - dt.timedelta(days=1)
    if model == V16 and model in saved:
        values, how = saved[model], "saved by production"
    else:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(real, root, ignore=lambda path, names: [
                n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
            for path in root.glob("releases/*/*/active.json"):
                path.unlink()
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            stack.enter_context(patch.object(forecast, "import_module", side_effect=RuntimeError("no shadow in the backfill")))
            stack.enter_context(patch.object(forecast, "_publish_obstacle", lambda *a, **k: {"status": "LEFT_OUT"}))
            if model == V33:
                for name in saved:
                    if name not in s.OBSTACLE_MODELS:
                        shutil.copytree(real / day.isoformat() / name, root / day.isoformat() / name)
                for name, path, _ in chain.layers():  # the live records of v29-v33 again, dated for this day
                    live = path(ROOT, chain.TRAINED_DAY, "active").relative_to(root)
                    shutil.copyfile(real / live, root / live)
                r2027._activate_july(day, earlier, root)
            else:  # the versions that served on 12-05, dated a little earlier; later ones hold data too new for these days
                for path in root.glob("*active.json"):
                    value = c.read(path)
                    if value.get("effective_date", "") > OLD_DAYS[-1]:
                        path.unlink()
                    elif "effective_date" in value:
                        path.write_text(json.dumps(c.seal({**value, "activated_at": earlier.isoformat(), "effective_date": day.isoformat()}, "active_sha")))
                    elif "active_sha" in value:
                        path.write_text(json.dumps(c.seal({**value, "activated_at": earlier.isoformat()}, "active_sha")))
            c.require(s.release_for(ROOT, day, now=now)["model_version"] == model, "CARRY_STAGE_BACKFILL_ROUTE")
            result = forecast.publish(day, collection, clock=lambda: now, runs=runs)
            c.require(result["races_written"] > 0, f"CARRY_STAGE_BACKFILL {result}")
            values, how = j3._saved_day(root, day)[model], "made again"
    rows = [{"race_id": r, "horse_id": h["horse_id"], "win_probability": h["win_probability"]} for r, v in sorted(values.items()) for h in v["horses"]]
    value = c.seal({"day": day.isoformat(), "model": model, "how": how, "input_as_of": now.isoformat(), "races": len(values),
                    "horses_sha": c.digest(r2027._horses(values)), "rows": rows}, "backfill_sha")
    c.write(Path(output) / f"{day}.json", value, immutable=True)
    return {k: value[k] for k in ("day", "model", "how", "input_as_of", "races")}


# ---------------------------------------------------------------- the bundle's material
def material(output, *, backfilled):
    from scripts.stable_base2007 import market_carry as study
    from scripts.stable_base2007 import place_stage as P

    output = Path(output).resolve()
    c.require(not output.exists(), "CARRY_STAGE_OUTPUT_EXISTS")
    data, rows_sha = P.frame()
    value = study.gap(data, study.prices(data))
    runs = pd.DataFrame({"day": pd.to_datetime(data.race_date).to_numpy("datetime64[ns]"),
                         **{k: data[k].astype(str).to_numpy() for k in gaps.FIELDS[1:-1]}, "gap": value})
    runs = runs.loc[np.isfinite(value)].reset_index(drop=True)
    made = [c.sealed(c.read(Path(backfilled) / f"{d}.json"), "backfill_sha") for d in OLD_DAYS + NEW_DAYS]
    known = c.sealed(c.read(KNOWN / "december-2026-12-20.json"), "report_sha")
    c.require(made[-1]["horses_sha"] == known["values"][V33], "CARRY_STAGE_BACKFILL_DIFFERS_FROM_PRODUCTION")
    predicted = pd.concat([pd.DataFrame(m["rows"]).assign(day=pd.Timestamp(m["day"])) for m in made], ignore_index=True)[gaps.PREDICTED]
    store = ArtifactStore(output)
    for name, table in ((bundle.RUNS_FILE, runs), (bundle.PREDICTED_FILE, predicted)):
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False)
        store.write_bytes(name, buffer.getvalue())
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    record = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "runs": len(runs), "runs_through": str(runs.day.max().date()),
        "rows_receipt_sha": rows_sha, "forecasts_through": str(predicted.day.max().date()),
        "forecasts": {m["day"]: {k: m[k] for k in ("model", "how", "races", "backfill_sha")} for m in made},
    }, "material_sha")
    store.write_json("material.json", record)
    return {k: record[k] for k in ("runs", "runs_through", "forecasts_through", "material_sha")} | {"forecasts": len(predicted)}


def check(output, *, folder, days=12):
    """Serving's columns and values against the confirmed ones; and the two ways of reading a recent day against each other."""
    from scripts.stable_base2007 import carry_confirm as K
    from scripts.stable_base2007 import carry_measure as CM
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import body_weight

    p = F.protocol(K.PROTOCOL)
    c.require(bundle.WEIGHTS == {"win": p["carry_weights"]["win"], "top3": p["carry_weights"]["place"]}, "CARRY_STAGE_WEIGHTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    f = CM.extra(data, "direct")
    x, key = f.fillna(0).to_numpy(float), pd.Index(R._key(data))
    runs = pd.read_parquet(Path(folder) / bundle.RUNS_FILE)
    # the columns, race by race as serving makes them, on days spread over the years
    text_days = data.race_date.astype(str).str[:10]
    every = sorted(text_days.unique())
    chosen = [every[i] for i in np.linspace(60, len(every) - 1, days).astype(int)]
    gap, races, people_same = 0.0, 0, []
    for day in chosen:
        own = data.loc[text_days.eq(day)]
        date = dt.date.fromisoformat(day)
        for _, g in own.groupby("race_id", sort=False):
            mine, _ = gaps.columns(g[["horse_id", "jockey_id", "trainer_id"]].astype(str).reset_index(drop=True), date, runs)
            a, b = mine.to_numpy(float), f.loc[g.index].to_numpy(float)
            c.require((np.isnan(a) == np.isnan(b)).all(), "CARRY_STAGE_CHECK_MISSING")
            gap, races = max(gap, float(np.nanmax(np.abs(a - b), initial=0))), races + 1
        path = max((body_weight.RAW / day.replace("-", "")).glob("SED*.txt"), key=lambda q: q.stat().st_mtime)
        t = own[["race_id", "horse_id", "jockey_id", "trainer_id", "win_probability"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id", "trainer_id")})
        table = gaps.one_day(date, t[["race_id", "horse_id", "win_probability"]], gaps.results(path.read_bytes(), date))
        both = table.merge(runs.loc[runs.day.eq(pd.Timestamp(day))], on=["race_id", "horse_id"], how="outer", suffixes=("", "_study"), validate="one_to_one")
        c.require(both.gap.notna().all() and np.allclose(both.gap, both.gap_study, rtol=0, atol=1e-9), f"CARRY_STAGE_CHECK_GAP {day}")
        people_same.append([(both[k] == both[f"{k}_study"]).mean() for k in ("jockey_id", "trainer_id")])
    # the values of both confirmed periods, and on top of the body-weight form
    registered, _ = R.tape()
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    values = {}
    for name, rows, prefix, halves, homes in (
            ("old", data.loc[data.half.isin(K.OLD)], "", K.OLD, {"base": T.HOME / "old", "weight": W.HOME / W.ARM}),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(K.RECENT)], "new_", K.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM})):
        rows = rows.reset_index(drop=True)
        now = F.values(rows, prefix, halves, homes, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
        add = x[key.get_indexer(R._key(rows))]
        score = {k: add @ np.array(w) for k, w in bundle.WEIGHTS.items()}
        fixed = dict.fromkeys(halves, (np.array(bundle.WEIGHTS["win"]), np.array(bundle.WEIGHTS["top3"])))
        race = rows.race_id.to_numpy()
        for arm, base in now.items():
            out, stats = bundle.comments.formula.apply(pd.DataFrame(base, columns=list(bundle.comments.HEADS)).assign(race_id=race), score, 1.0)
            want, out = CM.add(rows, base, add, fixed), out.to_numpy()
            diff = np.abs(out - want)
            other = pd.Series((diff > 1e-6).any(axis=1)).groupby(race).transform("any").to_numpy()  # only where the order would break
            kept = pd.Series((out == base).all(axis=1)).groupby(race).transform("all").to_numpy()
            still = pd.Series(want[:, 0] == base[:, 0]).groupby(race).transform("all").to_numpy()
            # Serving keeps all three values of the version below, or moves the win too where the study had left it where it was.
            c.require((kept | still)[other].all() and (diff[other & ~kept, 1:] < 1e-6).all(), f"CARRY_STAGE_CHECK_VALUES {name} {arm}")
            values[f"{name}:{arm}"] = {**stats, "races_win_moved_too": int(pd.unique(race[other & ~kept]).size), "max_gap": float(diff[~other].max()),
                                       "loss": P.brief(P.compare(rows, base, out)[0]), "loss_study": P.brief(P.compare(rows, base, want)[0])}
    value = c.seal({"days": chosen, "races": races, "column_gap": gap, "jockey_trainer_same": np.mean(people_same, axis=0).tolist(), "values": values,
                    "code": {p: c.file_sha(ROOT / p) for p in bundle.CODE}}, "report_sha")
    c.require(gap < 1e-6 and all(v["races_kept_as_parent"] + v["races_win_moved_too"] < 0.02 * v["races"] for v in values.values()), f"CARRY_STAGE_CHECK {gap} {values}")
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
        c.require((s.CARRY_STAGE_MODEL, s.TEXT_STAGE_MODEL) == (CARRY, TEXT), "CARRY_STAGE_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "OBSTACLE_INDEX_MODEL")):  # v10's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "CARRY_STAGE_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def _beside(folder):
    return Path(folder).with_name(Path(folder).name + "-rehearsal")


def stage(output, *, material, v36=STAGED_V36):
    output = Path(output).resolve()
    c.require(not output.exists(), "CARRY_STAGE_OUTPUT_EXISTS")
    for half in HALVES:
        parent = c.sealed(c.read(Path(v36) / half / TEXT / "manifest.json"), "release_sha")
        bundle.prepare(output / half / CARRY, material=material, parent=parent)
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v36 record it names must be the one that serves that day."""
    folder = s.carry_stage_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / CARRY, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.carry_stage_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == TEXT and parent["release_sha"] == record["parent_release_sha"], "CARRY_STAGE_V36")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "CARRY_STAGE_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `carry`: back to v36. `text`: to v35. `place`: to v34. `stage`: to v33. `extension`: all of 2027-H1."""
    c.require(now.astimezone(s.JST).date() < day, "CARRY_STAGE_STOP_DATE")
    out, active, stop = [], s.carry_stage_path(ROOT, day, "active"), s.carry_stage_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "carry":
        out += below._stop(what, day, now)
    c.require(out, "CARRY_STAGE_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v36's own replay in its disposable folder, with v38 put on top before the morning run. Returns what was written and checked.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged = Path(staged).resolve()
    v36 = _beside(STAGED_V36) if mode == "extension" else STAGED_V36
    target = dt.date(2027, 1, 10) if mode == "shifted" else day
    first = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day
    half, step = "2026H2" if mode == "december" else "2027H1", dt.timedelta(days=(target - day).days)
    recent, original, out, started = gaps.recent, forecast.publish, {}, []

    def moved(root, after, until, cutoff, predicted):
        table, missing, files = recent(root, after, until - step, cutoff - step, predicted)
        return table.assign(day=pd.to_datetime(table.day) + step), {d + step: m for d, m in missing.items()}, files

    def publish(asked, collection, *, clock, runs=None, **kwargs):
        """The first call of v36's replay: v38 on top of it here; what v36 itself writes is returned to its own checks."""
        if started:
            return original(asked, collection, clock=clock, runs=runs, **kwargs)
        started.append(True)
        now, folder = clock(), s.artifact_root(ROOT)
        plain = original(asked, collection, clock=clock, runs=runs, **kwargs)
        reference, files = j3._saved_day(folder, target), r2027._digest_tree(folder / target.isoformat())
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(folder, root, ignore=lambda path, names: [n for n in names if Path(path) == folder and n.startswith("20")])
            for path in root.glob(f"releases/{CARRY}/*/active.json"):
                path.unlink()  # the live record, once v38 is in production: the replay dates its own
            real = below.s.artifact_root  # the folder v36's replay works in
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(folder / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            use = staged
            if zero:
                stack.enter_context(patch.object(bundle, "WEIGHTS", {k: [0.0] * 4 for k in bundle.WEIGHTS}))
                use = Path(tmp).resolve() / "zero"
                shutil.copytree(staged / half / CARRY, use / half / CARRY)
                manifest = use / half / CARRY / "manifest.json"
                manifest.write_text(json.dumps(c.seal({**c.read(manifest), "weights": bundle.WEIGHTS}, "release_sha")))
            earlier = now - dt.timedelta(days=1)
            _activate(use, half, first, earlier)
            if mode == "shifted":
                stack.enter_context(patch.object(gaps, "recent", moved))
            last = now
            if fail:  # v36's step, then (at 09:00, the scheduler's second call) v38's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.comments, "race_text", s.PLACE_STAGE_MODEL, TEXT), (bundle, "race_carry", TEXT, CARRY)):
                    with patch.object(module, name, side_effect=ValueError("CARRY_STAGE_BROKEN_ON_PURPOSE")):
                        broken = original(asked, collection, clock=lambda at=last: at, runs=runs, **kwargs)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[TEXT]),
                              f"CARRY_STAGE_BROKEN_PARENT_LOST {name} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = original(asked, collection, clock=lambda: last, runs=runs, **kwargs)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[TEXT]), f"CARRY_STAGE_REPLAY {result}")
            original(asked, collection, clock=lambda: last, runs=runs, **kwargs)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "CARRY_STAGE_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, lambda: original(asked, collection, clock=clock, runs=runs, **kwargs))
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root is real and r2027._digest_tree(folder / target.isoformat()) == files, "CARRY_STAGE_REPLAY_TOUCHED_V36")
        return plain

    def loud(error, reason=c.safe_reason):
        if not fail:
            traceback.print_exception(error)
        return reason(error)

    with contextlib.ExitStack() as stack:
        stack.enter_context(wiring())
        stack.enter_context(patch.object(below, "wiring", contextlib.nullcontext))  # both patches are in this one
        stack.enter_context(patch.object(below, "tree", lambda: "patched"))
        original = forecast.publish
        stack.enter_context(patch.object(forecast, "publish", publish))
        stack.enter_context(patch.object(bundle.c, "safe_reason", loud))
        below.replay(mode, day, v36, mutate=mutate)
    return {"mode": mode, "day": day.isoformat(), "target": target.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v38 wrote against the same run without it, and the readers and stops on it."""
    from scripts.stable_text_stage import formula

    parent, child = r2027._horses(written[TEXT]), r2027._horses(written[CARRY])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {CARRY},
              "CARRY_STAGE_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[CARRY], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == CARRY and v["horses"] == child[k] for k, v in reads.items()), "CARRY_STAGE_READS")
    shift, others, first = dict.fromkeys(formula.HEADS, 0.0), set(formula.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}, "CARRY_STAGE_HORSE")
            for h in formula.HEADS:
                shift[h] = max(shift[h], abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[formula.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / CARRY
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "carry").glob("*.json"))}
    c.require((child == parent) == zero and applied.keys() == notes.keys() == child.keys() and not any(a["reason"] for a in applied.values()),
              "CARRY_STAGE_VALUES")
    if mode == "december":  # next week this day is read from the saved v33 files: the same rows as the bundle's own table
        table = pd.read_parquet(s.carry_stage_path(ROOT, target, "manifest").parent / bundle.PREDICTED_FILE)
        own, read = table.loc[table.day.eq(pd.Timestamp(target))], gaps.recorded(ROOT, target, later)
        c.require(len(own) == len(read) and set(map(tuple, own[gaps.PREDICTED[1:]].to_numpy())) == set(map(tuple, read[gaps.PREDICTED[1:]].to_numpy())),
                  "CARRY_STAGE_SAVED_FORECASTS_DIFFER")
    proof = [json.loads(p.read_text())["carry_stage"] for p in (folder / "inputs").glob("*.json")]
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "max_change": shift, "favourite_changed": first, "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()),
        "runners": len(horses), "runners_with_a_run": sum(bool(h["runs"]) for h in horses),
        "runners_with": {k: sum(h[k] is not None for h in horses) for k in gaps.COLUMNS},
        "newest_run_used": max(max(h["runs"]) for h in horses if h["runs"]),
        "past_days": [(d["day"], d["forecast"], d["races"], d["races_used"]) for d in proof[0]["past_days"]], "missing_days": proof[0]["missing_days"],
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("carry", TEXT), ("text", s.PLACE_STAGE_MODEL)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == CARRY, "CARRY_STAGE_STOP")
    for path in (s.carry_stage_path, s.text_stage_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (V33 if mode == "december" else V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == CARRY, "CARRY_STAGE_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = {("december", "2026-12-19", ""), ("december", "2026-12-20", ""), ("extension", "2026-12-20", ""), ("extension", "2026-12-20", "mutate"),
            ("extension", "2026-12-20", "zero"), ("extension", "2026-12-20", "fail"), ("shifted", "2026-12-20", "")}
KNOWN = ROOT / "artifacts/stable-text-stage/postdeploy-v1"  # the same days by the production files with v36


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v36's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v36 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "CARRY_STAGE_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), "CARRY_STAGE_REPLAYS_MISSING")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == {p: c.file_sha(ROOT / p) for p in bundle.CODE}, "CARRY_STAGE_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{'shifted' if mode == 'shifted' else 'december'}-{day}.json"), "report_sha")["values"]
        shared = [m for m in report["values"] if m in known]
        c.require({TEXT, s.PLACE_STAGE_MODEL, s.OUTCOME_STAGE_MODEL, V33, s.OBSTACLE_FIELD_MODEL} <= set(shared)
                  and all(report["values"][m] == known[m] for m in shared), f"CARRY_STAGE_V36_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(shared)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"CARRY_STAGE_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "CARRY_STAGE_PREFLIGHT_IS_OLD")


def plan(staged):
    """Read only: what is on the disk now."""
    now = dt.datetime.now(dt.UTC)
    return {"tree": tree(), "pins": r206.check(allow_meeting_day=True)["stale_pins"], "staged": r2027._staged(staged),
            "serving_now": {d: s.release_for(ROOT, dt.date.fromisoformat(d), now=now)["model_version"] for d in ("2026-12-26", "2027-01-05")}}


def apply(folder, staged, report, *, today=None):
    _checked(report, staged)
    with patch_set():
        return r206._patch_release(Path(folder) / "wiring", today=today, kind=KIND, allow_meeting_day=False, settings_extra=PINS)


def rollback(folder, *, today=None):
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{CARRY}/*/active.json")), "CARRY_STAGE_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v38 from `effective`, and from 2027-01-01 on the extension's v36. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "CARRY_STAGE_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "CARRY_STAGE_EFFECTIVE_DATE")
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
    a = sub.add_parser("backfill")
    a.add_argument("day", type=dt.date.fromisoformat)
    a.add_argument("--output", type=Path, required=True)
    for name, need in (("material", "backfilled"), ("check", "folder"), ("stage", "material")):
        a = sub.add_parser(name)
        a.add_argument(f"--{need}", type=Path, required=True)
        a.add_argument("--output", type=Path, required=True)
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
    a.add_argument("what", choices=("carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "backfill":
        out = backfill(args.day, args.output)
    elif args.action == "material":
        out = material(args.output, backfilled=args.backfilled)
    elif args.action == "check":
        out = check(args.output, folder=args.folder)
    elif args.action == "stage":
        out = stage(args.output, material=args.material)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), material=args.material, v36=_beside(STAGED_V36))}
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
        c.require(not args.output.exists(), "CARRY_STAGE_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
