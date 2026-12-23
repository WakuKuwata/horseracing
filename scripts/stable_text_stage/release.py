"""平地 v36(v35 + 過去走の文章の点数)の、学習・配線のパッチ・一式・照合・入れ方・止め方(2026-12-22)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- fit:文章の点数の式を 2 本(1 着・3 着以内)、v35 の段と同じ学習データで学ぶ(2 回目が同じになることも見る)。
  2026-11-08 までの走りごとの点数の表も作る(文章そのものは入れない)。
- check:式と足し方が、合格した確認(skb_confirm)と同じ値を出すか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は本番の v35 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(形は stable_place_stage.release と同じ)。
  december = 今の本番 + v36 / extension = 切り替わりを 12-14 に置き換えて延長の一式で / shifted = 日付を 2027 年にずらして。
  --late は、前の週の文章が届いていない朝。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_text_stage.release fit --output artifacts/stable-text-stage/fit-v1
    live/.venv/bin/python -m scripts.stable_text_stage.release replay december 2026-12-20 --staged ... --output ...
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
from scripts.stable_place_stage import release as below
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027

from . import bundle, formula, text, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_TEXT_STAGE_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
TEXT, PLACE, STAGE, V33 = bundle.MODEL, bundle.PARENT_MODEL, bundle.STAGE_MODEL, s.DIRT_EXACT_MODEL
STUDY = ROOT / "artifacts/stable-base2007/skb-text"
RUNS_THROUGH = dt.date(2026, 11, 8)  # later runs are read from the weekly files every morning, in production and in replays
STRENGTH = 100.0
HALVES = below.HALVES
STAGED_V35 = ROOT / "artifacts/stable-place-stage/staging-v1"


# ---------------------------------------------------------------- the two formulas and the table of scored runs
def _runs():
    """Every run up to RUNS_THROUGH, decoded again by this package's reader from the kept files; the study's own rows."""
    from scripts.stable_base2007 import skb_confirm, skb_text

    import sqlite3
    import zipfile

    rows, files = [], {}
    for year, (sha, path) in skb_text.packs().items():
        files[str(year)] = sha
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
            for name in sorted(z.namelist()):
                rows += text.decode(z.read(name), dt.datetime.strptime(Path(name).stem[-6:], "%y%m%d").date())
    known = {r["day"].date() for r in rows}
    daily = json.loads((skb_confirm.HOME / "runs.json").read_text())["files"]
    found = dict(sqlite3.connect(f"file:{skb_text.RAW / 'catalog.sqlite3'}?mode=ro", uri=True).execute(
        "select day, receipt_sha from targets where kind='SKB' and variant='daily' and outcome='CAPTURED' and url like '%.zip'"))
    for day, proof in sorted(daily.items()):
        r = json.loads((skb_text.RAW / "raw/receipts" / f"{found[day]}.json").read_text())
        c.require(r["raw_sha256"] == proof["sha256"] == c.file_sha(r["raw_path"]) and dt.date.fromisoformat(day) not in known,
                  "TEXT_STAGE_DAILY")
        with zipfile.ZipFile(r["raw_path"]) as z:
            rows += text.decode(z.read(z.namelist()[0]), dt.date.fromisoformat(day))
        files[day] = proof["sha256"]
    t = pd.DataFrame(rows).sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    study = pd.read_parquet(skb_confirm.HOME / "runs.parquet", columns=text.FIELDS)
    c.require(len(t) == len(study) and t.day.max().date() == RUNS_THROUGH
              and all((t[k].to_numpy() == study[k].to_numpy()).all() for k in text.FIELDS), "TEXT_STAGE_RUNS_DIFFER_FROM_STUDY")
    return t, files


def _fit_one(x, at, data, head, label, earlier=None):
    use = (at >= 0) if earlier is None else (at >= 0) & earlier
    y, p = data[label].to_numpy(float), np.clip(data[head].to_numpy(float), 1e-4, 1 - 1e-4)
    m = text.ridge(x[at[use]], y[use], p[use], STRENGTH)
    return np.asarray(m.coef_).ravel(), float(m.intercept_)


def _last(data, runs):
    """Per row of the training table: the position of the horse's last run at least LAG_DAYS before (-1: none)."""
    left = pd.DataFrame({"horse_id": data.horse_id.astype(str).to_numpy(), "row": np.arange(len(data)),
                         "cut": (pd.to_datetime(data.race_date) - pd.Timedelta(days=text.LAG_DAYS)).to_numpy("datetime64[ns]")})
    right = pd.DataFrame({"horse_id": runs.horse_id.astype(str).to_numpy(), "at": np.arange(len(runs)),
                          "day": runs.day.to_numpy("datetime64[ns]")})
    hit = pd.merge_asof(left.sort_values("cut", kind="stable"), right.sort_values(["day", "at"], kind="stable"),
                        left_on="cut", right_on="day", by="horse_id")
    out = np.full(len(data), -1)
    out[hit.row.to_numpy()] = hit["at"].fillna(-1).astype(int).to_numpy()
    return out


def fit(output):
    from scripts.stable_base2007 import x28_release

    output = Path(output).resolve()
    c.require(not output.exists(), "TEXT_STAGE_OUTPUT_EXISTS")
    data, _, proof, rows_sha = x28_release._material()
    runs, files = _runs()
    x, at = text.vectors(runs), _last(data, runs)
    weights, intercepts = [], {}
    for head, label in ((formula.HEADS[0], "win"), (formula.HEADS[2], "top3")):
        w, b = _fit_one(x, at, data, head, label)
        again = _fit_one(x, at, data, head, label)
        c.require((w == again[0]).all() and b == again[1], "TEXT_STAGE_NOT_REPRODUCIBLE")
        weights.append(w)
        intercepts[label] = b
    store, weights = ArtifactStore(output), np.stack(weights)
    buffer = io.BytesIO()
    np.save(buffer, weights)
    store.write_bytes(bundle.WEIGHTS_FILE, buffer.getvalue())
    table = pd.concat([runs[["horse_id", "day", "race_id"]], bundle.scores(weights, intercepts, runs)], axis=1)
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    store.write_bytes(bundle.RUNS_FILE, buffer.getvalue())
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    value = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "intercepts": intercepts, "strength": STRENGTH,
        "material": {"files": proof, "rows": len(data), "with_a_run": int((at >= 0).sum()), "first": proof[0]["first"],
                     "last": max(p["last"] for p in proof), "rows_receipt_sha": rows_sha},
        "runs": {"rows": len(runs), "through": RUNS_THROUGH.isoformat(), "files": files},
        "code": {p: c.file_sha(ROOT / p) for p in ("scripts/stable_text_stage/text.py",)},
    }, "fit_sha")
    store.write_json("fit.json", value)
    return {"fit_sha": value["fit_sha"], "rows": len(data), "with_a_run": value["material"]["with_a_run"],
            "last": value["material"]["last"], "runs": len(runs), "intercepts": intercepts}


def check(output, *, half="2026-07"):
    """Serving's arithmetic against the confirmed result: the scores of one half learned only from earlier halves, race by
    race through the serving functions, and the values of both confirmed periods."""
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_after as A
    from scripts.stable_base2007 import skb_confirm as K
    from scripts.stable_base2007 import skb_measure as M
    from scripts.stable_base2007 import x28_release

    K.check()
    data, *_ = x28_release._material()
    runs = pd.read_parquet(K.HOME / "runs.parquet", columns=text.FIELDS)
    saved = pd.read_parquet(K.HOME / "text.parquet")
    saved.index = R._key(saved)
    x, at, weights, intercepts = text.vectors(runs), _last(data, runs), [], {}
    for head, label in ((formula.HEADS[0], "win"), (formula.HEADS[2], "top3")):
        w, intercepts[label] = _fit_one(x, at, data, head, label, data.half.lt(half).to_numpy())
        weights.append(w)
    found = {"runs": pd.concat([runs[["horse_id", "day", "race_id"]], bundle.scores(np.stack(weights), intercepts, runs)], axis=1),
             "missing": {}, "files": [], "reason": None}
    own, gap, compared = data.loc[data.half.eq(half)], 0.0, 0
    races = [g for _, g in own.groupby("race_id", sort=False)][::7]  # every seventh race, one at a time as serving does
    for g in races:
        day = dt.date.fromisoformat(str(g.race_date.iloc[0])[:10])
        mine = pd.DataFrame(bundle.race_text(found, g.horse_id.astype(str).tolist(), day)["horses"])
        want = saved.loc[R._key(g), list(text.LABELS)].fillna(0).to_numpy(float)
        gap = max(gap, float(np.abs(mine[list(text.LABELS)].to_numpy(float) - want).max()))
        compared += len(g)
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, _ = R.tape()
    values = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(K.OLD)], "", K.OLD, K.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(K.RECENT)], "new_", K.RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        now = P.move(rows, prefix, P.attach(rows, M.SHAPE, halves, home), M.MIX)[1]
        score = saved.reindex(R._key(rows)).reset_index(drop=True)[list(text.LABELS)]
        want = A.direct(rows, now, score, K.WEIGHT)
        race = rows.race_id.to_numpy()
        table = pd.DataFrame(now, columns=list(formula.HEADS)).assign(race_id=race)
        out, stats = formula.apply(table, {k: score[k].fillna(0).to_numpy() for k in text.LABELS}, bundle.WEIGHT)
        out, diff = out.to_numpy(), np.abs(out.to_numpy() - want)
        # The study centred its scores in 32 bits (differences of about 1e-8). Beyond that a race differs only where the
        # order would break: serving keeps v35 there, or moves the win too where the study had left it at v35.
        other = pd.Series((diff > 1e-6).any(axis=1)).groupby(race).transform("any").to_numpy()
        kept = pd.Series((out == now).all(axis=1)).groupby(race).transform("all").to_numpy()
        still = pd.Series(want[:, 0] == now[:, 0]).groupby(race).transform("all").to_numpy()
        c.require((kept | still)[other].all() and (diff[other & ~kept, 1:] < 1e-6).all(), "TEXT_STAGE_CHECK_OTHER_VALUES")
        values[name] = {**stats, "races_v35_instead": int(pd.unique(race[other & kept]).size),
                        "races_win_moved_too": int(pd.unique(race[other & ~kept]).size), "max_gap": float(diff[~other].max()),
                        "loss": P.compare(rows, now, out)[0], "loss_study": P.compare(rows, now, want)[0]}
    value = c.seal({"half": half, "score_runners": compared, "score_max_gap": gap, "values": values,
                    "code": {p: c.file_sha(ROOT / p) for p in bundle.CODE}}, "report_sha")
    c.require(gap < 1e-6 and all(v["races_kept_as_parent"] + v["races_win_moved_too"] < 0.005 * v["races"]
                                 for v in values.values()), f"TEXT_STAGE_CHECK {gap} {values}")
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
        c.require((s.TEXT_STAGE_MODEL, s.PLACE_STAGE_MODEL, s.OUTCOME_STAGE_MODEL) == (TEXT, PLACE, STAGE), "TEXT_STAGE_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "CARRY_STAGE_MODEL")):  # v38's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "TEXT_STAGE_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, fitted, v35=STAGED_V35):
    output = Path(output).resolve()
    c.require(not output.exists(), "TEXT_STAGE_OUTPUT_EXISTS")
    for half in HALVES:
        parent = c.sealed(c.read(Path(v35) / half / PLACE / "manifest.json"), "release_sha")
        bundle.prepare(output / half / TEXT, fitted=fitted, parent=parent)
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v35 record it names must be the one that serves that day."""
    folder = s.text_stage_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / TEXT, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.text_stage_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == PLACE and parent["release_sha"] == record["parent_release_sha"], "TEXT_STAGE_V35")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "TEXT_STAGE_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `text`: back to v35. `place`: to v34. `stage`: to v33. `extension`: all of 2027-H1, to v16 / v7."""
    c.require(now.astimezone(s.JST).date() < day, "TEXT_STAGE_STOP_DATE")
    out, active, stop = [], s.text_stage_path(ROOT, day, "active"), s.text_stage_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "text":
        out += below._stop(what, day, now)
    c.require(out, "TEXT_STAGE_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, late=False):
    """One run in a disposable copy of the forecast folder. Returns what was written and checked."""
    staged, real = Path(staged).resolve(), s.artifact_root(ROOT)
    v34 = below.REHEARSED_V34 if mode == "extension" else below.STAGED_V34
    v35 = STAGED_V35.with_name(STAGED_V35.name + "-rehearsal") if mode == "extension" else STAGED_V35
    saved = j3._saved_day(real, day)
    collection, runs = r2027._source(day)
    stamps = {item["input_as_of"] for item in saved[r2027.OLD].values()}
    c.require(len(stamps) == 1, "TEXT_STAGE_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(stamps.pop())
    earlier = now - dt.timedelta(days=1)
    target = dt.date(2027, 1, 10) if mode == "shifted" else day
    first = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day
    later = now + dt.timedelta(days=(target - day).days, hours=2)
    half = "2026H2" if mode == "december" else "2027H1"
    rows_of, reason, saved_files = forecast._forecast_rows, c.safe_reason, text._saved
    step, away = dt.timedelta(days=(target - day).days), set()

    def cards(*args, **kwargs):
        rows, count = rows_of(*args, **kwargs)
        return (rows.assign(**r2027.ODDS) if mutate else rows), count

    def loud(error):  # the generator keeps only a short code; the replay also shows where it came from
        if not fail:
            traceback.print_exception(error)
        return reason(error)

    def weekly(root, after, until, cutoff):
        """What had arrived on the replayed morning; a shifted day reads the real week and moves its dates along."""
        found = saved_files(root, after, until, cutoff)
        last = [d for d in found["SKB"] if d > day - dt.timedelta(days=14)] if late else []
        for d in last:
            del found["SKB"][d]
            away.add(d)
        return found

    def moved(root, after, until, cutoff):
        table, missing, files = recent_of(root, after, until - step, cutoff - step)
        return table.assign(day=pd.to_datetime(table.day) + step), {d + step: m for d, m in missing.items()}, files

    recent_of = text.recent
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(real, root, ignore=lambda path, names: [
            n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
        for path in {*(p for m in (STAGE, PLACE, TEXT) for p in root.glob(f"releases/{m}/*/active.json")),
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
        below._activate(v35, half, first, earlier)
        if zero:
            stack.enter_context(patch.object(bundle, "WEIGHT", 0.0))
            copy = Path(tmp).resolve() / "zero"
            shutil.copytree(staged / half / TEXT, copy / half / TEXT)
            manifest = copy / half / TEXT / "manifest.json"
            manifest.write_text(json.dumps(c.seal({**c.read(manifest), "weight": 0.0}, "release_sha")))
            staged = copy
        stack.enter_context(patch.object(text, "_saved", weekly))
        if mode == "shifted":
            stack.enter_context(patch.object(text, "recent", moved))
        _activate(staged, half, first, earlier)
        if mode == "shifted":
            stack.enter_context(r2027._moved(target))
        clocks = iter([now, *(earlier.astimezone(s.JST).replace(hour=9, minute=m) + dt.timedelta(days=1) for m in (0, 5, 10))])
        last, breaks = next(clocks), []
        if fail:  # v34's scoring, then (at 09:00, the scheduler's second call) v35's, then v36's; the fourth run completes all
            breaks = [(below.bundle.stage_release, "scores", V33, STAGE), (below.bundle, "race_scores", STAGE, PLACE),
                      (bundle, "displayed", PLACE, TEXT)]
        for module, name, there, absent in breaks:
            with patch.object(module, name, side_effect=ValueError("TEXT_STAGE_BROKEN_ON_PURPOSE")):
                result = forecast.publish(day, collection, clock=lambda at=last: at, runs=runs)
            wrote = j3._saved_day(root, target)
            c.require(not result.get("races_written") and not wrote.get(absent)
                      and len(wrote[there]) == len(saved[r2027.OLD]), f"TEXT_STAGE_BROKEN_PARENT_LOST {name} {result}")
            last = next(clocks)
        result = forecast.publish(day, collection, clock=lambda: last, runs=runs)
        written, files = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
        c.require(result["races_written"] == len(saved[r2027.OLD]), f"TEXT_STAGE_REPLAY {result}")
        forecast.publish(day, collection, clock=lambda: last, runs=runs)
        c.require(r2027._digest_tree(root / target.isoformat()) == files, "TEXT_STAGE_SECOND_RUN_CHANGED_FILES")
        parent, child = r2027._horses(written[PLACE]), r2027._horses(written[TEXT])
        reads = r2027._reads(target, written[TEXT], later)
        c.require(child.keys() == parent.keys() and len(child) == len(saved[r2027.OLD])
                  and all(v["model_version"] == TEXT and v["horses"] == child[k] for k, v in reads.items()), "TEXT_STAGE_READS")
        shift, other = dict.fromkeys(formula.HEADS, 0.0), set(formula.HEADS)
        for race in child:
            for a, b in zip(child[race], parent[race], strict=True):
                c.require({k: v for k, v in a.items() if k not in other} == {k: v for k, v in b.items() if k not in other}, "TEXT_STAGE_HORSE")
                for h in formula.HEADS:
                    shift[h] = max(shift[h], abs(a[h] - b[h]))
        folder = root / target.isoformat() / TEXT
        applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
        notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "text").glob("*.json"))}
        kept = {race for race, a in applied.items() if a["reason"]}
        c.require((child == parent) == zero and applied.keys() == notes.keys() == child.keys()
                  and all(child[race] == parent[race] for race in kept) and bool(kept) == late, "TEXT_STAGE_VALUES")
        proof = [json.loads(p.read_text())["text_stage"] for p in (folder / "inputs").glob("*.json")]
        horses = [h for n in notes.values() for h in n["horses"]]
        out = {
            "mode": mode, "day": day.isoformat(), "target": target.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, "late": late,
            "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
            "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())},
            "saved": {m: c.digest(r2027._horses(f)) for m, f in sorted(saved.items())},
            "race_values": {race: c.digest(h) for race, h in child.items()}, "races_without_comments": sorted(kept),
            "max_change": shift, "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()),
            "runners": len(horses), "runners_with_text": sum(bool(h["runs"]) for h in horses),
            "newest_run_used": max((max(h["runs"]) for h in horses if h["runs"]), default=None),
            "weekly_files": sorted(f["day"] for f in proof[0]["weekly_files"]), "missing_days": proof[0]["missing_days"],
            "hidden_days": sorted(d.isoformat() for d in away),
        }
        stop_day = target + dt.timedelta(days=1)
        for what, model in (("text", PLACE), ("place", STAGE)):
            _stop(what, stop_day, later)
            c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                      and s.release_for(ROOT, target, now=later)["model_version"] == TEXT, "TEXT_STAGE_STOP")
        for path in (s.text_stage_path, s.place_stage_path):
            path(ROOT, stop_day, "stop").unlink()
        _stop("stage" if mode == "december" else "extension", stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (V33 if mode == "december" else s.TURF_CLOCK_PROFILE_MODEL)
                  and s.release_for(ROOT, target, now=later)["model_version"] == TEXT, "TEXT_STAGE_STOP_ALL")
        return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = r2027.REQUIRED | {("december", "2026-12-20", "late")}
KNOWN = ROOT / "artifacts/stable-place-stage/postdeploy-v1"  # the same days by the production files with v35


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v35 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail", "late") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "TEXT_STAGE_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), "TEXT_STAGE_REPLAYS_MISSING")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == {p: c.file_sha(ROOT / p) for p in bundle.CODE}, "TEXT_STAGE_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{'shifted' if mode == 'shifted' else 'december'}-{day}.json"), "report_sha")["values"]
        shared = [m for m in report["values"] if m in known]
        c.require({PLACE, STAGE, V33, s.OBSTACLE_FIELD_MODEL} <= set(shared)
                  and all(report["values"][m] == known[m] for m in shared), f"TEXT_STAGE_V35_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(shared)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        kept = set(report["races_without_comments"])
        c.require(flag == "zero" or all(v == plain[race] for race, v in report["race_values"].items() if race not in kept),
                  f"TEXT_STAGE_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v35's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(staged.with_name(staged.name + "-rehearsal") if mode == "extension" else staged)


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "TEXT_STAGE_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{TEXT}/*/active.json")), "TEXT_STAGE_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v36 from `effective`, and from 2027-01-01 on the extension's v35. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "TEXT_STAGE_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "TEXT_STAGE_EFFECTIVE_DATE")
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
    for flag in ("mutate", "zero", "fail", "late"):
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
    a.add_argument("what", choices=("text", "place", "stage", "extension"))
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
            out |= {"rehearsal": stage(args.output.resolve().with_name(args.output.name + "-rehearsal"), fitted=args.fitted, v35=STAGED_V35.with_name(STAGED_V35.name + "-rehearsal"))}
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
        c.require(not args.output.exists(), "TEXT_STAGE_OUTPUT_EXISTS")
        source = args.staged.resolve()
        if args.mode == "extension":
            source = source.with_name(source.name + "-rehearsal")
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail, late=args.late)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"),
                immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
