"""平地 v42(v40 の上に、深く読んだ過去走の点数)の、材料・照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23・specs/239)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- rebuild:2007 年からの全部の走りの中身(流れ・馬体重・位置取り)を、保存済みの生ファイルから本番の関数で作り直す(1999 年からの平均のもとも)。
- material:過去走の表(2026-11-08 まで)・平均のもと・予測の表・固定した係数と木と目盛り・確認の報告書を 1 つの置き場にまとめる。
- check:本番の関数が、合格した確認(deep_confirm)と同じ表・点数・値を出すか。これからの作り方(v33 の予測・2026 年の短評入り)でも悪くならないか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は v40 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v40 の再生の上に重ねる)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_run_reading.release stage --material ... --output artifacts/stable-run-reading/staging-v1
    live/.venv/bin/python -m scripts.stable_run_reading.release replay december 2026-12-20 --staged ... --output ...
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
from concurrent.futures import ProcessPoolExecutor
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
from scripts.stable_run_pool import release as below
from scripts.stable_run_pool import runs
from scripts.stable_text_stage import formula

from . import bundle, reading, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_RUN_READING_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
READING, RUNS, CARRY, TEXT = bundle.MODEL, bundle.PARENT_MODEL, bundle.CARRY_MODEL, bundle.UNDER_MODEL
STUDY = ROOT / "artifacts/stable-base2007/run-deep"
PROTOCOL = ROOT / "docs/validation-ledger/run-deep-confirm-2012-2018-2026.json"
MATERIAL_V40 = ROOT / "artifacts/stable-run-pool/material-v1"
STAGED_V40 = ROOT / "artifacts/stable-run-pool/staging-v1"
WORDS = ROOT / "artifacts/stable-base2007/skb-text/confirm/runs.parquet"  # the comments with those of 2026 (the study's own end in 2025)
SRB = ROOT / "artifacts/jrdb/SRB"
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- every run again from the raw files
def _ran(day):
    text = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    srb = max((SRB / day).glob("SRB*.txt"), key=lambda q: q.stat().st_mtime)
    return reading.runners(below._raw("SED", text), srb.read_bytes(), dt.date.fromisoformat(text))


def rebuild(output, *, workers=5):
    """The stored contents (without the comments) of every run in v40's table, and the cells after the last day."""
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_READING_OUTPUT_EXISTS")
    table = pd.read_parquet(MATERIAL_V40 / bundle.RUNS_FILE)
    days = sorted(p.name for p in (below.RAW / "SED").iterdir() if p.name.isdigit() and p.name <= table.day.max().strftime("%Y%m%d"))
    cells = pd.DataFrame({k: pd.Series(dtype=t) for k, t in zip(reading.CELLS, ("object", "int64", *["float64"] * 5), strict=True)})
    own, made = dict(tuple(table.groupby(table.day.dt.strftime("%Y%m%d")))), []
    with ProcessPoolExecutor(workers) as pool:
        for day, ran in zip(days, pool.map(_ran, days, chunksize=20), strict=True):
            if day in own:
                t, cells = reading.one_day(own.pop(day).reset_index(drop=True), ran, None, cells)
                made.append(t)
            else:
                cells = reading.flow(ran, cells)[1]
    c.require(not own, "RUN_READING_REBUILD_DAYS")
    store = ArtifactStore(output)
    _parquet(store, bundle.RUNS_FILE, pd.concat(made, ignore_index=True))
    _parquet(store, bundle.CELLS_FILE, cells)
    return {"days": len(days), "runs": sum(map(len, made)), "cells": len(cells)}


def _parquet(store, name, table):
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    store.write_bytes(name, buffer.getvalue())


# ---------------------------------------------------------------- the bundle's material
def _study():
    """(foundation rows, the study's own table of runs, the same with the comments of 2026)."""
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_deep as D

    data, rows_sha = P.frame()
    table = D.table(data)
    with patch.dict(D.SOURCES, {"words": WORDS}):
        full = D.table(data)
    return data, table, full, rows_sha


def _typed(table):
    return reading.typed(table.astype({"level": float}))


def _fixed():
    protocol = c.sealed(c.read(PROTOCOL), "protocol_sha")
    fixed = STUDY / "fixed"
    c.require(protocol["arm"] == "both" and all(c.file_sha(fixed / n) == protocol["files"][f"{fixed.relative_to(ROOT)}/{n}"]
                                                for n in ("fixed.json", "win.txt", "place.txt")), "RUN_READING_PROTOCOL")
    return c.read(fixed / "fixed.json"), {"win": fixed / "win.txt", "top3": fixed / "place.txt"}


def _raw_contents(data, table):
    """The study's new contents before scaling: n x RUNS x NEW (missing where there is no run), and the tensors it made of them."""
    from scripts.stable_base2007 import run_deep as D

    i, there = D.at(data, table)
    cut = pd.to_datetime(data.race_date).to_numpy().astype("datetime64[D]").astype(int) - runs.LAG_DAYS
    raw = np.concatenate([table[D.OWN].to_numpy(float)[i], D.rivals(table, i, there, cut)], axis=2)
    raw[~there] = np.nan
    return raw


def _scale(data, table):
    from scripts.stable_base2007 import run_deep as D

    c.require([*D.OWN, *D.RIVALS] == reading.NEW and D.TODAY == reading.TODAY and D.SHRINK == reading.SHRINK, "RUN_READING_ITEMS")
    raw = _raw_contents(data, table).reshape(-1, len(reading.NEW))
    mean, sd = np.nanmean(raw, 0), np.nanstd(raw, 0)
    with np.load(D.HOME / "contents.npz") as z:
        made = np.clip((raw - mean) / sd, -runs.CLIP, runs.CLIP)
        c.require(np.array_equal(np.where(np.isfinite(made), made, 0).astype("float32"), z["value"].reshape(raw.shape)), "RUN_READING_SCALE")
    old = c.read(MATERIAL_V40 / bundle.MODEL_FILE)["scale"]
    return old | {k: {"off": 0.0, "unit": 1.0, "mean": float(m), "sd": float(v)} for k, m, v in zip(reading.NEW, mean, sd, strict=True)}


def _same(a, b, names, where):
    for k in names:
        x, y = a[k].to_numpy(float), b[k].to_numpy(float)
        same = np.isclose(x, y, rtol=0, atol=1e-9, equal_nan=True)
        c.require(same.all(), f"RUN_READING_{where} {k} {int((~same).sum())}")


def material(output, *, rebuilt):
    output, rebuilt = Path(output).resolve(), Path(rebuilt).resolve()
    c.require(not output.exists(), "RUN_READING_OUTPUT_EXISTS")
    from scripts.stable_base2007 import run_deep as D

    data, study, full, rows_sha = _study()
    v40, again = pd.read_parquet(MATERIAL_V40 / bundle.RUNS_FILE), pd.read_parquet(rebuilt / bundle.RUNS_FILE)
    want = _typed(full)
    c.require(v40.iloc[:len(want)].equals(want[runs.FIELDS]), "RUN_READING_V40_TABLE")
    key = ["race_id", "horse_id"]
    again = v40[key].merge(again, on=key, how="left", validate="one_to_one")
    own = [k for k in reading.STORED if k not in reading.WORDS]
    _same(again.iloc[:len(want)], want, own, "REBUILT")
    later = again.iloc[len(want):].drop(columns=reading.WORDS)
    said = pd.read_parquet(WORDS)
    said = said.loc[said.day.gt(want.day.max())].reset_index(drop=True)
    said = pd.concat([said[key].astype(str), D.K.item_values(said)[reading.WORDS]], axis=1)
    table = reading.typed(pd.concat([want, later.merge(said, on=key, how="left", validate="one_to_one")], ignore_index=True))
    c.require(len(table) == len(v40) and table[runs.FIELDS].equals(v40), "RUN_READING_TABLE")
    fixed, trees = _fixed()
    store = ArtifactStore(output)
    for k, path in trees.items():
        store.write_bytes(bundle.TREES[k], path.read_bytes())
    store.write_json(bundle.MODEL_FILE, {"weights": {"win": fixed["coefficients"]["win"], "top3": fixed["coefficients"]["place"]},
                                         "scale": _scale(data, study), "trees": {k: c.file_sha(path) for k, path in trees.items()}})
    _parquet(store, bundle.RUNS_FILE, table)
    store.write_bytes(bundle.CELLS_FILE, (rebuilt / bundle.CELLS_FILE).read_bytes())
    store.write_bytes(bundle.PREDICTED_FILE, (MATERIAL_V40 / bundle.PREDICTED_FILE).read_bytes())
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    old = c.sealed(c.read(MATERIAL_V40 / "material.json"), "material_sha")
    record = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "runs": len(table), "runs_through": str(table.day.max().date()),
        "rows_receipt_sha": rows_sha, "forecasts_through": old["forecasts_through"], "protocol_file_sha": c.file_sha(PROTOCOL),
        "v40_material_sha": old["material_sha"], "comments_file_sha": c.file_sha(WORDS),
    }, "material_sha")
    store.write_json("material.json", record)
    return {k: record[k] for k in ("runs", "runs_through", "forecasts_through", "material_sha")} | {"model_sha": record["files"][bundle.MODEL_FILE]}


# ---------------------------------------------------------------- the confirmed values against the bundle
def check(output, *, folder, days=24):
    import zipfile

    from scripts.stable_base2007 import carry_confirm as K
    from scripts.stable_base2007 import carry_measure as CM
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import market_carry as MC
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import pool_measure as PM
    from scripts.stable_base2007 import run_deep as D
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import skb_text as SK
    from scripts.stable_base2007 import weight_confirm as W

    folder, model = Path(folder), c.read(Path(folder) / bundle.MODEL_FILE)
    c.require(c.file_sha(folder / bundle.MODEL_FILE) == bundle.MODEL_SHA, "RUN_READING_CHECK_MODEL")
    boosters = {k: bundle.lgb.Booster(model_file=str(folder / bundle.TREES[k])) for k in reading.KINDS}
    data, _, full, _ = _study()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    body, _ = _fixed()
    tensors, x = PM.material(data, "pool")
    v40 = {k: np.asarray(w) for k, w in c.read(MATERIAL_V40 / bundle.MODEL_FILE)["weights"].items()}
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k] for k in ("value", "known", "today"))
    confirmed = DC.scored(body, DC.FIXED, x, tensors, new)
    # the same, with the comments of 2026 and with the gap and the residual from v33's own forecasts (2024-01 on), as from now on
    registered, _ = R.tape()
    tape = registered.loc[registered.track.ne("obstacle")].reset_index(drop=True)
    v33, at = data.copy(), pd.Index(R._key(tape)).get_indexer(R._key(data))
    for head in ("win_probability", "top3_probability"):
        v33.loc[at >= 0, head] = tape[f"new_{head}"].to_numpy(float)[at[at >= 0]]
    swapped = full.drop(columns=["gap", "residual"]).merge(v33[["race_id", "horse_id"]].astype(str).assign(
        gap=MC.gap(v33, MC.prices(v33)), residual=v33.top3.to_numpy(float) - v33.top3_probability.to_numpy(float)),
        on=["race_id", "horse_id"], how="left", validate="one_to_one").sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    x33, units = CM.extra(v33, "direct").fillna(0).to_numpy(float), [model["scale"][k] for k in reading.NEW]

    def scores(table, columns, frame):
        """The study's own functions on another table, in the bundle's units."""
        raw = _raw_contents(frame, table)
        value = np.clip((raw - [u["mean"] for u in units]) / [u["sd"] for u in units], -runs.CLIP, runs.CLIP)
        known = np.isfinite(value)
        t = below._fixed_scale(study, frame, table, {k: model["scale"][k] for k in runs.ITEMS})
        return DC.scored(body, DC.FIXED, columns, t, (np.where(known, value, 0).astype("float32"), known, new[2])), t

    pooled = {"study": (confirmed, tensors, x), "comments": (*scores(full, x, data), x), "v33": (*scores(swapped, x33, v33), x33)}
    # serving's functions on days spread over the years: the scores, and the comments of finished days from the raw files
    text_days, table = data.race_date.astype(str).str[:10], pd.read_parquet(folder / bundle.RUNS_FILE)
    every = sorted(text_days.unique())
    chosen = [every[i] for i in np.linspace(60, len(every) - 1, days).astype(int)]
    c.require(table.iloc[:len(full)].equals(_typed(full)), "RUN_READING_CHECK_TABLE")
    followers, gap, races, moved = reading.Followers(table), 0.0, 0, 0
    for day in chosen:
        own, date = data.loc[text_days.eq(day)], dt.date.fromisoformat(day)
        facts = own[["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id")})
        past = followers.past(set(facts.horse_id), date)
        for _, g in facts.groupby("race_id", sort=False):
            race = {"track_code": int(g.track_code.iloc[0]), "distance": float(g.distance.iloc[0]), "venue": g.race_id.iloc[0][4:6],
                    "level": float(g.idm.astype(float).mean()), "size": len(g)}
            added, trees, _ = reading.race_scores(g[["horse_id", "jockey_id"]].reset_index(drop=True), race, date, past, model, boosters)
            rows = data.index.get_indexer(g.index)
            for i, k in enumerate(reading.KINDS):
                diff = np.abs(added[k] + trees[k] + x[rows] @ np.asarray(model["weights"][k][:runs.CARRY]) - pooled["comments"][0][rows, i])
                gap, moved = max(gap, float(diff[diff < 1e-4].max(initial=0))), moved + int((diff >= 1e-4).sum())
            races += 1
    packs, said = SK.packs(), 0
    for day in (d for d in chosen if d < "2026"):
        date = dt.date.fromisoformat(day)
        with zipfile.ZipFile(packs[date.year][1]) as z:
            name = next(n for n in z.namelist() if n.endswith(f"{date:%y%m%d}.txt"))
            made = reading.words(z.read(name), date)
        both = table.loc[table.day.eq(pd.Timestamp(day)), ["race_id", "horse_id", *reading.WORDS]].merge(
            made, on=["race_id", "horse_id"], how="left", suffixes=("", "_again"), validate="one_to_one")
        _same(both.rename(columns={f"{k}_again": k for k in reading.WORDS} | {k: f"{k}_study" for k in reading.WORDS}), both, reading.WORDS, f"WORDS {day}")
        said += len(both)
    c.require(gap < 1e-4 and moved <= 0.002 * races * 2 * 14, f"RUN_READING_CHECK_SCORE {gap} {moved}")
    # the values of both confirmed periods, and on top of the body-weight form
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    key, values = pd.Index(R._key(data)), {}
    for name, rows, prefix, halves, homes in (
            ("old", data.loc[data.half.isin(K.OLD)], "", K.OLD, {"base": T.HOME / "old", "weight": W.HOME / W.ARM}),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(K.RECENT)], "new_", K.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM})):
        rows = rows.reset_index(drop=True)
        under = F.values(rows, prefix, halves, homes, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
        own, race = key.get_indexer(R._key(rows)), rows.race_id.to_numpy()
        for arm, start in under.items():
            for source, (score, t, columns) in (pooled if name == "recent" else {"study": pooled["study"]}).items():
                parent = below._apply(start, start, race, {k: columns[own] @ np.asarray(w) for k, w in below.bundle.carry.WEIGHTS.items()})[0]
                old = {k: columns[own] @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], tuple(z[own] for z in t)) for k, w in v40.items()}
                parent = below._apply(start, parent, race, old)[0]
                out, kept, _ = below._apply(start, parent, race, dict(zip(reading.KINDS, score[own].T, strict=True)))
                label = f"{name}:{arm}:{source}"
                values[label] = {"races": int(pd.unique(race).size), "races_kept_as_v40": int(pd.unique(race[kept]).size),
                                 "loss": P.brief(P.compare(rows, parent, out)[0])}
    value = c.seal({"days": chosen, "races": races, "score_gap": gap, "scores_on_another_branch": moved, "comment_rows": said, "values": values,
                    "code": bundle._code_sha()}, "report_sha")
    c.require(all(v["races_kept_as_v40"] < 0.05 * v["races"] for v in values.values()), f"RUN_READING_CHECK {values}")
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
        c.require((s.RUN_READING_MODEL, s.RUN_POOL_MODEL) == (READING, RUNS), "RUN_READING_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "RUN_YEARS_MODEL")):  # v44's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "RUN_READING_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, material, v40=STAGED_V40):
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_READING_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / READING, material=material, parent=c.sealed(c.read(Path(v40) / half / RUNS / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v40 record it names must be the one that serves that day."""
    folder = s.run_reading_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / READING, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.run_reading_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == RUNS and parent["release_sha"] == record["parent_release_sha"], "RUN_READING_V40")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "RUN_READING_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `reading`: back to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "RUN_READING_STOP_DATE")
    out, active, stop = [], s.run_reading_path(ROOT, day, "active"), s.run_reading_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "reading":
        out += below._stop(what, day, now)
    c.require(out, "RUN_READING_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def _even(half, use):
    """A bundle that reads the runs exactly as v40 does (its coefficients, nothing for the new items, no trees): then v42 must be v40
    (up to the rounding of one matrix product, 1e-12)."""
    folder, heads = use / half / READING, runs.HEADS
    model, v40 = c.read(folder / bundle.MODEL_FILE), c.read(Path(STAGED_V40) / half / RUNS / bundle.pool.MODEL_FILE)
    first, size = runs.CARRY + heads * (len(runs.CONTEXT) + 1), len(runs.ITEMS)
    model["weights"] = {k: [*w[:first], *(x for h in range(heads) for x in (*w[first + h * size:first + (h + 1) * size], *[0.0] * len(reading.NEW)))]
                        for k, w in v40["weights"].items()}
    model["trees"] = dict.fromkeys(reading.KINDS)
    (folder / bundle.MODEL_FILE).write_text(json.dumps(model))
    record = c.read(folder / "manifest.json")
    record["files"][bundle.MODEL_FILE] = c.file_sha(folder / bundle.MODEL_FILE)
    (folder / "manifest.json").write_text(json.dumps(c.seal(record, "release_sha")))
    return record["files"][bundle.MODEL_FILE]


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v40's own replay in its disposable folder, then the same morning with v42 on top in another copy of it.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v40 = _beside(STAGED_V40) if mode == "extension" else STAGED_V40
    recent, plain = reading.recent, runs.recent

    def publish(asked, collection, *, clock, runs=None, **kwargs):
        seen.update(asked=asked, collection=collection, now=clock(), runs=runs, kwargs=kwargs)
        return seen["original"](asked, collection, clock=clock, runs=runs, **kwargs)

    def on_top(target, half, step, _):
        asked, collection, now, runs_, kwargs = (seen[k] for k in ("asked", "collection", "now", "runs", "kwargs"))
        first, below_root = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day, s.artifact_root(ROOT)
        reference, files = j3._saved_day(below_root, target), r2027._digest_tree(below_root / target.isoformat())

        def run(at=now):
            return seen["original"](asked, collection, clock=lambda: at, runs=runs_, **kwargs)

        def moved(root, after, until, cutoff, predicted, cells):
            with patch.object(runs, "recent", plain):  # v40's own reading is shifted by its replay: here the shift is made once
                table, missing, read = recent(root, after, until - step, cutoff - step, predicted, cells)
            return table.assign(day=pd.to_datetime(table.day) + step), {d + step: m for d, m in missing.items()}, read

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(below_root, root, ignore=lambda path, names: [n for n in names if Path(path) == below_root and n.startswith("20")])
            for path in root.glob(f"releases/{READING}/*/active.json"):
                path.unlink()  # the live record, once v42 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            use = staged
            if zero:
                use = Path(tmp).resolve() / "zero"
                shutil.copytree(staged / half / READING, use / half / READING)
                stack.enter_context(patch.object(bundle, "MODEL_SHA", _even(half, use)))
            _activate(use, half, first, now - dt.timedelta(days=1))
            if mode == "shifted":
                stack.enter_context(patch.object(reading, "recent", moved))
            last = now
            if fail:  # v40's step, then (at 09:00, the scheduler's second call) v42's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.pool, "race_note", CARRY, RUNS), (bundle, "race_note", RUNS, READING)):
                    with patch.object(module, name, side_effect=ValueError("RUN_READING_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[RUNS]),
                              f"RUN_READING_BROKEN_PARENT_LOST {name} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[RUNS]), f"RUN_READING_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "RUN_READING_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "RUN_READING_REPLAY_TOUCHED_V40")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext),
              patch.object(below, "tree", lambda: "patched")):  # its shifted day already shows only what had arrived by KNOWN_AT
            below.replay(mode, day, v40, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v42 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[RUNS]), r2027._horses(written[READING])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {READING},
              "RUN_READING_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[READING], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == READING and v["horses"] == child[k] for k, v in reads.items()), "RUN_READING_READS")
    shift, others, first = {h: [] for h in formula.HEADS}, set(formula.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[formula.HEADS[0]] <= a[formula.HEADS[1]] <= a[formula.HEADS[2]], "RUN_READING_HORSE")
            for h in formula.HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[formula.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / READING
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "past").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most <= 1e-12 if zero else most > 1e-3, f"RUN_READING_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and not any(a["reason"] for a in applied.values()), "RUN_READING_RECORDS")
    proof = [json.loads(p.read_text())["run_reading_stage"] for p in (folder / "inputs").glob("*.json")]
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "runners_with_a_run": sum(bool(h["runs"]) for h in horses), "runs_per_runner": float(np.mean([len(h["runs"]) for h in horses])),
        "newest_run_used": max(max(h["runs"]) for h in horses if h["runs"]),
        "past_days": [(d["day"], d["forecast"], d["races"], d["runs"]) for d in proof[0]["past_days"]],
        "flow_and_comments": [(d["day"], d["flow"], bool(d["comments_sha256"])) for d in proof[0]["past_days"]], "missing_days": proof[0]["missing_days"],
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("reading", RUNS), ("runs", CARRY), ("carry", TEXT)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == READING, "RUN_READING_STOP")
    for path in (s.run_reading_path, s.run_pool_path, s.carry_stage_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (below.below.V33 if mode == "december" else below.below.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == READING, "RUN_READING_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN = ROOT / "artifacts/stable-run-pool/replay-v1"  # the same days with v40 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v40's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v40 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "RUN_READING_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"RUN_READING_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "RUN_READING_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"RUN_READING_V40_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"RUN_READING_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "RUN_READING_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{READING}/*/active.json")), "RUN_READING_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v42 from `effective`, and from 2027-01-01 on the extension's v40. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "RUN_READING_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "RUN_READING_EFFECTIVE_DATE")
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
    sub.add_parser("rebuild").add_argument("--output", type=Path, required=True)
    for name, need in (("material", "rebuilt"), ("check", "folder"), ("stage", "material")):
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
    a.add_argument("what", choices=("reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "rebuild":
        out = rebuild(args.output)
    elif args.action == "material":
        out = material(args.output, rebuilt=args.rebuilt)
    elif args.action == "check":
        out = check(args.output, folder=args.folder)
    elif args.action == "stage":
        out = stage(args.output, material=args.material)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), material=args.material, v40=_beside(STAGED_V40))}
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
        c.require(not args.output.exists(), "RUN_READING_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
