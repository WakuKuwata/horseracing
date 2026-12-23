"""平地 v40(v38 の上に、過去走 8 走の点数)の、材料・照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23・specs/238)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- forecasts:v33 が本番に入る前の開催日の予測を、236 の道具で作り直す(236 の値と同じことを確かめ、3 着以内の確率も残す)。
- material:過去走の表(2026-11-08 まで)・その予測の表・固定した係数と目盛り・確認の報告書を 1 つの置き場にまとめる。
- check:本番の関数が、合格した確認(pool_confirm)と同じ表・点数・値を出すか。食い違いと残差を v33 の予測から作っても悪くならないか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は本番の v38 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v38 の再生の上に重ねる)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_run_pool.release stage --material ... --output artifacts/stable-run-pool/staging-v1
    live/.venv/bin/python -m scripts.stable_run_pool.release replay december 2026-12-20 --staged ... --output ...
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
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import candidate_sources
from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_carry_stage import release as below
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_text_stage import formula

from . import bundle, runs, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_RUN_POOL_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
RUNS, CARRY, TEXT = bundle.MODEL, bundle.PARENT_MODEL, bundle.UNDER_MODEL
STUDY = ROOT / "artifacts/stable-base2007/run-pool"
PROTOCOL = ROOT / "docs/validation-ledger/run-pool-confirm-2012-2018-2026.json"
STAGED_V38 = ROOT / "artifacts/stable-carry-stage/staging-v1"
BACKFILLED = ROOT / "artifacts/stable-carry-stage/backfill-v1"
RAW = ROOT / "artifacts/roi_loop/timed/raw"
LATER_DAYS = ("2026-11-07", "2026-11-08")  # results without a forecast of ours; the study's own table ends on 11-01
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- the forecasts of the days before v33 was in service
def forecasts(day, output):
    """236's own regeneration again; it must give 236's values, and here the top-3 probability is kept too."""
    seen, real = [], r2027._horses
    with patch.object(r2027, "_horses", lambda v: seen.append(v) or real(v)), tempfile.TemporaryDirectory() as tmp:
        below.backfill(day, Path(tmp).resolve())
        new = c.read(Path(tmp).resolve() / f"{day}.json")
    old = c.sealed(c.read(BACKFILLED / f"{day}.json"), "backfill_sha")
    c.require(new["horses_sha"] == old["horses_sha"], "RUN_POOL_BACKFILL_DIFFERS")
    rows = [{"race_id": r, **{k: h[k] for k in runs.PREDICTED[2:]}} for r, v in sorted(seen[-1].items()) for h in v["horses"]]
    c.write(Path(output).resolve() / f"{day}.json", c.seal({"day": day.isoformat(), "model": old["model"], "horses_sha": old["horses_sha"],
                                                           "carry_backfill_sha": old["backfill_sha"], "rows": rows}, "backfill_sha"), immutable=True)
    return {"day": day.isoformat(), "model": old["model"], "rows": len(rows)}


# ---------------------------------------------------------------- the bundle's material
def _raw(kind, day):
    return max((RAW / kind / day.replace("-", "")).glob(f"{kind}*.txt"), key=lambda q: q.stat().st_mtime).read_bytes()


def _study_runs():
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_pool as study

    data, rows_sha = P.frame()
    table = study.runs(data)
    return data, table, runs.typed(table.astype({"level": float})), rows_sha


def _scale(table):
    """The study's own units: idm less 45, the five indices by 10, then the mean and the spread of every run."""
    out = {}
    for item in runs.ITEMS:
        off, unit = 45.0 if item == "idm" else 0.0, 10.0 if item in ("idm", "soten", "ten", "agari", "pace") else 1.0
        v = (table[item].to_numpy(float) - off) / unit
        out[item] = {"off": off, "unit": unit, "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))}
    return out


def _coefficients():
    fixed = c.sealed(c.read(PROTOCOL), "protocol_sha")
    c.require(fixed["arm"] == "pool", "RUN_POOL_PROTOCOL")
    return {"win": fixed["coefficients"]["win"], "top3": fixed["coefficients"]["place"]}


def material(output, *, backfilled):
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_POOL_OUTPUT_EXISTS")
    _, _, table, rows_sha = _study_runs()
    model = {"weights": _coefficients(), "scale": _scale(table)}
    for d in LATER_DAYS:
        day = dt.date.fromisoformat(d)
        c.require(table.day.max() < pd.Timestamp(day), "RUN_POOL_LATER_DAYS")
        table = pd.concat([table, runs.one_day(day, runs.results(_raw("SED", d), day), runs.cards(_raw("KYI", d), day), None)], ignore_index=True)
    made = [c.sealed(c.read(Path(backfilled) / f"{d}.json"), "backfill_sha") for d in below.OLD_DAYS + below.NEW_DAYS]
    predicted = pd.concat([pd.DataFrame(m["rows"]).assign(day=pd.Timestamp(m["day"])) for m in made], ignore_index=True)[runs.PREDICTED]
    store = ArtifactStore(output)
    for name, t in ((bundle.RUNS_FILE, runs.typed(table)), (bundle.PREDICTED_FILE, predicted)):
        buffer = io.BytesIO()
        t.to_parquet(buffer, index=False)
        store.write_bytes(name, buffer.getvalue())
    store.write_json(bundle.MODEL_FILE, model)
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    record = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "runs": len(table), "runs_through": str(table.day.max().date()),
        "rows_receipt_sha": rows_sha, "forecasts_through": str(predicted.day.max().date()), "protocol_file_sha": c.file_sha(PROTOCOL),
        "forecasts": {m["day"]: {k: m[k] for k in ("model", "horses_sha", "backfill_sha")} for m in made},
    }, "material_sha")
    store.write_json("material.json", record)
    return {k: record[k] for k in ("runs", "runs_through", "forecasts_through", "material_sha")} | {"model_sha": record["files"][bundle.MODEL_FILE]}


# ---------------------------------------------------------------- the confirmed values against the bundle
def _apply(under, parent, race, score):
    """Serving's rule on many races: `under` moved by the score, `parent` where the order would break."""
    out, stats = formula.apply(pd.DataFrame(under, columns=list(formula.HEADS)).assign(race_id=race), score, 1.0)
    out = out.to_numpy()
    kept = pd.Series((out == under).all(axis=1)).groupby(race).transform("all").to_numpy()
    return np.where(kept[:, None], parent, out), kept, stats


def check(output, *, folder, days=24):
    from scripts.stable_base2007 import carry_confirm as K
    from scripts.stable_base2007 import carry_measure as CM
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import market_carry as MC
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import pool_measure as PM
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W

    folder, model = Path(folder), c.read(Path(folder) / bundle.MODEL_FILE)
    c.require(c.file_sha(folder / bundle.MODEL_FILE) == bundle.MODEL_SHA and model["weights"] == _coefficients(), "RUN_POOL_CHECK_MODEL")
    data, raw_table, want, _ = _study_runs()
    table = pd.read_parquet(folder / bundle.RUNS_FILE)
    c.require(table.iloc[:len(want)].equals(want), "RUN_POOL_CHECK_TABLE")
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    weights = {k: np.asarray(v) for k, v in model["weights"].items()}
    tensors, x = PM.material(data, "pool")
    pooled = {k: study.predict(w[runs.CARRY:], tensors) for k, w in weights.items()}
    # the finished days and the scores, as serving makes them, on days spread over the years
    text_days = data.race_date.astype(str).str[:10]
    every = sorted(d for d in text_days.unique())
    chosen = [every[i] for i in np.linspace(60, len(every) - 1, days).astype(int)]
    gap, races, same = 0.0, 0, {"rows": 0, "only_here": 0}
    for day in chosen:
        own, date = data.loc[text_days.eq(day)], dt.date.fromisoformat(day)
        facts = own[["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id")})
        near = table.loc[table.horse_id.isin(facts.horse_id)]
        for _, g in facts.groupby("race_id", sort=False):
            race = {"track_code": int(g.track_code.iloc[0]), "distance": float(g.distance.iloc[0]), "venue": g.race_id.iloc[0][4:6],
                    "level": float(g.idm.astype(float).mean()), "size": len(g)}
            mine, _ = runs.race_scores(g[["horse_id", "jockey_id"]].reset_index(drop=True), race, date, near, model)
            gap, races = max(gap, *(float(np.abs(mine[k] - pooled[k][data.index.get_indexer(g.index)]).max()) for k in mine)), races + 1
        p = own[["race_id", "horse_id", *runs.PREDICTED[3:]]].astype({"race_id": str, "horse_id": str})
        made = runs.one_day(date, runs.results(_raw("SED", day), date), runs.cards(_raw("KYI", day), date), p)
        both = made.merge(table.loc[table.day.eq(pd.Timestamp(day))], on=["race_id", "horse_id"], how="outer", suffixes=("", "_study"), indicator=True)
        c.require(both._merge.eq("both").all() and both.jockey_id.eq(both.jockey_id_study).all(), f"RUN_POOL_CHECK_DAY {day}")
        for k in runs.FIELDS[4:]:
            a, b = both[k].to_numpy(float), both[f"{k}_study"].to_numpy(float)
            c.require((np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True) | ((k == "level") & np.isnan(b))).all(), f"RUN_POOL_CHECK_DAY {day} {k}")
        same["rows"] += len(both)
        same["only_here"] += int((both.level.notna() & both.level_study.isna()).sum())  # the races the study's foundation had left out
    c.require(gap < 1e-4, f"RUN_POOL_CHECK_SCORE {gap}")
    # the same tables with the gap and the residual from v33's own forecasts, where there are any (2024-01 on), as from now on
    registered, _ = R.tape()
    tape = registered.loc[registered.track.ne("obstacle")].reset_index(drop=True)
    v33 = data.copy()
    at = pd.Index(R._key(tape)).get_indexer(R._key(data))
    there = at >= 0
    for head in ("win_probability", "top3_probability"):
        v33.loc[there, head] = tape[f"new_{head}"].to_numpy(float)[at[there]]
    swapped = raw_table.drop(columns=["gap", "residual"]).merge(v33[["race_id", "horse_id"]].astype(str).assign(
        gap=MC.gap(v33, MC.prices(v33)), residual=v33.top3.to_numpy(float) - v33.top3_probability.to_numpy(float)),
        on=["race_id", "horse_id"], how="left", validate="one_to_one")
    swapped = swapped.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    now = {k: study.predict(w[runs.CARRY:], _fixed_scale(study, v33, swapped, model["scale"])) for k, w in weights.items()}
    x33 = CM.extra(v33, "direct").fillna(0).to_numpy(float)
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
        for arm, base in under.items():
            for source, (cols, past) in {"study": (x, pooled), **({"v33": (x33, now)} if name == "recent" else {})}.items():
                parent = _apply(base, base, race, {k: cols[own] @ np.asarray(w) for k, w in bundle.carry.WEIGHTS.items()})[0]
                score = {k: cols[own] @ w[:runs.CARRY] + past[k][own] for k, w in weights.items()}
                out, kept, _ = _apply(base, parent, race, score)
                label = f"{name}:{arm}:{source}"
                values[label] = {"races": int(pd.unique(race).size), "races_kept_as_v38": int(pd.unique(race[kept]).size),
                                 "loss": P.brief(P.compare(rows, parent, out)[0])}
                if source == "study":
                    fixed = dict.fromkeys(halves, (weights["win"], weights["top3"]))
                    study_value = PM.add(rows, base, tuple(z[own] for z in tensors), x[own], fixed)
                    diff = np.abs(out - study_value)
                    other = pd.Series((diff > 1e-6).any(axis=1)).groupby(race).transform("any").to_numpy()
                    values[label] |= {"races_other_than_the_study": int(pd.unique(race[other & ~kept]).size), "max_gap": float(diff[~other].max())}
    value = c.seal({"days": chosen, "races": races, "score_gap": gap, "finished_days": same, "values": values, "code": bundle._code_sha()}, "report_sha")
    c.require(all(v["races_kept_as_v38"] + v.get("races_other_than_the_study", 0) < 0.03 * v["races"] for v in values.values()), f"RUN_POOL_CHECK {values}")
    c.write(Path(output), value, immutable=True)
    return value


def _fixed_scale(study, data, table, scale):
    """The study's tensors in the bundle's units (its own function takes the units from the table it is given)."""
    means, sds = (np.array([scale[i][k] for i in runs.ITEMS]) for k in ("mean", "sd"))
    with patch.object(study.np, "nanmean", lambda *a, **k: means), patch.object(study.np, "nanstd", lambda *a, **k: sds):
        return study.tensors(data, table)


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
        c.require((s.RUN_POOL_MODEL, s.CARRY_STAGE_MODEL) == (RUNS, CARRY), "RUN_POOL_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "RUN_READING_MODEL")):  # v42's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "RUN_POOL_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, material, v38=STAGED_V38):
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_POOL_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / RUNS, material=material, parent=c.sealed(c.read(Path(v38) / half / CARRY / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v38 record it names must be the one that serves that day."""
    folder = s.run_pool_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / RUNS, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.run_pool_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == CARRY and parent["release_sha"] == record["parent_release_sha"], "RUN_POOL_V38")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "RUN_POOL_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `runs`: back to v38. `carry`: to v36. `text`, `place`, `stage`: further down. `extension`: all of 2027-H1,
    the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "RUN_POOL_STOP_DATE")
    out, active, stop = [], s.run_pool_path(ROOT, day, "active"), s.run_pool_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what == "extension" and s.obstacle_index_path(ROOT, day, "active").exists() and not s.obstacle_index_path(ROOT, day, "stop").exists():
        from scripts.stable_obstacle_index import release as obstacle

        out.append(obstacle._stop(day, now))
    if what != "runs":
        out += below._stop(what, day, now)
    c.require(out, "RUN_POOL_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def _even(half, use):
    """A bundle whose past runs weigh nothing and whose gap columns weigh as in v38: then v40 must be v38
    (up to the rounding of one matrix product, 1e-12)."""
    folder = use / half / RUNS
    model = c.read(folder / bundle.MODEL_FILE)
    model["weights"] = {k: [*w, *[0.0] * (len(model["weights"][k]) - runs.CARRY)] for k, w in bundle.carry.WEIGHTS.items()}
    (folder / bundle.MODEL_FILE).write_text(json.dumps(model))
    record = c.read(folder / "manifest.json")
    record["files"][bundle.MODEL_FILE] = c.file_sha(folder / bundle.MODEL_FILE)
    (folder / "manifest.json").write_text(json.dumps(c.seal(record, "release_sha")))
    return record["files"][bundle.MODEL_FILE]


@contextlib.contextmanager
def _as_kept():
    """The shifted day lies in the future, so it reads whatever has arrived by now. Show it only what had arrived when the
    replays it is compared with were made (KNOWN): the 12-20 card came into the archive half an hour later."""
    everything = candidate_sources.archive_members

    def then(*args, **kwargs):
        for record, members in everything(*args, **kwargs):
            yield record, tuple(m for m in members if dt.datetime.fromisoformat(m.available_at) <= KNOWN_AT)

    with patch.object(candidate_sources, "archive_members", then):
        yield


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v38's own replay in its disposable folder, then the same morning with v40 on top in another copy of it.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v38 = _beside(STAGED_V38) if mode == "extension" else STAGED_V38
    recent = runs.recent

    def publish(asked, collection, *, clock, runs=None, **kwargs):
        seen.update(asked=asked, collection=collection, now=clock(), runs=runs, kwargs=kwargs)
        return seen["original"](asked, collection, clock=clock, runs=runs, **kwargs)

    def on_top(target, half, step, _):
        asked, collection, now, runs_, kwargs = (seen[k] for k in ("asked", "collection", "now", "runs", "kwargs"))
        first, below_root = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day, s.artifact_root(ROOT)
        reference, files = j3._saved_day(below_root, target), r2027._digest_tree(below_root / target.isoformat())

        def run(at=now):
            return seen["original"](asked, collection, clock=lambda: at, runs=runs_, **kwargs)

        def moved(root, after, until, cutoff, predicted):
            table, missing, read = recent(root, after, until - step, cutoff - step, predicted)
            return table.assign(day=pd.to_datetime(table.day) + step), {d + step: m for d, m in missing.items()}, read

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(below_root, root, ignore=lambda path, names: [n for n in names if Path(path) == below_root and n.startswith("20")])
            for path in root.glob(f"releases/{RUNS}/*/active.json"):
                path.unlink()  # the live record, once v40 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            use = staged
            if zero:
                use = Path(tmp).resolve() / "zero"
                shutil.copytree(staged / half / RUNS, use / half / RUNS)
                stack.enter_context(patch.object(bundle, "MODEL_SHA", _even(half, use)))
            _activate(use, half, first, now - dt.timedelta(days=1))
            if mode == "shifted":
                stack.enter_context(patch.object(runs, "recent", moved))
            last = now
            if fail:  # v38's step, then (at 09:00, the scheduler's second call) v40's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.carry, "race_carry", TEXT, CARRY), (bundle, "race_note", CARRY, RUNS)):
                    with patch.object(module, name, side_effect=ValueError("RUN_POOL_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[CARRY]),
                              f"RUN_POOL_BROKEN_PARENT_LOST {name} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[CARRY]), f"RUN_POOL_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "RUN_POOL_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "RUN_POOL_REPLAY_TOUCHED_V38")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (_as_kept() if mode == "shifted" else contextlib.nullcontext(), patch.object(forecast, "publish", publish),
              patch.object(below, "wiring", contextlib.nullcontext), patch.object(below, "tree", lambda: "patched")):
            below.replay(mode, day, v38, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v40 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[CARRY]), r2027._horses(written[RUNS])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {RUNS},
              "RUN_POOL_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[RUNS], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == RUNS and v["horses"] == child[k] for k, v in reads.items()), "RUN_POOL_READS")
    shift, others, first = {h: [] for h in formula.HEADS}, set(formula.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[formula.HEADS[0]] <= a[formula.HEADS[1]] <= a[formula.HEADS[2]], "RUN_POOL_HORSE")
            for h in formula.HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[formula.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / RUNS
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "past").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most <= 1e-12 if zero else most > 1e-3, f"RUN_POOL_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and not any(a["reason"] for a in applied.values()), "RUN_POOL_RECORDS")
    if mode == "december":  # next week this day is read from the saved v33 files: the same rows as the bundle's own table
        table = pd.read_parquet(s.run_pool_path(ROOT, target, "manifest").parent / bundle.PREDICTED_FILE)
        own, read = (t[runs.PREDICTED[1:]].to_numpy() for t in (table.loc[table.day.eq(pd.Timestamp(target))], runs.recorded(ROOT, target, later)))
        c.require(len(own) == len(read) and set(map(tuple, own)) == set(map(tuple, read)), "RUN_POOL_SAVED_FORECASTS_DIFFER")
    proof = [json.loads(p.read_text())["run_pool_stage"] for p in (folder / "inputs").glob("*.json")]
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "runners_with_a_run": sum(bool(h["runs"]) for h in horses), "runs_per_runner": float(np.mean([len(h["runs"]) for h in horses])),
        "newest_run_used": max(max(h["runs"]) for h in horses if h["runs"]),
        "past_days": [(d["day"], d["forecast"], d["races"], d["runs"]) for d in proof[0]["past_days"]], "missing_days": proof[0]["missing_days"],
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("runs", CARRY), ("carry", TEXT)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == RUNS, "RUN_POOL_STOP")
    for path in (s.run_pool_path, s.carry_stage_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (below.V33 if mode == "december" else below.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == RUNS, "RUN_POOL_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN_AT = dt.datetime(2026, 12, 23, 10, 51, tzinfo=s.JST)
KNOWN = ROOT / "artifacts/stable-carry-stage/replay-v1"  # the same days with v38 on top; equal to production's files after the release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v38's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v38 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "RUN_POOL_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"RUN_POOL_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "RUN_POOL_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"RUN_POOL_V38_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"RUN_POOL_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "RUN_POOL_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{RUNS}/*/active.json")), "RUN_POOL_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v40 from `effective`, and from 2027-01-01 on the extension's v38. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "RUN_POOL_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "RUN_POOL_EFFECTIVE_DATE")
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
    a = sub.add_parser("forecasts")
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
    a.add_argument("what", choices=("runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "forecasts":
        out = forecasts(args.day, args.output)
    elif args.action == "material":
        out = material(args.output, backfilled=args.backfilled)
    elif args.action == "check":
        out = check(args.output, folder=args.folder)
    elif args.action == "stage":
        out = stage(args.output, material=args.material)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), material=args.material, v38=_beside(STAGED_V38))}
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
        c.require(not args.output.exists(), "RUN_POOL_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
