"""平地 v44(v42 の読み方を 2012 年から学び直した係数と木)の、材料・照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23・specs/241)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- material:確認の前に固定した係数と木・v42 と同じ目盛り・確認の報告書を 1 つの置き場にまとめる。
- check:本番の関数が、合格した確認(years_confirm)と同じ点数と値を出すか。本番の足し方・これからの作り方(v33 の予測)でも悪くならないか。
- patch / stage:配線のパッチと、2026 年後半・2027 年前半の一式。親は v42 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v42 の再生の上に重ねる)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_run_years.release stage --material ... --output artifacts/stable-run-years/staging-v1
    live/.venv/bin/python -m scripts.stable_run_years.release replay december 2026-12-20 --staged ... --output ...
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
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading
from scripts.stable_run_reading import release as below
from scripts.stable_text_stage import formula

from . import bundle, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_RUN_YEARS_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
YEARS, READING, RUNS, CARRY = bundle.MODEL, bundle.PARENT_MODEL, bundle.deep.PARENT_MODEL, bundle.CARRY_MODEL
STUDY = ROOT / "artifacts/stable-base2007/run-years"
PROTOCOL = ROOT / "docs/validation-ledger/run-years-confirm-2026.json"
MATERIAL_V42 = ROOT / "artifacts/stable-run-reading/material-v1"
STAGED_V42 = ROOT / "artifacts/stable-run-reading/staging-v1"
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- the bundle's material
def _fixed():
    protocol = c.sealed(c.read(PROTOCOL), "protocol_sha")
    fixed = STUDY / "fixed"
    c.require(all(c.file_sha(fixed / n) == protocol["files"][f"{fixed.relative_to(ROOT)}/{n}"] for n in ("fixed.json", "win.txt", "place.txt")),
              "RUN_YEARS_PROTOCOL")
    return c.read(fixed / "fixed.json"), {"win": fixed / "win.txt", "top3": fixed / "place.txt"}


def material(output):
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_YEARS_OUTPUT_EXISTS")
    old = c.sealed(c.read(MATERIAL_V42 / "material.json"), "material_sha")
    c.require(c.file_sha(MATERIAL_V42 / bundle.MODEL_FILE) == old["files"][bundle.MODEL_FILE] == bundle.deep.MODEL_SHA, "RUN_YEARS_V42_MATERIAL")
    (fixed, trees), store = _fixed(), ArtifactStore(output)
    for k, path in trees.items():
        store.write_bytes(bundle.TREES[k], path.read_bytes())
    store.write_json(bundle.MODEL_FILE, {  # learned on the study's tensors, whose scale v42's material has already been proved to carry
        "weights": {"win": fixed["coefficients"]["win"], "top3": fixed["coefficients"]["place"]},
        "scale": c.read(MATERIAL_V42 / bundle.MODEL_FILE)["scale"], "trees": {k: c.file_sha(path) for k, path in trees.items()}})
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    record = c.seal({"files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "protocol_file_sha": c.file_sha(PROTOCOL),
                     "v42_material_sha": old["material_sha"]}, "material_sha")
    store.write_json("material.json", record)
    return {"material_sha": record["material_sha"], "model_sha": record["files"][bundle.MODEL_FILE],
            "evidence_sha": c.read(output / bundle.EVIDENCE_FILE)["report_sha"]}


# ---------------------------------------------------------------- the confirmed values against the bundle
def _from_v33(data, rows, own, x, t):
    """(carry columns, tensors, scores) of `rows` as from now on: the gap and the residual of the runs since 2024 come from v33's own forecasts."""
    from scripts.stable_base2007 import carry_measure as CM
    from scripts.stable_base2007 import market_carry as MC
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R

    registered, _ = R.tape()
    tape = registered.loc[registered.track.ne("obstacle")].reset_index(drop=True)
    v33, at = data.copy(), pd.Index(R._key(tape)).get_indexer(R._key(data))
    for head in ("win_probability", "top3_probability"):
        v33.loc[at >= 0, head] = tape[f"new_{head}"].to_numpy(float)[at[at >= 0]]
    key = ["race_id", "horse_id"]
    table = pd.read_parquet(MATERIAL_V42 / bundle.deep.RUNS_FILE)
    table = table.loc[table.day.le(pd.to_datetime(data.race_date).max())].assign(strength=lambda q: q.level)
    table = table.drop(columns=["gap", "residual"]).merge(v33[key].astype(str).assign(
        gap=MC.gap(v33, MC.prices(v33)), residual=v33.top3.to_numpy(float) - v33.top3_probability.to_numpy(float)),
        on=key, how="left", validate="one_to_one").sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    i = pd.Index(R._key(data)).get_indexer(R._key(rows))
    frame, columns, scale = data.iloc[i].reset_index(drop=True), CM.extra(v33, "direct").fillna(0).to_numpy(float)[i], own["v42"][0]["scale"]
    units = [scale[k] for k in reading.NEW]
    value = np.clip((below._raw_contents(frame, table) - [u["mean"] for u in units]) / [u["sd"] for u in units], -runs.CLIP, runs.CLIP)
    known = np.isfinite(value)
    tensors = below.below._fixed_scale(study, frame, table, {k: scale[k] for k in runs.ITEMS})
    c.require(all(a.shape == b.shape for a, b in zip(tensors, t, strict=True)), "RUN_YEARS_CHECK_V33")
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import run_deep as D
    from scripts.stable_base2007 import years_confirm as Y

    with np.load(D.HOME / "contents.npz") as z:
        new = np.where(known, value, 0).astype("float32"), known, z["today"][i]
    return columns, tensors, {n: DC.scored(json.loads((home / "fixed.json").read_text()), home, columns, tensors, new)
                              for n, home in (("v44", Y.FIXED), ("v42", DC.FIXED))}


def check(output, *, folder, days=24):
    """Serving's functions against the study's: the scores on days spread over the years, then the confirmed values as serving makes them."""
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_deep as D
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import years_confirm as Y

    c.require(not Path(output).exists(), "RUN_YEARS_OUTPUT_EXISTS")
    folder, own = Path(folder), {}
    c.require(c.file_sha(folder / bundle.MODEL_FILE) == bundle.MODEL_SHA, "RUN_YEARS_CHECK_MODEL")
    for name, where in (("v44", folder), ("v42", MATERIAL_V42)):
        own[name] = c.read(where / bundle.MODEL_FILE), {k: bundle.lgb.Booster(model_file=str(where / bundle.TREES[k])) for k in reading.KINDS}
    c.require(own["v44"][0]["scale"] == own["v42"][0]["scale"], "RUN_YEARS_CHECK_SCALE")
    data, _ = P.frame()
    v40 = {k: np.asarray(w) for k, w in c.read(below.MATERIAL_V40 / bundle.MODEL_FILE)["weights"].items()}
    # the confirmation's own rows, inputs and scores
    rows, v36, x, t, new = Y.material()
    confirmed = {n: DC.scored(json.loads((home / "fixed.json").read_text()), home, x, t, new) for n, home in (("v44", Y.FIXED), ("v42", DC.FIXED))}
    at, race = pd.Series(range(len(rows)), index=R._key(rows)), rows.race_id.to_numpy()
    # every past run as the bundle keeps it; half of the days from 2026, half spread over 2012-2025
    text, followers = data.race_date.astype(str).str[:10], reading.Followers(pd.read_parquet(MATERIAL_V42 / bundle.deep.RUNS_FILE))
    recent = sorted(rows.race_date.astype(str).str[:10].unique())
    old = sorted(d for d in text.unique() if "2012" <= d < "2026")
    chosen = [v[i] for v in (old, recent) for i in np.linspace(0, len(v) - 1, days // 2).astype(int)]
    where = data.index[text.isin(chosen)].to_numpy()
    with np.load(D.HOME / "contents.npz") as z:
        said = [z[k][where] for k in ("value", "known", "today")]
    tensors, columns = Y.PM.material(data, "pool")
    past_x = columns[where]
    studied = DC.scored(json.loads((Y.FIXED / "fixed.json").read_text()), Y.FIXED, past_x, tuple(a[where] for a in tensors), said)
    del tensors
    gap, races, moved, horses = 0.0, 0, 0, 0
    for day in chosen:
        mine, date = data.loc[text.eq(day)], dt.date.fromisoformat(day)
        facts = mine[["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]].astype({k: str for k in ("race_id", "horse_id", "jockey_id")})
        past = followers.past(set(facts.horse_id), date)
        for race_id, g in facts.groupby("race_id", sort=False):
            about = {"track_code": int(g.track_code.iloc[0]), "distance": float(g.distance.iloc[0]), "venue": race_id[4:6],
                     "level": float(g.idm.astype(float).mean()), "size": len(g)}
            added, trees, _ = reading.race_scores(g[["horse_id", "jockey_id"]].reset_index(drop=True), about, date, past, *own["v44"])
            i = np.searchsorted(where, g.index.to_numpy())
            want = studied[i]
            if day >= "2026":  # the confirmation used the 2026 comments, which the study's own tensors lack
                k = at.reindex(R._key(g)).to_numpy()
                if np.isnan(k).any():
                    continue
                want = confirmed["v44"][k.astype(int)]
            for n, kind in enumerate(reading.KINDS):
                diff = np.abs(added[kind] + trees[kind] + past_x[i] @ np.asarray(own["v44"][0]["weights"][kind][:runs.CARRY]) - want[:, n])
                gap, moved = max(gap, float(diff[diff < 1e-4].max(initial=0))), moved + int((diff >= 1e-4).sum())
            races, horses = races + 1, horses + len(g)
    c.require(gap < 1e-4 and moved <= 0.002 * horses * 2 and races > days * 10, f"RUN_YEARS_CHECK_SCORE {gap} {moved} {races}")
    # the values as serving makes them (a race whose order would break keeps its parent), over v42 and over v43
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    ways = {"": (x, t, confirmed), ":v33": _from_v33(data, rows, own, x, t)}
    under = F.values(rows, "new_", Y.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM}, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
    c.require(np.array_equal(under["base"], v36), "RUN_YEARS_CHECK_UNDER")
    values, apply_ = {}, below.below._apply
    for arm, start, way in ((a, u, w) for a, u in under.items() for w in ways):
        x, t, scored = ways[way]
        parent = apply_(start, start, race, {k: x @ np.asarray(w) for k, w in below.below.bundle.carry.WEIGHTS.items()})[0]
        parent = apply_(start, parent, race, {k: x @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], t) for k, w in v40.items()})[0]
        made = {}
        for name in ("v42", "v44"):
            parent, kept, _ = apply_(start, parent, race, dict(zip(reading.KINDS, scored[name].T, strict=True)))
            made[name] = parent, int(pd.unique(race[kept]).size)
        values[f"recent:{arm}{way}"] = {"races": int(pd.unique(race).size), "races_kept_as_v42": made["v44"][1],
                                   "loss": P.brief(P.compare(rows, made["v42"][0], made["v44"][0])[0])}
    value = c.seal({"days": chosen, "races": races, "score_gap": gap, "scores_on_another_branch": moved, "values": values, "code": bundle._code_sha()}, "report_sha")
    c.require(all(v["races_kept_as_v42"] < 0.05 * v["races"] for v in values.values()), f"RUN_YEARS_CHECK {values}")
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
        c.require((s.RUN_YEARS_MODEL, s.RUN_READING_MODEL) == (YEARS, READING), "RUN_YEARS_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "ABILITY_MODEL")):  # v48's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "RUN_YEARS_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, material, v42=STAGED_V42):
    output = Path(output).resolve()
    c.require(not output.exists(), "RUN_YEARS_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / YEARS, material=material, parent=c.sealed(c.read(Path(v42) / half / READING / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v42 record it names must be the one that serves that day."""
    folder = s.run_years_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / YEARS, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.run_years_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == READING and parent["release_sha"] == record["parent_release_sha"], "RUN_YEARS_V42")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "RUN_YEARS_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `years`: back to v42. `reading`: to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "RUN_YEARS_STOP_DATE")
    out, active, stop = [], s.run_years_path(ROOT, day, "active"), s.run_years_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "years":
        out += below._stop(what, day, now)
    c.require(out, "RUN_YEARS_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def _even(half, use):
    """A bundle with v42's own coefficients and trees: then v44 must be v42, bit for bit."""
    folder, v42 = use / half / YEARS, Path(STAGED_V42) / half / READING
    record = c.read(folder / "manifest.json")
    for name in (bundle.MODEL_FILE, *bundle.TREES.values()):
        (folder / name).write_bytes((v42 / name).read_bytes())
        record["files"][name] = c.file_sha(folder / name)
    (folder / "manifest.json").write_text(json.dumps(c.seal(record, "release_sha")))
    return record["files"][bundle.MODEL_FILE]


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v42's own replay in its disposable folder, then the same morning with v44 on top in another copy of it. A shifted day stays shifted:
    v42's replay still holds its readers when this one runs.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v42 = _beside(STAGED_V42) if mode == "extension" else STAGED_V42

    def publish(asked, collection, *, clock, runs=None, **kwargs):
        seen.update(asked=asked, collection=collection, now=clock(), runs=runs, kwargs=kwargs)
        return seen["original"](asked, collection, clock=clock, runs=runs, **kwargs)

    def on_top(target, half, step, _):
        asked, collection, now, runs_, kwargs = (seen[k] for k in ("asked", "collection", "now", "runs", "kwargs"))
        first, below_root = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day, s.artifact_root(ROOT)
        reference, files = j3._saved_day(below_root, target), r2027._digest_tree(below_root / target.isoformat())

        def run(at=now):
            return seen["original"](asked, collection, clock=lambda: at, runs=runs_, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(below_root, root, ignore=lambda path, names: [n for n in names if Path(path) == below_root and n.startswith("20")])
            for path in root.glob(f"releases/{YEARS}/*/active.json"):
                path.unlink()  # the live record, once v44 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            use = staged
            if zero:
                use = Path(tmp).resolve() / "zero"
                shutil.copytree(staged / half / YEARS, use / half / YEARS)
                stack.enter_context(patch.object(bundle, "MODEL_SHA", _even(half, use)))
            _activate(use, half, first, now - dt.timedelta(days=1))
            last = now
            if fail:  # v42's step, then (at 09:00, the scheduler's second call) v44's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.deep, "publish", RUNS, READING), (bundle, "publish", READING, YEARS)):
                    with patch.object(module, name, side_effect=ValueError("RUN_YEARS_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[READING]),
                              f"RUN_YEARS_BROKEN_PARENT_LOST {there} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[READING]), f"RUN_YEARS_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "RUN_YEARS_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "RUN_YEARS_REPLAY_TOUCHED_V42")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext),
              patch.object(below, "tree", lambda: "patched"), patch.object(below.below, "tree", lambda: "patched")):
            below.replay(mode, day, v42, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v44 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[READING]), r2027._horses(written[YEARS])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {YEARS},
              "RUN_YEARS_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[YEARS], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == YEARS and v["horses"] == child[k] for k, v in reads.items()), "RUN_YEARS_READS")
    shift, others, first = {h: [] for h in formula.HEADS}, set(formula.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[formula.HEADS[0]] <= a[formula.HEADS[1]] <= a[formula.HEADS[2]], "RUN_YEARS_HORSE")
            for h in formula.HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[formula.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / YEARS
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "past").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most == 0 if zero else most > 1e-3, f"RUN_YEARS_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and not any(a["reason"] for a in applied.values()), "RUN_YEARS_RECORDS")
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "runners_with_a_run": sum(bool(h["runs"]) for h in horses), "newest_run_used": max(max(h["runs"]) for h in horses if h["runs"]),
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("years", READING), ("reading", RUNS), ("runs", CARRY)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == YEARS, "RUN_YEARS_STOP")
    for path in (s.run_years_path, s.run_reading_path, s.run_pool_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    lowest = below.below.below
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (lowest.V33 if mode == "december" else lowest.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == YEARS, "RUN_YEARS_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN = ROOT / "artifacts/stable-run-reading/replay-v1"  # the same days with v42 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v42's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v42 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "RUN_YEARS_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"RUN_YEARS_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "RUN_YEARS_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"RUN_YEARS_V42_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"RUN_YEARS_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "RUN_YEARS_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{YEARS}/*/active.json")), "RUN_YEARS_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v44 from `effective`, and from 2027-01-01 on the extension's v42. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "RUN_YEARS_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "RUN_YEARS_EFFECTIVE_DATE")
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
    sub.add_parser("material").add_argument("--output", type=Path, required=True)
    for name, need in (("check", "folder"), ("stage", "material")):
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
    a.add_argument("what", choices=("years", "reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "material":
        out = material(args.output)
    elif args.action == "check":
        out = check(args.output, folder=args.folder)
    elif args.action == "stage":
        out = stage(args.output, material=args.material)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), material=args.material, v42=_beside(STAGED_V42))}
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
        c.require(not args.output.exists(), "RUN_YEARS_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
