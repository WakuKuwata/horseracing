"""平地 v54(v50 の 3 つの確率に、前夜に計算した旧 6 モデル平均を足したもの)の、照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-24・specs/249)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- check:本番の関数が、合格した確認(old_mix_confirm)と同じ値を出すか。馬体重入りの形でも悪くならないか。
- patch / stage:配線のパッチと一式。親は v50 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v50 の再生の上に重ねる)。前夜の記録は、その日の前夜の時点で作り直したものを使う。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_old_mix.release stage --output artifacts/stable-old-mix/staging-v1
    live/.venv/bin/python -m scripts.stable_old_mix.release replay december 2026-12-20 --staged ... --output ...
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import json
import multiprocessing
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_people_stage import people
from scripts.stable_people_stage import release as below
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading

from . import bundle, old, wiring_edits
from .old import HEADS

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_OLD_MIX_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
MIX, PEOPLE, ABILITY, YEARS, READING = bundle.MODEL, bundle.PARENT_MODEL, below.ABILITY, below.YEARS, below.READING
EVIDENCE = ROOT / "artifacts/stable-base2007/old-mix/confirm-v1/report.json"
STAGED_V50 = ROOT / "artifacts/stable-people/staging-v1"
REHEARSAL = ROOT / "artifacts/stable-old-mix/rehearsal/live"  # the records of the two December days, as their evenings would have made them
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- the confirmed values against the bundle
def _one_race(material):
    """One race by serving's own function. `x`: v48's score, v50's score and the old models' log chance, all centred; `ran`: runs in the period."""
    parent, form, x, ran, known = material
    ids = [str(i) for i in range(len(parent))]
    horses = lambda t: [{"horse_id": i, **dict(zip(HEADS, map(float, v), strict=True))} for i, v in zip(ids, t, strict=True)]  # noqa: E731
    own = {"reason": None if any(ran) else "ABILITY_NO_PAST_RUNS", "horses": [
        {"horse_id": i, "runs": int(k), "ability": float(v[0]), "people": float(v[1])} for i, k, v in zip(ids, ran, x, strict=True)]}
    mine = {"reason": None if known.all() else "MIX_RACE_ABSENT", "horses": [{"horse_id": i, "mix": float(v[2])} for i, v in zip(ids, x, strict=True)]}
    made, same = old.displayed(horses(parent), horses(form), own, mine, bundle.WEIGHTS)
    return np.array([[h[k] for k in HEADS] for h in made]), same


def check(output):
    """Serving's own function on the confirmation's races: the same values and loss; then over the values production writes, weights included."""
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import old_mix_confirm as OC
    from scripts.stable_base2007 import old_mix_measure as OM
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import years_confirm as Y

    c.require(not Path(output).exists(), "OLD_MIX_OUTPUT_EXISTS")
    fixed = F.protocol(OC.PROTOCOL)
    c.require(fixed["weights"]["mix"] == [*bundle.WEIGHTS.values()], "OLD_MIX_CHECK_WEIGHTS")
    table = pd.read_parquet(below.STAGED_V42 / "2027H1" / READING / bundle.below.years.deep.RUNS_FILE, columns=["day", "race_id", "horse_id"])
    count = lambda race, k: int(pd.unique(race[k]).size)  # noqa: E731

    def served(rows, parent, form, x, known):
        """old.displayed race by race, as production calls it."""
        ran, race = below.below._in_window(rows, table), rows.race_id.to_numpy()
        groups = [np.asarray(at) for at in pd.Series(range(len(rows))).groupby(race).indices.values()]
        out, kept, unseen = parent.copy(), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
        with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as run:
            for at, (made, same) in zip(groups, run.map(_one_race, ((parent[at], form[at], x[at], ran[at], known[at]) for at in groups), chunksize=200), strict=True):
                out[at], kept[at], unseen[at] = made, same, not ran[at].any()
        return out, kept, {"races": len(groups), "races_kept": count(race, kept), "races_without_a_run": count(race, unseen), "races_without_the_old_models": count(race, ~known)}

    values, all_runs = {}, OC.AM.runs()
    for period in ("old", "recent"):
        q, form, s0 = OC.period(period)
        t, race = pd.read_parquet(OC.TABLES[period]), q.race_id.to_numpy()
        x, known = OC.designs(q, t)
        v, _ = OC.values(q, form, s0, OC.PC.seen(q, all_runs), t, fixed["weights_below"], fixed["weights"])
        again, kept, about = served(q, v["base"], v["now"], x["mix"], known)
        diff, whole = np.abs(again - v["mix"]).max(axis=1), lambda z, race=race: pd.Series(z).groupby(race).transform("all").to_numpy()
        # as in v50's own check: races the study left alone, and races where v44's winner alone had come back to the form underneath
        left, other = whole((v["mix"] == v["base"]).all(axis=1)), diff > 1e-9
        fell = whole(v["now"][:, 0] == form[:, 0]) & ~left
        values[f"confirmed_form:{period}"] = {
            **about, "loss": P.brief(P.compare(q, v["base"], again)[0]), "loss_of_the_study": P.brief(P.compare(q, v["base"], v["mix"])[0]),
            "races_unlike_the_study": count(race, other), "of_these_left_alone_by_the_study": count(race, other & left),
            "of_these_fallen_to_the_form": count(race, other & fell), "largest_gap_elsewhere": float(diff[~(kept | left | fell)].max())}
        print(json.dumps(values, ensure_ascii=False, indent=1), flush=True)
        c.require((kept | left | fell)[other].all() and count(race, kept & ~left & ~fell) < .01 * about["races"], "OLD_MIX_CHECK")
    # over the values production writes: v44's and v50's in the morning, v45's and v51's after the weights
    rows, v36, x, t, new = Y.material()
    race, score = rows.race_id.to_numpy(), OC.PC.columns(rows)
    mix, known = OM.column(rows, pd.read_parquet(OC.TABLES["recent"]))
    known = known & rows.race_date.astype(str).str[:10].le(OC.END).to_numpy()
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    under = F.values(rows, "new_", Y.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM}, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
    c.require(np.array_equal(under["base"], v36), "OLD_MIX_CHECK_UNDER")
    v48 = below.below
    pool = v48.below.below.below
    apply_, v42 = pool._apply, v48.below.below
    readings = [DC.scored(json.loads((home / "fixed.json").read_text()), home, x, t, new) for home in (DC.FIXED, Y.FIXED)]
    v40 = {k: np.asarray(w) for k, w in c.read(v42.MATERIAL_V40 / v48.below.bundle.MODEL_FILE)["weights"].items()}
    ran, index = v48._in_window(rows, table), pd.Series(range(len(rows))).groupby(race).indices.values()
    for arm, start in under.items():
        form = apply_(start, start, race, {k: x @ np.asarray(w) for k, w in pool.bundle.carry.WEIGHTS.items()})[0]
        form = apply_(start, form, race, {k: x @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], t) for k, w in v40.items()})[0]
        for s_ in readings:
            form = apply_(start, form, race, dict(zip(reading.KINDS, s_.T, strict=True)))[0]
        parent = form.copy()
        for at in map(np.asarray, index):
            runners = [{"horse_id": str(i), **dict(zip(HEADS, map(float, v), strict=True))} for i, v in enumerate(form[at])]
            own = {"reason": None, "horses": [{"horse_id": str(i), "runs": int(ran[j]), "ability": float(score[j, 0]), "people": float(score[j, 1])} for i, j in enumerate(at)]}
            before = v48.ability.displayed(runners, own, v48.bundle.WEIGHTS)[0]
            parent[at] = [[h[k] for k in HEADS] for h in people.displayed(before, runners, own, below.bundle.WEIGHTS)[0]]
        made, _, about = served(rows, parent, form, np.column_stack([score, mix]), known)
        use = rows.race_date.astype(str).str[:10].le(OC.END).to_numpy()  # the old models' forecasts end there
        own = rows[use].reset_index(drop=True)
        values[f"recent:{arm}"] = {**about, "loss": P.brief(P.compare(own, parent[use], made[use])[0]), "loss_from_three_below": P.brief(P.compare(own, form[use], made[use])[0])}
    value = c.seal({"values": values, "code": bundle._code_sha()}, "report_sha")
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
        c.require((s.OLD_MIX_MODEL, s.PEOPLE_MODEL) == (MIX, PEOPLE), "OLD_MIX_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "RACE_NET_MODEL")):  # v56's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "OLD_MIX_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, v50=STAGED_V50):
    output = Path(output).resolve()
    c.require(not output.exists(), "OLD_MIX_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / MIX, evidence=EVIDENCE, parent=c.sealed(c.read(Path(v50) / half / PEOPLE / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v50 record it names must be the one that serves that day."""
    folder = s.old_mix_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / MIX, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.old_mix_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == PEOPLE and parent["release_sha"] == record["parent_release_sha"], "OLD_MIX_V50")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "OLD_MIX_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `mix`: back to v50. `people`: to v48. `ability`: to v44. `years`: to v42. `reading`: to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "OLD_MIX_STOP_DATE")
    out, active, stop = [], s.old_mix_path(ROOT, day, "active"), s.old_mix_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "mix":
        out += below._stop(what, day, now)
    c.require(out, "OLD_MIX_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def night_records(folder, day, target):
    """The night's record of `day` as production will hold it, moved to `target` when the replay's day is shifted."""
    (path,) = sorted((REHEARSAL / day.isoformat()).glob("mix-*.json"))
    doc = c.sealed(c.read(path), "mix_sha")
    made = dt.datetime.fromisoformat(doc["made_at"]) + (target - day)
    c.write(Path(folder) / target.isoformat() / path.name, c.seal({
        **{k: v for k, v in doc.items() if k != "mix_sha"}, "race_date": target.isoformat(), "made_at": made.isoformat(),
        "races": {str(target.year) + race[4:]: v for race, v in doc["races"].items()}}, "mix_sha"))
    return {"LIVE": Path(folder)}


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v50's own replay in its disposable folder, then the same morning with v54 on top in another copy of it, with the night's
    rehearsed record. `zero`: a morning whose night left nothing, where v54 must be v50 bit for bit. A shifted day stays shifted.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v50 = _beside(STAGED_V50) if mode == "extension" else STAGED_V50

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
            for path in root.glob(f"releases/{MIX}/*/active.json"):
                path.unlink()  # the live record, once v54 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            left = night_records(Path(tmp).resolve() / "night", day, target)
            if zero:
                shutil.rmtree(left["LIVE"] / target.isoformat())
            stack.enter_context(patch.multiple(old, **left))
            _activate(staged, half, first, now - dt.timedelta(days=1))
            last = now
            if fail:  # v50's step, then (at 09:00, the scheduler's second call) v54's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.below, "publish", ABILITY, PEOPLE), (bundle, "publish", PEOPLE, MIX)):
                    with patch.object(module, name, side_effect=ValueError("OLD_MIX_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[PEOPLE]),
                              f"OLD_MIX_BROKEN_PARENT_LOST {there} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[PEOPLE]), f"OLD_MIX_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "OLD_MIX_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "OLD_MIX_REPLAY_TOUCHED_V50")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext),
              patch.object(below, "tree", lambda: "patched"), patch.object(below.below, "tree", lambda: "patched")):
            below.replay(mode, day, v50, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v54 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[PEOPLE]), r2027._horses(written[MIX])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {MIX},
              "OLD_MIX_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[MIX], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == MIX and v["horses"] == child[k] for k, v in reads.items()), "OLD_MIX_READS")
    shift, others, first = {h: [] for h in HEADS}, set(HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[HEADS[0]] <= a[HEADS[1]] <= a[HEADS[2]], "OLD_MIX_HORSE")
            for h in HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / MIX
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "mix").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most == 0 if zero else most > 1e-3, f"OLD_MIX_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and all(a["reason"] == "MIX_NOT_MADE" for a in applied.values()) == zero, "OLD_MIX_RECORDS")
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "reasons": {race: a["reason"] for race, a in applied.items() if a["reason"]}, "largest_score": max(abs(h["mix"]) for h in horses),
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("mix", PEOPLE), ("people", ABILITY), ("ability", YEARS), ("years", READING)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == MIX, "OLD_MIX_STOP")
    for path in (s.old_mix_path, s.people_path, s.ability_path, s.run_years_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    lowest = below.below.below.below.below.below
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (lowest.V33 if mode == "december" else lowest.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == MIX, "OLD_MIX_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN = ROOT / "artifacts/stable-people/replay-v1"  # the same days with v50 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v50's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v50 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "OLD_MIX_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"OLD_MIX_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "OLD_MIX_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"OLD_MIX_V50_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"OLD_MIX_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "OLD_MIX_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{MIX}/*/active.json")), "OLD_MIX_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v54 from `effective`, and from 2027-01-01 on the extension's v50. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "OLD_MIX_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "OLD_MIX_EFFECTIVE_DATE")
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
    for name in ("check", "stage"):
        sub.add_parser(name).add_argument("--output", type=Path, required=True)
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
    a.add_argument("what", choices=("mix", "people", "ability", "years", "reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "check":
        out = check(args.output)
    elif args.action == "stage":
        out = stage(args.output)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), v50=_beside(STAGED_V50))}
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
        c.require(not args.output.exists(), "OLD_MIX_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
