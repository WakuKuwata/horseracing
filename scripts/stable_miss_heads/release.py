"""平地 v58(v56 の 3 つの確率に、前夜の補正の値を足したもの)の、照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-25・specs/248)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。有効にするのは 2027 年前半だけ
(補正の値を前夜に作る specs/242 が 2027 年の開催から動くため)。2026 年後半の一式は再生にだけ使う。

- check:本番の関数が、合格した確認(race_net_confirm の f_net)と同じ値を出すか。馬体重入りの形でも悪くならないか。242 の毎日の値が確認の値と同じか。
- patch / stage:配線のパッチと一式。親は v56 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v56 の再生の上に重ねる)。前夜の値は 242 の予行のものを使う(243 と同じ)。
- ready:動かす前に見る。その日の前夜の値が、v58 が読める形で本番に届いているか(243 と同じ)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_miss_heads.release stage --output artifacts/stable-miss-heads/staging-v2
    live/.venv/bin/python -m scripts.stable_miss_heads.release replay december 2026-12-20 --staged ... --output ...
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
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_archive200 import stable_history_sources as history_sources
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_market_miss.release import EVE_HOME, ready
from scripts.stable_market_miss.release import _night as night_records
from scripts.stable_race_net import release as below
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_run_pool import release as v40
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading

from . import bundle, heads, wiring_edits
from .bundle import miss
from .heads import HEADS

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_MISS_HEADS_V2"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
MISS, NET, MIX, PEOPLE, ABILITY = bundle.MODEL, bundle.PARENT_MODEL, below.MIX, below.PEOPLE, below.ABILITY
EVIDENCE = ROOT / "artifacts/stable-base2007/race-net/confirm-v1/report.json"
STAGED_V56 = ROOT / "artifacts/stable-race-net/staging-v1"
v48, v42 = below.v48, below.v42  # their releases: the check's material
LIVE_HALVES = ("2027H1",)
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- the confirmed values against the bundle
def _one_race(material):
    """One race by serving's own function. `x`: v48's score, v50's score, f, the old models' log chance and the net's score, all centred; `ran`: runs in the period."""
    parent, form, x, ran, known = material
    ids = [str(i) for i in range(len(parent))]
    horses = lambda t: [{"horse_id": i, **dict(zip(HEADS, map(float, v), strict=True))} for i, v in zip(ids, t, strict=True)]  # noqa: E731
    own = lambda reason, **at: {"reason": reason, "horses": [{"horse_id": i, **{k: float(v[n]) for k, n in at.items()}} for i, v in zip(ids, x, strict=True)]}  # noqa: E731
    made, same = heads.displayed(horses(parent), horses(form), own(None if any(ran) else heads.NO_RUNS, ability=0, people=1),
                                 own(None if known.all() else "MIX_RACE_ABSENT", mix=3), own(None, net=4), own(None, f=2), bundle.WEIGHTS)
    return np.array([[h[k] for k in HEADS] for h in made]), same


def _served(rows, parent, form, x, known, table):
    """heads.displayed race by race, as production calls it."""
    ran, race = v48._in_window(rows, table), rows.race_id.to_numpy()
    groups = [np.asarray(at) for at in pd.Series(range(len(rows))).groupby(race).indices.values()]
    out, kept, unseen = parent.copy(), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as run:
        for at, (made, same) in zip(groups, run.map(_one_race, ((parent[at], form[at], x[at], ran[at], known[at]) for at in groups), chunksize=200), strict=True):
            out[at], kept[at], unseen[at] = made, same, not ran[at].any()
    count = lambda k: int(pd.unique(race[k]).size)  # noqa: E731
    return out, kept, {"races": len(groups), "races_kept": count(kept), "races_without_a_run": count(unseen), "races_without_the_old_models": count(~known)}


def check(output, scores):
    """Serving's own function on the confirmation's races: the same values and loss; then over the values production writes; and 242's daily f.
    `scores`: specs/250's own check of the net's scores (as production makes them)."""
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import market_miss_confirm as MM
    from scripts.stable_base2007 import old_mix_confirm as OC
    from scripts.stable_base2007 import old_mix_measure as OM
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import race_net_confirm as RC
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import years_confirm as Y

    c.require(not Path(output).exists(), "MISS_HEADS_OUTPUT_EXISTS")
    fixed = F.protocol(RC.PROTOCOL)
    c.require([fixed["weights"]["f_net"], *(fixed["weights_below"][k] for k in ("one", "one_alone"))] == [[*w.values()] for w in bundle.WEIGHTS.values()], "MISS_HEADS_CHECK_WEIGHTS")
    served_scores = c.sealed(c.read(scores), "report_sha")
    c.require(served_scores["code"] == bundle.below._code_sha(), "MISS_HEADS_CHECK_SCORES_ARE_OLD")
    table = pd.read_parquet(v48.STAGED_V42 / "2027H1" / v42.bundle.MODEL / bundle.below.deep.RUNS_FILE, columns=["day", "race_id", "horse_id"])
    count = lambda race, k: int(pd.unique(race[k]).size)  # noqa: E731
    values, all_runs = {}, OC.AM.runs()
    for period in ("old", "recent"):
        q, form, s0 = OC.period(period)
        t, nets, race = pd.read_parquet(OC.TABLES[period]), pd.read_parquet(RC.TABLES[period]), q.race_id.to_numpy()
        (x, known), on = RC.designs(q, t, nets), OC.PC.seen(q, all_runs)
        v, _ = RC.values(q, form, s0, on, t, nets, fixed["weights_below"], fixed["weights_mix"], fixed["weights"])
        again, kept, about = _served(q, v["net"], v["now"], x["f_net"], known, table)
        diff, whole = np.abs(again - v["f_net"]).max(axis=1), lambda z, race=race: pd.Series(z).groupby(race).transform("all").to_numpy()
        # as in v56's own check: races the study's own form gave back to the one below it (here v56's stays, or the race is moved: serving has no such
        # step), and races where v44's winner alone had come back to the form underneath
        other = diff > 1e-9
        same = lambda m, n: whole((v[m] == v[n]).all(axis=1))  # noqa: B023, E731
        left = np.where(on & known, same("f_net", "f_mix"), same("one", "base"))
        fell = whole(v["now"][:, 0] == form[:, 0]) & ~left
        values[f"confirmed_form:{period}"] = {
            **about, "loss": P.brief(P.compare(q, v["net"], again)[0]), "loss_of_the_study": P.brief(P.compare(q, v["net"], v["f_net"])[0]),
            "races_unlike_the_study": count(race, other), "of_these_left_alone_by_the_study": count(race, other & left),
            "of_these_fallen_to_the_form": count(race, other & fell), "of_these_kept_here": count(race, other & kept),
            "largest_gap_elsewhere": float(diff[~(kept | left | fell)].max())}
        print(json.dumps(values, ensure_ascii=False, indent=1), flush=True)
        c.require((kept | left | fell)[other].all() and count(race, kept & ~left & ~fell) < .01 * about["races"], "MISS_HEADS_CHECK")
    # over the values production writes: v44's and v56's in the morning, v45's and v57's after the weights
    rows, v36, x, t, new = Y.material()
    race, score, f = rows.race_id.to_numpy(), OC.PC.columns(rows), MM.miss(rows)
    mix, known = OM.column(rows, pd.read_parquet(OC.TABLES["recent"]))
    use = rows.race_date.astype(str).str[:10].le(OC.END).to_numpy()  # the old models' forecasts end there
    known, net = known & use, RC.NM.column(rows, pd.read_parquet(Path(scores).with_suffix(".parquet")))
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    under = F.values(rows, "new_", Y.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM}, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
    c.require(np.array_equal(under["base"], v36), "MISS_HEADS_CHECK_UNDER")
    pool = v48.below.below.below
    apply_, v42_ = pool._apply, v48.below.below
    readings = [DC.scored(json.loads((home / "fixed.json").read_text()), home, x, t, new) for home in (DC.FIXED, Y.FIXED)]
    v40 = {k: np.asarray(w) for k, w in c.read(v42_.MATERIAL_V40 / v48.below.bundle.MODEL_FILE)["weights"].items()}
    ran, index = v48._in_window(rows, table), pd.Series(range(len(rows))).groupby(race).indices.values()
    v50_release, v54_release = below.below.below, below.below
    own, rest = (rows[k].reset_index(drop=True) for k in (use, ~use))
    for arm, start in under.items():
        form = apply_(start, start, race, {k: x @ np.asarray(w) for k, w in pool.bundle.carry.WEIGHTS.items()})[0]
        form = apply_(start, form, race, {k: x @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], t) for k, w in v40.items()})[0]
        for s_ in readings:
            form = apply_(start, form, race, dict(zip(reading.KINDS, s_.T, strict=True)))[0]
        v50 = form.copy()
        for at in map(np.asarray, index):
            runners = [{"horse_id": str(i), **dict(zip(HEADS, map(float, v), strict=True))} for i, v in enumerate(form[at])]
            made = {"reason": None, "horses": [{"horse_id": str(i), "runs": int(ran[j]), "ability": float(score[j, 0]), "people": float(score[j, 1])} for i, j in enumerate(at)]}
            before = v48.ability.displayed(runners, made, v48.bundle.WEIGHTS)[0]
            v50[at] = [[h[k] for k in HEADS] for h in v54_release.people.displayed(before, runners, made, v50_release.bundle.WEIGHTS)[0]]
        v54 = below._served(rows, v50, form, np.column_stack([score, mix]), known, table)[0]
        parent = below._served(rows, v54, form, np.column_stack([score, mix, net]), known, table)[0]
        made, _, about = _served(rows, parent, form, np.column_stack([score, f, mix, net]), known, table)
        moved = np.abs(made - parent)[use]
        values[f"recent:{arm}"] = {
            **about, "loss": P.brief(P.compare(own, parent[use], made[use])[0]), "loss_from_v44_or_v45": P.brief(P.compare(own, form[use], made[use])[0]),
            "loss_without_the_old_models": P.brief(P.compare(rest, parent[~use], made[~use])[0]),
            "change": {h: [float(moved[:, i].mean()), float(moved[:, i].max())] for i, h in enumerate(HEADS)}}
        c.require(about["races_kept"] < .03 * about["races"], f"MISS_HEADS_CHECK {values}")
    # the daily path of 242 (2026's trees) against the table the confirmation read
    daily = pd.read_parquet(EVE_HOME / "research_f2026.parquet")[["race_id", "horse_id", "deep"]].astype({"race_id": str, "horse_id": str})
    both = rows[["race_id", "horse_id"]].astype(str).assign(f=f).merge(daily, on=["race_id", "horse_id"], how="inner")
    both["deep"] -= both.groupby("race_id").deep.transform("mean")
    both["f"] -= both.groupby("race_id").f.transform("mean")
    same_f = {"horses": len(both), "of": len(rows), "gap": float((both.f - both.deep).abs().max())}
    c.require(len(both) == len(rows) and same_f["gap"] < 1e-6, f"MISS_HEADS_CHECK_F {same_f}")
    value = c.seal({"values": values, "score_of_242_against_the_study": same_f, "check_scores": served_scores["report_sha"], "code": bundle._code_sha()}, "report_sha")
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
        c.require((s.MISS_HEADS_MODEL, s.RACE_NET_MODEL) == (MISS, NET), "MISS_HEADS_NAMES")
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
    if now == j3._shas(AFTER):
        return "patched"
    c.require(now == j3._shas(BASE), "MISS_HEADS_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, v56=STAGED_V56):
    output = Path(output).resolve()
    c.require(not output.exists(), "MISS_HEADS_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / MISS, evidence=EVIDENCE, parent=c.sealed(c.read(Path(v56) / half / NET / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v56 record it names must be the one that serves that day."""
    folder = s.miss_heads_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / MISS, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.miss_heads_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == NET and parent["release_sha"] == record["parent_release_sha"], "MISS_HEADS_V56")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "MISS_HEADS_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `miss`: back to v56. `net`: to v54. `mix`: to v50. `people`: to v48. `ability`: to v44. `years`: to v42. `reading`: to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "MISS_HEADS_STOP_DATE")
    out, active, stop = [], s.miss_heads_path(ROOT, day, "active"), s.miss_heads_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "miss":
        out += below._stop(what, day, now)
    c.require(out, "MISS_HEADS_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
@contextlib.contextmanager
def _as_kept():
    """v40's replay shows a shifted day only the archive as it was when the values it is compared with were made. The formal results have a
    second collector, read beside the archive: 2026-12-19 came through it on 12-26, and every version from v26 up changed by about 1e-6."""
    everything = history_sources.formal_source_receipts

    def then(*args, **kwargs):
        return (m for m in everything(*args, **kwargs) if dt.datetime.fromisoformat(m.available_at) <= v40.KNOWN_AT)

    with patch.object(history_sources, "formal_source_receipts", then):
        yield


def replay(mode, day, staged, *, mutate=False, zero=False, nomix=False, fail=False, moving=False, rest_of_day=None):
    """v56's own replay in its disposable folder, then the same morning with v58 on top in another copy of it, with the night's records of 242's
    rehearsal. `zero`: a morning whose night left nothing, where v58 must be v56 bit for bit. `nomix`: a night without
    the old models, where v56 is v50 and v58 adds f by its own weights. `moving`: the day's first run as production makes it, nothing of the day written
    before and the clock going on while it runs (with a stopped clock the failure of 2026-12-26, specs/253, cannot be seen). A shifted day stays shifted.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v56 = _beside(STAGED_V56) if mode == "extension" else STAGED_V56

    def publish(asked, collection, *, clock, runs=None, **kwargs):
        seen.update(asked=asked, collection=collection, now=clock(), runs=runs, kwargs=kwargs)
        return seen["original"](asked, collection, clock=clock, runs=runs, **kwargs)

    def on_top(target, half, step, _):
        asked, collection, now, runs_, kwargs = (seen[k] for k in ("asked", "collection", "now", "runs", "kwargs"))
        first, below_root = dt.date.fromisoformat(chain.FROM) if mode == "shifted" else day, s.artifact_root(ROOT)
        reference, files = j3._saved_day(below_root, target), r2027._digest_tree(below_root / target.isoformat())

        c.require(not moving or mode == "december", "MISS_HEADS_MOVING_MODE")  # only the 2026 generations compute twice in one run and read v33 back
        began = time.monotonic()

        def run(at=now):
            clock = (lambda: at + dt.timedelta(seconds=time.monotonic() - began)) if moving else lambda: at
            return seen["original"](asked, collection, clock=clock, runs=runs_, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(below_root, root, ignore=lambda path, names: [n for n in names if Path(path) == below_root and n.startswith("20")])
            for path in root.glob(f"releases/{MISS}/*/active.json"):
                path.unlink()  # the live record, once v58 is in production: the replay dates its own
            for name in (reference if mode == "december" and not moving else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            left = night_records(Path(tmp).resolve() / "night", day, target)
            if zero:
                (left["LIVE"] / target.isoformat() / "eve.json").unlink()
            stack.enter_context(patch.multiple(miss, **left))
            _activate(staged, half, first, now - dt.timedelta(days=1))
            last = now
            if fail:  # v56's step, then (at 09:00, the scheduler's second call) v58's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.below, "publish", MIX, NET), (bundle, "publish", NET, MISS)):
                    with patch.object(module, name, side_effect=ValueError("MISS_HEADS_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[NET]),
                              f"MISS_HEADS_BROKEN_PARENT_LOST {there} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            c.require(not moving or not (root / target.isoformat()).exists(), "MISS_HEADS_NOT_A_FIRST_RUN")
            began = time.monotonic()
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[NET]), f"MISS_HEADS_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "MISS_HEADS_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero, nomix))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "MISS_HEADS_REPLAY_TOUCHED_V56")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (_as_kept() if mode == "shifted" else contextlib.nullcontext(), patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext), patch.object(below, "tree", lambda: "patched")):
            below.replay(mode, day, v56, mutate=mutate, zero=nomix, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "nomix": nomix, "fail": fail, "moving": moving, **out}


def _judge(root, target, written, reference, later, mode, zero, nomix):
    """What the run with v58 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[NET]), r2027._horses(written[MISS])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {MISS},
              "MISS_HEADS_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[MISS], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == MISS and v["horses"] == child[k] for k, v in reads.items()), "MISS_HEADS_READS")
    shift, others, first = {h: [] for h in HEADS}, set(HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[HEADS[0]] <= a[HEADS[1]] <= a[HEADS[2]], "MISS_HEADS_HORSE")
            for h in HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / MISS
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "miss").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most == 0 if zero else most > 1e-3, f"MISS_HEADS_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and all(a["reason"] == "MISS_NOT_MADE" for a in applied.values()) == zero, "MISS_HEADS_RECORDS")
    forms = Counter(str(a["form"]) for a in applied.values())
    c.require(set(forms) <= ({"None"} if zero else {"runs", "alone", "None"} if nomix else {"net", "runs", "alone", "None"})
              and (zero or forms["runs" if nomix else "net"] > len(child) / 2), f"MISS_HEADS_FORMS {forms}")
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "forms": dict(forms), "reasons": {race: a["reason"] for race, a in applied.items() if a["reason"]}, "largest_score": max(abs(h["f"]) for h in horses),
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("miss", NET), ("net", MIX), ("mix", PEOPLE), ("people", ABILITY)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == MISS, "MISS_HEADS_STOP")
    for path in (s.miss_heads_path, s.race_net_path, s.old_mix_path, s.people_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    lowest = v42.below.below
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (lowest.V33 if mode == "december" else lowest.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == MISS, "MISS_HEADS_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED | {("extension", "2026-12-20", "nomix"), ("december", "2026-12-20", "moving")}
KNOWN = ROOT / "artifacts/stable-race-net/replay-v1"  # the same days with v56 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v56's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, scores_report, output):
    """Every required replay by the present patch and tools; v56 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "nomix", "fail", "moving") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "MISS_HEADS_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"MISS_HEADS_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha() and checked["check_scores"] == c.sealed(c.read(scores_report), "report_sha")["report_sha"], "MISS_HEADS_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}{'--zero' if flag == 'nomix' else ''}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"MISS_HEADS_V56_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag in ("zero", "nomix") or report["race_values"] == plain, f"MISS_HEADS_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "MISS_HEADS_PREFLIGHT_IS_OLD")


def plan(staged):
    """Read only: what is on the disk now."""
    now = dt.datetime.now(dt.UTC)
    return {"tree": tree(), "pins": r206.check(allow_meeting_day=True)["stale_pins"], "staged": r2027._staged(staged),
            "serving_now": {d: s.release_for(ROOT, dt.date.fromisoformat(d), now=now)["model_version"] for d in ("2027-01-05", "2027-06-30")}}


def apply(folder, staged, report, *, today=None):
    _checked(report, staged)
    with patch_set():
        return r206._patch_release(Path(folder) / "wiring", today=today, kind=KIND, allow_meeting_day=False, settings_extra=PINS)


def rollback(folder, *, today=None):
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{MISS}/*/active.json")), "MISS_HEADS_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective, night):
    """v58 from `effective` until the extension ends. Only once 242 has really left a readable record for a meeting day (`night`)."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "MISS_HEADS_NOT_DEPLOYED")
    now, (half,) = dt.datetime.now(dt.UTC), LIVE_HALVES
    c.require(now.astimezone(s.JST).date() < effective and HALVES[half] <= effective, "MISS_HEADS_EFFECTIVE_DATE")
    seen = ready(night)
    c.require(night.year == effective.year and seen["reason"] is None and seen["races"] >= 10, f"MISS_HEADS_NO_NIGHT {seen['reason']}")
    with j3._activation_locks():
        _activate(staged, half, effective, now)
    return {effective.isoformat(): s.release_for(ROOT, effective, now=now)["model_version"]}


def stop(what, day):
    with j3._activation_locks():
        return _stop(what, day, dt.datetime.now(dt.UTC))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("patch")
    sub.add_parser("stage").add_argument("--output", type=Path, required=True)
    a = sub.add_parser("check")
    for name in ("scores", "output"):
        a.add_argument(f"--{name}", type=Path, required=True)
    sub.add_parser("ready").add_argument("day", type=dt.date.fromisoformat)
    a = sub.add_parser("replay")
    a.add_argument("mode", choices=("december", "extension", "shifted"))
    a.add_argument("day", type=dt.date.fromisoformat)
    a.add_argument("--staged", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    for flag in ("mutate", "zero", "nomix", "fail", "moving"):
        a.add_argument(f"--{flag}", action="store_true")
    a = sub.add_parser("preflight")
    for name in ("replays", "staged", "check", "scores", "output"):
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
            a.add_argument("--night", type=dt.date.fromisoformat, required=True, help="a meeting day whose night record is already there")
    sub.add_parser("rollback").add_argument("--output", type=Path, required=True)
    a = sub.add_parser("stop")
    a.add_argument("what", choices=("miss", "net", "mix", "people", "ability", "years", "reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "ready":
        out = ready(args.day)
    elif args.action == "check":
        out = check(args.output, args.scores)
    elif args.action == "stage":
        out = stage(args.output)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), v56=_beside(STAGED_V56))}
    elif args.action == "preflight":
        out = preflight(args.replays, args.staged, args.check, args.scores, args.output)
    elif args.action == "plan":
        out = plan(args.staged)
    elif args.action == "apply":
        out = apply(args.output, args.staged, args.report)
    elif args.action == "activate":
        out = activate(args.staged, args.report, args.effective, args.night)
    elif args.action == "rollback":
        out = rollback(args.output)
    elif args.action == "stop":
        out = stop(args.what, args.day)
    else:
        c.require(not args.output.exists(), "MISS_HEADS_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, nomix=args.nomix, fail=args.fail, moving=args.moving)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
