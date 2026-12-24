"""平地 v50(v48 に、騎手と調教師を切り離して解いた点数を足したもの)の、照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-24・specs/247)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。

- check:本番の関数が、合格した確認(ability_people_confirm)と同じ点数・同じ値を出すか。当日の騎手を朝の出馬表のものにしても、馬体重入りの形でも悪くならないか。
- patch / stage:配線のパッチと一式。親は v48 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v48 の再生の上に重ねる)。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_people_stage.release stage --output artifacts/stable-people/staging-v1
    live/.venv/bin/python -m scripts.stable_people_stage.release replay december 2026-12-20 --staged ... --output ...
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
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading
from scripts.stable_ability_stage import release as below

from . import bundle, people, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_PEOPLE_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
PEOPLE, ABILITY, YEARS, READING, RUNS = bundle.MODEL, bundle.PARENT_MODEL, below.YEARS, below.READING, below.RUNS
EVIDENCE = ROOT / "artifacts/stable-base2007/ability-more/people-confirm-v1/report.json"
FORM_ROWS = ROOT / "artifacts/stable-base1999/v1/form/form.parquet"  # who trained whom, up to its last day
STAGED_V48 = ROOT / "artifacts/stable-ability/staging-v1"
STAGED_V42 = below.STAGED_V42
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- who trained whom
def trainers():
    """The trainer in every run of v42's table: the study's own rows, then the results of the days v40 added."""
    table = pd.read_parquet(STAGED_V42 / "2027H1" / READING / bundle.years.deep.RUNS_FILE, columns=bundle.KEY)
    rows = pd.read_parquet(FORM_ROWS, columns=bundle.TRAINERS)
    v40 = below.below.below.below  # the days it added to the study's rows, from the same files
    late = [row for d in v40.LATER_DAYS for row in bundle.trainers_of(v40._raw("SED", d), dt.date.fromisoformat(d))]
    known = pd.concat([rows[bundle.TRAINERS].astype(str), pd.DataFrame(late, columns=bundle.TRAINERS)], ignore_index=True)
    return bundle.with_trainers(table, known)[bundle.TRAINERS]


# ---------------------------------------------------------------- the confirmed values against the bundle
def _one_race(material):
    parent, form, x, ran = material
    horses = lambda t: [{"horse_id": str(i), **dict(zip(people.HEADS, map(float, v), strict=True))} for i, v in enumerate(t)]  # noqa: E731
    note = {"reason": None, "horses": [{"horse_id": str(i), "runs": int(k), "ability": float(v[0]), "people": float(v[1])} for i, (k, v) in enumerate(zip(ran, x, strict=True))]}
    made, same = people.displayed(horses(parent), horses(form), note, bundle.WEIGHTS)
    return np.array([[h[k] for k in people.HEADS] for h in made]), same


def _scores_of_a_day(day, runs_, rows):
    """`rows`: the day's cards. {(race, horse): score}, solved from nothing as serving does."""
    solved, out = people.solve(runs_, day), {}
    for race, g in rows.groupby("race_id"):
        out |= dict(zip(((race, h) for h in g.horse_id), people.race_scores(solved, g, int(g.track_code.iloc[0]))[0], strict=True))
    return out


def check(output, *, days=40):
    """Serving's own functions on the confirmation's races: the same scores and, over v44's and v45's forms, the same values and loss."""
    from scripts.stable_base2007 import ability_people_confirm as PC
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import winner_confirm as WC
    from scripts.stable_base2007 import years_confirm as Y

    c.require(not Path(output).exists(), "PEOPLE_OUTPUT_EXISTS")
    key = bundle.KEY
    table = pd.read_parquet(STAGED_V42 / "2027H1" / READING / bundle.years.deep.RUNS_FILE, columns=[k for k in people.COLUMNS if k != "trainer_id"])
    table = bundle.with_trainers(table, trainers())
    solved = pd.read_parquet(PC.TABLE).astype(dict.fromkeys(key, str))
    solved["day"] = solved.race_date.astype(str).str[:10]
    rows = P.frame()[0][[*key, "track_code"]].astype(dict.fromkeys(key, str)).drop_duplicates(key)
    who = pd.read_parquet(FORM_ROWS, columns=[*key, *people.PEOPLE]).astype(str).merge(rows, on=key)
    card = pd.read_parquet(study.CARD, columns=[*key, *people.PEOPLE]).fillna("?").astype(str).merge(rows, on=key)  # who was to ride, on the morning's card
    # the daily score, solved from nothing on the bundle's own table, against the one the confirmation read; and 2026 with the card's jockey
    dates = np.unique(solved.day)
    chosen, recent = {str(d) for d in dates[np.linspace(0, len(dates) - 1, days).astype(int)]}, [str(d) for d in dates if d >= "2026"]
    when, by_day = table.day.to_numpy().astype("datetime64[D]"), solved.groupby("day").race_id.unique()
    jobs = [(d, w) for w, ds in ((who, sorted(chosen)), (card, recent)) for d in ds]

    def one(job):
        day, rows_ = job
        d = np.datetime64(day)
        near = table.loc[(when <= d) & (when > d - np.timedelta64(people.LAG + people.SPAN + 1, "D"))]
        return dt.date.fromisoformat(day), near, rows_.loc[rows_.race_id.isin(by_day[day])]

    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as run:
        made, queue = [], []
        for job in jobs:  # a few days in memory at a time
            queue.append(run.submit(_scores_of_a_day, *one(job)))
            if len(queue) == 10:
                made.append(queue.pop(0).result())
        made += [q.result() for q in queue]
    centred = solved.assign(want=solved.ability - solved.groupby("race_id").ability.transform("mean")).set_index(key).want
    first = {k: v for part in made[:len(chosen)] for k, v in part.items()}
    full = solved.groupby("race_id").size().eq(pd.Series([k[0] for k in first]).value_counts())  # races whose every runner is in both
    gaps = [abs(v - centred[k]) for k, v in first.items() if k in centred.index and full.get(k[0], False)]
    gap, horses = float(max(gaps)), len(gaps)
    c.require(gap < 1e-3 and horses > 200 * days, f"PEOPLE_CHECK_SCORE {gap} {horses}")
    morning = pd.Series({k: v for part in made[len(chosen):] for k, v in part.items()})
    same = who.merge(card, on=key, suffixes=("", "_card"))
    same = same.loc[same.race_id.str[:4].eq("2026")]
    riders = {"jockey_same": float(same.jockey_id.eq(same.jockey_id_card).mean()), "trainer_same": float(same.trainer_id.eq(same.trainer_id_card).mean())}

    def with_card(q, x):
        """x with 2026's score from the card's people, centred again."""
        at = pd.MultiIndex.from_frame(q[key].astype(str))
        z = morning.reindex(at).to_numpy(float)
        c.require(np.isfinite(z).mean() > .99, "PEOPLE_CHECK_CARDS")
        z = pd.Series(np.where(np.isfinite(z), z, x[:, 1]))
        return np.column_stack([x[:, 0], z - z.groupby(q.race_id.to_numpy()).transform("mean")])

    def served(rows, parent, form, x):
        """people.displayed race by race, as production calls it."""
        ran, race = below._in_window(rows, table), rows.race_id.to_numpy()
        groups = [np.asarray(at) for at in pd.Series(range(len(rows))).groupby(race).indices.values()]
        out, kept, unseen = parent.copy(), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
        with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as run:
            for at, (made, same) in zip(groups, run.map(_one_race, ((parent[at], form[at], x[at], ran[at]) for at in groups), chunksize=200), strict=True):
                out[at], kept[at], unseen[at] = made, same, not ran[at].any()
        count = lambda k: int(pd.unique(race[k]).size)  # noqa: E731
        return out, kept, unseen, {"races": len(groups), "races_kept": count(kept), "races_without_a_run": count(unseen)}

    values, fixed, all_runs = {}, PC.F.protocol(PC.PROTOCOL)["weights"], PC.AM.runs()
    c.require(fixed["people"] == [*bundle.WEIGHTS.values()], "PEOPLE_CHECK_WEIGHTS")
    for period, take in (("old", WC.old_rows), ("recent", WC.recent_rows)):
        q, form, s0, _ = take()
        x = PC.columns(q)
        now, parent, studied, _ = PC.forms(q, form, s0, fixed, all_runs)
        again, kept, unseen, about = served(q, parent, now, x)
        race, diff = q.race_id.to_numpy(), np.abs(again - studied).max(axis=1)
        whole = lambda v: pd.Series(v).groupby(race).transform("all").to_numpy()  # noqa: E731
        # the study gives v44's value back to a race whose order broke, serving v48's; and where v44's winner alone had come back to the
        # form underneath, the study adds v44's reading once more (as in v48's own check)
        left, other = whole((studied == now).all(axis=1)), diff > 1e-9
        fell = whole(now[:, 0] == form[:, 0]) & ~left
        values[f"confirmed_form:{period}"] = {**about, "loss": P.brief(P.compare(q, parent, again)[0]), "loss_of_the_study": P.brief(P.compare(q, parent, studied)[0]),
                                              "races_unlike_the_study": int(pd.unique(race[other]).size), "of_these_left_alone_by_the_study": int(pd.unique(race[other & left]).size),
                                              "largest_gap_elsewhere": float(diff[~(kept | left | fell)].max())}
        c.require((kept | left | fell)[other].all() and int(pd.unique(race[kept & ~unseen & ~left & ~fell]).size) < .01 * about["races"], f"PEOPLE_CHECK {values}")
        if period == "recent":
            z = with_card(q, x)
            values["confirmed_form:recent:jockeys_of_the_card"] = {"loss": P.brief(P.compare(q, parent, served(q, parent, now, z)[0])[0])}
    # over the values production writes: v44's and v48's in the morning, v45's and v49's after the weights
    rows, v36, x, t, new = Y.material()
    race, score = rows.race_id.to_numpy(), PC.columns(rows)
    morning_score = with_card(rows, score)
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    under = F.values(rows, "new_", Y.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM}, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
    c.require(np.array_equal(under["base"], v36), "PEOPLE_CHECK_UNDER")
    pool = below.below.below.below
    apply_ = pool._apply
    readings = [DC.scored(json.loads((home / "fixed.json").read_text()), home, x, t, new) for home in (DC.FIXED, Y.FIXED)]
    v40 = {k: np.asarray(w) for k, w in c.read(below.below.below.MATERIAL_V40 / below.below.bundle.MODEL_FILE)["weights"].items()}
    ran, index = below._in_window(rows, table), pd.Series(range(len(rows))).groupby(race).indices.values()
    for arm, start in under.items():
        form = apply_(start, start, race, {k: x @ np.asarray(w) for k, w in pool.bundle.carry.WEIGHTS.items()})[0]
        form = apply_(start, form, race, {k: x @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], t) for k, w in v40.items()})[0]
        for s_ in readings:
            form = apply_(start, form, race, dict(zip(reading.KINDS, s_.T, strict=True)))[0]
        parent = form.copy()
        for at in map(np.asarray, index):
            runners = [{"horse_id": str(i), **dict(zip(people.HEADS, map(float, v), strict=True))} for i, v in enumerate(form[at])]
            own = {"reason": None, "horses": [{"horse_id": str(i), "runs": int(ran[j]), "ability": float(score[j, 0])} for i, j in enumerate(at)]}
            parent[at] = [[h[k] for k in people.HEADS] for h in below.ability.displayed(runners, own, below.bundle.WEIGHTS)[0]]
        for name, z in (("", score), (":jockeys_of_the_card", morning_score)):
            made, _, _, about = served(rows, parent, form, z)
            values[f"recent:{arm}{name}"] = {**about, "loss": P.brief(P.compare(rows, parent, made)[0]), "loss_from_two_below": P.brief(P.compare(rows, form, made)[0])}
    value = c.seal({"days": sorted(chosen), "horses": horses, "score_gap": gap, "people_on_the_card_2026": riders, "values": values, "code": bundle._code_sha()}, "report_sha")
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
        c.require((s.PEOPLE_MODEL, s.ABILITY_MODEL) == (PEOPLE, ABILITY), "PEOPLE_NAMES")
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
    if now == j3._shas(AFTER) or (now != j3._shas(BASE) and hasattr(s, "OLD_MIX_MODEL")):  # v54's wiring lies on top of it
        return "patched"
    c.require(now == j3._shas(BASE), "PEOPLE_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, v48=STAGED_V48):
    output = Path(output).resolve()
    c.require(not output.exists(), "PEOPLE_OUTPUT_EXISTS")
    trained = trainers()
    for half in HALVES:
        bundle.prepare(output / half / PEOPLE, evidence=EVIDENCE, trainers=trained, parent=c.sealed(c.read(Path(v48) / half / ABILITY / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v48 record it names must be the one that serves that day."""
    folder = s.people_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / PEOPLE, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.people_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == ABILITY and parent["release_sha"] == record["parent_release_sha"], "PEOPLE_V48")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "PEOPLE_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `people`: back to v48. `ability`: to v44. `years`: to v42. `reading`: to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "PEOPLE_STOP_DATE")
    out, active, stop = [], s.people_path(ROOT, day, "active"), s.people_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "people":
        out += below._stop(what, day, now)
    c.require(out, "PEOPLE_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v48's own replay in its disposable folder, then the same morning with v50 on top in another copy of it.
    `zero`: a morning that cannot read the finished races, where v50 must be v48 bit for bit. A shifted day stays shifted.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v48 = _beside(STAGED_V48) if mode == "extension" else STAGED_V48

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
            for path in root.glob(f"releases/{PEOPLE}/*/active.json"):
                path.unlink()  # the live record, once v50 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            if zero:
                (Path(tmp) / "empty").mkdir()
                stack.enter_context(patch.object(bundle, "ARCHIVE", Path(tmp).resolve() / "empty"))
            _activate(staged, half, first, now - dt.timedelta(days=1))
            last = now
            if fail:  # v48's step, then (at 09:00, the scheduler's second call) v50's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.below, "publish", YEARS, ABILITY), (bundle, "publish", ABILITY, PEOPLE)):
                    with patch.object(module, name, side_effect=ValueError("PEOPLE_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[ABILITY]),
                              f"PEOPLE_BROKEN_PARENT_LOST {there} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[ABILITY]), f"PEOPLE_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "PEOPLE_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "PEOPLE_REPLAY_TOUCHED_V48")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext),
              patch.object(below, "tree", lambda: "patched"), patch.object(below.below, "tree", lambda: "patched")):
            below.replay(mode, day, v48, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v50 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[ABILITY]), r2027._horses(written[PEOPLE])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {PEOPLE},
              "PEOPLE_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[PEOPLE], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == PEOPLE and v["horses"] == child[k] for k, v in reads.items()), "PEOPLE_READS")
    shift, others, first = {h: [] for h in people.HEADS}, set(people.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[people.HEADS[0]] <= a[people.HEADS[1]] <= a[people.HEADS[2]], "PEOPLE_HORSE")
            for h in people.HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[people.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / PEOPLE
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "people").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most == 0 if zero else most > 1e-3, f"PEOPLE_VALUES {most}")
    why = {a["reason"] for a in applied.values()}  # a race without past runs says so on every morning
    c.require(applied.keys() == notes.keys() == child.keys()
              and (None not in why and why - {"ABILITY_NO_PAST_RUNS"} if zero else why <= {None, "ABILITY_NO_PAST_RUNS"}), "PEOPLE_RECORDS")
    c.require(all(child[race] == parent[race] for race, a in applied.items() if a["reason"] or a["kept_as_parent"]), "PEOPLE_KEPT")
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "reasons": {race: a["reason"] for race, a in applied.items() if a["reason"]}, "runners_with_a_run": sum(h["runs"] > 0 for h in horses), "largest_score": max(abs(h["people"]) for h in horses),
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("people", ABILITY), ("ability", YEARS), ("years", READING), ("reading", RUNS)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == PEOPLE, "PEOPLE_STOP")
    for path in (s.people_path, s.ability_path, s.run_years_path, s.run_reading_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    lowest = below.below.below.below.below
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (lowest.V33 if mode == "december" else lowest.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == PEOPLE, "PEOPLE_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN = ROOT / "artifacts/stable-ability/replay-v1"  # the same days with v48 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v48's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v48 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "PEOPLE_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"PEOPLE_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "PEOPLE_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"PEOPLE_V48_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"PEOPLE_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "PEOPLE_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{PEOPLE}/*/active.json")), "PEOPLE_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def activate(staged, report, effective):
    """v50 from `effective`, and from 2027-01-01 on the extension's v48. Repeating it is harmless."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "PEOPLE_NOT_DEPLOYED")
    now, first = dt.datetime.now(dt.UTC), HALVES["2027H1"]
    c.require(now.astimezone(s.JST).date() < effective < first, "PEOPLE_EFFECTIVE_DATE")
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
    a.add_argument("what", choices=("people", "ability", "years", "reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "check":
        out = check(args.output)
    elif args.action == "stage":
        out = stage(args.output)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), v48=_beside(STAGED_V48))}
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
        c.require(not args.output.exists(), "PEOPLE_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
