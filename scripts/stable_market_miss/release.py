"""平地 v46(v44 の 1 着に、前夜の補正の値を足したもの)の、照合・配線のパッチ・一式・再生・入れ方・止め方(2026-12-23・specs/243)。

本番に書くのは apply / rollback / activate / stop だけで、利用者の承認のあとに使う。有効にするのは 2027 年前半だけ
(補正の値を前夜に作る specs/242 が 2027 年の開催から動くため)。2026 年後半の一式は再生にだけ使う。

- check:本番の関数が、合格した確認(market_miss_confirm)と同じ値を出すか。馬体重入りの形でも悪くならないか。
- patch / stage:配線のパッチと一式。親は v44 の 2 つの記録。
- replay:保存済みの朝の入力で、本番の `publish` を写しの置き場で走らせる(v44 の再生の上に重ねる)。前夜の値は 242 の予行のものを使う。
- ready:動かす前に見る。その日の前夜の値が、v46 が読める形で本番に届いているか。
- plan:今の状態を読むだけ。

    live/.venv/bin/python -m scripts.stable_market_miss.release stage --output artifacts/stable-market-miss/staging-v1
    live/.venv/bin/python -m scripts.stable_market_miss.release replay december 2026-12-20 --staged ... --output ...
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

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release as r2027
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import reading
from scripts.stable_run_years import release as below

from . import bundle, miss, wiring_edits

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
TREE = ROOT  # where the two patched files are (a sandbox in the tests)
PATCH, BASE, AFTER = HERE / "wiring.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_MARKET_MISS_V1"
PINS = tuple(str(ROOT / p) for p in bundle.CODE)
MISS, YEARS, READING, RUNS, CARRY = bundle.MODEL, bundle.PARENT_MODEL, below.READING, below.RUNS, below.CARRY
EVIDENCE = ROOT / "artifacts/stable-base2007/market-miss/confirm-v1/report.json"
STAGED_V44 = ROOT / "artifacts/stable-run-years/staging-v1"
EVE_HOME = ROOT / "artifacts/roi_loop/limited-eve"  # 242's rehearsal: two replayed nights and its score of 2026
LIVE_HALVES = ("2027H1",)
HALVES = below.HALVES
_beside = below._beside


# ---------------------------------------------------------------- the confirmed values against the bundle
def check(output):
    """Serving's own function on the confirmation's races of 2026: the same values and loss as the report, then over v45's form."""
    from scripts.stable_base2007 import deep_confirm as DC
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import market_miss_confirm as M
    from scripts.stable_base2007 import place_stage as P
    from scripts.stable_base2007 import run_pool as study
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as T
    from scripts.stable_base2007 import weight_confirm as W
    from scripts.stable_base2007 import winner_confirm as WC
    from scripts.stable_base2007 import years_confirm as Y

    c.require(not Path(output).exists(), "MARKET_MISS_OUTPUT_EXISTS")
    rows, v36, x, t, new = Y.material()
    scored = DC.scored(json.loads((Y.FIXED / "fixed.json").read_text()), Y.FIXED, x, t, new)
    race, f = rows.race_id.to_numpy(), M.miss(rows)
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    under = F.values(rows, "new_", Y.RECENT, {"base": P.HOME, "weight": W.HOME / W.ARM}, note.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])
    c.require(np.array_equal(under["base"], v36), "MARKET_MISS_CHECK_UNDER")
    pool, apply_ = below.below.below, below.below.below._apply
    deep = DC.scored(json.loads((DC.FIXED / "fixed.json").read_text()), DC.FIXED, x, t, new)
    v40 = {k: np.asarray(w) for k, w in c.read(below.below.MATERIAL_V40 / below.bundle.MODEL_FILE)["weights"].items()}

    def served(parent):
        """miss.displayed race by race, as production calls it."""
        out, kept = parent.copy(), 0
        for at in pd.Series(range(len(rows))).groupby(race).indices.values():
            horses = [{"horse_id": str(i), **dict(zip(miss.HEADS, map(float, parent[i]), strict=True))} for i in at]
            middle = float(np.mean(f[at]))
            made, same = miss.displayed(horses, {"reason": None, "horses": [{"horse_id": str(i), "f": float(f[i]) - middle} for i in at]}, bundle.WEIGHTS)
            out[at], kept = [[h[k] for k in miss.HEADS] for h in made], kept + same
        return out, kept

    values = {}
    for arm, start in under.items():
        parent = apply_(start, start, race, {k: x @ np.asarray(w) for k, w in pool.bundle.carry.WEIGHTS.items()})[0]
        parent = apply_(start, parent, race, {k: x @ w[:runs.CARRY] + study.predict(w[runs.CARRY:], t) for k, w in v40.items()})[0]
        for s_ in (deep, scored):
            parent = apply_(start, parent, race, dict(zip(reading.KINDS, s_.T, strict=True)))[0]
        made, kept = served(parent)
        values[f"recent:{arm}"] = {"races": int(pd.unique(race).size), "races_kept": kept, "loss": P.brief(P.compare(rows, parent, made)[0])}
        if arm == "base":
            q, form, s0, _ = WC.recent_rows()
            base = WC.winner_only(q, form, s0, np.zeros(len(q)))[0]
            studied = M.moved(q, base, M.miss(q), [*bundle.WEIGHTS.values()])[0]
            again, same = served(base)
            # one race of the study's own base has top 2 above top 3, and the study leaves it alone; production never writes such a parent
            odd = np.isin(race, race[base[:, 1] > base[:, 2]])
            gap, strange = float(np.abs(again - studied)[~odd].max()), int(pd.unique(race[odd]).size)
            values["confirmed_form"] = {"races_kept": same, "loss": P.brief(P.compare(rows, base, again)[0]), "gap_to_the_study": gap, "races_with_an_unordered_base": strange,
                                        "gap_of_the_parent": float(np.abs(base - parent).max())}
    report = c.sealed(c.read(EVIDENCE), "report_sha")
    c.require(gap < 1e-12 and strange == 1 and same + strange == report["races_kept_as_base"]["recent"]["crossed"] and all(v["races_kept"] < .03 * len(set(race)) for v in values.values()),
              f"MARKET_MISS_CHECK {values}")
    # the daily path of 242 (2026's trees) against the table the confirmation read
    daily = pd.read_parquet(EVE_HOME / "research_f2026.parquet")[["race_id", "horse_id", "deep"]].astype({"race_id": str, "horse_id": str})
    both = rows[["race_id", "horse_id"]].astype(str).assign(f=f).merge(daily, on=["race_id", "horse_id"], how="inner")
    both["deep"] -= both.groupby("race_id").deep.transform("mean")
    both["f"] -= both.groupby("race_id").f.transform("mean")
    same_f = {"horses": len(both), "of": len(rows), "gap": float((both.f - both.deep).abs().max())}
    c.require(len(both) == len(rows) and same_f["gap"] < 1e-6, f"MARKET_MISS_CHECK_F {same_f}")
    value = c.seal({"values": values, "score_of_242_against_the_study": same_f, "code": bundle._code_sha()}, "report_sha")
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
        c.require((s.MARKET_MISS_MODEL, s.RUN_YEARS_MODEL) == (MISS, YEARS), "MARKET_MISS_NAMES")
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
    c.require(now == j3._shas(BASE), "MARKET_MISS_TREE_UNKNOWN")
    return "base"


def patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


# ---------------------------------------------------------------- the bundles
def stage(output, *, v44=STAGED_V44):
    output = Path(output).resolve()
    c.require(not output.exists(), "MARKET_MISS_OUTPUT_EXISTS")
    for half in HALVES:
        bundle.prepare(output / half / MISS, evidence=EVIDENCE, parent=c.sealed(c.read(Path(v44) / half / YEARS / "manifest.json"), "release_sha"))
    return r2027._staged(output)


def _activate(staged, half, day, now):
    """Install one half's bundle and date it; the v44 record it names must be the one that serves that day."""
    folder = s.market_miss_path(ROOT, day, "manifest").parent
    r2027._copy(Path(staged).resolve() / half / MISS, folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    active = chain.marker(record, day, now)
    bundle.load(folder, active, day)
    parent = s.market_miss_parent_for(ROOT, day, now=now)
    c.require(parent and parent["model_version"] == YEARS and parent["release_sha"] == record["parent_release_sha"], "MARKET_MISS_V44")
    active = r2027._record(folder / "active.json", active)
    c.require(s.release_for(ROOT, day, now=now) == active, "MARKET_MISS_ROUTE")
    return active


def _stop(what, day, now):
    """Top to bottom. `miss`: back to v44. `years`: to v42. `reading`: to v40. `runs`: to v38. `carry`, `text`, `place`, `stage`: further down.
    `extension`: all of 2027-H1, the obstacle's v10 included."""
    c.require(now.astimezone(s.JST).date() < day, "MARKET_MISS_STOP_DATE")
    out, active, stop = [], s.market_miss_path(ROOT, day, "active"), s.market_miss_path(ROOT, day, "stop")
    if active.exists() and not stop.exists():
        value = c.sealed(c.read(active), "active_sha")
        c.write(stop, c.seal({"active_sha": value["active_sha"], "stopped_at": now.isoformat(), "stop_from": day.isoformat()},
                             "stop_sha"), immutable=True)
        out.append(value["model_version"])
    if what != "miss":
        out += below._stop(what, day, now)
    c.require(out, "MARKET_MISS_NOTHING_TO_STOP")
    return out


# ---------------------------------------------------------------- replay
def _night(folder, day, target):
    """The night's records of `day` as production will hold them, moved to `target` when the replay's day is shifted."""
    folder, name = Path(folder), f"limited-eve-v1-{target.year}.json"
    turn = lambda race: str(target.year) + race[4:]  # noqa: E731
    doc, spec = c.read(EVE_HOME / "replay/night" / day.isoformat() / "eve.json"), EVE_HOME / f"root{day.year}/docs/roi-loop-20261211/limited-eve-v1-{day.year}.json"
    c.write(folder / "docs" / name, {**c.read(spec), "predict_year": target.year})
    cards = Path(c.read(miss.TIMED / day.isoformat() / "day.json")["bundle"]["files"]["KYI"]["file"])
    raw = (miss.TIMED / day.isoformat() / cards).read_bytes()
    c.require(hashlib.sha256(raw).hexdigest() == doc["inputs"]["KYI"], "MARKET_MISS_NIGHT_CARDS")
    raw = b"\r\n".join(x[:2] + f"{target.year % 100:02d}".encode() + x[4:] if len(x) > 18 else x for x in raw.split(b"\r\n"))
    kyi = folder / "timed" / target.isoformat() / cards
    kyi.parent.mkdir(parents=True)
    kyi.write_bytes(raw)
    c.write(folder / "timed" / target.isoformat() / "day.json", {"bundle": {"files": {"KYI": {"file": str(cards), "sha256": c.file_sha(kyi)}}}})
    made = dt.datetime.fromisoformat(doc["made_at"]) + (target - day)
    c.write(folder / "live" / target.isoformat() / "eve.json", {
        **doc, "date": target.isoformat(), "predict_year": target.year, "made_at": made.isoformat(), "manifest_sha256": c.file_sha(folder / "docs" / name),
        "inputs": {**doc["inputs"], "KYI": c.file_sha(kyi)}, "races": [{**r, "race_id": turn(r["race_id"])} for r in doc["races"]]})
    c.write(folder / "live/state.json", {"version": miss.VERSION, "integrity": [], "display": True})
    return {"LIVE": folder / "live", "TIMED": folder / "timed", "MANIFESTS": folder / "docs"}


def replay(mode, day, staged, *, mutate=False, zero=False, fail=False, rest_of_day=None):
    """v44's own replay in its disposable folder, then the same morning with v46 on top in another copy of it, with the night's records of 242's
    rehearsal. `zero`: a morning whose night left nothing, where v46 must be v44 bit for bit. A shifted day stays shifted.
    `rest_of_day(target, half, step, again)`: called after the morning inside the same folder; `again()` runs the morning once more."""
    staged, out, seen = Path(staged).resolve(), {}, {}
    v44 = _beside(STAGED_V44) if mode == "extension" else STAGED_V44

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
            for path in root.glob(f"releases/{MISS}/*/active.json"):
                path.unlink()  # the live record, once v46 is in production: the replay dates its own
            for name in (reference if mode == "december" else ()):  # v24 and below were there before the run
                if name not in (*bundle.ABOVE, *(m for m, _, _ in chain.layers())) and name not in s.OBSTACLE_MODELS:
                    shutil.copytree(below_root / target.isoformat() / name, root / target.isoformat() / name)
            stack.enter_context(patch.object(s, "artifact_root", lambda _: root))
            left = _night(Path(tmp).resolve() / "night", day, target)
            if zero:
                (left["LIVE"] / target.isoformat() / "eve.json").unlink()
            stack.enter_context(patch.multiple(miss, **left))
            _activate(staged, half, first, now - dt.timedelta(days=1))
            last = now
            if fail:  # v44's step, then (at 09:00, the scheduler's second call) v46's; the third run completes all
                nine = (now + dt.timedelta(hours=9)).replace(hour=0, minute=0)
                for module, name, there, absent in ((bundle.years, "publish", READING, YEARS), (bundle, "publish", YEARS, MISS)):
                    with patch.object(module, name, side_effect=ValueError("MARKET_MISS_BROKEN_ON_PURPOSE")):
                        broken = run(last)
                    wrote = j3._saved_day(root, target)
                    c.require(not broken.get("races_written") and not wrote.get(absent) and len(wrote[there]) == len(reference[YEARS]),
                              f"MARKET_MISS_BROKEN_PARENT_LOST {there} {broken}")
                    last, nine = nine, nine + dt.timedelta(minutes=5)
            result = run(last)
            written, mine = j3._saved_day(root, target), r2027._digest_tree(root / target.isoformat())
            c.require(result["races_written"] == len(reference[YEARS]), f"MARKET_MISS_REPLAY {result}")
            run(last)
            c.require(r2027._digest_tree(root / target.isoformat()) == mine, "MARKET_MISS_SECOND_RUN_CHANGED_FILES")
            if rest_of_day is not None:
                out["rest_of_day"] = rest_of_day(target, half, step, run)
            out.update(_judge(root, target, written, reference, now + step + dt.timedelta(hours=2), mode, zero))
        c.require(s.artifact_root(ROOT) == below_root and r2027._digest_tree(below_root / target.isoformat()) == files, "MARKET_MISS_REPLAY_TOUCHED_V44")
        return {}

    with wiring():
        seen["original"] = forecast.publish  # the patched source's own
        with (patch.object(forecast, "publish", publish), patch.object(below, "wiring", contextlib.nullcontext),
              patch.object(below, "tree", lambda: "patched"), patch.object(below.below, "tree", lambda: "patched")):
            below.replay(mode, day, v44, mutate=mutate, rest_of_day=on_top)
    return {"mode": mode, "day": day.isoformat(), "mutate": mutate, "zero": zero, "fail": fail, **out}


def _judge(root, target, written, reference, later, mode, zero):
    """What the run with v46 wrote against the same run without it, and the readers and stops on it."""
    parent, child = r2027._horses(written[YEARS]), r2027._horses(written[MISS])
    c.require(all(r2027._horses(written[m]) == r2027._horses(reference[m]) for m in reference) and set(written) - set(reference) == {MISS},
              "MARKET_MISS_LOWER_VERSIONS_CHANGED")
    reads = r2027._reads(target, written[MISS], later)
    c.require(child.keys() == parent.keys() and all(v["model_version"] == MISS and v["horses"] == child[k] for k, v in reads.items()), "MARKET_MISS_READS")
    shift, others, first = {h: [] for h in miss.HEADS}, set(miss.HEADS), 0
    for race in child:
        for a, b in zip(child[race], parent[race], strict=True):
            c.require({k: v for k, v in a.items() if k not in others} == {k: v for k, v in b.items() if k not in others}
                      and a[miss.HEADS[0]] <= a[miss.HEADS[1]] <= a[miss.HEADS[2]], "MARKET_MISS_HORSE")
            for h in miss.HEADS:
                shift[h].append(abs(a[h] - b[h]))
        best = [max(v[race], key=lambda x: x[miss.HEADS[0]])["horse_id"] for v in (child, parent)]
        first += best[0] != best[1]
    folder = root / target.isoformat() / MISS
    applied = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "applied").glob("*.json"))}
    notes = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "miss").glob("*.json"))}
    most = max(max(v) for v in shift.values())
    c.require(most == 0 if zero else most > 1e-3, f"MARKET_MISS_VALUES {most}")
    c.require(applied.keys() == notes.keys() == child.keys() and all(a["reason"] == "MISS_NOT_MADE" for a in applied.values()) == zero, "MARKET_MISS_RECORDS")
    c.require(not max(max(shift[h]) for h in miss.HEADS[1:]), "MARKET_MISS_PLACES_MOVED")
    horses = [h for n in notes.values() for h in n["horses"]]
    out = {
        "target": target.isoformat(), "races": len(child), "obstacle_races": len(written.get(s.OBSTACLE_FIELD_MODEL, {})),
        "values": {m: c.digest(r2027._horses(f)) for m, f in sorted(written.items())}, "race_values": {race: c.digest(h) for race, h in child.items()},
        "change": {h: {"mean": float(np.mean(v)), "max": float(np.max(v))} for h, v in shift.items()}, "favourite_changed": first,
        "kept_as_parent": sum(a["kept_as_parent"] for a in applied.values()), "runners": len(horses),
        "reasons": {race: a["reason"] for race, a in applied.items() if a["reason"]}, "largest_score": max(abs(h["f"]) for h in horses),
    }
    stop_day = target + dt.timedelta(days=1)
    for what, model in (("miss", YEARS), ("years", READING), ("reading", RUNS), ("runs", CARRY)):
        _stop(what, stop_day, later)
        c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == model
                  and s.release_for(ROOT, target, now=later)["model_version"] == MISS, "MARKET_MISS_STOP")
    for path in (s.market_miss_path, s.run_years_path, s.run_reading_path, s.run_pool_path):
        path(ROOT, stop_day, "stop").unlink()
    _stop("stage" if mode == "december" else "extension", stop_day, later)
    lowest = below.below.below.below
    c.require(s.release_for(ROOT, stop_day, now=later)["model_version"] == (lowest.V33 if mode == "december" else lowest.V16)
              and s.release_for(ROOT, target, now=later)["model_version"] == MISS, "MARKET_MISS_STOP_ALL")
    return out


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = below.REQUIRED
KNOWN = ROOT / "artifacts/stable-run-years/replay-v1"  # the same days with v44 on top; equal to production's files after its release


def _tools():
    return {"patch": c.file_sha(PATCH), **{str(Path(p).relative_to(ROOT)): c.file_sha(p) for p in PINS}}


def report_staged(staged, mode):
    """The extension replay runs on bundles standing on v44's own rehearsal records."""
    staged = Path(staged).resolve()
    return r2027._staged(_beside(staged) if mode == "extension" else staged)


def preflight(replays, staged, check_report, output):
    """Every required replay by the present patch and tools; v44 and below exactly as production writes them."""
    seen = {}
    for path in sorted(Path(replays).glob("*.json")):
        report = c.sealed(c.read(path), "report_sha")
        flag = next((f for f in ("mutate", "zero", "fail") if report[f]), "")
        c.require(report["tools"] == _tools() and report["after"] == j3._shas(AFTER)
                  and report["staged"] == report_staged(staged, report["mode"]), "MARKET_MISS_REPLAY_IS_OLD")
        seen[report["mode"], report["day"], flag] = report
    c.require(REQUIRED <= set(seen), f"MARKET_MISS_REPLAYS_MISSING {sorted(REQUIRED - set(seen))}")
    checked = c.sealed(c.read(check_report), "report_sha")
    c.require(checked["code"] == bundle._code_sha(), "MARKET_MISS_CHECK_IS_OLD")
    same = {}
    for (mode, day, flag), report in sorted(seen.items()):
        known = c.sealed(c.read(KNOWN / f"{mode}-{day}.json"), "report_sha")["values"]
        c.require(set(known) <= set(report["values"]) and all(report["values"][m] == sha for m, sha in known.items()), f"MARKET_MISS_V44_VALUES {mode} {day} {flag}")
        same[f"{mode} {day} {flag}".strip()] = len(known)
        plain = seen["shifted" if mode == "shifted" else "december", day, ""]["race_values"]
        c.require(flag == "zero" or report["race_values"] == plain, f"MARKET_MISS_OWN_VALUES {mode} {day} {flag}")
    value = c.seal({"tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(staged), "models_equal_to_production": same,
                    "check": checked["report_sha"], "replays": sorted(r["report_sha"] for r in seen.values())}, "report_sha")
    c.write(Path(output), value, immutable=True)
    return value


def _checked(report, staged):
    value = c.sealed(c.read(report), "report_sha")
    c.require(value["tools"] == _tools() and value["after"] == j3._shas(AFTER) and value["staged"] == r2027._staged(staged),
              "MARKET_MISS_PREFLIGHT_IS_OLD")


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
    c.require(not any((s.artifact_root(ROOT) / "releases").glob(f"{MISS}/*/active.json")), "MARKET_MISS_ALREADY_ACTIVE")
    with patch_set():
        return r206.rollback(Path(folder) / "wiring", today=today)


def ready(day):
    """Read only: what v46 would have read at 07:30 of `day` from the live folders of 242 and 211."""
    found = miss.source(day, dt.datetime.combine(day, dt.time(7, 30), s.JST))
    reasons = {race: v for race, v in found["races"].items() if isinstance(v, str)}
    return {"day": day.isoformat(), "reason": found["reason"], "made_at": found.get("made_at"), "races": len(found["races"]) - len(reasons), "without": reasons}


def activate(staged, report, effective, night):
    """v46 from `effective` until the extension ends. Only once 242 has really left a readable record for a meeting day (`night`)."""
    _checked(report, staged)
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    c.require(tree() == "patched" and all(settings["code_hashes"].get(p) == c.file_sha(p) for p in PINS), "MARKET_MISS_NOT_DEPLOYED")
    now, (half,) = dt.datetime.now(dt.UTC), LIVE_HALVES
    c.require(now.astimezone(s.JST).date() < effective and HALVES[half] <= effective, "MARKET_MISS_EFFECTIVE_DATE")
    seen = ready(night)
    c.require(night.year == effective.year and seen["reason"] is None and seen["races"] >= 10, f"MARKET_MISS_NO_NIGHT {seen['reason']}")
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
    for name in ("check", "stage"):
        sub.add_parser(name).add_argument("--output", type=Path, required=True)
    sub.add_parser("ready").add_argument("day", type=dt.date.fromisoformat)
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
            a.add_argument("--night", type=dt.date.fromisoformat, required=True, help="a meeting day whose night record is already there")
    sub.add_parser("rollback").add_argument("--output", type=Path, required=True)
    a = sub.add_parser("stop")
    a.add_argument("what", choices=("miss", "years", "reading", "runs", "carry", "text", "place", "stage", "extension"))
    a.add_argument("day", type=dt.date.fromisoformat)
    args = p.parse_args(argv)
    if args.action == "patch":
        out = build_patch()
    elif args.action == "ready":
        out = ready(args.day)
    elif args.action == "check":
        out = check(args.output)
    elif args.action == "stage":
        out = stage(args.output)
        with r2027.substituted():
            out |= {"rehearsal": stage(_beside(args.output.resolve()), v44=_beside(STAGED_V44))}
    elif args.action == "preflight":
        out = preflight(args.replays, args.staged, args.check, args.output)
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
        c.require(not args.output.exists(), "MARKET_MISS_OUTPUT_EXISTS")
        source = _beside(args.staged.resolve()) if args.mode == "extension" else args.staged.resolve()
        out = replay(args.mode, args.day, source, mutate=args.mutate, zero=args.zero, fail=args.fail)
        c.write(args.output, c.seal({**out, "tools": _tools(), "after": j3._shas(AFTER), "staged": r2027._staged(source)}, "report_sha"), immutable=True)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
