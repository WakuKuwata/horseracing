"""v37(当日の馬体重)の学習・照合・一式・再生。本番に書くのは activate と stop だけ。

- fit:段を 3 本(1 着・2 着以内・3 着以内)、v35 の段と同じ学習データに体重 12 列を足して学ぶ。2 回目が同じになることも見る。
- check:朝の点数の作り方・足し方が、合格した確認(weight_confirm)と同じ値を出すか。
- stage:2026 年後半・2027 年前半の一式。親は本番の v36 の 2 つの記録。
- preflight / activate / stop:利用者の承認の後に使う(登録の印だけ。画面と launchd は specs/235 の手順)。
- replay:過去の開催日を、写しの置き場で朝から通す(朝の v36 → 156 列の取り出し → 封印済みの受領が届くたびに 1 レースずつ)。

    live/.venv/bin/python -m scripts.stable_weight_stage.release fit --output artifacts/stable-weight-stage/fit-v1
    live/.venv/bin/python -m scripts.stable_weight_stage.release check --fitted artifacts/stable-weight-stage/fit-v1 --output ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage, x28_release
from scripts.stable_place_stage import formula as place_formula

from . import bundle, weight

ROOT = c.ROOT
STUDY = ROOT / "artifacts/stable-base2007/body-weight"
RUNS_THROUGH = dt.date(2026, 11, 8)  # later runs come from the weekly files every morning
V36 = ROOT / "artifacts/stable-text-stage/staging-v1"
HALVES = ("2026H2", "2027H1")


def _one(path):
    return weight.decode(Path(path).read_bytes(), dt.datetime.strptime(Path(path).parent.name, "%Y%m%d").date())


def _runs():
    """Every run up to RUNS_THROUGH, read again by serving's own reader; must equal the study's table."""
    from scripts.stable_base2007 import body_weight as study

    days = sorted(p for p in study.RAW.iterdir() if p.name.isdigit() and p.name <= f"{RUNS_THROUGH:%Y%m%d}")
    files = [str(max(d.glob("SED*.txt"), key=lambda f: f.stat().st_mtime)) for d in days]
    with ProcessPoolExecutor(6) as pool:
        t = pd.concat(pool.map(_one, files, chunksize=40), ignore_index=True)
    t = t.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(t, pd.read_parquet(STUDY / "runs.parquet", columns=weight.FIELDS), check_dtype=False, check_exact=True)
    return t, {"days": len(files), "through": RUNS_THROUGH.isoformat(), "rows": len(t),
               "files_sha": c.digest([[Path(f).parent.name, hashlib.sha256(Path(f).read_bytes()).hexdigest()] for f in files])}


def _material(runs):
    from scripts.stable_base2007 import body_weight as study

    data, columns, proof, rows_sha = x28_release._material()
    extra = study.features(data, runs)
    c.require(list(extra) == weight.COLUMNS, "WEIGHT_STAGE_COLUMNS")
    return pd.concat([data, extra], axis=1), [*columns, *weight.COLUMNS], proof, rows_sha


def _models(data, columns, earlier=None):
    part = data if earlier is None else data.loc[earlier].reset_index(drop=True)
    yield "win", second_stage.fit(part, columns)
    for head, label in zip(place_formula.HEADS[1:], place_formula.PLACE, strict=True):
        yield label, place_formula.fit(part, columns, head, label)


def fit(output):
    output = Path(output).resolve()
    c.require(not output.exists(), "WEIGHT_STAGE_OUTPUT_EXISTS")
    runs, runs_proof = _runs()
    data, columns, proof, rows_sha = _material(runs)
    texts = {label: m.model_to_string() for label, m in _models(data, columns)}
    c.require(all(m.model_to_string() == texts[label] for label, m in _models(data, columns)), "WEIGHT_STAGE_NOT_REPRODUCIBLE")
    store = ArtifactStore(output)
    for label, name in bundle.MODELS.items():
        store.write_bytes(name, texts[label].encode())
    buffer = io.BytesIO()
    runs.to_parquet(buffer, index=False)
    store.write_bytes(bundle.RUNS_FILE, buffer.getvalue())
    store.write_bytes(bundle.EVIDENCE_FILE, (STUDY / "confirm-v1/report.json").read_bytes())
    value = c.seal({
        "files": {n: c.file_sha(output / n) for n in sorted(bundle.FILES)}, "columns": columns, "trees": {k: t.count("\nTree=") for k, t in texts.items()},
        "material": {"files": proof, "rows": len(data), "first": proof[0]["first"], "last": max(p["last"] for p in proof), "rows_receipt_sha": rows_sha},
        "runs": runs_proof, "code": {p: c.file_sha(ROOT / p) for p in bundle.CODE},
    }, "fit_sha")
    store.write_json("fit.json", value)
    return {k: value[k] for k in ("fit_sha", "trees")} | {"rows": len(data), "last": value["material"]["last"]}


def check(output, *, half="2026-07"):
    """Serving's columns, scores and values for one half, race by race, against what the confirmation measured."""
    from scripts.stable_base2007 import flow_measure as F
    from scripts.stable_base2007 import second_stage_registered as R
    from scripts.stable_base2007 import skb_confirm as C
    from scripts.stable_base2007 import weight_confirm as W

    F.protocol(W.PROTOCOL)
    runs = pd.read_parquet(STUDY / "runs.parquet", columns=weight.FIELDS)
    data, columns, *_ = _material(runs)
    models = dict(_models(data, columns, data.half.lt(half).to_numpy()))
    own = data.loc[data.half.eq(half)].reset_index(drop=True)
    today = runs.set_index(R._key(runs))[["weight", "diff"]].reindex(R._key(own)).reset_index(drop=True)
    gap, column_gap = {}, 0.0
    rows = []
    for day, at in own.groupby(own.race_date.astype(str).str[:10], sort=False).groups.items():  # as serving does: one day's card
        card = own.loc[at].reset_index(drop=True)
        now = today.loc[at].reset_index(drop=True)
        f = weight.columns(card.race_id, card.carried_weight, weight.past(card.horse_id.astype(str), runs, dt.date.fromisoformat(day)), now)
        a, b = f.to_numpy(float), card[weight.COLUMNS].to_numpy(float)
        c.require((np.isnan(a) == np.isnan(b)).all(), "WEIGHT_STAGE_CHECK_MISSING")
        column_gap = max(column_gap, float(np.nanmax(np.abs(a - b))))
        rows.append(card.drop(columns=weight.COLUMNS).join(f))
    rows = pd.concat(rows, ignore_index=True)
    record = {"columns": columns, "weights": x28_release.WEIGHTS, "mix": bundle.place.MIX, "text_weight": bundle.comments.WEIGHT}
    s = pd.DataFrame(bundle.scores(record, models, rows))
    centred = lambda v, g: v - v.groupby(g).transform("mean")  # noqa: E731
    for label, shape in (("win", "win"), ("top2", W.M.SHAPE), ("top3", W.M.SHAPE)):
        saved = pd.read_parquet(W.HOME / W.ARM / "scores" / shape / f"{half}.parquet").astype({"race_id": str})
        saved.index = R._key(saved)
        want = saved[label].reindex(R._key(rows)).reset_index(drop=True)
        c.require(want.notna().all(), "WEIGHT_STAGE_CHECK_ROWS")
        gap[label] = float((centred(s[label], rows.race_id) - centred(want, rows.race_id)).abs().max())
    registered, _ = R.tape()
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.eq(half)].reset_index(drop=True)
    note = pd.read_parquet(C.HOME / "text.parquet")
    note.index = R._key(note)
    note = note.reindex(R._key(registered)).reset_index(drop=True)[list(C.LABELS)].fillna(0.0)
    want = F.values(registered, "new_", (half,), {W.ARM: W.HOME / W.ARM}, note)[W.ARM]
    score = s.assign(key=R._key(rows).to_numpy()).set_index("key")
    kept, largest, other = 0, 0.0, 0
    for _, mine in registered.groupby("race_id", sort=False):
        ids = mine.horse_id.astype(str).tolist()
        base = [{"horse_id": h, **{k: float(mine[f"new_{k}"].iloc[i]) for k in bundle.HEADS}} for i, h in enumerate(ids)]
        points = {h: {k: float(v) for k, v in score.loc[key, list(bundle.MODELS)].items()} for h, key in zip(ids, R._key(mine), strict=True)}
        comments = {"reason": None, "horses": [{"horse_id": h, **{k: float(note.at[j, k]) for k in C.LABELS}} for h, j in zip(ids, mine.index, strict=True)]}
        out, stats = bundle.displayed(record, base, points, comments)
        diff = np.abs(np.array([[h[k] for k in bundle.HEADS] for h in out]) - want[mine.index]).max()
        if diff > 1e-6:  # only where the order would break: serving keeps the previous values there, as v35 and v36 do
            other += 1
            c.require(any(stats.values()) or (want[mine.index, 0] > want[mine.index, 1]).any() or (want[mine.index, 1] > want[mine.index, 2]).any(),
                      f"WEIGHT_STAGE_CHECK_VALUES {mine.race_id.iloc[0]} {diff}")
        else:
            largest = max(largest, float(diff))
        kept += any(stats.values())
    value = c.seal({"half": half, "runners": len(rows), "races": int(registered.race_id.nunique()), "column_gap": column_gap, "score_gap": gap,
                    "value_gap": largest, "races_kept": kept, "races_with_other_values": other,
                    "code": {p: c.file_sha(ROOT / p) for p in bundle.CODE}}, "report_sha")
    c.require(column_gap < 1e-4 and max(gap.values()) < 1e-6 and other <= 0.01 * value["races"], f"WEIGHT_STAGE_CHECK {value}")
    c.write(Path(output), value, immutable=True)
    return value


def stage(output, *, fitted, v36=V36):
    output = Path(output).resolve()
    c.require(not output.exists(), "WEIGHT_STAGE_OUTPUT_EXISTS")
    out = {}
    for half in HALVES:
        parent = c.sealed(c.read(Path(v36) / half / bundle.PARENT_MODEL / "manifest.json"), "release_sha")
        out[half] = bundle.prepare(output / half / bundle.MODEL, fitted=fitted, parent=parent)["release_sha"]
    return out


# ---------------------------------------------------------------- replay
def _day(target, staged, half, rows_of, step, real_day):
    """The whole of one race day after its morning, one call per minute in which a sealed receipt had arrived."""
    from horseracing_eval import stable_forecast as s

    from scripts.stable_rollover2027 import release as r2027

    from . import job

    morning_root = s.artifact_root(ROOT) / target.isoformat()
    before = r2027._digest_tree(morning_root)
    marks = [dt.datetime.fromisoformat(c.read(p)["committed_at"]) + step
             for p in (job.SERVICE / real_day.isoformat() / "automatic184").glob("prediction-*/compute-receipt.committed.json")]
    marks = sorted({m.replace(second=0, microsecond=0) + dt.timedelta(minutes=1) for m in marks})
    folder = Path(staged) / half / bundle.MODEL
    with tempfile.TemporaryDirectory() as tmp:
        home, log = Path(tmp).resolve(), {}
        dawn = max(dt.datetime.fromisoformat(json.loads(p.read_text())["computed_at"]) for p in (morning_root / bundle.PARENT_MODEL).glob("*.json"))
        took = time.monotonic()
        first = job.cycle(target, folder, home=home, clock=lambda: dawn + dt.timedelta(minutes=1), rows_of=rows_of)
        took = time.monotonic() - took
        c.require(first["status"] == "READY" and not first["written"], f"WEIGHT_STAGE_REPLAY_MORNING {first}")
        seconds = []
        for at in marks:
            began = time.monotonic()
            out = job.cycle(target, folder, home=home, clock=lambda at=at: at)
            seconds.append(time.monotonic() - began)
            for race_id in out.get("written", []):
                log[race_id] = at
            for race_id, why in out.get("waiting", {}).items():
                log.setdefault(f"why {race_id}", []).append(why)
        files = r2027._digest_tree(home)
        again = [job.cycle(target, folder, home=home, clock=lambda at=at: at) for at in marks[:: max(1, len(marks) // 10)]]
        c.require(r2027._digest_tree(home) == files and not any(o.get("written") for o in again), "WEIGHT_STAGE_SECOND_PASS_WROTE")
        c.require(r2027._digest_tree(morning_root) == before, "WEIGHT_STAGE_MORNING_FILES_CHANGED")
        made = {p.stem: c.sealed(c.read(p), "forecast_sha") for p in (home / target.isoformat()).glob("20*.json")}
        plan = c.sealed(c.read(home / target.isoformat() / "morning.json"), "morning_sha")
        parent = {p.stem: json.loads(p.read_text()) for p in (morning_root / bundle.PARENT_MODEL).glob("*.json")}
    minutes = {r: round((dt.datetime.fromisoformat(v["post_at"]) - log[r]).total_seconds() / 60) for r, v in made.items()}
    change = {h: np.concatenate([[abs(a[h] - b[h]) for a, b in zip(v["horses"], parent[r]["horses"], strict=True)] for r, v in made.items()])
              for h in bundle.HEADS}
    ordered = [lambda x: x["win_probability"], lambda x: x["top2_probability"], lambda x: x["top3_probability"]]
    c.require(all(ordered[0](h) <= ordered[1](h) <= ordered[2](h) for v in made.values() for h in v["horses"])
              and all([(h["horse_id"], h["horse_number"]) for h in v["horses"]] == [(h["horse_id"], h["horse_number"]) for h in parent[r]["horses"]]
                      for r, v in made.items()), "WEIGHT_STAGE_REPLAY_VALUES")
    top = {r: max(v["horses"], key=ordered[0])["horse_id"] != max(parent[r]["horses"], key=ordered[0])["horse_id"] for r, v in made.items()}
    return {"races": len(parent), "rows_kept": len(plan["races"]), "left_out": plan["left_out"], "written": len(made),
            "minutes_before": dict(sorted(minutes.items())), "not_written": {r: sorted(set(log.get(f"why {r}", ["NO_RECEIPT"]))) for r in sorted(set(parent) - set(made))},
            "weekly_files": [f["day"] for f in plan["weekly_files"]], "kept": {k: sum(v["kept"][k] for v in made.values()) for k in ("win", "place", "text")},
            "mean_change": {h: float(v.mean()) for h, v in change.items()}, "max_change": {h: float(v.max()) for h, v in change.items()},
            "favourite_changed": sum(top.values()), "values": {r: c.digest(v["horses"]) for r, v in sorted(made.items())}, "calls": len(marks),
            "seconds": {"morning": round(took, 1), "median": round(float(np.median(seconds)), 2), "max": round(max(seconds), 2)}}


def replay(mode, day, staged, *, comments=V36):
    """v36's own replay up to its morning publication, then this day's job inside the same disposable folder."""
    from scripts.jrdb_archive200 import stable_forecast as forecast
    from scripts.stable_text_stage import release as below

    from . import job

    target = dt.date(2027, 1, 10) if mode == "shifted" else day
    step, original, done = dt.timedelta(days=(target - day).days), forecast.publish, []

    def rows_again(*args, **kwargs):  # the shifted day has no saved collection of its own: the same call again
        from horseracing_eval import stable_forecast as s

        real, seen = s.artifact_root(ROOT), []
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp).resolve() / "stable-forecast"
            shutil.copytree(real, copy, ignore=lambda path, names: [n for n in names if Path(path) == real and n.startswith("20")])
            with patch.object(s, "artifact_root", lambda _: copy), bundle.place.capture(seen):
                original(*args, **kwargs)
            first = {p.stem: json.loads(p.read_text())["horses"] for p in (copy / target.isoformat() / bundle.BASE_MODEL).glob("*.json")}
        return pd.concat(seen, ignore_index=True), first

    def receipts(service, race_id, _, field, seen_by, read=weight.published):
        value, why = read(service, str(day.year) + race_id[4:], day, field, seen_by - step)
        return value and {**value, **{k: (dt.datetime.fromisoformat(value[k]) + step).isoformat() for k in ("observed_at", "committed_at")}}, why

    def recent(root, after, until, cutoff, read=weight.recent):
        table, files = read(root, after, until - step, cutoff - step)
        return table.assign(day=pd.to_datetime(table.day) + step), files

    def publish(*args, **kwargs):
        result = original(*args, **kwargs)
        if not done:
            done.append(None)
            rows_of = job.regenerate if mode == "december" else lambda *_: rows_again(*args, **kwargs)
            with patch.object(weight, "published", receipts), patch.object(weight, "recent", recent):
                done[0] = _day(target, staged, "2026H2" if mode == "december" else "2027H1", rows_of, step, day)
        return result

    with patch.object(forecast, "publish", publish):
        below.replay(mode, day, comments)
    return {"mode": mode, "day": day.isoformat(), "target": target.isoformat(), **done[0]}


# ---------------------------------------------------------------- production (after the user's approval only)
REQUIRED = {("december", "2026-12-19"), ("december", "2026-12-20"), ("shifted", "2026-12-20")}


def _tools():
    return {p: c.file_sha(ROOT / p) for p in (*bundle.CODE, "scripts/stable_weight_stage/job.py")}


def _staged(staged):
    return {h: c.sealed(c.read(Path(staged).resolve() / h / bundle.MODEL / "manifest.json"), "release_sha")["release_sha"] for h in HALVES}


def preflight(staged, replays, checked, output):
    """Every required replay by the present tools and bundles, and the check of the arithmetic. Reads only."""
    seen = {}
    for path in sorted(Path(replays).resolve().glob("*.json")):
        r = c.sealed(c.read(path), "report_sha")
        c.require(r["tools"] == _tools() and r["staged"] == _staged(staged), "WEIGHT_STAGE_REPLAY_IS_OLD")
        c.require(r["rows_kept"] == r["races"] and not r["left_out"] and r["written"] > 0, "WEIGHT_STAGE_REPLAY_LEFT_OUT")
        seen[r["mode"], r["day"]] = r["report_sha"]
    report = c.sealed(c.read(Path(checked).resolve()), "report_sha")
    c.require(REQUIRED <= set(seen) and report["code"] == {p: c.file_sha(ROOT / p) for p in bundle.CODE}, "WEIGHT_STAGE_PREFLIGHT")
    value = c.seal({"tools": _tools(), "staged": _staged(staged), "check": report["report_sha"], "replays": sorted(seen.values()),
                    "display_patch": c.file_sha(Path(__file__).resolve().parent / "display.patch")}, "report_sha")
    c.write(Path(output).resolve(), value, immutable=True)
    return value


def activate(staged, report, effective, *, home=None, now=None):
    """Both halves from `effective` (the second from its own anchor). Repeating it is harmless."""
    from horseracing_eval import stable_forecast as s

    from scripts.stable_rollover2027 import release as r2027

    from . import job

    home, now = Path(home or job.HOME), now or dt.datetime.now(dt.UTC)
    value = c.sealed(c.read(Path(report).resolve()), "report_sha")
    c.require(value["tools"] == _tools() and value["staged"] == _staged(staged), "WEIGHT_STAGE_PREFLIGHT_IS_OLD")
    c.require(now.astimezone(s.JST).date() < effective, "WEIGHT_STAGE_EFFECTIVE_DATE")
    out = {}
    with c.lock(home / "activation.lock"):
        for half in HALVES:
            source = Path(staged).resolve() / half / bundle.MODEL
            anchor = c.read(source / "manifest.json")["anchor"]
            first = max(effective, dt.date.fromisoformat(anchor))
            parent = s.release_for(ROOT, first, now=now)
            c.require(parent and parent["model_version"] == bundle.PARENT_MODEL, "WEIGHT_STAGE_V36")
            record, _ = bundle.load(source, first, parent["release_sha"])
            r2027._copy(source, home / "releases" / anchor)
            r2027._record(home / "releases" / anchor / "active.json", c.seal({
                "model_version": bundle.MODEL, "release_sha": record["release_sha"], "parent_release_sha": parent["release_sha"],
                "effective_date": first.isoformat(), "valid_until": record["valid_until"], "activated_at": now.isoformat()}, "active_sha"))
            c.require(job.serving(home, first) == home / "releases" / anchor, "WEIGHT_STAGE_ROUTE")
            out[first.isoformat()] = record["release_sha"]
    return out


def stop(day, *, home=None, now=None):
    """From `day` (today is allowed: the screen returns to v36 at once) nothing more is made or shown."""
    from . import job

    home, now, out = Path(home or job.HOME), now or dt.datetime.now(dt.UTC), []
    with c.lock(home / "activation.lock"):
        for path in sorted((home / "releases").glob("*/active.json")):
            if not path.with_name("stop.json").exists():
                c.write(path.with_name("stop.json"), c.seal({"active_sha": c.sealed(c.read(path), "active_sha")["active_sha"],
                                                             "stop_from": day.isoformat(), "stopped_at": now.isoformat()}, "stop_sha"), immutable=True)
                out.append(path.parent.name)
    c.require(out, "WEIGHT_STAGE_NOTHING_TO_STOP")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("fit").add_argument("--output", required=True)
    sub.add_parser("check").add_argument("--output", required=True)
    q = sub.add_parser("stage")
    q.add_argument("--fitted", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("replay")
    q.add_argument("mode", choices=("december", "shifted"))
    q.add_argument("day", type=dt.date.fromisoformat)
    q.add_argument("--staged", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("preflight")
    for name in ("staged", "replays", "checked", "output"):
        q.add_argument(f"--{name}", required=True)
    q = sub.add_parser("activate")
    q.add_argument("--staged", required=True)
    q.add_argument("--report", required=True)
    q.add_argument("--effective", type=dt.date.fromisoformat, required=True)
    sub.add_parser("stop").add_argument("day", type=dt.date.fromisoformat)
    a = p.parse_args(argv)
    if a.command == "fit":
        out = fit(a.output)
    elif a.command == "check":
        out = check(a.output)
    elif a.command == "replay":
        c.require(not Path(a.output).exists(), "WEIGHT_STAGE_OUTPUT_EXISTS")
        out = replay(a.mode, a.day, Path(a.staged).resolve())
        c.write(Path(a.output).resolve(), c.seal({**out, "staged": _staged(a.staged), "tools": _tools()}, "report_sha"), immutable=True)
    elif a.command == "preflight":
        out = preflight(a.staged, a.replays, a.checked, a.output)
    elif a.command == "activate":
        out = activate(a.staged, a.report, a.effective)
    elif a.command == "stop":
        out = stop(a.day)
    else:
        out = stage(a.output, fitted=a.fitted)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
