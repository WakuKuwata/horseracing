"""平地 v36(`jrdb-stable-pl-flat-past-comments-v36`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- v35 までを今のまま書いてから、書かれた v35 の予測を読み、出走馬の過去走の文章の点数を足して別の版として書く。
- 文章が欠けている日に走った馬がいるレース、週次の資料が読めない朝は、v35 の値のまま v36 として書く(理由を残す)。
- それ以外の失敗では v35 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`。v34・v35 の失敗もこれで埋まる)。
- 登録は v29〜v35 と同じ半期ごとの置き場。親の v35 の版を名指しする。当日のオッズは使わない。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_place_stage import bundle as place

from . import formula, text

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-past-comments-v36"
PARENT_MODEL, STAGE_MODEL, BASE_MODEL = place.MODEL, place.PARENT_MODEL, place.BASE_MODEL
ABOVE = (STAGE_MODEL, PARENT_MODEL, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-text-stage-v1"
HEADS, LABELS = formula.HEADS, text.LABELS
EVIDENCE_FILE, WEIGHTS_FILE, RUNS_FILE = "confirm-report.json", "weights.npy", "runs.parquet"
EVIDENCE_SHA = "da3828530cb86db508cc2404263e06e8d91d9e09469519662a0fa3fe2d784c5f"
WEIGHT = 0.5  # fixed in development and confirmed once (docs/validation-ledger/skb-text-confirm-2012-2018-2026.json)
FILES = {EVIDENCE_FILE, WEIGHTS_FILE, RUNS_FILE}
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files",
          "intercepts", "weight", "runs_through", "probe", "trained_through", "fit_sha", "evidence_sha",
          "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_text_stage/{n}.py" for n in ("__init__", "text", "formula", "bundle")) + (
    "scripts/stable_place_stage/bundle.py", "scripts/stable_base2007/second_stage.py")
PROBE = pd.DataFrame([{"paddock": "仕上がる", "leg": "特になし", "race": "出遅れ後方外々回り伸びず", "codes": "cs101 cg012 cl003"},
                      {"paddock": "", "leg": "", "race": "", "codes": ""}])


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES", "TEXT_STAGE_EVIDENCE")
    return EVIDENCE_SHA


def scores(weights, intercepts, runs):
    """The two scores of every run in `runs`."""
    if runs.empty:
        return pd.DataFrame(columns=LABELS, index=runs.index, dtype=float)
    x = text.vectors(runs)
    return pd.DataFrame({k: text.predict(x, weights[i], intercepts[k]) for i, k in enumerate(LABELS)}, index=runs.index)


def _probe(weights, intercepts):
    """The scores of two fixed runs: the installed text library must still cut and hash the letters the same way."""
    return scores(weights, intercepts, PROBE).to_numpy().ravel().tolist()


def prepare(output, *, fitted, parent):
    """One half-year's bundle on `parent` (the v35 record of that half). `fitted`: the folder `release fit` wrote."""
    output, fitted = Path(output).resolve(), Path(fitted).resolve()
    fit = c.sealed(c.read(fitted / "fit.json"), "fit_sha")
    c.require(not output.exists() and parent["model"] == PARENT_MODEL
              and all(c.file_sha(fitted / n) == sha for n, sha in fit["files"].items()), "TEXT_STAGE_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (fitted / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"],
        "base_release_sha": parent["base_release_sha"], "files": {n: c.file_sha(output / n) for n in sorted(FILES)},
        "intercepts": fit["intercepts"], "weight": WEIGHT, "runs_through": fit["runs"]["through"],
        "probe": _probe(np.load(output / WEIGHTS_FILE), fit["intercepts"]),
        "trained_through": fit["material"]["last"], "fit_sha": fit["fit_sha"], "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, weights, scored runs)."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and dt.date.fromisoformat(record["trained_through"]) <= day - dt.timedelta(days=8)
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["weight"] == WEIGHT and set(record["intercepts"]) == set(LABELS)
        and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "TEXT_STAGE_BINDING",
    )
    weights, runs = np.load(folder / WEIGHTS_FILE), pd.read_parquet(folder / RUNS_FILE)
    c.require(weights.shape == (len(LABELS), 3 * 2**16 + 2**13)
              and np.allclose(_probe(weights, record["intercepts"]), record["probe"], rtol=0, atol=1e-9), "TEXT_STAGE_PROBE")
    c.require(list(runs) == ["horse_id", "day", "race_id", *LABELS]
              and runs.day.max() == pd.Timestamp(record["runs_through"]), "TEXT_STAGE_RUNS")
    return record, weights, runs


# ---------------------------------------------------------------- a morning whose stage failed
def waiting(root, day, now):
    """Races that have v33 but not every version above it that serves the day: {race: v33's input_as_of}. Usually empty."""
    active = s.release_for(root, day, now=now)
    version = active and active["model_version"]
    models = ABOVE[:ABOVE.index(version) + 1] if version in ABOVE else ()
    out = {}
    for path in sorted((s.artifact_root(root) / day.isoformat() / BASE_MODEL).glob("*.json")) if models else ():
        if all(s.forecast_path(root, day, path.stem, model=m).exists() for m in models):
            continue
        value = s.read_forecast(path, day, path.stem, now=now)
        if now < dt.datetime.fromisoformat(value["post_at"]):
            out[path.stem] = value["input_as_of"]
    return out


def retry_cutoff(root, day, cutoff, now):
    """The first run's cutoff when a version is still missing on its forecasts, so the next run computes the same rows
    from the same sources. Otherwise `cutoff`."""
    stamps = set(waiting(root, day, now).values())
    first = dt.datetime.fromisoformat(stamps.pop()) if len(stamps) == 1 else cutoff
    return min(first, cutoff)


# ---------------------------------------------------------------- serving
def sources(record, weights, runs, day, cutoff):
    """Every scored run usable on `day`, the days without comments and the files read. Never raises for a bad weekly
    file: then `reason` says why nothing is moved that day."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=text.LAG_DAYS)
    try:
        new, missing, files = text.recent(ROOT, after, until, cutoff)
        fresh = pd.concat([new[["horse_id", "day", "race_id"]], scores(weights, record["intercepts"], new)], axis=1)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"runs": runs, "missing": {}, "files": [], "reason": c.safe_reason(error)}
    table = pd.concat([runs, fresh], ignore_index=True) if len(fresh) else runs
    return {"runs": table, "missing": missing, "files": files, "reason": None}


def race_text(found, horses, day):
    """One race: each runner's mean scores over its last three runs (0 without any), and why the race is not moved."""
    away = {d.isoformat(): sorted(set(horses) & set(m["horses"])) for d, m in found["missing"].items()}
    away = {d: h for d, h in away.items() if h}
    reason = found["reason"] or ("COMMENTS_MISSING" if away else None)
    if reason:
        return {"reason": reason, "waiting_for": away, "horses": [{"horse_id": h, "runs": [], "win": 0.0, "top3": 0.0} for h in horses]}
    runs, rows = found["runs"], []
    for horse, at in text.past(horses, day, runs).items():
        mine = runs.loc[at]
        rows.append({"horse_id": horse, "runs": [str(d.date()) for d in mine.day],
                     **{k: float(mine[k].mean()) if at else 0.0 for k in LABELS}})
    return {"reason": None, "waiting_for": {}, "horses": rows}


def displayed(weight, now, mine):
    """One race: v35's horses and the text record -> the horses to write."""
    ids = [h["horse_id"] for h in now]
    own = pd.DataFrame(mine["horses"]).set_index("horse_id").reindex(ids)
    c.require(len(mine["horses"]) == len(ids) == len(set(ids)) and own[list(LABELS)].notna().all().all(), "TEXT_STAGE_RUNNERS")
    if mine["reason"]:
        return [dict(h) for h in now], {"races": 1, "races_kept_as_parent": 1}
    out, stats = formula.apply(pd.DataFrame(now).assign(race_id="race"), {k: own[k].to_numpy(float) for k in LABELS}, weight)
    return [{**row, **{h: float(out.loc[i, h]) for h in HEADS}} for i, row in enumerate(now)], stats


def publish(root, active, parent, day, *, clock):
    """Write v36 for every race that has a v35 forecast and no v36 one (create-once; the files below are only read)."""
    folder = s.text_stage_path(root, day, "manifest").parent
    record, weights, runs = load(folder, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "TEXT_STAGE_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    store, found, proofs, written = ArtifactStore(base / MODEL), {}, {}, 0
    for source in sorted((base / PARENT_MODEL).glob("*.json")):
        race_id, computed = source.stem, clock()
        if s.forecast_path(root, day, race_id, model=MODEL).exists():
            continue
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        applied = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"]
                  and applied["forecast_sha"] == value["forecast_sha"], "TEXT_STAGE_PARENT_FORECAST")
        as_of = value["input_as_of"]
        if as_of not in found:
            found[as_of] = sources(record, weights, runs, day, dt.datetime.fromisoformat(as_of))
        path = store.path(f"text/{race_id}.json")
        if not path.exists():
            store.write_json(f"text/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"],
                **race_text(found[as_of], [h["horse_id"] for h in value["horses"]], day)}, "text_record_sha"))
        mine = c.sealed(c.read(path), "text_record_sha")
        c.require(mine["race_id"] == race_id and mine["release_sha"] == record["release_sha"]
                  and mine["input_as_of"] == as_of, "TEXT_STAGE_RECORD")
        horses, stats = displayed(record["weight"], value["horses"], mine)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"],
                "parent_input_sha": raw["input_sha"],
                "text_stage": {"weights": record["files"][WEIGHTS_FILE], "runs": record["files"][RUNS_FILE],
                               "runs_through": record["runs_through"], "weight": record["weight"], "weekly_files": found[as_of]["files"],
                               "missing_days": {d.isoformat(): m["reason"] for d, m in found[as_of]["missing"].items()},
                               "reason": found[as_of]["reason"], "scores": "text/<race_id>.json"},
                "target_market_prices_used": False,
            }, "input_sha")
            store.write_json(f"inputs/{inputs['input_sha']}.json", inputs)
            proofs[value["input_sha"]] = inputs["input_sha"]
        new = c.seal({
            **{k: v for k, v in value.items() if k != "forecast_sha"}, "model_version": MODEL,
            "release_sha": record["release_sha"], "input_sha": proofs[value["input_sha"]],
            "computed_at": computed.isoformat(), "horses": horses,
        }, "forecast_sha")
        s.validate_forecast(new, day, race_id, now=computed)
        store.write_json(f"{race_id}.json", new)
        store.write_json(f"applied/{race_id}.json", c.seal({
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"],
            "text_record_sha": mine["text_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]), "reason": mine["reason"],
        }, "applied_sha"))
        written += 1
    return written


def publish_through(publish_parent, root, active, parent, day, *, clock):
    """The generator's entry: v35's own publication first (unchanged), then v36 on top of what it wrote."""
    result = publish_parent()
    try:
        written = publish(root, active, parent, day, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"TEXT_STAGE_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "place_races_written": result["races_written"]}
