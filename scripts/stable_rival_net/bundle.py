"""平地 v60(`jrdb-stable-pl-flat-rival-net-v60`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 親は v56。v44 の 3 つの確率に、v56 が足した 4 つの値(v50 の 2 つの点数・旧 6 モデル平均・1 本目のネット)と、過去走の相手の強さも読む
  2 本目のネットの点数(rivals.py)を、確認の前に固定した重みで一度に足し直す。
- 確認は NOT_CONFIRMED(5 条件のうち 2026 年だけの 1 条件を外した)。利用者の判断による例外として作る(EXCEPTION・specs/252)。
- 材料は、v34 の段が同じ朝に読んだ行と、v42・v44・v48 が読む過去走の表だけ。新しい取得も朝の学習もない。当日のオッズは使わない。
- v56 までを今のまま書いてから v60 を書く。v56 が何も足せなかったレース・過去走が読めない朝・順序が崩れるレースは v56 の値のまま(理由を残す)。
- それ以外の失敗では v56 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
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
from scripts.stable_race_net import bundle as below

from . import rivals

deep, net = below.deep, below.net
reading, ability = net.reading, rivals.ability

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-rival-net-v60"
PARENT_MODEL, MIX_MODEL, PEOPLE_MODEL, FORM_MODEL, BASE_MODEL = below.MODEL, below.PARENT_MODEL, below.PEOPLE_MODEL, below.FORM_MODEL, below.BASE_MODEL  # v56, v54, v50, v44, v33
STAGE_MODEL = below.STAGE_MODEL  # v34, whose rows the net reads
ABOVE = (*below.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-rival-net-v1"
EVIDENCE_FILE, SPEC_FILE, NETS = "evidence.json", "columns.json", ("net-1.npz", "net-2.npz", "net-3.npz")
FILES = {EVIDENCE_FILE, SPEC_FILE, *NETS}
EVIDENCE_SHA = "1b458a9e37fedde5a334da5de9fe5ff0ac60cf28d7261a5d12c696633e716086"
# What the confirmation said, kept as it is: one of its five conditions was not met, and the user decided to build this all the same.
EXCEPTION = {"verdict": "NOT_CONFIRMED", "not_met": ["recent"], "decided_by": "the user", "decided_on": "2026-12-26", "why": "specs/252-stable-v60-rival-net/plan.md"}
# The three nets of the confirmation's 2026 (learned through 2025-12-28) and how they read their columns and runs; columns.json names the nets by their content.
SPEC_SHA = "5892dda7e1c01ddfd12a8329832524140661402ea0a2892a6c06a41ca3a38f48"
# Fixed before the confirmation (docs/validation-ledger/race-net2-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# [what multiplies v44's own log or logit, v48's score, v50's score, the old models' log chance, the first net's score, the second net's score]
WEIGHTS = {"win": [-0.7737023055252612, -0.6246523763264569, 0.6526326982991203, 0.10303089767916702, -0.03744727420268761, 0.757687790305528],
           "top3": [-0.5961756824505906, -0.45730624017810934, 0.710706393173119, 0.07934925941448566, -0.08331023991490882, 0.558440124741325]}
RULE = {"form": "v44's log(win) and logit(top2), logit(top3) moved by own scale, both scores of v50, the old models' log chance and the scores of both nets, sums kept",
        "weights": WEIGHTS, "runs": net.runs.RUNS, "counted": rivals.COUNTED, "lag_days": net.runs.LAG_DAYS, "span_days": ability.SPAN, "otherwise": "parent"}
BIND = below.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "exception", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_rival_net/{n}.py" for n in ("__init__", "rivals", "bundle")) + below.CODE
CARDS = below.CARDS


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == EXCEPTION["verdict"] and [k for k, met in report["met"].items() if not met] == EXCEPTION["not_met"]
              and report["weights"]["net2"] == [*WEIGHTS.values()], "RIVAL_NET_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, material, parent):
    """One half-year's bundle on `parent` (the v56 record of that half). `material`: the folder `release material` wrote."""
    output, material = Path(output).resolve(), Path(material).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "RIVAL_NET_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (material / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "rule": RULE, "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "exception": EXCEPTION, "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def nets_of(folder):
    """(how the columns and the runs are read, the three nets), checked against each other."""
    spec = c.read(Path(folder) / SPEC_FILE)
    c.require(spec["nets"] == {n: c.file_sha(Path(folder) / n) for n in NETS} and spec["numbers"][-1] == rivals.STRENGTH
              and {*spec["numbers"][:-1], *(k for k, _ in spec["kinds"])} == {*spec["columns"]} and rivals.STRENGTH not in spec["columns"]
              and {*spec["runs_scale"]["items"]} == {*reading.ITEMS} and len(spec["runs_scale"]["level"]) == len(rivals.LEVEL), "RIVAL_NET_FILES")
    nets = []
    for name in NETS:
        with np.load(Path(folder) / name, allow_pickle=False) as f:
            nets.append({k: f[k] for k in net.WEIGHTS})
    wide = 2 * len(spec["numbers"]) + len(spec["scale"]["missing"]) + sum(len(v) for _, v in spec["kinds"])
    c.require(len(spec["scale"]["columns"]) == len(spec["numbers"]) and all(
        w["run"].shape[0] == rivals.ITEMS and w["horse"].shape[0] == w["line"].shape[0] == wide + w["run"].shape[1] * w["look"].shape[1]
        and all(v.dtype == np.float32 and np.isfinite(v).all() for v in w.values()) for w in nets), "RIVAL_NET_SHAPE")
    return spec, nets


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, columns, nets)."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and record["files"][SPEC_FILE] == SPEC_SHA and record["rule"] == RULE and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["exception"] == EXCEPTION and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "RIVAL_NET_BINDING",
    )
    return record, *nets_of(folder)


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
def seen_from(table, horses, day):
    """What a target day reads of a table of runs: the runners' past runs, how many there are, every strength and how strong the past races were."""
    past, solved = reading.Followers(table).past(horses, day), ability.solve(table, day)
    return {"past": past, "counts": rivals.counted(table, horses, day), "solved": solved, "levels": rivals.levels(table, solved, day, set(past.race_id)), "reason": None}


def sources(record, own, horses, day, cutoff):
    """`seen_from` the runs that had arrived by `cutoff` (v42's table and the days after it). Never raises for a bad file: then `reason` says why
    nothing is moved that day."""
    after, until = dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=ability.LAG)
    try:
        new, _, _ = reading.recent(ROOT, after, until, cutoff, own["forecasts"], own["cells"])
        return seen_from(reading.typed(pd.concat([own["runs"], new], ignore_index=True)) if len(new) else own["runs"], horses, day)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return {"reason": c.safe_reason(error)}


def race_note(found, people, rows, spec, nets, day):
    """The record of one race: every runner's score, or the reason why there is none.
    `people`: the runners' cards in the forecast's order; `rows`: v34's own rows of the race."""
    ids = people.horse_id.tolist()
    if found["reason"]:
        return {"reason": found["reason"], "horses": [{"horse_id": h, "runs": [], "strength": 0.0, "rivals": 0.0} for h in ids]}
    rows = rows.set_index("horse_id").loc[ids]
    race = {"track_code": int(people.track_code.iloc[0]), "distance": float(people.distance.iloc[0]), "venue": people.race_id.iloc[0][4:6],
            "level": float(people.idm.astype(float).mean()), "size": len(people)}
    c.require(people[["track_code", "distance", "race_id"]].drop_duplicates().shape[0] == 1 and race["track_code"] in (1, 2)
              and set(net.text(rows, "track_code")) == {str(race["track_code"])} and set(rows.distance.astype(float)) == {race["distance"]}, "RIVAL_NET_RACE")
    own = rivals.strengths(found["solved"], ids, race["track_code"])
    r, there, days = rivals.tensor(people[["horse_id", "jockey_id"]], race, day, found, spec["runs_scale"])
    v = net.score(nets, rivals.columns(rows, own, spec), r, there)
    return {"reason": None, "horses": [{"horse_id": h, "runs": d, "strength": float(a), "rivals": float(x)} for h, d, a, x in zip(ids, days, own, v, strict=True)]}


def _same_materials(made, first, note):
    """The runs v56 read, and the strengths v48 solved from its own reading of the same files."""
    c.require([h["runs"] for h in made["horses"]] == [h["runs"] for h in first["horses"]], "RIVAL_NET_RUNS_DIFFER")
    if not note["reason"]:
        own, solved = (np.array([h[k] for h in t["horses"]]) for t, k in ((made, "strength"), (note, "ability")))
        c.require(np.abs(own - own.mean() - solved).max() < 1e-9, "RIVAL_NET_STRENGTHS_DIFFER")


def publish(root, active, parent, day, rows, seen, *, clock):
    """Write v60 for every race that has a v56 forecast and no v60 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day; `seen`: the rows v34 scored in this run."""
    record, spec, nets = load(s.rival_net_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "RIVAL_NET_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    if not todo:
        return 0
    under = s.run_years_parent_for(root, day, now=clock())
    c.require(under["model_version"] == deep.MODEL, "RIVAL_NET_RUNS")
    tables, past = deep.load(s.run_reading_path(root, day, "manifest").parent, under, day)  # v42's runs, cells and forecasts
    cards, fresh = rows[CARDS].astype({k: str for k in CARDS[:3]}), below.by_race(seen, spec)
    store, found, proofs, missing, written = ArtifactStore(base / MODEL), {}, {}, [], 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        form = s.read_forecast(s.forecast_path(root, day, race_id, model=FORM_MODEL), day, race_id, now=computed)
        moved = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        first = c.sealed(c.read(source.parent / "net" / f"{race_id}.json"), "net_record_sha")
        mix = c.sealed(c.read(base / MIX_MODEL / "mix" / f"{race_id}.json"), "mix_record_sha")
        note = c.sealed(c.read(base / PEOPLE_MODEL / "people" / f"{race_id}.json"), "people_record_sha")
        stage = c.sealed(c.read(base / STAGE_MODEL / "stage" / f"{race_id}.json"), "stage_record_sha")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == first["release_sha"] == record["parent_release_sha"]
                  and form["model_version"] == FORM_MODEL
                  and all(t["input_as_of"] == as_of for t in (form, first, mix, note, stage)) and all(t["race_id"] == race_id for t in (first, mix, note, stage))
                  and moved["forecast_sha"] == value["forecast_sha"] and moved["form_forecast_sha"] == form["forecast_sha"]
                  and moved["net_record_sha"] == first["net_record_sha"] and first["mix_record_sha"] == mix["mix_record_sha"]
                  and mix["people_record_sha"] == note["people_record_sha"] and first["inputs_sha"] == stage["inputs_sha"], "RIVAL_NET_PARENT_FORECAST")
        path = store.path(f"rivals/{race_id}.json")
        if not path.exists():
            mine = fresh.get(race_id)
            if mine is None or mine[1] != stage["inputs_sha"]:
                missing.append(race_id)  # not the rows v34 was made from: never mixed
                continue
            if as_of not in found:
                found[as_of] = sources(tables, past, set(cards.horse_id), day, dt.datetime.fromisoformat(as_of))
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id", drop=False)
            c.require(sorted(people.index) == sorted(ids) == sorted(mine[0].horse_id), "RIVAL_NET_CARDS")
            made = race_note(found[as_of], people.loc[ids].reset_index(drop=True), mine[0], spec, nets, day)
            if not made["reason"] and not first["reason"]:
                _same_materials(made, first, note)
            store.write_json(f"rivals/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"], "inputs_sha": mine[1],
                "net_record_sha": first["net_record_sha"], **made}, "rivals_record_sha"))
        own = c.sealed(c.read(path), "rivals_record_sha")
        c.require(own["race_id"] == race_id and own["release_sha"] == record["release_sha"] and own["input_as_of"] == as_of
                  and own["inputs_sha"] == stage["inputs_sha"] and own["net_record_sha"] == first["net_record_sha"], "RIVAL_NET_RECORD")
        horses, kept = rivals.displayed(value["horses"], form["horses"], note, mix, first, own, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "rival_net_stage": {"nets": spec["nets"], "columns": record["files"][SPEC_FILE], "runs": tables["files"][deep.RUNS_FILE], "scores": "rivals/<race_id>.json"},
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
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"], "form_forecast_sha": form["forecast_sha"],
            "rivals_record_sha": own["rivals_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": rivals.reason(note, mix, first, own),
        }, "applied_sha"))
        written += 1
    c.require(not missing, "RIVAL_NET_ROWS_MISSING")
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v56's own publication first (unchanged), then v60 on top of what it wrote."""
    seen = []
    with place.capture(seen):
        result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, seen, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"RIVAL_NET_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "race_net_races_written": result["races_written"]}
