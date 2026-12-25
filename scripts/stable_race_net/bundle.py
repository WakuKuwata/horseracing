"""平地 v56(`jrdb-stable-pl-flat-race-net-v56`)の一式と書き方。本番の生成から呼ばれる(配線は release)。

- 親は v54。v44 の 3 つの確率に、v50 の 2 つの点数・旧 6 モデル平均・小さなニューラルネットの点数(net.py)を、確認の前に固定した重みで一度に足し直す。
- ネットの入力は、v34 の段が同じ朝に読んだ行(156 列)と、v42・v44 が読む過去走の表だけ。新しい取得も朝の学習もない。当日のオッズは使わない。
- v54 までを今のまま書いてから v56 を書く。v54 が旧モデルを足せなかったレース・過去走が読めない朝・走った馬がいないレース・順序が崩れるレースは
  v54 の値のまま(理由を残す)。
- それ以外の失敗では v54 以下の予測が残り、次の実行が残りを埋める(`waiting`・`retry_cutoff`)。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import x28_release
from scripts.stable_old_mix import bundle as below
from scripts.stable_place_stage import bundle as place

from . import net

deep = below.below.years.deep

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-race-net-v56"
PARENT_MODEL, PEOPLE_MODEL, FORM_MODEL, BASE_MODEL = below.MODEL, below.PARENT_MODEL, below.FORM_MODEL, below.BASE_MODEL  # v54, v50, v44, v33
STAGE_MODEL = place.PARENT_MODEL  # v34, whose rows the net reads
ABOVE = (*below.ABOVE, MODEL)  # what is written on top of v33, in this order
SCHEMA = "stable-race-net-v1"
EVIDENCE_FILE, SPEC_FILE, NETS = "evidence.json", "columns.json", ("net-1.npz", "net-2.npz", "net-3.npz")
FILES = {EVIDENCE_FILE, SPEC_FILE, *NETS}
EVIDENCE_SHA = "64a848f134f3059c4580e4f765b547dadc21424a36a81d0afa54587609a931a1"
# The three nets of the confirmation's 2026 (learned through 2025-12-28) and how they read their columns; columns.json names the nets by their content.
SPEC_SHA = "7a8b953c871e4e7e4b74eddc6d13f13a33a43b91f26fc20df5b2c47d4e732e03"
# Fixed before the confirmation (docs/validation-ledger/race-net-confirm-2012-2018-2026.json); the evidence carries the same numbers.
# [what multiplies v44's own log or logit, v48's score, v50's score, the old models' log chance, the net's score]
WEIGHTS = {"win": [-0.7229650532540031, -0.49789473758401737, 0.6535331989122273, 0.10248835797983682, 0.6398814667825355],
           "top3": [-0.5747340532601278, -0.3705665308593867, 0.7209881648995011, 0.08103166994291715, 0.43701676993044014]}
RULE = {"form": "v44's log(win) and logit(top2), logit(top3) moved by own scale, both scores of v50, the old models' log chance and the net's score, sums kept",
        "weights": WEIGHTS, "runs": net.runs.RUNS, "lag_days": net.runs.LAG_DAYS, "otherwise": "parent"}
BIND = below.BIND
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files", "rule",
          "evidence_sha", "target_market_prices_used", "code_sha", "release_sha"}
CODE = tuple(f"scripts/stable_race_net/{n}.py" for n in ("__init__", "net", "bundle")) + below.CODE
CARDS = ["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"]


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "IMPROVES" and report["weights"]["net"] == [*WEIGHTS.values()], "RACE_NET_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, material, parent):
    """One half-year's bundle on `parent` (the v54 record of that half). `material`: the folder `release material` wrote."""
    output, material = Path(output).resolve(), Path(material).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL, "RACE_NET_PREPARE")
    store = ArtifactStore(output)
    for name in sorted(FILES):
        store.write_bytes(name, (material / name).read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "files": {n: c.file_sha(output / n) for n in sorted(FILES)}, "rule": RULE, "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(record["valid_until"]) - dt.timedelta(days=1))
    return record


def nets_of(folder):
    """(how the columns are read, the three nets), checked against each other."""
    spec = c.read(Path(folder) / SPEC_FILE)
    c.require(spec["nets"] == {n: c.file_sha(Path(folder) / n) for n in NETS} and {*spec["numbers"], *(k for k, _ in spec["kinds"])} == {*spec["columns"]}, "RACE_NET_FILES")
    nets = []
    for name in NETS:
        with np.load(Path(folder) / name, allow_pickle=False) as f:
            nets.append({k: f[k] for k in net.WEIGHTS})
    wide = 2 * len(spec["numbers"]) + len(spec["scale"]["missing"]) + sum(len(v) for _, v in spec["kinds"])
    c.require(len(spec["scale"]["columns"]) == len(spec["numbers"]) and all(
        w["run"].shape[0] == net.ITEMS and w["horse"].shape[0] == w["line"].shape[0] == wide + w["run"].shape[1] * w["look"].shape[1]
        and all(v.dtype == np.float32 and np.isfinite(v).all() for v in w.values()) for w in nets), "RACE_NET_SHAPE")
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
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "RACE_NET_BINDING",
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
def race_note(found, people, rows, spec, nets, scale, day):
    """The record of one race: every runner's score, or the reason why there is none.
    `people`: the runners' cards in the forecast's order; `rows`: v34's own rows of the race."""
    ids = people.horse_id.tolist()
    if found["reason"]:
        return {"reason": found["reason"], "horses": [{"horse_id": h, "runs": [], "net": 0.0} for h in ids]}
    rows = rows.set_index("horse_id").loc[ids]
    race = {"track_code": int(people.track_code.iloc[0]), "distance": float(people.distance.iloc[0]), "venue": people.race_id.iloc[0][4:6],
            "level": float(people.idm.astype(float).mean()), "size": len(people)}
    c.require(people[["track_code", "distance", "race_id"]].drop_duplicates().shape[0] == 1 and race["track_code"] in (1, 2)
              and set(net.text(rows, "track_code")) == {str(race["track_code"])} and set(rows.distance.astype(float)) == {race["distance"]}, "RACE_NET_RACE")
    r, there, days = net.tensor(people[["horse_id", "jockey_id"]], race, day, found["past"], scale)
    v = net.score(nets, net.columns(rows, spec), r, there)
    return {"reason": None, "horses": [{"horse_id": h, "runs": d, "net": float(x)} for h, d, x in zip(ids, days, v, strict=True)]}


def by_race(seen, spec):
    """{race: (v34's rows of it, the content they are recorded by)} from the captured rows."""
    out = {}
    for rows in seen:
        c.require({*spec["columns"]} <= set(rows.columns), "RACE_NET_COLUMNS")
        rows = rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
        share = net.unseen(rows, spec["kinds"])
        c.require(not rows.duplicated(["race_id", "horse_id"]).any() and max(share.values()) <= net.MAX_UNSEEN, f"RACE_NET_CATEGORY_FORMAT {share}")
        out |= {race: (mine, x28_release._race_inputs_sha(mine, spec["columns"])) for race, mine in rows.groupby("race_id", sort=False)}
    return out


def publish(root, active, parent, day, rows, seen, *, clock):
    """Write v56 for every race that has a v54 forecast and no v56 one (create-once; the files below are only read).
    `rows`: the generator's cards of the day; `seen`: the rows v34 scored in this run."""
    record, spec, nets = load(s.race_net_path(root, day, "manifest").parent, active, day)
    c.require(parent["model_version"] == PARENT_MODEL and parent["release_sha"] == record["parent_release_sha"], "RACE_NET_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    todo = [p for p in sorted((base / PARENT_MODEL).glob("*.json")) if not s.forecast_path(root, day, p.stem, model=MODEL).exists()]
    if not todo:
        return 0
    under = s.run_years_parent_for(root, day, now=clock())
    c.require(under["model_version"] == deep.MODEL, "RACE_NET_RUNS")
    tables, past = deep.load(s.run_reading_path(root, day, "manifest").parent, under, day)  # v42's runs, cells and scale
    cards, fresh = rows[CARDS].astype({k: str for k in CARDS[:3]}), by_race(seen, spec)
    store, found, proofs, missing, written = ArtifactStore(base / MODEL), {}, {}, [], 0
    for source in todo:
        race_id, computed = source.stem, clock()
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        first = s.read_forecast(s.forecast_path(root, day, race_id, model=FORM_MODEL), day, race_id, now=computed)
        moved = c.sealed(c.read(source.parent / "applied" / f"{race_id}.json"), "applied_sha")
        mix = c.sealed(c.read(source.parent / "mix" / f"{race_id}.json"), "mix_record_sha")
        note = c.sealed(c.read(base / PEOPLE_MODEL / "people" / f"{race_id}.json"), "people_record_sha")
        read = c.sealed(c.read(base / FORM_MODEL / "past" / f"{race_id}.json"), "past_record_sha")
        stage = c.sealed(c.read(base / STAGE_MODEL / "stage" / f"{race_id}.json"), "stage_record_sha")
        as_of, ids = value["input_as_of"], [h["horse_id"] for h in value["horses"]]
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == mix["release_sha"] == record["parent_release_sha"]
                  and first["model_version"] == FORM_MODEL and first["release_sha"] == read["release_sha"]
                  and first["input_as_of"] == mix["input_as_of"] == note["input_as_of"] == read["input_as_of"] == stage["input_as_of"] == as_of
                  and mix["race_id"] == note["race_id"] == read["race_id"] == stage["race_id"] == race_id
                  and moved["forecast_sha"] == value["forecast_sha"] and moved["form_forecast_sha"] == first["forecast_sha"]
                  and moved["mix_record_sha"] == mix["mix_record_sha"] and mix["people_record_sha"] == note["people_record_sha"], "RACE_NET_PARENT_FORECAST")
        path = store.path(f"net/{race_id}.json")
        if not path.exists():
            mine = fresh.get(race_id)
            if mine is None or mine[1] != stage["inputs_sha"]:
                missing.append(race_id)  # not the rows v34 was made from: never mixed
                continue
            if as_of not in found:
                found[as_of] = deep.sources(tables, past, set(cards.horse_id), day, dt.datetime.fromisoformat(as_of))
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id", drop=False)
            c.require(sorted(people.index) == sorted(ids) == sorted(mine[0].horse_id), "RACE_NET_CARDS")
            made = race_note(found[as_of], people.loc[ids].reset_index(drop=True), mine[0], spec, nets, past["model"]["scale"], day)
            c.require(made["reason"] or read["reason"] or [h["runs"] for h in made["horses"]] == [h["runs"] for h in read["horses"]], "RACE_NET_RUNS_DIFFER")
            store.write_json(f"net/{race_id}.json", c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": as_of, "release_sha": record["release_sha"], "inputs_sha": mine[1],
                "mix_record_sha": mix["mix_record_sha"], "past_record_sha": read["past_record_sha"], **made}, "net_record_sha"))
        own = c.sealed(c.read(path), "net_record_sha")
        c.require(own["race_id"] == race_id and own["release_sha"] == record["release_sha"] and own["input_as_of"] == as_of
                  and own["inputs_sha"] == stage["inputs_sha"] and own["mix_record_sha"] == mix["mix_record_sha"]
                  and own["past_record_sha"] == read["past_record_sha"], "RACE_NET_RECORD")
        horses, kept = net.displayed(value["horses"], first["horses"], note, mix, own, WEIGHTS)
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"], "parent_input_sha": raw["input_sha"],
                "race_net_stage": {"nets": spec["nets"], "columns": record["files"][SPEC_FILE], "runs": tables["files"][deep.RUNS_FILE], "scores": "net/<race_id>.json"},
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
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"], "form_forecast_sha": first["forecast_sha"],
            "net_record_sha": own["net_record_sha"], "forecast_sha": new["forecast_sha"], "kept_as_parent": kept, "reason": net.reason(note, mix, own),
        }, "applied_sha"))
        written += 1
    c.require(not missing, "RACE_NET_ROWS_MISSING")
    return written


def publish_through(publish_parent, root, active, parent, day, rows, *, clock):
    """The generator's entry: v54's own publication first (unchanged), then v56 on top of what it wrote."""
    seen = []
    with place.capture(seen):
        result = publish_parent()
    try:
        written = publish(root, active, parent, day, rows, seen, clock=clock)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # the scheduler only expects the kinds above
        raise RuntimeError(f"RACE_NET_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "old_mix_races_written": result["races_written"]}
