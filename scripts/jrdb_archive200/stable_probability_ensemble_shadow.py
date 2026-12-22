"""Score frozen turf mixtures from pre-race component forecasts and official results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_probability_ensemble_search as research
from . import stable_probability_shadow as shadow

c, common, serving = research.c, shadow.common, shadow.serving
ROOT = shadow.ROOT
OUTPUT = ROOT / "artifacts/source-exclusive180/stable-probability-ensemble-shadow"


def _read(path, key):
    return common.sealed(common.read(path), key)


def _relative(path):
    return str(path.resolve().relative_to(ROOT))


def _require_file(record):
    rel = Path(record["path"])
    common.require(
        not rel.is_absolute() and ".." not in rel.parts, "ENSEMBLE_SHADOW_PATH"
    )
    path = ROOT / rel
    common.require(
        common.file_sha(path) == record["sha256"], "ENSEMBLE_SHADOW_FILE_CHANGED"
    )
    return path


def _pin(path):
    return {"path": _relative(path), "sha256": common.file_sha(path)}


def prepare(folder, registry, *, clock):
    folder = folder.resolve()
    report = _read(folder / "report.json", "report_sha")
    protocol = _read(folder / "registration.json", "registration_sha")
    selection = _read(folder / "selection.json", "selection_sha")
    source = _read(registry, "registry_sha")
    common.require(
        report["registration_sha"] == protocol["registration_sha"]
        and selection["selection_sha"] == report["selection_sha"]
        and source["production_release_sha"] == protocol["release_sha"],
        "ENSEMBLE_SHADOW_RESEARCH_CHANGED",
    )
    available = {t["id"] for t in source["candidates"]}
    lead = report["anchor"]
    common.require(lead in available, "ENSEMBLE_SHADOW_ANCHOR_MISSING")
    indexed = {
        year: {item["id"]: item for item in trial["board"]}
        for year, trial in report["historical"].items()
    }
    chosen = []
    for trial in selection["candidates"]:
        if trial["gate"] != "always" or not set(trial["components"]) <= available:
            continue
        if all(
            indexed[yr][trial["id"]]["metrics"][metric]
            < item["comparators"]["all_turf"]["previous_lead"][metric]
            for yr, item in report["historical"].items()
            for metric in research.OBJECTIVES
        ):
            chosen.append(trial)
    common.require(chosen, "ENSEMBLE_SHADOW_NO_QUALIFIED_TRIALS")
    moment = clock()
    active = serving.active_release(ROOT, now=moment)
    common.require(
        active and active["release_sha"] == source["production_release_sha"],
        "ENSEMBLE_SHADOW_RELEASE_CHANGED",
    )
    value = common.seal(
        {
            "created_at": moment.isoformat(),
            "report": _pin(folder / "report.json"),
            "component_registry": _pin(registry),
            "component_registry_sha": source["registry_sha"],
            "scoring_code": _pin(Path(__file__)),
            "metric_code": _pin(Path(research.__file__)),
            "production_release_sha": protocol["release_sha"],
            "previous_lead": lead,
            "selected_policies": chosen,
        },
        "ensemble_sha",
    )
    return ArtifactStore(OUTPUT).write_json(
        f"registries/{value['ensemble_sha']}.json", value
    )


def _observe(path, day, rid, *, now, stage, registry, trial):
    if not path.exists():
        return None, "missing_component"
    result = _read(path, "observation_sha")
    p, q = result["production"], result["candidate"]
    for f in (p, q):
        serving.validate_forecast(f, day, rid, now=now)
    stored = serving.read_forecast(
        serving.forecast_path(ROOT, day, rid, model=serving.REFINED_MODEL),
        day,
        rid,
        now=now,
    )
    stamp = dt.datetime.fromisoformat(q["computed_at"])
    deadline = dt.datetime.fromisoformat(result["post_deadline"])
    card = pd.DataFrame(
        {"track_code": [result["track_code"]], "distance": [result["distance"]]}
    )
    pinned_code = registry["inference_sources"][_relative(Path(shadow.__file__))]
    common.require(
        result["registry_sha"] == registry["registry_sha"]
        and result["candidate_id"] == trial["id"]
        and result["model_sha256"] == trial["files"]["model.txt"]["sha256"]
        and result["feature_spec_sha256"] == trial["files"]["inputs.json"]["sha256"]
        and result["runner_code_sha256"] == pinned_code
        and stored["forecast_sha"] == p["forecast_sha"]
        and research.lite._masks(card, np.array([1]))[trial["scope"]][0]
        and p["input_sha"] == q["input_sha"]
        and p["input_as_of"] == q["input_as_of"]
        and p["release_sha"] == q["release_sha"] == registry["production_release_sha"]
        and p["post_at"] == q["post_at"]
        and shadow._keys(p) == shadow._keys(q)
        and dt.datetime.fromisoformat(p["computed_at"])
        <= stamp
        < deadline
        <= dt.datetime.fromisoformat(p["post_at"]),
        "ENSEMBLE_SHADOW_COMPONENT_MISMATCH",
    )
    if stamp < stage:
        return None, "component_before_ensemble_freeze"
    return result, None


def _band(track, length):
    common.require(
        track == 1 and type(length) is int and length > 0,
        "ENSEMBLE_SHADOW_ROUTE_MISMATCH",
    )
    if length <= 1400:
        return 0
    if length <= 2000:
        return 1
    return 2


def _matrix(prediction):
    return np.asarray(
        [[row[m] for m in serving.PROBABILITIES] for row in prediction["horses"]]
    )


def _scored_rows(records):
    rows = pd.concat([v[0] for v in records], ignore_index=True)
    labels = research.refine.prev._fast_layout(rows)
    if not len(labels[4]):
        return None
    sizes = labels[0]
    names = ("production", "previous_lead", "ensemble")
    events = {
        name: research._metrics(np.concatenate([v[i] for v in records]), labels)
        for i, name in enumerate(names, 1)
    }
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    return {
        "races": len(records),
        "dates": len(set(days)),
        "metrics": {k: research.a._summarize(v) for k, v in events.items()},
        "day95": {
            name: research._day_interval(events["ensemble"], events[name], days)
            for name in names[:2]
        },
        "sources": [v[4] for v in records],
    }


def score(registry_path, start, end, output, *, clock):
    plan = _read(registry_path, "ensemble_sha")
    _require_file(plan["scoring_code"])
    _require_file(plan["metric_code"])
    registry = _read(_require_file(plan["component_registry"]), "registry_sha")
    report = _read(_require_file(plan["report"]), "report_sha")
    stage = dt.datetime.fromisoformat(plan["created_at"])
    now = clock()
    common.require(
        start <= end
        and stage <= now
        and registry["registry_sha"] == plan["component_registry_sha"]
        and plan["previous_lead"] == report["anchor"],
        "ENSEMBLE_SHADOW_PLAN_CHANGED",
    )
    candidates = {t["id"]: t for t in registry["candidates"]}
    anchor = plan["previous_lead"]
    root = shadow.SHADOW / "observations" / registry["registry_sha"]
    outcomes = defaultdict(list)
    skipped = Counter()
    seen = 0
    for path in sorted(root.glob(f"*/{anchor}/*.json")):
        day = dt.date.fromisoformat(path.parent.parent.name)
        rid = path.stem
        if not start <= day <= end:
            continue
        seen += 1
        lead, reason = _observe(
            path,
            day,
            rid,
            now=now,
            stage=stage,
            registry=registry,
            trial=candidates[anchor],
        )
        if reason:
            skipped[reason] += 1
            continue
        p, q = lead["production"], lead["candidate"]
        band = _band(lead["track_code"], lead["distance"])
        official, reason = c._settled_field(
            day.isoformat(),
            rid,
            dt.datetime.fromisoformat(p["post_at"]),
            set(shadow._keys(p)),
            now,
            None,
        )
        if reason:
            skipped[reason] += 1
            continue
        labels, settlement_sha = official
        keys = pd.DataFrame(shadow._keys(p), columns=c.KEYS[2:])
        rows = keys.merge(labels, on=c.KEYS[2:], how="inner", validate="one_to_one")
        base, ref = (_matrix(f) for f in (p, q))
        for trial in plan["selected_policies"]:
            alt = trial["components"][band]
            component = lead
            if alt != anchor:
                component, reason = _observe(
                    path.parent.parent / alt / path.name,
                    day,
                    rid,
                    now=now,
                    stage=stage,
                    registry=registry,
                    trial=candidates[alt],
                )
                if reason:
                    skipped[reason] += 1
                    continue
            common.require(
                component["production"]["forecast_sha"] == p["forecast_sha"]
                and (component["track_code"], component["distance"])
                == (lead["track_code"], lead["distance"]),
                "ENSEMBLE_SHADOW_COMPONENT_BASELINE_MISMATCH",
            )
            weight = trial["weight"]
            values = (1 - weight) * ref + weight * _matrix(component["candidate"])
            research._probability_contract(values, np.array([len(rows)]))
            sources = {
                "race_date": day.isoformat(),
                "race_id": rid,
                "settlement_sha": settlement_sha,
                "anchor_observation_sha": lead["observation_sha"],
                "component_observation_sha": component["observation_sha"],
            }
            outcomes[trial["id"]].append((rows, base, ref, values, sources))
    board = {
        k: scored
        for k, v in outcomes.items()
        if (scored := _scored_rows(v)) is not None
    }
    result = common.seal(
        {
            "ensemble_sha": plan["ensemble_sha"],
            "first_day": start.isoformat(),
            "last_day": end.isoformat(),
            "anchor_records": seen,
            "exclusions": dict(skipped),
            "scores": board,
        },
        "score_sha",
    )
    return ArtifactStore(output.resolve()).write_json("report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("prepare")
    register.add_argument("--study", type=Path, required=True)
    register.add_argument("--components", type=Path, required=True)
    gate = sub.add_parser("score")
    gate.add_argument("--registry", type=Path, required=True)
    gate.add_argument("--start", type=dt.date.fromisoformat, required=True)
    gate.add_argument("--end", type=dt.date.fromisoformat, required=True)
    gate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def clock():
        return dt.datetime.now(dt.UTC)

    if args.action == "prepare":
        print(prepare(args.study, args.components, clock=clock))
    else:
        print(score(args.registry, args.start, args.end, args.output, clock=clock))


if __name__ == "__main__":
    main()
