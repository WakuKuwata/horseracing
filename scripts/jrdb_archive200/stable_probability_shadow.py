"""Save and score pre-race candidate probabilities beside sealed production forecasts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184 import common

from . import stable_forecast as forecast
from . import stable_lite_probability_search as lite
from . import refine_stable_features as fields

ROOT = forecast.ROOT
SHADOW = ROOT / "artifacts/source-exclusive180/stable-probability-shadow"
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
METRICS = lite.METRICS


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _inference_files():
    modules = (forecast, fields, lite, lite.s, lite.refine, serving)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {str(path.relative_to(ROOT)): common.file_sha(path) for path in paths}


def _candidate_path(root, record):
    rel = Path(record["path"])
    common.require(
        not rel.is_absolute() and ".." not in rel.parts, "SHADOW_CANDIDATE_PATH"
    )
    path = root / rel
    common.require(common.file_sha(path) == record["sha256"], "SHADOW_CANDIDATE_HASH")
    return path


def _review_candidates(folder, report, selection):
    mapping = {
        (year, trial["id"]): (scope["production"], trial["metrics"])
        for year, results in report["replays"].items()
        for scope in results["scopes"].values()
        for trial in scope["trials"]
    }
    morning = report["saved_morning"]["scopes"]
    candidates = []
    for trial in selection["candidates"]:
        scope = trial["scope"]
        if scope not in morning:
            continue
        baseline = morning[scope]["production"]
        observed = next(
            v["metrics"] for v in morning[scope]["trials"] if v["id"] == trial["id"]
        )
        deltas = {
            year: {k: value[k] - base[k] for k in METRICS}
            for year in report["replays"]
            for base, value in [mapping[year, trial["id"]]]
        }
        deltas["saved_morning"] = {k: observed[k] - baseline[k] for k in METRICS}
        history = all(deltas[y][k] < 0 for y in report["replays"] for k in METRICS)
        retained = (
            history or trial["id"] == selection["recommendations"][scope]["balanced"]
        )
        if not retained:
            continue
        model_root = Path("2026/models") / Path(*lite._key(trial))
        files = {}
        for n in ("model.txt", "inputs.json"):
            path = model_root / n
            sha = report["outputs"][str(path)]
            common.require(
                common.file_sha(folder / path) == sha,
                "SHADOW_RESEARCH_ARTIFACT_CHANGED",
            )
            files[n] = {"path": str((folder / path).relative_to(ROOT)), "sha256": sha}
        candidates.append(
            {
                **trial,
                "files": files,
                "history_all_heads_better": history,
                "saved_morning_races": morning[scope]["races"],
                "deltas": deltas,
            }
        )
    return candidates


def prepare(research, *, clock):
    research = research.resolve()
    report = _sealed(research / "report.json", "report_sha")
    reg = _sealed(research / "registration.json", "registration_sha")
    selection = _sealed(research / "selection.json", "selection_sha")
    common.require(
        report["registration_sha"] == reg["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"],
        "SHADOW_RESEARCH_CHANGED",
    )
    now = clock()
    active = serving.active_release(ROOT, now=now)
    common.require(
        active and active["release_sha"] == reg["release_sha"], "SHADOW_RELEASE_CHANGED"
    )
    models = _review_candidates(research, report, selection)
    common.require(models, "SHADOW_NO_FROZEN_MODELS")
    registry = common.seal(
        {
            "schema": "jrdb-probability-shadow-v1",
            "created_at": now.isoformat(),
            "production_release_sha": reg["release_sha"],
            "research_report_sha": report["report_sha"],
            "research_report_file_sha": common.file_sha(research / "report.json"),
            "morning_settings_sha256": common.file_sha(SETTINGS),
            "inference_sources": _inference_files(),
            "morning_only": True,
            "scope": "research forecasts only",
            "candidates": models,
        },
        "registry_sha",
    )
    store = ArtifactStore(SHADOW)
    return store.write_json(f"registries/{registry['registry_sha']}.json", registry)


def _card(settings, day, proof):
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = _sealed(directory / "pipeline-state.json", "state_sha")
    source = Path(state["collection_path"])
    common.require(
        source.parent.parent == directory
        and common.file_sha(source) == state["collection_file_sha"],
        "SHADOW_PRODUCTION_COLLECTION_UNPROVEN",
    )
    cutoff = dt.datetime.fromisoformat(proof["as_of"])
    members = forecast._member_subset(source.parent, cutoff)
    common.require(
        {kind: forecast.morning.reference(x) for kind, x in members.items()}
        == proof["morning"],
        "SHADOW_ORIGINAL_MORNING_INPUT_DIFFERS",
    )
    programs = forecast._prepare(
        forecast.NativeEntryBundle(
            day,
            tuple(
                forecast.ApprovedRaw(
                    k,
                    f"{k}{day:%y%m%d}.txt",
                    members[k].raw,
                    proof["morning"][k]["member_sha256"],
                )
                for k in sorted(forecast.morning.KINDS)
            ),
        ),
        day,
    )
    rows = forecast.morning.build_features(day, members, cutoff)
    return rows, programs, cutoff


def _baseline_rows(rows, races, history_path, history_release, day, cutoff, metadata):
    eligible = (
        rows.entry_status.eq("started")
        & rows.track_code.isin((1, 2))
        & rows.field_size.ge(3)
    )
    rows = rows.loc[eligible & rows.race_id.isin(races)].reset_index(drop=True)
    common.require(set(rows.race_id) == set(races), "SHADOW_RACES_MISSING")
    recovered = metadata.get("recovered_prior_results", [])
    values, history, previous = forecast._history(
        history_release, history_path, rows, day, cutoff, recover=bool(recovered)
    )
    common.require(
        [item for item in history if not item.get("history_role")] == metadata["recent_formal_sed"]
        and [item for item in history if item.get("history_role")] == recovered
        and previous == metadata["previous_runs_sha"],
        "SHADOW_PRODUCTION_HISTORY_DIFFERS",
    )
    return values


def _keys(book):
    return [(r["horse_id"], r["horse_number"]) for r in book["horses"]]


def _align_production(rows, forecasts, programs, day):
    for rid, x in rows.groupby("race_id", sort=False):
        p = forecasts[rid]
        cards = programs[rid][0]
        common.require(
            dt.datetime.combine(day, cards.post_time, serving.JST)
            == dt.datetime.fromisoformat(p["post_at"])
            and list(x[forecast.rank.KEYS[2:]].itertuples(index=False, name=None))
            == _keys(p),
            "SHADOW_PRODUCTION_FIELD_DIFFERS",
        )


def _model(rows, candidate, native_spec, sizes):
    source = candidate["files"]
    spec = common.read(_candidate_path(ROOT, source["inputs.json"]))
    model = lgb.Booster(model_file=str(_candidate_path(ROOT, source["model.txt"])))
    common.require(
        spec["numeric"] == native_spec["numeric"]
        and spec["categorical"] == native_spec["categorical"]
        and model.feature_name() == spec["numeric"] + spec["categorical"]
        and spec["reference_offset"] == native_spec["reference_offset"] == 0.65
        and candidate["trees"] in spec["rounds"],
        "SHADOW_MODEL_FEATURES_DIFFERS",
    )
    x = forecast.design_matrix(rows, spec)
    score = model.predict(
        x, raw_score=True, num_iteration=candidate["trees"], num_threads=1
    )
    return lite.refine._marginals(
        score + lite.refine._offset(rows), sizes, spec["temperatures"]
    )


def _entry(
    registry, production, candidate, probabilities, now, deadline, track, length
):
    candidate_rows = [
        {
            **{k: r[k] for k in ("horse_id", "horse_number")},
            **dict(zip(serving.PROBABILITIES, p, strict=True)),
        }
        for r, p in zip(production["horses"], probabilities.tolist(), strict=True)
    ]
    prospect = common.seal(
        {
            **{k: v for k, v in production.items() if k != "forecast_sha"},
            "horses": candidate_rows,
            "computed_at": now.isoformat(),
        },
        "forecast_sha",
    )
    when = dt.datetime.fromisoformat(production["post_at"])
    common.require(
        dt.datetime.fromisoformat(production["computed_at"]) <= now < deadline <= when,
        "SHADOW_OUTSIDE_WINDOW",
    )
    serving.validate_forecast(
        prospect,
        dt.date.fromisoformat(production["race_date"]),
        production["race_id"],
        now=now,
    )
    return common.seal(
        {
            "registry_sha": registry["registry_sha"],
            "candidate_id": candidate["id"],
            "model_sha256": candidate["files"]["model.txt"]["sha256"],
            "feature_spec_sha256": candidate["files"]["inputs.json"]["sha256"],
            "runner_code_sha256": common.file_sha(Path(__file__)),
            "post_deadline": deadline.isoformat(),
            "track_code": int(track),
            "distance": int(length),
            "production": production,
            "candidate": prospect,
        },
        "observation_sha",
    )


def capture(registry_path, day, *, clock, replay=False, settings_path=SETTINGS):
    registry = _sealed(registry_path, "registry_sha")
    if replay:
        return _capture(registry, day, clock, settings_path, True)
    with common.lock(
        SHADOW / "locks" / f"{day.isoformat()}-{registry['registry_sha']}.lock"
    ):
        return _capture(registry, day, clock, settings_path, False)


def _capture(registry, day, clock, settings_path, replay):
    settings = _sealed(settings_path, "settings_sha")
    common.require(
        registry["morning_settings_sha256"] == common.file_sha(settings_path)
        and registry["inference_sources"] == _inference_files(),
        "SHADOW_INFERENCE_SOURCES_CHANGED",
    )
    now = clock()
    common.require(
        replay or now.astimezone(serving.JST).date() == day, "SHADOW_DAY_IS_NOT_TODAY"
    )
    staged = dt.datetime.fromisoformat(registry["created_at"])
    release_path = serving.refined_release_path(ROOT)
    release = _sealed(release_path, "release_sha")
    active = serving.active_release(ROOT, now=now)
    common.require(
        active
        and active["release_sha"]
        == release["release_sha"]
        == registry["production_release_sha"]
        and (replay or staged <= now),
        "SHADOW_PRODUCTION_RELEASE_DIFFERS",
    )
    root = serving.forecast_path(
        ROOT, day, "202601010101", model=serving.REFINED_MODEL
    ).parent
    proofs = defaultdict(dict)
    for p in sorted(root.glob("*.json")):
        doc = serving.read_forecast(p, day, p.stem, now=now)
        if doc["release_sha"] == release["release_sha"] and (
            replay or now < dt.datetime.fromisoformat(doc["post_at"])
        ):
            proofs[doc["input_sha"]][doc["race_id"]] = doc
    if not proofs:
        return {
            "status": "NO_ELIGIBLE_PRODUCTION_FORECASTS",
            "day": day.isoformat(),
            "writes": 0,
        }
    for n in ("model.txt", "model-inputs.json"):
        common.require(
            common.file_sha(release_path.with_name(n)) == release["files"][n],
            "SHADOW_RELEASE_BYTES",
        )
    native = common.read(release_path.with_name("model-inputs.json"))
    model = lgb.Booster(model_file=str(release_path.with_name("model.txt")))
    hp = serving.artifact_root(ROOT) / "release/manifest.json"
    history = _sealed(hp, "release_sha")
    common.require(
        history["release_sha"] == release["history_release_sha"],
        "SHADOW_HISTORY_RELEASE_DIFFERS",
    )
    store = (
        None
        if replay
        else ArtifactStore(
            SHADOW / "observations" / registry["registry_sha"] / day.isoformat()
        )
    )
    existing = Counter()
    counts = Counter()
    for sha, forecasts in sorted(proofs.items()):
        meta = _sealed(root / "inputs" / f"{sha}.json", "input_sha")
        common.require(
            meta["input_sha"] == sha
            and meta["release_sha"] == release["release_sha"]
            and meta["target_market_prices_used"] is False,
            "SHADOW_BASE_INPUT_CHANGED",
        )
        rows, programs, cutoff = _card(settings, day, meta)
        ids = set(forecasts)
        frame = _baseline_rows(rows, ids, hp, history, day, cutoff, meta)
        _align_production(frame, forecasts, programs, day)
        sizes = forecast.odds.sizes_from_ids(frame.race_id.to_numpy())
        positions = np.r_[0, sizes.cumsum()[:-1]]
        keys = frame.race_id.to_numpy()[positions]
        baseline = forecast._predict(frame, native, model, sizes)
        exact = np.asarray(
            [
                [r[k] for k in serving.PROBABILITIES]
                for rid in keys
                for r in forecasts[rid]["horses"]
            ]
        )
        common.require(
            np.allclose(exact, baseline, atol=1e-12, rtol=0),
            "SHADOW_BASELINE_REPRODUCTION_DIFFERS",
        )
        input_rows = fields._field_context(frame)
        masks = lite._masks(frame, sizes)
        posts = {
            rid: dt.datetime.fromisoformat(p["post_at"]) for rid, p in forecasts.items()
        }
        official = posts
        if not replay:
            from scripts.jrdb_morning184.scheduler import NativeBackend

            official = NativeBackend().posts(settings, day, posts)
        for candidate in registry["candidates"]:
            gate = masks[candidate["scope"]]
            if not gate.any():
                continue
            p = _model(input_rows, candidate, native, sizes)
            blended = lite.s._mix(exact, p, gate, sizes, candidate["weight"])
            for start, size, rid in zip(
                positions[gate], sizes[gate], keys[gate], strict=True
            ):
                base = forecasts[rid]
                computed = clock()
                if replay:
                    # Numerical rehearsal of the record contract without writing a forward observation.
                    computed = dt.datetime.fromisoformat(base["computed_at"])
                deadline = min(posts[rid], official[rid])
                if computed >= deadline:
                    continue
                card = frame.iloc[start]
                receipt = _entry(
                    registry,
                    base,
                    candidate,
                    blended[start : start + size],
                    computed,
                    deadline,
                    card.track_code,
                    card.distance,
                )
                if not replay:
                    name = f"{candidate['id']}/{rid}.json"
                    target = store.path(name)
                    if target.exists():
                        sealed = _sealed(target, "observation_sha")
                        common.require(
                            sealed["production"]["forecast_sha"] == base["forecast_sha"]
                            and sealed["candidate_id"] == candidate["id"]
                            and sealed["registry_sha"] == registry["registry_sha"],
                            "SHADOW_EXISTING_PAIR_DIFFERS",
                        )
                        existing[candidate["id"]] += 1
                        continue
                    store.write_json(name, receipt)
                counts[candidate["id"]] += 1
    return {
        "status": "REPLAY_COMPLETE" if replay else "SHADOW_CAPTURE_COMPLETE",
        "day": day.isoformat(),
        "production_races_verified": sum(len(v) for v in proofs.values()),
        "candidate_races": dict(counts),
        "existing": dict(existing),
        "writes": 0 if replay else sum(counts.values()),
    }


def score(registry_path, start, end, output, *, clock):
    registry = _sealed(registry_path, "registry_sha")
    common.require(start <= end, "SHADOW_SCORE_DATE_RANGE_INVALID")
    now = clock()
    target = SHADOW / "observations" / registry["registry_sha"]
    data = defaultdict(list)
    skipped = Counter()
    opened = 0
    for path in sorted(target.glob("*/*/*.json")):
        day = dt.date.fromisoformat(path.parent.parent.name)
        if not start <= day <= end:
            continue
        r = _sealed(path, "observation_sha")
        opened += 1
        common.require(
            r["registry_sha"] == registry["registry_sha"]
            and r["candidate_id"] == path.parent.name,
            "SHADOW_SCORE_EVIDENCE_DIFFERS",
        )
        model = next(x for x in registry["candidates"] if x["id"] == r["candidate_id"])
        p, q = r["production"], r["candidate"]
        for v in (p, q):
            serving.validate_forecast(v, day, path.stem, now=now)
        original = serving.forecast_path(
            ROOT, day, path.stem, model=serving.REFINED_MODEL
        )
        signed = serving.read_forecast(original, day, path.stem, now=now)
        card = pd.DataFrame(
            {"track_code": [r["track_code"]], "distance": [r["distance"]]}
        )
        computed = dt.datetime.fromisoformat(q["computed_at"])
        deadline = dt.datetime.fromisoformat(r["post_deadline"])
        common.require(
            p["release_sha"] == q["release_sha"] == registry["production_release_sha"]
            and p["forecast_sha"] == signed["forecast_sha"]
            and p["input_sha"] == q["input_sha"]
            and p["input_as_of"] == q["input_as_of"]
            and p["post_at"] == q["post_at"]
            and _keys(p) == _keys(q)
            and computed >= dt.datetime.fromisoformat(registry["created_at"])
            and dt.datetime.fromisoformat(p["computed_at"])
            <= computed
            < deadline
            <= dt.datetime.fromisoformat(p["post_at"])
            and lite._masks(card, np.array([1]))[model["scope"]][0]
            and r["runner_code_sha256"]
            == registry["inference_sources"][str(Path(__file__).relative_to(ROOT))]
            and r["model_sha256"] == model["files"]["model.txt"]["sha256"]
            and r["feature_spec_sha256"] == model["files"]["inputs.json"]["sha256"],
            "SHADOW_SCORE_PAIR_DIFFERS",
        )
        settled, problem = lite.c._settled_field(
            day.isoformat(),
            path.stem,
            dt.datetime.fromisoformat(p["post_at"]),
            set(_keys(p)),
            now,
            None,
        )
        if problem:
            skipped[problem] += 1
            continue
        frame, sha = settled
        keys = pd.DataFrame(_keys(p), columns=lite.c.KEYS[2:])
        frame = keys.merge(
            frame, on=lite.c.KEYS[2:], how="inner", validate="one_to_one"
        )
        pairs = [
            np.asarray([[r[k] for k in serving.PROBABILITIES] for r in b["horses"]])
            for b in (p, q)
        ]
        data[r["candidate_id"]].append((frame, *pairs, sha, r["observation_sha"]))
    board = {}
    for key, records in data.items():
        frame = pd.concat([v[0] for v in records], ignore_index=True)
        labels = lite.refine.prev._fast_layout(frame)
        _, _, _, _, idx, _ = labels
        if not len(idx):
            skipped["place_settlement_unavailable"] += len(records)
            continue
        days = frame.race_date.to_numpy()[np.r_[0, labels[0].cumsum()[:-1]]]
        ep, eq = [
            lite.a._events(frame, np.concatenate([v[i] for v in records]), labels)
            for i in (1, 2)
        ]
        m, n = lite.a._summarize(ep), lite.a._summarize(eq)
        board[key] = {
            "races": len(records),
            "place_runners": len(idx),
            "race_days": len(set(days)),
            "production": {k: m[k] for k in METRICS},
            "candidate": {k: n[k] for k in METRICS},
            "day95": {
                k: v
                for k, v in lite.a._day_bounds(eq, ep, days).items()
                if k in METRICS
            }
            if len(set(days)) >= 10
            else None,
            "settlements": [
                {"settlement_sha": v[3], "observation_sha": v[4]} for v in records
            ],
        }
    result = common.seal(
        {
            "registry_sha": registry["registry_sha"],
            "pairs_seen": opened,
            "excluded": dict(skipped),
            "candidates": board,
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
        "score_sha",
    )
    return ArtifactStore(output.resolve()).write_json("report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("prepare")
    stage.add_argument("--research", type=Path, required=True)
    for name in ("capture", "rehearse"):
        action = sub.add_parser(name)
        action.add_argument("--registry", type=Path, required=True)
        action.add_argument("--day", type=dt.date.fromisoformat, required=True)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("--registry", type=Path, required=True)
    evaluate.add_argument("--start", type=dt.date.fromisoformat, required=True)
    evaluate.add_argument("--end", type=dt.date.fromisoformat, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def clock():
        return dt.datetime.now(dt.UTC)

    if args.action == "prepare":
        print(prepare(args.research, clock=clock))
    elif args.action == "score":
        print(score(args.registry, args.start, args.end, args.output, clock=clock))
    else:
        print(
            capture(
                args.registry, args.day, clock=clock, replay=args.action == "rehearse"
            )
        )


if __name__ == "__main__":
    main()
