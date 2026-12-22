"""Capture and score the frozen 12.5% preceding-season dirt update in parallel."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import stable_dirt_distance_release as distance_release
from . import stable_dirt_release as dirt_release

ROOT = common.ROOT
STUDY = (
    ROOT
    / "artifacts/jrdb-morning-dataset/stable-dirt-previous-season-strict-20261201-v1"
)
OUTPUT = ROOT / "artifacts/source-exclusive180/stable-dirt-season-shadow"
MODEL_PATH = STUDY / "2026/model.txt"
SPEC_PATH = STUDY / "2026/inputs.json"
SHARE = 0.125
RULE = common.digest(["previous_season", SHARE])
KEYS = ["horse_id", "horse_number"]
METRICS = distance_release.METRICS


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def prepare(*, clock):
    now = clock()
    active = serving.distance_activation(ROOT, now=now)
    release_path = serving.distance_release_path(ROOT)
    release = _sealed(release_path, "release_sha")
    report = _sealed(STUDY / "report.json", "report_sha")
    registration = _sealed(STUDY / "registration.json", "registration_sha")
    common.require(
        active
        and active["release_sha"] == release["release_sha"]
        and report["source_pins"][str(release_path)] == common.file_sha(release_path)
        and registration["registration_sha"] == report["registration_sha"]
        and report["fit"]["last_training_day"]
        == report["strict_cutoff"]
        == "2025-12-27"
        and report["fit"]["days_between"] >= 8
        and report["fit"]["model_sha256"] == report["outputs"]["2026/model.txt"],
        "DIRT_SEASON_SHADOW_RESEARCH_CHANGED",
    )
    for period in ("2026", "morning"):
        study = next(r for r in report["evidence"][period]["rules"] if r["id"] == RULE)
        common.require(
            all(
                v < 0 for v in study["delta"]["previous_25_50_50"]["all_dirt"].values()
            ),
            "DIRT_SEASON_SHADOW_RULE_CHANGED",
        )
    files = {
        "model": report["outputs"]["2026/model.txt"],
        "inputs": report["outputs"]["2026/inputs.json"],
    }
    common.require(
        common.file_sha(MODEL_PATH) == files["model"]
        and common.file_sha(SPEC_PATH) == files["inputs"],
        "DIRT_SEASON_SHADOW_MODEL_CHANGED",
    )
    path = OUTPUT / "registry.json"
    identity = {
        "release_sha": release["release_sha"],
        "effective_date": active["effective_date"],
        "research_sha": report["report_sha"],
        "rule": RULE,
        "replacement_share": SHARE,
        "files": files,
        "code_sha": common.file_sha(Path(__file__)),
    }
    with common.lock(OUTPUT / "registry.lock"):
        if path.exists():
            prior = _sealed(path, "registry_sha")
            common.require(
                all(prior[k] == v for k, v in identity.items()),
                "DIRT_SEASON_SHADOW_REGISTRY_CHANGED",
            )
            return path
        plan = common.seal(
            {**identity, "registered_at": now.isoformat()}, "registry_sha"
        )
        return ArtifactStore(OUTPUT).write_json(path.name, plan)


def _plan():
    plan = _sealed(OUTPUT / "registry.json", "registry_sha")
    common.require(
        plan["code_sha"] == common.file_sha(Path(__file__))
        and plan["rule"] == RULE
        and plan["replacement_share"] == SHARE,
        "DIRT_SEASON_SHADOW_REGISTRY_CHANGED",
    )
    return plan


def _store(plan):
    return ArtifactStore(OUTPUT / "observations" / plan["registry_sha"])


def pending(active, day, rows):
    if not (OUTPUT / "registry.json").is_file():
        return None, set()
    plan = _plan()
    common.require(
        active["release_sha"] == plan["release_sha"]
        and active["effective_date"] == plan["effective_date"],
        "DIRT_SEASON_SHADOW_BASELINE_CHANGED",
    )
    store = _store(plan)
    return plan, {
        race
        for race in rows.loc[rows.track_code.eq(2), "race_id"].unique()
        if not store.path(f"{day}/{race}.json").is_file()
    }


def _specialist(plan, rows, sizes, *, original_spec):
    spec = common.read(dirt_release._file(SPEC_PATH, plan["files"]["inputs"]))
    model = lgb.Booster(
        model_file=str(dirt_release._file(MODEL_PATH, plan["files"]["model"]))
    )
    common.require(
        all(spec[k] == original_spec[k] for k in ("numeric", "categorical"))
        and model.feature_name() == spec["numeric"] + spec["categorical"]
        and model.num_trees() == dirt_release.TREES,
        "DIRT_SEASON_SHADOW_FEATURES_CHANGED",
    )
    scores = model.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
    refine = dirt_release.refinement
    return refine._marginals(
        scores + refine._offset(rows), sizes, dirt_release.TEMPERATURES
    )


def _blend(incumbent, base, specialist, metres):
    bands = np.searchsorted(distance_release.LIMITS, metres, side="left")
    weights = np.asarray(distance_release.WEIGHTS)[bands, None]
    updated = base + weights * (specialist - base)
    return np.clip(incumbent + SHARE * (updated - incumbent), 0, 1)


def _values(horses):
    return np.asarray([[r[k] for k in serving.PROBABILITIES] for r in horses])


def _keys(horses):
    return [tuple(r[k] for k in KEYS) for r in horses]


def _check_pair(plan, incumbent, proof, supplied_at, horses, now):
    captured = datetime.fromisoformat(supplied_at)
    registered = datetime.fromisoformat(plan["registered_at"])
    computed = datetime.fromisoformat(incumbent["computed_at"])
    common.require(
        incumbent["model_version"] == serving.DISTANCE_MODEL
        and incumbent["release_sha"] == proof["release_sha"] == plan["release_sha"]
        and incumbent["input_sha"] == proof["input_sha"]
        and incumbent["input_as_of"] == proof["as_of"]
        and proof["target_market_prices_used"] is False
        and incumbent["race_date"] >= plan["effective_date"]
        and registered <= computed <= captured <= now
        and _keys(incumbent["horses"]) == _keys(horses),
        "DIRT_SEASON_SHADOW_PAIR_CHANGED",
    )
    candidate = {k: v for k, v in incumbent.items() if k != "forecast_sha"}
    candidate.update(computed_at=supplied_at, horses=horses)
    serving.validate_forecast(
        common.seal(candidate, "forecast_sha"),
        date.fromisoformat(incumbent["race_date"]),
        incumbent["race_id"],
        now=now,
    )


def capture(plan, day, races, projection, base, published, rows, proof, *, clock):
    enriched, sizes, original_spec = projection
    from . import stable_forecast as forecast

    keys = forecast.rank.KEYS
    dirt = rows.track_code.eq(2).to_numpy()
    common.require(
        enriched[keys].equals(rows.loc[dirt, keys].reset_index(drop=True)),
        "DIRT_SEASON_SHADOW_FIELD_CHANGED",
    )
    selected = enriched.race_id.isin(races).to_numpy()
    race_selected = selected[np.r_[0, sizes.cumsum()[:-1]]]
    selected_sizes = sizes[race_selected]
    field = enriched.loc[selected].reset_index(drop=True)
    new = _specialist(plan, field, selected_sizes, original_spec=original_spec)
    baseline = published[dirt][selected]
    predicted = _blend(
        baseline, base[dirt][selected], new, field.distance.to_numpy(dtype=int)
    )
    fields = field[keys].assign(
        **dict(zip(serving.PROBABILITIES, predicted.T, strict=True))
    )
    store = _store(plan)
    counts = Counter()
    field_baselines = np.split(baseline, selected_sizes.cumsum()[:-1])
    for (rid, horses), original in zip(
        fields.groupby("race_id", sort=False), field_baselines, strict=True
    ):
        path = serving.forecast_path(ROOT, day, rid, model=serving.DISTANCE_MODEL)
        captured = clock()
        if not path.is_file():
            counts["no_baseline"] += 1
            continue
        try:
            incumbent = serving.read_forecast(path, day, rid, now=captured)
        except (OSError, ValueError, TypeError, KeyError):
            counts["invalid_baseline"] += 1
            continue
        if captured >= datetime.fromisoformat(incumbent["post_at"]):
            counts["past_post"] += 1
            continue
        if datetime.fromisoformat(incumbent["computed_at"]) < datetime.fromisoformat(
            plan["registered_at"]
        ):
            counts["baseline_before_registration"] += 1
            continue
        if incumbent["input_sha"] != proof["input_sha"]:
            counts["different_snapshot"] += 1
            continue
        pair = horses[[*KEYS, *serving.PROBABILITIES]].to_dict("records")
        common.require(
            len(pair) == len(original)
            and np.allclose(_values(incumbent["horses"]), original, atol=1e-12, rtol=0),
            "DIRT_SEASON_SHADOW_BASELINE_PROBABILITIES_CHANGED",
        )
        _check_pair(plan, incumbent, proof, captured.isoformat(), pair, captured)
        value = common.seal(
            {
                "registry_sha": plan["registry_sha"],
                "input_sha": proof["input_sha"],
                "baseline_forecast_sha": incumbent["forecast_sha"],
                "captured_at": captured.isoformat(),
                "race_date": day.isoformat(),
                "race_id": rid,
                "candidate_horses": pair,
            },
            "observation_sha",
        )
        store.write_json(f"{day}/{rid}.json", value)
        counts["captured"] += 1
    return {
        "status": "DIRT_SEASON_SHADOW_CAPTURE",
        "races_considered": len(races),
        **counts,
    }


def _summary(records):
    from . import stable_dirt_training_robustness as t

    rows = pd.concat([r[0] for r in records], ignore_index=True)
    labels = t.d.refine.prev._fast_layout(rows)
    days = rows.race_date.to_numpy()[np.r_[0, labels[0].cumsum()[:-1]]]
    previous, updated = [
        t.a._events(rows, np.concatenate([r[i] for r in records]), labels)
        for i in (1, 2)
    ]
    a, b = [t.a._summarize(metrics) for metrics in (previous, updated)]
    return {
        "races": len(labels[0]),
        "days": len(set(days)),
        "place_runners": len(labels[4]),
        "baseline": {m: a[m] for m in METRICS},
        "candidate": {m: b[m] for m in METRICS},
        "delta": {m: b[m] - a[m] for m in METRICS},
        "paired_day95": t.d._paired(
            updated, previous, np.ones(len(days), dtype=bool), days
        )
        if len(set(days)) >= 2
        else None,
    }


def score(start, end, output, *, clock):
    from . import stable_slot_search as settlement

    plan = _plan()
    now = clock()
    common.require(
        start <= end and now >= datetime.fromisoformat(plan["registered_at"]),
        "DIRT_SEASON_SHADOW_SCORE_RANGE",
    )
    records, evidence, excluded = [], [], Counter()
    for path in sorted(_store(plan).root.glob("????-??-??/*.json")):
        day, rid = date.fromisoformat(path.parent.name), path.stem
        if not start <= day <= end:
            continue
        value = _sealed(path, "observation_sha")
        original = serving.forecast_path(ROOT, day, rid, model=serving.DISTANCE_MODEL)
        incumbent = serving.read_forecast(original, day, rid, now=now)
        proof = _sealed(
            original.parent / "inputs" / f"{incumbent['input_sha']}.json", "input_sha"
        )
        common.require(
            value["registry_sha"] == plan["registry_sha"]
            and value["race_date"] == day.isoformat()
            and value["race_id"] == rid
            and value["input_sha"] == incumbent["input_sha"]
            and value["baseline_forecast_sha"] == incumbent["forecast_sha"],
            "DIRT_SEASON_SHADOW_OBSERVATION_CHANGED",
        )
        horses = value["candidate_horses"]
        _check_pair(plan, incumbent, proof, value["captured_at"], horses, now)
        keys = _keys(horses)
        result, reason = settlement._settled_field(
            day.isoformat(),
            rid,
            datetime.fromisoformat(incumbent["post_at"]),
            set(keys),
            now,
            None,
        )
        if reason:
            excluded[reason] += 1
            continue
        frame, sha = result
        if not frame.place_training_eligible.all():
            excluded["place_settlement_unavailable"] += 1
            continue
        frame = pd.DataFrame(keys, columns=KEYS).merge(
            frame, on=KEYS, validate="one_to_one"
        )
        records.append((frame, _values(incumbent["horses"]), _values(horses)))
        evidence.append(
            {
                "race_id": rid,
                "observation_sha": value["observation_sha"],
                "settlement_sha": sha,
            }
        )
    result = common.seal(
        {
            "registry_sha": plan["registry_sha"],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "captured_races": len(records) + sum(excluded.values()),
            "scored_races": len(records),
            "metrics": _summary(records) if records else None,
            "excluded": dict(excluded),
            "evidence": evidence,
        },
        "score_sha",
    )
    if output is None:
        return result
    return ArtifactStore(output.resolve()).write_json(
        f"{result['score_sha']}.json", result
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    cli.add_parser("prepare")
    scoring = cli.add_parser("score")
    scoring.add_argument("--start", type=date.fromisoformat, required=True)
    scoring.add_argument("--end", type=date.fromisoformat, required=True)
    scoring.add_argument("--output", type=Path)
    args = parser.parse_args()

    def now():
        return datetime.now(UTC)

    print(
        prepare(clock=now)
        if args.command == "prepare"
        else score(args.start, args.end, args.output, clock=now)
    )
