"""Save the frozen dirt residual alongside v5 and the fixed preceding-season candidate."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import stable_dirt_season_shadow as fixed

common, serving = fixed.common, fixed.serving
ROOT = fixed.ROOT
OUTPUT = ROOT / "artifacts/source-exclusive180/stable-dirt-residual-shadow"
STUDY = fixed.STUDY.with_name("stable-dirt-frozen-residual-20261201-v1")
RECIPE = {"panel": "tempo_context", "strength": 1.0, "trees": 24}
RULE = common.digest(RECIPE)
MODEL_FILES = ("2026/models/tempo_context.txt", "2026/models/tempo_context.json")


def _registry():
    plan = fixed._sealed(OUTPUT / "registry.json", "registry_sha")
    anchor = fixed._plan()
    common.require(
        plan["fixed_registry_sha"] == anchor["registry_sha"]
        and plan["release_sha"] == anchor["release_sha"]
        and plan["effective_date"] == anchor["effective_date"]
        and plan["rule"] == RULE
        and common.file_sha(Path(__file__)) == plan["code_sha"],
        "DIRT_RESIDUAL_SHADOW_REGISTRY_CHANGED",
    )
    return plan, anchor


def prepare(*, clock):
    now = clock()
    anchor = fixed._plan()
    active = serving.distance_activation(ROOT, now=now)
    report = fixed._sealed(STUDY / "report.json", "report_sha")
    selection = fixed._sealed(STUDY / "selection.json", "selection_sha")
    surface_path = serving.surface_release_path(ROOT)
    teacher = fixed._sealed(surface_path, "release_sha")
    base = serving.distance_release_path(ROOT)
    teacher_sha = teacher["files"]["model.txt"]
    training = fixed.common.read(STUDY / "2026/fit.json")
    common.require(
        active
        and active["release_sha"] == anchor["release_sha"]
        and active["effective_date"] == anchor["effective_date"]
        and active["surface_release_sha"] == teacher["release_sha"]
        and report["source_pins"][str(base)] == common.file_sha(base)
        and teacher_sha == common.file_sha(surface_path.with_name("model.txt"))
        and any(
            p.endswith("stable-dirt-previous-season-20261201-v1/2025/model.txt")
            and sha == teacher_sha
            for p, sha in report["source_pins"].items()
        )
        and report["registration_sha"] == selection["registration_sha"]
        and report["picks"] == selection["picks"]
        and {**RECIPE, "id": RULE} in selection["rules"]
        and all(
            RULE in report["all_four_passes"][k]
            for k in ("previous_25_50_50", "strict_12_5")
        )
        and training["residual_last_day"] == training["fit_cutoff"] == "2025-12-27",
        "DIRT_RESIDUAL_SHADOW_RESEARCH_CHANGED",
    )
    files = {name: report["outputs"][name] for name in MODEL_FILES}
    for name in (*MODEL_FILES, "2026/fit.json", "selection.json"):
        fixed.dirt_release._file(STUDY / name, report["outputs"][name])
    identity = {
        "research_sha": report["report_sha"],
        "release_sha": anchor["release_sha"],
        "effective_date": anchor["effective_date"],
        "fixed_registry_sha": anchor["registry_sha"],
        "teacher_model_sha": teacher_sha,
        "rule": RULE,
        "files": files,
        "code_sha": common.file_sha(Path(__file__)),
    }
    path = OUTPUT / "registry.json"
    with common.lock(OUTPUT / "registry.lock"):
        if path.exists():
            plan, _ = _registry()
            common.require(
                all(plan[k] == v for k, v in identity.items()),
                "DIRT_RESIDUAL_SHADOW_REGISTRY_CHANGED",
            )
            return path
        plan = common.seal(
            {**identity, "registered_at": now.isoformat()}, "registry_sha"
        )
        return fixed.ArtifactStore(OUTPUT).write_json(path.name, plan)


def _store(plan):
    return fixed.ArtifactStore(OUTPUT / "observations" / plan["registry_sha"])


def pending(active, day, rows):
    if not (OUTPUT / "registry.json").is_file():
        return None, set()
    plan, anchor = _registry()
    common.require(
        active["release_sha"] == plan["release_sha"]
        and active["effective_date"] == plan["effective_date"],
        "DIRT_RESIDUAL_SHADOW_BASELINE_CHANGED",
    )
    store = _store(plan)
    return (plan, anchor), {
        rid
        for rid in rows.loc[rows.track_code.eq(2), "race_id"].unique()
        if not store.path(f"{day}/{rid}.json").is_file()
    }


def _adjust(plan, rows, sizes, old_score, old_specialist, base, published):
    path, inputs = (
        fixed.dirt_release._file(STUDY / name, plan["files"][name])
        for name in MODEL_FILES
    )
    spec = common.read(inputs)
    model = lgb.Booster(model_file=str(path))
    common.require(
        model.feature_name() == spec["numeric"] + spec["categorical"]
        and model.num_trees() == RECIPE["trees"],
        "DIRT_RESIDUAL_SHADOW_FEATURES_CHANGED",
    )
    residual = model.predict(
        fixed.design_matrix(rows, spec), raw_score=True, num_threads=1
    )
    dirt = fixed.dirt_release
    updated = dirt.refinement._marginals(
        old_score + RECIPE["strength"] * residual, sizes, dirt.TEMPERATURES
    )
    limits, weights = fixed.distance_release.LIMITS, fixed.distance_release.WEIGHTS
    band = np.searchsorted(limits, rows.distance.to_numpy(dtype=int), side="left")
    weight = np.asarray(weights)[band, None]
    common.require(
        np.allclose(
            base + weight * (old_specialist - base), published, atol=1e-12, rtol=0
        ),
        "DIRT_RESIDUAL_SHADOW_TEACHER_PROBABILITIES_CHANGED",
    )
    return np.clip(published + weight * (updated - old_specialist), 0, 1)


def _fixed_record(anchor, day, rid, incumbent, proof, now):
    path = fixed._store(anchor).path(f"{day}/{rid}.json")
    if not path.is_file():
        return None
    old = fixed._sealed(path, "observation_sha")
    common.require(
        old["registry_sha"] == anchor["registry_sha"]
        and old["input_sha"] == proof["input_sha"]
        and old["baseline_forecast_sha"] == incumbent["forecast_sha"]
        and old["race_date"] == day.isoformat()
        and old["race_id"] == rid,
        "DIRT_RESIDUAL_SHADOW_FIXED_RECORD_CHANGED",
    )
    fixed._check_pair(
        anchor, incumbent, proof, old["captured_at"], old["candidate_horses"], now
    )
    return old


def capture(registries, day, races, projection, base, published, rows, proof, *, clock):
    plan, anchor = registries
    enriched, sizes, _, old_score, old_specialist, teacher_sha = projection
    from . import stable_forecast as forecast

    keys = forecast.rank.KEYS
    dirt = rows.track_code.eq(2).to_numpy()
    common.require(
        plan["teacher_model_sha"] == teacher_sha
        and enriched[keys].equals(rows.loc[dirt, keys].reset_index(drop=True)),
        "DIRT_RESIDUAL_SHADOW_FIELD_CHANGED",
    )
    selected = enriched.race_id.isin(races).to_numpy()
    starts = np.r_[0, sizes.cumsum()[:-1]]
    selected_sizes = sizes[selected[starts]]
    field = enriched.loc[selected].reset_index(drop=True)
    baseline = published[dirt][selected]
    predicted = _adjust(
        plan,
        field,
        selected_sizes,
        old_score[selected],
        old_specialist[selected],
        base[dirt][selected],
        baseline,
    )
    fields = field[[*keys, "distance"]].assign(
        **dict(zip(serving.PROBABILITIES, predicted.T, strict=True))
    )
    baselines = np.split(baseline, selected_sizes.cumsum()[:-1])
    store, counts = _store(plan), Counter()
    for (rid, horses), original in zip(
        fields.groupby("race_id", sort=False), baselines, strict=True
    ):
        captured = clock()
        path = serving.forecast_path(ROOT, day, rid, model=serving.DISTANCE_MODEL)
        if not path.is_file():
            counts["no_baseline"] += 1
            continue
        try:
            incumbent = serving.read_forecast(path, day, rid, now=captured)
            if captured >= datetime.fromisoformat(incumbent["post_at"]):
                counts["past_post"] += 1
                continue
            if incumbent["input_sha"] != proof["input_sha"]:
                counts["different_snapshot"] += 1
                continue
            if datetime.fromisoformat(
                incumbent["computed_at"]
            ) < datetime.fromisoformat(plan["registered_at"]):
                counts["baseline_before_registration"] += 1
                continue
            old = _fixed_record(anchor, day, rid, incumbent, proof, captured)
            if old is None:
                counts["no_fixed_forecast"] += 1
                continue
            pair = horses[[*fixed.KEYS, *serving.PROBABILITIES]].to_dict("records")
            common.require(
                np.allclose(
                    fixed._values(incumbent["horses"]), original, atol=1e-12, rtol=0
                )
                and horses.distance.nunique() == 1,
                "DIRT_RESIDUAL_SHADOW_BASELINE_PROBABILITIES_CHANGED",
            )
            fixed._check_pair(
                plan, incumbent, proof, captured.isoformat(), pair, captured
            )
        except (OSError, ValueError, TypeError, KeyError):
            counts["invalid_pair"] += 1
            continue
        value = common.seal(
            {
                "registry_sha": plan["registry_sha"],
                "race_date": day.isoformat(),
                "race_id": rid,
                "input_sha": proof["input_sha"],
                "baseline_forecast_sha": incumbent["forecast_sha"],
                "fixed_observation_sha": old["observation_sha"],
                "captured_at": captured.isoformat(),
                "distance": int(horses.distance.iloc[0]),
                "candidate_horses": pair,
            },
            "observation_sha",
        )
        store.write_json(f"{day}/{rid}.json", value)
        counts["captured"] += 1
    return {
        "status": "DIRT_RESIDUAL_SHADOW_CAPTURE",
        "races_considered": len(races),
        **counts,
    }


def _scores(records):
    return {
        name: fixed._summary(
            [(frame, anchors[i], candidate) for frame, anchors, candidate, _ in records]
        )
        for i, name in enumerate(("vs_v5", "vs_fixed"))
    }


def _observations(store, start, end):
    return sorted(
        path
        for path in store.root.glob("????-??-??/*.json")
        if start <= date.fromisoformat(path.parent.name) <= end
    )


def score(start, end, output, *, clock):
    from . import stable_slot_search as settlement

    plan, anchor = _registry()
    now = clock()
    common.require(
        start <= end and now >= datetime.fromisoformat(plan["registered_at"]),
        "DIRT_RESIDUAL_SHADOW_SCORE_RANGE",
    )
    records, evidence, excluded = [], [], Counter()
    matched_paths = _observations(_store(plan), start, end)
    matched_keys = {(p.parent.name, p.stem) for p in matched_paths}
    fixed_paths = _observations(fixed._store(anchor), start, end)
    fixed_only = sum((p.parent.name, p.stem) not in matched_keys for p in fixed_paths)
    for path in matched_paths:
        day, rid = date.fromisoformat(path.parent.name), path.stem
        value = fixed._sealed(path, "observation_sha")
        original = serving.forecast_path(ROOT, day, rid, model=serving.DISTANCE_MODEL)
        incumbent = serving.read_forecast(original, day, rid, now=now)
        proof = fixed._sealed(
            original.parent / "inputs" / f"{incumbent['input_sha']}.json", "input_sha"
        )
        old = _fixed_record(anchor, day, rid, incumbent, proof, now)
        common.require(
            old is not None
            and old["observation_sha"] == value["fixed_observation_sha"]
            and datetime.fromisoformat(old["captured_at"])
            <= datetime.fromisoformat(value["captured_at"])
            and value["registry_sha"] == plan["registry_sha"]
            and value["race_date"] == day.isoformat()
            and value["race_id"] == rid
            and value["input_sha"] == incumbent["input_sha"]
            and value["baseline_forecast_sha"] == incumbent["forecast_sha"]
            and value["distance"] > 0,
            "DIRT_RESIDUAL_SHADOW_OBSERVATION_CHANGED",
        )
        horses = value["candidate_horses"]
        fixed._check_pair(plan, incumbent, proof, value["captured_at"], horses, now)
        keys = fixed._keys(horses)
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
        frame = pd.DataFrame(keys, columns=fixed.KEYS).merge(
            frame, on=fixed.KEYS, validate="one_to_one"
        )
        controls = [
            fixed._values(forecast)
            for forecast in (incumbent["horses"], old["candidate_horses"])
        ]
        records.append((frame, controls, fixed._values(horses), value["distance"]))
        evidence.append(
            {
                "race_id": rid,
                "observation_sha": value["observation_sha"],
                "fixed_observation_sha": old["observation_sha"],
                "settlement_sha": sha,
            }
        )
    bands = {}
    for band, low, high in (
        ("short", 0, 1400),
        ("middle", 1400, 1800),
        ("long", 1800, float("inf")),
    ):
        matched = [r for r in records if low < r[3] <= high]
        bands[band] = _scores(matched) if matched else None
    result = common.seal(
        {
            "registry_sha": plan["registry_sha"],
            "fixed_registry_sha": anchor["registry_sha"],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "captured_races": len(matched_paths),
            "scored_races": len(records),
            "fixed_only_races": fixed_only,
            "metrics": _scores(records) if records else None,
            "by_distance": bands,
            "excluded": dict(excluded),
            "evidence": evidence,
        },
        "score_sha",
    )
    if output is None:
        return result
    return fixed.ArtifactStore(output.resolve()).write_json(
        f"{result['score_sha']}.json", result
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    scoring = sub.add_parser("score")
    scoring.add_argument("--start", type=date.fromisoformat, required=True)
    scoring.add_argument("--end", type=date.fromisoformat, required=True)
    scoring.add_argument("--output", type=Path)
    args = parser.parse_args()

    def now():
        return datetime.now(UTC)

    print(
        prepare(clock=now)
        if args.action == "prepare"
        else score(args.start, args.end, args.output, clock=now)
    )
