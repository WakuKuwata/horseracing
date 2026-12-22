"""Score fixed dirt weights on pre-race forecasts from the deployed release."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving, stable_slots
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import (
    stable_dirt_mix_search as mix,
    stable_probability_ensemble_search as ensemble,
)
from . import stable_probability_shadow as shadow

common, c = mix.common, mix.c
ROOT = mix.release.ROOT
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"


def _read(path, key):
    return common.sealed(common.read(path), key)


def prepare(research, output, *, clock):
    now = clock()
    active = serving.surface_activation(ROOT, now=now)
    report = _read(research, "report_sha")
    common.require(
        active and report["anchor_sha"] == active["release_sha"],
        "DIRT_FORWARD_RELEASE_CHANGED",
    )
    evidence = report["evidence"]
    passed = set.intersection(
        *[
            {
                r["id"]
                for r in evidence[period]["rules"]
                if all(x < 0 for x in r["delta_v4"].values())
            }
            for period in ("2025", "2026", "morning")
        ]
    )
    rules = [
        r
        for r in report["rules"]
        if r["id"] in passed and r["family"] in ("distance", "field_size")
    ]
    common.require(rules, "DIRT_FORWARD_NO_CANDIDATES")
    store = ArtifactStore(output.resolve())
    settings_sha = common.file_sha(SETTINGS)
    settings_copy = store.write_bytes(
        f"settings/{settings_sha}.json", SETTINGS.read_bytes()
    )
    proof = common.seal(
        {
            "registered_at": now.isoformat(),
            "applicable_from": active["effective_date"],
            "release_sha": active["release_sha"],
            "base_release_sha": active["base_release_sha"],
            "research": {
                "path": str(research.resolve()),
                "sha256": common.file_sha(research),
            },
            "settings_path": str(settings_copy),
            "settings_file_sha": settings_sha,
            "score_code_sha": common.file_sha(Path(__file__)),
            "definition": "Distance: <=1400, 1401–1800, >1800. Field size: <12, >=12.",
            "rules": rules,
        },
        "registry_sha",
    )
    return store.write_json(f"{proof['registry_sha']}.json", proof)


def _pair(day, rid, plan, now):
    forecasts, proofs = [], []
    for version, release in (
        (serving.REFINED_MODEL, plan["base_release_sha"]),
        (serving.SURFACE_MODEL, plan["release_sha"]),
    ):
        path = serving.forecast_path(ROOT, day, rid, model=version)
        value = serving.read_forecast(path, day, rid, now=now)
        proof = stable_slots.read_sealed(
            path.parent / "inputs" / f"{value['input_sha']}.json", "input_sha"
        )
        common.require(
            value["model_version"] == version
            and value["release_sha"] == proof["release_sha"] == release
            and value["input_sha"] == proof["input_sha"]
            and value["input_as_of"] == proof["as_of"]
            and proof["target_market_prices_used"] is False
            and datetime.fromisoformat(value["computed_at"])
            > datetime.fromisoformat(plan["registered_at"]),
            "DIRT_FORWARD_SNAPSHOT_CHANGED",
        )
        forecasts.append(value)
        proofs.append(proof)
    common.require(
        forecasts[0]["post_at"] == forecasts[1]["post_at"]
        and shadow._keys(forecasts[0]) == shadow._keys(forecasts[1])
        and all(
            proofs[0][k] == proofs[1][k]
            for k in ("morning", "previous_runs_sha", "as_of", "recent_formal_sed")
        ),
        "DIRT_FORWARD_PAIR_CHANGED",
    )
    return *forecasts, proofs[1]


def score(registry, start, end, output, *, clock):
    plan = _read(registry, "registry_sha")
    now = clock()
    common.require(
        start <= end
        and now >= datetime.fromisoformat(plan["registered_at"])
        and common.file_sha(Path(__file__)) == plan["score_code_sha"]
        and common.file_sha(plan["settings_path"]) == plan["settings_file_sha"]
        and common.file_sha(plan["research"]["path"]) == plan["research"]["sha256"],
        "DIRT_FORWARD_REGISTRY_CHANGED",
    )
    settings = _read(Path(plan["settings_path"]), "settings_sha")
    records, inputs, cards = [], [], {}
    excluded = Counter()
    root = serving.artifact_root(ROOT)
    for file in sorted(root.glob(f"????-??-??/{serving.SURFACE_MODEL}/*.json")):
        day = date.fromisoformat(file.parent.parent.name)
        rid = file.stem
        if not start <= day <= end or day < date.fromisoformat(plan["applicable_from"]):
            continue
        try:
            base, anchor, proof = _pair(day, rid, plan, now)
            card_key = day, proof["as_of"]
            if card_key not in cards:
                rows, _, _ = shadow._card(settings, day, proof)
                cards[card_key] = rows, proof["morning"]
            rows, witnesses = cards[card_key]
            common.require(witnesses == proof["morning"], "DIRT_FORWARD_CARD_CHANGED")
            field = rows.loc[rows.race_id.eq(rid) & rows.entry_status.eq("started")]
            common.require(
                set(field[c.KEYS[2:]].itertuples(index=False, name=None))
                == set(shadow._keys(anchor))
                and field.track_code.nunique() == field.distance.nunique() == 1,
                "DIRT_FORWARD_CARD_FIELD_CHANGED",
            )
            if field.track_code.iloc[0] != 2:
                continue
        except (ValueError, OSError, TypeError, KeyError):
            excluded["forecast_or_input_unavailable"] += 1
            continue
        actual, reason = c._settled_field(
            day.isoformat(),
            rid,
            datetime.fromisoformat(anchor["post_at"]),
            set(shadow._keys(anchor)),
            now,
            None,
        )
        if reason:
            excluded[reason] += 1
            continue
        results, settle = actual
        if not results.place_training_eligible.all():
            excluded["place_settlement_unavailable"] += 1
            continue
        keys = pd.DataFrame(shadow._keys(anchor), columns=c.KEYS[2:])
        results = keys.merge(results, on=c.KEYS[2:], validate="one_to_one")
        p, q = [
            np.asarray([[row[k] for k in serving.PROBABILITIES] for row in v["horses"]])
            for v in (base, anchor)
        ]
        distance = int(field.distance.iloc[0])
        sizes = len(field)
        values = {}
        for rule in plan["rules"]:
            index = (
                int(sizes >= 12)
                if rule["family"] == "field_size"
                else np.searchsorted((1400, 1800), distance)
            )
            weight = rule["weights"][index]
            values[rule["id"]] = q + (q - p) * (weight * 4 - 1)
        records.append((results, q, values))
        inputs.append(
            {
                "race_id": rid,
                "anchor_sha": anchor["forecast_sha"],
                "base_sha": base["forecast_sha"],
                "settlement_sha": settle,
            }
        )
    outcomes = {}
    if records:
        frame = pd.concat([r[0] for r in records], ignore_index=True)
        labels = mix.dirt.refine.prev._fast_layout(frame)
        days = frame.race_date.to_numpy()[np.r_[0, labels[0].cumsum()[:-1]]]
        baseline = ensemble._metrics(np.concatenate([r[1] for r in records]), labels)
        anchor_metrics = ensemble.a._summarize(baseline)
        for rule in plan["rules"]:
            key = rule["id"]
            values = np.concatenate([r[2][key] for r in records])
            ensemble._probability_contract(values, labels[0])
            metrics = ensemble._metrics(values, labels)
            deltas = ensemble.a._summarize(metrics)
            outcomes[key] = {
                "delta": {m: deltas[m] - anchor_metrics[m] for m in mix.METRICS},
                "paired_day95": ensemble._day_interval(metrics, baseline, days),
            }
    out = common.seal(
        {
            "registry_sha": plan["registry_sha"],
            "races": len(records),
            "compared": outcomes,
            "excluded": dict(excluded),
            "source_evidence": inputs,
        },
        "score_sha",
    )
    return ArtifactStore(output.resolve()).write_json("report.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("prepare")
    pre.add_argument("--research", type=Path, required=True)
    pre.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("--registry", type=Path, required=True)
    evaluate.add_argument("--start", type=date.fromisoformat, required=True)
    evaluate.add_argument("--end", type=date.fromisoformat, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    def now():
        return datetime.now(UTC)

    if args.command == "prepare":
        print(prepare(args.research, args.output, clock=now))
    else:
        print(score(args.registry, args.start, args.end, args.output, clock=now))
