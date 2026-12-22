"""Compare a hundred pre-race obstacle form families on the entire official roster."""

from __future__ import annotations

import argparse
from itertools import combinations, islice
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_three_year_cycles as prior
from . import stable_hurdle_three_year_form_features as form

c, training, study = prior.c, prior.training, prior.prior
KEYS, HEADS, BASE = prior.KEYS, prior.HEADS, prior.BASE
OUT = prior.OUT.with_name("stable-hurdle-three-year-form-campaign-20261204-v1")
MIX = (0.25, 0.5)


def proposals():
    keys = tuple(form.BLOCKS)
    # Single-family and all two-family ablations precede balanced rotations of three.
    first = list(combinations(keys, 1)) + list(combinations(keys, 2))
    triples = tuple(combinations(keys, 3))
    tail = [triples[(i * 37) % len(triples)] for i in range(45)]
    result = first + tail
    c.require(
        len(result) == 100 and len(set(result)) == 100, "HURDLE_FORM_CAMPAIGN_PROPOSALS"
    )
    return result


def _load(output):
    old = prior.OUT
    paths = (
        "archive-inputs.json",
        "official-obstacle-projections.json",
        "report-100.json",
    )
    roles = ("cache_sha", "report_sha", "report_sha")
    docs = {
        name: c.sealed(c.read(old / name), key)
        for name, key in zip(paths, roles, strict=True)
    }
    source, projected, original = docs.values()
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, prior.__file__, form.__file__)
    }
    pins.update({str(old / name): c.file_sha(old / name) for name in paths})
    files = {
        "archive-training.parquet": source["files"]["archive-training.parquet"],
        "official-obstacle-projections.parquet": projected["projection_sha"],
        "original-predictions.parquet": original["baseline_predictions_sha"],
    }
    for file, digest in files.items():
        path = old / file
        c.require(c.file_sha(path) == digest, "HURDLE_FORM_CAMPAIGN_PINNED_SOURCE")
        pins[str(path)] = digest
    c.require(
        original["expected_races"] == original["evaluated_races"] == 366
        and not projected["remaining"],
        "HURDLE_FORM_CAMPAIGN_SCOPE",
    )
    tape = pd.read_parquet(old / "original-predictions.parquet")
    names = ("training-features.parquet", "official-features.parquet")
    receipt = output.root / "projection-receipt.json"
    if receipt.exists():
        receipt = c.sealed(c.read(receipt), "projection_sha")
        c.require(
            {k: receipt["inputs"][k] for k in pins} == pins,
            "HURDLE_FORM_CAMPAIGN_STALE_PROJECTIONS",
        )
        for name in names:
            c.require(
                receipt["files"][name] == c.file_sha(output.root / name),
                "HURDLE_FORM_CAMPAIGN_PROJECTION_BYTES",
            )
        learn, test = (pd.read_parquet(output.root / file) for file in names)
    else:
        learn = pd.read_parquet(old / "archive-training.parquet")
        test = pd.read_parquet(old / "official-obstacle-projections.parquet")
        learn, test = form.prepare(learn, test, pins)
        files = {
            name: c.file_sha(output.write_parquet(name, data))
            for name, data in zip(names, (learn, test), strict=True)
        }
        receipt = c.seal(
            {
                "inputs": pins,
                "files": files,
                "asof_intrinsic_days": form.LAG,
                "source": "JRDB signed historical form through 2026-11-01 and KYI registered original identities",
                "frozen_added_feature_groups": form.BLOCKS,
                "holdout_races": int(
                    test.loc[test.race_date.ge("2026-01-01"), "race_id"].nunique()
                ),
                "test_races": int(test.race_id.nunique()),
                "training_races": int(learn.race_id.nunique()),
            },
            "projection_sha",
        )
        output.write_json("projection-receipt.json", receipt)
    study.baseline._align(test, tape, [*KEYS, *study.LABELS])
    baseline = tape[[f"{BASE}_{h}" for h in HEADS]].to_numpy(float)
    morning_ids = {
        race
        for race, mode in projected["projection_modes"].items()
        if mode == "saved_morning"
    }
    c.require(len(morning_ids) == 6, "HURDLE_FORM_CAMPAIGN_MORNING_RECEIPTS")
    return learn, test, baseline, source, receipt, morning_ids


def _fit_recipe(parts, rows, columns, recipe, store, name):
    variants = np.empty((len(rows), len(HEADS)))
    active_anchors = rows.race_date.map(study._anchor)
    receipts = {}
    for anchor, (learn, tune, fold) in parts.items():
        valid = active_anchors.eq(anchor)
        if not valid.any():
            continue
        model, spec = training._model(learn, tune, recipe, columns)
        forecast = prior._predict(model, rows.loc[valid], spec)
        variants[valid] = forecast
        receipts[str(anchor)] = {
            "fold": fold,
            "files": study._persist_fit(store, name, anchor, model, spec),
        }
    c.require(
        active_anchors.isin(parts).all() and np.isfinite(variants).all(),
        "HURDLE_FORM_CAMPAIGN_INVALID_PROJECTIONS",
    )
    return variants, receipts


def _read_predictions(path, signed, rows, candidates):
    c.require(c.file_sha(path) == signed, "HURDLE_FORM_CAMPAIGN_ROUND_PREDICTIONS")
    values = pd.read_parquet(path)
    study.baseline._align(values, rows, KEYS)
    return {
        name: values[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
        for name in candidates
    }


def _evaluate(rows, panels, candidate, current):
    return {
        name: prior._score(rows.loc[use], candidate[use], current[use])
        for name, use in panels.items()
    }


def _track(name, score):
    return (
        max(
            m["delta"] / m["baseline"]
            for s in score.values()
            for m in s["metrics"].values()
        ),
        name,
    )


@threadpool_limits.wrap(limits=1)
def run(output, end_round, prepare_only=False):
    store = ArtifactStore(output.resolve())
    archive, rows, pinned, source, prepared, saved = _load(store)
    if prepare_only:
        return store.root / "projection-receipt.json"
    parts = prior._fit_parts(archive)
    families = proposals()
    labels = rows.race_date.str[:4]
    search = {year: labels.eq(year) for year in ("2024", "2025")}
    locked_2026 = labels.eq("2026")
    observed = rows.race_id.isin(saved)
    holdout = {
        "2026": locked_2026,
        "2026_archive_only": locked_2026 & ~observed,
        "saved_morning": observed,
        "full_366": rows.race_date.notna(),
    }
    setup = c.seal(
        {
            "projection_sha": prepared["projection_sha"],
            "current_training": source["adopted_witness_sha"],
            "planned_rounds": 100,
            "proposals": families,
            "mixes": MIX,
            "selection_cohorts": list(search),
            "sealed_until_after_selection": ["2023-12", *holdout],
            "whole_race_roster": 366,
            "official_dead_heat_scoring": "published-winner set mass",
            "no_same_day_market_features": True,
            "probability_board_only": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", setup)
    incumbent, incumbent_name, digest = pinned, BASE, setup["registration_sha"]
    rounds, steps = [], []
    for number, groups in enumerate(islice(families, end_round), 1):
        key = f"round-{number:03d}"
        path = store.root / key / "report.json"
        predicted_path = path.with_name("predictions.parquet")
        if path.is_file():
            receipt = c.sealed(c.read(path), "report_sha")
            c.require(
                receipt["prior_round_sha"] == digest
                and receipt["active_reference"] == incumbent_name
                and receipt["registration_sha"] == setup["registration_sha"],
                "HURDLE_FORM_CAMPAIGN_RESUME_CHAIN",
            )
            next_name = receipt["next_reference"]
            if next_name != incumbent_name:
                incumbent = _read_predictions(
                    predicted_path, receipt["predictions_sha"], rows, [next_name]
                )[next_name]
        else:
            columns = [
                *source["numeric"],
                *(f for group in groups for f in form.BLOCKS[group]),
            ]
            c.require(
                not set(columns).intersection(KEYS + study.LABELS)
                and not any("odds" in name for name in columns),
                "HURDLE_FORM_CAMPAIGN_FEATURE_ALLOWLIST",
            )
            fresh, fitted = _fit_recipe(
                parts, rows, columns, source["original_recipe"], store, key
            )
            variants = {
                f"{key}-{int(100 * ratio)}": incumbent + ratio * (fresh - incumbent)
                for ratio in MIX
            }
            results = {
                name: _evaluate(rows, search, p, incumbent)
                for name, p in variants.items()
            }
            passed = [
                k
                for k, scores in results.items()
                if all(t["all_three_improved"] for t in scores.values())
            ]
            ordered = sorted(passed, key=lambda n: _track(n, results[n]))
            next_name = ordered[0] if ordered else incumbent_name
            values = store.write_parquet(
                f"{key}/predictions.parquet", prior._frame(rows, variants)
            )
            if ordered:
                incumbent = variants[next_name]
            receipt = c.seal(
                {
                    "registration_sha": setup["registration_sha"],
                    "prior_round_sha": digest,
                    "round": number,
                    "feature_groups": groups,
                    "active_reference": incumbent_name,
                    "next_reference": next_name,
                    "development_only": results,
                    "working_shortlist": ordered,
                    "fit": fitted,
                    "predictions_sha": c.file_sha(values),
                },
                "report_sha",
            )
            store.write_json(f"{key}/report.json", receipt)
            print(number, ",".join(groups), "->", next_name, flush=True)
        if next_name != incumbent_name:
            steps.append({"round": number, "prior": incumbent_name, "next": next_name})
        incumbent_name, digest = next_name, receipt["report_sha"]
        rounds.append(
            {
                "round": number,
                "path": str(path.relative_to(store.root)),
                "sha256": c.file_sha(path),
                "report_sha": digest,
            }
        )
    if end_round < 100:
        return store.root / rounds[-1]["path"]
    lock = c.seal(
        {
            "registration_sha": setup["registration_sha"],
            "prior_round_sha": digest,
            "working_reference": incumbent_name,
            "frozen_working_chain": steps,
        },
        "lock_sha",
    )
    store.write_json("confirmation-lock.json", lock)
    all_scores = _evaluate(rows, holdout, incumbent, pinned)
    diagnostics, parent = [], pinned
    # Score the previously withheld rows only after the chosen chain is immutable.
    for record in rounds:
        path = store.root / record["path"]
        doc = c.sealed(c.read(path), "report_sha")
        values = _read_predictions(
            path.with_name("predictions.parquet"),
            doc["predictions_sha"],
            rows,
            doc["development_only"],
        )
        comparison = {
            name: _evaluate(rows, holdout, mm, parent) for name, mm in values.items()
        }
        diagnostics.append(
            {
                "round": doc["round"],
                "reference": doc["active_reference"],
                "candidate": comparison,
            }
        )
        if doc["next_reference"] in values:
            parent = values[doc["next_reference"]]
    np.testing.assert_array_equal(incumbent, parent)
    neutral = store.write_json(
        "all-cohort-replay.json",
        c.seal(
            {
                "lock_sha": lock["lock_sha"],
                "post_lock_diagnostic_not_used_for_selection": True,
                "comparisons": diagnostics,
            },
            "replay_sha",
        ),
    )
    approved = bool(steps) and all(
        check["all_three_improved"] for check in all_scores.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": setup["registration_sha"],
                "candidate_lock_sha": lock["lock_sha"],
                "completed_rounds": 100,
                "hypotheses": 200,
                "actual_refits": sum(
                    len(c.read(store.root / x["path"])["fit"]) for x in rounds
                ),
                "all_obstacle_races_scored_per_candidate": 366,
                "runners": len(rows),
                "territory": [prior.FIRST, prior.LAST],
                "rounds": rounds,
                "working_chain": steps,
                "final_reference": incumbent_name,
                "confirmation": all_scores,
                "all_scope_replay_sha": c.file_sha(neutral),
                "qualifies_for_canonical_training_review": approved,
                "canonical_training_adopted": False,
                "live_activation": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--end-round", type=int, choices=range(1, 101), default=100)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    print(run(args.output, args.end_round, args.prepare), flush=True)
