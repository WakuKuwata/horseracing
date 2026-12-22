"""Prepare and observe a private, fixed 2007-start turf v4 candidate."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_graph_train as trial

c, flat, v4, shadow = trial.c, trial.flat, trial.v4, trial.native
KEYS, HEADS = trial.KEYS, trial.HEADS
serving, publisher = shadow.serving, shadow.publisher
ARMS, CURRENT, CANDIDATE, PUBLIC = (
    trial.ARMS,
    trial.CURRENT,
    trial.CANDIDATE,
    trial.PUBLIC,
)
OUT = (
    serving.artifact_root(c.ROOT).parent / "stable-turf-v4-long-2007-shadow-20261205-v1"
)


def _protected_files(pins):
    serving_root = serving.artifact_root(c.ROOT)
    latest = serving_root / "training" / trial.ANCHOR
    directories = [
        latest / recipe["id"]
        for recipe in (trial.v2.policy(), trial.v3.policy(), v4.policy())
    ]
    files = [
        *serving_root.glob("*active.json"),
        *(
            directory / filename
            for directory in directories
            for filename in ("report.json", "registration.json")
        ),
        *serving_root.glob("releases/*/manifest.json"),
        *(c.ROOT / "config").glob("jrdb-morning184*.json"),
        *(c.ROOT / "config").glob("stable-turf*-training.json"),
    ]
    protected = {str(path): c.file_sha(path) for path in sorted(set(files))}
    for file, digest in protected.items():
        if file in pins:
            c.require(pins[file] == digest, "V4_LONG_SHADOW_PROTECTED_FILE_DRIFT")
    return protected


def prepare(output, *, now):
    private = ArtifactStore(output.resolve())
    research = ArtifactStore(trial.OUT)
    read = flat.production._doc
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            trial.__file__,
            shadow.__file__,
            publisher.__file__,
            serving.__file__,
        )
    }
    history, coefficients, _, _ = trial._case(research, pins)
    old_plan = read(research.root / "registration.json", "registration_sha", pins)
    reviewed = read(research.root / "native-report.json", "report_sha", pins)
    strict = read(
        research.root / "archived-witness-exact-fields.json", "report_sha", pins
    )
    scored = read(research.root / "archived-feed-parity.json", "audit_sha", pins)
    proof = read(research.root / "control-parity.json", "parity_sha", pins)
    step = read(research.root / f"folds/{trial.ANCHOR}/receipt.json", "fold_sha", pins)
    c.require(
        strict["raw_report_sha"] == history["report_sha"] == scored["raw_report_sha"]
        and strict["result"]["all_three"]
        and all(
            reviewed[stage]["long_vs_registered"]["all_three"]
            and reviewed[stage][f"{CANDIDATE}_vs_public"]["all_three"]
            for stage in ("raw", "corrected")
        )
        and reviewed["same_day_win_place_odds_mutation_bitwise"]
        and reviewed["public_v16_witness_bitwise"]
        and reviewed["signed_v4_before_and_after_parity"]
        and all(row["model_identical"] for row in proof["model_checks"].values()),
        "V4_LONG_SHADOW_CANDIDATE_EVIDENCE",
    )
    before = _protected_files(old_plan["fixed_source_files"])
    release, _ = flat.production._active(pins)
    vintage = coefficients["models"]
    files = {}
    for stream in trial.v2.STREAMS:
        candidate = step["files"][stream]
        for name, value in candidate.items():
            path = flat._checked_file(
                research.root / value["path"], value["sha256"], pins
            )
            target = private.write_bytes(
                f"{CANDIDATE}/{stream}/{name}", path.read_bytes()
            )
            files[str(target.relative_to(private.root))] = c.file_sha(target)
        for name, source in vintage[stream][trial.ANCHOR].items():
            path = flat._checked_file(
                Path(source), old_plan["fixed_source_files"][source], pins
            )
            target = private.write_bytes(
                f"{CURRENT}/{stream}/{name}", path.read_bytes()
            )
            files[str(target.relative_to(private.root))] = c.file_sha(target)
    layers = private.write_json(
        "common-upper-layers.json",
        {stage: coefficients[stage][trial.ANCHOR] for stage in ("v3", "v4")},
    )
    files[layers.name] = c.file_sha(layers)
    reused = set(
        pd.read_parquet(
            research.root / "raw-predictions.parquet", columns=["race_date"]
        ).race_date
    )
    reused.update(reviewed["source_history"])
    control = {
        "release": release,
        "period": step["source_window"],
        "public_install": False,
        "training_recipe_adopted": False,
        "status": "private_candidate_frozen_waiting_for_unused_days",
        "source_race_history": history["report_sha"],
        "paired_corrected_evidence": reviewed["report_sha"],
        "rehearsal_reference": reviewed["files"]["native-predictions.parquet"],
        "known_used_evaluation_dates": sorted(reused),
        "independent_confirmation_days_at_registration": [],
        "applied_training_change": "Only both v2 component fitting start dates. Frozen subsequent v3/v4 layer weights and public v16 correction graph.",
        "files": files,
        "source_code": pins,
        "protected_pinned_files": before,
    }
    prior = private.root / "registry.json"
    if prior.exists():
        target = _load(private)
        c.require(
            c.canonical({k: target[k] for k in control}) == c.canonical(control),
            "V4_LONG_SHADOW_REGISTRY_CHANGED",
        )
    else:
        target = c.seal({**control, "registered_at": now.isoformat()}, "registry_sha")
        private.write_json(prior.name, target)
    c.require(
        before == _protected_files(old_plan["fixed_source_files"]),
        "V4_LONG_SHADOW_REGISTRY_TOUCHED_PRODUCTION",
    )
    return prior


def _load(store):
    proof = c.sealed(c.read(store.root / "registry.json"), "registry_sha")
    c.require(
        proof["status"] == "private_candidate_frozen_waiting_for_unused_days"
        and proof["public_install"] is False
        and proof["training_recipe_adopted"] is False,
        "V4_LONG_SHADOW_WRONG_REGISTRY",
    )
    for path, expected in proof["files"].items():
        flat._checked_file(store.root / path, expected, {})
    for path in [
        __file__,
        trial.__file__,
        publisher.__file__,
        serving.__file__,
        shadow.__file__,
    ]:
        name = str(Path(path).resolve())
        flat._checked_file(Path(name), proof["source_code"][name], {})
    return proof


def _components(store):
    graph = c.read(store.root / "common-upper-layers.json")
    models = {}
    for role in ARMS:
        models[role] = {}
        for stream in trial.v2.STREAMS:
            group = store.root / role / stream
            models[role][stream] = (
                lgb.Booster(model_file=str(group / "model.txt")),
                c.read(group / "model-inputs.json"),
            )
    return models, graph


@threadpool_limits.wrap(limits=1)
def observe(day, output, *, clock, rehearsal=False):
    store = ArtifactStore(output.resolve())
    registration = _load(store)
    at = clock()
    stamp = day.isoformat()
    folder = f"{'rehearsals' if rehearsal else 'observations'}/{stamp}"
    receipt_path = store.root / folder / "receipt.json"
    if receipt_path.exists():
        prior = c.sealed(c.read(receipt_path), "receipt_sha")
        c.require(
            prior["registry_sha"] == registration["registry_sha"],
            "V4_LONG_SHADOW_PRIOR_RECEIPT",
        )
        flat._checked_file(
            receipt_path.with_name("predictions.parquet"), prior["prediction_sha"], {}
        )
        return receipt_path
    period = registration["period"]
    c.require(
        period["anchor"] <= stamp < period["next_anchor"], "V4_LONG_SHADOW_VINTAGE"
    )
    models, graph = _components(store)
    records, known = None, None
    if rehearsal:
        archived = trial.baseline.history.Archive({})
        known = flat.production._table(
            trial.OUT / "native-predictions.parquet",
            registration["rehearsal_reference"],
            {},
        )
        known = flat._order(known.loc[known.race_date.eq(stamp)])
        c.require(not known.empty, "V4_LONG_SHADOW_REHEARSAL_SCOPE")
        cutoff = datetime.fromisoformat(archived.morning["days"][stamp]["cutoff"])
        originals = archived.saved[stamp]
        turf = known[KEYS].assign(
            track_code=1,
            **{
                **{head: known[f"raw_{CURRENT}_{head}"] for head in HEADS},
                **{
                    f"candidate_{head}": known[f"raw_{CANDIDATE}_{head}"]
                    for head in HEADS
                },
            },
        )
        controls = flat.production.load({})[1]["dirt"][1]
        other = controls.loc[controls.race_date.eq(stamp), KEYS].assign(track_code=2)
        records = pd.concat((turf, other), ignore_index=True)
    else:
        cutoff = publisher.morning_cutoff(day)
        c.require(
            stamp not in registration["known_used_evaluation_dates"]
            and datetime.fromisoformat(registration["registered_at"]) < cutoff <= at
            and at.astimezone(serving.JST).date() == day,
            "V4_LONG_SHADOW_REQUIRE_FUTURE_NATIVE_MORNING",
        )
        originals = shadow.shared._inputs(day, cutoff)

    captured = {}

    def estimate(rows, prior, sizes, evaluated_day, _unused):
        view = flat._order(shadow._projection(rows, sizes, prior, evaluated_day))
        updated = {
            arm: trial._graph(view, models[arm], graph["v3"], graph["v4"])["v4"]
            for arm in ARMS
        }
        if captured:
            for arm, probability in updated.items():
                np.testing.assert_array_equal(captured[arm], probability)
        else:
            quoted = view.assign(**trial.PRICE_MUTATION)
            for arm, clean in updated.items():
                changed = trial._graph(quoted, models[arm], graph["v3"], graph["v4"])[
                    "v4"
                ]
                np.testing.assert_array_equal(clean, changed)
        captured.update(updated)
        return view[KEYS], updated[CURRENT], updated[CANDIDATE]

    with patch.object(shadow, "_estimate", side_effect=estimate):
        saved, history = shadow._run_day(
            day,
            cutoff,
            at,
            originals,
            records,
            {"release": registration["release"], "layers": []},
            rehearsal=rehearsal,
        )
    finished = clock()
    if not rehearsal:
        c.require(
            all(
                finished < datetime.fromisoformat(post)
                for post in saved.post_at.unique()
            ),
            "V4_LONG_SHADOW_AFTER_POST",
        )
    tape = saved[[*KEYS, "post_at"]].assign(
        **{
            **{
                f"raw_{arm}_{head}": captured[arm][:, i]
                for arm in ARMS
                for i, head in enumerate(HEADS)
            },
            **{
                f"corrected_{arm}_{head}": saved[f"{label}_{head}"]
                for arm, label in (
                    (CURRENT, "v3"),
                    (CANDIDATE, "campaign"),
                    (PUBLIC, "v16"),
                )
                for head in HEADS
            },
        }
    )
    if rehearsal:
        headings = [name for name in tape if name.startswith(("raw_", "corrected_"))]
        witness = flat._join(tape[KEYS], known, headings)
        np.testing.assert_allclose(
            tape[headings], witness[headings], rtol=0, atol=2e-12
        )
    file = store.write_parquet(f"{folder}/predictions.parquet", tape)
    return store.write_json(
        f"{folder}/receipt.json",
        c.seal(
            {
                "registry_sha": registration["registry_sha"],
                "rehearsal": rehearsal,
                "date": stamp,
                "cutoff": cutoff.isoformat(),
                "frozen_before_post": not rehearsal,
                "completed_at": finished.isoformat(),
                "races": int(tape.race_id.nunique()),
                "prediction_sha": c.file_sha(file),
                "originals": {
                    name: publisher.morning.reference(member)
                    for name, member in originals.items()
                },
                "bound_history_sources": history,
                "serving_changed": False,
            },
            "receipt_sha",
        ),
    )


def score(output, *, now):
    store = ArtifactStore(output.resolve())
    stage = _load(store)
    settled, evidence = [], []
    for path in sorted(store.root.glob("observations/*/receipt.json")):
        doc = c.sealed(c.read(path), "receipt_sha")
        c.require(
            doc["registry_sha"] == stage["registry_sha"]
            and not doc["rehearsal"]
            and doc["frozen_before_post"]
            and doc["date"] not in stage["known_used_evaluation_dates"],
            "V4_LONG_SHADOW_SCORE_RECEIPT",
        )
        inputs = flat.production._table(
            path.with_name("predictions.parquet"), doc["prediction_sha"], {}
        )
        for race, entries in inputs.groupby("race_id", sort=False):
            post = datetime.fromisoformat(entries.post_at.iloc[0])
            c.require(
                doc["date"] == entries.race_date.iloc[0]
                and datetime.fromisoformat(doc["completed_at"]) < post,
                "V4_LONG_SHADOW_SCORE_TIME",
            )
            field = set(entries[KEYS[2:]].itertuples(index=False, name=None))
            answer, reason = shadow.shared.settlement._settled_field(
                doc["date"], race, post, field, now, None
            )
            if reason:
                continue
            labels, digest = answer
            if labels.place_training_eligible.all():
                settled.append(flat._join(entries, labels, trial.LABELS))
                evidence.append(
                    {
                        "date": doc["date"],
                        "race_id": race,
                        "outcome_sha": digest,
                        "observation_sha": doc["receipt_sha"],
                    }
                )
    comparisons = {}
    if settled:
        tape = flat._order(pd.concat(settled, ignore_index=True))
        comparisons = {
            "raw": trial._report(tape, "raw", raw=True),
            "corrected": trial._report(tape, "corrected"),
        }
    findings = c.seal(
        {
            "registry_sha": stage["registry_sha"],
            "independently_settled_races": len(evidence),
            "independently_settled_days": sorted({x["date"] for x in evidence}),
            "evidence": evidence,
            "scores": comparisons,
            "production_changed": False,
        },
        "report_sha",
    )
    return store.write_json(f"scores/{findings['report_sha']}.json", findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "rehearse", "capture", "score"))
    parser.add_argument("--date", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()

    def clock():
        return datetime.now(UTC)

    if args.action == "prepare":
        print(prepare(args.output, now=clock()), flush=True)
    elif args.action == "score":
        print(score(args.output, now=clock()), flush=True)
    else:
        if args.date is None:
            parser.error("--date is required")
        print(
            observe(
                args.date, args.output, clock=clock, rehearsal=args.action == "rehearse"
            ),
            flush=True,
        )
