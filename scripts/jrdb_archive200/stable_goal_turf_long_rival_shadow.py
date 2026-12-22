"""Prepare and capture the one frozen turf blend for prospective comparison."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_graph_shadow as earlier
from . import stable_goal_turf_long_rival_factorial as proof

c, flat, KEYS, HEADS, LABELS = (
    proof.c,
    proof.flat,
    proof.KEYS,
    proof.HEADS,
    proof.LABELS,
)
serving, publisher = earlier.serving, earlier.publisher
replay, embedding = proof.replay.replay, proof.rival
ADOPTED, LONG, JOINT = ROUTES = (proof.CURRENT, proof.LONG, proof.BOTH)
PUBLIC = replay.PUBLIC
OUT = earlier.OUT.with_name("stable-turf-long-v4-category-2016-shadow-20261205-v1")


def prepare(output, *, now):
    store = ArtifactStore(output.resolve())
    past = ArtifactStore(earlier.OUT)
    current = earlier._load(past)
    read = flat.production._doc
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (
            __file__,
            proof.__file__,
            embedding.__file__,
            embedding.model.__file__,
            earlier.shadow.__file__,
            replay.__file__,
        )
    }
    original = read(proof.OUT / "registration.json", "registration_sha", pins)
    results = read(proof.OUT / "report.json", "report_sha", pins)
    network = read(embedding.OUT / "raw-report.json", "report_sha", pins)
    schema = read(embedding.OUT / "registration.json", "registration_sha", pins)
    c.require(
        original["registration_sha"] == results["registration_sha"]
        and original["branch_probability_share"] == proof.WEIGHT
        and original["release_sha"] == current["release"]["release_sha"]
        and network["registration_sha"] == schema["registration_sha"]
        and schema["training_start"] == "2016-01-01"
        and results["same_day_jra_odds_mutation_bitwise"]
        and results["dirt_forecasts_unchanged_bitwise"]
        and not results["genuinely_unused_dates"],
        "GOAL_TURF_JOINT_ADMISSION_EVIDENCE",
    )
    for stage in ("raw", "corrected"):
        comparisons = results["published_graph_scores"]["scores"][stage]["turf"]
        c.require(
            all(
                all(
                    number < 0
                    for number in comparisons[name]["arms"][JOINT]["delta"].values()
                )
                for name in (ADOPTED, LONG, proof.CATEGORY)
            )
            and comparisons[ADOPTED]["races"] == 57,
            "GOAL_TURF_JOINT_MATCHED_SCREEN",
        )
    before = earlier._protected_files(current["protected_pinned_files"])
    earlier_registry_sha = c.file_sha(past.root / "registry.json")
    artifacts = {}
    for name, digest in current["files"].items():
        source = flat._checked_file(past.root / name, digest, pins)
        copy = store.write_bytes(name, source.read_bytes())
        artifacts[name] = c.file_sha(copy)
    latest = earlier.trial.ANCHOR
    candidate = flat._checked_file(
        embedding.OUT / f"fits/{latest}.json",
        network["fits"][latest]["model_sha"],
        pins,
    )
    embedded = store.write_json(
        "fixed-2016-category-pl.json",
        {
            "fit": c.read(candidate)["rival_and_categories"],
            "features": schema["added_rival_features"],
            "categorical_features": schema["categorical_features"],
        },
    )
    artifacts[embedded.name] = c.file_sha(embedded)
    listing = {
        "status": "one_frozen_candidate_waiting_for_independent_original_mornings",
        "prospective_turf_candidate": JOINT,
        "comparators_only": [ADOPTED, LONG, PUBLIC],
        "long_v4_probability_share": 1 - proof.WEIGHT,
        "signed_2016_category_probability_share": proof.WEIGHT,
        "release": current["release"],
        "period": current["period"],
        "already_evaluated_dates": current["known_used_evaluation_dates"],
        "independent_days_at_registration": [],
        "native_rehearsal_witness": results["files"]["native-predictions.parquet"],
        "existing_long_registry_sha_before_and_after": earlier_registry_sha,
        "protected_public_and_training_files": before,
        "study_sha": results["report_sha"],
        "files": artifacts,
        "programs": pins,
        "production_switch": False,
        "canonical_training_adoption": False,
    }
    candidate_path = store.root / "registry.json"
    if candidate_path.exists():
        accepted = _load(store)
        c.require(
            c.canonical({key: accepted[key] for key in listing})
            == c.canonical(listing),
            "GOAL_TURF_JOINT_REGISTRY_DRIFT",
        )
    else:
        store.write_json(
            candidate_path.name,
            c.seal({**listing, "registered_at": now.isoformat()}, "registry_sha"),
        )
    c.require(
        earlier_registry_sha == c.file_sha(past.root / "registry.json")
        and before == earlier._protected_files(current["protected_pinned_files"]),
        "GOAL_TURF_JOINT_PROTECTED_FILES_CHANGED",
    )
    return candidate_path


def _load(store):
    registry = c.sealed(c.read(store.root / "registry.json"), "registry_sha")
    c.require(
        registry["prospective_turf_candidate"] == JOINT
        and registry["comparators_only"] == [ADOPTED, LONG, PUBLIC]
        and registry["signed_2016_category_probability_share"] == proof.WEIGHT
        and registry["production_switch"] is False
        and registry["canonical_training_adoption"] is False,
        "GOAL_TURF_JOINT_BAD_REGISTRY",
    )
    for relative, checksum in registry["files"].items():
        flat._checked_file(store.root / relative, checksum, {})
    for path in (
        __file__,
        proof.__file__,
        embedding.__file__,
        embedding.model.__file__,
        earlier.shadow.__file__,
        replay.__file__,
    ):
        key = str(Path(path).resolve())
        flat._checked_file(Path(key), registry["programs"][key], {})
    return registry


def _model_paths(store):
    trunks, upper = earlier._components(store)
    record = c.read(store.root / "fixed-2016-category-pl.json")
    fitted = record["fit"]
    return (
        trunks,
        upper,
        record["features"],
        (
            [np.asarray(values) for values in fitted["weights"]],
            fitted["encoding"],
            fitted["temperatures"],
        ),
    )


def _turf_probabilities(rows, model_paths):
    """Produce forecasts from race cards and pre-race history, without result labels."""
    trunks, layers, features, (weights, encoding, temperatures) = model_paths
    result = {
        arm: earlier.trial._graph(rows, trunks[name], layers["v3"], layers["v4"])["v4"]
        for arm, name in ((ADOPTED, earlier.CURRENT), (LONG, earlier.CANDIDATE))
    }
    counts = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    features = embedding._design(rows, features, encoding)
    utility = embedding.model._embedding(features, counts, weights, True)[3]
    pl = flat.refinement._marginals(
        utility + flat.refinement._offset(rows), counts, temperatures
    )
    result[JOINT] = (1 - proof.WEIGHT) * result[LONG] + proof.WEIGHT * pl
    field = earlier.trial.v4.native.Field(rows, result[ADOPTED])
    for values in result.values():
        field.check(values)
    return result


def _replay_day(day, cutoff, now, originals, wanted, model_paths, release, *, blocks):
    upstream = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        release["turf_connection_release_sha"] == upstream["release_sha"],
        "GOAL_TURF_JOINT_ACTIVE_CHAIN",
    )
    native_predict, native_history = publisher._predict, publisher._history_with_form
    data, source_history, diagnosis, raw, adjusted, input_proof = (
        None,
        None,
        None,
        {},
        {},
        None,
    )

    def project(*args, **kwargs):
        nonlocal data, source_history
        rows, refs, previous, data = native_history(*args, **kwargs)
        c.require(
            source_history is None or refs == source_history,
            "GOAL_TURF_JOINT_HISTORY_MOVED",
        )
        source_history = refs
        return rows, refs, previous, data

    def predict(rows, spec, model, sizes):
        nonlocal diagnosis
        result = native_predict(rows, spec, model, sizes)
        if variant != PUBLIC:
            c.require(data is not None, "GOAL_TURF_JOINT_NO_HISTORY")
            view = flat._order(earlier.shadow._projection(rows, sizes, data, day))
            p = _turf_probabilities(view, model_paths)
            turf = rows.track_code.eq(1)
            pd.testing.assert_frame_equal(
                rows.loc[turf, KEYS].reset_index(drop=True),
                view[KEYS],
                check_dtype=False,
            )
            if diagnosis is None:
                diagnosis = p
            else:
                for arm, numbers in p.items():
                    np.testing.assert_array_equal(diagnosis[arm], numbers)
            result[turf.to_numpy(dtype=bool)] = p[variant]
        raw[variant] = rows[KEYS].assign(**dict(zip(HEADS, result.T, strict=True)))
        return result

    with TemporaryDirectory(prefix="turf-v4-joint-private-") as scratch:
        root = Path(scratch).resolve()
        with (
            patch.object(publisher, "_predict", side_effect=predict),
            patch.object(publisher, "_history_with_form", side_effect=project),
        ):
            for variant in (PUBLIC, *ROUTES):
                variants = root / variant, root / f"{variant}_price_probe"
                arguments = (originals, day, wanted, cutoff, now, release, upstream)
                clean, _ = replay.REPLAY._replay_day("flat", variants[0], *arguments)
                altered, _ = replay.REPLAY._replay_day(
                    "flat", variants[1], *arguments, mutate=True
                )
                pd.testing.assert_frame_equal(clean, altered, check_exact=True)
                normal = replay._verify_snapshot(
                    variants[0], day, wanted.race_id.unique(), release, upstream, cutoff
                )
                checked = replay._verify_snapshot(
                    variants[1], day, wanted.race_id.unique(), release, upstream, cutoff
                )
                if variant == PUBLIC:
                    input_proof = normal
                c.require(
                    normal == checked == input_proof,
                    "GOAL_TURF_JOINT_NATIVE_INPUT_HASH_SCOPE",
                )
                adjusted[variant] = flat._join(wanted, clean, HEADS)
    dirt = blocks.loc[blocks.track_code.eq(2), KEYS]
    for arena in (raw, adjusted):
        for arm in ROUTES:
            pd.testing.assert_frame_equal(
                flat._join(dirt, arena[PUBLIC], HEADS),
                flat._join(dirt, arena[arm], HEADS),
                check_exact=True,
            )
    turf = flat._order(blocks.loc[blocks.track_code.eq(1), [*KEYS, "post_at"]])
    for mode, arena in (("raw", raw), ("corrected", adjusted)):
        for arm, representative in arena.items():
            values = flat._join(turf[KEYS], representative, HEADS)
            turf = turf.assign(**{f"{mode}_{arm}_{h}": values[h] for h in HEADS})
    return turf, source_history, input_proof


@threadpool_limits.wrap(limits=1)
def capture(day, output, *, rehearsal=False):
    store = ArtifactStore(output.resolve())
    registry = _load(store)
    now = datetime.now(UTC)
    stamp = day.isoformat()
    folder = f"{'rehearsals' if rehearsal else 'observations'}/{stamp}"
    receipt_file = store.root / folder / "receipt.json"
    if receipt_file.is_file():
        past = c.sealed(c.read(receipt_file), "receipt_sha")
        c.require(
            past["registry_sha"] == registry["registry_sha"],
            "GOAL_TURF_JOINT_REPEAT_REGISTRY",
        )
        flat._checked_file(
            receipt_file.with_name("predictions.parquet"), past["prediction_sha"], {}
        )
        return receipt_file
    period = registry["period"]
    c.require(
        period["anchor"] <= stamp < period["next_anchor"],
        "GOAL_TURF_JOINT_MODEL_VINTAGE",
    )
    witness = None
    if rehearsal:
        c.require(
            stamp in registry["already_evaluated_dates"],
            "GOAL_TURF_JOINT_REHEARSAL_DATE",
        )
        path = flat._checked_file(
            proof.OUT / "native-predictions.parquet",
            registry["native_rehearsal_witness"],
            {},
        )
        columns = [
            *KEYS,
            "track_code",
            *[
                f"{phase}_{arm}_{head}"
                for phase in ("raw", "corrected")
                for arm in (*ROUTES, PUBLIC)
                for head in HEADS
            ],
        ]
        witness = flat._order(
            pd.read_parquet(path, columns=columns, filters=[("race_date", "=", stamp)])
        )
        archive = earlier.trial.baseline.history.Archive({})
        originals = archive.saved[stamp]
        cutoff = datetime.fromisoformat(archive.morning["days"][stamp]["cutoff"])
    else:
        cutoff = publisher.morning_cutoff(day)
        c.require(
            stamp not in registry["already_evaluated_dates"]
            and datetime.fromisoformat(registry["registered_at"]) < cutoff <= now
            and now.astimezone(serving.JST).date() == day
            and serving.release_for(c.ROOT, day, now=now) == registry["release"],
            "GOAL_TURF_JOINT_REQUIRE_NEW_AVAILABLE_DAY_AND_SAME_RELEASE",
        )
        originals = earlier.shadow.shared._inputs(day, cutoff)
    raw_entries = tuple(
        publisher.ApprovedRaw(
            kind,
            f"{kind}{day:%y%m%d}.txt",
            member.raw,
            publisher.morning.reference(member)["member_sha256"],
        )
        for kind, member in originals.items()
        if kind in publisher.morning.KINDS
    )
    entries = publisher._prepare(publisher.NativeEntryBundle(day, raw_entries), day)
    post_by_race = {
        rid: datetime.combine(day, info.post_time, serving.JST)
        for rid, (info, _) in entries.items()
    }
    cards, _ = publisher._forecast_rows(
        day, originals, cutoff, post_by_race, cutoff, (1, 2)
    )
    if rehearsal:
        cards = cards.loc[cards.race_id.isin(witness.race_id)]
    blocks = flat._order(
        cards.assign(post_at=cards.race_id.map(post_by_race).map(datetime.isoformat))[
            [*KEYS, "track_code", "post_at"]
        ]
    )
    c.require(
        blocks.track_code.eq(1).any()
        and (
            rehearsal
            or all(
                datetime.fromisoformat(block) > now for block in blocks.post_at.unique()
            )
        ),
        "GOAL_TURF_JOINT_COMPLETE_PREPOST_FIELD",
    )
    tape, history, compiled_proof = _replay_day(
        day,
        cutoff,
        now,
        originals,
        blocks[KEYS],
        _model_paths(store),
        registry["release"],
        blocks=blocks,
    )
    finished = datetime.now(UTC)
    if rehearsal:
        columns = [key for key in tape if key.startswith(("raw_", "corrected_"))]
        earlier_rows = flat._join(tape[KEYS], witness, columns)
        np.testing.assert_allclose(
            tape[columns], earlier_rows[columns], atol=2e-12, rtol=0
        )
    else:
        c.require(
            all(
                finished < datetime.fromisoformat(block)
                for block in tape.post_at.unique()
            ),
            "GOAL_TURF_JOINT_FINISHED_AFTER_POST",
        )
    data = store.write_parquet(f"{folder}/predictions.parquet", tape)
    return store.write_json(
        f"{folder}/receipt.json",
        c.seal(
            {
                "registry_sha": registry["registry_sha"],
                "data_date": stamp,
                "rehearsal": rehearsal,
                "races": int(tape.race_id.nunique()),
                "original_as_of": cutoff.isoformat(),
                "completed_at": finished.isoformat(),
                "published": False,
                "bound_originals": {
                    name: publisher.morning.reference(member)
                    for name, member in originals.items()
                },
                "bound_history": history,
                "signed_native_inputs": compiled_proof,
                "same_day_jra_odds_mutation_bitwise": True,
                "dirt_unchanged_bitwise": True,
                "prediction_sha": c.file_sha(data),
            },
            "receipt_sha",
        ),
    )


def score(output, *, now):
    store = ArtifactStore(output.resolve())
    registry = _load(store)
    tapes, used = [], []
    for path in sorted(store.root.glob("observations/*/receipt.json")):
        receipt = c.sealed(c.read(path), "receipt_sha")
        stamp = receipt["data_date"]
        c.require(
            receipt["registry_sha"] == registry["registry_sha"]
            and not receipt["rehearsal"]
            and stamp not in registry["already_evaluated_dates"],
            "GOAL_TURF_JOINT_SCORE_SCOPE",
        )
        predictions = flat.production._table(
            path.with_name("predictions.parquet"), receipt["prediction_sha"], {}
        )
        for race, entries in predictions.groupby("race_id", sort=False):
            post = datetime.fromisoformat(entries.post_at.iloc[0])
            c.require(
                datetime.fromisoformat(receipt["completed_at"]) < post,
                "GOAL_TURF_JOINT_SCORE_POST",
            )
            field = set(entries[KEYS[2:]].itertuples(index=False, name=None))
            proved, reason = earlier.shadow.shared.settlement._settled_field(
                stamp, race, post, field, now, None
            )
            if reason:
                continue
            labels, signed = proved
            if labels.place_training_eligible.all():
                tapes.append(flat._join(entries, labels, LABELS))
                used.append(
                    {
                        "date": stamp,
                        "race_id": race,
                        "observed_sha": receipt["receipt_sha"],
                        "settlement_sha": signed,
                    }
                )
    result = {}
    if tapes:
        rows = flat._order(pd.concat(tapes, ignore_index=True))
        for phase in ("raw", "corrected"):
            prepared = rows.rename(columns=lambda key: key.removeprefix(f"{phase}_"))
            result[phase] = {
                name: proof.replay.fitting.measure(
                    prepared, reference=name, arms=(JOINT,)
                )
                for name in registry["comparators_only"]
            }
    report = c.seal(
        {
            "registry_sha": registry["registry_sha"],
            "confirmed_races": len(used),
            "independent_confirmed_dates": sorted({x["date"] for x in used}),
            "observations": used,
            "scores": result,
            "production_changed": False,
        },
        "report_sha",
    )
    return store.write_json(f"scores/{report['report_sha']}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "rehearse", "capture", "score"))
    parser.add_argument("--date", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    match args.action:
        case "prepare":
            print(prepare(args.output, now=datetime.now(UTC)), flush=True)
        case "score":
            print(score(args.output, now=datetime.now(UTC)), flush=True)
        case _:
            if args.date is None:
                parser.error("--date is required")
            print(
                capture(args.date, args.output, rehearsal=args.action == "rehearse"),
                flush=True,
            )
