"""Register the fixed dirt margin bundle for private comparison through live v16."""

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

from . import stable_dirt_frozen_candidate_recheck as evidence
from . import stable_slot_search as settlement

c, flat, adopted, native = evidence.c, evidence.flat, evidence.adopted, evidence.native
publisher, serving = native.publisher, native.serving
OUT = serving.artifact_root(c.ROOT).parent / "stable-dirt-margin-shadow-20261203-v1"
BASE = "v16"
CHILD = "margin_50"


def _bundle():
    return adopted.train.OUTPUT / adopted.FIRST / adopted.policy()["id"]


def _source(store, *, now):
    read = flat.production._doc
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            evidence.__file__,
            adopted.__file__,
            native.__file__,
            publisher.__file__,
            serving.__file__,
        )
    }
    bundle = _bundle()
    trained = read(bundle / "report.json", "report_sha", pins)
    training = read(bundle / "registration.json", "registration_sha", pins)
    latest = read(evidence.OUT / "report.json", "report_sha", pins)
    registration = read(evidence.OUT / "registration.json", "registration_sha", pins)
    v16, active_receipt = flat.production._active(pins)
    past = latest["archive_foundation"]["margin_50_vs_small_leaves"]
    saved = latest["morning_native"]["margin_50_vs_v16"]
    c.require(
        v16["model_version"] == serving.TURF_CLOCK_PROFILE_MODEL
        and trained["status"] == "training_recipe_adopted"
        and trained["registration_sha"] == training["registration_sha"]
        and latest["registration_sha"] == registration["registration_sha"]
        and training["policy"] == adopted.policy()
        and training["same_day_jra_odds_in_predictors"] is False
        and registration["same_day_price_probability_input"] is False
        and latest["same_day_odds_mutation_passed"] is True
        and past["all_three_improved"]
        and saved["all_three_improved"],
        "DIRT_MARGIN_SHADOW_RESEARCH_CONTRACT",
    )
    for home, files in ((bundle, trained["files"]), (evidence.OUT, latest["files"])):
        for name, sha in files.items():
            flat._checked_file(home / name, sha, pins)
    identity = {
        "training_report_sha": trained["report_sha"],
        "research_report_sha": latest["report_sha"],
        "active_v16_receipt_sha": active_receipt["receipt_sha"],
        "release": v16,
        "period": training["period"],
        "reference_morning_dates": latest["morning_dates"],
        "prospective_only": True,
        "promotion_criteria": ["winner_nll", "top2_brier", "place_brier"],
        "historical_same_correction_evidence_available": latest["archive_native"]
        is not None,
        "serving_activation": False,
        "sources": pins,
    }
    if store.path("registry.json").is_file():
        record = c.sealed(c.read(store.path("registry.json")), "registry_sha")
        c.require(
            all(record[k] == v for k, v in identity.items()),
            "DIRT_MARGIN_SHADOW_REGISTRY_DRIFT",
        )
        return record
    record = c.seal({**identity, "registered_at": now.isoformat()}, "registry_sha")
    store.write_json("registry.json", record)
    return record


def prepare(output, *, now):
    store = ArtifactStore(output.resolve())
    _source(store, now=now)
    return store.path("registry.json")


def _load(store):
    record = c.sealed(c.read(store.path("registry.json")), "registry_sha")
    c.require(
        all(c.file_sha(Path(k)) == sha for k, sha in record["sources"].items()),
        "DIRT_MARGIN_SHADOW_SOURCE_DRIFT",
    )
    return record


def _inputs(day, cutoff):
    available = publisher.candidate_sources.morning_members(
        c.ROOT, publisher.KINDS, lambda _: False
    )
    by_kind = {kind: [] for kind in publisher.KINDS}
    for member in available:
        if member.day == day:
            by_kind[member.kind].append(member)
    choices = {
        kind: publisher.morning.latest_before(rows, cutoff)
        for kind, rows in by_kind.items()
    }
    c.require(
        all(member is not None for member in choices.values()),
        "DIRT_MARGIN_SHADOW_MORNING_SOURCES_PENDING",
    )
    return choices


def _prediction(day, members, cutoff, now, record, *, registered_fields=None):
    raw = tuple(
        publisher.ApprovedRaw(
            k,
            f"{k}{day:%y%m%d}.txt",
            m.raw,
            publisher.morning.reference(m)["member_sha256"],
        )
        for k, m in members.items()
        if k in publisher.morning.KINDS
    )
    programs = publisher._prepare(publisher.NativeEntryBundle(day, raw), day)
    posts = {
        rid: datetime.combine(day, program.post_time, serving.JST)
        for rid, (program, _) in programs.items()
    }
    upcoming, _ = publisher._forecast_rows(day, members, cutoff, posts, cutoff, (1, 2))
    rehearse = registered_fields is not None
    if rehearse:
        upcoming = upcoming.loc[upcoming.race_id.isin(registered_fields)].reset_index(
            drop=True
        )
    wanted = upcoming[flat.KEYS]
    dirt = upcoming.loc[upcoming.track_code.eq(2), flat.KEYS]
    c.require(not dirt.empty, "DIRT_MARGIN_SHADOW_NO_DIRT_FIELDS")
    if not rehearse:
        c.require(
            all(now < posts[rid] for rid in dirt.race_id.unique()),
            "DIRT_MARGIN_SHADOW_RACE_STARTED",
        )
    active = (
        record["release"] if rehearse else serving.release_for(c.ROOT, day, now=now)
    )
    c.require(active == record["release"], "DIRT_MARGIN_SHADOW_RELEASE_CHANGED")
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "DIRT_MARGIN_SHADOW_PARENT",
    )
    original_predict, original_history = (
        publisher._predict,
        publisher._history_with_form,
    )
    form = None
    history_proof = None

    def history(*args, **kwargs):
        nonlocal form, history_proof
        rows, receipts, previous, form = original_history(*args, **kwargs)
        if history_proof is not None:
            c.require(history_proof == receipts, "DIRT_MARGIN_SHADOW_HISTORY_DRIFT")
        history_proof = receipts
        return rows, receipts, previous, form

    def predict(rows, spec, model, sizes):
        original = original_predict(rows, spec, model, sizes)
        mask = rows.track_code.eq(2).to_numpy(dtype=bool)
        c.require(form is not None and mask.any(), "DIRT_MARGIN_SHADOW_NATIVE_HISTORY")
        inputs = (
            native._clock_rows(rows, sizes, form, day).loc[mask].reset_index(drop=True)
        )
        values = adopted.predict(inputs, _bundle())
        pd.testing.assert_frame_equal(
            rows.loc[mask, flat.KEYS].reset_index(drop=True), values[flat.KEYS]
        )
        original[mask] = values[flat.HEADS].to_numpy(float)
        return original

    forecasts = {}
    with TemporaryDirectory(prefix="dirt-margin-shadow-") as temp:
        scratch = Path(temp).resolve()
        args = (members, day, wanted, cutoff, now, active, parent)
        with patch.object(publisher, "_history_with_form", side_effect=history):
            forecasts[BASE], _ = native.replay._replay_day(
                "flat", scratch / BASE, *args
            )
            with patch.object(publisher, "_predict", side_effect=predict):
                forecasts[CHILD], _ = native.replay._replay_day(
                    "flat", scratch / CHILD, *args
                )
                if rehearse:
                    mutated, _ = native.replay._replay_day(
                        "flat", scratch / "changed-prices", *args, mutate=True
                    )
                    pd.testing.assert_frame_equal(
                        forecasts[CHILD], mutated, check_exact=True
                    )
        for key in forecasts:
            for rid in wanted.race_id.unique():
                native.deployed._verify_proof(
                    scratch / key, day, rid, active, parent, cutoff
                )
    turf = upcoming.loc[upcoming.track_code.eq(1), flat.KEYS]
    if not turf.empty:
        pd.testing.assert_frame_equal(
            *(flat._join(turf, values, flat.HEADS) for values in forecasts.values()),
            check_exact=True,
        )
    result = dirt.assign(post_at=dirt.race_id.map(posts).map(datetime.isoformat))
    for key, values in forecasts.items():
        scored = flat._join(dirt, values, flat.HEADS)
        result = result.assign(
            **{f"{key}_{h}": scored[h].to_numpy(float) for h in flat.HEADS}
        )
    return result, history_proof


@threadpool_limits.wrap(limits=1)
def replay(day, output, *, clock, rehearse=False):
    store = ArtifactStore(output.resolve())
    record = _load(store)
    now = clock()
    cutoff = publisher.morning_cutoff(day)
    c.require(
        record["period"]["anchor"] <= day.isoformat() < record["period"]["next_anchor"],
        "DIRT_MARGIN_SHADOW_BUNDLE_PERIOD",
    )
    directory = f"{'rehearsal' if rehearse else 'observations'}/{day}"
    receipt = store.path(f"{directory}/receipt.json")
    if receipt.is_file():
        previous = c.sealed(c.read(receipt), "receipt_sha")
        c.require(
            previous["registry_sha"] == record["registry_sha"]
            and previous["research_rehearsal"] is rehearse,
            "DIRT_MARGIN_SHADOW_OBSERVATION_CHANGED",
        )
        flat._checked_file(
            receipt.with_name("probabilities.parquet"), previous["prediction_sha"], {}
        )
        return receipt
    expected = {}
    if rehearse:
        c.require(
            day.isoformat() in record["reference_morning_dates"],
            "DIRT_MARGIN_SHADOW_REHEARSAL_DATE",
        )
        report = c.sealed(c.read(evidence.OUT / "report.json"), "report_sha")
        for name in (BASE, CHILD):
            rel = f"native-morning/{name}.parquet"
            expected[name] = flat.production._table(
                evidence.OUT / rel, report["files"][rel], {}
            )
    else:
        c.require(
            datetime.fromisoformat(record["registered_at"]) < cutoff <= now
            and day == now.astimezone(serving.JST).date()
            and day.isoformat() not in record["reference_morning_dates"],
            "DIRT_MARGIN_SHADOW_PROSPECTIVE_DATE",
        )
    members = _inputs(day, cutoff)
    known = expected[BASE] if rehearse else None
    fields = (
        set(known.loc[known.race_date.eq(day.isoformat()), "race_id"])
        if known is not None
        else None
    )
    predictions, history = _prediction(
        day, members, cutoff, now, record, registered_fields=fields
    )
    if rehearse:
        for name, tape in expected.items():
            matched = flat._join(predictions[flat.KEYS], tape, flat.HEADS)
            np.testing.assert_allclose(
                predictions[[f"{name}_{h}" for h in flat.HEADS]],
                matched[flat.HEADS],
                rtol=0,
                atol=2e-12,
            )
    captured = clock()
    if not rehearse:
        c.require(
            all(
                captured < datetime.fromisoformat(post)
                for post in predictions.post_at.unique()
            ),
            "DIRT_MARGIN_SHADOW_CAPTURE_TOO_LATE",
        )
    tape = store.write_parquet(f"{directory}/probabilities.parquet", predictions)
    return store.write_json(
        f"{directory}/receipt.json",
        c.seal(
            {
                "registry_sha": record["registry_sha"],
                "day": day.isoformat(),
                "cutoff": cutoff.isoformat(),
                "captured_at": captured.isoformat(),
                "research_rehearsal": rehearse,
                "races": predictions.race_id.nunique(),
                "members": {
                    key: publisher.morning.reference(val)
                    for key, val in members.items()
                },
                "formal_results": history,
                "prediction_sha": c.file_sha(tape),
            },
            "receipt_sha",
        ),
    )


def score(output, *, now):
    store = ArtifactStore(output.resolve())
    record = _load(store)
    pairs, labels, receipts = [], [], {}
    for path in sorted(store.root.glob("observations/*/receipt.json")):
        evidence_row = c.sealed(c.read(path), "receipt_sha")
        c.require(
            evidence_row["registry_sha"] == record["registry_sha"]
            and evidence_row["research_rehearsal"] is False,
            "DIRT_MARGIN_SHADOW_OBSERVATION",
        )
        tape = flat.production._table(
            path.with_name("probabilities.parquet"), evidence_row["prediction_sha"], {}
        )
        observed = datetime.fromisoformat(evidence_row["captured_at"])
        for rid, race in tape.groupby("race_id", sort=False):
            day = evidence_row["day"]
            post = datetime.fromisoformat(race.post_at.iloc[0])
            c.require(
                observed < post and race.race_date.eq(day).all(),
                "DIRT_MARGIN_SHADOW_OBSERVATION_TIME",
            )
            keys = set(
                race[["horse_id", "horse_number"]].itertuples(index=False, name=None)
            )
            closed, reason = settlement._settled_field(day, rid, post, keys, now, None)
            if reason:
                continue
            rows, sha = closed
            if not rows.place_training_eligible.all():
                continue
            pairs.append(race)
            labels.append(rows)
            receipts[rid] = sha
    result = None
    if pairs:
        tape = pd.concat(pairs, ignore_index=True)
        reference = tape[flat.KEYS].assign(
            **{h: tape[f"{BASE}_{h}"].to_numpy() for h in flat.HEADS}
        )
        frame = pd.concat(labels, ignore_index=True).merge(
            reference, on=flat.KEYS, validate="one_to_one"
        )
        panel = flat.p.Panel(frame)
        challenger = tape[flat.KEYS].assign(
            **{h: tape[f"{CHILD}_{h}"].to_numpy() for h in flat.HEADS}
        )
        probability = flat._join(panel.rows[flat.KEYS], challenger, flat.HEADS)[
            flat.HEADS
        ].to_numpy(float)
        panel.check(probability)
        result = flat.comparison._summary(
            {
                "prospective": (
                    panel.base,
                    flat.comparison._vector_scores(panel, probability),
                    panel.days,
                )
            },
            ["prospective"],
        )
    sealed = c.seal(
        {
            "registry_sha": record["registry_sha"],
            "settlement_sha": receipts,
            "scores": result,
        },
        "report_sha",
    )
    return store.write_json(f"scores/{sealed['report_sha']}.json", sealed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "rehearse", "capture", "score"))
    cli.add_argument("--date", type=date.fromisoformat)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()

    def clock():
        return datetime.now(UTC)

    if args.action == "prepare":
        path = prepare(args.output, now=clock())
    elif args.action == "score":
        path = score(args.output, now=clock())
    else:
        if args.date is None:
            cli.error("--date is required for capture and rehearse")
        path = replay(
            args.date, args.output, clock=clock, rehearse=args.action == "rehearse"
        )
    print(path, flush=True)


if __name__ == "__main__":
    main()
