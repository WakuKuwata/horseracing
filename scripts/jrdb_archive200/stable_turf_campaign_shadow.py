"""Stage a fixed turf campaign contender and replay it privately through v16."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as features
from . import stable_dirt_margin_shadow as shared
from . import stable_turf_v3_campaign as campaign

c, flat, admitted = campaign.c, campaign.flat, campaign.admitted
publisher, native, serving = shared.publisher, shared.native, shared.serving
rival = campaign.history.locked.rival
KEYS, HEADS = list(campaign.KEYS), list(campaign.HEADS)
TRAINING = campaign.train.OUTPUT / admitted.FIRST / admitted.policy()["id"]
EXPANDED = campaign.OUT.with_name(
    "stable-turf-campaign-expanded-validation-20261203-v1"
)
OUT = serving.artifact_root(c.ROOT).parent / "stable-turf-campaign-shadow-20261204-v1"
STREAMS = ("v16", "v3", "campaign")


def _evidence(pins):
    read = flat.production._doc
    register = read(campaign.OUT / "registration.json", "registration_sha", pins)
    locked = read(campaign.OUT / "locked-chain.json", "lock_sha", pins)
    result = read(campaign.OUT / "report.json", "report_sha", pins)
    expanded = read(EXPANDED / "report.json", "report_sha", pins)
    training = read(TRAINING / "report.json", "report_sha", pins)
    contract = read(TRAINING / "registration.json", "registration_sha", pins)
    c.require(
        register["registration_sha"]
        == locked["registration_sha"]
        == result["registration_sha"]
        and result["lock_sha"] == locked["lock_sha"]
        and training["registration_sha"] == contract["registration_sha"]
        and training["report_sha"]
        == result["adopted_v3_sha"]
        == register["adopted_v3_sha"]
        and register["target_day_jra_odds_in_predictors"] is False
        and result["same_day_odds_mutation_bitwise"] is True
        and result["rounds_completed"] == len(locked["rounds"]) == 100
        and not result["admissible_for_canonical_training"],
        "TURF_CAMPAIGN_SHADOW_LINEAGE",
    )
    flat._checked_file(TRAINING / "transport.json", training["coefficients_sha"], pins)
    parent = TRAINING.parent / contract["policy"]["foundation"]
    base_report = read(parent / "report.json", "report_sha", pins)
    flat._checked_file(
        parent / "registration.json", c.file_sha(parent / "registration.json"), pins
    )
    c.require(
        base_report["report_sha"] == contract["foundation_report_sha"],
        "TURF_CAMPAIGN_SHADOW_FOUNDATION",
    )
    for path, value in base_report["files"].items():
        flat._checked_file(parent / path, value, pins)
    expanded_register = read(EXPANDED / "registration.json", "registration_sha", pins)
    c.require(
        expanded["registration_sha"] == expanded_register["registration_sha"],
        "TURF_CAMPAIGN_SHADOW_EXPANDED_LINEAGE",
    )
    ordered = []
    for round_ in locked["rounds"]:
        if not round_["working_adoption"]:
            continue
        folder = campaign.OUT / f"round-{round_['round']:03d}"
        record = read(folder / "report.json", "report_sha", pins)
        c.require(
            record["report_sha"] == round_["report_sha"]
            and record["working_adoption"] == round_["working_adoption"],
            "TURF_CAMPAIGN_SHADOW_LAYER",
        )
        data = c.read(
            flat._checked_file(folder / "model.json", record["model_sha"], pins)
        )
        anchor = admitted.FIRST
        fit = data["anchors"][anchor]
        c.require(
            fit["through"] <= contract["period"]["results_through"] < anchor,
            "TURF_CAMPAIGN_SHADOW_FIT_TIME",
        )
        ordered.append(
            (
                round_["signal"],
                round_["method"],
                round_["working_adoption"],
                {anchor: fit},
            )
        )
    c.require(
        len(ordered) == locked["working_promotions"] > 0,
        "TURF_CAMPAIGN_SHADOW_LAYER_COUNT",
    )
    key = "morning-locked.parquet"
    known = flat._checked_file(campaign.OUT / key, result["files"][key], pins)
    return result, expanded, training, contract, ordered, known


def prepare(output, *, now):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (
            __file__,
            campaign.__file__,
            admitted.__file__,
            features.__file__,
            rival.__file__,
            publisher.__file__,
        )
    }
    result, expanded, training, contract, ordered, known = _evidence(pins)
    active, receipt = flat.production._active(pins)
    current = {
        "training_sha": training["report_sha"],
        "experiment_sha": result["report_sha"],
        "frozen_lock_sha": result["lock_sha"],
        "expanded_sha": expanded["report_sha"],
        "release": active,
        "release_receipt_sha": receipt["receipt_sha"],
        "period": contract["period"],
        "layers": ordered,
        "previous_evaluation_dates": sorted(
            pd.read_parquet(known, columns=["race_date"]).race_date.unique()
        ),
        "sources": pins,
        "status": "private_parallel_validation",
        "training_adopted": False,
        "serving_activation": False,
        "same_day_odds_in_predictors": False,
    }
    dest = store.path("registry.json")
    if dest.is_file():
        existing = _load(store)
        c.require(
            c.canonical({k: existing[k] for k in current}) == c.canonical(current),
            "TURF_CAMPAIGN_SHADOW_REGISTRY_DRIFT",
        )
        return dest
    return store.write_json(
        "registry.json",
        c.seal({**current, "registered_at": now.isoformat()}, "registry_sha"),
    )


def _load(store):
    reference = c.sealed(c.read(store.path("registry.json")), "registry_sha")
    c.require(
        all(c.file_sha(path) == sha for path, sha in reference["sources"].items()),
        "TURF_CAMPAIGN_SHADOW_SOURCE_DRIFT",
    )
    return reference


class Field:
    check = flat.p.Panel.check
    _balanced = flat.p.Panel._balanced

    def __init__(self, rows, probability):
        self.__dict__.update(vars(admitted._layout(rows)))
        self.p = probability
        self.mass = np.diff(
            np.column_stack((np.zeros(len(rows)), probability, np.ones(len(rows)))),
            axis=1,
        )


def _projection(rows, sizes, history, day):
    end = (day - timedelta(days=rival.LAG)).isoformat()
    c.require(history.race_date.max() <= end, "TURF_CAMPAIGN_SHADOW_FORM_TIME")
    card = native._clock_rows(rows, sizes, history, day)
    turf = card.loc[card.track_code.eq(1)].reset_index(drop=True)
    whole = history.loc[
        history.race_id.isin(
            history.loc[history.horse_id.isin(turf.horse_id), "race_id"]
        )
    ]
    context = features._horse_history(
        turf.assign(distance_band=features._band(turf.distance)), whole
    )
    form = history.loc[history.race_date.ge((day - timedelta(days=600)).isoformat())]
    return rival._project(context, form)


def _estimate(rows, history, sizes, day, layers):
    card = _projection(rows, sizes, history, day)
    v3 = admitted.predict(card, TRAINING)
    pd.testing.assert_frame_equal(v3[KEYS], card[KEYS])
    probability = v3[HEADS].to_numpy(float)
    for layer in layers:
        probability = campaign._replay_step(
            Field(card, probability), card, layer, admitted.FIRST
        )
    return card[KEYS], v3[HEADS].to_numpy(float), probability


def _run_day(day, cutoff, now, originals, records, registry, *, rehearsal):
    posts_raw = tuple(
        publisher.ApprovedRaw(
            k,
            f"{k}{day:%y%m%d}.txt",
            inputs.raw,
            publisher.morning.reference(inputs)["member_sha256"],
        )
        for k, inputs in originals.items()
        if k in publisher.morning.KINDS
    )
    program = publisher._prepare(publisher.NativeEntryBundle(day, posts_raw), day)
    posts = {
        key: datetime.combine(day, p.post_time, serving.JST)
        for key, (p, _) in program.items()
    }
    rows, _ = publisher._forecast_rows(day, originals, cutoff, posts, cutoff, (1, 2))
    if rehearsal:
        rows = rows.loc[rows.race_id.isin(records.race_id)].reset_index(drop=True)
    turf = rows.loc[rows.track_code.eq(1), KEYS].reset_index(drop=True)
    c.require(
        not turf.empty
        and (rehearsal or all(now < posts[rid] for rid in turf.race_id.unique())),
        "TURF_CAMPAIGN_SHADOW_PREPOST",
    )
    active = (
        registry["release"] if rehearsal else serving.release_for(c.ROOT, day, now=now)
    )
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        active == registry["release"]
        and parent["release_sha"] == active["turf_connection_release_sha"],
        "TURF_CAMPAIGN_SHADOW_RELEASE",
    )
    form, receipts, raw = None, None, None
    old_history, old_predict = publisher._history_with_form, publisher._predict

    def history(*args, **kwargs):
        nonlocal form, receipts
        current, proof, previous, form = old_history(*args, **kwargs)
        c.require(
            receipts is None or receipts == proof, "TURF_CAMPAIGN_SHADOW_HISTORY_DRIFT"
        )
        receipts = proof
        return current, proof, previous, form

    def predict(inputs, spec, model, sizes):
        nonlocal raw
        base = old_predict(inputs, spec, model, sizes)
        if stream == "v16":
            return base
        c.require(form is not None, "TURF_CAMPAIGN_SHADOW_NO_FORM")
        keys, original, alternative = _estimate(
            inputs, form, sizes, day, registry["layers"]
        )
        pd.testing.assert_frame_equal(turf, keys, check_dtype=False)
        if raw is not None:
            for computed, last in zip((original, alternative), raw, strict=True):
                np.testing.assert_array_equal(computed, last)
        raw = original, alternative
        base[inputs.track_code.eq(1).to_numpy()] = (
            alternative if stream == "campaign" else original
        )
        return base

    output = {}
    with TemporaryDirectory(prefix="turf-campaign-shadow-") as temp:
        scratch = Path(temp).resolve()
        arguments = (originals, day, rows[KEYS], cutoff, now, active, parent)
        with (
            patch.object(publisher, "_history_with_form", side_effect=history),
            patch.object(publisher, "_predict", side_effect=predict),
        ):
            for stream in STREAMS:
                result, _ = native.replay._replay_day(
                    "flat", scratch / stream, *arguments
                )
                if rehearsal and stream == "campaign":
                    changed, _ = native.replay._replay_day(
                        "flat", scratch / "changed_prices", *arguments, mutate=True
                    )
                    pd.testing.assert_frame_equal(result, changed, check_exact=True)
                for rid in rows.race_id.unique():
                    native.deployed._verify_proof(
                        scratch / stream, day, rid, active, parent, cutoff
                    )
                output[stream] = result
    dirt = rows.loc[rows.track_code.eq(2), KEYS]
    for stream in ("v3", "campaign"):
        pd.testing.assert_frame_equal(
            flat._join(dirt, output["v16"], HEADS),
            flat._join(dirt, output[stream], HEADS),
            check_exact=True,
        )
    if rehearsal:
        for name, values in zip(("", "candidate_"), raw, strict=True):
            expect = [name + h for h in HEADS]
            known = flat._join(turf, records.loc[records.track_code.eq(1)], expect)[
                expect
            ]
            np.testing.assert_allclose(
                values, known.to_numpy(float), atol=2e-12, rtol=0
            )
    tape = turf.assign(post_at=turf.race_id.map(posts).map(datetime.isoformat))
    for stream, result in output.items():
        aligned = flat._join(turf, result, HEADS)
        tape = tape.assign(
            **{f"{stream}_{head}": aligned[head].to_numpy() for head in HEADS}
        )
    return tape, receipts


@threadpool_limits.wrap(limits=1)
def capture(day, output, *, clock, rehearsal=False):
    store = ArtifactStore(output.resolve())
    registry = _load(store)
    now = clock()
    cutoff = publisher.morning_cutoff(day)
    stamp = day.isoformat()
    c.require(
        registry["period"]["anchor"] <= stamp < registry["period"]["next_anchor"],
        "TURF_CAMPAIGN_SHADOW_OUTSIDE_HALF",
    )
    folder = f"{'rehearsals' if rehearsal else 'observations'}/{stamp}"
    prior = store.path(f"{folder}/receipt.json")
    if prior.is_file():
        seen = c.sealed(c.read(prior), "receipt_sha")
        c.require(
            seen["registry_sha"] == registry["registry_sha"]
            and seen["rehearsal"] is rehearsal,
            "TURF_CAMPAIGN_SHADOW_RECEIPT_CHANGED",
        )
        flat._checked_file(
            prior.with_name("predictions.parquet"), seen["prediction_sha"], {}
        )
        return prior
    records = None
    if rehearsal:
        c.require(
            stamp in registry["previous_evaluation_dates"],
            "TURF_CAMPAIGN_SHADOW_REHEARSAL_DATE",
        )
        control = flat.production.load({})[1]
        tape = [
            control[side][1][KEYS].assign(track_code=kind)
            for side, kind in (("turf", 1), ("dirt", 2))
        ]
        records = pd.concat(tape, ignore_index=True)
        historical = pd.read_parquet(campaign.OUT / "morning-locked.parquet")
        records = records.merge(historical, on=KEYS, validate="one_to_one", how="left")
        records = records.loc[records.race_date.eq(stamp)]
    else:
        c.require(
            stamp not in registry["previous_evaluation_dates"]
            and datetime.fromisoformat(registry["registered_at"]) < cutoff <= now
            and now.astimezone(serving.JST).date() == day,
            "TURF_CAMPAIGN_SHADOW_PROSPECTIVE_DATE",
        )
    originals = shared._inputs(day, cutoff)
    tape, history = _run_day(
        day, cutoff, now, originals, records, registry, rehearsal=rehearsal
    )
    computed = clock()
    c.require(
        rehearsal
        or all(computed < datetime.fromisoformat(t) for t in tape.post_at.unique()),
        "TURF_CAMPAIGN_SHADOW_FINISHED_TOO_LATE",
    )
    data = store.write_parquet(f"{folder}/predictions.parquet", tape)
    return store.write_json(
        f"{folder}/receipt.json",
        c.seal(
            {
                "registry_sha": registry["registry_sha"],
                "date": stamp,
                "cutoff": cutoff.isoformat(),
                "computed_at": computed.isoformat(),
                "rehearsal": rehearsal,
                "races": tape.race_id.nunique(),
                "members": {
                    k: publisher.morning.reference(v) for k, v in originals.items()
                },
                "history": history,
                "prediction_sha": c.file_sha(data),
            },
            "receipt_sha",
        ),
    )


def score(output, *, now):
    store = ArtifactStore(output.resolve())
    registry = _load(store)
    captured, labels, sources = [], [], []
    for proof in sorted(store.root.glob("observations/*/receipt.json")):
        receipt = c.sealed(c.read(proof), "receipt_sha")
        c.require(
            receipt["registry_sha"] == registry["registry_sha"]
            and receipt["rehearsal"] is False,
            "TURF_CAMPAIGN_SHADOW_SCORING_RECEIPT",
        )
        path = proof.with_name("predictions.parquet")
        tape = flat.production._table(path, receipt["prediction_sha"], {})
        for race, runners in tape.groupby("race_id", sort=False):
            day = receipt["date"]
            post = datetime.fromisoformat(runners.post_at.iloc[0])
            c.require(
                runners.race_date.eq(day).all()
                and datetime.fromisoformat(receipt["computed_at"]) < post,
                "TURF_CAMPAIGN_SHADOW_SCORING_TIME",
            )
            field = set(runners[KEYS[2:]].itertuples(index=False, name=None))
            marked, reason = shared.settlement._settled_field(
                day, race, post, field, now, None
            )
            if reason:
                continue
            frame, fingerprint = marked
            if frame.place_training_eligible.all():
                captured.append(runners)
                labels.append(frame)
                sources.append(
                    {
                        "date": day,
                        "race_id": race,
                        "settlement_sha": fingerprint,
                        "observation_sha": receipt["receipt_sha"],
                    }
                )
    results = {}
    if captured:
        tape = pd.concat(captured, ignore_index=True)
        settled = pd.concat(labels, ignore_index=True)

        def probabilities(stream):
            return tape[KEYS].assign(
                **{h: tape[f"{stream}_{h}"].to_numpy(float) for h in HEADS}
            )

        frame = flat._join(settled, probabilities("v16"), HEADS)
        panel = flat.p.Panel(frame)
        events = {}
        for stream in STREAMS:
            values = flat._join(panel.rows[KEYS], probabilities(stream), HEADS)[
                HEADS
            ].to_numpy(float)
            panel.check(values)
            events[stream] = flat.comparison._vector_scores(panel, values)
        results = {
            f"campaign_vs_{stream}": flat.comparison._summary(
                {"observed": (events[stream], events["campaign"], panel.days)},
                ["observed"],
            )
            for stream in ("v16", "v3")
        }
    summary = c.seal(
        {
            "registry_sha": registry["registry_sha"],
            "sources": sources,
            "scores": results,
        },
        "report_sha",
    )
    return store.write_json(f"scores/{summary['report_sha']}.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "rehearse", "capture", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--date", type=date.fromisoformat)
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
            capture(
                args.date, args.output, clock=clock, rehearsal=args.action == "rehearse"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
