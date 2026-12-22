"""Factorial comparison of turf data reconstruction and native probability corrections."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_recent_card_backfill as history
from . import stable_turf_v4_entropic_cycles as candidate
from . import stable_turf_v4_native_replay as reference

c, flat, v4, native = reference.c, reference.flat, reference.v4, reference.native
KEYS, HEADS, LABELS = list(v4.KEYS), list(v4.HEADS), list(v4.LABELS)
OUT = candidate.OUT.with_name("stable-turf-v4-matched-diagnostics-20261204-v3")
SOURCES = ("original", "reconstructed")


def _bundle(pins):
    read = flat.production._doc
    bundle = v4.train.OUTPUT / v4.FIRST / v4.policy()["id"]
    enrolled = read(bundle / "registration.json", "registration_sha", pins)
    adopted = read(bundle / "report.json", "report_sha", pins)
    flat._checked_file(bundle / "layers.json", adopted["coefficients_sha"], pins)
    root = candidate.OUT
    research = read(root / "report.json", "report_sha", pins)
    lock = read(root / "locked-chain.json", "lock_sha", pins)
    declaration = read(root / "registration.json", "study_sha", pins)
    c.require(
        enrolled["registration_sha"] == adopted["registration_sha"]
        and research["adopted_bundle_sha"] == adopted["report_sha"]
        and research["lock_sha"] == lock["lock_sha"]
        and lock["study_sha"] == declaration["study_sha"]
        and research["working_promotions"] == [48]
        and research["same_day_odds_mutation_bitwise"],
        "TURF_DIAGNOSTICS_LOCKED_ARTIFACT",
    )
    step = root / "round-048"
    detail = read(step / "report.json", "report_sha", pins)
    description = read(step / "registration.json", "round_sha", pins)
    model = c.read(flat._checked_file(step / "model.json", detail["model_sha"], pins))
    c.require(
        detail["report_sha"] == lock["rounds"][47]["report_sha"]
        and detail["round_sha"] == description["round_sha"]
        and detail["working_adoption"] == model["working_option"],
        "TURF_DIAGNOSTICS_FIXED_HYPOTHESIS",
    )
    layer = {
        "group": description["group"],
        "method": description["method"],
        "option": model["working_option"],
        "weights": model["fits"][v4.FIRST]["weights"],
    }
    tape = flat.production._table(
        root / "frozen-candidate.parquet", research["forecast_sha"], pins
    )
    saved = tape.loc[tape.source.eq("saved_morning_original")]
    return bundle, adopted, research, layer, saved


def _target_card(day, inputs):
    """Use the ordinary archive card decoder on the exact captured pre-race bytes."""
    roster, entries, _, _ = history.long_dataset._entries(
        day, {kind: [member] for kind, member in inputs.items()}
    )
    rows = pd.DataFrame(roster).merge(
        pd.DataFrame(entries), on=KEYS, how="inner", validate="one_to_one"
    )
    ids = set(rows[["race_id", "horse_number"]].itertuples(index=False, name=None))
    workout = history.morning.workout_fields(inputs, ids)
    for key in history.publisher.WORKOUT:
        rows[key] = [
            workout[rid, n].get(key)
            for rid, n in rows[["race_id", "horse_number"]].itertuples(
                index=False, name=None
            )
        ]
    return rows.reindex(columns=list(history.morning.ROW_DTYPES)).astype(
        history.morning.ROW_DTYPES
    )


def _predict(bundle, layer, rows, form, day):
    aligned = flat._order(rows)
    sizes = flat.refinement.odds.sizes_from_ids(aligned.race_id.to_numpy())
    card = native._projection(aligned, sizes, form, day)
    card = flat._order(card)
    base = v4.predict(card, bundle)[HEADS].to_numpy(float)

    def estimate(frame, probabilities):
        panel = native.Field(frame, probabilities)
        design = candidate._feature(frame, panel, layer["group"], layer["method"])
        penalty, mix = layer["option"]
        shift = mix * np.einsum(
            "nkd,d->nk", design, np.asarray(layer["weights"][str(penalty)])
        )
        return panel._balanced(shift)

    fitted = estimate(card, base)
    mutated = card.assign(**v4.train.hurdle.baseline.deployed.PRICE_MUTATION)
    probabilities = v4.predict(mutated, bundle)[HEADS].to_numpy(float)
    np.testing.assert_array_equal(base, probabilities)
    np.testing.assert_array_equal(fitted, estimate(mutated, probabilities))
    return card, card[KEYS].assign(
        **{
            **dict(zip(HEADS, base.T, strict=True)),
            **{f"candidate_{h}": fitted[:, i] for i, h in enumerate(HEADS)},
        }
    )


def _project(bridge, day, cutoff, wanted, bundle, layer):
    originals = bridge.saved[day.isoformat()]
    ordinary, existing_form, _ = bridge.project(day, wanted)
    reconstructed = _target_card(day, originals)
    reconstructed = reconstructed.loc[
        reconstructed.entry_status.eq("started") & reconstructed.track_code.eq(1)
    ]
    reconstructed = bridge._select(reconstructed, wanted)
    reconstructed = flat._order(reconstructed)
    reconstructed["field_size"] = reconstructed.groupby(
        "race_id", sort=False
    ).horse_id.transform("size")
    updated, receipt, _, verified_form = history.publisher._history_with_form(
        bridge.release, history.RELEASE, reconstructed, day, cutoff
    )
    c.require(
        receipt == bridge.traces[f"{day}/live_history"],
        "TURF_DIAGNOSTICS_FORM_RECEIPTS_DIFFER",
    )
    proof = {
        "old_form_through": str(existing_form.race_date.max()),
        "reconstructed_form_through": str(verified_form.race_date.max()),
        "new_form_days": sorted(
            set(verified_form.race_date) - set(existing_form.race_date)
        ),
        "old_form_rows": len(existing_form),
        "new_form_rows": len(verified_form),
    }
    original_card, first = _predict(bundle, layer, ordinary, existing_form, day)
    rebuilt_card, second = _predict(bundle, layer, updated, verified_form, day)
    feature_cols = sorted(set(candidate.CARD) | set(v4.study.CARD))
    pd.testing.assert_frame_equal(
        original_card[KEYS], rebuilt_card[KEYS], check_dtype=False
    )
    counts = {}
    for name in feature_cols:
        before = pd.to_numeric(original_card[name]).to_numpy(float, na_value=np.nan)
        after = pd.to_numeric(rebuilt_card[name]).to_numpy(float, na_value=np.nan)
        change = ~np.isclose(before, after, rtol=0, atol=1e-10, equal_nan=True)
        counts[name] = int(change.sum())
    return {"original": first, "reconstructed": second}, {
        **proof,
        "changed_runner_counts": counts,
    }


def _score(rows, truth):
    labels = flat._join(rows[KEYS], truth, LABELS)
    book = v4.study.Scores(labels)
    events = {}
    changes = {}
    for source in SOURCES:
        for stage in ("raw", "corrected"):
            for model in ("v4", "candidate"):
                names = [f"{source}_{stage}_{model}_{head}" for head in HEADS]
                events[source, stage, model] = book.events(rows[names].to_numpy(float))
            changes[f"{source}_{stage}_candidate_vs_v4"] = book.compare(
                events[source, stage, "v4"],
                events[source, stage, "candidate"],
                intervals=True,
            )
        for model in ("v4", "candidate"):
            changes[f"{source}_{model}_corrected_vs_raw"] = book.compare(
                events[source, "raw", model],
                events[source, "corrected", model],
                intervals=True,
            )
    for stage in ("raw", "corrected"):
        for model in ("v4", "candidate"):
            changes[f"{stage}_{model}_reconstructed_vs_original"] = book.compare(
                events["original", stage, model],
                events["reconstructed", stage, model],
                intervals=True,
            )
    adjusted = {}
    for stage in ("raw", "corrected"):
        hint = {}
        for name in v4.study.METRICS:
            first = (
                events["original", stage, "candidate"][name][0]
                - events["original", stage, "v4"][name][0]
            )
            second = (
                events["reconstructed", stage, "candidate"][name][0]
                - events["reconstructed", stage, "v4"][name][0]
            )
            hint[name] = float(
                (second - first).sum() / events["original", stage, "v4"][name][1].sum()
            )
        adjusted[stage] = hint
    return changes, adjusted


@threadpool_limits.wrap(limits=1)
def run():
    current = history.publisher._history_with_form
    recent = history.publisher._recent

    def freeze_original(*args, **kwargs):
        return current(*args, **{**kwargs, "recover": False})

    def freeze_recent(*args, **kwargs):
        return recent(*args, **{**kwargs, "include_formal_receipts": False})

    # The published v4 comparator was produced before new-history recovery. Keep
    # this experiment on that exact reference, including the downstream graph.
    with (
        patch.object(
            history.publisher, "_history_with_form", side_effect=freeze_original
        ),
        patch.object(history.publisher, "_recent", side_effect=freeze_recent),
    ):
        return _run()


def _run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            history.__file__,
            reference.__file__,
            candidate.__file__,
            native.__file__,
        )
    }
    bundle, adopted, frozen, layer, turf = _bundle(pins)
    active, controls = flat.production.load(pins)
    native_report = flat.production._doc(
        reference.OUT / "report.json", "report_sha", pins
    )
    old = flat.production._table(
        reference.OUT / "native-turf-predictions.parquet",
        native_report["files"]["native-turf-predictions.parquet"],
        pins,
    )
    bridge = history.Archive(pins)
    combined = pd.concat(
        (turf.assign(track_code=1), controls["dirt"][1].assign(track_code=2)),
        ignore_index=True,
    )
    dates = sorted(turf.race_date.unique())
    declaration = c.seal(
        {
            "inputs": pins,
            "trained_v4_sha": adopted["report_sha"],
            "hypothesis_sha": frozen["report_sha"],
            "layer": layer,
            "dates": dates,
            "reconstructed_source": "Same original pre-race bytes. Archive card constructor and the same existing lagged, timestamp-proven history; no Nov 7–8 history repair in core factorial.",
            "correction_sources": "Same actual captured card, native history binding and fixed v16 correction coefficients for both input runs.",
            "outcomes_source": "same complete official starter and payout keys",
            "odds_in_probability": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", declaration)
    all_rows, all_trace = [], {}
    now = datetime.now(UTC)
    registry = {"release": active, "layers": []}
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(bridge.morning["days"][stamp]["cutoff"])
        day_meta = turf.loc[turf.race_date.eq(stamp)]
        projected, trace = _project(bridge, day, cutoff, day_meta[KEYS], bundle, layer)
        all_trace[stamp] = trace
        country = flat._order(day_meta[KEYS])
        proof_current = flat._join(
            country, day_meta, [*HEADS, *(f"candidate_{h}" for h in HEADS)]
        )
        np.testing.assert_allclose(
            projected["original"].iloc[:, len(KEYS) :],
            proof_current.iloc[:, len(KEYS) :],
            atol=2e-12,
            rtol=0,
        )
        shift = {}
        prior_control = None
        for source in SOURCES:
            tape = projected[source]
            wanted = pd.concat(
                (
                    tape.assign(track_code=1),
                    combined.loc[
                        combined.race_date.eq(stamp) & combined.track_code.eq(2),
                        [*KEYS, "track_code"],
                    ],
                ),
                ignore_index=True,
            )
            trial_fields = [*HEADS, *(f"candidate_{h}" for h in HEADS)]

            def estimate(rows, _history, _sizes, _day, _layers):
                targets = rows.loc[rows.track_code.eq(1), KEYS].reset_index(drop=True)
                look = flat._join(targets, tape, trial_fields)
                return (
                    targets,
                    look[HEADS].to_numpy(float),
                    look[[f"candidate_{h}" for h in HEADS]].to_numpy(float),
                )

            with patch.object(native, "_estimate", side_effect=estimate):
                adjusted, _ = native._run_day(
                    day,
                    cutoff,
                    now,
                    bridge.saved[stamp],
                    wanted,
                    registry,
                    rehearsal=True,
                )
            aligned = flat._join(
                country,
                adjusted,
                [
                    f"{kind}_{head}"
                    for kind in ("v16", "v3", "campaign")
                    for head in HEADS
                ],
            )
            active_vec = aligned[[f"v16_{h}" for h in HEADS]].to_numpy(float)
            baseline = flat._join(
                country,
                old,
                [f"{label}_{h}" for label in ("v16", "campaign") for h in HEADS],
            )
            np.testing.assert_allclose(
                active_vec, baseline[[f"v16_{h}" for h in HEADS]], atol=2e-12, rtol=0
            )
            if prior_control is not None:
                np.testing.assert_array_equal(prior_control, active_vec)
            else:
                prior_control = active_vec
                np.testing.assert_allclose(
                    aligned[[f"v3_{h}" for h in HEADS]],
                    baseline[[f"campaign_{h}" for h in HEADS]],
                    atol=2e-12,
                    rtol=0,
                )
            raw = flat._join(country, tape, trial_fields)
            for label, branch in (("v4", "v3"), ("candidate", "campaign")):
                for output in HEADS:
                    source_key = output if label == "v4" else f"candidate_{output}"
                    shift[f"{source}_raw_{label}_{output}"] = raw[source_key]
                    shift[f"{source}_corrected_{label}_{output}"] = aligned[
                        f"{branch}_{output}"
                    ]
        all_rows.append(country.assign(**shift))
        print(
            stamp,
            country.race_id.nunique(),
            "fully matched",
            trace["new_form_days"],
            flush=True,
        )
    table = flat._order(pd.concat(all_rows, ignore_index=True))
    scores, interaction = _score(table, turf)
    file = store.write_parquet("matched-runners.parquet", table)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": declaration["registration_sha"],
                "races": int(table.race_id.nunique()),
                "runner_rows": len(table),
                "scores": scores,
                "input_by_candidate_delta_interaction": interaction,
                "source_changes": all_trace,
                "input_members": bridge.traces,
                "latest_source_pins": pins,
                "same_day_odds_mutation_bitwise": True,
                "same_native_control_bitwise_between_sources": True,
                "unchanged_dirt_between_streams": True,
                "same_saved_morning_dates_reused": True,
                "serving_changed": False,
                "files": {file.name: c.file_sha(file)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
