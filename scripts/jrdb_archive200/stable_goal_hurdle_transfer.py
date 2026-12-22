"""Refit hurdle predictions with surface- and venue-specific flat evidence for newcomers."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_same_race_morning_gap as replay
from . import stable_hurdle_three_year_cycles as study
from . import stable_hurdle_three_year_form_features as form


c, src, training, deploy = study.c, study.native, study.training, replay.deploy
KEYS, HEADS, LABELS = study.KEYS, study.HEADS, study.prior.LABELS
OUT = study.OUT.with_name("stable-goal-hurdle-transfer-20261204-v1")
CONTROL = study.BASE
CANDIDATE = "flat_transfer_by_surface_and_venue"
FEATURES = (
    "flat_transfer_turf_rank",
    "flat_transfer_dirt_rank",
    "flat_transfer_turf_support",
    "flat_transfer_dirt_support",
    "flat_transfer_local_turf_rank",
    "flat_transfer_local_dirt_rank",
    "flat_transfer_endurance_rank",
    "flat_transfer_finish_reliability",
)
RECENCY_HALF_LIFE = 120.0
PRIOR_SUPPORT = 2.0


def _read(path, field, pins):
    return replay._read(path, field, pins)


def _table(path, expected, pins, columns=None):
    c.require(c.file_sha(path) == expected, "HURDLE_TRANSFER_SOURCE_DRIFT")
    pins[str(path)] = expected
    return pd.read_parquet(path, columns=columns)


def _load(pins):
    data = study.OUT
    cached = _read(data / "archive-inputs.json", "cache_sha", pins)
    scope = _read(data / "official-obstacle-projections.json", "report_sha", pins)
    experiment = _read(data / "report-100.json", "report_sha", pins)
    earlier = _read(replay.OUT / "report.json", "report_sha", pins)
    archive = _table(
        data / "archive-training.parquet",
        cached["files"]["archive-training.parquet"],
        pins,
    )
    rows = _table(
        data / "official-obstacle-projections.parquet", scope["projection_sha"], pins
    )
    reference = _table(
        data / "original-predictions.parquet",
        experiment["baseline_predictions_sha"],
        pins,
    )
    saved = _table(
        replay.OUT / "same-race-predictions.parquet", earlier["prediction_sha"], pins
    )
    inputs = study.prior.baseline.ref.DATA
    history_report = _read(inputs / "manifest.json", "manifest_sha", pins)
    history_path = training._manifest_file(inputs, history_report, "history.parquet")
    history = _table(
        history_path,
        history_report["files"]["history.parquet"]["sha256"],
        pins,
        src.HISTORY,
    )
    study.prior.baseline._align(rows, reference, [*KEYS, *LABELS])
    actual_ids = {
        rid
        for rid, source in scope["projection_modes"].items()
        if source == "saved_morning"
    }
    c.require(
        rows.race_id.nunique() == 366
        and len(actual_ids) == 6
        and set(saved.race_id) == actual_ids
        and earlier["deployed_v7_exact_reproduction"]
        and not scope["remaining"],
        "HURDLE_TRANSFER_REGISTERED_SCOPE",
    )
    c.require(
        len(set(FEATURES).intersection(cached["numeric"])) == 0
        and not any("odds" in name.lower() for name in [*FEATURES, *cached["numeric"]]),
        "HURDLE_TRANSFER_PREDICTOR_CONTRACT",
    )
    return archive, rows, reference, saved, actual_ids, cached, history_report, history


def _project(rows, events):
    past = events.loc[
        events.track_code.isin((1, 2)) & events.horse_id.isin(rows.horse_id)
    ]
    c.require(
        not past.empty and not past.duplicated(KEYS).any(),
        "HURDLE_TRANSFER_AMBIGUOUS_HISTORY",
    )
    book = form.Ledger(past, "horse_id")
    dates = rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
    offsets, elapsed, known = book.previous(rows.horse_id, dates, 8)
    ledger = book.rows
    track = ledger.track_code.to_numpy(int)[offsets]
    venue = ledger.venue_code.astype(int).to_numpy()[offsets]
    distances = ledger.distance.to_numpy(float, na_value=np.nan)[offsets]
    rank = ledger.finish_order.to_numpy(float, na_value=np.nan)[offsets]
    size = ledger.field_size.to_numpy(float, na_value=np.nan)[offsets]
    complete = (
        known
        & ledger.result_status.eq("finished").to_numpy(bool)[offsets]
        & np.isfinite(rank)
        & (size > 1)
    )
    merit = np.where(complete, (1 - (rank - 1) / (size - 1).clip(1)).clip(0, 1), 0.5)
    weight = known * np.exp2(-elapsed / RECENCY_HALF_LIFE)
    local = venue == rows.venue.to_numpy(float, na_value=np.nan)[:, None]
    endurance = np.nan_to_num(((distances - 1600) / 800).clip(0, 1), nan=0.0)
    novel = rows.jump_starts.fillna(0).clip(lower=0).to_numpy(float)
    shrink = 1.0 / (1 + 2 * novel)
    turf, dirt = track == 1, track == 2

    def centered(group, signal=merit, eligible=complete, reference=0.5):
        usable = weight * group * eligible
        return (
            shrink
            * np.sum(usable * (signal - reference), axis=1)
            / (PRIOR_SUPPORT + usable.sum(axis=1))
        )

    projected = np.column_stack(
        (
            centered(turf),
            centered(dirt),
            shrink * np.sum(weight * turf, axis=1),
            shrink * np.sum(weight * dirt, axis=1),
            centered(turf & local),
            centered(dirt & local),
            centered(endurance),
            centered(known, complete, known, 0.95),
        )
    )
    c.require(np.isfinite(projected).all(), "HURDLE_TRANSFER_BAD_FEATURES")
    return rows.assign(**dict(zip(FEATURES, projected.T, strict=True)))


def _fit_forecast(parts, rows, numeric, recipe, store, name):
    scores = np.full((len(rows), 3), np.nan)
    dates = rows.race_date.map(study.prior._anchor)
    proof = {}
    for anchor, (learn, tune, boundary) in parts.items():
        judge = dates.eq(anchor)
        if not judge.any():
            continue
        model, spec = training._model(learn, tune, recipe, list(numeric))
        scores[judge] = study._predict(model, rows.loc[judge], spec)
        np.testing.assert_array_equal(
            scores[judge],
            study._predict(
                model, rows.loc[judge].assign(**deploy.PRICE_MUTATION), spec
            ),
        )
        proof[anchor.isoformat()] = {
            "fold": boundary,
            "files": study.prior._persist_fit(store, name, anchor, model, spec),
        }
        print(name, anchor, int(rows.loc[judge, "race_id"].nunique()), flush=True)
    c.require(np.isfinite(scores).all(), "HURDLE_TRANSFER_COVERAGE")
    return scores, proof


def _saved_input(rows, events, receipts, pins):
    source = receipts["original_morning_manifest"]
    manifest_path = Path(source["path"])
    c.require(
        c.file_sha(manifest_path) == source["sha256"], "HURDLE_TRANSFER_MORNING_DRIFT"
    )
    pins[str(manifest_path)] = source["sha256"]
    researcher = deploy.v6.v5.risk.study.adoption
    manifest = researcher.publisher.rank._manifest(
        manifest_path, "jrdb-morning-dataset-v1"
    )
    members = researcher._morning_raw(manifest, sorted(rows.race_date.unique()))
    cards, projected, availability = {}, [], {}
    for stamp, frame in rows.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = researcher.publisher.morning.build_features(day, members[stamp], cutoff)
        card = (
            card.loc[card.race_id.isin(frame.race_id) & card.entry_status.eq("started")]
            .sort_values([*KEYS[:2], "horse_number"])
            .reset_index(drop=True)
        )
        study.prior.baseline._align(frame, card)
        history, references = src.production_history(
            src.ROOT,
            day,
            cutoff,
            events,
            archive_ready_at=datetime.fromisoformat(receipts["archive_ready_at"]),
        )
        projected.append(_project(frame, history))
        availability[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_results": references,
        }
        cards[stamp] = (card, day, cutoff)
    return pd.concat(projected, ignore_index=True), cards, availability


def _correct(pinned, saved, cards, references, pins):
    release = _read(deploy.release_path(deploy.ROOT), "release_sha", pins)
    parent, loaded, coefficients = deploy.verify_release(deploy.ROOT, release)
    parent_base = _read(
        deploy.serving.obstacle_release_path(deploy.ROOT), "release_sha", pins
    )
    old_tape = references.set_index(KEYS)
    result = {"production_v7": [], f"{CONTROL}_v7": [], f"{CANDIDATE}_v7": []}
    for stamp, (card, day, cutoff) in cards.items():
        frame = saved.loc[saved.race_date.eq(stamp)]
        args = deploy.ROOT, parent, loaded, coefficients
        derived, _, source = deploy.v2._base_prediction(
            deploy.ROOT, parent_base, card, day, cutoff
        )
        installed, witness = deploy._predict(*args, card, day, cutoff)
        actual = old_tape.loc[pd.MultiIndex.from_frame(frame[KEYS])]
        np.testing.assert_array_equal(
            installed, replay.old._array(actual, "installed_v7")
        )
        result["production_v7"].append(installed)
        for name in (CONTROL, CANDIDATE):
            values = pinned[name][saved.race_date.eq(stamp)]

            def replace_base(root, release, entries, forecast_day, until):
                c.require(
                    root == deploy.ROOT
                    and release == parent_base
                    and forecast_day == day
                    and until == cutoff,
                    "HURDLE_TRANSFER_CORRECTION_SCOPE",
                )
                study.prior.baseline._align(card, entries)
                return derived.copy(), values.copy(), source.copy()

            with patch.object(deploy.v2, "_base_prediction", replace_base):
                adjusted, proof = deploy._predict(*args, card, day, cutoff)
                repriced, _ = deploy._predict(
                    *args, card.assign(**deploy.PRICE_MUTATION), day, cutoff
                )
                np.testing.assert_array_equal(adjusted, repriced)
            c.require(
                proof["recent_formal_sed"] == witness["recent_formal_sed"],
                "HURDLE_TRANSFER_CORRECTION_HISTORY",
            )
            if name == CONTROL:
                np.testing.assert_allclose(
                    adjusted,
                    replay.old._array(actual, "saved_adopted_v7"),
                    atol=1e-12,
                    rtol=0,
                )
            result[f"{name}_v7"].append(adjusted)
    return {n: np.concatenate(values) for n, values in result.items()}, release[
        "release_sha"
    ]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (study, form, replay, training, deploy)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    archive, rows, prior, origin, morning_ids, recipe, history_receipt, events = _load(
        pins
    )
    age = rows.race_date.str[:4]
    panels = {
        "all_366_reused": rows.race_date.notna(),
        **{year: age.eq(year) for year in ("2023", "2024", "2025", "2026")},
        "saved_morning_reused": rows.race_id.isin(morning_ids),
    }
    newcomer_races = set(rows.loc[rows.jump_starts.fillna(0).eq(0), "race_id"])
    panels["with_debutants_reused"] = rows.race_id.isin(newcomer_races)
    panels["without_debutants_reused"] = ~panels["with_debutants_reused"]
    registration = c.seal(
        {
            "hypothesis": "Early hurdle form can use flat long-distance, same-venue and surface-separated performance. The evidence should diminish as hurdle starts accumulate.",
            "learned_model": "Existing expanding half-year hurdle tree objective plus one locked feature block",
            "canonical_training_reference": recipe["adopted_witness_sha"],
            "candidate_numeric": list(FEATURES),
            "stock_numeric": recipe["numeric"],
            "fixed_recency_half_life_days": RECENCY_HALF_LIFE,
            "fixed_shrinkage_support": PRIOR_SUPPORT,
            "historical_scope": [study.FIRST, study.LAST],
            "source_cutoff_days": src.LAG_DAYS,
            "sources": pins.copy(),
            "eligible_for_new_final_verdict_race_ids": [],
            "reused_panel_race_ids": {
                name: sorted(set(rows.race_id[mask])) for name, mask in panels.items()
            },
            "same_day_odds_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    archive = _project(archive, events)
    new_rows = _project(rows, events)
    morning_mask = panels["saved_morning_reused"]
    morning, cards, availability = _saved_input(
        rows.loc[morning_mask].reset_index(drop=True), events, history_receipt, pins
    )
    study.prior.baseline._align(new_rows.loc[morning_mask], morning)
    new_rows.loc[morning_mask, list(FEATURES)] = morning[list(FEATURES)].to_numpy()
    parts = study._fit_parts(archive)
    control, fits_control = _fit_forecast(
        parts, new_rows, recipe["numeric"], recipe["original_recipe"], store, CONTROL
    )
    np.testing.assert_array_equal(control, replay.old._array(prior, CONTROL))
    forecast, fits_candidate = _fit_forecast(
        parts,
        new_rows,
        [*recipe["numeric"], *FEATURES],
        recipe["original_recipe"],
        store,
        CANDIDATE,
    )
    raw = {CONTROL: control, CANDIDATE: forecast}
    raw_report = {
        key: study._score(rows.loc[mask], forecast[mask], control[mask])
        for key, mask in panels.items()
        if mask.any()
    }
    raw_path = store.write_parquet("raw-predictions.parquet", study._frame(rows, raw))
    corrected, release_sha = _correct(
        {key: value[morning_mask] for key, value in raw.items()},
        morning,
        cards,
        origin,
        pins,
    )
    comparisons = {
        reference: study._score(
            morning, corrected[f"{CANDIDATE}_v7"], corrected[reference]
        )
        for reference in (f"{CONTROL}_v7", "production_v7")
    }
    morning_path = store.write_parquet(
        "saved-morning-predictions.parquet",
        study._frame(
            morning,
            {**{key: value[morning_mask] for key, value in raw.items()}, **corrected},
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fixed_hypotheses_tested": 1,
                "historical_exact_control_reproduced": True,
                "actual_half_year_refits": len(fits_control) + len(fits_candidate),
                "folds": {CONTROL: fits_control, CANDIDATE: fits_candidate},
                "raw": raw_report,
                "same_day_odds_mutation_bitwise": True,
                "saved_morning": {
                    "release_sha": release_sha,
                    "known_v7_exactly_reproduced": True,
                    "availability_receipts": availability,
                    "comparisons": comparisons,
                },
                "independent_final_races": 0,
                "historical_coverage": "366 scored, all available archive results previously evaluated; only six are genuine replay mornings",
                "disposition": "research only; no independent deployment verdict in this cycle",
                "deployment_changed": False,
                "source_hashes": pins,
                "prediction_files": {
                    p.name: c.file_sha(p) for p in (raw_path, morning_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
