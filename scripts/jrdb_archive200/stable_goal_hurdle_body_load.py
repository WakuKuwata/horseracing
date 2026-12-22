"""Train hurdle models with burden estimated from prior JRDB SED body masses."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_native as native


c, src, study, prior = native.c, native.src, native.study, native.prior
KEYS, CONTROL = prior.KEYS, prior.CONTROL
OUT = study.OUT.with_name("stable-goal-hurdle-body-load-20261205-v1")
CANDIDATE = "prior_mass_normalized_obstacle_burden"
RAW_PROXY = "chronological_annual_native_v1"
FEATURES = (
    "prior_mass_load_fraction",
    "prior_mass_load_relative_to_field",
    "prior_mass_recent_deviation",
    "prior_mass_relative_variability",
    "prior_mass_hurdle_result_at_similar_load",
    "prior_mass_effective_observation_support",
)
FIELDS = {f.name: f for f in src.LAYOUT.fields if f.name in ("weight", "jockey_weight")}
BODY_LIMITS = (250.0, 700.0)
LOAD_LIMITS = (40.0, 75.0)
WINDOW = 365
HALF_LIFE = 120.0
SIMILARITY = 0.65
MUTATION = {
    **native.deploy.PRICE_MUTATION,
    "weight": 321,
    "weight_diff": -100,
    "body_weight": 699,
}


def _from_member(member, known):
    """Read only authenticated actual mass and carried kg for independently keyed entrants."""
    mark = member.day.strftime("%Y%m%d").encode("ascii")
    records, rejected, _ = src.split_records(member.raw, src.LAYOUT.data_length)
    c.require(not rejected, "HURDLE_BODY_LOAD_SED_FRAMING")
    targets = {
        (rid, str(horse)[2:].encode("ascii"), number): horse
        for rid, horse, number in known[KEYS[1:]].itertuples(index=False, name=None)
    }
    wanted = {k[1] for k in targets}
    selected = {}
    for line, _, raw in records:
        blood = raw[10:18]
        if blood not in wanted:
            continue
        rid = src.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        number = int(raw[8:10])
        key = rid, blood, number
        if key not in targets:
            continue
        c.require(
            raw[18:26] == mark and key not in selected, "HURDLE_BODY_LOAD_SED_KEY"
        )
        weight = src.decode_field(raw, FIELDS["weight"], line)
        load = src.decode_field(raw, FIELDS["jockey_weight"], line)
        selected[key] = (
            member.day.isoformat(),
            rid,
            targets[key],
            number,
            weight,
            load,
        )
    return list(selected.values())


def _historic(events, source, horses, pins):
    path = study.prior.baseline.ref.DATA
    manifest = prior._read(path / "manifest.json", "manifest_sha", pins)
    c.require(
        manifest["manifest_sha"] == source["manifest_sha"],
        "HURDLE_BODY_LOAD_HISTORY_PIN",
    )
    witness = path / "formal-sed-sources.json"
    expected = manifest["files"][witness.name]["sha256"]
    c.require(c.file_sha(witness) == expected, "HURDLE_BODY_LOAD_SED_INDEX_DRIFT")
    pins[str(witness)] = expected
    records = json.loads(witness.read_bytes())
    c.require(isinstance(records, list) and records, "HURDLE_BODY_LOAD_SED_INDEX")
    refs = {entry["day"]: entry["sha256"] for entry in records}
    inventory, proof = src.long_dataset._inventory(
        src.ROOT, src.ARCHIVE_START, src.ARCHIVE_END
    )
    accepted = events.loc[events.horse_id.isin(horses)]
    measurements = []
    for stamp, known in accepted.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        [raw] = [r for r in inventory[day]["SED"] if r["sha256"] == refs[stamp]]
        source_member = src.long_dataset._member(src.ROOT, raw, day)
        measurements.extend(_from_member(source_member, known))
    return _measurements(accepted, measurements), proof


def _measurements(known, values):
    raw = pd.DataFrame(values, columns=[*KEYS, "sed_body_mass", "sed_carried_weight"])
    c.require(not raw.duplicated(KEYS).any(), "HURDLE_BODY_LOAD_MEASUREMENT_UNIQUENESS")
    full = known.merge(raw, on=KEYS, how="left", validate="one_to_one")
    mass = pd.to_numeric(full.sed_body_mass, errors="coerce")
    weight = pd.to_numeric(full.sed_carried_weight, errors="coerce")
    return (
        full.assign(
            sed_body_mass=mass.where(mass.between(*BODY_LIMITS)),
            sed_carried_weight=weight.where(weight.between(*LOAD_LIMITS)),
        )
        .loc[lambda x: x.sed_body_mass.notna()]
        .reset_index(drop=True)
    )


def _project(rows, history):
    ledger = native.gap.form.Ledger(history, "horse_id")
    day = rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
    indices, elapsed, observed = ledger.previous(rows.horse_id, day, 12)
    active = observed & (elapsed <= WINDOW)
    c.require(not np.any(active & (elapsed < src.LAG_DAYS)), "HURDLE_BODY_LOAD_CUTOFF")
    raw = ledger.rows
    mass = raw.sed_body_mass.to_numpy(float)[indices]
    historic_load = raw.sed_carried_weight.to_numpy(float, na_value=np.nan)[indices]
    coefficient = np.exp2(-elapsed / HALF_LIFE) * active
    support = coefficient.sum(axis=1)
    denominator = support.clip(1e-12)
    mean = (coefficient * mass).sum(axis=1) / denominator
    variance = (coefficient * (mass - mean[:, None]) ** 2).sum(axis=1) / denominator
    scheduled = rows.carried_weight.to_numpy(float, na_value=np.nan)
    scheduled_ok = (
        np.isfinite(scheduled)
        & (scheduled >= LOAD_LIMITS[0])
        & (scheduled <= LOAD_LIMITS[1])
    )
    measured = (active.sum(axis=1) >= 2) & scheduled_ok
    current = np.where(measured, 100 * scheduled / mean.clip(1e-12), np.nan)
    centre = (
        pd.Series(current, index=rows.index).groupby(rows.race_id).transform("mean")
    )
    drift = np.where(measured, mass[:, 0] - mean, np.nan)
    spread = np.where(measured, np.sqrt(variance) / mean.clip(1e-12), np.nan)
    rate = 100 * historic_load / mass
    valid = active & raw.track_code.eq(3).to_numpy(bool)[indices] & np.isfinite(rate)
    finish = raw.finish_order.to_numpy(float, na_value=np.nan)[indices]
    field_size = raw.field_size.to_numpy(float, na_value=np.nan)[indices]
    performance = np.where(
        np.isfinite(finish), 1 - (finish - 1) / (field_size - 1).clip(1), 0
    )
    gap = np.abs(rate - current[:, None])
    similarity = np.where(valid & np.isfinite(gap), np.exp(-gap / SIMILARITY), 0.0)
    load_weight = similarity * coefficient
    nearby = np.where(
        load_weight.sum(axis=1) > 0,
        (load_weight * (performance - 0.5)).sum(axis=1)
        / (1.5 + load_weight.sum(axis=1)),
        np.nan,
    )
    return rows.assign(
        **dict(
            zip(
                FEATURES,
                (current, current - centre, drift, spread, nearby, np.log1p(support)),
                strict=True,
            )
        )
    )


def _extend(history, facts, day, cutoff, target, receipt):
    known, refs = src.production_history(
        src.ROOT,
        day,
        cutoff,
        facts,
        archive_ready_at=datetime.fromisoformat(receipt["archive_ready_at"]),
    )
    members = src._recent_members(src.ROOT, day - timedelta(days=src.LAG_DAYS), cutoff)
    c.require(
        refs == [src.morning.reference(member) for member in members],
        "HURDLE_BODY_LOAD_FORMAL_NATIVE_RECEIPTS",
    )
    storage = known.loc[known.horse_id.isin(target.horse_id)]
    records = [
        record
        for member in members
        for record in _from_member(
            member, storage.loc[storage.race_date.eq(member.day.isoformat())]
        )
    ]
    extra = _measurements(storage, records)
    result = pd.concat([history, extra], ignore_index=True)
    c.require(
        not result.duplicated(KEYS).any(), "HURDLE_BODY_LOAD_NATIVE_HISTORY_DUPLICATED"
    )
    return result, refs


def _mutation_checks(ready, events):
    target = ready.loc[ready.race_date.eq(ready.race_date.min())].copy()
    synthetic = events.loc[events.horse_id.isin(target.horse_id)].drop_duplicates(
        "horse_id"
    )
    day = date.fromisoformat(target.race_date.iloc[0])
    synthetic = synthetic.assign(
        race_date=(day - timedelta(days=src.LAG_DAYS - 1)).isoformat(),
        race_id="synthetic_future_readiness_check",
        sed_body_mass=BODY_LIMITS[-1],
        sed_carried_weight=LOAD_LIMITS[-1],
    )
    shuffled = pd.concat([events, synthetic], ignore_index=True).sample(
        frac=1, random_state=17
    )
    changed = _project(target.assign(**MUTATION), shuffled)
    pd.testing.assert_frame_equal(
        target[list(FEATURES)], changed[list(FEATURES)], check_exact=True
    )
    return {"target_runners": len(target), "forbidden_history_injected": len(synthetic)}


def _prepare(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (native, src, prior, study, native.gap.form)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    training, field, reference, origin, morning_ids, recipe, receipt, facts = (
        prior._load(pins)
    )
    raw, inventory = _historic(
        facts,
        receipt,
        set(training.horse_id).union(field.horse_id),
        pins,
    )
    train, projected = (_project(frame, raw) for frame in (training, field))
    captured = field.race_id.isin(morning_ids)
    observed = field.loc[captured].reset_index(drop=True)
    _, cards, _ = prior._saved_input(observed, facts, receipt, pins)
    authenticated = {}
    for stamp, (card, day, cutoff) in cards.items():
        target = observed.loc[observed.race_date.eq(stamp)].reset_index(drop=True)
        extended, references = _extend(raw, facts, day, cutoff, target, receipt)
        matched = _project(target, extended)
        projected.loc[captured & projected.race_date.eq(stamp), list(FEATURES)] = (
            matched[list(FEATURES)].to_numpy()
        )
        # All external odds and target-day body measurements are irrelevant to the projection.
        mutated = _project(target.assign(**MUTATION), extended)
        pd.testing.assert_frame_equal(
            matched[list(FEATURES)], mutated[list(FEATURES)], check_exact=True
        )
        authenticated[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sources": references,
            "matching_target_rows": len(card),
        }
    bundled = dict(
        zip(
            ("archived-training", "archived-evaluation", "history-masses"),
            (train, projected, raw),
            strict=True,
        )
    )
    files = {
        key: c.file_sha(store.write_parquet(f"{key}.parquet", frame))
        for key, frame in bundled.items()
    }
    checked = _mutation_checks(train.loc[train.race_date.ge("2019-01-01")], raw)
    status = {
        key: {column: int(frame[column].notna().sum()) for column in FEATURES}
        for key, frame in {
            "training": train,
            "historical": projected,
            "saved": projected.loc[captured],
        }.items()
    }
    plan = c.seal(
        {
            "hypothesis": "The same declared load is a smaller physical burden for a heavier horse. Strictly prior real SED body masses, recent trend, and a horse's outcome at similar normalized historical burden add information beyond carried kg.",
            "feature_names": list(FEATURES),
            "source_age_minimum_days": src.LAG_DAYS,
            "history_days": WINDOW,
            "history_half_life_days": HALF_LIFE,
            "load_similarity_percentage_points": SIMILARITY,
            "measurement_limits": list(BODY_LIMITS),
            "scheduled_load_limits": list(LOAD_LIMITS),
            "candidate": CANDIDATE,
            "primary_reference": CONTROL,
            "archive_public_analogue": RAW_PROXY,
            "archive_role": "Retrospective revised JRDB under D−7; previous date usage remains. Genuine morning projections established separately.",
            "holdout_role": "No previously untouched final day established for this hypothesis.",
            "no_same_day_odds_or_body_mass": True,
            "native_gate": "All three proper losses must improve vs the adopted half-year control in pooled 366 archive races and the reused authentic saved mornings.",
            "stock_model_sha": recipe["adopted_witness_sha"],
            "fixed_recipe": recipe["original_recipe"],
            "feature_coverage": status,
            "archive_inventory_proof": inventory,
            "files": files,
            "inputs": pins,
            "genuine_morning_receipts": authenticated,
            "chrono_and_shuffle_test": checked,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return train, projected, reference, origin, captured, recipe, cards, plan


def _annual_proxy(archive, target, spec, store):
    forecasts = np.full((len(target), 3), np.nan)
    receipts = {}
    for year in sorted(set(target.race_date.str[:4])):
        anchor = date(int(year), 1, 1)
        fold = study.window._fold(archive, anchor, None)
        learn, tune = (
            archive.loc[
                archive.race_date.between(fold[f"{name}_first"], fold[f"{name}_last"])
            ]
            for name in ("fit", "calibration")
        )
        c.require(
            tune.race_date.max() <= str(anchor - timedelta(days=8))
            and learn.race_date.max() < tune.race_date.min(),
            "HURDLE_BODY_LOAD_ANNUAL_PROXY_CUTOFF",
        )
        numeric = list(src.FEATURES)
        model, fitted = prior.training._model(learn, tune, spec, numeric)
        cohort = target.race_date.str.startswith(year)
        forecasts[cohort] = study._predict(model, target.loc[cohort], fitted)
        receipts[year] = {
            "fold": fold,
            "files": study.prior._persist_fit(store, RAW_PROXY, anchor, model, fitted),
        }
        print(
            RAW_PROXY, anchor, int(target.loc[cohort, "race_id"].nunique()), flush=True
        )
    c.require(np.isfinite(forecasts).all(), "HURDLE_BODY_LOAD_ANNUAL_PROXY_COVERAGE")
    return forecasts, receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only):
    store = ArtifactStore(output.resolve())
    train, rows, reference, origin, captured, recipe, cards, plan = _prepare(store)
    if prepare_only:
        return store.path("registration.json")
    control = prior.replay.old._array(reference, CONTROL)
    public_analogue, old_fits = _annual_proxy(
        train, rows, recipe["original_recipe"], store
    )
    candidate, fits = prior._fit_forecast(
        study._fit_parts(train),
        rows,
        [*recipe["numeric"], *FEATURES],
        recipe["original_recipe"],
        store,
        CANDIDATE,
    )
    years = rows.race_date.str[:4]
    panels = {
        "all_366_reused": rows.race_date.notna(),
        **{year: years.eq(year) for year in ("2023", "2024", "2025", "2026")},
        "saved_6_reused": captured,
    }
    reports = {
        key: {
            "candidate_vs_halfyear_control": study._score(
                rows.loc[mask], candidate[mask], control[mask]
            ),
            "candidate_vs_chronological_v1_analogue": study._score(
                rows.loc[mask], candidate[mask], public_analogue[mask]
            ),
        }
        for key, mask in panels.items()
        if mask.any()
    }
    predictions = {CONTROL: control, RAW_PROXY: public_analogue, CANDIDATE: candidate}
    raw_path = store.write_parquet(
        "raw-predictions.parquet", study._frame(rows, predictions)
    )
    native_report = None
    if all(
        reports[key]["candidate_vs_halfyear_control"]["all_three_improved"]
        for key in ("all_366_reused", "saved_6_reused")
    ):
        morning = rows.loc[captured].reset_index(drop=True)
        corrected, released = prior._correct(
            {CONTROL: control[captured], prior.CANDIDATE: candidate[captured]},
            morning,
            cards,
            origin,
            {},
        )
        shadow = corrected[f"{prior.CANDIDATE}_v7"]
        native_report = {
            "release_sha": released,
            "forecast_tape_sha": c.file_sha(
                store.write_parquet(
                    "saved-native-predictions.parquet",
                    study._frame(
                        morning,
                        {
                            **{key: p[captured] for key, p in predictions.items()},
                            "production_v7": corrected["production_v7"],
                            f"{CONTROL}_v7": corrected[f"{CONTROL}_v7"],
                            f"{CANDIDATE}_v7": shadow,
                        },
                    ),
                )
            ),
            "candidate_vs_adopted_v7": study._score(
                morning, shadow, corrected[f"{CONTROL}_v7"]
            ),
            "candidate_vs_public_v7": study._score(
                morning, shadow, corrected["production_v7"]
            ),
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "candidate_actual_halfyear_refits": len(fits),
                "annual_v1_analogue_refits": len(old_fits),
                "fit_files": {CANDIDATE: fits, RAW_PROXY: old_fits},
                "historical_raw": reports,
                "saved_exact_v7": native_report,
                "native_gate_passed": native_report is not None,
                "prospective_races": 0,
                "same_day_odds_and_todays_physical_measurement_invariance": True,
                "raw_prediction_sha": c.file_sha(raw_path),
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    config = parser.parse_args()
    print(run(config.output, prepare_only=config.prepare_only), flush=True)
