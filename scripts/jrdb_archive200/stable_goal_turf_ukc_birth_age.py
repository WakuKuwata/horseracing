"""Use dated UKC birth dates for an otherwise matched turf v4 refit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.layout.ukc import LAYOUT
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_rival_factorial as basis

c, flat, long = basis.c, basis.flat, basis.long
KEYS, HEADS, LABELS = basis.KEYS, basis.HEADS, basis.LABELS
OUT = long.OUT.with_name("stable-goal-turf-ukc-birth-age-20261205-v1")
HISTORY = long.projection.old.recent.backfill
LD, MORNING, REPLAY = HISTORY.long_dataset, HISTORY.morning, basis.replay.replay
AGE = ("ukc_actual_age_days", "ukc_same_age_peer_advantage_days")
BASE, CANDIDATE, FROZEN = ARMS = ("adopted_v4", "ukc_birth_age", "frozen_joint")
FIELDS = {
    f.name: f
    for f in LAYOUT.fields
    if f.name in ("blood_reg_no", "birth_date", "data_date")
}


def _births(member, ids):
    """Decode three dates/ID fields only and withhold ambiguous or future records."""
    records, rejected, _ = split_records(member.raw, LAYOUT.record_length - 2)
    c.require(not rejected, "GOAL_UKC_AGE_MEMBER_FRAMING")
    day = member.day
    births, stats = defaultdict(set), Counter()
    for line, _, raw in records:
        try:
            number = decode_field(raw, FIELDS["blood_reg_no"], line)
            horse = horse_id_from_blood_no(number, race_year=day.year)
        except JrdbDecodeError:
            stats["other_invalid_reg_numbers"] += 1
            continue
        if horse not in ids:
            continue
        stats["matched_raw_rows"] += 1
        try:
            age, record = (
                decode_field(raw, FIELDS[name], line)
                for name in ("birth_date", "data_date")
            )
            if age is None or age >= day or record is not None and record > day:
                stats["withheld_missing_future_date"] += 1
                continue
            confirmed = horse_id_from_blood_no(
                number, race_year=day.year, birth_date=age
            )
            c.require(confirmed == horse, "GOAL_UKC_AGE_CANONICAL_ID")
        except JrdbDecodeError:
            stats["withheld_invalid_birth_identity"] += 1
            continue
        births[horse].add(age)
        if record is None:
            stats["matched_rows_without_internal_date"] += 1
    stats["withheld_conflicting_same_member"] = sum(
        len(day_values) > 1 for day_values in births.values()
    )
    return {
        horse: next(iter(day_values))
        for horse, day_values in births.items()
        if len(day_values) == 1
    }, stats


def _features(rows, birth_dates):
    today = pd.to_datetime(rows.race_date)
    birth = pd.to_datetime(birth_dates.reindex(rows.index))
    age = (today - birth).dt.days
    c.require(
        age.dropna().between(1, 30 * 366).all()
        and (today.dt.year - birth.dt.year).dropna().eq(rows.age[birth.notna()]).all(),
        "GOAL_UKC_AGE_RACING_YEAR_PARITY",
    )
    peers = age.groupby([rows.race_id, rows.age], sort=False)
    peer_count = peers.transform("count") - 1
    without_focal = (peers.transform("sum") - age) / peer_count.where(peer_count > 0)
    return rows.assign(
        **{AGE[0]: age.astype(float), AGE[1]: (age - without_focal).astype(float)}
    )


def _attach_archival(rows, pins):
    dates = [date.fromisoformat(stamp) for stamp in sorted(rows.race_date.unique())]
    inventory, proof = LD._inventory(c.ROOT, dates[0], dates[-1])
    index = c.ROOT / proof["path"]
    pins[str(index)] = proof["sha256"]
    pins[str(index.with_name("qualification.final.json"))] = proof[
        "qualification_sha256"
    ]
    cats = LD._single
    receipts, mapped, total = {}, [], Counter()
    for stamp, part in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        ref = cats(inventory.get(day, {}), "UKC")
        if ref is None:
            total["missing_archived_ukc_dates"] += 1
            receipts[stamp] = None
            mapped.append(pd.Series(pd.NaT, index=part.index))
            continue
        member = LD._member(c.ROOT, ref, day)
        pins[str(ref["path"])] = ref["sha256"]
        births, counts = _births(member, set(part.horse_id))
        total.update(counts)
        mapped.append(part.horse_id.map(births))
        receipts[stamp] = MORNING.reference(member)
    return _features(rows, pd.concat(mapped)), receipts, total


def _attach_morning(rows, pins):
    manifest = REPLAY.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    days = sorted(rows.race_date.unique())
    originals = REPLAY.REPLAY._morning_raw(manifest, days)
    receipts, mapped, total = {}, [], Counter()
    for stamp, part in rows.groupby("race_date", sort=True):
        member = originals[stamp]["UKC"]
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        c.require(
            member.variant == "morning"
            and member.day == date.fromisoformat(stamp)
            and MORNING.available(member) <= cutoff,
            "GOAL_UKC_AGE_ACTUAL_AVAILABILITY",
        )
        births, counts = _births(member, set(part.horse_id))
        total.update(counts)
        mapped.append(part.horse_id.map(births))
        receipts[stamp] = {
            "as_of": cutoff.isoformat(),
            "UKC": MORNING.reference(member),
        }
    return _features(rows, pd.concat(mapped)), receipts, total


def _audit(rows):
    with_ages = rows[list(AGE)].notna()
    return {
        "races": rows.race_id.nunique(),
        "runners": len(rows),
        "eligible_ages": {key: int(count) for key, count in with_ages.sum().items()},
        "young_cohort": {
            str(age): {
                "runners": int(rows.age.eq(age).sum()),
                **{
                    key: int(count)
                    for key, count in with_ages.loc[rows.age.eq(age)].sum().items()
                },
            }
            for age in (2, 3)
        },
        "date_range": [rows.race_date.min(), rows.race_date.max()],
    }


def _feature_check():
    rows = pd.DataFrame(
        {
            "race_id": ["r1"] * 4 + ["r2"] * 2,
            "race_date": ["2026-11-23"] * 6,
            "age": [2, 2, 2, 3, 2, 2],
        }
    )
    dates = pd.Series(
        pd.to_datetime(
            ["2024-03-01", "2024-04-01", None, "2023-03-01", "2024-04-01", None]
        )
    )
    projected = _features(rows, dates)
    np.testing.assert_allclose(
        projected[AGE[1]], [31, -31, np.nan, np.nan, np.nan, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        projected[AGE[0]], [997, 966, np.nan, 1363, 966, np.nan], equal_nan=True
    )
    permutation = [5, 2, 1, 4, 0, 3]
    pd.testing.assert_frame_equal(
        projected.iloc[permutation],
        _features(rows.iloc[permutation], dates.iloc[permutation]),
    )


def _source(pins):
    read, table = flat.production._doc, flat.production._table
    plan = read(long.OUT / "registration.json", "registration_sha", pins)
    available = read(long.OUT / "inputs.json", "input_sha", pins)
    proof = read(long.OUT / "control-parity.json", "parity_sha", pins)
    reference = read(basis.OUT / "report.json", "report_sha", pins)
    c.require(
        available["registration_sha"] == plan["registration_sha"]
        and available["full_rival_feature_parity"]["matched_bitwise"]
        and plan["control_training_start"] == "2016-01-01"
        and all(
            item["model_identical"]
            and item["same_categories"]
            and item["temperature_max_absolute_difference"] <= 1e-12
            for item in proof["model_checks"].values()
        )
        and reference["dirt_forecasts_unchanged_bitwise"],
        "GOAL_UKC_AGE_PRODUCTION_V4_LINEAGE",
    )
    versions = c.read(
        flat._checked_file(
            long.OUT / "registered-vintages.json",
            available["files"]["registered-vintages.json"],
            pins,
        )
    )
    for per_anchor in versions["models"].values():
        for file_list in per_anchor.values():
            for target in file_list.values():
                flat._checked_file(
                    Path(target), plan["fixed_source_files"][target], pins
                )
    model_train, archive_cards = (
        table(long.OUT / name, available["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    )
    history, saved = (
        table(basis.OUT / name, reference["files"][name], pins)
        for name in ("strict-archive-raw.parquet", "saved-raw-alternatives.parquet")
    )
    model_train = flat._order(model_train.loc[model_train.race_date.ge("2016-01-01")])
    archive_cards = flat._order(
        archive_cards.loc[archive_cards.race_id.isin(history.race_id)]
    )
    saved_turf = saved.loc[saved.track_code.eq(1)].reset_index(drop=True)
    c.require(
        len(model_train) == 476392
        and set(model_train.track_code.unique()) == {1, 2}
        and history.race_id.nunique() == 4921
        and saved_turf.race_id.nunique() == 57,
        "GOAL_UKC_AGE_SIGNED_CENSUS",
    )
    pd.testing.assert_frame_equal(archive_cards[KEYS], history[KEYS], check_dtype=False)
    return (
        plan,
        versions,
        reference,
        model_train,
        archive_cards,
        history,
        saved,
        saved_turf,
    )


def _predict(rows, target, fixed, candidate, third, fourth):
    pd.testing.assert_frame_equal(rows[KEYS], target[KEYS], check_dtype=False)
    expected = basis._forecast(target, basis.CURRENT)
    baseline = long._graph(rows, fixed, third, fourth)["v4"]
    new = long._graph(rows, candidate, third, fourth)
    changed = long._graph(rows.assign(**long.PRICE_MUTATION), candidate, third, fourth)
    np.testing.assert_allclose(expected, baseline, atol=2e-12, rtol=0)
    for level in ("v2", "v3", "v4"):
        np.testing.assert_array_equal(new[level], changed[level])
    results = {
        BASE: expected,
        CANDIDATE: new["v4"],
        FROZEN: basis._forecast(target, basis.BOTH),
    }
    return target[[*KEYS, *LABELS]].assign(
        **{
            f"{name}_{head}": values[:, idx]
            for name, values in results.items()
            for idx, head in enumerate(HEADS)
        }
    )


def _scores(rows):
    scorer = long.study.Scores(rows)
    cases = {name: scorer.events(basis._forecast(rows, name)) for name in ARMS}
    return {
        prior: scorer.compare(cases[prior], cases[CANDIDATE], intervals=True)
        for prior in (BASE, FROZEN)
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            long.__file__,
            long.v4.train.__file__,
            basis.__file__,
            basis.replay.__file__,
            basis.rival.__file__,
            LD.__file__,
            MORNING.__file__,
        )
    }
    _feature_check()
    plan, versions, witness, train, archive, archive_truth, saved, saved_turf = _source(
        pins
    )
    recipes = {
        name: {**prior, "numeric": [*prior["numeric"], *AGE]}
        for name, prior in plan["architecture"].items()
    }
    c.require(
        all(
            not set(AGE).intersection(x["numeric"] + x["categorical"])
            for x in plan["architecture"].values()
        ),
        "GOAL_UKC_AGE_FEATURE_OVERLAP",
    )
    registry = (
        long.OUT.parents[1]
        / "source-exclusive180/stable-turf-long-v4-category-2016-shadow-20261205-v1/registry.json"
    )
    frozen_registry = read(registry, "registry_sha", pins)
    register = c.seal(
        {
            "hypothesis": "Within-official-age maturity varies with the actual dated JRDB UKC birth date, information the integer-age v4 trunk lacks.",
            "changes": {
                AGE[0]: "Race date minus the UKC birth date in days.",
                AGE[
                    1
                ]: "Focal actual age minus the mean of other dated known starters with the same official age in the race. Empty peer set remains missing.",
            },
            "recipes": recipes,
            "validation_control": plan["registration_sha"],
            "fixed_strict_races": sorted(archive_truth.race_id.unique()),
            "fixed_original_races": sorted(saved_turf.race_id.unique()),
            "folds": plan["folds"],
            "frozen_shadow_registry_sha": frozen_registry["registry_sha"],
            "source_pins_before_fit": dict(pins),
            "same_day_jra_odds_in_features": False,
            "fit_scope": "Both flat surfaces and existing chronological/calibration settings; use alternative on turf only.",
            "retrospective_vs_original": "Historical same-race-date signed UKC editions under archived reconstruction vs verified pre-cutoff original UKC sources; no across-date carry.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    ledger = basis.rival.fitting.projection.LEDGER
    official_doc = read(ledger / "report.json", "report_sha", pins)
    truth = table(
        ledger / "runners.parquet", official_doc["files"]["runners.parquet"], pins
    )
    original, _, old_sources = basis.rival._original(truth, pins)
    pd.testing.assert_frame_equal(original[KEYS], saved_turf[KEYS], check_dtype=False)
    projected, sources, counts, audit = {}, {}, {}, {}
    for role, rows in (
        ("training", train),
        ("archive", archive),
        ("original", original),
    ):
        attach = _attach_morning if role == "original" else _attach_archival
        projected[role], sources[role], counts[role] = attach(rows, pins)
        audit[role] = _audit(projected[role])
        c.require(
            audit[role]["eligible_ages"][AGE[0]] >= 0.95 * len(rows)
            and all(
                audit[role]["young_cohort"][str(age)][AGE[0]] > 0 for age in (2, 3)
            ),
            f"GOAL_UKC_AGE_WHOLE_VIEW_COVERAGE {role}",
        )
    for stamp, received in sources["original"].items():
        c.require(
            received["UKC"] == old_sources[stamp]["original_cards"]["UKC"]
            and received["as_of"] == old_sources[stamp]["as_of"],
            "GOAL_UKC_AGE_ORIGINAL_FORECAST_SOURCE_MATCH",
        )
    projection = c.seal(
        {
            "registration_sha": register["registration_sha"],
            "source_member_references": sources,
            "availability_counts": counts,
            "coverage_by_view": audit,
            "source_pins": dict(pins),
            "missingness_self_exclusion_and_order_verified": True,
        },
        "projection_sha",
    )
    store.write_json("source-projection.json", projection)
    print("verified exact UKC coverage", audit, flush=True)

    train, archive, original = (
        projected[k] for k in ("training", "archive", "original")
    )
    config = long.v4.train.policy()
    predictions, latest, fits = [], None, {}
    for clock in (plan["folds"][-1], *plan["folds"][:-1]):
        stamp = clock["anchor"]
        incumbent = long._current(versions["models"], stamp, plan["fixed_source_files"])
        learn, tune = long.v4.train._split(
            train, "flat", clock, config, train.race_date.max()
        )
        candidate, model_files = {}, {}
        for stream, contract in recipes.items():
            old_model, old_spec = incumbent[stream]
            cat_maps, observed = long.v4.train.category_maps(
                learn, old_spec["categorical"]
            )
            c.require(
                cat_maps == old_spec["cat_maps"]
                and observed == old_spec["observed_categories"],
                f"GOAL_UKC_AGE_EXACT_VINTAGE_TRAINING_MAPS {stamp}",
            )
            model, spec = long.v4.train._fit_flat(
                learn, tune, contract, date.fromisoformat(stamp)
            )
            c.require(
                model.num_trees() == old_model.num_trees()
                and spec["numeric"] == [*old_spec["numeric"], *AGE]
                and spec["categorical"] == old_spec["categorical"],
                f"GOAL_UKC_AGE_TREE_LAYOUT {stamp} {stream}",
            )
            candidate[stream] = model, spec
            paths = (
                store.write_bytes(
                    f"fits/{stamp}/{stream}/model.txt", model.model_to_string().encode()
                ),
                store.write_json(f"fits/{stamp}/{stream}/model-inputs.json", spec),
            )
            model_files.update(
                {str(p.relative_to(store.root)): c.file_sha(p) for p in paths}
            )
        v3, v4 = versions["v3"][stamp], versions["v4"][stamp]

        def subset(frame):
            return flat._order(
                frame.loc[
                    frame.race_date.ge(stamp) & frame.race_date.lt(clock["next_anchor"])
                ]
            )

        predictions.append(
            _predict(
                subset(archive), subset(archive_truth), incumbent, candidate, v3, v4
            )
        )
        if clock == plan["folds"][-1]:
            latest = _predict(original, saved_turf, incumbent, candidate, v3, v4)
        fits[stamp] = c.seal(
            {
                "registration_sha": register["registration_sha"],
                "rows": {"fit": len(learn), "calibration": len(tune)},
                "rules": clock,
                "model_paths": model_files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", fits[stamp])
        print(stamp, "two actual UKC v4 tree fits", flush=True)

    raw = flat._order(pd.concat(predictions, ignore_index=True))
    pd.testing.assert_frame_equal(raw[KEYS], archive_truth[KEYS], check_dtype=False)
    tapes = (
        store.write_parquet("archive-predictions.parquet", raw),
        store.write_parquet("saved-raw.parquet", latest),
    )
    raw_report = c.seal(
        {
            "registration_sha": register["registration_sha"],
            "projection_sha": projection["projection_sha"],
            "scores": {"archive": _scores(raw), "saved_raw": _scores(latest)},
            "model_fits": {
                stamp: receipt["fit_sha"] for stamp, receipt in fits.items()
            },
            "count_actual_v2_fits": len(fits) * len(recipes),
            "unchanged_same_day_quote_probe_bitwise": True,
            "files": {tape.name: c.file_sha(tape) for tape in tapes},
            "unused_final_dates": [],
        },
        "report_sha",
    )
    store.write_json("raw-report.json", raw_report)
    dirt = saved.loc[saved.track_code.eq(2)]
    known_dirt = basis._forecast(dirt, basis.CURRENT)
    dirt = dirt[[*KEYS, *LABELS, "track_code"]].assign(
        **{
            f"{name}_{head}": known_dirt[:, idx]
            for name in ARMS
            for idx, head in enumerate(HEADS)
        }
    )
    native, verdict = basis.replay.run(
        flat._order(pd.concat([latest.assign(track_code=1), dirt], ignore_index=True)),
        ARMS,
        (BASE, FROZEN),
        pins,
    )
    exact = table(
        basis.OUT / "native-predictions.parquet",
        witness["files"]["native-predictions.parquet"],
        pins,
    )
    pd.testing.assert_frame_equal(native[KEYS], exact[KEYS], check_dtype=False)
    dirt = native.loc[native.track_code.eq(2)]
    for stage in ("raw_", "corrected_"):
        for label, expected in ((BASE, basis.CURRENT), (FROZEN, basis.BOTH)):
            np.testing.assert_allclose(
                basis._forecast(native, label, stage),
                basis._forecast(exact, expected, stage),
                atol=2e-12,
                rtol=0,
            )
        public = basis._forecast(dirt, REPLAY.PUBLIC, stage)
        for label in ARMS:
            np.testing.assert_array_equal(public, basis._forecast(dirt, label, stage))
    c.require(
        read(registry, "registry_sha", pins) == frozen_registry,
        "GOAL_UKC_AGE_REGISTRY_CHANGED",
    )
    path = store.write_parquet("native-predictions.parquet", native)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "raw_report_sha": raw_report["report_sha"],
                "native": verdict,
                "native_output_sha": c.file_sha(path),
                "dirt_and_actual_market_probe_bitwise": True,
                "existing_approved_and_frozen_graphs_exact": True,
                "prospective_registry_unchanged": True,
                "independent_dates": [],
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
