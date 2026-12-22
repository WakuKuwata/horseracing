"""Evaluate historical dirt trip correction points as additive core predictors."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_trip_reliability as prior


v24, past = prior.v24, prior.past
c, flat, latest, peer, fitting = prior.c, prior.flat, prior.latest, prior.peer, prior.fitting
publisher = past.publisher
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
CONTROL, SEGMENTS, WITH_START = ARMS = (
    prior.CONTROL, "trip_sections", "trip_sections_and_start"
)
FRONT, MIDDLE, BACK, START = FEATURES = (
    "form_dirt_front_trouble_max3",
    "form_dirt_middle_trouble_max3",
    "form_dirt_back_trouble_max3",
    "form_dirt_slow_start_max3",
)
ARM_FEATURES = {SEGMENTS: FEATURES[:3], WITH_START: FEATURES}
# JRDB SED fourth edition documents 出遅 at the 1-based byte 195.
SED_SLICES = (*past.SEGMENTS, slice(194, 197))
WINDOW = 450
OUT = prior.OUT.with_name("stable-goal-annual-dirt-v24-trip-inputs-20261205-v1")


def _register(store):
    with TemporaryDirectory(prefix="jrdb-trip-inputs-") as scratch:
        previous, context = prior._register(ArtifactStore(Path(scratch)))
    _, data, *_ = context
    contract, pins = data[4], data[-1]
    c.require(
        set(FEATURES).isdisjoint(contract["numeric"] + contract["categorical"]),
        "DIRT_TRIP_INPUT_EXISTING_FEATURE",
    )
    plan = c.seal({
        "code_sha": c.file_sha(__file__),
        "live_control_release": previous["unchanged_v24_release"],
        "reference_registration_sha": previous["registration_sha"],
        "exact_reference_annual_fit": previous["exact_v24_paired_reference"],
        "fixed_scope": previous["fixed_period_inclusive_exclusive"],
        "official_roster_sha": previous["official_roster_sha"],
        "temporally_ordered_fit_windows": previous["three_true_semiannual_fit_windows"],
        "unchanged_stock_correction": previous["fixed_correction_coefficients"],
        "unchanged_experts": [previous["unchanged_direction_expert"], previous["unchanged_exposure_expert"]],
        "source": "Signed historical JRDB formal SED and exact signed form keys. See https://jrdb.com/program/Sed/sed_doc.txt for the four correction-point fields.",
        "transform": "For each column, maximum strictly positive recorded value within the last three dirt runs as of D-7 and within 450 days of that cutoff. Missing when no positive was recorded. No fill, no numeric ranking of categorical codes, no reassignment of cause. Turf training rows have missing new inputs. The incumbent form columns and specialists are untouched.",
        "arm_features": ARM_FEATURES,
        "fixed_diagnostics": [
            "Whole fields with at least one supported runner for the three section columns",
            "Whole fields with at least one supported runner for the slow-start column",
            "Each dated model vintage",
        ],
        "decision": "Three lower point losses on the same whole official year both before and after production correction, with paired day intervals and affected fields reported. Retrospective screening only; no live change.",
        "prior_use": "The official year has screened other v24 hypotheses. These two additive candidates and target cardinality were fixed before their scores were read.",
        "historical_as_of": "D-7 on formal historical files. The archive does not identify every original publication revision. Saved morning races are not part of this study.",
        "same_day_jra_market_prices_used": False,
        "source_pins": dict(pins),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, context


def _sed_rows(member):
    records, bad, _ = publisher.split_records(member.raw, publisher.LAYOUT.data_length)
    c.require(records and not bad, "DIRT_TRIP_INPUT_SED_FRAMING")
    day = member.day
    stamp = day.strftime("%Y%m%d").encode()
    race_ids = {}
    for _, _, raw in records:
        if raw[66:67] != b"2":
            continue
        amounts = [raw[field].strip() for field in SED_SLICES]
        values = [int(value) if value.isdigit() and int(value) > 0 else np.nan for value in amounts]
        if not any(np.isfinite(values)):
            continue
        key = raw[:8]
        if key not in race_ids:
            race_ids[key] = publisher.race_id_from_key(key.decode("ascii"), file_year=day.year)
        rid = race_ids[key]
        if rid is None:
            continue
        horse = publisher.horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=day.year)
        c.require(raw[18:26] == stamp and horse is not None, "DIRT_TRIP_INPUT_SED_KEY")
        yield day.isoformat(), rid, horse, int(raw[8:10]), *values


def _history(asof, pins):
    folder = flat.refinement.RELEASE
    release = flat.production._doc(folder / "manifest.json", "release_sha", pins)
    path = flat._checked_file(folder / "form.parquet", release["files"]["form.parquet"], pins)
    cap = (date.fromisoformat(asof) - timedelta(days=past.LAG)).isoformat()
    form = pd.read_parquet(path, columns=[*KEYS, "track_code"],
                           filters=[("race_date", "<=", cap)])
    archive, proof = publisher.long_dataset._inventory(
        c.ROOT, date.fromisoformat(form.race_date.min()), date.fromisoformat(form.race_date.max())
    )
    c.require(proof == release["archive"], "DIRT_TRIP_INPUT_SIGNED_ARCHIVE")
    index = c.ROOT / proof["path"]
    flat._checked_file(index, proof["sha256"], pins)
    flat._checked_file(index.with_name("qualification.final.json"), proof["qualification_sha256"], pins)
    form = form.loc[form.track_code.eq(2), KEYS]
    c.require(not form.duplicated(["race_date", "horse_id"]).any(), "DIRT_TRIP_INPUT_FORM_HORSE_DAY")
    facts, refs = [], {}
    for stamp in sorted(form.race_date.unique()):
        day = date.fromisoformat(stamp)
        (entry,) = archive[day]["SED"]
        member = publisher.long_dataset._member(c.ROOT, entry, day)
        c.require(publisher.morning.has_formal_details(member), "DIRT_TRIP_INPUT_NONFORMAL_SED")
        refs[stamp] = publisher.morning.reference(member)["member_sha256"]
        facts.extend(_sed_rows(member))
    sparse = pd.DataFrame(facts, columns=[*KEYS, *FEATURES])
    joined = form.merge(sparse, on=KEYS, how="left", validate="one_to_one")
    stats = {
        name: {
            "positive_source_rows": int(sparse[name].count()),
            "positive_matched_form_rows": int(joined[name].count()),
            "observed_positive_points": {str(int(k)): int(n) for k, n in joined[name].value_counts().sort_index().items()},
        }
        for name in FEATURES
    }
    c.require(all(item["positive_matched_form_rows"] for item in stats.values()), "DIRT_TRIP_INPUT_EMPTY_SOURCE")
    return joined, {
        "signed_form_release": release["release_sha"], "archive": proof, "member_sha_by_day": refs,
        "last_eligible_date": cap, "dirt_form_rows": len(form), "by_feature": stats,
    }


def _ledger(history):
    ordered = flat._order(history)
    ordered["past_day"] = pd.to_datetime(ordered.race_date).astype("datetime64[us]")
    ordered["effective_on"] = ordered.past_day + pd.Timedelta(days=past.LAG)
    names = ["past_day", *FEATURES]
    groups = ordered.groupby("horse_id", sort=False)[names]
    return pd.concat(
        [ordered[["horse_id", "effective_on", *names]],
         *(groups.shift(lag).add_suffix(f"_{lag}") for lag in (1, 2))],
        axis=1,
    )


def _project(rows, book):
    today = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    read = past.ability._asof(rows, book, ["horse_id"], today)
    fields = rows[KEYS].copy()
    suffixes = ("", "_1", "_2")
    masks = []
    for suffix in suffixes:
        days = (today - read["past_day" + suffix]).dt.days
        c.require(days.dropna().ge(past.LAG).all(), "DIRT_TRIP_INPUT_D_MINUS_SEVEN")
        masks.append(days.le(past.LAG + WINDOW))
    for name in FEATURES:
        evidence = pd.concat(
            [read[name + suffix].where(mask) for suffix, mask in zip(suffixes, masks, strict=True)], axis=1
        )
        fields[name] = evidence.max(axis=1)
    return fields


def _inputs(store, plan, context):
    before, eligible, schedule, foundation, _, _, pins = context
    base, through, learning, target, inherited = latest._inputs(
        before, eligible, schedule, foundation, pins
    )
    history, receipt = _history(target.race_date.max(), pins)
    book = _ledger(history)
    requested = (
        pd.concat([learning.loc[learning.track_code.eq(2), KEYS], target[KEYS]])
        .drop_duplicates()
    )
    added = _project(requested, book)
    learn = flat._order(learning.merge(added, on=KEYS, how="left", validate="one_to_one"))
    held = flat._join(target, added, FEATURES)
    first_day = target.race_date.min()
    probe = target.loc[target.race_date.eq(first_day)]
    projected = _project(probe, book)
    only_available = book.loc[book.effective_on.le(pd.Timestamp(first_day))]
    pd.testing.assert_frame_equal(projected, _project(probe, only_available), check_exact=True)
    pd.testing.assert_frame_equal(
        projected, _project(probe.assign(**peer.parent.ODDS_PROBES), book), check_exact=True
    )
    c.require(learn.loc[learn.track_code.ne(2), list(FEATURES)].isna().all().all(),
              "DIRT_TRIP_INPUT_TURF_UNCHANGED")
    section_mask = held[list(ARM_FEATURES[SEGMENTS])].notna().any(axis=1)
    start_mask = held[START].notna()
    cohorts = {"section_records": section_mask, "start_records": start_mask}
    coverage = {
        "combined_feature_rows": len(added),
        "training_positive_runners": {name: int(learn[name].count()) for name in FEATURES},
        "held_positive_runners": {name: int(held[name].count()) for name in FEATURES},
        "held_cohorts": {name: {"races": int(held.loc[mask, "race_id"].nunique()), "runners_with_record": int(mask.sum())}
                         for name, mask in cohorts.items()},
    }
    c.require(all(mask.any() for mask in cohorts.values()), "DIRT_TRIP_INPUT_EMPTY_COHORT")
    projection = c.seal({
        "registration_sha": plan["registration_sha"],
        "history": receipt,
        "coverage": coverage,
        "fixed_cohort_race_ids": {name: sorted(held.loc[mask, "race_id"].unique()) for name, mask in cohorts.items()},
        "fixed_expert_gate_provenance": inherited["target_gate"],
        "target_date_filter_and_odds_probes_exact": True,
        "before_result_scoring": True,
        "source_pins": dict(pins),
    }, "projection_sha")
    store.write_json("source-projection.json", projection)
    return base, through, learn, held, projection


def _score(rows, models, specialists):
    vectors = {arm: v24.retained._proba(rows, model).copy() for arm, model in models.items()}
    masks = [latest.frozen._gate(rows), v24.gate.applies(rows)]
    c.require(not (masks[0] & masks[1]).any(), "DIRT_TRIP_INPUT_EXPERT_PRECEDENCE")
    for mask, expert in zip(masks, specialists, strict=True):
        if mask.any():
            fixed = v24.retained._proba(flat._order(rows.loc[mask]), expert)
            scope = mask.to_numpy(bool)
            for matrix in vectors.values():
                matrix[scope] = (1 - v24.gate.MIX) * matrix[scope] + v24.gate.MIX * fixed
    return rows[[*KEYS, *LABELS]].assign(**{
        f"{arm}_{head}": values[:, col]
        for arm, values in vectors.items()
        for col, head in enumerate(HEADS)
    })


def _fit(store, plan, registered):
    old, context, _, witness, active, turn, exposure = registered
    _, eligible, schedule, _, contract, baseline, pins = context
    base, through, learn, held, projection = _inputs(store, plan, context)
    joined_columns = [
        *peer.FEATURES, *v24.retained.v20.NEW, *v24.retained.paired.july.AGE, *FEATURES
    ]
    reference_columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    reference = witness["raw"].rename(columns={
        f"{v24.exposure.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS
    })
    frames, receipts = [], {}
    for period in old["chronological_windows"]:
        anchor = period["anchor"]
        earlier, paths = baseline[anchor]
        training, calibration = (
            flat._join(part, learn, joined_columns)
            for part in v24.retained.train._split(base, "flat", period, schedule, through)
        )
        c.require(
            len(training) == earlier["train_rows"]
            and len(calibration) == earlier["calibration_rows"]
            and training.race_date.max() == earlier["train_last"]
            and calibration.race_date.max() == earlier["calibration_last"],
            "DIRT_TRIP_INPUT_UNCHANGED_TRAINING_AND_CALIBRATION_ROSTERS",
        )
        control = latest._models(paths)
        specialists = tuple(latest._models(group) for group in (turn[anchor], exposure[anchor]))
        models, saved, gain = {CONTROL: control}, {}, {}
        for arm, new in ARM_FEATURES.items():
            spec = {**contract, "numeric": [*contract["numeric"], *new]}
            models[arm] = peer._fit_components(training, calibration, spec, date.fromisoformat(anchor), pins)
            gain[arm] = {}
            for role, (booster, model_spec) in models[arm].items():
                old_model, old_spec = control[role]
                c.require(
                    booster.current_iteration() == old_model.current_iteration()
                    and model_spec["numeric"] == [*old_spec["numeric"], *new]
                    and all(model_spec[k] == old_spec[k] for k in ("categorical", "cat_maps", "reference_offset")),
                    "DIRT_TRIP_INPUT_ONLY_APPEND_PREDICTORS",
                )
                gains = dict(zip(booster.feature_name(), booster.feature_importance("gain"), strict=True))
                gain[arm][role] = {name: float(gains[name]) for name in new}
            saved.update(v24.retained.parent._weights_files(
                store, anchor, arm, {role: ([model], spec) for role, (model, spec) in models[arm].items()}
            ))
        field = fitting._rows_for_fold(held, period)
        pd.testing.assert_frame_equal(
            field.loc[v24.gate.applies(field), KEYS].reset_index(drop=True),
            fitting._rows_for_fold(active, period)[KEYS], check_dtype=False, check_exact=True,
        )
        scored = _score(field, models, specialists)
        pd.testing.assert_frame_equal(
            scored, _score(field.assign(**peer.parent.ODDS_PROBES), models, specialists), check_exact=True
        )
        pd.testing.assert_frame_equal(
            scored[reference_columns], fitting._rows_for_fold(reference, period)[reference_columns],
            check_dtype=False, check_exact=True,
        )
        receipt = c.seal({
            "registration_sha": plan["registration_sha"], "period": period,
            "reference_fit_sha": earlier["fit_sha"], "train_rows": len(training),
            "calibration_rows": len(calibration), "true_new_fits": sum(len(models[arm]) for arm in ARM_FEATURES),
            "input_split_gains": gain, "saved_models": saved,
            "exact_raw_incumbent_and_odds_independence": True,
        }, "fit_sha")
        store.write_json(f"fits/{anchor}/receipt.json", receipt)
        frames.append(scored)
        receipts[anchor] = receipt["fit_sha"]
        print(f"{anchor}: four true component refits, exact v24 replay", flush=True)
    raw = flat._order(pd.concat(frames, ignore_index=True))
    pd.testing.assert_frame_equal(raw[KEYS], eligible, check_dtype=False, check_exact=True)
    return raw, projection, receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, registered = _register(store)
    if register_only:
        return store.root / "registration.json"
    _, context, _, witness, *_ = registered
    _, eligible, *_, pins = context
    raw, projection, receipts = _fit(store, plan, registered)
    with patch.multiple(v24.retained.paired, ARMS=ARMS, CONTROL=CONTROL):
        corrected = v24.retained.paired._correct(raw, pins)
    pd.testing.assert_frame_equal(corrected[KEYS], eligible, check_dtype=False, check_exact=True)
    np.testing.assert_array_equal(
        corrected[[f"{CONTROL}_{head}" for head in HEADS]],
        witness["corrected"][[f"{v24.exposure.CANDIDATE}_{head}" for head in HEADS]],
    )
    scores, files = {}, {}
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        scores[stage] = {
            "all_races": fitting.measure(rows, reference=CONTROL, arms=ARMS),
            **{
                name: fitting.measure(rows.loc[rows.race_id.isin(ids)], reference=CONTROL, arms=ARMS)
                for name, ids in projection["fixed_cohort_race_ids"].items()
            },
            "by_training_vintage": {
                period["anchor"]: fitting.measure(fitting._rows_for_fold(rows, period), reference=CONTROL, arms=ARMS)
                for period in plan["temporally_ordered_fit_windows"]
            },
        }
        path = store.write_parquet(f"{stage}.parquet", rows)
        files[path.name] = c.file_sha(path)
    passed = {
        arm: all(max(result["all_races"]["arms"][arm]["delta"].values()) < 0 for result in scores.values())
        for arm in ARM_FEATURES
    }
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": projection["projection_sha"],
        "actual_new_component_fits": 2 * len(ARM_FEATURES) * len(receipts),
        "reference_forecasts_exact_raw_and_corrected": True,
        "same_day_jra_odds_mutation_exact_raw_and_all_correction_stages": True,
        "paired_scores": scores, "held_coverage": projection["coverage"],
        "all_losses_improved_raw_and_corrected": passed,
        "fit_receipts": receipts, "files": files,
        "public_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
