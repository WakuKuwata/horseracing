"""Refit the dirt foundation with age and sex relative to the declared rivals."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_annual_diagnostic as diagnostic
from . import stable_goal_dirt_srb_pace as pace


c, flat, fitting, parent = pace.c, pace.flat, pace.fitting, pace.parent
KEYS, LABELS, HEADS = pace.KEYS, pace.LABELS, pace.HEADS
OUT = pace.OUT.with_name("stable-goal-dirt-new-peer-composition-20261205-v1")
LONG = pace.OUT.with_name("long-2007-20261108-v1")
CONTROL, CANDIDATE = ARMS = ("current", "peer_composition")
SELECTION_YEARS = (2024, 2025)
HOLDOUT_YEARS = (2019, 2020)
YEARS = (*HOLDOUT_YEARS, *SELECTION_YEARS)
FEATURES = (
    "dirt_age_vs_other_runners",
    "dirt_rival_young_share",
    "dirt_rival_younger_share",
    "dirt_rival_female_share",
    "dirt_rival_gelding_share",
    "dirt_female_against_other_sex_share",
    "dirt_male_against_female_share",
)


def project(card):
    rows = card.loc[card.track_code.eq(2), [*KEYS, "age", "sex_code"]].copy()
    age = pd.to_numeric(rows.age, errors="coerce")
    sex = pd.to_numeric(rows.sex_code, errors="coerce")
    race = rows.race_id
    peers = race.groupby(race).transform("size") - 1
    known_age = age.between(2, 15).groupby(race).transform("all") & peers.gt(0)
    known_sex = sex.isin([1, 2, 3]).groupby(race).transform("all") & peers.gt(0)
    age_mean = (age.groupby(race).transform("sum") - age) / peers
    young = age.le(3).astype(int)
    young_rivals = (young.groupby(race).transform("sum") - young) / peers
    fewer_years = (age.groupby(race).rank(method="min") - 1) / peers
    female = sex.eq(2).astype(int)
    female_rivals = (female.groupby(race).transform("sum") - female) / peers
    gelding = sex.eq(3).astype(int)
    gelding_rivals = (gelding.groupby(race).transform("sum") - gelding) / peers
    values = [
        (age - age_mean).where(known_age),
        young_rivals.where(known_age),
        fewer_years.where(known_age),
        female_rivals.where(known_sex),
        gelding_rivals.where(known_sex),
        (female * (1 - female_rivals)).where(known_sex),
        (sex.eq(1) * female_rivals).where(known_sex),
    ]
    result = rows[KEYS].assign(**dict(zip(FEATURES, values, strict=True)))
    return card[KEYS].merge(result, on=KEYS, how="left", validate="one_to_one")


def _file(base, signed, name, pins):
    item = signed[name]
    return flat._checked_file(base / item["path"], item["sha256"], pins)


def _holdout_rosters(training, pins):
    read = flat.production._doc
    manifest = read(LONG / "manifest.json", "manifest_sha", pins)
    c.require(
        manifest["availability"] == "historical_reconstructed"
        and manifest["historical_point_in_time_proven"] is False,
        "GOAL_DIRT_PEERS_ARCHIVE_MODE",
    )
    cases, receipt = [], {}
    for year in HOLDOUT_YEARS:
        signed = manifest["years"][str(year)]["files"]
        labels = pd.read_parquet(
            _file(LONG, signed, "labels", pins),
            columns=[*KEYS, *LABELS, "training_eligible"],
        )
        declared = pd.read_parquet(
            _file(LONG, signed, "features", pins),
            columns=[*KEYS, "track_code", "entry_status"],
        )
        dirt = declared.loc[declared.track_code.eq(2)]
        survived = dirt.loc[dirt.entry_status.eq("started"), KEYS]
        official = flat._join(survived, labels, [*LABELS, "training_eligible"])
        expected = official.groupby("race_id").horse_id.size()
        adopted = official.loc[
            official.training_eligible & official.place_training_eligible
        ]
        known = training.loc[
            training.race_date.str.startswith(str(year)) & training.track_code.eq(2)
        ]
        joined = adopted.merge(
            known,
            on=KEYS,
            how="inner",
            suffixes=("_signed", ""),
            validate="one_to_one",
        )
        groups = joined.groupby("race_id").size()
        valid = groups.index[
            groups.eq(expected.reindex(groups.index))
            & groups.eq(known.groupby("race_id").size().reindex(groups.index))
        ]
        admitted = joined.loc[joined.race_id.isin(valid)].reset_index(drop=True)
        c.require(
            admitted.field_size.eq(
                admitted.groupby("race_id").horse_id.transform("size")
            ).all()
            and admitted.place_training_eligible.all()
            and admitted.finish_order.fillna(-1)
            .eq(admitted.finish_order_signed.fillna(-1))
            .all(),
            "GOAL_DIRT_PEERS_HOLDOUT_SETTLED_KEYS",
        )
        cases.append(
            admitted.drop(columns=["finish_order_signed", "training_eligible"])
        )
        receipt[str(year)] = {
            "declared_races": int(dirt.race_id.nunique()),
            "signed_started_races": len(expected),
            "complete_races": len(valid),
            "label_or_projection_excluded_races": len(expected) - len(valid),
            "prediction_rows": len(admitted),
            "racing_days": int(admitted.race_date.nunique()),
            "first_card": str(admitted.race_date.min()),
            "last_card": str(admitted.race_date.max()),
        }
    return flat._order(pd.concat(cases, ignore_index=True)), receipt


def _context(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (diagnostic, pace, fitting, parent.train, parent.margin)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    original = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    diag = read(diagnostic.OUT / "report.json", "report_sha", pins)
    diag_reg = read(diagnostic.OUT / "registration.json", "registration_sha", pins)
    c.require(
        diag["registration_sha"] == diag_reg["registration_sha"]
        and not diag_reg["uses_saved_morning_results"]
        and diag["races"] == 3324,
        "GOAL_DIRT_PEERS_DIAGNOSTIC_IDENTITY",
    )
    training = table(
        fitting.OUT / "training_full.parquet",
        original["files"]["training_full.parquet"],
        pins,
    )
    training = flat._order(training.loc[training.race_date.lt("2026-01-01")])
    path = fitting.OUT / "dirt_archive_full.parquet"
    recent = table(path, original["files"][path.name], pins)
    recent = flat._order(
        recent.loc[recent.race_date.str[:4].isin(map(str, SELECTION_YEARS))]
    )
    c.require(recent.race_id.nunique() == 3324, "GOAL_DIRT_PEERS_RECENT_CENSUS")
    older, roster = _holdout_rosters(training, pins)
    targets = {"development": recent, "heldout": older}
    modern = parent.earlier._models(pins)
    receipt = read(pace.OUT / "raw-report.json", "report_sha", pins)
    current_tape = table(
        pace.OUT / "archive.parquet", receipt["files"]["archive.parquet"], pins
    )
    current_tape = current_tape.loc[
        current_tape.race_date.str[:4].isin(map(str, SELECTION_YEARS))
    ]
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    c.require(
        not set(FEATURES).intersection(
            (*contract["numeric"], *contract["categorical"])
        ),
        "GOAL_DIRT_PEERS_FEATURE_OVERLAP",
    )
    rules = [
        parent.train.period(date(year, month, 1), config)
        for year in YEARS
        for month in (1, 7)
    ]
    teacher_path = parent.margin.flat.refinement.RELEASE / "form.parquet"
    teacher_receipt = read(teacher_path.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher_path, teacher_receipt["files"][teacher_path.name], pins)
    availability = {
        name: {
            "races": int(frame.race_id.nunique()),
            "racing_days": int(frame.race_date.nunique()),
            "race_ids": sorted(set(frame.race_id)),
            "dates": sorted(set(frame.race_date)),
        }
        for name, frame in targets.items()
    }
    c.require(
        not set(availability["development"]["dates"])
        & set(availability["heldout"]["dates"])
        and all(item["complete_races"] for item in roster.values()),
        "GOAL_DIRT_PEERS_RETAINED_ONE_YEAR",
    )
    reg = c.seal(
        {
            "hypothesis": "Relative ages and sex composition help estimate dirt ability when contestants from different demographic groups meet.",
            "candidate": CANDIDATE,
            "fixed_columns": list(FEATURES),
            "feature_scope": "Only the common archived dirt programs. Each comparison excludes the focal runner from its rival aggregates. Missing age/sex withholds the corresponding block for that field. No changed architecture, train weight, heads or temperature procedure.",
            "prior_art": "The old v9 KYI residual used absolute young age and relative carried load, and turf used actual UKC birth dates. This tests age distribution and sex of other dirt contestants in both half-year margin50 trees.",
            "diagnostic_sha": diag["report_sha"],
            "development_window": ["2024-01-01", "2026-01-01"],
            "candidate_blind_window": ["2019-01-01", "2021-01-01"],
            "overlap_note": "These older years are kept outside candidate choice and were not scored during diagnostics. Other earlier dirt studies saw 2019 training warmup and independently compared v5 on 2020. The forward comparator recreates the current recipe on data strictly preceding each anchor.",
            "target_census": availability,
            "holdout_census_by_year": roster,
            "folds": rules,
            "checkpoint_reuse": "Use exact signed margin50 component vintages in 2024 and 2025. Refit current recipe from the same signed training view in 2019 and 2020.",
            "reference": "Training-adopted base margin50 (small-leaves and decisive-margin branches), not the deployed final v16 output.",
            "uses_saved_morning": False,
            "same_day_win_and_place_odds_predictors": False,
            "correction_scope": "Foundation in this run. No historical full dirt v16 coefficient refits are attested for 2019 or 2020 here; corrected eligibility needs a separate chronological release graph.",
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg, training, targets, modern, current_tape, config, contract, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _project_verified(rows):
    features = project(rows)
    forecasts = project(
        rows.assign(
            **{
                **parent.ODDS_PROBES,
                "win": False,
                "top2": False,
                "top3": False,
                "place": False,
                "finish_order": 1000,
            }
        )
    )
    pd.testing.assert_frame_equal(features, forecasts, check_exact=True)
    return flat._order(flat._join(rows, features, FEATURES))


def _fit_components(learn, tune, spec, anchor, pins):
    teacher = parent.margin._join_teacher(learn, pins)
    return {
        parent.adopted.CONTROL: parent.train._fit_flat(learn, tune, spec, anchor),
        parent.adopted.MARGIN: parent.train._fit_flat(
            learn,
            tune,
            spec,
            anchor,
            objective=parent.margin._objective(
                teacher, parent.margin.ARMS[parent.adopted.MARGIN]
            ),
        ),
    }


def _predict(rows, models):
    out = rows[[*KEYS, *LABELS]]
    for name, model in models.items():
        estimates = parent.adopted._predict_blend(rows, model, 2)
        pd.testing.assert_frame_equal(rows[KEYS], estimates[KEYS], check_dtype=False)
        out = out.assign(
            **{f"{name}_{head}": estimates[head].to_numpy() for head in HEADS}
        )
    return out


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    reg, training, targets, modern, current_tape, config, contract, pins = _context(
        store
    )
    learning = _project_verified(training)
    held = {name: _project_verified(rows) for name, rows in targets.items()}
    candidate_spec = {**contract, "numeric": [*contract["numeric"], *FEATURES]}
    results = {name: [] for name in held}
    details = {}
    for rule in reg["folds"]:
        stamp = rule["anchor"]
        anchor = date.fromisoformat(stamp)
        stage = "development" if anchor.year in SELECTION_YEARS else "heldout"
        learn, tune = parent.train._split(
            learning, "flat", rule, config, learning.race_date.max()
        )
        current = (
            modern[stamp]
            if stage == "development"
            else _fit_components(learn, tune, contract, anchor, pins)
        )
        proposal = _fit_components(learn, tune, candidate_spec, anchor, pins)
        fits = {CANDIDATE: proposal}
        if stage == "heldout":
            fits[CONTROL] = current
        model_files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {name: ([model], spec) for name, (model, spec) in components.items()},
            )
            for arm, components in fits.items()
        }
        todays = fitting._rows_for_fold(held[stage], rule)
        groups = {CONTROL: current, CANDIDATE: proposal}
        scored = _predict(todays, groups)
        pd.testing.assert_frame_equal(
            scored,
            _predict(todays.assign(**parent.ODDS_PROBES), groups),
            check_exact=True,
        )
        if stage == "development":
            columns = [f"{CONTROL}_{name}" for name in HEADS]
            known = flat._join(todays[KEYS], current_tape, columns)
            np.testing.assert_array_equal(
                scored[columns].to_numpy(), known[columns].to_numpy()
            )
        results[stage].append(scored)
        detail = c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "anchor": stamp,
                "roles": stage,
                "fit_from": learn.race_date.min(),
                "fit_through": learn.race_date.max(),
                "fit_rows": len(learn),
                "calibration_from": tune.race_date.min(),
                "calibration_through": tune.race_date.max(),
                "calibration_rows": len(tune),
                "new_model_files": model_files,
                "forecast_races": int(todays.race_id.nunique()),
            },
            "fold_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", detail)
        details[stamp] = detail
        print(
            stamp,
            stage,
            detail["forecast_races"],
            "actual chronological fits sealed",
            flush=True,
        )
    reports, outputs = {}, {}
    for stage, blocks in results.items():
        predicted = flat._order(pd.concat(blocks, ignore_index=True))
        pd.testing.assert_frame_equal(
            predicted[[*KEYS, *LABELS]],
            targets[stage][[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
        outputs[f"{stage}.parquet"] = c.file_sha(
            store.write_parquet(f"{stage}.parquet", predicted)
        )
        reports[stage] = {
            "pooled": fitting.measure(predicted, reference=CONTROL, arms=ARMS),
            **{
                year: fitting.measure(rows, reference=CONTROL, arms=ARMS)
                for year, rows in predicted.groupby(predicted.race_date.str[:4])
            },
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "raw_scores": reports,
                "candidate_correction_scores": None,
                "same_day_odds_mutation_bitwise": True,
                "outcome_columns_mutation_feature_invariant": True,
                "actual_new_tree_fits": sum(
                    2 * len(record["new_model_files"]) for record in details.values()
                ),
                "folds": details,
                "files": outputs,
                "saved_morning_used": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "fit": fit}[args.action](args.output), flush=True)
