"""Replay both fixed connection candidates through the early chronological dirt graph."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connections as trial
from . import stable_goal_dirt_new_early_corrections as lower
from . import stable_goal_dirt_new_early_full_correction as upper


c, flat = lower.c, lower.flat
KEYS, LABELS, HEADS = lower.KEYS, lower.LABELS, lower.HEADS
YEAR = 2021
OUT = trial.OUT.with_name("stable-goal-annual-dirt-connections-corrected-20261205-v1")
SPECIALIST_DIR = (
    lower.vintage.mix.release.STUDIES / "stable-dirt-archived-adoption-20261201-v1"
)
WARM_STAGES = ("v7", "v8", "v9", "v12")


def _signed_labels(raw, pins):
    read = flat.production._doc
    archive = read(lower.peer.LONG / "manifest.json", "manifest_sha", pins)
    entry = archive["years"][str(YEAR)]["files"]
    signed = pd.read_parquet(
        lower.peer._file(lower.peer.LONG, entry, "labels", pins),
        columns=[*KEYS, *LABELS],
    )
    fields = pd.read_parquet(
        lower.peer._file(lower.peer.LONG, entry, "features", pins),
        columns=[*KEYS, "track_code", "entry_status"],
    )
    official = fields.loc[fields.track_code.eq(2) & fields.entry_status.eq("started")]
    observed = flat._join(raw[KEYS], signed, LABELS)
    pd.testing.assert_frame_equal(
        raw[[*KEYS, *LABELS]], observed, check_exact=True, check_dtype=False
    )
    count = raw.groupby("race_id").horse_id.size()
    c.require(
        raw.place_training_eligible.all()
        and count.eq(
            official.groupby("race_id").horse_id.size().reindex(count.index)
        ).all(),
        "DIRT_CONNECTION_CORRECTION_SETTLED_SCOPE",
    )
    return int(official.race_id.nunique())


def _early_control(pins):
    read, table = flat.production._doc, flat.production._table
    lower_report = read(lower.OUT / "report.json", "report_sha", pins)
    early = read(upper.OUT / "report.json", "report_sha", pins)
    early_plan = read(upper.OUT / "registration.json", "registration_sha", pins)
    c.require(
        early_plan["registration_sha"] == early["registration_sha"]
        and early_plan["lower_bank_sha"] == lower_report["report_sha"]
        and early["saved_morning_used"] is False
        and early["same_day_odds_mutation_bitwise"] is True
        and early_plan["same_coefficients_for_both_arms"] is True,
        "DIRT_CONNECTION_CORRECTION_EARLY_CONTROL_BINDING",
    )
    name = "v7-2018.parquet"
    warm = table(lower.OUT / name, lower_report["files"][name], pins)
    periods = pd.PeriodIndex(warm.race_date, freq="Q")
    beginning = [
        (str(q), rows.reset_index(drop=True)) for q, rows in warm.groupby(periods)
    ]
    historic = {
        str(y): table(upper.OUT / name, early["files"][name], pins)
        for y in (2019, 2020)
        for name in (f"corrected-{y}.parquet",)
    }
    return beginning, historic, early, early_plan


def _specialists(raw, pins):
    read = flat.production._doc
    planned = read(SPECIALIST_DIR / "registration.json", "registration_sha", pins)
    report = read(SPECIALIST_DIR / "report.json", "report_sha", pins)
    c.require(
        planned["registration_sha"] == report["registration_sha"]
        and report["reconstructed_only"] is True
        and planned["day_lag"] == upper.LAG,
        "DIRT_CONNECTION_CORRECTION_ANNUAL_SPECIALIST_BINDING",
    )
    year = str(YEAR)
    fixed = f"fixed/{year}/fit.json"
    contemporaneous = f"{year}/training.json"
    checks = {
        name: c.read(
            flat._checked_file(SPECIALIST_DIR / name, report["outputs"][name], pins)
        )
        for name in (fixed, contemporaneous)
    }
    common_paths = f"{year}/v5/all_dirt/existing/joint", f"fixed/{year}"
    fitted = []
    for path in common_paths:
        model, spec = [
            flat._checked_file(
                SPECIALIST_DIR / filename, report["outputs"][filename], pins
            )
            for name in ("model.txt", "inputs.json")
            for filename in (f"{path}/{name}",)
        ]
        fitted.append((model, spec))
    first = date.fromisoformat(raw.race_date.min())
    limit = min(date(YEAR - 1, 12, 31), first - timedelta(days=upper.LAG)).isoformat()
    certificate = checks[fixed]
    c.require(
        certificate["training_cutoff"]
        == min(date(YEAR - 1, 12, 31), first - timedelta(days=7)).isoformat()
        and certificate["first_evaluation"] == first.isoformat()
        and certificate["last_training_day"] <= limit
        and certificate["days_between"] >= upper.LAG
        and certificate["model_sha256"] == c.file_sha(fitted[1][0])
        and checks[contemporaneous]["fixed_12_5"] == certificate
        and checks[contemporaneous]["v5_dirt"]["last_day"].startswith(str(YEAR - 2)),
        "DIRT_CONNECTION_CORRECTION_ANNUAL_SPECIALIST_CUTOFF",
    )
    with patch.object(lower, "YEARS", (*lower.YEARS, YEAR)):
        rows, configured, lag = lower._specialist_inputs(pins)
    read_target = raw[KEYS].merge(
        rows.loc[rows.race_date.str.startswith(year)], on=KEYS, validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        raw[KEYS], read_target[KEYS], check_exact=True, check_dtype=False
    )
    for _, path in fitted:
        spec = c.read(path)
        c.require(
            all(spec[name] == configured[name] for name in ("numeric", "categorical"))
            and not set([*spec["numeric"], *spec["categorical"]]).intersection(
                trial.parent.ODDS_PROBES
            )
            and lag == 7,
            "DIRT_CONNECTION_CORRECTION_ANNUAL_SPECIALIST_SCHEMA",
        )
    return (
        read_target,
        fitted,
        certificate,
        checks[contemporaneous],
        report["report_sha"],
    )


def _context(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            trial,
            lower,
            upper,
            upper.opponent,
            upper.pace,
            upper.weighting,
            upper.recent,
        )
    }
    upper._path(Path(__file__).resolve(), pins)
    plan = read(trial.OUT / "registration.json", "registration_sha", pins)
    report = read(trial.OUT / "report.json", "report_sha", pins)
    tape = table(trial.OUT / "forecasts.parquet", report["tape_sha"], pins)
    raw = flat._order(tape.loc[tape.race_date.str.startswith(str(YEAR))])
    c.require(
        plan["registration_sha"] == report["registration_sha"]
        and plan["holdout_interval"] == [f"{YEAR}-01-01", f"{YEAR + 1}-01-01"]
        and plan["target_races"]["holdout"] == sorted(set(raw.race_id))
        and plan["target_dates"]["holdout"] == sorted(set(raw.race_date))
        and raw.race_id.nunique() == 1626
        and report["same_day_odds_mutation_bitwise"] is True
        and report["saved_morning_used"] is False
        and plan["saved_morning_used"] is False,
        "DIRT_CONNECTION_CORRECTION_ORIGINAL_LOCK",
    )
    official = _signed_labels(raw, pins)
    early, previous, history, old_plan = _early_control(pins)
    _target, _models, prior_season, prior_old, specialist_sha = specialist = (
        _specialists(raw, pins)
    )
    keys = pd.concat(
        [
            *(item[1][KEYS] for item in early),
            *(item[KEYS] for item in previous.values()),
            raw[KEYS],
        ],
        ignore_index=True,
    )
    card_source = upper.opponent.research.probe.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(card_source) == old_plan["sources"][str(card_source)],
        "DIRT_CONNECTION_CORRECTION_CARD_SOURCE",
    )
    cards = pd.read_parquet(
        upper._path(card_source, pins),
        columns=upper.CARD_COLS,
        filters=[("race_date", ">=", "2018-01-01"), ("race_date", "<", "2022-01-01")],
    )
    cards = flat._join(keys, cards, upper.CARD_COLS[len(KEYS) :])
    c.require(cards.track_code.eq(2).all(), "DIRT_CONNECTION_CORRECTION_CARD_SURFACE")
    release_path = upper.opponent.release_path(c.ROOT)
    release = read(release_path, "release_sha", pins)
    c.require(
        release["release_sha"]
        == old_plan["official_installed_manifest_pins"]["v11"]["release_sha"],
        "DIRT_CONNECTION_CORRECTION_CONTEXT_RELEASE",
    )
    ledger = release_path.with_name("rating-ledger.parquet")
    latest = date.fromisoformat(raw.race_date.max()) - timedelta(days=7)
    ratings = pd.read_parquet(
        flat._checked_file(ledger, release["files"][ledger.name], pins),
        filters=[("race_date", "<=", latest.isoformat())],
    )
    incident, receipt, formal_days = upper._incident_archive(
        pins, upper.ANALOGUE_START, latest
    )
    reg = c.seal(
        {
            "evaluation_window": plan["holdout_interval"],
            "evaluation_races": int(raw.race_id.nunique()),
            "official_started_races": official,
            "connection_raw_report_sha": report["report_sha"],
            "locked_candidates": plan["fixed_changes"],
            "source_prior_oof": history["report_sha"],
            "fit_policy": "Replay 2018 warmup with sealed coefficients. Use only the incumbent raw root's early v7, v8, v9 and v12 OOF predictions in 2018–20 to fit stages as of the first 2021 card minus 8 days. The same four correction coefficients and two immutable specialists apply to all three 2021 arms. No 2021 outcomes in fits.",
            "same_correction_parameters_every_arm": True,
            "existing_pre_anchor_specialists": {
                "proof_sha": specialist_sha,
                "newer_fit": prior_season,
                "older_fit": prior_old["v5_dirt"],
            },
            "correction_recipes": old_plan["recipes"],
            "physical_release_first_formal_sed_date": upper.recent.HISTORY_START.isoformat(),
            "archive_analogue": old_plan["post_correction_comparator"],
            "archive_formal_sed": {"receipt": receipt, "dates_and_hashes": formal_days},
            "saved_morning_used": False,
            "same_day_odds_used": False,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg, raw, specialist, early, previous, history, cards, ratings, incident


def _v7(raw, target, references):
    sizes = lower.vintage.refine.prev._fast_layout(target)[0]
    metres = target.distance.to_numpy(dtype=int)
    candidates = target.assign(**trial.parent.ODDS_PROBES)
    components = []
    for model_path, spec_path in references:
        model = lgb.Booster(model_file=str(model_path))
        spec = c.read(spec_path)
        c.require(
            model.current_iteration() == 50,
            "DIRT_CONNECTION_CORRECTION_SPECIALIST_TIMELINE",
        )
        result = []
        for card in (target, candidates):
            rank = lower.vintage.residual._raw(
                model, card, spec
            ) + lower.vintage.refine._offset(card)
            result.append(
                lower.vintage.refine._marginals(
                    rank, sizes, lower.vintage.mix.release.TEMPERATURES
                )
            )
        np.testing.assert_array_equal(result[0], result[1])
        components.append(result[0])
    variants = raw[[*KEYS, *LABELS]].copy()
    for arm in trial.ARMS:
        values = raw[[f"{arm}_{head}" for head in HEADS]].to_numpy()
        for stage, estimate in lower._to_stages(values, *components, metres).items():
            variants[lower.columns(stage, arm)] = estimate
    return variants


def _train(early, other, artifacts, cards, ratings, ledger, cutoff):
    bank = {stage: [] for stage in WARM_STAGES}
    control = lower.peer.CONTROL
    for name, rows in early:
        coefficients = {
            stage: np.asarray(value["coefficients"], dtype=float)
            for stage, value in artifacts["phases"][name]["fits"].items()
        }
        card = upper._input_card(rows, cards)
        projected = (
            upper.opponent.research._project(card, ratings)
            if "v12" in coefficients
            else None
        )
        predictions, held = upper._apply(
            coefficients, card, rows, projected, ledger, control
        )
        c.require(
            held == artifacts["phases"][name]["pair_exact_fallback"],
            "DIRT_CONNECTION_CORRECTION_WARMUP_PARITY",
        )
        for stage in bank.keys() & predictions.keys():
            bank[stage].append(
                rows[[*KEYS, *LABELS]].assign(
                    **dict(zip(HEADS, predictions[stage].T, strict=True))
                )
            )
    for rows in other.values():
        for stage in bank:
            values = rows[lower.columns(stage, control)].to_numpy()
            bank[stage].append(
                rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, values.T, strict=True)))
            )
    chosen, proof = {}, {}
    for before, stage in upper.LAYERS:
        training = upper._earlier(bank[before], cutoff)
        c.require(
            not training.empty and training.race_date.max() <= cutoff < f"{YEAR}-01-01",
            "DIRT_CONNECTION_CORRECTION_FIT_TIME",
        )
        chosen[stage] = upper._fit(stage, training, cards, ratings, ledger)
        proof[stage] = {
            "stage_parent": before,
            "sample": lower._counts(training),
            "parameters": chosen[stage].tolist(),
        }
    return chosen, proof


def _scores(rows, stage):
    predictions = rows[[*KEYS, *LABELS]].copy()
    for arm in trial.ARMS:
        predictions[[f"{arm}_{head}" for head in HEADS]] = rows[
            lower.columns(stage, arm)
        ]
    return trial.fitting.measure(predictions, reference=trial.CONTROL, arms=trial.ARMS)


@threadpool_limits.wrap(limits=1)
def run(output, register_only=False):
    store = ArtifactStore(output.resolve())
    reg, raw, specialist, early, previous, history, cards, ratings, incidents = (
        _context(store)
    )
    if register_only:
        return store.root / "registration.json"
    target, reference, *_ = specialist
    lower_stages = _v7(raw, target, reference)
    ledger = upper.incident.prior._ledger(incidents)
    card = upper._input_card(raw, cards)
    proof_dates = upper._prove_history_cutoff(card, ratings, incidents, ledger)
    cutoff = (
        date.fromisoformat(raw.race_date.min()) - timedelta(days=upper.LAG)
    ).isoformat()
    coefficients, fit = _train(early, previous, history, cards, ratings, ledger, cutoff)
    profiles = upper.opponent.research._project(card, ratings)
    policies = {}
    for arm in trial.ARMS:
        forecast, policies[arm] = upper._apply(
            coefficients, card, lower_stages, profiles, ledger, arm
        )
        quoted, fallback = upper._apply(
            coefficients,
            card.assign(**trial.parent.ODDS_PROBES),
            lower_stages,
            profiles,
            ledger,
            arm,
        )
        for stage, values in forecast.items():
            np.testing.assert_array_equal(values, quoted[stage])
            lower_stages[lower.columns(stage, arm)] = values
        c.require(
            policies[arm] == fallback, "DIRT_CONNECTION_CORRECTION_QUOTE_FALLBACK"
        )
        np.testing.assert_array_equal(
            lower_stages[lower.columns("raw", arm)],
            raw[[f"{arm}_{head}" for head in HEADS]],
        )
    c.require(
        all(policies[arm] == policies[trial.CONTROL] for arm in trial.ARMS),
        "DIRT_CONNECTION_CORRECTION_PAIRED_FALLBACK",
    )
    pd.testing.assert_frame_equal(
        lower_stages[[*KEYS, *LABELS]], raw[[*KEYS, *LABELS]], check_exact=True
    )
    predictions = store.write_parquet("2021-corrected.parquet", lower_stages)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "window": reg["evaluation_window"],
                "official_started_races": reg["official_started_races"],
                "matched_holdout": lower._counts(raw),
                "coefficient_fits": fit,
                "coefficient_fit_cutoff": cutoff,
                "same_day_odds_mutation_bitwise_all_stages": True,
                "same_keys_labels_raw_bits": True,
                "history_cutoff_removal_verified_on": proof_dates,
                "tree_refits": 0,
                "fallback_fields": policies[trial.CONTROL],
                "saved_morning_used": False,
                "actual_historical_publisher_runtime_claimed": False,
                "production_changed": False,
                "scores": {
                    stage: _scores(lower_stages, stage)
                    for stage in ("raw", "v7", "v8", "v9", "v12", "v13")
                },
                "files": {predictions.name: c.file_sha(predictions)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
