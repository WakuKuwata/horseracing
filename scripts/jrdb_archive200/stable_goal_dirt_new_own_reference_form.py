"""Test one own-horse KYI reference-rank history on the v21 dirt recipe."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_bac_turn_2022 as signed
from . import stable_goal_dirt_new_connection_history as prior


c, flat, parent, peer, fitting = (
    signed.c,
    signed.flat,
    signed.parent,
    signed.peer,
    signed.fitting,
)
KEYS, LABELS, HEADS = signed.KEYS, signed.LABELS, signed.HEADS
CONTROL, CHALLENGER = ARMS = (signed.CONTROL, "v21_with_own_reference_rank_residual")
OUT = prior.OUT.with_name("stable-goal-dirt-new-own-reference-form-20261205-v1")
FIELD = "dirt_own_last4_reference_rank_residual_d7"
MAX_STARTS, PRIOR_STARTS, LAG, WINDOW = 4, 3, 7, 365


def project(rows, ledger, *, counts=False):
    dirt = rows.loc[rows.track_code.eq(2), KEYS].reset_index(drop=True)
    as_of = prior._ordinals(dirt.race_date) - LAG
    historic = prior._people(ledger, "horse_id")
    c.require(
        not ledger.duplicated(["horse_id", "race_date"]).any(),
        "DIRT_OWN_REF_PRIOR_AMBIGUOUS_HORSE_DAY",
    )
    signal = np.zeros(len(dirt), dtype=float)
    support = np.zeros(len(dirt), dtype=np.int64)
    for horse, positions in dirt.groupby(
        "horse_id", sort=False, observed=True
    ).indices.items():
        proof = historic.get(horse)
        if proof is None:
            continue
        dates, total = proof
        latest = np.searchsorted(dates, as_of[positions], side="right")
        oldest = np.searchsorted(dates, as_of[positions] - WINDOW + 1, side="left")
        first = np.maximum(latest - MAX_STARTS, oldest)
        count = latest - first
        support[positions] = count
        signal[positions] = (total[latest] - total[first]) / (count + PRIOR_STARTS)
    c.require(
        np.isfinite(signal).all() and np.isin(support, np.arange(MAX_STARTS + 1)).all(),
        "DIRT_OWN_REF_RESIDUAL_VALUE_BOUNDS",
    )
    values = {FIELD: signal}
    if counts:
        values["prior_own_dirt_count_check_only"] = support
    return flat._order(
        rows.merge(dirt.assign(**values), on=KEYS, how="left", validate="one_to_one")
    )


def _coverage_24(pins):
    read = flat.production._doc
    projection = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    source = fitting.OUT / "dirt_archive_full.parquet"
    one = pd.read_parquet(
        flat._checked_file(source, projection["files"][source.name], pins),
        columns=[*KEYS, "track_code"],
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2025-01-01")],
    )
    formal = flat.refinement.RELEASE / "form.parquet"
    release = read(formal.with_name("manifest.json"), "release_sha", pins)
    result = pd.read_parquet(
        flat._checked_file(formal, release["files"][formal.name], pins),
        columns=[*KEYS, *prior.ROLES, "track_code", "finish_order", "abnormal_code"],
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2022-01-01"),
            ("race_date", "<", "2025-01-01"),
        ],
    )
    archived = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    with (
        patch.object(prior, "FIRST_HISTORY", 2022),
        patch.object(prior, "LAST_HISTORY", 2024),
    ):
        ledger, _ = prior._archive(result, archived, pins)
    view = project(one, ledger, counts=True)
    first = view.prior_own_dirt_count_check_only.value_counts()
    c.require(view.race_id.nunique() == 1678, "DIRT_OWN_REF_2024_APPROVED_ROSTER")
    return {
        "signed_target_date_window": ["2024-01-01", "2025-01-01"],
        "matched_races": int(view.race_id.nunique()),
        "runners": len(view),
        "eligible_starts_by_runner_count": {str(k): int(v) for k, v in first.items()},
        "coverage_only_no_model_outcome_scores": True,
    }


def _reference(plan, spec, pins):
    read = flat.production._doc
    root = signed.OUT
    reference = read(root / "report.json", "report_sha", pins)
    original = read(root / "registration.json", "registration_sha", pins)
    c.require(
        reference["registration_sha"] == original["registration_sha"]
        and original["frozen_official_2022_fields"] == plan["frozen_2022_fields"]
        and original["fixed_halfyear_folds"] == plan["training_windows"]
        and original["fixed_2022_graph_reference_sha"] == plan["signed_2022_graph"]
        and original["fixed_v21_age_initial_proof_sha"] == signed.AGE_SHA
        and not reference["saved_morning_scored"]
        and reference["quote_mutation_bitwise_both_raw_and_all_corrected_stages"],
        "DIRT_OWN_REF_SIGNED_2022_V21_ANCHOR",
    )
    schema = {}
    for rules in plan["training_windows"]:
        stamp = rules["anchor"]
        fitfile = root / "fits" / stamp / "receipt.json"
        receipt = read(fitfile, "fit_sha", pins)
        c.require(
            reference["fit_receipts"][stamp] == receipt["fit_sha"]
            and receipt["window"] == rules
            and receipt["train_last"]
            < receipt["calibration_last"]
            <= rules["results_through"],
            "DIRT_OWN_REF_2022_COMPARATOR_FIT_CUTOFF",
        )
        retained = receipt["fit_files"][CONTROL]
        checked = {
            key: flat._checked_file(root / key, digest, pins)
            for key, digest in retained.items()
        }
        roles = {}
        for name in parent.adopted.COMPONENTS:
            names = {
                Path(key).name: path
                for key, path in checked.items()
                if Path(key).parent.name == name
            }
            inputs = c.read(names["model-inputs.json"])
            c.require(
                all(inputs[t] == spec[t] for t in ("numeric", "categorical"))
                and inputs["reference_offset"] == 0.65,
                "DIRT_OWN_REF_SAME_V21_AGE_FEATURE_ORDER",
            )
            roles[name] = names["stage-1.txt"], inputs
        schema[stamp] = roles
    old = {
        name: flat.production._table(root / name, reference["files"][name], pins)
        for name in ("raw.parquet", "corrected.parquet")
    }
    return schema, old, reference["report_sha"]


def _guard(rows, history):
    protected = {}
    for stamp in (rows.race_date.min(), rows.race_date.max()):
        snapshot = rows.loc[
            rows.race_date.eq(stamp), [*KEYS, "track_code"]
        ].reset_index(drop=True)
        available = (date.fromisoformat(stamp) - timedelta(days=LAG)).isoformat()
        older = history.loc[history.race_date.le(available)]
        later = history.loc[history.race_date.gt(available)].assign(residual=99.0)
        two = flat._order(pd.concat([older, later], ignore_index=True))
        altered = snapshot.assign(
            **parent.ODDS_PROBES, kijun_odds=999, finish_order=999
        )
        exact = project(snapshot, older)[[*KEYS, FIELD]]
        pd.testing.assert_frame_equal(
            exact, project(altered, two)[[*KEYS, FIELD]], check_exact=True
        )
        protected[stamp] = available
    return protected


def _context(store):
    with TemporaryDirectory(prefix="dirt-own-reference-v21-2022-") as scratch:
        previous, learning, target, ledger, graph, parity, config, base, pins = (
            signed.archive._inputs(ArtifactStore(Path(scratch)))
        )
    pins.update(
        {
            str(Path(mod.__file__).resolve()): c.file_sha(mod.__file__)
            for mod in (signed, signed.archive, signed.ukc, signed.july, prior)
        }
    )
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    control = {**base, "numeric": [*base["numeric"], *signed.ukc.AGE]}
    spec = {**control, "numeric": [*control["numeric"], FIELD]}
    latest = flat.production._doc(
        signed.july.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        latest["predictor_order"] == control["numeric"] + control["categorical"]
        and set(["horse_id", *prior.ROLES, *parent.ODDS_PROBES]).isdisjoint(
            spec["numeric"] + spec["categorical"]
        ),
        "DIRT_OWN_REF_V21_FORM_FROZEN",
    )
    models, witness, stock_sha = _reference(previous, control, pins)
    before = [*KEYS, *LABELS]
    for tape in witness.values():
        pd.testing.assert_frame_equal(
            target[before], tape[before], check_exact=True, check_dtype=False
        )
    exact_dates = sorted(set(target.race_date))
    recipe = c.seal(
        {
            "candidate": CHALLENGER,
            "control": CONTROL,
            "hypothesis": "Recent under- or over-performance by the same horse against historical JRDB reference ordering can help the fixed dirt v21 model. Add only one shrunken horse signal.",
            "definition": {
                "feature": FIELD,
                "residual": "(mean-tie JRDB KYI reference rank minus mean-tie observed finish rank)/(official starters−1) from the pre-existing complete formal SED dirt ledger",
                "surface": "dirt history and dirt target only",
                "lag_days": LAG,
                "window_days": WINDOW,
                "window_anchor": "365 days inclusive ending D−7",
                "last_at_most": MAX_STARTS,
                "shrink_formula": "sum of selected residuals / (count + 3), zero if no eligible observation",
                "horse_id_join_only": True,
            },
            "nearest_prior_art": [
                "Feature 070 F04/F05 used captured final market popularity and last-5/career or surface-conditioned summaries. The old Bradley–Terry experiment used expected rank from market odds with latest/last-5/career summaries. None had this actual JRDB reference rank, D−7 365-day dirt last-4 shrinkage, and v21 context.",
                "v10 dirt expectation residual uses latent opponent ratings. The novice supplement used an IDM baseline. Existing v20 pools this reference residual across each jockey and trainer, without this horse aggregate.",
            ],
            "2024_input_coverage_only": _coverage_24(pins),
            "candidate_blind_calendar": [signed.archive.START, signed.archive.STOP],
            "earlier_2022_use": "These settled dates were used for previous distinct trials, including the v21 BAC direction comparison. No own-reference candidate score was available or used to select it; 2024 was reviewed for feature coverage only.",
            "frozen_2022_races": sorted(set(target.race_id)),
            "frozen_2022_racing_dates": exact_dates,
            "official_2022_census": previous["full_paired_2022_census"],
            "known_v21_true_halfyear_comparator_sha": stock_sha,
            "known_signed_corrections_sha": previous["signed_2022_graph"],
            "known_stock_correction_parity": parity,
            "2022_cutoff_mutation_dates": _guard(target, ledger),
            "chronological_folds": previous["training_windows"],
            "fitted_components": "Reuse two signed v21 control components from each actual 2022 January and July fit. Refit two corresponding challenger components per half. Apply unchanged frozen 2022 corrections.",
            "same_day_market_odds_used": False,
            "saved_morning_scores_used": False,
            "source_pins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", recipe)
    return recipe, learning, target, ledger, graph, config, spec, models, witness, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _parity(observed, witness):
    columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    pd.testing.assert_frame_equal(
        observed[columns], witness[columns], check_exact=True, check_dtype=False
    )


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    (
        recipe,
        training,
        target,
        ledger,
        graph,
        config,
        candidate,
        models,
        witness,
        pins,
    ) = _context(store)
    initial, _, age_census = signed.ukc._attach_archival(training, pins)
    target = flat._join(target, initial, signed.ukc.AGE)

    def features(rows):
        return project(prior.project(peer._project_verified(rows), ledger), ledger)

    training, target = features(initial), features(target)
    folds, receipts = [], {}
    for window in recipe["chronological_folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", window, config, training.race_date.max()
        )
        baseline = {
            role: (lgb.Booster(model_file=str(path)), meta)
            for role, (path, meta) in models[stamp].items()
        }
        refit = peer._fit_components(learn, tune, candidate, anchor, pins)
        rows = fitting._rows_for_fold(target, window)
        forecast = peer._predict(rows, {CONTROL: baseline, CHALLENGER: refit})
        contaminated = rows.assign(**parent.ODDS_PROBES)
        pd.testing.assert_frame_equal(
            forecast,
            peer._predict(contaminated, {CONTROL: baseline, CHALLENGER: refit}),
            check_exact=True,
        )
        _parity(forecast, fitting._rows_for_fold(witness["raw.parquet"], window))
        folds.append(forecast)
        files = parent._weights_files(
            store,
            stamp,
            CHALLENGER,
            {role: ([model], spec) for role, (model, spec) in refit.items()},
        )
        receipts[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "races": int(rows.race_id.nunique()),
            "actual_new_component_fits": len(refit),
            "files": files,
        }
        print(stamp, "candidate components fit, frozen v21 parity passed", flush=True)
    raw = flat._order(pd.concat(folds, ignore_index=True))
    with patch.object(signed.archive, "ARMS", ARMS):
        corrected = signed.archive._replay(raw, graph)
    _parity(corrected, witness["corrected.parquet"])
    outputs = {
        name: c.file_sha(store.write_parquet(name, table))
        for name, table in (("raw.parquet", raw), ("corrected.parquet", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": recipe["registration_sha"],
                "fixed_annual_scores": {
                    name: fitting.measure(frame, reference=CONTROL, arms=ARMS)
                    for name, frame in (("raw", raw), ("corrected", corrected))
                },
                "frozen_v21_raw_and_corrected_bitwise": True,
                "quote_mutation_bitwise": True,
                "age_source_coverage": dict(age_census),
                "saved_morning_scores_used": False,
                "production_changed": False,
                "fold_receipts": receipts,
                "files": outputs,
                "pins": pins,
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
