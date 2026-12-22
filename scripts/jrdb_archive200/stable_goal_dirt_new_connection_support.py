"""Test whether counts improve the fixed v20 dirt role residuals."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connections_corrected as historical
from . import stable_goal_dirt_new_connection_history as source
from . import stable_goal_dirt_new_connection_history_july as v20


c, flat, fitting, parent, peer = (
    source.c,
    source.flat,
    source.fitting,
    source.parent,
    source.peer,
)
KEYS, LABELS, HEADS = source.KEYS, source.LABELS, source.HEADS
YEAR = 2021
CONTROL, CHALLENGER = ARMS = (source.CHALLENGER, "role_residuals_with_support")
WITNESS = "signed_v19_witness"
SUPPORT = {role: f"{name}_log1p_support" for role, name in source.FEATURES.items()}
OUT = source.OUT.with_name("stable-goal-dirt-new-connection-support-20261205-v1")


def project(rows, ledger):
    result = source.project(rows, ledger, support=True)
    for role, feature in source.FEATURES.items():
        counts = result[f"{feature}_count"]
        result[SUPPORT[role]] = np.log1p(counts).where(result[role].notna())
    return result


def _coverage(rows, ledger):
    result = project(rows, ledger)
    sizes = {}
    for year, panel in result.groupby(result.race_date.str[:4]):
        roles = {}
        for role, signal in source.FEATURES.items():
            counts = panel[f"{signal}_count"]
            known = counts.loc[panel[role].notna()]
            roles[role] = {
                "known_role_rows": len(known),
                "positive_prior_rows": int(known.gt(0).sum()),
                "prior_below_40": int(known.lt(40).sum()),
                "unique_prior_counts": int(known.nunique()),
                "quantiles": {
                    f"p{q:02d}": float(known.quantile(q / 100))
                    for q in (0, 10, 25, 50, 75, 90, 100)
                },
            }
        sizes[year] = {
            "races": int(panel.race_id.nunique()),
            "runners": len(panel),
            "roles": roles,
        }
    return sizes


def _context(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (
            source,
            v20,
            historical,
            historical.lower,
            historical.upper,
            fitting,
            parent.train,
            parent.margin,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    standard = read(v20.OUT / "registration.json", "registration_sha", pins)
    installed = read(v20.OUT / "report.json", "report_sha", pins)
    comparison = read(historical.OUT / "registration.json", "registration_sha", pins)
    stock = read(historical.OUT / "report.json", "report_sha", pins)
    c.require(
        installed["registration_sha"] == standard["registration_sha"]
        and stock["registration_sha"] == comparison["registration_sha"]
        and stock["window"] == ["2021-01-01", "2022-01-01"]
        and stock["same_keys_labels_raw_bits"] is True
        and stock["same_day_odds_mutation_bitwise_all_stages"] is True
        and not stock["saved_morning_used"]
        and not standard["saved_morning_score_used"],
        "DIRT_CONN_SUPPORT_SOURCE_BINDING",
    )
    witness_name = "2021-corrected.parquet"
    witness = table(historical.OUT / witness_name, stock["files"][witness_name], pins)
    canonical = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    path = fitting.OUT / "training_full.parquet"
    train = table(path, canonical["files"][path.name], pins)
    train = flat._order(train.loc[train.race_date.lt("2022-01-01")])
    with patch.object(peer, "HOLDOUT_YEARS", (YEAR,)):
        held, census = peer._holdout_rosters(train, pins)
    pd.testing.assert_frame_equal(
        held[[*KEYS, *LABELS]],
        witness[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    path = fitting.OUT / "dirt_archive_full.parquet"
    recent = table(path, canonical["files"][path.name], pins)
    recent = flat._order(
        recent.loc[
            recent.race_date.str[:4].isin(map(str, source.DIAGNOSTIC)),
            [*KEYS, *source.ROLES, "track_code"],
        ]
    )
    c.require(recent.race_id.nunique() == 3324, "DIRT_CONN_SUPPORT_MODERN_SCOPE")
    ledger_path = flat.refinement.RELEASE / "form.parquet"
    form_seal = read(ledger_path.with_name("manifest.json"), "release_sha", pins)
    form = pd.read_parquet(
        flat._checked_file(ledger_path, form_seal["files"][ledger_path.name], pins),
        columns=[*KEYS, *source.ROLES, "track_code", "finish_order", "abnormal_code"],
        filters=[
            ("race_date", ">=", f"{source.FIRST_HISTORY}-01-01"),
            ("race_date", "<", "2026-01-01"),
            ("track_code", "=", 2),
        ],
    )
    manifest = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    ledger, source_coverage = source._archive(form, manifest, pins)
    config = parent.train.policy()
    original = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    current = {
        **original,
        "numeric": [*original["numeric"], *peer.FEATURES, *source.FEATURES.values()],
        "categorical": [
            name for name in original["categorical"] if name not in source.ROLES
        ],
    }
    candidate = {**current, "numeric": [*current["numeric"], *SUPPORT.values()]}
    c.require(
        current["numeric"] + current["categorical"] == standard["predictor_order"]
        and set(SUPPORT.values()).isdisjoint(standard["predictor_order"])
        and set([*source.ROLES, *parent.ODDS_PROBES]).isdisjoint(
            candidate["numeric"] + candidate["categorical"]
        ),
        "DIRT_CONN_SUPPORT_NOVEL_FEATURES",
    )
    folds = [parent.train.period(date(YEAR, m, 1), config) for m in (1, 7)]
    days = sorted(set(held.race_date))
    cutoff = (
        date.fromisoformat(days[0]) - timedelta(days=historical.upper.LAG)
    ).isoformat()
    c.require(
        stock["coefficient_fit_cutoff"] == cutoff
        and all(
            info["sample"]["through"] <= cutoff
            for info in stock["coefficient_fits"].values()
        ),
        "DIRT_CONN_SUPPORT_FROZEN_VINTAGE",
    )
    plan = c.seal(
        {
            "hypothesis": "Explicit support helps the fixed v20 trees distinguish role estimates supported by few versus many prior completed dirt starts. Add only two log1p counts of the same declared history and retain the existing 40-start mean shrinkage.",
            "reference": CONTROL,
            "candidate": CHALLENGER,
            "v20_july_reference_sha": installed["report_sha"],
            "2021_correction_recipe_sha": comparison["registration_sha"],
            "2021_correction_report_sha": stock["report_sha"],
            "correction_fit_through": cutoff,
            "2024_25_diagnostic_coverage_only": _coverage(recent, ledger),
            "novelty": "The previous v20 fit emitted prior population sizes only for checks, with two shrunken residual features in the learner. This retains all v20 features and adds the two role support values; older horse start support does not estimate connection reliability.",
            "candidate_blind_annual_window": ["2021-01-01", "2022-01-01"],
            "2021_reuse": "2021 was previously used for different fixed candidates and for v19 graph parity. Neither selection of these two added count columns nor the 2024/25 coverage review used their 2021 outcome comparison.",
            "matched_census": census,
            "matched_races": sorted(set(held.race_id)),
            "matched_race_days": days,
            "fixed_extra_inputs": {
                role: {
                    "field": value,
                    "transform": "log1p(count of complete formal dirt starts in the already registered role ledger, over 365 days inclusive ending D−7)",
                    "unknown_role": "missing",
                }
                for role, value in SUPPORT.items()
            },
            "training_folds": folds,
            "history_source_census": source_coverage,
            "same_day_jra_input": False,
            "saved_morning_evidence": False,
            "source_pins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, train, held, ledger, witness, stock, current, candidate, config, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _proof(held, ledger):
    checks = {}
    for stamp in (held.race_date.min(), held.race_date.max()):
        current = held.loc[held.race_date.eq(stamp)]
        sealed = (date.fromisoformat(stamp) - timedelta(days=source.LAG)).isoformat()
        prior = ledger.loc[ledger.race_date.le(sealed)]
        shifted = current.assign(
            **parent.ODDS_PROBES, kijun_odds=999.0, finish_order=-1
        )
        variables = [*KEYS, *source.FEATURES.values(), *SUPPORT.values()]
        pd.testing.assert_frame_equal(
            project(current, prior)[variables],
            project(shifted, ledger)[variables],
            check_exact=True,
        )
        checks[stamp] = sealed
    return checks


def _correct(raw, stock, witness, pins):
    upper, lower = historical.upper, historical.lower
    corrected = historical.trial.NO_IDS
    patched = raw.copy()
    physical = raw[[*KEYS, *LABELS]]
    pd.testing.assert_frame_equal(
        physical, witness[[*KEYS, *LABELS]], check_dtype=False, check_exact=True
    )
    patched[[f"{WITNESS}_{head}" for head in HEADS]] = witness[
        lower.columns("raw", corrected)
    ]
    target, models, *_ = historical._specialists(patched, pins)
    with patch.object(historical.trial, "ARMS", (*ARMS, WITNESS)):
        bank = historical._v7(patched, target, models)
    cards_path = upper.opponent.research.probe.forecast.dirt.t.HISTORY
    ancestor = flat.production._doc(
        historical.OUT / "registration.json", "registration_sha", pins
    )
    cards = pd.read_parquet(
        flat._checked_file(cards_path, ancestor["source_pins"][str(cards_path)], pins),
        columns=upper.CARD_COLS,
        filters=[("race_date", ">=", "2021-01-01"), ("race_date", "<", "2022-01-01")],
    )
    cards = upper._input_card(patched, cards)
    release_path = upper.opponent.release_path(c.ROOT)
    release = flat.production._doc(release_path, "release_sha", pins)
    day = date.fromisoformat(patched.race_date.max()) - timedelta(days=7)
    file = release_path.with_name("rating-ledger.parquet")
    ratings = pd.read_parquet(
        flat._checked_file(file, release["files"][file.name], pins),
        filters=[("race_date", "<=", day.isoformat())],
    )
    trip_data, _, _ = upper._incident_archive(pins, upper.ANALOGUE_START, day)
    history = upper.incident.prior._ledger(trip_data)
    profiles = upper.opponent.research._project(cards, ratings)
    coefficients = {
        stage: np.asarray(reg["parameters"], dtype=float)
        for stage, reg in stock["coefficient_fits"].items()
    }
    output = physical.copy()
    fallbacks = {}
    proof = {}
    for arm in (*ARMS, WITNESS):
        stages, fallbacks[arm] = upper._apply(
            coefficients, cards, bank, profiles, history, arm
        )
        altered, known = upper._apply(
            coefficients,
            cards.assign(**parent.ODDS_PROBES),
            bank,
            profiles,
            history,
            arm,
        )
        c.require(
            known == fallbacks[arm] == stock["fallback_fields"],
            "DIRT_CONN_SUPPORT_CORRECTION_FALLBACK",
        )
        for name, values in stages.items():
            np.testing.assert_array_equal(values, altered[name])
            if arm == WITNESS:
                np.testing.assert_array_equal(
                    values, witness[lower.columns(name, corrected)].to_numpy()
                )
                proof[name] = True
        if arm in ARMS:
            output[[f"{arm}_{head}" for head in HEADS]] = stages["v13"]
    return output, proof


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    plan, train, held, ledger, witness, stock, control, changed, config, pins = (
        _context(store)
    )
    cutoff_checks = _proof(held, ledger)
    train, held = (
        project(peer._project_verified(rows), ledger) for rows in (train, held)
    )
    parts, folds = [], {}
    for window in plan["training_folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            train, "flat", window, config, train.race_date.max()
        )
        models = {
            arm: peer._fit_components(learn, tune, spec, anchor, pins)
            for arm, spec in zip(ARMS, (control, changed), strict=True)
        }
        row = fitting._rows_for_fold(held, window)
        predicted = peer._predict(row, models)
        mutated = row.assign(
            **parent.ODDS_PROBES, **dict.fromkeys(source.ROLES, "unused-as-model-input")
        )
        pd.testing.assert_frame_equal(
            predicted, peer._predict(mutated, models), check_exact=True
        )
        parts.append(predicted)
        folds[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "races": int(row.race_id.nunique()),
            "actual_two_arm_tree_fits": 4,
            "models": {
                arm: parent._weights_files(
                    store,
                    stamp,
                    arm,
                    {role: ([model], spec) for role, (model, spec) in own.items()},
                )
                for arm, own in models.items()
            },
        }
        print(stamp, folds[stamp]["races"], "true v20 halfyear paired fits", flush=True)
    raw = flat._order(pd.concat(parts, ignore_index=True))
    after, graph_witness = _correct(raw, stock, witness, pins)

    def score(group):
        return fitting.measure(group, reference=CONTROL, arms=ARMS)

    files = {
        name: c.file_sha(store.write_parquet(name, tape))
        for name, tape in (("raw.parquet", raw), ("corrected.parquet", after))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "2021_scores": {"raw": score(raw), "corrected": score(after)},
                "scores_by_fold": {
                    stage: {
                        period: score(panel.loc[scope])
                        for period, scope in (
                            ("Jan", panel.race_date.lt("2021-07-01")),
                            ("Jul", panel.race_date.ge("2021-07-01")),
                        )
                    }
                    for stage, panel in (("raw", raw), ("corrected", after))
                },
                "frozen_v19_correction_graph_AA_witness": graph_witness,
                "forecast_cutoff_and_quote_mutation_exact": cutoff_checks,
                "quote_mutation_bitwise": True,
                "direct_ids_used_for_join_only": True,
                "saved_morning_evidence": False,
                "not_a_historical_binary_claim": True,
                "fold_receipts": folds,
                "source_pins": pins,
                "files": files,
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
