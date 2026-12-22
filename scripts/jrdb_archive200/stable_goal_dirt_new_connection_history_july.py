"""Fit the approved July connection-history variant using signed causal sources."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history as trial
from . import stable_goal_dirt_new_connection_history_native as native
from . import stable_goal_dirt_new_peer_noids_july as v19


c, flat, peer, train, margin = v19.c, v19.flat, v19.peer, v19.train, v19.margin
OUT = trial.OUT.with_name("stable-goal-dirt-new-connection-history-july-20261205-v2")
STEP = v19.incumbent.STEP
RECIPE = "dirt-v19-peer-role-residuals-v1"
COMPONENTS = v19.COMPONENTS
HISTORY_FILES = ("historical-base.parquet", "historical-base.json")
NEW = list(trial.FEATURES.values())


def _check(report, name, count):
    stage = report["paired_annual_results"][name]
    changes = stage["arms"][trial.CHALLENGER]["delta"]
    c.require(
        stage["races"] == count
        and stage["against"] == trial.CONTROL
        and len(changes) == 3
        and max(changes.values()) < 0,
        "DIRT_CONN_HIST_JULY_FIXED_ANNUAL_GATE",
    )


def _context(store):
    read = flat.production._doc
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            trial,
            native,
            native.publisher,
            v19,
            v19.incumbent,
            train,
            margin,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    qualified = read(trial.OUT / "registration.json", "registration_sha", pins)
    result = read(trial.OUT / "report.json", "report_sha", pins)
    native_proof = read(native.OUT / "report.json", "report_sha", pins)
    older = read(v19.OUT / "registration.json", "registration_sha", pins)
    reference = read(v19.OUT / "report.json", "report_sha", pins)
    c.require(
        result["registration_sha"] == qualified["registration_sha"]
        and qualified["control_release_foundation_sha"] == reference["report_sha"]
        and older["registration_sha"] == reference["registration_sha"]
        and result["live_comparator_refit_bitwise"]
        and result["v19_corrected_parity_bitwise"]
        and not any(result["graph_witness"].values())
        and not result["saved_morning_evidence_used"]
        and native_proof["same_day_odds_do_not_change_features"]
        and not native_proof["target_results_read"]
        and not native_proof["stored_forecast_scores_read"],
        "DIRT_CONN_HIST_JULY_SOURCE_CONTRACT",
    )
    for name in ("raw", "corrected"):
        _check(result, name, len(qualified["holdout_races"]))
    c.require(
        all(
            card["edition_overlap"]["reference_residual_changed"] == 0
            and card["edition_overlap"]["pre_race_only_rows"] == 0
            and card["edition_overlap"]["archived_only_rows"] == 0
            for card in native_proof["daily_receipts_after_signed_archive"].values()
            if "edition_overlap" in card
        ),
        "DIRT_CONN_HIST_JULY_REFERENCE_EDITION_PARITY",
    )
    for base_path, files in (
        (v19.OUT, reference["files"]),
        (trial.OUT, result["files"]),
        (native.OUT, native_proof["files"]),
    ):
        for name, expected in files.items():
            flat._checked_file(base_path / name, expected, pins)
    config = train.policy()
    period = train.period(STEP, config)
    base = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    current = {
        **base,
        "numeric": [*base["numeric"], *peer.FEATURES],
        "categorical": [col for col in base["categorical"] if col not in trial.ROLES],
    }
    challenger = {**current, "numeric": [*current["numeric"], *NEW]}
    expected = challenger["numeric"] + challenger["categorical"]
    c.require(
        older["period"] == period
        and older["predictor_order"] == current["numeric"] + current["categorical"]
        and set([*trial.ROLES, *peer.parent.ODDS_PROBES]).isdisjoint(expected),
        "DIRT_CONN_HIST_JULY_FEATURE_LAYOUT",
    )
    registration = c.seal(
        {
            "recipe": RECIPE,
            "period": period,
            "predictor_order": expected,
            "reference_july_report_sha": reference["report_sha"],
            "frozen_2023_report_sha": result["report_sha"],
            "actual_source_audit_sha": native_proof["report_sha"],
            "expected_fit_days": older["training"],
            "expected_calibration_days": older["calibration"],
            "history_recipe": qualified["recipe"],
            "historical_reference_policy": "Keep the signed historical KYI projected reference from the long archive. For later completed race dates use a verified direct JRDB KYI and BAC edition acquired before the current target cutoff and actual formal SED, capped by D−7. A proved pre-start edition is additional provenance; where both editions were available in the signed real-card audit their normalized residual rows were bitwise identical. No same-day JRA odds, saved score, or unverified forward result is used.",
            "actual_source_limit": "Nov14 and Nov15 have retrospective authenticated reference editions before the target cutoff without proved pre-start editions. The precise effect of withholding these two dates is quantified on the same unlabeled Dec5 card. Basic rank-only SED do not generate a signal.",
            "new_numeric_features": NEW,
            "direct_connection_id_predictors": False,
            "no_same_day_jra_odds": True,
            "saved_morning_score_used": False,
            "initial_packaging_registration_sha": "d05e39cc0418bb0c035fbecd0053c8620dfc3d6f79f71fa8481e3f061f7b7fdc",
            "initial_packaging_diagnostic_sha": "572434d8bdb145a480b43eadd17d287d9500cf5c32028cf7e2cad5c9eee80394",
            "packaging_repair": "Verify exact date/key/identity values regardless of equivalent parquet string dtype and require exact numeric residuals. No change to the registered candidate, target-corrected annual evidence, date, or data sources.",
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    return registration, config, base, current, challenger, native_proof, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _fit_history(period, pins):
    read = flat.production._doc
    last = period["results_through"]
    final_year = int(last[:4])
    manifest = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    source = flat.refinement.RELEASE / "form.parquet"
    verified = read(source.with_name("manifest.json"), "release_sha", pins)
    rows = pd.read_parquet(
        flat._checked_file(source, verified["files"][source.name], pins),
        columns=[
            *trial.KEYS,
            *trial.ROLES,
            "track_code",
            "finish_order",
            "abnormal_code",
        ],
        filters=[
            ("race_date", ">=", f"{trial.FIRST_HISTORY}-01-01"),
            ("race_date", "<=", last),
            ("track_code", "=", 2),
        ],
    )
    with patch.object(trial, "LAST_HISTORY", final_year):
        aggregate, proof = trial._archive(rows, manifest, pins)
    c.require(
        aggregate.race_date.max() <= last,
        "DIRT_CONN_HIST_JULY_NO_FUTURE_TRAINING_HISTORY",
    )
    return aggregate, proof


def _pack_history(store, audit, pins):
    name = "labeled-prior-history-reconstruction-kernel.parquet"
    source = flat._checked_file(native.OUT / name, audit["files"][name], pins)
    old = audit["archive"]
    latest = old["archive_advertised_end"]
    ledger = pd.read_parquet(source, filters=[("race_date", "<=", latest)])
    c.require(
        len(ledger) == old["retrospective_runners"]
        and ledger.race_id.nunique() == old["complete_retrospective_races"]
        and not ledger.duplicated(trial.KEYS).any(),
        "DIRT_CONN_HIST_PACKAGED_ARCHIVE_COUNT",
    )
    path = store.write_parquet(HISTORY_FILES[0], ledger)
    document = store.write_json(
        HISTORY_FILES[1],
        c.seal(
            {
                "input_audit_sha": audit["report_sha"],
                "data_sha": c.file_sha(path),
                "earliest_target_date": audit["forecast_day"],
                "original_audit_cutoff": audit["forecast_cutoff"],
                "archived_source_provenance": old,
            },
            "history_base_sha",
        ),
    )
    return {fil.name: c.file_sha(fil) for fil in (path, document)}


def history_for(day, cutoff, *, bundle=OUT, history_receipts=None):
    """Build the 365-day connection ledger used by the label-free runtime loader."""
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(native.publisher.serving.JST).date() == day,
        "DIRT_CONN_HIST_RUNTIME_CUTOFF",
    )
    bundle = Path(bundle)
    receipt = flat.production._doc(bundle / HISTORY_FILES[1], "history_base_sha", {})
    last = date.fromisoformat(
        receipt["archived_source_provenance"]["archive_advertised_end"]
    )
    limit = (day - timedelta(days=trial.LAG)).isoformat()
    start = (day - timedelta(days=trial.LAG + trial.WIDTH - 1)).isoformat()
    c.require(
        day.isoformat() >= receipt["earliest_target_date"]
        and cutoff >= datetime.fromisoformat(receipt["original_audit_cutoff"]),
        "DIRT_CONN_HIST_PACKAGED_HISTORY_CUTOFF",
    )
    frozen = flat._checked_file(bundle / HISTORY_FILES[0], receipt["data_sha"], {})
    archive = pd.read_parquet(
        frozen, filters=[("race_date", ">=", start), ("race_date", "<=", limit)]
    )
    editions, formal = native._edition_days(day, cutoff, last)
    expected = {
        ref["data_date"]: ref["member_sha256"]
        for ref in (history_receipts or ())
        if ref.get("kind") == "SED"
        and ref.get("history_role")
        not in {"verified_archive_rank_only", "verified_recent_rank_only"}
        and ref["data_date"] > last.isoformat()
    }
    ledger, fallback, sources = [archive], [archive], {}
    for old_day, group in editions.items():
        now = native._ready(group, cutoff)
        starting = native._ready(group, native.publisher.morning_cutoff(old_day))
        sealed = formal.get(old_day)
        if sealed is not None and native.CARD_KINDS <= now.keys():
            if history_receipts is not None:
                c.require(
                    expected.get(old_day.isoformat())
                    == native.publisher.morning.reference(sealed)["member_sha256"],
                    "DIRT_CONN_HIST_RUNTIME_SOURCE_DISAGREES_WITH_PUBLISHER",
                )
            daily, refs = native._edition_ledger(old_day, now, sealed)
            ledger.append(daily)
            sources[old_day.isoformat()] = refs
            if native.CARD_KINDS <= starting.keys():
                pure, _ = native._edition_ledger(old_day, starting, sealed)
                fallback.append(pure)
    chosen, strict = [
        flat._order(pd.concat(x, ignore_index=True)) for x in (ledger, fallback)
    ]
    for past in (chosen, strict):
        c.require(
            (past.race_date.between(start, limit)).all()
            and not past.duplicated(trial.KEYS).any(),
            "DIRT_CONN_HIST_RUNTIME_PAST_ROSTER",
        )
    return (
        chosen,
        strict,
        c.seal(
            {
                "date": day.isoformat(),
                "cutoff": cutoff.isoformat(),
                "history_min_date": start,
                "history_max_date": limit,
                "archive": receipt["archived_source_provenance"],
                "packaged_history_sha": receipt["history_base_sha"],
                "current_sources": sources,
                "reference_edition_can_be_retrospective_but_available_before_target": True,
            },
            "history_sha",
        ),
    )


def load(bundle):
    bundle, read = Path(bundle), flat.production._doc
    reg = read(bundle / "registration.json", "registration_sha", {})
    doc = read(bundle / "report.json", "report_sha", {})
    c.require(
        reg["registration_sha"] == doc["registration_sha"]
        and reg["recipe"] == RECIPE
        and reg["new_numeric_features"] == NEW
        and set(trial.ROLES).isdisjoint(reg["predictor_order"])
        and doc["v19_july_tree_bytes_equal"] is True
        and doc["target_card_native_projection"]["same_day_odds_invariant"] is True
        and set(doc["files"]) == COMPONENTS
        and set(doc["history_files"]) == set(HISTORY_FILES)
        and not doc["serving_activation"],
        "DIRT_CONN_HIST_JULY_BUNDLE",
    )
    for name, expected in doc["history_files"].items():
        flat._checked_file(bundle / name, expected, {})
    models = {}
    for role in margin.COMPONENTS:
        left, right = [
            flat._checked_file(bundle / n, doc["files"][n], {})
            for n in (f"{role}/model.txt", f"{role}/model-inputs.json")
        ]
        model = lgb.Booster(model_file=str(left))
        layout = c.read(right)
        c.require(
            model.feature_name()
            == reg["predictor_order"]
            == layout["numeric"] + layout["categorical"]
            and model.current_iteration() == 82,
            "DIRT_CONN_HIST_JULY_TREE_SCHEMA",
        )
        models[role] = (model, layout)
    return models, reg


def predict(rows, bundle, *, history, loaded=None):
    """Predict from a complete native dirt card and a verified prior history receipt."""
    models, reg = load(bundle) if loaded is None else loaded
    ledger, proof = history
    receipt = c.sealed(proof, "history_sha")
    c.require(
        rows.race_date.eq(receipt["date"]).all()
        and not set(trial.KEYS).difference(ledger)
        and ledger.race_date.between(
            receipt["history_min_date"], receipt["history_max_date"]
        ).all()
        and {"residual", *trial.ROLES} <= set(ledger),
        "DIRT_CONN_HIST_RUNTIME_RECEIPT_SCOPE",
    )
    cards = rows.drop(columns=NEW, errors="ignore")
    proba = trial.project(cards, ledger)
    return margin._predict_blend(v19.incumbent._runtime_rows(proba, reg), models, 2)


def _probe(bundle, reg, models, audit, pins):
    read = flat.production._doc
    filename = "unlabeled-native-dirt-cards.parquet"
    rows = pd.read_parquet(
        flat._checked_file(native.OUT / filename, audit["files"][filename], pins)
    )
    date_ = date.fromisoformat(audit["forecast_day"])
    cutoff = datetime.fromisoformat(audit["forecast_cutoff"])
    chosen, cautious, receipt = history_for(
        date_, cutoff, bundle=bundle, history_receipts=audit["serving_history_proof"]
    )
    for name, tape in (
        ("labeled-prior-history-reconstruction-kernel.parquet", chosen),
        ("labeled-prior-history-pre-race-kernel.parquet", cautious),
    ):
        original = read(native.OUT / "report.json", "report_sha", pins)
        proof = pd.read_parquet(
            flat._checked_file(native.OUT / name, original["files"][name], pins)
        )
        identity = [*trial.KEYS, *trial.ROLES]
        pd.testing.assert_frame_equal(
            proof[identity], tape[identity], check_dtype=False, check_exact=True
        )
        np.testing.assert_array_equal(
            proof.residual.to_numpy(), tape.residual.to_numpy()
        )
    prepared = (models, reg)
    both = predict(rows, OUT, history=(chosen, receipt), loaded=prepared)
    withheld = predict(rows, OUT, history=(cautious, receipt), loaded=prepared)
    pd.testing.assert_frame_equal(
        both[trial.KEYS], withheld[trial.KEYS], check_exact=True
    )
    altered = rows.assign(**peer.parent.ODDS_PROBES, kijun_odds=9999, finish_order=999)
    same = predict(altered, OUT, history=(chosen, receipt), loaded=prepared)
    pd.testing.assert_frame_equal(both, same, check_exact=True)
    controls = v19.predict(rows, v19.OUT)
    pd.testing.assert_frame_equal(
        both[trial.KEYS], controls[trial.KEYS], check_exact=True
    )
    c.require(
        not set(trial.LABELS).intersection(rows.columns),
        "DIRT_CONN_HIST_JULY_REAL_CARD_LABELS",
    )
    difference = both[trial.HEADS].to_numpy() - withheld[trial.HEADS].to_numpy()
    return {
        "date": date_.isoformat(),
        "races": int(both.race_id.nunique()),
        "runners": len(both),
        "used_actual_unlabeled_native_card": True,
        "same_day_odds_invariant": True,
        "archived_vs_pre_start_only_max_probability_change": float(
            np.abs(difference).max()
        ),
        "archived_vs_pre_start_only_mean_probability_change_by_head": dict(
            zip(trial.HEADS, np.abs(difference).mean(axis=0).tolist(), strict=True)
        ),
        "archived_vs_pre_start_only_runners_with_any_change": int(
            np.any(difference != 0, axis=1).sum()
        ),
        "generated_history_receipt": receipt,
        "production_changed": False,
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    reg, config, base, old, new, audit, pins = _context(store)
    rows, complete_through, _ = v19.incumbent._training_rows(reg["period"], base, pins)
    learn, tune = train._split(rows, "flat", reg["period"], config, complete_through)
    c.require(
        v19.incumbent.evidence.lower._counts(learn) == reg["expected_fit_days"]
        and v19.incumbent.evidence.lower._counts(tune)
        == reg["expected_calibration_days"],
        "DIRT_CONN_HIST_JULY_V19_TRAINING_ROSTER",
    )
    learn, tune = peer._project_verified(learn), peer._project_verified(tune)
    verification = peer._fit_components(learn, tune, old, STEP, pins)
    for key, (model, layout) in verification.items():
        winner = v19.OUT / key
        c.require(
            model.model_to_string().encode()
            == winner.joinpath("model.txt").read_bytes()
            and canonical_json(layout) + b"\n"
            == winner.joinpath("model-inputs.json").read_bytes(),
            f"DIRT_CONN_HIST_JULY_V19_TRAINING_PARITY: {key}",
        )
    print("Both July v19 components reproduced byte-for-byte", flush=True)
    ledger, examined = _fit_history(reg["period"], pins)
    candidate = peer._fit_components(
        trial.project(learn, ledger), trial.project(tune, ledger), new, STEP, pins
    )
    history_files = _pack_history(store, audit, pins)
    files = {}
    for key, (model, layout) in candidate.items():
        final = store.write_bytes(f"{key}/model.txt", model.model_to_string().encode())
        spec = store.write_json(f"{key}/model-inputs.json", layout)
        files.update(
            {
                str(path.relative_to(store.root)): c.file_sha(path)
                for path in (final, spec)
            }
        )
    result = _probe(store.root, reg, candidate, audit, pins)
    out = store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "files": files,
                "history_files": history_files,
                "v19_july_tree_bytes_equal": True,
                "2023_evidence_sha": reg["frozen_2023_report_sha"],
                "training_ledger_by_year": examined,
                "target_card_native_projection": result,
                "unlabeled_no_saved_morning_scores": True,
                "serving_activation": False,
                "sources": pins,
            },
            "report_sha",
        ),
    )
    load(store.root)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "fit": fit}[args.action](args.output), flush=True)
