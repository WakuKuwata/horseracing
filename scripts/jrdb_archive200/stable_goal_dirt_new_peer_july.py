"""Fit, verify, and load the dated dirt peer-composition candidate bundle."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_production_training as margin50
from . import stable_goal_dirt_new_early_full_correction as evidence
from . import stable_goal_dirt_new_peer_composition as peer


c, flat, train = peer.c, peer.flat, peer.parent.train
STEP = date(2026, 7, 1)
OUT = peer.OUT.with_name("stable-goal-dirt-new-peer-july-20261205-v1")
BASE = train.OUTPUT / STEP.isoformat() / "dirt-finish-margin-blend-v1"
COMPONENTS = {
    f"{arm}/{filename}"
    for arm in margin50.COMPONENTS
    for filename in ("model.txt", "model-inputs.json")
}


def _training_rows(rules, contract, pins):
    read = flat.production._doc
    registration = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    feature_path = flat.SOURCE / "features.parquet"
    table = flat._checked_file(
        feature_path, registration["sources"][str(feature_path)], pins
    )
    history_path = flat.refinement.RELEASE / "form.parquet"
    history = read(history_path.with_name("manifest.json"), "release_sha", pins)
    form = pd.read_parquet(
        flat._checked_file(history_path, history["files"][history_path.name], pins),
        columns=flat.production.engine.HISTORY_COLUMNS,
        filters=[("race_date", "<=", rules["results_through"])],
    )
    predictors = [
        name
        for name in contract["numeric"] + contract["categorical"]
        if name not in flat.CLOCK
    ]
    fields = list(
        dict.fromkeys([*flat.KEYS, *flat.clock.CARD, *predictors, "finish_order"])
    )
    rows = flat._order(pd.read_parquet(table, columns=fields))
    archive_through = rows.race_date.max()
    relevant = rows.loc[rows.race_date.le(rules["results_through"])].reset_index(
        drop=True
    )
    projected = relevant.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(relevant, form).T, strict=True))
    )
    return projected, archive_through, history["release_sha"]


def _context(store):
    read = flat.production._doc
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (peer, margin50, evidence, flat, train)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    approved = read(peer.OUT / "registration.json", "registration_sha", pins)
    review = read(evidence.OUT / "registration.json", "registration_sha", pins)
    tested = read(evidence.OUT / "report.json", "report_sha", pins)
    reference_plan = read(BASE / "registration.json", "registration_sha", pins)
    reference_fit = read(BASE / "report.json", "report_sha", pins)
    config = train.policy()
    rules = train.period(STEP, config)
    contract = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    c.require(
        approved["fixed_columns"] == list(peer.FEATURES)
        and approved["candidate_blind_window"] == review["locked_primary"]
        and review["registration_sha"] == tested["registration_sha"]
        and not tested["saved_morning_used"]
        and tested["same_day_odds_mutation_bitwise"]
        and reference_plan["registration_sha"] == reference_fit["registration_sha"]
        and reference_plan["period"] == rules
        and reference_plan["contract"] == contract
        and reference_plan["policy"] == margin50.policy()
        and reference_fit["status"] == "training_recipe_adopted"
        and set(reference_fit["files"]) == COMPONENTS,
        "DIRT_PEER_JULY_APPROVAL_INPUT",
    )
    for stage in ("raw", "v13"):
        pooled = tested["stage_scores"]["pooled"][stage]
        changes = pooled["arms"][peer.CANDIDATE]["delta"]
        c.require(
            pooled["races"] == 3113 and len(changes) == 3 and max(changes.values()) < 0,
            "DIRT_PEER_JULY_POOLED_ARCHIVE_CRITERION",
        )
    for file, expected in reference_fit["files"].items():
        flat._checked_file(BASE / file, expected, pins)
    rows, through, formal_review = _training_rows(rules, contract, pins)
    learn, tune = train._split(rows, "flat", rules, config, through)
    c.require(
        learn.race_date.max() == reference_plan["training_through"]
        and tune.race_date.max() == reference_plan["calibration_through"],
        "DIRT_PEER_JULY_REFERENCE_BOUNDARIES",
    )
    full = {**contract, "numeric": [*contract["numeric"], *peer.FEATURES]}
    predictors = set(full["numeric"] + full["categorical"])
    c.require(
        set(peer.FEATURES).isdisjoint(contract["numeric"] + contract["categorical"])
        and predictors.isdisjoint(
            (*peer.LABELS, *peer.parent.margin.TEACHER, *peer.parent.ODDS_PROBES)
        )
        and {"track_code", "age", "sex_code"} <= set(rows),
        "DIRT_PEER_JULY_PREDICTOR_CONTRACT",
    )
    reg = c.seal(
        {
            "recipe": "dirt-peer-composition-with-margin50-v1",
            "period": rules,
            "training_population": "all flat; seven peer features are only projected on dirt",
            "history_release_sha": formal_review,
            "training": evidence.lower._counts(learn),
            "calibration": evidence.lower._counts(tune),
            "archive_validation_report_sha": tested["report_sha"],
            "frozen_peer_registration_sha": approved["registration_sha"],
            "margin50_reference_fit_sha": reference_fit["report_sha"],
            "margin50_weights": margin50.WEIGHTS,
            "same_day_win_or_place_odds_used": False,
            "saved_morning_used": False,
            "predictor_order": full["numeric"] + full["categorical"],
            "origins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg, learn, tune, contract, full, reference_fit, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _runtime_rows(rows, reg):
    bounds = reg["period"]
    required = set(reg["predictor_order"]) - set(peer.FEATURES)
    c.require(
        not rows.empty
        and required <= set(rows)
        and set([*peer.KEYS, "track_code", "age", "sex_code", "field_size"])
        <= set(rows)
        and rows.race_date.ge(bounds["anchor"]).all()
        and rows.race_date.lt(bounds["next_anchor"]).all()
        and rows.track_code.eq(2).all()
        and not rows.duplicated(peer.KEYS).any(),
        "DIRT_PEER_JULY_INFERENCE_SCOPE",
    )
    accepted = sorted(
        required | set([*peer.KEYS, "track_code", "age", "sex_code", "field_size"])
    )
    cards = flat._order(rows[accepted])
    c.require(
        not set(peer.FEATURES).intersection(cards),
        "DIRT_PEER_JULY_CALCULATED_FEATURE_COLLISION",
    )
    return flat._join(cards, peer.project(cards), peer.FEATURES)


def load(bundle):
    bundle = Path(bundle)
    read = flat.production._doc
    reg = read(bundle / "registration.json", "registration_sha", {})
    report = read(bundle / "report.json", "report_sha", {})
    c.require(
        reg["registration_sha"] == report["registration_sha"]
        and reg["recipe"] == "dirt-peer-composition-with-margin50-v1"
        and reg["margin50_weights"] == margin50.WEIGHTS
        and reg["same_day_win_or_place_odds_used"] is False
        and set(report["files"]) == COMPONENTS
        and report["serving_activation"] is False
        and report["production_margin50_training_bitwise"] is True
        and report["label_free_runtime_parity"] is True,
        "DIRT_PEER_JULY_BUNDLE_CONTRACT",
    )
    models = {}
    for arm in margin50.COMPONENTS:
        paths = {
            name: flat._checked_file(
                bundle / arm / name, report["files"][f"{arm}/{name}"], {}
            )
            for name in ("model.txt", "model-inputs.json")
        }
        model = lgb.Booster(model_file=str(paths["model.txt"]))
        spec = c.read(paths["model-inputs.json"])
        c.require(
            model.feature_name()
            == reg["predictor_order"]
            == spec["numeric"] + spec["categorical"]
            and model.current_iteration() == 82,
            "DIRT_PEER_JULY_COMPONENT_LAYOUT",
        )
        models[arm] = model, spec
    return models, reg


def predict(rows, bundle, *, loaded=None):
    """Compute raw dirt marginals from the current already-built v17 card features."""
    models, reg = load(bundle) if loaded is None else loaded
    return margin50._predict_blend(_runtime_rows(rows, reg), models, 2)


def _probes(reg, contract, models, old_models, pins):
    read = flat.production._doc
    source = read(peer.fitting.OUT / "inputs.json", "inputs_sha", pins)
    path = peer.fitting.OUT / "dirt_archive_full.parquet"
    try_dates = pd.read_parquet(
        flat._checked_file(path, source["files"][path.name], pins),
        filters=[("race_date", ">=", STEP.isoformat())],
        columns=list(
            dict.fromkeys(
                [
                    *peer.KEYS,
                    *contract["numeric"],
                    *contract["categorical"],
                    *peer.LABELS,
                    "field_size",
                    "track_code",
                    "age",
                    "sex_code",
                ]
            )
        ),
    )
    c.require(not try_dates.empty, "DIRT_PEER_JULY_ARCHIVE_RUNTIME_PROBE_EMPTY")
    dates = sorted(set(try_dates.race_date))
    selected = flat._order(
        try_dates.loc[try_dates.race_date.isin([dates[0], dates[-1]])]
    )
    label_free = selected.drop(columns=peer.LABELS)
    warmed = _runtime_rows(label_free, reg)
    live = margin50._predict_blend(warmed, models, 2)
    for cards in (
        selected,
        selected.assign(**dict.fromkeys(peer.LABELS, -1000), **peer.parent.ODDS_PROBES),
    ):
        pd.testing.assert_frame_equal(
            live,
            margin50._predict_blend(_runtime_rows(cards, reg), models, 2),
            check_exact=True,
        )
    incumb = margin50._predict_blend(label_free, old_models, 2)
    pd.testing.assert_frame_equal(incumb[peer.KEYS], live[peer.KEYS], check_exact=True)
    c.require(
        (incumb[peer.HEADS].to_numpy() != live[peer.HEADS].to_numpy()).any(),
        "DIRT_PEER_JULY_NO_CANDIDATE_CHANGE",
    )
    return {
        "races": int(live.race_id.nunique()),
        "runners": len(live),
        "dates": sorted(set(live.race_date)),
        "probability_pair_evaluated_with_outcomes": False,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    reg, learn, tune, current_spec, spec, current_fit, pins = _context(store)
    old = peer._fit_components(learn, tune, current_spec, STEP, pins)
    for arm, (model, inputs) in old.items():
        c.require(
            model.model_to_string().encode() == (BASE / arm / "model.txt").read_bytes()
            and canonical_json(inputs) + b"\n"
            == (BASE / arm / "model-inputs.json").read_bytes(),
            f"DIRT_PEER_JULY_MARGIN50_REPRODUCTION: {arm}",
        )
    print("July margin50 comparator reproduced byte-for-byte", flush=True)
    models = peer._fit_components(
        peer._project_verified(learn), peer._project_verified(tune), spec, STEP, pins
    )
    checks = _probes(reg, current_spec, models, old, pins)
    files = {}
    for arm, (model, inputs) in models.items():
        for path in (
            store.write_bytes(f"{arm}/model.txt", model.model_to_string().encode()),
            store.write_json(f"{arm}/model-inputs.json", inputs),
        ):
            files[str(path.relative_to(store.root))] = c.file_sha(path)
    report = store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "files": files,
                "production_margin50_training_bitwise": True,
                "production_margin50_version": current_fit["report_sha"],
                "label_free_runtime_parity": True,
                "same_day_odds_mutation_bitwise": True,
                "archive_only_inference_probe": checks,
                "serving_activation": False,
                "sources": pins,
            },
            "report_sha",
        ),
    )
    load(store.root)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "run": run}[args.action](args.output), flush=True)
