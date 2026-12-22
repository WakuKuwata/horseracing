"""Stage the qualifying dirt v20 UKC-age candidate for the July period."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v20_ukc_age as proof_trial
from . import stable_goal_dirt_new_connection_history_july as incumbent
from . import stable_goal_turf_ukc_birth_age as ukc


c, flat, peer, train, margin = (
    incumbent.c,
    incumbent.flat,
    incumbent.peer,
    incumbent.train,
    incumbent.margin,
)
ROOT, INFERENCE = c.ROOT, incumbent.native
publisher = INFERENCE.publisher
KEYS, HEADS = peer.KEYS, peer.HEADS
AGE = ukc.AGE
OUT = incumbent.OUT.with_name("stable-goal-dirt-new-ukc-age-july-20261205-v1")
RECIPE = "dirt-v20-with-ukc-actual-peer-age-v1"
COMPONENTS = incumbent.COMPONENTS
HISTORY_FILES = incumbent.HISTORY_FILES
PROOF = "technical-source-proof.json"
TECH_DAY = date(2026, 12, 5)


def _native_age(rows, ukc_member, cutoff):
    day = ukc_member.day
    c.require(
        ukc_member.kind == "UKC"
        and ukc_member.variant == "morning"
        and cutoff.utcoffset() is not None
        and cutoff.astimezone(publisher.serving.JST).date() == day
        and publisher.morning.available(ukc_member) <= cutoff
        and not rows.empty
        and rows.race_date.eq(day.isoformat()).all()
        and rows.track_code.eq(2).all()
        and not rows.duplicated(KEYS).any(),
        "DIRT_UKC_V21_ORIGINAL_NATIVE_CARD",
    )
    births, notes = ukc._births(ukc_member, set(rows.horse_id))
    inputs = rows.drop(columns=list(AGE), errors="ignore")
    projected = ukc._features(inputs, inputs.horse_id.map(births))
    return projected, births, dict(notes)


def _native_program(day, cutoff, originals):
    files = tuple(
        publisher.ApprovedRaw(
            kind,
            f"{kind}{day:%y%m%d}.txt",
            originals[kind].raw,
            publisher.morning.reference(originals[kind])["member_sha256"],
        )
        for kind in sorted(publisher.morning.KINDS)
    )
    programs = publisher._prepare(publisher.NativeEntryBundle(day, files), day)
    clock = publisher.serving.JST
    posts = {
        race_id: datetime.combine(day, spec.post_time, clock)
        for race_id, (spec, _) in programs.items()
    }
    births = {
        (rid, hid, entry.horse_number): horse.birth_date
        for rid, (card, runners) in programs.items()
        if card.track_code == 2
        for entry, horse, hid, _, _ in runners
        if not entry.cancelled
    }
    rows, _ = publisher._forecast_rows(day, originals, cutoff, posts, cutoff, (2,))
    row_keys = list(
        rows[["race_id", "horse_id", "horse_number"]].itertuples(index=False, name=None)
    )
    c.require(
        len(births) == len(row_keys) and set(row_keys) == set(births),
        "DIRT_UKC_NATIVE_PHYSICAL_ROSTER",
    )
    return flat._order(rows), births


def _prior_compare(day, cutoff, births, pins):
    inventory, proof = ukc.LD._inventory(
        ROOT, day - timedelta(days=90), day - timedelta(days=7)
    )
    index = ROOT / proof["path"]
    flat._checked_file(index, proof["sha256"], pins)
    flat._checked_file(
        index.with_name("qualification.final.json"), proof["qualification_sha256"], pins
    )
    dates = [
        (historic, present)
        for historic, entry in sorted(inventory.items(), reverse=True)
        if (present := ukc.LD._single(entry, "UKC")) is not None
        and datetime.fromisoformat(present["fetched_at"]) <= cutoff
    ][:8]
    archive, members = defaultdict(set), []
    for historic, item in dates:
        member = ukc.LD._member(ROOT, item, historic)
        dated, raw = ukc._births(member, set(births))
        pins[str(item["path"])] = item["sha256"]
        for horse, dt in dated.items():
            archive[horse].add(dt)
        members.append(
            {
                "date": historic.isoformat(),
                "sha256": item["sha256"],
                "matched_birth_dates": len(dated),
                "decode_counts": dict(raw),
            }
        )
    shared = set(births).intersection(archive)
    disagreements = {
        horse: {
            "current": births[horse].isoformat(),
            "signed_earlier_dates": sorted(d.isoformat() for d in archive[horse]),
        }
        for horse in sorted(shared)
        if archive[horse] != {births[horse]}
    }
    return {
        "method": "Eight latest qualifying actual archived UKC editions. Compare independent birth dates of shared horse IDs to the actual target-date pre-race original. This does not prove the date that older archival records were received on their own race days.",
        "checked_older_editions": members,
        "overlapping_horses": len(shared),
        "target_horses_without_overlap": len(births) - len(shared),
        "disagreements": disagreements,
    }


def technical(output):
    store = ArtifactStore(output.resolve())
    cutoff = publisher.morning_cutoff(TECH_DAY)
    originals = INFERENCE.collector._members(TECH_DAY, cutoff)
    card, decoded = _native_program(TECH_DAY, cutoff, originals)
    stage, births, notes = _native_age(card, originals["UKC"], cutoff)
    own = stage[["race_id", "horse_id", "horse_number"]].itertuples(
        index=False, name=None
    )
    independently = np.asarray(
        [(TECH_DAY - decoded[key]).days for key in own], dtype=float
    )
    np.testing.assert_array_equal(independently, stage[AGE[0]].to_numpy())
    grouped = (
        stage.assign(independent_age=independently)
        .groupby(["race_id", "age"], sort=False)
        .independent_age
    )
    count = grouped.transform("size").to_numpy()
    peers = grouped.transform("sum").to_numpy() - independently
    independent_advantage = independently - np.divide(
        peers, count - 1, out=np.full(len(stage), np.nan), where=count > 1
    )
    np.testing.assert_array_equal(stage[AGE[1]].to_numpy(), independent_advantage)
    quote, _, _ = _native_age(
        card.assign(**peer.parent.ODDS_PROBES), originals["UKC"], cutoff
    )
    pd.testing.assert_frame_equal(
        stage[[*KEYS, *AGE]], quote[[*KEYS, *AGE]], check_exact=True
    )
    reverse, _, _ = _native_age(card.iloc[::-1], originals["UKC"], cutoff)
    pd.testing.assert_frame_equal(
        flat._order(reverse)[[*KEYS, *AGE]],
        flat._order(stage)[[*KEYS, *AGE]],
        check_exact=True,
    )
    c.require(
        not set(peer.LABELS).intersection(stage.columns)
        and card.race_id.nunique() == 18,
        "DIRT_UKC_V21_REAL_LABEL_FREE_INPUT",
    )
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (ukc, publisher, INFERENCE)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    vintage = _prior_compare(TECH_DAY, cutoff, births, pins)
    path = store.write_parquet("native-ukc-features.parquet", stage[[*KEYS, *AGE]])
    proof = c.seal(
        {
            "actual_target_day": TECH_DAY.isoformat(),
            "forecast_cutoff": cutoff.isoformat(),
            "ukc_member": publisher.morning.reference(originals["UKC"]),
            "whole_dirt_races": int(stage.race_id.nunique()),
            "whole_dirt_runners": len(stage),
            "feature_support": {col: int(stage[col].notna().sum()) for col in AGE},
            "single_known_same_age_in_field": int((count == 1).sum()),
            "native_full_decoder_and_feature_formula_exact": True,
            "quote_and_row_order_mutation_exact": True,
            "native_decoding_counts": notes,
            "archival_vs_native_births": vintage,
            "no_target_results_or_stored_forecast_scores_read": True,
            "source_pins": pins,
            "tape_sha": c.file_sha(path),
            "production_changed": False,
        },
        "technical_sha",
    )
    return store.write_json(PROOF, proof)


def _context(store):
    read = flat.production._doc
    sources = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (ukc, proof_trial, incumbent, incumbent.trial, train, margin)
    }
    sources[str(Path(__file__).resolve())] = c.file_sha(__file__)
    tech = read(store.root / PROOF, "technical_sha", sources)
    flat._checked_file(
        store.root / "native-ukc-features.parquet", tech["tape_sha"], sources
    )
    base = read(incumbent.OUT / "registration.json", "registration_sha", sources)
    current = read(incumbent.OUT / "report.json", "report_sha", sources)
    trial = read(proof_trial.OUT / "registration.json", "registration_sha", sources)
    outcome = read(proof_trial.OUT / "report.json", "report_sha", sources)
    fixed = read(incumbent.trial.OUT / "report.json", "report_sha", sources)
    c.require(
        current["registration_sha"] == base["registration_sha"]
        and trial["registration_sha"] == outcome["registration_sha"]
        and trial["control_report_sha"]
        == fixed["report_sha"]
        == current["2023_evidence_sha"]
        and trial["new_predictors"] == list(AGE)
        and trial["confirmation_interval"] == ["2023-01-01", "2024-01-01"]
        and not trial["saved_morning_used"]
        and outcome["same_day_quote_mutation_bitwise"]
        and not outcome["saved_morning_used"]
        and not any(outcome["exact_stock_correction_parity"].values())
        and tech["native_full_decoder_and_feature_formula_exact"]
        and tech["feature_support"][AGE[0]] == tech["whole_dirt_runners"]
        and tech["no_target_results_or_stored_forecast_scores_read"],
        "DIRT_UKC_V21_ARCHIVAL_EVIDENCE_BINDING",
    )
    for stage in (outcome["raw"], outcome["corrected"]):
        differences = stage["arms"][proof_trial.CHALLENGER]["delta"]
        c.require(
            stage["against"] == proof_trial.CONTROL
            and stage["races"] == len(trial["exact_target_ids"])
            and len(differences) == 3
            and max(differences.values()) < 0,
            "DIRT_UKC_V21_FIXED_2023_GATE",
        )
    for path, files in (
        (incumbent.OUT, current["files"]),
        (incumbent.OUT, current["history_files"]),
        (proof_trial.OUT, outcome["files"]),
    ):
        for name, expected in files.items():
            flat._checked_file(path / name, expected, sources)
    config = train.policy()
    bounds = train.period(incumbent.STEP, config)
    original = train._contracts(sources, flat_recipe=config["flat_recipe"])["flat"]
    old = {
        **original,
        "numeric": [*original["numeric"], *peer.FEATURES, *incumbent.NEW],
        "categorical": [
            col for col in original["categorical"] if col not in incumbent.trial.ROLES
        ],
    }
    new = {**old, "numeric": [*old["numeric"], *AGE]}
    predictors = new["numeric"] + new["categorical"]
    c.require(
        base["period"] == bounds
        and base["predictor_order"] == old["numeric"] + old["categorical"]
        and set(AGE).isdisjoint(base["predictor_order"])
        and set([*incumbent.trial.ROLES, *peer.parent.ODDS_PROBES]).isdisjoint(
            predictors
        ),
        "DIRT_UKC_V21_PREDICTOR_SCOPE",
    )
    registry = c.seal(
        {
            "recipe": RECIPE,
            "period": bounds,
            "predictor_order": predictors,
            "extra_features": list(AGE),
            "kept_history_features": list(incumbent.NEW),
            "same_day_market_inputs": False,
            "saved_forecast_outcomes_used": False,
            "current_v20_model_sha": current["report_sha"],
            "frozen_2023_report_sha": outcome["report_sha"],
            "current_native_source_proof_sha": tech["technical_sha"],
            "training_and_calibration_bounds": {
                "training": base["expected_fit_days"],
                "calibration": base["expected_calibration_days"],
            },
            "reference_training_projection": "Reproduce both current signed v20 July model text and input files before candidate fit. Preserve the same v20 history and the existing peer-composition features. Use only the two already frozen UKC exact age columns from qualified dated archived originals.",
            "predictor_projection": "Use the exact same age logic and the approved current-member UKC bytes with receipt cutoff and same-day full dirt roster. Reuse unchanged v20 history/receipt package and prior-only daily data access. Earlier archival birth-date overlap coverage is independently recorded.",
            "technical_archive_semantics": "Known-day retrospective UKC records used for training; live forecast birth dates resolved from target-day original. This is not a claim about dates when older raw files were actually downloaded.",
            "source_pins": sources.copy(),
            "serving_mutation_allowed": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    return registry, config, original, old, new, current, tech, sources


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def history_for(day, cutoff, *, bundle=OUT, history_receipts=None):
    """Use the v20 history builder with this package's identical history files."""
    return incumbent.history_for(
        day, cutoff, bundle=bundle, history_receipts=history_receipts
    )


def load(bundle):
    bundle, read = Path(bundle), flat.production._doc
    reg = read(bundle / "registration.json", "registration_sha", {})
    report = read(bundle / "report.json", "report_sha", {})
    c.require(
        report["registration_sha"] == reg["registration_sha"]
        and reg["recipe"] == RECIPE
        and reg["kept_history_features"] == incumbent.NEW
        and reg["extra_features"] == list(AGE)
        and report["exact_v20_july_model_bytes"]
        and report["unlabeled_real_native_proof"]["quote_invariant"]
        and set(report["files"]) == COMPONENTS
        and set(report["history_files"]) == set(HISTORY_FILES)
        and not report["serving_activation"],
        "DIRT_UKC_V21_COMPONENT_BINDING",
    )
    for name, expected in report["history_files"].items():
        flat._checked_file(bundle / name, expected, {})
    models = {}
    for component in margin.COMPONENTS:
        file, inputs = [
            flat._checked_file(bundle / n, report["files"][n], {})
            for n in (f"{component}/model.txt", f"{component}/model-inputs.json")
        ]
        model, spec = lgb.Booster(model_file=str(file)), c.read(inputs)
        c.require(
            model.feature_name()
            == reg["predictor_order"]
            == spec["numeric"] + spec["categorical"]
            and model.current_iteration() == 82,
            "DIRT_UKC_V21_MODEL_FEATURES",
        )
        models[component] = model, spec
    return models, reg


def predict(rows, bundle, *, history, ukc_member, loaded=None):
    """Predict on the existing dirt runtime's rows with checked native UKC age."""
    model = load(bundle) if loaded is None else loaded
    _ledger, proof = history
    receipt = c.sealed(proof, "history_sha")
    when = datetime.fromisoformat(receipt["cutoff"])
    enriched, _, _ = _native_age(rows, ukc_member, when)
    return incumbent.predict(enriched, bundle, history=history, loaded=model)


def _real_probe(store, tech, config, models, pins):
    day = date.fromisoformat(tech["actual_target_day"])
    cutoff = datetime.fromisoformat(tech["forecast_cutoff"])
    originals = INFERENCE.collector._members(day, cutoff)
    c.require(
        publisher.morning.reference(originals["UKC"]) == tech["ukc_member"],
        "DIRT_UKC_V21_TARGET_MEMBER_CHANGED",
    )
    reference_native = flat.production._doc(
        INFERENCE.OUT / "report.json", "report_sha", pins
    )
    cards = pd.read_parquet(
        flat._checked_file(
            INFERENCE.OUT / "unlabeled-native-dirt-cards.parquet",
            reference_native["files"]["unlabeled-native-dirt-cards.parquet"],
            pins,
        )
    )
    tape = pd.read_parquet(
        flat._checked_file(
            store.root / "native-ukc-features.parquet", tech["tape_sha"], pins
        )
    )
    projected, _, _ = _native_age(cards, originals["UKC"], cutoff)
    pd.testing.assert_frame_equal(
        projected[[*KEYS, *AGE]], tape, check_exact=True, check_dtype=False
    )
    ledger, _, receipt = history_for(
        day,
        cutoff,
        bundle=store.root,
        history_receipts=reference_native["serving_history_proof"],
    )
    frozen = (models, config)
    actual = predict(
        cards,
        store.root,
        history=(ledger, receipt),
        ukc_member=originals["UKC"],
        loaded=frozen,
    )
    altered = cards.assign(
        **peer.parent.ODDS_PROBES, finish_order=999, **dict.fromkeys(AGE, 4444.0)
    )
    other = predict(
        altered,
        store.root,
        history=(ledger, receipt),
        ukc_member=originals["UKC"],
        loaded=frozen,
    )
    pd.testing.assert_frame_equal(actual, other, check_exact=True)
    control = incumbent.predict(cards, incumbent.OUT, history=(ledger, receipt))
    pd.testing.assert_frame_equal(actual[KEYS], control[KEYS], check_exact=True)
    c.require(
        not set(peer.LABELS).intersection(cards.columns)
        and np.any(actual[HEADS].to_numpy() != control[HEADS].to_numpy()),
        "DIRT_UKC_V21_REAL_CANDIDATE_DELTA",
    )
    return {
        "date": day.isoformat(),
        "races": int(actual.race_id.nunique()),
        "runners": len(actual),
        "quote_invariant": True,
        "injected_age_values_ignored": True,
        "same_asof_history_receipt": receipt["history_sha"],
        "target_ukc": tech["ukc_member"],
        "exact_native_projection": True,
        "label_free": True,
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    reg, schedule, base, old, new, current, tech, pins = _context(store)
    source_rows, through, _ = incumbent.v19.incumbent._training_rows(
        reg["period"], base, pins
    )
    learning, calibrate = train._split(
        source_rows, "flat", reg["period"], schedule, through
    )
    metadata = incumbent.v19.incumbent.evidence.lower
    c.require(
        metadata._counts(learning) == reg["training_and_calibration_bounds"]["training"]
        and metadata._counts(calibrate)
        == reg["training_and_calibration_bounds"]["calibration"],
        "DIRT_UKC_V21_V20_JULY_TRAINING_SCOPE",
    )
    archive, _ = incumbent._fit_history(reg["period"], pins)
    learn, tune = (
        incumbent.trial.project(peer._project_verified(rows), archive)
        for rows in (learning, calibrate)
    )
    control = peer._fit_components(learn, tune, old, incumbent.STEP, pins)
    for arm, (booster, spec) in control.items():
        prior = incumbent.OUT / arm
        c.require(
            booster.model_to_string().encode()
            == prior.joinpath("model.txt").read_bytes()
            and canonical_json(spec) + b"\n"
            == prior.joinpath("model-inputs.json").read_bytes(),
            f"DIRT_UKC_V21_V20_TREE_PARITY: {arm}",
        )
    print("Both July v20 model components reproduced byte-for-byte", flush=True)
    stamped, _, stats = ukc._attach_archival(
        flat._order(pd.concat([learn, tune], ignore_index=True)), pins
    )
    born = flat._join(learn, stamped, AGE)
    tuned = flat._join(tune, stamped, AGE)
    candidate = peer._fit_components(born, tuned, new, incumbent.STEP, pins)
    proof_files = {}
    for name in HISTORY_FILES:
        checked = flat._checked_file(
            incumbent.OUT / name, current["history_files"][name], pins
        )
        proof_files[name] = c.file_sha(store.write_bytes(name, checked.read_bytes()))
    files = {}
    for component, (model, spec) in candidate.items():
        pair = (
            store.write_bytes(
                f"{component}/model.txt", model.model_to_string().encode()
            ),
            store.write_json(f"{component}/model-inputs.json", spec),
        )
        files.update({str(p.relative_to(store.root)): c.file_sha(p) for p in pair})
    technical_probe = _real_probe(store, tech, reg, candidate, pins)
    out = store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "files": files,
                "history_files": proof_files,
                "exact_v20_july_model_bytes": True,
                "frozen_2023_confirmation_sha": reg["frozen_2023_report_sha"],
                "archives_ukc_records": dict(stats),
                "training_feature_coverage": ukc._audit(born),
                "calibration_feature_coverage": ukc._audit(tuned),
                "unlabeled_real_native_proof": technical_probe,
                "serving_activation": False,
                "source_pins": pins,
            },
            "report_sha",
        ),
    )
    load(store.root)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("technical", "register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(
        {"technical": technical, "register": register, "fit": fit}[args.action](
            args.output
        ),
        flush=True,
    )
