"""Add older JRDB supervision without changing the modern v19 representation."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_peer_old_history as historic

control = historic.control
c, flat, peer, parent, fitting = historic.c, historic.flat, historic.peer, historic.parent, historic.fitting
KEYS, HEADS, LABELS = historic.KEYS, historic.HEADS, historic.LABELS
REFERENCE, CANDIDATE = historic.BASE, "peer_noids_older_frozen_modern_bins"
OUT = historic.OUT.with_name("stable-goal-annual-dirt-peer-old-frozen-bins-20261205-v1")
PREVIOUS_REPORT = "86dae1a5fe1bac8550440b0d5fe17d628f5c3f291880599d7177164a78b34892"


def _inputs(store):
    with TemporaryDirectory(prefix="dirt-frozen-bin-source-") as directory:
        history, earlier, modern, held, signed, graph_plan, weights, config, spec, known, raw, corrected, pins = historic._inputs(
            ArtifactStore(Path(directory).resolve())
        )
    read = flat.production._doc
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    previous = read(historic.OUT / "report.json", "report_sha", pins)
    former = read(historic.OUT / "registration.json", "registration_sha", pins)
    c.require(
        previous["report_sha"] == PREVIOUS_REPORT
        and previous["registration_sha"] == former["registration_sha"] == history["registration_sha"]
        and history["older_weight"] == historic.OLDER_WEIGHT == 0.5
        and history["older_lower_bound"] == historic.OLDER_FROM
        and history["first_full_weight_date"] == historic.ERA_CUT
        and previous["saved_morning_used"] is False,
        "DIRT_FROZEN_BINS_REGISTERED_ERA_SOURCE",
    )
    sealed = c.seal(
        {
            "fixed_candidate": CANDIDATE,
            "reference": REFERENCE,
            "hypothesis": "Learning from earlier labels may help if their older workout and connection coverage cannot move modern category coding, feature filtering or numerical LightGBM bins.",
            "previous_old_window_report_sha": previous["report_sha"],
            "signed_v19_report_sha": history["control_reference"],
            "training_years_added": [2007, 2015],
            "older_row_objective_weight": historic.OLDER_WEIGHT,
            "older_row_threshold": historic.ERA_CUT,
            "classification_and_bins": "Build them on current modern-only learn data before the half-year. Build the otherwise identical extended supervised LightGBM Dataset using that exact modern Dataset as reference. Older categorical values unknown in the modern vocabulary are missing.",
            "no_old_a_a": "Refit both v19 components for both 2023 half-years using the fixed reference on the same modern-only rows. Require model and input document bytes and held forecast vectors to exactly reproduce the signed contemporary v19 before fitting any candidate tree.",
            "study_choice": "The 2023 period is an earlier full-calendar comparison, reused across earlier distinct studies. This one rule is fixed to isolate the input-representation changes in the prior old-window diagnostic. No 2023 score from the new fixed rule is read for selection.",
            "older_result_gradient_and_hessian_weight": True,
            "modern_learning_and_calibration_rows_identical": True,
            "paired_official_races": history["heldout_races"],
            "chronological_folds": history["chronological_folds"],
            "common_signed_correction_replay": True, "saved_morning_used": False,
            "same_day_market_predictors": False, "sources": dict(pins),
        }, "registration_sha",
    )
    store.write_json("registration.json", sealed)
    return sealed, earlier, modern, held, signed, graph_plan, weights, config, spec, known, raw, corrected, pins


def _parameters(specification):
    recipe = specification["recipe"]
    return {
        **flat.refinement.rank.PARAMS,
        **{name: recipe[name] for name in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")},
    }


def _outcomes(rows, anchor, pins):
    rank = flat.refinement
    plain = rank._weighted_objective(rows, "reference_residual", None, anchor.year)
    teacher = parent.margin._join_teacher(rows, pins)
    pd.testing.assert_frame_equal(rows[KEYS], teacher[KEYS], check_dtype=False, check_exact=True)
    decisive = parent.margin._objective(teacher, parent.margin.ARMS[parent.adopted.MARGIN])
    return dict(zip(parent.adopted.COMPONENTS, (plain, decisive), strict=True))


def _reference_spec(learn, contract, signed):
    numeric, categorical = contract["numeric"], contract["categorical"]
    maps, observed = category_maps(learn, categorical)
    spec = {
        "numeric": numeric, "categorical": categorical,
        "cat_maps": maps, "observed_categories": observed, "reference_offset": 0.65,
    }
    c.require(
        all(spec == {k: v for k, v in schema.items() if k != "temperatures"} for _, schema in signed.values()),
        "DIRT_FROZEN_BINS_MODERN_VOCABULARY_PARITY",
    )
    return spec


def _dataset(rows, spec, labels, parameters, *, reference=None):
    return lgb.Dataset(
        np.asfortranarray(design_matrix(rows, spec)), label=labels,
        init_score=flat.refinement._offset(rows),
        feature_name=spec["numeric"] + spec["categorical"], categorical_feature=spec["categorical"],
        reference=reference, params={**parameters, "objective": "none"},
    ).construct()


def _counts(data, columns):
    return {name: int(data.feature_num_bin(name)) for name in columns}


def _fit(learn, tune, objectives, modern_reference, spec, contract):
    params = _parameters(contract)
    columns = [*spec["numeric"], *spec["categorical"]]
    result = {}
    for arm, (ranks, gradient) in objectives.items():
        sample = _dataset(learn, spec, ranks, params, reference=modern_reference)
        c.require(sample.reference is modern_reference and _counts(sample, columns) == _counts(modern_reference, columns), "DIRT_FROZEN_BINS_REFERENCE_MAPPING")
        model = lgb.train({**params, "objective": gradient}, sample, num_boost_round=contract["recipe"]["trees"])
        score = model.predict(design_matrix(tune, spec), raw_score=True, num_threads=1)
        temperatures = flat.refinement._temperatures(score + flat.refinement._offset(tune), tune, "stage")
        result[arm] = (model, {**spec, "temperatures": temperatures})
    return result


def _race_rows(modern, earlier, config, window):
    learn, tune = parent.train._split(modern, "flat", window, config, modern.race_date.max())
    expanded = flat._order(pd.concat([earlier, learn], ignore_index=True))
    pd.testing.assert_frame_equal(expanded.loc[expanded.race_date.ge(historic.ERA_CUT), KEYS].reset_index(drop=True), learn[KEYS].reset_index(drop=True), check_dtype=False, check_exact=True)
    return learn, tune, expanded


def _a_a(store, window, learn, tune, modern_spec, contract, expected_files, held, expected_tape, pins):
    stamp = window["anchor"]
    anchor = date.fromisoformat(stamp)
    outcomes = _outcomes(learn, anchor, pins)
    labels = outcomes[parent.adopted.CONTROL][0]
    mapper = _dataset(learn, modern_spec, labels, _parameters(contract))
    models = _fit(learn, tune, outcomes, mapper, modern_spec, contract)
    evidence = {}
    for role, (model, spec) in models.items():
        path, expected = expected_files[role]
        actual = model.model_to_string().encode()
        previous = path.read_bytes()
        evidence[role] = {
            "tree_bytes_bitwise": actual == previous,
            "input_document_bytes_bitwise": canonical_json(spec) == canonical_json(expected),
            "direct_model_sha": sha256(actual).hexdigest(), "signed_v19_model_sha": c.file_sha(path),
            "tree_count": model.num_trees(),
        }
        if actual != previous:
            evidence[role]["first_different_model_text_line"] = next(
                (i for i, (left, right) in enumerate(zip(actual.splitlines(), previous.splitlines()), 1) if left != right), None
            )
    predictions = peer._predict(held, {REFERENCE: models})
    expected = fitting._rows_for_fold(expected_tape, window)
    cols = [f"{REFERENCE}_{head}" for head in HEADS]
    pd.testing.assert_frame_equal(predictions[[*KEYS, *LABELS]], expected[[*KEYS, *LABELS]], check_exact=True, check_dtype=False)
    delta = float(np.max(np.abs(predictions[cols].to_numpy() - expected[cols].to_numpy())))
    passed = delta == 0 and all(a["tree_bytes_bitwise"] and a["input_document_bytes_bitwise"] for a in evidence.values())
    seal = c.seal(
        {
            "anchor": stamp, "passed": passed, "models": evidence, "raw_maximum_absolute_difference": delta,
            "races": held.race_id.nunique(), "features_by_bin_count": _counts(mapper, [*modern_spec["numeric"], *modern_spec["categorical"]]),
        }, "aa_sha",
    )
    store.write_json(f"aa/{stamp}/proof.json", seal)
    c.require(passed, "DIRT_FROZEN_BINS_NO_OLD_A_A_MISMATCH")
    print(stamp, "two byte-exact no-old A/A refits", flush=True)
    return seal


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, early, recent, held, signed, graph_plan, weights, config, contract, known, tape, final_tape, pins = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    modern = peer._project_verified(recent)
    earlier = peer._project_verified(early)
    held = peer._project_verified(held)
    comparator = [*KEYS, *LABELS, *(f"{REFERENCE}_{head}" for head in HEADS)]
    context, exact = {}, {}
    for window in plan["chronological_folds"]:
        stamp = window["anchor"]
        learn, tune, expanded = _race_rows(modern, earlier, config, window)
        ref, expected = known[stamp]
        c.require(learn.race_date.max() == ref["training_last"] and tune.race_date.max() == ref["calibration_last"], "DIRT_FROZEN_BINS_EXACT_LEARN_TUNE")
        spec = _reference_spec(learn, contract, expected)
        target = fitting._rows_for_fold(held, window)
        exact[stamp] = _a_a(store, window, learn, tune, spec, contract, expected, target, tape, pins)
        context[stamp] = learn, tune, expanded, spec, target, expected

    receipts, during = {}, []
    for stamp, (learn, tune, expanded, spec, target, expected) in context.items():
        anchor = date.fromisoformat(stamp)
        labels = _outcomes(learn, anchor, pins)[parent.adopted.CONTROL][0]
        reference = _dataset(learn, spec, labels, _parameters(contract))
        c.require(_counts(reference, [*spec["numeric"], *spec["categorical"]]) == exact[stamp]["features_by_bin_count"], "DIRT_FROZEN_BINS_A_A_REFERENCE_REBUILD")
        old_rows = expanded.race_date.lt(historic.ERA_CUT).to_numpy()
        learned = {
            arm: historic._older_half_weight(objective, old_rows)
            for arm, objective in _outcomes(expanded, anchor, pins).items()
        }
        candidate = _fit(expanded, tune, learned, reference, spec, contract)
        incumbent = {arm: (lgb.Booster(model_file=str(path)), settings) for arm, (path, settings) in expected.items()}
        alternatives = {REFERENCE: incumbent, CANDIDATE: candidate}
        scored = peer._predict(target, alternatives)
        pd.testing.assert_frame_equal(scored[comparator], fitting._rows_for_fold(tape, next(w for w in plan["chronological_folds"] if w["anchor"] == stamp))[comparator], check_dtype=False, check_exact=True)
        pd.testing.assert_frame_equal(scored, peer._predict(target.assign(**parent.ODDS_PROBES), alternatives), check_exact=True)
        during.append(scored)
        receipts[stamp] = {
            "no_old_a_a_sha": exact[stamp]["aa_sha"], "history_rows_at_half_weight": int(old_rows.sum()),
            "modern_rows_at_full_weight": len(learn), "training_last": learn.race_date.max(),
            "calibration_span": [tune.race_date.min(), tune.race_date.max()], "scored_races": target.race_id.nunique(),
            "files": parent._weights_files(store, stamp, CANDIDATE, {arm: ([model], inputs) for arm, (model, inputs) in candidate.items()}),
        }
        print(stamp, "two older-label-only model refits", flush=True)
    raw = flat._order(pd.concat(during, ignore_index=True))
    with patch.object(control.reference, "ARMS", (REFERENCE, CANDIDATE)):
        corrected, parity = control.reference._correct(raw, signed, graph_plan, weights, pins)
    pd.testing.assert_frame_equal(corrected[comparator], final_tape[comparator], check_dtype=False, check_exact=True)
    files = {name: c.file_sha(store.write_parquet(name, frame)) for name, frame in (("raw.parquet", raw), ("corrected.parquet", corrected))}
    return store.write_json("report.json", c.seal(
        {
            "registration_sha": plan["registration_sha"], "actual_no_old_a_a_refits": 4,
            "actual_new_older_candidate_refits": 4, "stock_correction_a_a_max_abs": parity,
            "halfyear_evidence": receipts, "same_day_jra_quote_mutation_bitwise": True,
            "raw": fitting.measure(raw, reference=REFERENCE, arms=(REFERENCE, CANDIDATE)),
            "corrected": fitting.measure(corrected, reference=REFERENCE, arms=(REFERENCE, CANDIDATE)),
            "saved_morning_used": False, "production_modified": False, "files": files,
        }, "report_sha",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, register_only=args.register_only), flush=True)
