"""Run the frozen v21 complete-race course population weighting experiment."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_body_load_latest as exact


c, flat, peer, train, july, v20 = exact.c, exact.flat, exact.peer, exact.train, exact.july, exact.v20
KEYS, LABELS, HEADS = exact.KEYS, exact.LABELS, exact.HEADS
CONTROL, CANDIDATE = ARMS = (exact.CONTROL, "v21_dirt_course_population_weighted")
OUT = exact.OUT.with_name("stable-goal-annual-dirt-v21-course-population-20261205-v1")
PREREG_SHA = "e1edc31c0ae6c5565e803606b0a89cf49d259c2adb464fe212e72cf6836933f3"
CONTROL_SHA = "4728fda8840604f15eb53fbd9faea82e55c8a303b47699cb18f6b87a5af32310"
RANKER = flat.refinement.rank


def _fields(rows):
    cards = rows[["race_id", "race_date", "track_code", "distance"]].drop_duplicates()
    c.require(
        not cards.race_id.duplicated().any() and cards.track_code.isin((1, 2)).all()
        and cards.distance.between(800, 3600).all()
        and cards.race_id.str.fullmatch(r"[0-9]{12}").all(),
        "DIRT_COURSE_WEIGHT_UNAMBIGUOUS_FIELD_CARD",
    )
    return cards.loc[cards.track_code.eq(2)].assign(venue=lambda f: f.race_id.str[4:6],
        band=lambda f: np.searchsorted([1400, 1800], f.distance, side="left"))


def _weights(learning, reference):
    dirt, recent = _fields(learning), _fields(reference)
    c.require(learning.race_date.max() < reference.race_date.min(), "DIRT_COURSE_WEIGHT_TIME_ORDER")
    counts = dirt.groupby(["venue", "band"]).size().sort_index()
    comparison = recent.groupby(["venue", "band"]).size().sort_index()
    aligned = comparison.reindex(counts.index, fill_value=0)
    long = counts / counts.sum()
    fraction = (aligned + 300 * long) / (aligned.sum() + 300)
    softened = np.sqrt(fraction / long).clip(0.75, 1.25)
    ratios = softened / np.average(softened, weights=counts)
    c.require(
        len(counts) > 1 and aligned.sum() > 0 and ratios.nunique() > 1
        and np.isclose(np.average(ratios, weights=counts), 1.0, rtol=0, atol=1e-14),
        "DIRT_COURSE_WEIGHT_NORMALIZATION",
    )
    field = dirt.set_index(["venue", "band"])
    mapped = field.assign(weight=ratios.reindex(field.index).to_numpy()).set_index("race_id").weight
    target = learning.race_id.map(mapped).fillna(1.0).to_numpy(float)
    c.require(
        np.isfinite(target).all() and np.all(target > 0) and np.all(target[learning.track_code.eq(1).to_numpy()] == 1.0),
        "DIRT_COURSE_WEIGHT_POSITIVE_WHOLE_FIELD",
    )
    receipt = {
        "learning_dirt_races": int(counts.sum()), "reference_dirt_races": int(comparison.sum()),
        "reference_not_in_learning_count": int(comparison.loc[~comparison.index.isin(counts.index)].sum()),
        "relative_effective_field_count": float(counts.sum() / np.dot(counts, ratios**2)),
        "range": [float(ratios.min()), float(ratios.max())],
        "fields_by_cell": {f"{venue}/{band}": [int(counts[venue, band]), int(aligned[venue, band]), float(ratios[venue, band])]
                           for venue, band in counts.index},
    }
    return target, receipt


def _objective(rows, teacher, field_weight, component):
    ranks, counts, starts, observed = RANKER._stage_layout(rows)
    if component == peer.parent.adopted.CONTROL:
        baseline = np.array(flat.refinement.OBJECTIVES["reference_residual"], dtype=float)
        baseline /= baseline.sum()
        stages = tuple((mask, label, w) for (mask, label), w in zip(observed, baseline, strict=True))
    else:
        stages = peer.parent.margin._targets(teacher, counts, starts, observed, peer.parent.margin.ARMS[component])
    gradient_stages = [(risk, label, strength * field_weight) for risk, label, strength in stages]
    np.testing.assert_array_equal(field_weight, np.repeat(field_weight[starts], counts))
    floor = RANKER.race.PROFILE["hessian_floor"]

    def target(score, data):
        c.require(np.array_equal(ranks, data.get_label()), "DIRT_COURSE_WEIGHT_LABEL_ORDER")
        gradient, curvature = np.zeros_like(score), np.zeros_like(score)
        for risk, label, strength in gradient_stages:
            probability = RANKER._stage_prob(score, risk, counts, starts)
            gradient += strength * (probability - label)
            curvature += strength * probability * (1 - probability)
        return gradient, np.maximum(curvature, floor)

    return ranks, target, (counts, starts, gradient_stages)


def _analytic_check():
    rows = pd.DataFrame({
        "race_id": ["a"] * 4 + ["b"] * 5, "race_date": ["2024-07-07"] * 4 + ["2024-07-13"] * 5,
        "horse_number": [1, 2, 3, 4, 1, 2, 3, 4, 5], "finish_order": [1, 2, 4, 3, 3, 1, 5, 4, 2],
        "distance": [1600] * 9, "training_finish_seconds": [93.2, 93.4, 94.2, 93.8, 95.5, 95.9, 96.1, 96.0, 95.6],
        "training_result_incident": [0] * 9,
    })
    scores = np.array([-0.7, 0.4, -0.2, 1.1, -0.3, 0.4, -1.2, 0.8, 0.6])
    extrema = scores * 25
    for role in peer.parent.adopted.COMPONENTS:
        plain = (flat.refinement._weighted_objective(rows, "reference_residual", None, 2024)
                 if role == peer.parent.adopted.CONTROL else peer.parent.margin._objective(rows, peer.parent.margin.ARMS[role]))
        a_ranks, a_loss, _ = _objective(rows, rows, np.ones(9), role)
        np.testing.assert_array_equal(a_ranks, plain[0])
        data = SimpleNamespace(get_label=lambda: a_ranks)
        for probe in (scores, extrema):
            for a, b in zip(a_loss(probe, data), plain[1](probe, data), strict=True):
                np.testing.assert_array_equal(a, b)
        rank, loss, (count, start, stages) = _objective(rows, rows, np.repeat([0.81, 1.19], [4, 5]), role)
        np.testing.assert_array_equal(rank, a_ranks)

        def nll(z):
            value = 0.0
            for risk, label, w in stages:
                norm = np.repeat([logsumexp(z[left:left+size][risk[left:left+size]])
                                  for left, size in zip(start, count, strict=True)], count)
                value -= np.dot(w * label, z - norm)
            return value

        steps = np.eye(len(scores)) * 1e-5
        expected = np.asarray([(nll(scores + h) - nll(scores - h)) / 2e-5 for h in steps])
        observed, diagonal = loss(scores, data)
        np.testing.assert_allclose(observed, expected, atol=1e-9, rtol=0)
        expected_diagonal = np.array([(loss(scores + h, data)[0][j] - loss(scores - h, data)[0][j]) / 2e-5
                                      for j, h in enumerate(steps)])
        np.testing.assert_allclose(diagonal, np.maximum(expected_diagonal, RANKER.race.PROFILE["hessian_floor"]), atol=1e-9, rtol=0)


def _registered(store):
    pins = {}
    read, table = flat.production._doc, flat.production._table
    prereg = read(store.root / "registration.json", "registration_sha", pins)
    prior = read(exact.OUT / "report.json", "report_sha", pins)
    control_plan = read(exact.OUT / "registration.json", "registration_sha", pins)
    c.require(prereg["registration_sha"] == PREREG_SHA and prior["report_sha"] == CONTROL_SHA
              and prior["registration_sha"] == control_plan["registration_sha"]
              and control_plan["registration_sha"] == prereg["signed_exact_previous_fold_control_registration_sha"]
              and prior["v21_july_weight_parity"] and prior["archived_stock_v12_v13_bitwise_each_year"],
              "DIRT_COURSE_WEIGHT_PINNED_RECIPE")
    for mod in (exact, exact.graph, exact.reservoir, exact.stock, july, v20, peer, train):
        path = Path(mod.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    windows = prereg["exact_holdout"]["windows"]
    references, control_tapes = {}, {}
    for name in ("raw.parquet", "corrected.parquet"):
        frame = table(exact.OUT / name, prior["files"][name], pins)
        control_tapes[name] = frame[[*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]]
    for window in windows:
        stamp = window["anchor"]
        fit = read(exact.OUT / stamp / "fit-receipt.json", "fit_sha", pins)
        c.require(fit["fit_sha"] == prior["fit_receipts"][stamp] and fit["registration_sha"] == control_plan["registration_sha"]
                  and fit["train_last"] < fit["calibration_last"] <= window["results_through"], "DIRT_COURSE_WEIGHT_DATED_CONTROL")
        files = fit["files"][CONTROL]
        model = {}
        for role in peer.parent.adopted.COMPONENTS:
            root = f"fits/{stamp}/{CONTROL}/{role}"
            txt, spec = (flat._checked_file(exact.OUT / f"{root}/{name}", files[f"{root}/{name}"], pins)
                         for name in ("stage-1.txt", "model-inputs.json"))
            model[role] = (txt, spec)
        references[stamp] = (fit, model)
    _analytic_check()
    implementation = c.seal({"preregistered_design": PREREG_SHA, "comparison_control": CONTROL_SHA,
        "fixed_control_source_seals": {date_: record[0]["fit_sha"] for date_, record in references.items()},
        "all_one_derivatives_exact": True, "weighted_gradients_and_hessian_finite_difference": True,
        "fit_or_candidate_scores_completed": False, "source_pins": pins.copy()}, "implementation_sha")
    store.write_json("implementation.json", implementation)
    return implementation, windows, references, control_tapes, pins


def _same(frame, witness):
    columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    pd.testing.assert_frame_equal(frame[columns], witness[columns], check_dtype=False, check_exact=True)


def _inputs(windows, pins):
    config = train.policy()
    base = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    schema = {**base, "numeric": [*base["numeric"], *peer.FEATURES, *v20.NEW, *july.AGE],
              "categorical": [name for name in base["categorical"] if name not in v20.trial.ROLES]}
    raw, through, _ = v20.v19.incumbent._training_rows(windows[-1], base, pins)
    target, _, _, _ = exact.reservoir.official_scope(pins)
    oldest = min((split for rules in windows for split in train._split(raw, "flat", rules, config, through)), key=lambda f:f.race_date.min()).race_date.min()
    sample = raw.loc[raw.race_date.ge(oldest)]
    last = date.fromisoformat(target.race_date.max()) - timedelta(days=7)
    ledger, _ = v20._fit_history({"results_through": last.isoformat()}, pins)

    def project(rows):
        generated = v20.trial.project(peer._project_verified(rows), ledger)
        return july.ukc._attach_archival(generated, pins)[0]

    return project(sample), project(target), through, config, schema


def _variants(store, implementation, windows, references, control_tapes, pins):
    learning, target, through, config, schema = _inputs(windows, pins)
    forecast, receipts = [], {}
    for rules in reversed(windows):
        stamp = rules["anchor"]
        anchor = date.fromisoformat(stamp)
        source, control_files = references[stamp]
        train_rows, tune_rows = train._split(learning, "flat", rules, config, through)
        train_rows, tune_rows = train_rows.reset_index(drop=True), tune_rows.reset_index(drop=True)
        c.require(len(train_rows) == source["train_rows"] and len(tune_rows) == source["calibration_rows"]
                  and train_rows.race_date.max() == source["train_last"] and tune_rows.race_date.max() == source["calibration_last"],
                  "DIRT_COURSE_WEIGHT_EXACT_CONTROL_ROWS")
        old = {role: (lgb.Booster(model_file=str(txt)), c.read(spec)) for role, (txt, spec) in control_files.items()}
        cards = exact.fitting._rows_for_fold(target, rules)
        reference = exact.fitting._rows_for_fold(control_tapes["raw.parquet"], rules)
        _same(peer._predict(cards, {CONTROL: old}), reference)
        weights, roster = _weights(train_rows, tune_rows)
        alternative, _ = _weights(train_rows.assign(finish_order=0, **peer.parent.ODDS_PROBES),
                                  tune_rows.assign(finish_order=0, **peer.parent.ODDS_PROBES))
        np.testing.assert_array_equal(weights, alternative)
        teacher = peer.parent.margin._join_teacher(train_rows, pins)
        candidate = {}
        for role, (txt, spec) in control_files.items():
            if stamp == "2026-07-01":
                unit = _objective(train_rows, teacher, np.ones(len(train_rows)), role)[:2]
                model, model_spec = train._fit_flat(train_rows, tune_rows, schema, anchor, objective=unit)
                c.require(model.model_to_string().encode() == txt.read_bytes()
                          and canonical_json(model_spec) + b"\n" == spec.read_bytes(), "DIRT_COURSE_WEIGHT_JULY_A_A_TREE_BYTES")
            weighted = _objective(train_rows, teacher, weights, role)[:2]
            candidate[role] = train._fit_flat(train_rows, tune_rows, schema, anchor, objective=weighted)
            check = candidate[role][1]
            c.require(all(check[name] == old[role][1][name] for name in ("numeric", "categorical", "cat_maps", "reference_offset")),
                      "DIRT_COURSE_WEIGHT_ONLY_CHANGED_TRAINING_RACE_LOSS")
        models = {CONTROL: old, CANDIDATE: candidate}
        probabilities = peer._predict(cards, models)
        pd.testing.assert_frame_equal(probabilities, peer._predict(cards.assign(**peer.parent.ODDS_PROBES), models), check_exact=True)
        files = peer.parent._weights_files(store, stamp, CANDIDATE,
                    {role: ([tree], spec) for role, (tree, spec) in candidate.items()})
        record = c.seal({"implementation_sha": implementation["implementation_sha"], "candidate_trees": 2,
                         "control_weighted_objective_A_A_refits": 2 if stamp == "2026-07-01" else 0,
                         "official_races": int(cards.race_id.nunique()), "signed_control": source["fit_sha"],
                         "roster_input_only": roster, "files": files, "quote_mutation_bitwise": True}, "fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json", record)
        receipts[stamp] = record["fit_sha"]
        forecast.append(probabilities)
        print(f"{stamp} weighted candidate fit complete, {cards.race_id.nunique()} matched races", flush=True)
    return flat._order(pd.concat(forecast, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only):
    store = ArtifactStore(output.resolve())
    implementation, windows, references, tape, pins = _registered(store)
    if register_only:
        return store.root / "implementation.json"
    raw, receipts = _variants(store, implementation, windows, references, tape, pins)
    with patch.object(exact, "ARMS", ARMS):
        corrected = exact._correct(raw, pins)
    sources, results, changes = {}, {}, {}
    for label, frame in (("raw", raw), ("corrected", corrected)):
        name = f"{label}.parquet"
        _same(frame, tape[name])
        sources[name] = c.file_sha(store.write_parquet(name, frame))

        def measure(rows):
            return exact.fitting.measure(rows, reference=CONTROL, arms=ARMS)

        results[label] = {"pooled": measure(frame),
                          "semesters": {w["anchor"]: measure(exact.fitting._rows_for_fold(frame, w)) for w in windows},
                          "by_calendar_year": {year: measure(rows) for year, rows in frame.groupby(frame.race_date.str[:4])}}
        latest = exact.fitting._rows_for_fold(frame, windows[-1])
        gap = np.abs(latest[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float) - latest[[f"{CANDIDATE}_{h}" for h in HEADS]].to_numpy(float))
        changes[label] = {"latest_2026_july_rows_changed": int((gap > 0).any(axis=1).sum()), "max_absolute_change": float(gap.max())}
    return store.write_json("report.json", c.seal({
        "registration_sha": PREREG_SHA, "implementation_sha": implementation["implementation_sha"], "scores": results,
        "files": sources, "fit_receipts": receipts, "six_actual_candidate_trees_and_two_actual_july_A_A_trees": True,
        "v21_control_and_v16_stock_replay_bitwise": True, "jra_same_day_odds_mutation_raw_and_all_corrections_bitwise": True,
        "latest_candidate_changes": changes, "saved_morning_used": False, "production_mutations": False,
        "all_three_pooled_raw_and_corrected_improved": all(max(stage["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0 for stage in results.values()),
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
