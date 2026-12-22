"""Refit the deployed turf category branch with an official paid-set auxiliary loss."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy import sparse
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_paid_set as paid
from . import stable_goal_annual_turf_v16 as annual
from . import stable_goal_turf_rival_graph_embedding as category

fitting, c, flat, parent = category.fitting, category.c, category.flat, category.parent
model, history, frozen = category.model, category.history, annual.frozen
KEYS, HEADS, LABELS = category.KEYS, category.HEADS, category.LABELS
OUT = annual.OUT.with_name("stable-goal-annual-turf-category-paid-set-20261205-v3")
EARLIER = tuple(
    OUT.with_name(f"stable-goal-annual-turf-category-paid-set-20261205-v{n}")
    / "registration.json"
    for n in (1, 2)
)
YEAR = "2024"
ANCHORS = ("2024-01-01", "2024-07-01")
PAID_SHARE = 0.15
CATEGORY_SHARE = 0.25
NEURAL_ARM = "rival_and_categories"


def _objective(values, sizes, ranks, offset, weights, paid_mask, depth, share):
    private, peer, denominator, latent = model._embedding(values, sizes, weights, True)
    starts = model._starts(sizes)
    scores = latent + offset
    ordered = np.repeat(1 - share * (depth > 0), sizes)
    loss, dscore = 0.0, np.zeros(len(values))
    for stage in (1, 2, 3):
        winner = ranks == stage
        prob = flat.refinement.rank._stage_prob(scores, ranks >= stage, sizes, starts)
        loss -= np.sum(ordered[winner] * np.log(prob[winner]))
        dscore += ordered * (prob - winner)
    loss /= 3
    dscore /= 3
    usable = (depth > 0) & (share != 0)
    for amount, members in set(zip(sizes[usable], depth[usable], strict=True)):
        indices = starts[(sizes == amount) & (depth == members), None] + np.arange(
            amount
        )
        selected = np.nonzero(paid_mask[indices])[1].reshape(-1, members)
        losses, directions, _ = paid._set_lane(scores[indices], selected)
        loss += share * losses.sum()
        dscore[indices] += share * directions
    loss /= len(sizes)
    dscore /= len(sizes)
    _, _, own, context = weights
    peer_gradient = dscore[:, None] * private * context
    field_gradient = np.repeat(
        np.add.reduceat(peer_gradient, starts, axis=0), sizes, axis=0
    )
    dh = dscore[:, None] * (own + peer * context)
    dh += (field_gradient - peer_gradient) / denominator
    dz = dh * (1 - np.square(private))
    raw = values.T @ dz, dz.sum(axis=0), private.T @ dscore, (private * peer).T @ dscore
    penalty = sum(np.square(weight).sum() for weight in weights)
    gradients = [g + model.RIDGE * w for g, w in zip(raw, weights, strict=True)]
    return loss + model.RIDGE * penalty / 2, gradients


def _gradient_check():
    rng = np.random.default_rng(5)
    x, offset = rng.normal(size=(13, 5)), rng.normal(size=13)
    sizes = np.array([5, 5, 3])
    ranks = np.array([4, 2, 1, 3, 5, 2, 5, 3, 1, 4, 1, 3, 2])
    depth = np.array([2, 3, 0])
    paid_mask = ranks <= np.repeat(depth, sizes)
    weights = model._initial(5)
    weights[3] = rng.normal(size=model.WIDTH)
    exact = model._objective(x, sizes, ranks, offset, weights, True)
    zero = _objective(x, sizes, ranks, offset, weights, paid_mask, depth, 0.0)
    for expected, actual in zip(
        (exact[0], *exact[1]), (zero[0], *zero[1]), strict=True
    ):
        np.testing.assert_allclose(expected, actual, atol=2e-15, rtol=0)
    alternative = _objective(
        x, sizes, ranks, offset, weights, paid_mask, depth, PAID_SHARE
    )
    step = 1e-5
    gaps = []
    for position, weight in enumerate(weights):
        direction = rng.normal(size=weight.shape)
        direction /= np.linalg.norm(direction)
        pair = []
        for sign in (-1, 1):
            changed = weights.copy()
            changed[position] = weight + sign * step * direction
            pair.append(
                _objective(
                    x, sizes, ranks, offset, changed, paid_mask, depth, PAID_SHARE
                )[0]
            )
        analytic = float(np.sum(alternative[1][position] * direction))
        numeric = (pair[1] - pair[0]) / (2 * step)
        gaps.append(abs(analytic - numeric))
    c.require(max(gaps) < 1e-7, "TURF_CATEGORY_PAID_SET_DERIVATIVE")
    return max(gaps)


def _project(rows, splits, temp, features, vocab):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    latent = model._embedding(
        category._design(rows, features, vocab), sizes, splits, True
    )[3]
    return flat.refinement._marginals(
        latent + flat.refinement._offset(rows), sizes, temp
    )


def _paid_targets(learn, official):
    ranks, sizes, starts, _ = flat.refinement.rank._stage_layout(learn)
    np.testing.assert_array_equal(
        sizes, flat.refinement.odds.sizes_from_ids(learn.race_id.to_numpy())
    )
    labels = learn[[*KEYS, "finish_order"]].merge(
        official, on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        labels[KEYS], learn[KEYS].reset_index(drop=True), check_dtype=False
    )
    certified = labels.official_place_eligible.fillna(False).to_numpy(bool)
    same_rank = labels.finish_order.eq(labels.official_finish_order).to_numpy(
        bool, na_value=False
    )
    paid_mask = labels.official_paid.fillna(False).to_numpy(bool)
    complete = np.logical_and.reduceat(certified, starts)
    rank_agrees = np.logical_and.reduceat(same_rank, starts)
    count_paid = np.add.reduceat(paid_mask, starts)
    legal_depth = np.isin(count_paid, (2, 3))
    rank_paid = ranks <= np.repeat(count_paid, sizes)
    paid_agrees = np.logical_and.reduceat(rank_paid == paid_mask, starts)
    supported = complete & rank_agrees & legal_depth & paid_agrees
    depth = np.where(supported, count_paid, 0)
    c.require(
        np.any(depth == 2) and np.any(depth == 3),
        "TURF_CATEGORY_PAID_SET_TRAIN_SUPPORT",
    )
    counts = {
        "incomplete_paid_certificate": int(np.count_nonzero(~complete)),
        "rank_mismatch_or_absent": int(np.count_nonzero(complete & ~rank_agrees)),
        "unsupported_paid_depth": int(
            np.count_nonzero(complete & rank_agrees & ~legal_depth)
        ),
        "official_set_rank_disagreement": int(
            np.count_nonzero(complete & rank_agrees & legal_depth & ~paid_agrees)
        ),
        "paid_2": int(np.count_nonzero(depth == 2)),
        "paid_3": int(np.count_nonzero(depth == 3)),
    }
    c.require(
        sum(counts.values()) == len(sizes), "TURF_CATEGORY_PAID_SET_SUPPORT_COUNTS"
    )
    return (ranks, sizes, starts, paid_mask, depth), counts


def _fit(learn, tune, features, vocab, targets):
    data = category._design(learn, features, vocab)
    ranks, sizes, starts, paid_mask, depth = targets
    references = flat.refinement._offset(learn)
    rng = np.random.default_rng(model.SEED)
    weights = category._initial(data.shape[1], vocab[1])
    momentum, speed = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(model.EPOCHS):
        race_order = rng.permutation(len(sizes))
        for left in range(0, len(sizes), model.BATCH):
            races = race_order[left : left + model.BATCH]
            rows = model._selected(sizes, starts, races)
            batch = data[rows]
            if sparse.issparse(batch):
                batch = batch.toarray()
            loss, gradient = _objective(
                batch,
                sizes[races],
                ranks[rows],
                references[rows],
                weights,
                paid_mask[rows],
                depth[races],
                PAID_SHARE,
            )
            c.require(np.isfinite(loss), "TURF_CATEGORY_PAID_SET_FIT_LOSS")
            step += 1
            for i, g in enumerate(gradient):
                momentum[i] = 0.9 * momentum[i] + 0.1 * g
                speed[i] = 0.999 * speed[i] + 0.001 * g**2
                first = momentum[i] / (1 - 0.9**step)
                second = speed[i] / (1 - 0.999**step)
                weights[i] -= model.STEP * first / (np.sqrt(second) + 1e-8)
    tune_sizes = flat.refinement.odds.sizes_from_ids(tune.race_id.to_numpy())
    margins = model._embedding(
        category._design(tune, features, vocab), tune_sizes, weights, True
    )[3]
    temp = flat.refinement._temperatures(
        margins + flat.refinement._offset(tune), tune, "stage"
    )
    return (
        weights,
        temp,
        {
            "updates": step,
            "training_paid_depth": {
                str(k): int(np.count_nonzero(depth == k)) for k in (0, 2, 3)
            },
        },
    )


def _score(tape, stage):
    scores = frozen.long.study.Scores(tape)
    values = [
        scores.events(annual._forecast(tape, f"{stage}_{arm}"))
        for arm in ("deployed", "candidate")
    ]
    return scores.compare(*values, intervals=True)


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    read, check = flat.production._doc, flat._checked_file
    pins = {}
    for module in (
        annual,
        category,
        model,
        history,
        paid,
        frozen,
        parent.train,
        flat.refinement,
        flat.refinement.rank,
    ):
        path = Path(module.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    previous_attempts = [
        read(path, "registration_sha", pins)["registration_sha"] for path in EARLIER
    ]
    manifest, ancestry, stock, v13 = annual._ancestry(pins)
    matched, census, factorial = annual._frozen_inputs(pins, ancestry)
    target = annual._year(matched, YEAR)
    c.require(target.race_id.nunique() == 1550, "TURF_CATEGORY_PAID_SET_TARGET_CENSUS")
    prior = read(annual.OUT / "report.json", "report_sha", pins)
    prior_path = check(
        annual.OUT / "historical-paired-predictions.parquet",
        prior["prediction_tape_sha"],
        pins,
    )
    contract = read(category.OUT / "registration.json", "registration_sha", pins)
    fitted = read(category.OUT / "raw-report.json", "report_sha", pins)
    sources = read(history.OUT / "inputs.json", "input_sha", pins)
    source_plan = read(history.OUT / "registration.json", "registration_sha", pins)
    c.require(
        fitted["registration_sha"] == contract["registration_sha"]
        and sources["registration_sha"] == source_plan["registration_sha"],
        "TURF_CATEGORY_PAID_SET_RECEIPTS",
    )
    windows = [window for window in contract["windows"] if window["anchor"] in ANCHORS]
    c.require(
        tuple(w["anchor"] for w in windows) == ANCHORS, "TURF_CATEGORY_PAID_SET_WINDOWS"
    )
    frozen_weights = {
        stamp: c.read(
            check(
                category.OUT / f"fits/{stamp}.json",
                fitted["fits"][stamp]["model_sha"],
                pins,
            )
        )[NEURAL_ARM]
        for stamp in ANCHORS
    }
    paths = {
        name: check(history.OUT / name, sources["files"][name], pins)
        for name in (
            "long-rival-training.parquet",
            "turf-archive-paired-inputs.parquet",
        )
    }
    feature = flat.SOURCE / "features.parquet"
    signed_features = read(
        feature.with_name("registration.json"), "registration_sha", pins
    )
    feature = check(feature, signed_features["sources"][str(feature)], pins)
    origin = fitting.projection.LEDGER
    official = read(origin / "report.json", "report_sha", pins)
    ledger = check(
        origin / "runners.parquet", official["files"]["runners.parquet"], pins
    )
    config = parent.train.policy()
    c.require(
        config["history_from"]["flat"] == contract["training_start"] == "2016-01-01",
        "TURF_CATEGORY_PAID_SET_TRAIN_START",
    )
    features, categories = (
        contract["added_rival_features"],
        contract["categorical_features"],
    )
    no_quote = set(parent.ODDS_PROBES)
    c.require(
        no_quote.isdisjoint((*features, *categories, *model.signals.TERMS)),
        "TURF_CATEGORY_PAID_SET_QUOTE_FEATURES",
    )
    derivative_gap = _gradient_check()
    registration = c.seal(
        {
            "hypothesis": "In the deployed 25% turf category PL branch, fixed 15% exact official unordered paid-set likelihood on certified 2/3-paid fields helps the joint paid event without sacrificing win or top2 discrimination.",
            "objective": "Blend race-average ordered top-3 PL (85%) and depth-normalized unordered exact HJC paid-set PL (15%) where fully certified and exactly reconciled with prior PL rank labels; ordinary objective otherwise. Earlier labels only, no inference feature change.",
            "reference": "Exact signed deployed long v4 75% / category PL 25% probability mix; same unchanged correction analogue and upstream root.",
            "annual_panel": [f"{YEAR}-01-01", f"{YEAR}-12-31"],
            "census": census[YEAR],
            "race_ids": sorted(target.race_id.unique()),
            "windows": windows,
            "seed_epochs_batch": [model.SEED, model.EPOCHS, model.BATCH],
            "weights": {
                "category_probability_share": CATEGORY_SHARE,
                "auxiliary_objective_share": PAID_SHARE,
            },
            "pre_gradient_retries": {
                "registration_shas": previous_attempts,
                "cause": [
                    "Nullable unmatched historic rank",
                    "Historic certified rank disagreements or absences",
                ],
                "protocol": "No gradients or held scores in either attempt. Unreconciled historical races receive original ordered loss deterministically.",
            },
            "model_contract_sha": contract["registration_sha"],
            "factorial_report_sha": factorial["report_sha"],
            "historical_reference_report_sha": prior["report_sha"],
            "published_correction_report_sha": stock["report_sha"],
            "reuse": "Same dates already used for previous turf research; one candidate frozen before its scores. Exact full-field intersection with available signed correction inputs.",
            "primary_gate": "All of win NLL, top2 Brier, official paid-place Brier must improve raw and after the same dated historical correction graph.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    registration_path = store.write_json("registration.json", registration)

    training = pd.read_parquet(paths["long-rival-training.parquet"])
    training = flat._order(
        training.loc[training.track_code.eq(1) & training.race_date.ge("2016-01-01")]
    )
    archive = pd.read_parquet(
        paths["turf-archive-paired-inputs.parquet"],
        filters=[
            ("race_date", ">=", f"{YEAR}-01-01"),
            ("race_date", "<", "2025-01-01"),
        ],
    )
    archive = flat._join(
        target[[*KEYS, *LABELS]],
        archive,
        [name for name in archive if name not in {*KEYS, *LABELS}],
    )
    labels = pd.read_parquet(
        feature,
        columns=[*KEYS, "place", "place_training_eligible", "finish_order"],
        filters=[("race_date", ">=", "2016-01-01"), ("race_date", "<", ANCHORS[0])],
    ).rename(
        columns={
            "place": "official_paid",
            "place_training_eligible": "official_place_eligible",
            "finish_order": "official_finish_order",
        }
    )
    c.require(labels.race_date.max() < ANCHORS[0], "TURF_CATEGORY_PAID_SET_LABEL_TIME")
    # Audit all official races to account for fields without an exact input and correction witness.
    official_year = pd.read_parquet(
        ledger,
        columns=[*KEYS, "track_code"],
        filters=[
            ("race_date", ">=", f"{YEAR}-01-01"),
            ("race_date", "<", "2025-01-01"),
            ("track_code", "=", 1),
        ],
    )
    counts = {"official_races": int(official_year.race_id.nunique()), **census[YEAR]}
    before, checks = [], {}
    splits = {
        rules["anchor"]: parent.train._split(
            training, "flat", rules, config, training.race_date.max()
        )
        for rules in windows
    }
    targets, support = {}, {}
    for stamp, (learn, _) in splits.items():
        targets[stamp], support[stamp] = _paid_targets(learn, labels)
    support_file = store.write_json(
        "training-paid-coverage.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fit_support": support,
            },
            "coverage_sha",
        ),
    )
    print(support, flush=True)
    if register_only:
        return registration_path
    for rules in windows:
        stamp = rules["anchor"]
        learn, tune = splits[stamp]
        rows = fitting._rows_for_fold(archive, rules)
        paired = fitting._rows_for_fold(target, rules)
        item = frozen_weights[stamp]
        vocab = category._vocab(learn, categories)
        c.require(list(vocab) == item["encoding"], "TURF_CATEGORY_PAID_SET_VOCAB")
        root = annual._forecast(paired, frozen.LONG)
        reference = annual._forecast(paired, frozen.BOTH)
        branch = _project(
            rows,
            [np.array(w) for w in item["weights"]],
            item["temperatures"],
            features,
            vocab,
        )
        gap = annual._assert_vectors(
            (1 - CATEGORY_SHARE) * root + CATEGORY_SHARE * branch, reference
        )
        print(stamp, "starting exact one-thread category paid-set fit", flush=True)
        weights, temp, evidence = _fit(learn, tune, features, vocab, targets[stamp])
        c.require(
            evidence["updates"] == item["updates"], "TURF_CATEGORY_PAID_SET_UPDATES"
        )
        alternative = _project(rows, weights, temp, features, vocab)
        np.testing.assert_array_equal(
            alternative,
            _project(rows.assign(**parent.ODDS_PROBES), weights, temp, features, vocab),
        )
        path = store.write_json(
            f"fits/{stamp}.json",
            {
                "weights": [w.tolist() for w in weights],
                "temperatures": temp,
                "encoding": vocab,
                "registration_sha": registration["registration_sha"],
            },
        )
        candidate = (1 - CATEGORY_SHARE) * root + CATEGORY_SHARE * alternative
        before.append(
            annual._with_predictions(
                annual._with_predictions(
                    rows[[*KEYS, *LABELS]], reference, "raw_deployed"
                ),
                candidate,
                "raw_candidate",
            )
        )
        checks[stamp] = {
            "train_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "train_rows": len(learn),
            "calibration_rows": len(tune),
            "held_races": int(rows.race_id.nunique()),
            "deployed_raw_rebuild_max_gap": gap,
            "model_sha": c.file_sha(path),
            **evidence,
        }
        print(stamp, "category paid-set fit complete", flush=True)

    scored = flat._order(pd.concat(before, ignore_index=True))
    pd.testing.assert_frame_equal(target[KEYS], scored[KEYS], check_dtype=False)
    raw_file = store.write_parquet("raw-paired-predictions.parquet", scored)
    raw_receipt = store.write_json(
        "raw-receipt.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fits": checks,
                "training_paid_coverage_file_sha": c.file_sha(support_file),
                "tape_sha": c.file_sha(raw_file),
                "gradient_max_gap": derivative_gap,
            },
            "receipt_sha",
        ),
    )
    print(
        "two category fits complete; starting historical correction replay", flush=True
    )
    expected = annual._year(pd.read_parquet(prior_path), YEAR)
    pd.testing.assert_frame_equal(
        expected[[*KEYS, *LABELS]], scored[[*KEYS, *LABELS]], check_dtype=False
    )
    np.testing.assert_array_equal(
        annual._forecast(scored, "raw_deployed"),
        annual._forecast(expected, f"raw_{annual.CANDIDATE}"),
    )
    canonical = annual._public_roots(pins)[YEAR]
    correction, recent, form, cards = annual._annual_reference(
        manifest, ancestry, v13, pins
    )
    source = correction[YEAR]
    parity = {}
    for arm in ("deployed", "candidate"):
        raw = annual._forecast(scored, f"raw_{arm}")
        probabilities, decisions, _ = annual._inject(
            target, source, recent, form, cards, canonical, raw
        )
        poisoned_source = {
            **source,
            "card": source["card"].assign(**parent.ODDS_PROBES),
        }
        mutated, _, _ = annual._inject(
            target,
            poisoned_source,
            recent,
            form,
            cards.assign(**parent.ODDS_PROBES),
            canonical,
            raw,
        )
        np.testing.assert_array_equal(probabilities, mutated)
        scored = annual._with_predictions(scored, probabilities, f"corrected_{arm}")
        parity[arm] = {
            stage: {
                "changed": item["fields_changed"],
                "fallback": len(item["held_by_race"]),
            }
            for stage, item in decisions.items()
        }
    parity["deployed_corrected_max_gap"] = annual._assert_vectors(
        annual._forecast(scored, "corrected_deployed"),
        annual._forecast(expected, f"corrected_{annual.CANDIDATE}"),
    )
    tape = store.write_parquet("historical-paired-predictions.parquet", scored)
    periods = {
        "full_year": scored,
        **{w["anchor"]: fitting._rows_for_fold(scored, w) for w in windows},
    }
    results = {
        name: {stage: _score(rows, stage) for stage in ("raw", "corrected")}
        for name, rows in periods.items()
    }
    passes = all(value["all_three"] for value in results["full_year"].values())
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "raw_receipt_file_sha": c.file_sha(raw_receipt),
                "reports": results,
                "fits": checks,
                "counts": counts,
                "correction_parity": parity,
                "paired_tape_sha": c.file_sha(tape),
                "same_day_jra_odds_mutation_bitwise": True,
                "previously_unused_dates": False,
                "saved_morning_evaluated_races": 0,
                "historical_gate_passed": passes,
                "production_changed": False,
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, args.register_only), flush=True)
