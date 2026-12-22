"""Refit both dirt rank components with a fixed unordered official place reward."""

from __future__ import annotations

import argparse
from datetime import date
from itertools import combinations, permutations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_dirt_finish_margin_2023_replay as margin_2023
from . import stable_goal_annual_dirt_graph_extend_2023 as correction_source
from . import stable_goal_availability_train as fitting

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-annual-dirt-paid-set-20261205-v1")
SHARE = 0.15
START, STOP = "2023-01-01", "2024-01-01"
CURRENT, CANDIDATE, STOCK = "current_margin50", "unordered_paid_set15", "legacy_v16"
ARMS = (CURRENT, CANDIDATE)
TARGET, AVAILABLE = "official_hjc_paid", "official_hjc_place_eligible"
correction = correction_source.prior


def _set_lane(scores, members):
    """Exact log-sum over PL prefixes with fixed unordered paid runners."""
    depth = members.shape[1]
    count, size = scores.shape
    fields = np.arange(count)
    selections = tuple(permutations(range(depth)))
    path_log = np.zeros((len(selections), count))
    path_d = np.zeros((len(selections), count, size))
    path_h = np.zeros_like(path_d)
    for k, sequence in enumerate(selections):
        remaining = np.ones(scores.shape, dtype=bool)
        for slot in sequence:
            member = members[:, slot]
            with_removed = np.where(remaining, scores, -np.inf)
            normalizer = logsumexp(with_removed, axis=1)
            p = np.exp(with_removed - normalizer[:, None])
            path_log[k] += scores[fields, member] - normalizer
            path_d[k] += p
            path_d[k, fields, member] -= 1
            path_h[k] += p * (1 - p)
            remaining[fields, member] = False
    set_log = logsumexp(path_log, axis=0)
    posterior = np.exp(path_log - set_log)
    # Expected conditional curvature is a positive upper bound; the exact
    # mixture Hessian subtracts a nonnegative posterior gradient variance.
    return (
        -set_log / depth,
        np.einsum("kf,kfn->fn", posterior, path_d) / depth,
        np.einsum("kf,kfn->fn", posterior, path_h) / depth,
    )


def _derivatives():
    checks, normalize = [], []
    rng = np.random.default_rng(391)
    for size, depth in ((4, 2), (5, 3), (9, 3)):
        x = rng.normal(size=(2, size))
        label = np.asarray([rng.choice(size, depth, replace=False) for _ in x])
        objective, delta, diagonal = _set_lane(x, label)
        reversed_outcomes = _set_lane(x, label[:, ::-1])
        for a, b in zip((objective, delta, diagonal), reversed_outcomes, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
        np.testing.assert_allclose(delta.sum(axis=1), 0, atol=1e-14, rtol=0)
        c.require((diagonal >= 0).all(), "DIRT_PAID_SET_CURVATURE")
        trials = []
        for i, j in np.ndindex(x.shape):
            point = x[i, j]
            x[i, j] = point + 1e-6
            high = _set_lane(x, label)[0].sum()
            x[i, j] = point - 1e-6
            low = _set_lane(x, label)[0].sum()
            x[i, j] = point
            trials.append(abs((high - low) / 2e-6 - delta[i, j]))
        c.require(max(trials) < 2e-9, "DIRT_PAID_SET_NUMERIC_GRADIENT")
        checks.extend(trials)
        weights = [
            np.exp(-depth * _set_lane(x, np.tile(member, (len(x), 1)))[0])
            for member in combinations(range(size), depth)
        ]
        total = np.sum(weights, axis=0)
        np.testing.assert_allclose(total, 1.0, atol=1e-14, rtol=0)
        normalize.extend(abs(total - 1))
    return {
        "positions": len(checks),
        "max_gradient_error": max(checks),
        "max_set_probability_partition_gap": max(normalize),
    }


def _groups(learn):
    counts = flat.refinement.odds.sizes_from_ids(learn.race_id.to_numpy())
    starts = np.r_[0, counts.cumsum()[:-1]]
    eligible = learn[AVAILABLE].to_numpy(bool, na_value=False)
    paid = learn[TARGET].to_numpy(bool, na_value=False)
    dirt = learn.track_code.eq(2).to_numpy(bool)
    certified = np.logical_and.reduceat(eligible & dirt, starts)
    depth = np.add.reduceat(paid, starts)
    usable = certified & np.isin(depth, (2, 3))
    c.require(
        usable.any()
        and np.isin(depth[certified], (2, 3)).all()
        and np.logical_or.reduceat(dirt, starts).sum() >= usable.sum(),
        "DIRT_PAID_SET_HJC_DEPTH",
    )
    batches = []
    for amount, members in sorted(set(zip(counts[usable], depth[usable], strict=True))):
        row_ids = starts[
            usable & (counts == amount) & (depth == members), None
        ] + np.arange(amount)
        paid_ids = np.nonzero(paid[row_ids])[1].reshape(-1, members)
        batches.append((row_ids, paid_ids))
    return batches, {
        str(k): int(np.count_nonzero(usable & (depth == k))) for k in (2, 3)
    }


def _augment(original, groups):
    ranks, current = original

    def objective(score, data):
        direction, hessian = current(score, data)
        for row_index, paid in groups:
            _, d, h = _set_lane(score[row_index], paid)
            direction[row_index] = (1 - SHARE) * direction[row_index] + SHARE * d
            hessian[row_index] = (1 - SHARE) * hessian[row_index] + SHARE * h
        return direction, np.maximum(
            hessian, flat.refinement.rank.race.PROFILE["hessian_floor"]
        )

    return ranks, objective


def _counterfactual_objectives(learn, anchor, groups):
    flat_parts = flat.refinement._weighted_objective(
        learn, "reference_residual", None, anchor.year
    )
    margin_parts = parent.margin._objective(
        learn, parent.margin.ARMS[parent.adopted.MARGIN]
    )
    return {
        parent.adopted.CONTROL: _augment(flat_parts, groups),
        parent.adopted.MARGIN: _augment(margin_parts, groups),
    }


def _file(base, name, digest, pins):
    return flat._checked_file(base / name, digest, pins)


def _files_from_paths(base, paths, pins):
    return {
        Path(name).name: _file(base, name, digest, pins)
        for name, digest in paths.items()
    }


def _booster(files):
    return lgb.Booster(model_file=str(files["model.txt"])), c.read(
        files["model-inputs.json"]
    )


def _reference_2023(windows, pins):
    read = flat.production._doc
    raw_plan = read(margin_2023.OUT / "registration.json", "registration_sha", pins)
    margin = read(margin_2023.OUT / "report.json", "report_sha", pins)
    old_base = read(margin_2023.SOURCE / "report.json", "report_sha", pins)
    old_plan = read(margin_2023.SOURCE / "registration.json", "registration_sha", pins)
    c.require(
        margin["registration_sha"] == raw_plan["registration_sha"]
        and old_base["registration_sha"] == old_plan["registration_sha"]
        and raw_plan["anchors"] == old_plan["anchor_rules"] == windows
        and raw_plan["same_day_jra_odds"] is False
        and raw_plan["recipes"]["decisive_result_weight_half"]
        == {"control": 0.5, "decisive_result_weight": 0.5},
        "DIRT_PAID_SET_SIGNED_MARGIN50",
    )
    return {
        window["anchor"]: {
            parent.adopted.CONTROL: _files_from_paths(
                margin_2023.SOURCE, tree["small_leaves"]["files"], pins
            ),
            parent.adopted.MARGIN: _files_from_paths(
                margin_2023.OUT,
                margin["fits"][window["anchor"]][parent.adopted.MARGIN],
                pins,
            ),
        }
        for window, tree in zip(windows, old_base["models"], strict=True)
    }


def _data(pins):
    read, table = flat.production._doc, flat.production._table
    original = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    feature = flat.SOURCE / "features.parquet"
    origin = read(feature.with_name("registration.json"), "registration_sha", pins)
    training = table(
        fitting.OUT / "training_full.parquet",
        original["files"]["training_full.parquet"],
        pins,
    )
    training = flat._order(training.loc[training.race_date.lt(STOP)])
    cert = pd.read_parquet(
        flat._checked_file(feature, origin["sources"][str(feature)], pins),
        columns=[*KEYS, "place", "place_training_eligible", "finish_order"],
        filters=[("race_date", ">=", "2016-01-01"), ("race_date", "<", STOP)],
    )
    data = flat._join(
        training,
        cert.rename(
            columns={
                "place": TARGET,
                "place_training_eligible": AVAILABLE,
                "finish_order": "signed_margin_rank",
            }
        ),
        (TARGET, AVAILABLE, "signed_margin_rank"),
    )
    pd.testing.assert_series_equal(
        data.pop("signed_margin_rank"),
        data.finish_order,
        check_names=False,
        check_dtype=False,
        check_exact=True,
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    seal = read(teacher.with_name("manifest.json"), "release_sha", pins)
    _file(teacher.parent, teacher.name, seal["files"][teacher.name], pins)
    return data


def _graph_sources(pins):
    read, table = flat.production._doc, flat.production._table
    root = correction_source.OUT
    proof = read(root / "report.json", "report_sha", pins)
    old = read(correction.OUT / "report.json", "report_sha", pins)
    plan = read(correction.OUT / "registration.json", "registration_sha", pins)
    c.require(
        old["registration_sha"] == plan["registration_sha"]
        and proof["raw_and_stock_overlap_bitwise"]
        and proof["saved_morning_used"] is False
        and not proof["historical_native_emission"]
        and proof["chronology"]["2023"]["learn_last"] < START
        and all(
            proof["full_2023_stock_v12_v13"][k]["max_absolute_difference"] <= 1e-12
            for k in ("v12", "v13")
        ),
        "DIRT_PAID_SET_SIGNED_POST_CORRECTION",
    )
    witness = table(root / "predictions.parquet", proof["predictions_sha"], pins)
    expected = flat._order(
        witness.loc[witness.race_date.between(START, STOP, inclusive="left")]
    )
    c.require(
        expected.race_id.nunique() == 1561
        and set(expected.race_date.str[5:7]) == {f"{m:02d}" for m in range(1, 13)}
        and expected.place_training_eligible.all()
        and expected.groupby("race_id").place.sum().isin((2, 3)).all(),
        "DIRT_PAID_SET_CONTIGUOUS_COMPLETE_HJC",
    )
    path = _file(
        correction.OUT, "coefficients.json", old["files"]["coefficients.json"], pins
    )
    official = c.read(path)["2023"]
    return proof, plan, expected, official


def _development(pins):
    read = flat.production._doc
    source = correction.modern.OUT.with_name("stable-goal-dirt-srb-pace-20261205-v1")
    report = read(source / "raw-report.json", "report_sha", pins)
    path = _file(source, "archive.parquet", report["files"]["archive.parquet"], pins)
    data = pd.read_parquet(
        path,
        columns=[*KEYS, *LABELS],
        filters=[("race_date", ">=", "2024-01-01"), ("race_date", "<", "2026-01-01")],
    )
    c.require(not data.duplicated(KEYS).any(), "DIRT_PAID_SET_DEVELOPMENT_KEYS")
    splits = {}
    for year, rows in data.groupby(data.race_date.str[:4], sort=True):
        placed = rows.loc[rows.place_training_eligible].groupby("race_id").place.sum()
        splits[year] = {
            "races": rows.race_id.nunique(),
            "two_official_paid_places": int(placed.eq(2).sum()),
            "three_official_paid_places": int(placed.eq(3).sum()),
        }
    c.require(set(splits) == {"2024", "2025"}, "DIRT_PAID_SET_ONLY_MODERN_DESIGN")
    return splits, report["report_sha"]


def _prepare(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            fitting,
            parent.train,
            parent.margin,
            parent.adopted,
            correction,
            correction_source,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    audit, source = _development(pins)
    numeric = _derivatives()
    config = parent.train.policy()
    policy = parent.adopted.policy()
    c.require(
        policy["components"]
        == {parent.adopted.CONTROL: 0.5, parent.adopted.MARGIN: 0.5},
        "DIRT_PAID_SET_CONTROL_RECIPE",
    )
    windows = [parent.train.period(date(2023, month, 1), config) for month in (1, 7)]
    original_fits = _reference_2023(windows, pins)
    graph, graph_plan, expected, coefficient = _graph_sources(pins)
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    train = _data(pins)
    stock = train.loc[train.race_date.ge(START) & train.track_code.eq(2)]
    scores = expected[[*KEYS, *LABELS]]
    raw = flat._join(
        scores, stock, [name for name in stock if name not in {*KEYS, *LABELS}]
    )
    c.require(
        train.race_date.max() < STOP
        and not set(
            (TARGET, AVAILABLE, *parent.margin.TEACHER, *parent.ODDS_PROBES)
        ).intersection(contract["numeric"] + contract["categorical"]),
        "DIRT_PAID_SET_PREDICTOR_EMBARGO",
    )
    pd.testing.assert_frame_equal(
        raw[[*KEYS, *LABELS]], scores, check_exact=True, check_dtype=False
    )
    target_groups = {
        window["anchor"]: _groups(
            parent.train._split(train, "flat", window, config, train.race_date.max())[0]
        )[1]
        for window in windows
    }
    registered = c.seal(
        {
            "hypothesis": "An unordered officially paid place set provides a complementary target to a complete ordered podium. A fixed share can improve the joint paid placement distribution without adding predictors.",
            "fixed_objective": "For each certified whole dirt field, 85% legacy reference residual or decisive-margin PL objective plus 15% exact negative log sum of PL paths for the 2/3 officially paid runners in every possible order, divided by paid depth. Outside certified dirt use the identical legacy gradient and curvature.",
            "training_curvature": "Use exact gradient and posterior expected path diagonal, a positive upper bound on the exact diagonal.",
            "auxiliary_share": SHARE,
            "numerical_gradient_and_sanity": numeric,
            "field_hjc_coverage_in_training": target_groups,
            "development_label_semantics_only": audit,
            "development_source_report": source,
            "2023_fixed_candidate_selection_blind_window": [START, STOP],
            "global_reuse": "2023 was previously used in establishing margin50 and the v16 ancestor recipes. No 2023 loss was used to choose the proposed likelihood/share.",
            "official_field_census": sorted(scores.race_id.unique()),
            "folds": windows,
            "fixed_margin50_policy": policy,
            "archival_full_graph_source": graph["report_sha"],
            "stage_coefficients_chronology": graph["chronology"]["2023"],
            "same_day_jra_odds_in_prediction": False,
            "saved_morning_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    state = (
        config,
        contract,
        train,
        raw,
        original_fits,
        expected,
        graph_plan,
        coefficient,
    )
    return registered, state, pins


def _predict(rows, branch):
    return parent.adopted._predict_blend(rows, branch, 2)[HEADS].to_numpy(float)


def _fit(store, plan, state, pins):
    config, contract, training, actual, original_fits, signed_target, _, _ = state
    parts, receipts = [], {}
    for window in plan["folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        raw_learn, tune = parent.train._split(
            training, "flat", window, config, training.race_date.max()
        )
        learn = parent.margin._join_teacher(flat._order(raw_learn), pins)
        tune = flat._order(tune)
        rows = fitting._rows_for_fold(actual, window)
        fixed = {name: _booster(paths) for name, paths in original_fits[stamp].items()}
        baseline = _predict(rows, fixed)
        expected_cols = [f"raw_{correction.CANDIDATE}_{h}" for h in HEADS]
        old = flat._join(rows[KEYS], signed_target, expected_cols)[
            expected_cols
        ].to_numpy(float)
        np.testing.assert_array_equal(baseline, old)
        support, _ = _groups(learn)
        objectives = _counterfactual_objectives(learn, anchor, support)
        revised = {
            name: parent.train._fit_flat(
                learn, tune, contract, anchor, objective=objective
            )
            for name, objective in objectives.items()
        }
        for name, (model, spec) in revised.items():
            known, schema = fixed[name]
            c.require(
                model.num_trees() == known.num_trees()
                and spec["numeric"] == schema["numeric"]
                and spec["categorical"] == schema["categorical"]
                and spec["cat_maps"] == schema["cat_maps"],
                "DIRT_PAID_SET_MATCHED_COMPONENT_CONTRACT",
            )
        proposed = _predict(rows, revised)
        for name, baseline_matrix, fitted in (
            (CURRENT, baseline, fixed),
            (CANDIDATE, proposed, revised),
        ):
            corrupted = rows.assign(
                **{**parent.ODDS_PROBES, TARGET: False, AVAILABLE: False}
            )
            np.testing.assert_array_equal(_predict(corrupted, fitted), baseline_matrix)
        stage = rows[[*KEYS, *LABELS]].assign(
            **{
                f"{which}_{h}": values[:, idx]
                for which, values in ((CURRENT, baseline), (CANDIDATE, proposed))
                for idx, h in enumerate(HEADS)
            }
        )
        parts.append(stage)
        weights = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {name: ([model], spec) for name, (model, spec) in revised.items()},
        )
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "vintage": window,
                "training_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "official_paid_auxiliary_races": plan["field_hjc_coverage_in_training"][
                    stamp
                ],
                "actual_candidate_model_fits": len(revised),
                "existing_margin50_tape_reproduced_bitwise": True,
                "model_files": weights,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        print(stamp, "two paid-set rank models refit", flush=True)
    raw = flat._order(pd.concat(parts, ignore_index=True))
    pd.testing.assert_frame_equal(
        raw[[*KEYS, *LABELS]],
        signed_target[[*KEYS, *LABELS]],
        check_dtype=False,
        check_exact=True,
    )
    return raw, receipts


def _correct(data, state, pins):
    _, _, _, _, _, signed, proof, weights = state
    sources = correction.sources
    panels, cards, _ = sources.anchors(pins, correction.YEARS, correction.CUTOFF)
    panel = panels["2023"]
    pd.testing.assert_frame_equal(
        panel.rows[[*KEYS, *LABELS]],
        signed[[*KEYS, *LABELS]],
        check_dtype=False,
        check_exact=True,
    )
    global_ = sources.align(
        panel, sources.globals_(panels, pins, ("2023",))["2023"], HEADS
    )
    opponent, formal, evidence = sources.corrections(pins)
    c.require(
        evidence == proof["correction_sources"],
        "DIRT_PAID_SET_SIGNED_CORRECTION_HISTORY",
    )
    rule = correction.incident.EXPECTED_RULE
    key = tuple(rule[field] for field in ("family", "penalty", "mode"))
    coefficients = correction.Correction(
        np.asarray(weights["draw"]),
        np.asarray(weights["pace"]),
        np.asarray(weights["opponent"]),
        {key: np.asarray(weights["incident"])},
    )
    stock = correction.apply(panel, cards, opponent, formal, coefficients)
    np.testing.assert_allclose(
        stock["v13"],
        signed[[f"corrected_stock_{h}" for h in HEADS]].to_numpy(float),
        atol=1e-12,
        rtol=0,
    )
    stitched = data[[*KEYS, *LABELS]].copy()
    correction._append(stitched, STOCK, stock["v13"])
    prior = {}
    for name in ARMS:
        initial = sources.align(panel, data, [f"{name}_{h}" for h in HEADS])
        branch = correction.replace_global(panel, cards, global_, initial)
        forecast = correction.apply(branch, cards, opponent, formal, coefficients)
        altered = correction.apply(
            branch, cards.assign(**parent.ODDS_PROBES), opponent, formal, coefficients
        )
        for stage, vector in forecast.items():
            np.testing.assert_array_equal(vector, altered[stage])
        correction._append(stitched, name, forecast["v13"])
        if name == CURRENT:
            for stage in forecast:
                expected = signed[
                    [f"{stage}_{correction.CANDIDATE}_{h}" for h in HEADS]
                ].to_numpy(float)
                np.testing.assert_allclose(
                    expected, forecast[stage], atol=1e-12, rtol=0
                )
                prior[stage] = float(np.max(np.abs(expected - forecast[stage])))
    return stitched, prior


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    registered, state, pins = _prepare(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(store, registered, state, pins)
    corrected, parity = _correct(raw, state, pins)
    scored = {
        "raw_vs_margin50": fitting.measure(raw, reference=CURRENT, arms=ARMS),
        "corrected_vs_margin50": fitting.measure(
            corrected, reference=CURRENT, arms=ARMS
        ),
        "corrected_vs_legacy_v16": fitting.measure(
            corrected, reference=STOCK, arms=ARMS
        ),
    }
    qualified = all(
        all(delta < 0 for delta in scored[stage]["arms"][CANDIDATE]["delta"].values())
        for stage in ("raw_vs_margin50", "corrected_vs_margin50")
    )
    files = (
        store.write_parquet("2023-raw-predictions.parquet", raw),
        store.write_parquet("2023-corrected-predictions.parquet", corrected),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "candidate_blind_calendar_window": [START, STOP],
                "scores": scored,
                "before_and_after_all_three_improved": qualified,
                "actual_refits": sum(
                    fit["actual_candidate_model_fits"] for fit in fits.values()
                ),
                "fit_reports": {stamp: fit["fit_sha"] for stamp, fit in fits.items()},
                "exact_margin50_correction_witness_max_gaps": parity,
                "same_day_odds_mutation_bitwise_before_after": True,
                "same_day_outcome_flag_mutation_bitwise_before_prediction": True,
                "not_actual_historic_published_emission": True,
                "saved_morning_evaluated_races": 0,
                "production_changed": False,
                "files": {p.name: c.file_sha(p) for p in files},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
