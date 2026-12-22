"""Extend the locked turf comparison to January–December 2022."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_turf_v16 as annual
from . import stable_turf_goal_warmup as v2_warm
from . import stable_turf_transport_locked_replay as histories
from . import stable_turf_v3_early_vintages as old_warm

c, flat, frozen, p = annual.c, annual.flat, annual.frozen, annual.p
KEYS, HEADS, LABELS = annual.KEYS, annual.HEADS, annual.LABELS
OUT = annual.OUT.with_name("stable-goal-annual-turf-early-20261205-v1")
long, branch = frozen.long, frozen.rival
v3, v4, train = long.v3, long.v4, long.v4.train
rules, prior = v4.study, v4.prior
Y = "2022"
first, last = "2022-01-01", "2023-01-01"
BASE, CANDIDATE, PUBLIC = annual.ARMS
QUOTE_PROBE = long.PRICE_MUTATION


def _docs(pins):
    read, table = annual._frame, annual._table
    rationale = read(annual.OUT / "report.json", "report_sha", pins)
    plan = read(long.OUT / "registration.json", "registration_sha", pins)
    full = read(long.OUT / "inputs.json", "input_sha", pins)
    weights = c.read(
        flat._checked_file(
            long.OUT / "registered-vintages.json",
            full["files"]["registered-vintages.json"],
            pins,
        )
    )
    target = table(
        long.OUT / "long-rival-training.parquet",
        full["files"]["long-rival-training.parquet"],
        pins,
    )
    c.require(
        plan["registration_sha"] == full["registration_sha"]
        and full["full_rival_feature_parity"]["matched_bitwise"]
        and plan["candidate_training_start"] == "2007-01-01"
        and plan["control_training_start"] == "2016-01-01"
        and rationale["saved_morning_evaluated_races"] == 0,
        "GOAL_TURF_EARLY_REGISTRY",
    )
    embedding = read(branch.OUT / "registration.json", "registration_sha", pins)
    report = read(frozen.OUT / "report.json", "report_sha", pins)
    locked = read(frozen.OUT / "registration.json", "registration_sha", pins)
    previous_trial = table(
        frozen.OUT / "strict-archive-raw.parquet",
        report["files"]["strict-archive-raw.parquet"],
        pins,
    )
    c.require(
        report["registration_sha"] == locked["registration_sha"]
        and locked["branch_probability_share"] == 0.25
        and embedding["training_start"] == "2016-01-01"
        and previous_trial.race_date.min() >= last,
        "GOAL_TURF_EARLY_CANDIDATE_DATE_DISJOINT",
    )
    descriptors = [
        {key: value for key, value in layer.items() if key != "fit"}
        for layer in weights["v4"]["2023-07-01"]
    ]
    fixed_transport = {
        key: val
        for key, val in weights["v3"]["2023-07-01"][0].items()
        if key not in ("weights", "trained_through")
    }
    c.require(
        [layer["round"] for layer in descriptors] == v4.policy()["rounds"]
        and all(not layer["method"].endswith("tree") for layer in descriptors),
        "GOAL_TURF_EARLY_FIXED_V4_RECIPE",
    )
    return (
        plan,
        target,
        descriptors,
        fixed_transport,
        embedding,
        previous_trial.race_date.min(),
    )


def _support(roots, pins):
    read, table = annual._frame, annual._table
    previous = read(histories.OUT / "report.json", "report_sha", pins)
    older = table(
        histories.OUT / "predictions.parquet", previous["predictions_sha"], pins
    )
    old_receipt = read(old_warm.OUT / "report.json", "report_sha", pins)
    old = annual._year(
        table(
            old_warm.OUT / "predictions.parquet", old_receipt["prediction_sha"], pins
        ),
        "2019",
    )
    current = read(v2_warm.OUT / "report.json", "report_sha", pins)
    check = table(v2_warm.OUT / "warmup.parquet", current["predictions_sha"], pins)
    source = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    columns = list(
        dict.fromkeys([*rules.CARD, *prior.CARD, "track_code", "finish_order"])
    )
    original = flat.SOURCE / "features.parquet"
    cards = pd.read_parquet(
        flat._checked_file(original, source["sources"][str(original)], pins),
        columns=[*KEYS, *columns],
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2019-01-01"),
            ("race_date", "<", last),
        ],
    )
    tape = flat._order(
        pd.concat(
            [
                old[[*KEYS, *prior.LABELS, *HEADS]],
                older[[*KEYS, *prior.LABELS, *HEADS]],
                flat._join(check, roots, [name for name in prior.LABELS]),
            ],
            ignore_index=True,
        )
    )
    rows = flat._join(tape, cards, columns)
    c.require(
        not rows.duplicated(KEYS).any()
        and len(rows.loc[rows.race_date.str.startswith(Y)]) == len(check)
        and check.race_id.nunique() == current["warmup_races"]
        and roots.race_id.nunique() == current["warmup_races"]
        and set(rows.race_date.str[:4]) == {"2019", "2020", "2021", Y},
        "GOAL_TURF_EARLY_CARD_SUPPORT",
    )
    return rows, older, previous, current


def _clock_analogue(manifest, signed, old_turf, pins):
    # The published 2023 process used 2022 v14 as a parent-only warmup.
    # Applying that same structure one year back uses v14 of 2021 here.
    earlier, _, _ = annual.chronology._anchors(pins)
    panels, features, graph_history, _, rule = annual.previous._sources(pins)
    weights_all, raw_all = {}, {}
    for year in ("2021", Y):
        if year == "2021":
            before, learn_card, x_fit = earlier["2020"]
            current, card, x_eval = earlier["2021"]
        else:
            before, current = panels["2021"], panels[Y]
            learn_card, x_fit = features["2021"]
            card, x_eval = features[Y]
        clock = annual.matchup.residual._fit(before, x_fit, rule["penalty"])
        following = annual.chronology.turf.replay._incumbent(before, x_fit, clock)
        data, _ = annual.matchup._window_features(following, learn_card, graph_history)
        rule13 = annual.previous.RECIPE
        fitted = annual.matchup.residual._fit(
            following, data[rule13["family"]], rule13["penalty"]
        )
        p10, p13 = annual._v13_projection(
            current, card, x_eval, clock, fitted, graph_history
        )
        cutoff = str(before.days.max())
        c.require(
            (
                date.fromisoformat(str(current.days.min())) - date.fromisoformat(cutoff)
            ).days
            >= annual.matchup.LAG,
            "GOAL_TURF_EARLY_V10_V13_CUTOFF",
        )
        raw_all[year] = current.rows, p10, p13
        weights_all[year] = {
            "v7": current,
            "card": card,
            "x10": x_eval,
            "v10_fit": clock,
            "v13_fit": fitted,
            "v10_v13_fit_through": cutoff,
        }
    expected = old_turf["annual_training"][Y]
    hold = weights_all[Y]
    c.require(
        c.digest(hold["v10_fit"].tolist()) == expected["turf_clock_coefficients_sha"]
        and c.digest(hold["v13_fit"].tolist()) == expected["matchup_coefficients_sha"]
        and hold["v10_v13_fit_through"] == expected["training_last"],
        "GOAL_TURF_EARLY_V13_SIGNED_FITS",
    )
    target, p10, p13 = raw_all[Y]
    previous = annual._year(signed["v13"], Y)
    pd.testing.assert_frame_equal(target[KEYS], previous[KEYS], check_dtype=False)
    parity = {
        "v10_2022": annual._assert_vectors(p10, annual._forecast(previous, "baseline")),
        "v13_2022": annual._assert_vectors(
            p13, annual._forecast(previous, "candidate")
        ),
    }
    v16 = annual.v16
    proven, raw_form = v16._archive(c.ROOT, manifest["history_release_sha"])
    official_form = flat._checked_file(raw_form, proven["files"][raw_form.name], pins)
    form = pd.read_parquet(
        official_form,
        columns=v16.HISTORY_COLUMNS,
        filters=[("race_date", ">=", "2019-07-01"), ("race_date", "<", last)],
    )
    work = annual.p.forecast.dirt.t.HISTORY
    cards = pd.read_parquet(
        flat._checked_file(work, pins[str(work)], pins),
        columns=[*KEYS, *v16.research.CARD, *annual.v15.CONNECTIONS],
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2021-01-01"),
            ("race_date", "<", last),
        ],
    )
    v14s = {}
    for year, (candidate, stage10, stage13) in raw_all.items():
        rows, held, n = annual._v14_with_cards(candidate, cards, stage10, stage13)
        c.require(not held and n > 0, "GOAL_TURF_EARLY_REFERENCE_V14_COVERAGE")
        v14s[year] = rows
    warmup = annual._year(signed["v15"], Y)
    pd.testing.assert_frame_equal(warmup[KEYS], v14s[Y][KEYS], check_dtype=False)
    parity["v14_2022_parent_only_warmup"] = annual._assert_vectors(
        annual._forecast(v14s[Y]), annual._forecast(warmup)
    )
    fit15, ledger = annual._fit_v15(v14s["2021"], Y)
    fit16, through = annual._fit_v16(
        v14s["2021"], form.loc[form.race_date.lt(first)], cards, Y
    )
    c.require(
        str(ledger.race_date.max()) == through < Y,
        "GOAL_TURF_EARLY_LATE_CORRECTION_CUTOFF",
    )
    hold.update(
        v15_fit=fit15,
        v15_ledger=ledger,
        v16_fit=fit16,
        v15_fit_through=through,
        v16_fit_through=through,
    )
    return hold, graph_history, form, cards, parity


def _earlier_raw(pins):
    ex = annual.chronology.old22.VINTAGE
    report = annual._frame(ex / "report.json", "report_sha", pins)
    raw = annual._table(
        ex / "global/predictions.parquet",
        report["outputs"]["global/predictions.parquet"],
        pins,
    )
    paths = dict(
        zip(annual.raw_control.core.refine.rank.PREDICTIONS, HEADS, strict=True)
    )
    return flat._order(raw.rename(columns=paths))


def _fixed_v4(history, v3_values, layers):
    dates = history.race_date.str[:4]
    layout, legal = rules._layout_labels(history)
    panel = prior._panel(layout, v3_values)
    periods = {
        anchor: (learn & legal, test)
        for anchor, (learn, test) in prior._periods(
            panel, ("2020", "2021", "2022")
        ).items()
    }
    c.require(
        dates.min() == "2019" and dates.max() == Y,
        "GOAL_TURF_EARLY_V4_STARTING_SUPPORT",
    )
    learned = {stamp: [] for stamp in periods if stamp.startswith("2022")}
    for layer in layers:
        features = rules._basis(history, panel, layer["group"], layer["method"])
        opt = tuple(layer["option"])
        changed, model = prior._fit_step(
            panel, features, layer["method"], (opt,), periods
        )
        for stamp in learned:
            learned[stamp].append({**layer, "fit": model[stamp]})
        panel = prior._panel(layout, changed[opt])
    return panel, learned


def _trunk_sources(stamp, plan, proof, pins):
    results = {}
    for stream, files in proof["fits"][stamp].items():
        models = {
            Path(path).name: flat._checked_file(v2_warm.OUT / path, sha, pins)
            for path, sha in files.items()
        }
        import lightgbm as lgb

        results[stream] = (
            lgb.Booster(model_file=str(models["model.txt"])),
            c.read(models["model-inputs.json"]),
        )
        c.require(
            results[stream][1]["numeric"] == plan["architecture"][stream]["numeric"],
            "GOAL_TURF_EARLY_SIGNED_V2_LAYOUT",
        )
    return results


def _archive_compile(
    store,
    target,
    model_train,
    supports,
    early_v4,
    early_v3,
    panel,
    plan,
    branch_params,
    v2_reference,
    windows,
    pins,
    registration,
):
    arts, blocks = {}, []
    config = v4.train.policy()
    long_config = {
        **config,
        "history_from": {**config["history_from"], "flat": "2007-01-01"},
    }
    modern = flat._order(
        model_train.loc[
            model_train.track_code.eq(1) & model_train.race_date.ge("2016-01-01")
        ]
    )
    for window in windows:
        stamp = window["anchor"]
        stop = window["next_anchor"]
        learn, tune = train._split(
            model_train, "flat", window, long_config, model_train.race_date.max()
        )
        cat_learn, cat_tune = train._split(
            modern, "flat", window, config, modern.race_date.max()
        )
        rows = flat._order(
            target.loc[target.race_date.between(stamp, stop, inclusive="left")]
        )
        baseline = _trunk_sources(stamp, plan, v2_reference, pins)
        models, files = {}, {}
        for context, recipe in plan["architecture"].items():
            trained, spec = train._fit_flat(
                learn, tune, recipe, date.fromisoformat(stamp)
            )
            folder = f"fits/{stamp}/{context}"
            model = store.write_bytes(
                f"{folder}/model.txt", trained.model_to_string().encode()
            )
            inputs = store.write_json(f"{folder}/model-inputs.json", spec)
            for path in (model, inputs):
                files[str(path.relative_to(store.root))] = c.file_sha(path)
            models[context] = (trained, spec)
        feature_cols = branch_params["added_rival_features"]
        categories = branch_params["categorical_features"]
        vocab = branch._vocab(cat_learn, categories)
        weights, temperature, used_vocab, steps = branch._fit(
            cat_learn, cat_tune, feature_cols, vocab
        )
        category_path = store.write_json(
            f"fits/{stamp}/category-model.json",
            {
                "weights": [item.tolist() for item in weights],
                "temperature": temperature,
                "encoding": used_vocab,
                "adam_steps": steps,
            },
        )
        files[str(category_path.relative_to(store.root))] = c.file_sha(category_path)

        def calculate(card):
            ordinary, longer = [
                long._graph(card, model_set, [early_v3[stamp]], early_v4[stamp])
                for model_set in (baseline, models)
            ]
            sizes = flat.refinement.odds.sizes_from_ids(card.race_id.to_numpy())
            design = branch._design(card, feature_cols, used_vocab)
            score = branch.model._embedding(design, sizes, weights, True)[3]
            marginals = flat.refinement._marginals(
                score + flat.refinement._offset(card), sizes, temperature
            )
            return ordinary, (1 - frozen.WEIGHT) * longer[
                "v4"
            ] + frozen.WEIGHT * marginals

        raw, proposed = calculate(rows)
        odd_control, odd_candidate = calculate(rows.assign(**QUOTE_PROBE))
        np.testing.assert_array_equal(proposed, odd_candidate)
        for level in raw:
            np.testing.assert_array_equal(raw[level], odd_control[level])
        # Two independent constructions check exact calibrated v2 and the
        # same prior-only v4 recipe on the identical whole fields.
        aliases = {f"warm_{head}": head for head in HEADS}
        references = flat._join(rows[KEYS], supports, aliases)
        v2_delta = annual._assert_vectors(
            raw["v2"], references[list(aliases)].to_numpy()
        )
        v4_delta = annual._assert_vectors(
            raw["v4"], flat._join(rows[KEYS], panel.rows, HEADS)[HEADS].to_numpy()
        )
        stored = annual._with_predictions(rows[[*KEYS, *LABELS]], raw["v4"], BASE)
        blocks.append(annual._with_predictions(stored, proposed, CANDIDATE))
        arts[stamp] = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "window": window,
                "pooled_long_rows": len(learn),
                "turf_category_rows": len(cat_learn),
                "calibration_max_dates": [
                    tune.race_date.max(),
                    cat_tune.race_date.max(),
                ],
                "v2_signed_control_max_gap": v2_delta,
                "v4_two_construction_max_gap": v4_delta,
                "fit_files": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", arts[stamp])
        print(
            stamp, "2 actual long-trunk fits and 1 actual category PL fit", flush=True
        )
    return flat._order(pd.concat(blocks, ignore_index=True)), arts


def _precheck_target(model_train, official, signed_warm):
    before = annual._year(model_train.loc[model_train.track_code.eq(1)], Y)
    truth = annual._whole_targets(official, signed_warm)
    keys = annual._paired_keys(before, truth)
    census = (
        keys.groupby("race_id")
        .size()
        .rename("common")
        .to_frame()
        .join(before.groupby("race_id").size().rename("base"))
        .join(truth.groupby("race_id").size().rename("settled"))
    )
    use = census.index[census.common.eq(census.base) & census.common.eq(census.settled)]
    truth = flat._order(truth.loc[truth.race_id.isin(use)])
    known = flat._join(truth[KEYS], before, ["finish_order"])
    pd.testing.assert_series_equal(
        known.finish_order, truth.finish_order, check_dtype=False, check_exact=True
    )
    c.require(
        len(use) > 1450
        and set(truth.race_date.str[5:7]) == {f"{n:02d}" for n in range(1, 13)},
        "GOAL_TURF_EARLY_CONTINUOUS_CALENDAR",
    )
    return truth, before


def _prepare_v3(support, expected, transport, windows):
    folds = [
        train.period(date(y, m, 1), train.policy())
        for y in (2020, 2021)
        for m in (1, 7)
    ]
    base = flat.p.Panel(support)
    rebuilt, evidence = histories._replay(base, transport, [*folds, *windows])
    previous = annual._forecast(expected, "candidate")
    earlier = support.race_date.ge("2020-01-01") & support.race_date.lt(first)
    pd.testing.assert_frame_equal(
        support.loc[earlier, KEYS].reset_index(drop=True),
        expected[KEYS],
        check_dtype=False,
    )
    gap = annual._assert_vectors(rebuilt[earlier], previous)
    coefficients = {
        anchor: {
            **transport,
            "weights": evidence[anchor]["weights"],
            "trained_through": evidence[anchor]["fit_through"],
        }
        for anchor in (rule["anchor"] for rule in windows)
    }
    return rebuilt, coefficients, gap


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            annual.__file__,
            histories.__file__,
            v2_warm.__file__,
            branch.__file__,
            branch.model.__file__,
            v3.__file__,
            v4.__file__,
            v4.study.__file__,
            prior.__file__,
            train.__file__,
        )
    }
    plan, model_train, layers, transport, embedding, first_development = _docs(pins)
    manifest, signed, release, old_turf = annual._ancestry(pins)
    official = annual._year(signed["v13"], Y)[[*KEYS, *LABELS]]
    warmup = annual._year(signed["v16"], Y)
    target, predictor = _precheck_target(model_train, official, warmup)
    support, previous, _, warm = _support(official, pins)
    canonical = _earlier_raw(pins)
    windows = [train.period(date(2022, month, 1), train.policy()) for month in (1, 7)]
    registration = c.seal(
        {
            "fixed_period": {"start_inclusive": first, "end_exclusive": last},
            "first_original_fixed_recipe_evaluation": first_development,
            "independence_scope": "The 2022 calendar was never scored for this fixed 75% + 25% candidate. Annual profiles and ancestor recipes were designed against other reused archive outcomes; 2022 is not globally untouched.",
            "prior_only_folds": windows,
            "candidate": "Learning vintages rebuild frozen 2007+ rival trunk (75%) and 2016+ category PL (25%) with the same recipe.",
            "control": "Use signed 2016+ v2 race priors and derive fixed v3 and v4 layers from 2019–2021 and legal preceding half-year OOF rows.",
            "v16_analogue": "Signed 2022 raw/v7/v10/v13 and v14 from published warmup are reproduced. v15/v16 reuse current mathematics with 2021-only signed-ancestor warmup. No published 2022 v15/v16 corrected vector exists.",
            "whole_common_races": sorted(target.race_id.unique()),
            "registered_v4_layers": layers,
            "registered_v3_transport_without_coefficients": transport,
            "preexisting_annual_v16_source": release["report_sha"],
            "other_sources": dict(pins),
            "same_day_jra_win_and_place_odds": False,
            "saved_morning_scored": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    print("fixed exact 2022 census", target.race_id.nunique(), len(target), flush=True)

    v3_values, dated_v3, v3_gap = _prepare_v3(support, previous, transport, windows)
    panel, dated_v4 = _fixed_v4(support, v3_values, layers)
    context, graph, form, cards, parity = _clock_analogue(
        manifest, signed, old_turf, pins
    )
    regime = {
        stamp: {"trunk_v3": dated_v3[stamp], "v4": dated_v4[stamp]}
        for stamp in dated_v3
    }
    layer_path = store.write_json("dated-v3-v4-layers.json", regime)
    columns = [name for name in predictor if name not in {*KEYS, *LABELS}]
    upper = sorted(set(rules.CARD).union(prior.CARD).difference(columns, KEYS, LABELS))
    enriched = flat._join(flat._join(target, predictor, columns), support, upper)
    witnesses = support.rename(columns={head: f"warm_{head}" for head in HEADS})
    raw, fits = _archive_compile(
        store,
        enriched,
        model_train,
        witnesses,
        dated_v4,
        dated_v3,
        panel,
        plan,
        embedding,
        warm,
        windows,
        pins,
        registration,
    )
    pd.testing.assert_frame_equal(
        raw[KEYS], target[KEYS], check_dtype=False, check_exact=True
    )
    raw_public = annual._forecast(flat._join(raw[KEYS], canonical, HEADS))
    original = {
        PUBLIC: raw_public,
        BASE: annual._forecast(raw, BASE),
        CANDIDATE: annual._forecast(raw, CANDIDATE),
    }
    final = raw[[*KEYS, *LABELS]].copy()
    checked = {}
    for arm in annual.ARMS:
        corrected, held, stages = annual._inject(
            raw, context, graph, form, cards, canonical, original[arm]
        )
        final = annual._with_predictions(final, original[arm], f"raw_{arm}")
        final = annual._with_predictions(final, corrected, f"corrected_{arm}")
        checked[arm] = held
        for stage, values in stages.items():
            final = annual._with_predictions(final, values, f"{stage}_{arm}")
        if arm == PUBLIC:
            expected = flat._join(raw[KEYS], warmup, HEADS)
            parity["v14_2022_exact_candidate_census"] = annual._assert_vectors(
                stages["v14"], annual._forecast(expected)
            )
    c.require(
        all(not item["held_by_race"] for item in checked[PUBLIC].values()),
        "GOAL_TURF_EARLY_CANONICAL_FALLBACK",
    )
    scored = {}
    for phase in ("raw", "corrected"):
        names = [field for field in final if field.startswith(phase + "_")]
        frame = final[[*KEYS, *LABELS, *names]].rename(
            columns=lambda name: name.removeprefix(phase + "_")
        )
        scored[phase] = annual._evaluate(frame, corrected=phase == "corrected")
    saved = store.write_parquet("2022-v16-analogue-predictions.parquet", final)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "train_reports": {
                    stamp: receipt["fit_sha"] for stamp, receipt in fits.items()
                },
                "number_of_new_trunk_or_category_fits": 3 * len(fits),
                "scope": registration["fixed_period"],
                "races": raw.race_id.nunique(),
                "runners": len(raw),
                "race_days": raw.race_date.nunique(),
                "first_input_date": raw.race_date.min(),
                "last_input_date": raw.race_date.max(),
                "candidate_unused_by_previous_selection": True,
                "globally_unused_period": False,
                "outcome_score": scored,
                "v3_training_support_reference_max_gap": v3_gap,
                "canonical_reference_parity": parity,
                "latest_correction_fit_through": {
                    name: context[name]
                    for name in (
                        "v10_v13_fit_through",
                        "v15_fit_through",
                        "v16_fit_through",
                    )
                },
                "late_2022_corrected_vector_witness_available": False,
                "same_day_price_mutation_bitwise_at_both_foundations": True,
                "late_branch_fallback_stats": checked,
                "legacy_reference_v16_style_not_historical_serving": True,
                "saved_morning_evaluated_races": 0,
                "production_changed": False,
                "files": {path.name: c.file_sha(path) for path in (saved, layer_path)},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
