"""Improve the adopted turf v3 in 100 sequential forward-fitted rounds."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_v3_early_vintages as history

admitted, old, flat, train, c = (
    history.admitted,
    history.study,
    history.flat,
    history.train,
    history.c,
)
KEYS, HEADS, METRICS = old.KEYS, old.HEADS, old.METRICS
OUT = old.OUT.with_name("stable-turf-v3-campaign-20261203-v1")
YEARS = ("2023", "2024", "2025", "2026")
START = "2023-01-01"
ROUND03 = old.OUT / "round-03"
LABELS = history.locked.LABELS
CONTEXT = (
    "field_size",
    "distance",
    "age",
    "form_surface_starts",
    "previous_days_ago",
    "early_observed_share",
    "early_pressure",
    "relative_idm_spread",
)

SIGNALS = {
    "class_transition": (
        "idm_vs_field",
        "relative_idm_gap",
        "last5_weighted_finish",
        "relative_idm_rank",
    ),
    "route_switch": (
        "form_last_same_surface",
        "form_last_distance_gap",
        "distance_clock",
        "band_surface_finish",
    ),
    "gate_and_pace": (
        "frame",
        "early_pressure",
        "early_position_vs_field",
        "late_advantage_under_pressure",
    ),
    "finishing_section": (
        "form_last3f_frac_mean3",
        "last5_late_mean",
        "form_finish_gain_frac_mean3",
        "surface_late",
    ),
    "form_reliability": (
        "last5_finish_sd",
        "last5_clock_sd",
        "last5_runs",
        "form_surface_starts",
    ),
    "rest_and_preparation": (
        "previous_days_ago",
        "cha_workout_days_ago",
        "workout_fresh_index",
        "rest_idm",
    ),
    "maturity_burden": (
        "carried_weight",
        "age",
        "form_surface_top3_mean3",
        "form_surface_starts",
    ),
    "local_specialism": (
        "course_surface_top3",
        "course_surface_count",
        "band_surface_count",
        "course_surface_finish",
    ),
    "lineage_evidence": (
        "sire_surface_distance_support",
        "sire_surface_distance_top3_advantage",
        "damsire_surface_distance_support",
        "damsire_surface_distance_top3_advantage",
    ),
    "connections_context": (
        "jockey_venue_surface_support",
        "jockey_venue_surface_top3_advantage",
        "trainer_age_surface_support",
        "trainer_age_surface_top3_advantage",
    ),
}
METHODS = (
    "continuous_exchange",
    "tails_exchange",
    "pace_conditioned_exchange",
    "trip_conditioned_exchange",
    "recency_exchange",
    "place_loss_exchange",
    "year_stability_exchange",
    "slot_ridge",
    "context_slot_ridge",
    "nonlinear_slot_tree",
)
ROUNDS = tuple((signal, method) for method in METHODS for signal in SIGNALS)
CARD = tuple(
    dict.fromkeys((*CONTEXT, *(col for group in SIGNALS.values() for col in group)))
)
RIDGE = (0.004, 0.020)
SHARE = (0.5, 1.0)
TREE_ROUNDS = 18


def _sha(probability):
    return hashlib.sha256(np.ascontiguousarray(probability).tobytes()).hexdigest()


def _panel(labels, base):
    return flat.p.Panel(labels.assign(**dict(zip(HEADS, base.T, strict=True))))


def _warm_sign(root, pins):
    read = flat.production._doc
    report = read(root / "report.json", "report_sha", pins)
    reg = read(root / "registration.json", "registration_sha", pins)
    c.require(
        report["registration_sha"] == reg["registration_sha"], "TURF_CAMPAIGN_WARM_SEAL"
    )
    return report, reg


def _adopted(pins):
    reg, run, layers = admitted._proof(pins, admitted.policy())
    config = admitted.policy()
    bundle = train.OUTPUT / admitted.FIRST / config["id"]
    report, receipt = _warm_sign(bundle, pins)
    c.require(
        receipt["goal_study_sha"] == run["report_sha"]
        and receipt["policy"] == config
        and report["status"] == "training_recipe_adopted"
        and report["saved_morning_replay_races"] == 56,
        "TURF_CAMPAIGN_CURRENT_V3_MISSING",
    )
    flat._checked_file(bundle / "transport.json", report["coefficients_sha"], pins)
    third = flat.production._doc(ROUND03 / "report.json", "report_sha", pins)
    c.require(
        third["report_sha"] == layers[0][0]["model_report_sha"],
        "TURF_CAMPAIGN_V3_RESEARCH_BINDING",
    )
    return report, third


def _card(source, keys, pins):
    path = flat.SOURCE / (
        "features.parquet"
        if source == "archive"
        else "morning-replay/morning-features.parquet"
    )
    if source == "archive":
        proof = flat.production._doc(
            flat.SOURCE / "registration.json", "registration_sha", pins
        )
        sha = proof["sources"][str(path)]
    else:
        proof = flat.production._doc(
            path.with_name("morning-inputs.json"), "morning_sha", pins
        )
        c.require(
            proof["odd_prices_at_target_used"] is False, "TURF_CAMPAIGN_MORNING_ODDS"
        )
        sha = proof["files"][path.name]["sha256"]
    flat._checked_file(path, sha, pins)
    written = pd.read_parquet(
        path,
        columns=[*KEYS, *CARD],
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", str(keys.race_date.min())),
            ("race_date", "<=", str(keys.race_date.max())),
        ],
    )
    return flat._join(keys, written, list(CARD))


def _source(pins, third, role):
    active, panels = flat.production.load(pins)
    archive, saved = panels["turf"]
    if role == "morning":
        targets = flat.p.Panel(saved).rows
    else:
        targets = flat.p.Panel(archive).rows
    file = flat._checked_file(
        ROUND03 / "predictions.parquet", third["predictions_sha"], pins
    )
    tag = third["adopted_research_recipe"]
    cols = [f"{tag}:{head}" for head in HEADS]
    tape = pd.read_parquet(
        file,
        columns=[*KEYS, *cols],
        filters=[("period", "==" if role == "morning" else "!=", "morning")],
    )
    if role == "morning":
        values = flat._join(targets[KEYS], tape, cols)[cols].to_numpy(float)
    else:
        report, _ = _warm_sign(old.warmup.OUT, pins)
        earliest = flat.production._table(
            old.warmup.OUT / "warmup.parquet", report["predictions_sha"], pins
        )
        warm = targets.race_date.lt(START)
        values = np.vstack(
            (
                flat._join(targets.loc[warm, KEYS], earliest, HEADS)[HEADS].to_numpy(
                    float
                ),
                flat._join(targets.loc[~warm, KEYS], tape, cols)[cols].to_numpy(float),
            )
        )
    labels = targets[[*KEYS, *LABELS]]
    return (
        _panel(labels, values),
        _card("morning" if role == "morning" else "archive", labels[KEYS], pins),
        active,
    )


def _signals(card, panel, reference, group, method):
    columns = SIGNALS[group]
    scaled, ranked = [], []
    for col in columns:
        values = old._num(card, col)
        ok = np.isfinite(values)
        count = np.add.reduceat(ok, panel.starts)[panel.races]
        rank = (
            pd.Series(values)
            .where(ok)
            .groupby(panel.races, sort=False)
            .rank()
            .to_numpy()
        )
        ranked.append(
            np.where(ok, (2 * rank - count - 1) / np.maximum(count - 1, 1), 0)
        )
        average = np.add.reduceat(np.where(ok, values, 0), panel.starts)[
            panel.races
        ] / np.maximum(count, 1)
        diff = np.where(ok, values - average, 0)
        scale = np.sqrt(
            np.add.reduceat(diff * diff, panel.starts)[panel.races]
            / np.maximum(count, 1)
        )
        scaled.append(np.tanh(diff / np.maximum(scale, 1e-9)))
    rp, sd = np.column_stack(ranked), np.column_stack(scaled)
    density = np.tanh(
        np.log(np.maximum(reference[:, 0] * panel.sizes[panel.races], 1e-8))
    )
    trip = np.tanh((old._num(card, "distance") - 1700) / 500)
    pace = np.tanh(np.nan_to_num(old._num(card, "early_pressure")))
    novices = old._num(card, "form_surface_starts")
    novices = 2 / (2 + np.nan_to_num(novices, nan=0).clip(0, 50))
    if method == "continuous_exchange":
        return sd
    if method == "tails_exchange":
        return np.column_stack((np.maximum(rp - 0.4, 0), np.minimum(rp + 0.4, 0)))
    if method == "pace_conditioned_exchange":
        return np.column_stack((rp * pace[:, None], rp * density[:, None]))
    if method == "trip_conditioned_exchange":
        return np.column_stack((sd * trip[:, None], rp * novices[:, None]))
    if method == "context_slot_ridge":
        return np.column_stack(
            (rp, rp * trip[:, None], rp * novices[:, None], sd * density[:, None])
        )
    if method == "nonlinear_slot_tree":
        return np.column_stack(
            (
                rp,
                sd,
                reference,
                density,
                trip,
                pace,
                novices,
                np.isfinite(np.column_stack([old._num(card, k) for k in columns])),
            )
        )
    return rp


def _periods(panel, years):
    day = panel.rows.race_date
    result = {}
    for year in years:
        for start in (date(int(year), 1, 1), date(int(year), 7, 1)):
            end = date(start.year + (start.month == 7), 1 if start.month == 7 else 7, 1)
            cutoff = (start - timedelta(days=old.LAG)).isoformat()
            learn = day.le(cutoff).to_numpy()
            test = (
                day.ge(start.isoformat()).to_numpy()
                & day.lt(end.isoformat()).to_numpy()
            )
            result[start.isoformat()] = (learn, test)
    return result


def _weights(panel, method):
    if method != "recency_exchange":
        return np.ones(len(panel.p))
    days = panel.rows.race_date.to_numpy(dtype="datetime64[D]")
    return np.exp2(-((days.max() - days).astype(int)) / 700)


def _exchange_moments(panel, design, method):
    base = panel.p
    weight = _weights(panel, method)
    _, win, top2, paid, idx, depth = panel.labels
    p = base[win, 0].clip(1e-12)
    x = design[win, 0] / p[:, None]
    f = ((-np.log(p)) * weight[win]).sum()
    first = -(x.T @ weight[win]) / f
    second = x.T @ (weight[win, None] * x) / f
    prioritize = (1, 2.5) if method == "place_loss_exchange" else (1, 1)
    for probability, basis, label, weights, multiplier in (
        (base[:, 1], design[:, 1], top2, weight, prioritize[0]),
        (base[idx, depth], design[idx, depth], paid, weight[idx], prioritize[1]),
    ):
        err = probability - label
        scale = max((weights * err**2).sum(), 1e-12)
        first += (2 * multiplier / scale) * (basis.T @ (weights * err))
        second += (2 * multiplier / scale) * (basis.T @ (weights[:, None] * basis))
    return first / (1 + sum(prioritize)), second / (1 + sum(prioritize))


def _exchange_fit(panel, basis, method, ridge):
    first, second = _exchange_moments(panel, basis, method)
    if (
        method == "year_stability_exchange"
        and str(panel.days[-1])[:4] != str(panel.days[0])[:4]
    ):
        years = panel.rows.race_date.str[:4].to_numpy()
        gradients = []
        for year in np.unique(years):
            loc = years == year
            if panel.rows.loc[loc, "race_id"].nunique() >= 100:
                sub = flat.p.Panel(panel.rows.loc[loc])
                gradients.append(_exchange_moments(sub, basis[loc], method)[0])
        if len(gradients) > 1:
            gradient = np.stack(gradients)
            agrees = np.all(np.sign(gradient) == np.sign(first), axis=0)
            first = np.where(
                agrees, np.sign(first) * np.min(np.abs(gradient), axis=0), first * 0.25
            )
    return old._coefficients(first, second, ridge)


def _slot_fit(panel, x, ridge):
    mass = old.reference._mass(panel.p)
    outcome = panel.outcomes
    normal = len(x)
    out = []
    for position in range(4):
        p = mass[:, position]
        grad = x.T @ (p - outcome[:, position]) / normal
        info = x.T @ (x * (p * (1 - p))[:, None]) / normal
        out.append(
            np.linalg.solve(info + ridge * np.eye(x.shape[1]), -grad).clip(-0.20, 0.20)
        )
    return np.asarray(out)


def _tree_design(x):
    return np.column_stack((np.repeat(x, 4, axis=0), np.tile(np.arange(4), len(x))))


def _tree_fit(panel, x):
    residual = (panel.outcomes - old.reference._mass(panel.p)).reshape(-1)
    data = lgb.Dataset(
        _tree_design(x), label=residual, categorical_feature=[x.shape[1]]
    )
    return lgb.train(
        {
            "objective": "regression",
            "num_leaves": 9,
            "min_data_in_leaf": 300,
            "learning_rate": 0.08,
            "lambda_l2": 10,
            "num_threads": 1,
            "verbosity": -1,
        },
        data,
        num_boost_round=TREE_ROUNDS,
    )


def _fit_step(panel, inputs, method, selections, period, base=None):
    """Fit each half from earlier rows and return signed-serializable parameter tapes."""
    forecasts = {choice: panel.p.copy() for choice in selections}
    estimators = {}
    kind = method.split("_")[-1]
    basis = old._swaps(panel, panel.p, inputs) if kind == "exchange" else inputs
    for vintage, (learn, test) in period.items():
        before = flat.p.Panel(panel.rows.loc[learn])
        evaluation = flat.p.Panel(panel.rows.loc[test])
        values = basis[learn]
        if kind == "tree":
            model = _tree_fit(before, values)
            estimators[vintage] = {
                "kind": "tree",
                "weights": model.model_to_string(),
                "through": str(before.days[-1]),
            }
            offset = (
                model.predict(_tree_design(basis[test]), num_threads=1)
                .reshape(-1, 4)
                .clip(-0.12, 0.12)
            )
            for choice in selections:
                forecasts[choice][test] = evaluation._balanced(choice[1] * offset)
        else:
            estimators[vintage] = {
                "kind": kind,
                "weights": {},
                "through": str(before.days[-1]),
            }
            for ridge in dict.fromkeys(choice[0] for choice in selections):
                if kind == "exchange":
                    learned = _exchange_fit(before, values, method, ridge)
                    shift = np.einsum("nkd,d->nk", basis[test], learned)
                else:
                    learned = _slot_fit(before, values, ridge)
                    shift = (basis[test] @ learned.T).clip(-0.20, 0.20)
                estimators[vintage]["weights"][str(ridge)] = learned.tolist()
                for choice in (q for q in selections if q[0] == ridge):
                    forecasts[choice][test] = (
                        panel.p[test] + choice[1] * shift
                        if kind == "exchange"
                        else evaluation._balanced(choice[1] * shift)
                    )
        for prediction in forecasts.values():
            evaluation.check(prediction[test])
    return forecasts, estimators


def _replay_step(panel, card, layer, vintage):
    signal, method, selection, estimators = layer
    fit = estimators[vintage]
    ridge, share = selection
    x = _signals(card, panel, panel.p, signal, method)
    if fit["kind"] == "exchange":
        basis = old._swaps(panel, panel.p, x)
        out = panel.p + share * np.einsum(
            "nkd,d->nk", basis, np.asarray(fit["weights"][str(ridge)])
        )
    elif fit["kind"] == "tree":
        model = lgb.Booster(model_str=fit["weights"])
        shift = (
            model.predict(_tree_design(x), num_threads=1)
            .reshape(-1, 4)
            .clip(-0.12, 0.12)
        )
        out = panel._balanced(share * shift)
    else:
        out = panel._balanced(
            share * (x @ np.asarray(fit["weights"][str(ridge)]).T).clip(-0.20, 0.20)
        )
    panel.check(out)
    return out


def _deltas(panel, forecast, years):
    result = {}
    for year in years:
        use = panel.rows.race_date.str[:4].eq(year).to_numpy()
        part = flat.p.Panel(panel.rows.loc[use])
        result[year] = old._compare(part, part.p, forecast[use])
    return result


def _tag(selection):
    return f"ridge-{selection[0]}-share-{selection[1]}"


def _iterate(store, initial, card, origin_sha):
    previous = origin_sha
    summaries, layers = [], []
    labels = initial.rows[[*KEYS, *LABELS]]
    panel = initial
    periods = _periods(panel, YEARS)
    for index, (signal, method) in enumerate(ROUNDS, 1):
        owner = ArtifactStore(store.root / f"round-{index:03d}")
        registered = c.seal(
            {
                "round": index,
                "signal": signal,
                "method": method,
                "previous_round_report_sha": previous,
                "comparison_sha": _sha(panel.p),
                "same_day_jra_odds_in_predictors": False,
            },
            "registration_sha",
        )
        owner.write_json("registration.json", registered)
        if (owner.root / "report.json").exists():
            report = c.sealed(c.read(owner.root / "report.json"), "report_sha")
            c.require(
                report["registration_sha"] == registered["registration_sha"],
                "TURF_CAMPAIGN_RESUME_REGISTRATION",
            )
            if report["working_adoption"]:
                path = flat._checked_file(
                    owner.root / "model.json", report["model_sha"], {}
                )
                estimators = c.read(path)["anchors"]
                selected = tuple(report["working_adoption"])
                forecast = owner.read_parquet(
                    "adopted.parquet", expected_sha=report["output_sha"]
                )[list(HEADS)].to_numpy(float)
                c.require(
                    _sha(forecast) == report["next_comparison_sha"],
                    "TURF_CAMPAIGN_RESUME_OUTPUT",
                )
        else:
            design = _signals(card, panel, panel.p, signal, method)
            selections = tuple(
                (ridge, share)
                for ridge in ((0.0,) if method.endswith("tree") else RIDGE)
                for share in SHARE
            )
            dev_p = {k: v for k, v in periods.items() if k[:4] in ("2024", "2025")}
            proposed, dev_parameters = _fit_step(
                panel, design, method, selections, dev_p
            )
            dev = {
                q: _deltas(panel, forecast, ("2024", "2025"))
                for q, forecast in proposed.items()
            }
            qualified = [
                q
                for q, detail in dev.items()
                if all(m["all_three_improved"] for m in detail.values())
            ]
            selected = min(
                qualified,
                key=lambda q: (
                    sum(m["mean_relative_change"] for m in dev[q].values()),
                    q,
                ),
                default=None,
            )
            selection = c.seal(
                {
                    "registration_sha": registered["registration_sha"],
                    "nominee": selected,
                    "development": {_tag(q): m for q, m in dev.items()},
                },
                "selection_sha",
            )
            owner.write_json("selection.json", selection)
            confirmation, output_sha, model_sha = None, None, None
            forecast = panel.p
            if selected is not None:
                confirm_p = {k: v for k, v in periods.items() if k not in dev_p}
                check, parameter = _fit_step(
                    panel, design, method, (selected,), confirm_p
                )
                result = check[selected]
                confirmation = _deltas(panel, result, ("2023", "2026"))
                if all(m["all_three_improved"] for m in confirmation.values()):
                    estimators = {**dev_parameters, **parameter}
                    forecast = result.copy()
                    dev_rows = (
                        panel.rows.race_date.str[:4].isin(("2024", "2025")).to_numpy()
                    )
                    forecast[dev_rows] = proposed[selected][dev_rows]
                    model_sha = c.file_sha(
                        owner.write_json("model.json", {"anchors": estimators})
                    )
                    output_sha = c.file_sha(
                        owner.write_parquet(
                            "adopted.parquet",
                            labels[KEYS].assign(
                                **dict(zip(HEADS, forecast.T, strict=True))
                            ),
                        )
                    )
                else:
                    selected = None
            report = c.seal(
                {
                    "registration_sha": registered["registration_sha"],
                    "selection_sha": selection["selection_sha"],
                    "development_candidates": len(selections),
                    "confirmation": confirmation,
                    "working_adoption": selected,
                    "validation_years": ["2023", "2026"],
                    "next_comparison_sha": _sha(forecast),
                    "output_sha": output_sha,
                    "model_sha": model_sha,
                },
                "report_sha",
            )
            owner.write_json("report.json", report)
        if report["working_adoption"]:
            panel = _panel(labels, forecast)
            layers.append((signal, method, selected, estimators))
        previous = report["report_sha"]
        summaries.append(
            {
                "round": index,
                "signal": signal,
                "method": method,
                "report_sha": previous,
                "working_adoption": report["working_adoption"],
                "trial_count": report["development_candidates"],
            }
        )
        if index % 10 == 0 or report["working_adoption"]:
            print(index, signal, method, "working promotions", len(layers), flush=True)
    return panel, summaries, layers


def _final_morning(pins, third, layers):
    panel, card, _ = _source(pins, third, "morning")
    labels = panel.rows[[*KEYS, *LABELS]]
    original = panel.p.copy()
    contaminated = card.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
    modified = panel
    for layer in layers:
        predicted = _replay_step(panel, card, layer, admitted.FIRST)
        check = _replay_step(modified, contaminated, layer, admitted.FIRST)
        np.testing.assert_array_equal(predicted, check)
        panel = _panel(labels, predicted)
        modified = _panel(labels, check)
    truth = flat.comparison._summary(
        {"saved": old.reference._observe(panel, panel.p, original)}, ("saved",)
    )
    return truth, labels[KEYS].assign(
        **{
            **dict(zip(HEADS, original.T, strict=True)),
            **{f"candidate_{h}": panel.p[:, i] for i, h in enumerate(HEADS)},
        }
    )


def _final_2019(pins, layers):
    report, _ = _warm_sign(history.OUT, pins)
    tape = flat.production._table(
        history.OUT / "predictions.parquet", report["prediction_sha"], pins
    )
    original = tape[[f"v3_{head}" for head in HEADS]].to_numpy(float)
    labels = tape[[*KEYS, *LABELS]]
    card = _card("archive", labels[KEYS], pins)
    initial = _panel(labels, original)
    folds = _periods(initial, ("2019",))
    changed = initial
    for name, method, candidate, _ in layers:
        x = _signals(card, changed, changed.p, name, method)
        predicted, _ = _fit_step(changed, x, method, (candidate,), folds)
        changed = _panel(labels, predicted[candidate])
    use = labels.race_date.ge("2019").to_numpy()
    test = _panel(labels.loc[use], original[use])
    stats = flat.comparison._summary(
        {"early": old.reference._observe(test, changed.p[use], original[use])},
        ("early",),
    )
    return stats, test.rows[[*KEYS, *HEADS]].assign(
        **{f"candidate_{h}": changed.p[use, i] for i, h in enumerate(HEADS)}
    )


@threadpool_limits.wrap(limits=1)
def run(output, work_only=False):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(q).resolve()): c.file_sha(q)
        for q in (__file__, history.__file__, old.__file__, admitted.__file__)
    }
    parent, third = _adopted(pins)
    initial, card, live = _source(pins, third, "archive")
    declaration = c.seal(
        {
            "source_sha": pins,
            "adopted_v3_sha": parent["report_sha"],
            "live_reference": live,
            "rounds": ROUNDS,
            "signals": SIGNALS,
            "methods": METHODS,
            "scope": "turf",
            "lag_days": old.LAG,
            "target_day_jra_odds_in_predictors": False,
            "decision": "2024–25 nomination; 2023 and 2026 archive govern working adoption; 2019 and saved morning evaluated only after the chain is locked",
            "working_adoption_is_research_only": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", declaration)
    final, rounds, layers = _iterate(store, initial, card, parent["report_sha"])
    lock = c.seal(
        {
            "registration_sha": declaration["registration_sha"],
            "rounds": rounds,
            "final_probability_sha": _sha(final.p),
            "working_promotions": len(layers),
        },
        "lock_sha",
    )
    store.write_json("locked-chain.json", lock)
    if work_only:
        return store.root / "locked-chain.json"
    history.run()
    early, early_tape = _final_2019(pins, layers)
    morning, morning_tape = _final_morning(pins, third, layers)
    files = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (
            ("2019-locked.parquet", early_tape),
            ("morning-locked.parquet", morning_tape),
        )
    }
    working_deltas = _deltas(initial, final.p, YEARS)
    qualified = bool(layers) and all(
        info["all_three_improved"]
        for info in (*working_deltas.values(), early, morning)
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "lock_sha": lock["lock_sha"],
                "registration_sha": declaration["registration_sha"],
                "working_years_vs_adopted": working_deltas,
                "fixed_2019_vs_adopted": early,
                "reused_saved_morning_vs_adopted": morning,
                "independent_morning": False,
                "same_day_odds_mutation_bitwise": True,
                "admissible_for_canonical_training": qualified,
                "adopted_v3_sha": parent["report_sha"],
                "confirmation_input_sha": pins,
                "files": files,
                "working_adoptions": len(layers),
                "rounds_completed": len(rounds),
                "trial_count": sum(r["trial_count"] for r in rounds),
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--work-only", action="store_true")
    args = cli.parse_args()
    print(run(args.output, args.work_only), flush=True)
