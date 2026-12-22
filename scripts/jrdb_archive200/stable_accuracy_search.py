"""Refit morning-only JRDB race models and replay frozen candidates by year."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184 import common

from . import stable_slot_search as core

refine, rank = core.refine, core.refine.rank
context = refine.context
ROOT = core.ROOT
DEVELOPMENT, REPLAY = 2024, (2025, 2026)
CHECKPOINTS = (40, 65)
FAMILIES = {
    "current_inputs": (),
    "current_without_reference_odds": (),
    "current_without_historical_odds": (),
    "current_without_odds": (),
    "field_strength": ("field",),
    "opponent_pace_and_draw": ("pace",),
    "changes_from_previous_race": ("change",),
    "form_consistency_and_course": ("form",),
    "historical_opponent_strength": ("opposition",),
    "pedigree_and_people": ("people",),
    "combined_jrdb": ("field", "pace", "change", "form", "opposition", "people"),
    "combined_without_market_signals": (
        "field",
        "pace",
        "change",
        "form",
        "opposition",
        "people",
    ),
}
ODDS_ABLATIONS = {
    "current_without_reference_odds": ("ref_",),
    "current_without_historical_odds": ("past_",),
    "current_without_odds": ("ref_", "past_"),
    "combined_without_market_signals": ("ref_", "past_"),
}
SHARED = {
    "joint": ((1, 1, 1), (1, 1, 1), None),
    "win_priority": ((0.65, 0.22, 0.13), (0.85, 1, 1.18), None),
    "recent_form": ((0.40, 0.30, 0.30), (0.85, 1, 1.18), 4),
}
HEADS = {"first": 0, "second": 1, "third": 2}
MODES = {
    **{name: (name,) * 3 for name in SHARED},
    "first_only": ("first", None, None),
    "second_only": (None, "second", None),
    "third_only": (None, None, "third"),
    "second_and_third": (None, "second", "third"),
    "independent_stages": ("first", "second", "third"),
}
RANKING = ("win_top1", "top2_top1", "place_top1", "winner_in_top3")
PROBABILITY = ("winner_nll", "top2_brier", "place_brier")
METRICS = RANKING + PROBABILITY
LAG = context.ability.LAG
_STATE = {}


def _available_facts(query, observations, cols):
    facts = observations[["horse_id", "race_date", *cols]].copy()
    facts["effective_on"] = pd.to_datetime(facts.pop("race_date")) + pd.Timedelta(
        days=LAG
    )
    core.REQUIRE(
        not facts.duplicated(["horse_id", "effective_on"]).any(),
        "ACCURACY_HORSE_DAY_DUPLICATE",
    )
    return context.ability._asof(
        query, facts, ["horse_id"], pd.to_datetime(query.race_date)
    )


def _rolling_last_three(values, ids):
    return (
        values.groupby(ids, sort=False, observed=True)
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
        .reindex(values.index)
    )


def _opposition(rows, form):
    history = form.sort_values(["horse_id", "race_date"], kind="stable").reset_index(
        drop=True
    )
    race = history.race_id
    size = history.groupby(race, sort=False).horse_id.transform("size")
    finish = history.finish_order.astype(float).where(history.abnormal_code.eq(0))
    quality = 1 - (finish - 1) / (size - 1).where(size.ge(2))
    history["ability_through_race"] = _rolling_last_three(quality, history.horse_id)
    prior = _available_facts(history, history, ["ability_through_race"])[
        "ability_through_race"
    ]
    total = prior.fillna(0).groupby(race, sort=False).transform("sum") - prior.fillna(0)
    count = prior.groupby(race, sort=False).transform("count") - prior.notna().astype(
        int
    )
    rival = total / count.where(count.ge(3))
    adjusted = quality + rival - 0.5
    history["opp_strength_last"] = rival
    history["opp_adjusted_last"] = adjusted
    history["opp_adjusted_mean3"] = _rolling_last_three(adjusted, history.horse_id)
    history["opp_surprise_last"] = adjusted - prior
    history["opp_skill_last3"] = history.ability_through_race
    names = [c for c in history if c.startswith("opp_")]
    attached = _available_facts(rows, history, names)
    by_race = attached.opp_adjusted_mean3.groupby(rows.race_id, sort=False)
    return attached.assign(
        opp_adjusted_vs_field=attached.opp_adjusted_mean3 - by_race.transform("median")
    )


def _feature_groups(rows, form):
    race = rows.race_id
    idm = rows.idm.astype(float)
    by_race = idm.groupby(race, sort=False)
    sd = by_race.transform("std").where(lambda v: v.gt(0))
    observed = by_race.transform("count")
    rivals = (
        by_race.transform("sum")
        .sub(idm.fillna(0))
        .div((observed - idm.notna().astype(int)).where(lambda v: v.ge(2)))
    )
    clock = rows.form_time_gap_km_mean3.astype(float)
    field = pd.DataFrame(
        {
            "field_idm_standard": (idm - by_race.transform("mean")) / sd,
            "field_other_idm": rivals,
            "field_idm_vs_others": idm - rivals,
            "field_idm_density": (observed / rows.field_size).astype(float),
            "field_clock_rank": clock.groupby(race, sort=False).rank(pct=True),
            "field_clock_spread": clock.groupby(race, sort=False).transform("std"),
        },
        index=rows.index,
    )
    early = rows.form_early_pos_frac_mean3.astype(float)
    late = rows.form_last3f_frac_mean3.astype(float)
    near_front = early.le(0.25).astype(int)
    runner_count = early.groupby(race, sort=False).transform(
        "count"
    ) - early.notna().astype(int)
    pressure = (
        near_front.groupby(race, sort=False).transform("sum") - near_front
    ) / runner_count.where(runner_count.ge(3))
    draw = (rows.horse_number - 1) / (rows.field_size - 1)
    pace = pd.DataFrame(
        {
            "pace_rival_front": pressure,
            "pace_front_draw": (0.5 - early) * (0.5 - draw),
            "pace_late_under_pressure": (0.5 - late) * pressure,
            "pace_early_under_pressure": (0.5 - early) * pressure,
            "pace_position_recovery": (
                early - rows.form_finish_frac_mean3.astype(float)
            ),
            "pace_post_fraction": draw,
        },
        index=rows.index,
    )
    names = "distance carried_weight joken_code grade_code jockey_id trainer_id idm track_code".split()
    prior = _available_facts(rows, rows, names).add_prefix("prior_")
    change = pd.DataFrame(
        {
            "change_distance_signed": rows.distance.astype(float)
            - prior.prior_distance.astype(float),
            "change_weight_signed": rows.carried_weight.astype(float)
            - prior.prior_carried_weight.astype(float),
            "change_idm_signed": idm - prior.prior_idm.astype(float),
        },
        index=rows.index,
    )
    for column in ("joken_code", "grade_code", "jockey_id", "trainer_id", "track_code"):
        prev = prior[f"prior_{column}"]
        change[f"change_{column}"] = (
            rows[column]
            .astype("string")
            .ne(prev.astype("string"))
            .where(rows[column].notna() & prev.notna())
            .astype("float64")
        )
    groups = {
        "field": field,
        "pace": pace,
        "change": change,
        "opposition": _opposition(rows, form),
    }
    added = {
        "form": ("rest_context", "history_consistency", "history_trend", "course_fit"),
        "people": ("pedigree_context", "people_context"),
    }
    cols = {key: list(group.columns) for key, group in groups.items()}
    cols.update(
        {
            key: [column for name in names for column in context.BLOCKS[name]]
            for key, names in added.items()
        }
    )
    return pd.concat([rows, *groups.values()], axis=1), cols


def proposals():
    return [
        {
            "family": family,
            "mode": mode,
            "trees": trees,
            "id": common.digest([family, mode, trees]),
        }
        for family, mode, trees in itertools.product(FAMILIES, MODES, CHECKPOINTS)
    ]


def _stage_models(family, mode):
    stages = MODES[mode]
    if family in ODDS_ABLATIONS:
        return tuple(name or "joint" for name in stages)
    return stages


def _read_inputs():
    prior = core.PRIOR / "features.parquet"
    form = refine.RELEASE / "form.parquet"
    source = core._sealed(core.PRIOR / "registration.json", "registration_sha")
    path = core.serving.refined_release_path(ROOT)
    release = core._sealed(path, "release_sha")
    active = core.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    core.REQUIRE(
        active["release_sha"] == release["release_sha"], "ACCURACY_BASELINE_NOT_ACTIVE"
    )
    spec = path.with_name("model-inputs.json")
    paths = (Path(__file__), prior, form, path, spec, core.PRIOR / "registration.json")
    refs = {str(p): common.file_sha(p) for p in paths}
    core.REQUIRE(
        all(refs[str(p)] == source["sources"][str(p)] for p in (prior, form))
        and refs[str(spec)] == release["files"][spec.name],
        "ACCURACY_SOURCE_CHANGED",
    )
    spec = common.read(spec)
    data = pd.read_parquet(prior)
    refs[str(path.with_name("model.txt"))] = common.file_sha(
        path.with_name("model.txt")
    )
    core.REQUIRE(
        refs[str(path.with_name("model.txt"))] == release["files"]["model.txt"],
        "ACCURACY_RELEASE_CHANGED",
    )
    return data, pd.read_parquet(form), spec, path, release, refs


def _baseline():
    rows, form, spec, path, release, refs = _read_inputs()
    rows, groups = _feature_groups(rows, form)
    base = {}
    for year, batch in core.historic_batches(path, release, refs):
        selected = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        core.REQUIRE(
            selected[core.KEYS].equals(batch.rows[core.KEYS]),
            "ACCURACY_BASELINE_FIELD_CHANGED",
        )
        base[year] = (batch.base, tuple(batch.scores / t for t in batch.temps))
    return rows, groups, spec, base, release, refs


def _objective(train, name, year):
    ranks, counts, starts, stages = rank._stage_layout(train)
    if name in SHARED:
        weights, temperatures, half_life = SHARED[name]
    else:
        weights = tuple(int(step == HEADS[name]) for step in range(3))
        temperatures, half_life = (1, 1, 1), None
    age = year - 2 - train.race_date.str[:4].astype(int).to_numpy()
    recent = np.exp2(-age / half_life) if half_life else 1
    steps = [
        (indices, winner, weight / sum(weights), temperature)
        for (indices, winner), weight, temperature in zip(
            stages, weights, temperatures, strict=True
        )
        if weight
    ]

    def objective(scores, _dataset):
        gradient, hessian = np.zeros_like(scores), np.zeros_like(scores)
        for risk, winner, weight, temperature in steps:
            probability = rank._stage_prob(scores / temperature, risk, counts, starts)
            gradient += weight / temperature * (probability - winner)
            hessian += weight / temperature**2 * probability * (1 - probability)
        return gradient * recent, np.maximum(
            hessian * recent, rank.race.PROFILE["hessian_floor"]
        )

    return ranks, objective


def _init(rows, groups, spec, year):
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(2016, year - 2)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    core.REQUIRE(
        train.race_date.max() < f"{year - 1}-01-01", "ACCURACY_TRAINING_BOUNDARY"
    )
    categories = spec["categorical"]
    vocabulary, observed = category_maps(train, categories)
    _STATE.update(
        train=train,
        test=test,
        groups=groups,
        spec={**spec, "cat_maps": vocabulary, "observed_categories": observed},
        year=year,
    )


def _fit_family(family, candidate_trials, model_dir):
    train, test, groups, spec, year = (
        _STATE[k] for k in ("train", "test", "groups", "spec", "year")
    )
    numeric = list(spec["numeric"])
    removed = ODDS_ABLATIONS.get(family, ())
    use_reference = "ref_" not in removed
    numeric = [name for name in numeric if not name.startswith(removed)]
    numeric += [name for key in FAMILIES[family] for name in groups[key]]
    cats = spec["categorical"]
    core.REQUIRE(
        len(set(numeric + cats)) == len(numeric + cats)
        and set(numeric + cats).isdisjoint(core.LABELS),
        "ACCURACY_INVALID_FEATURES",
    )
    spec = {**spec, "numeric": numeric}
    if model_dir is not None:
        model_store = ArtifactStore(model_dir / family)
        input_spec = {k: v for k, v in spec.items() if k != "temperatures"}
        model_store.write_json(
            "model-inputs.json",
            {**input_spec, "reference_offset": 0.65 if use_reference else 0},
        )
        model_store.write_json(
            "recipes.json",
            [
                {**trial, "stages": _stage_models(family, trial["mode"])}
                for trial in candidate_trials
            ],
        )
    train_x, test_x = [
        np.asfortranarray(design_matrix(data, spec)) for data in (train, test)
    ]
    offsets = (
        (refine._offset(train), refine._offset(test)) if use_reference else (None, 0)
    )
    required = {}
    for trial in candidate_trials:
        for name in _stage_models(family, trial["mode"]):
            if name is not None:
                required.setdefault(name, set()).add(trial["trees"])
    scores = {}
    for name, checkpoints in required.items():
        labels, objective = _objective(train, name, year)
        data = lgb.Dataset(
            train_x,
            label=labels,
            init_score=offsets[0],
            feature_name=numeric + cats,
            categorical_feature=cats,
        )
        booster = lgb.train(
            {
                **rank.PARAMS,
                "objective": objective,
                "num_leaves": 25,
                "learning_rate": 0.08,
                "min_data_in_leaf": 125,
                "lambda_l2": 10,
            },
            data,
            num_boost_round=max(checkpoints),
        )
        if model_dir is not None:
            model_store.write_bytes(f"{name}.txt", booster.model_to_string().encode())
        for trees in sorted(checkpoints):
            scores[name, trees] = (
                booster.predict(
                    test_x, raw_score=True, num_iteration=trees, num_threads=1
                )
                + offsets[1]
            )
        print(f"{year} {family} {name} {max(checkpoints)} trees", flush=True)
    return (
        family,
        scores,
        {
            "fits": len(required),
            "columns": numeric + cats,
            "training_last_day": train.race_date.max(),
            "training_runners": len(train),
        },
    )


def _events(rows, values, labels):
    sizes, win, top2, place, indices, slots = labels
    starts = np.r_[0, sizes.cumsum()[:-1]]
    counts = np.repeat(np.arange(len(sizes)), sizes)
    ids = rows.horse_number.to_numpy()
    paid = np.zeros(len(rows), dtype=bool)
    paid[indices] = place
    depth = np.ones(len(rows), dtype=int)
    depth[indices] = slots
    place_prob = values[np.arange(len(rows)), depth]

    def order(scores):
        return np.lexsort((ids, -scores, counts))

    winner_order = order(values[:, 0])
    winner_candidates = np.concatenate([winner_order[starts + i] for i in range(3)])
    place_best = order(place_prob)[starts]
    ev = {
        "win_top1": (win[winner_order[starts]], None),
        "top2_top1": (top2[order(values[:, 1])[starts]], None),
        "place_top1": (
            paid[place_best],
            np.add.reduceat(np.isin(np.arange(len(rows)), indices), starts) > 0,
        ),
        "winner_in_top3": (win[winner_candidates].reshape(3, -1).any(axis=0), None),
        "winner_nll": (
            np.add.reduceat(
                np.where(win, -np.log(np.maximum(values[:, 0], 1e-15)), 0), starts
            ),
            None,
        ),
        "top2_brier": (np.add.reduceat(np.square(values[:, 1] - top2), starts), sizes),
        "place_brier": (
            np.add.reduceat(
                np.where(
                    np.isin(np.arange(len(rows)), indices),
                    np.square(place_prob - paid),
                    0,
                ),
                starts,
            ),
            np.add.reduceat(np.isin(np.arange(len(rows)), indices), starts),
        ),
    }
    return {
        name: (
            np.asarray(signal, dtype=float),
            np.ones(len(sizes)) if count is None else np.asarray(count, dtype=float),
        )
        for name, (signal, count) in ev.items()
    }


def _summarize(events):
    return {
        name: float(values.sum() / count.sum())
        for name, (values, count) in events.items()
    }


def _day_bounds(events, baseline, days):
    _, ids = np.unique(days, return_inverse=True)
    n = len(np.unique(ids))
    sample = np.random.default_rng(20261130).integers(n, size=(4000, n))
    out = {}
    for metric in METRICS:
        values, count = events[metric]
        core.REQUIRE(
            np.array_equal(count, baseline[metric][1]), "ACCURACY_DIFFERENT_EVAL_ROWS"
        )
        delta = np.bincount(ids, weights=values - baseline[metric][0])
        denominator = np.bincount(ids, weights=count)
        vals = delta[sample].sum(axis=1) / denominator[sample].sum(axis=1)
        out[metric] = np.quantile(vals, [0.025, 0.975]).tolist()
    return out


def _compare(year, rows, groups, spec, baseline, grid, workers, store, *, replay):
    selected = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(drop=True)
    labels = refine.prev._fast_layout(selected)
    start = np.r_[0, labels[0].cumsum()[:-1]]
    days = selected.race_date.to_numpy()[start]
    base_p, base_scores = baseline
    baseline_events = _events(selected, base_p, labels)
    board, predictions = [], {}
    by_family = {
        family: [trial for trial in grid if trial["family"] == family]
        for family in dict.fromkeys(trial["family"] for trial in grid)
    }
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(rows, groups, spec, year)
    ) as pool:
        jobs = {
            family: pool.submit(
                _fit_family,
                family,
                trials,
                store.root / "2026/models" if year == 2026 else None,
            )
            for family, trials in by_family.items()
        }
        for family, job in jobs.items():
            fit_family, scores, meta = job.result()
            core.REQUIRE(fit_family == family, "ACCURACY_WRONG_RESULT_FAMILY")
            store.write_json(f"{year}/{family}-fit.json", meta)
            for trial in by_family[family]:
                raw = []
                for step, name in enumerate(_stage_models(family, trial["mode"])):
                    if name is None:
                        raw.append(base_scores[step])
                    else:
                        temp = SHARED[name][1][step] if name in SHARED else 1
                        raw.append(scores[name, trial["trees"]] / temp)
                p = core._marginals(raw, labels[0], (1, 1, 1))
                events = _events(selected, p, labels)
                item = {
                    **trial,
                    "metrics": _summarize(events),
                    "prediction_sha256": core._hash(p),
                }
                if replay:
                    item["delta_day_bootstrap95"] = _day_bounds(
                        events, baseline_events, days
                    )
                    predictions[trial["id"]] = p
                board.append(item)
    return (
        {
            "year": year,
            "races": len(start),
            "runners": len(selected),
            "days": len(set(days)),
            "baseline": _summarize(baseline_events),
            "candidates": board,
        },
        selected,
        predictions,
    )


def _select(development):
    board, incumbent = development["candidates"], development["baseline"]

    def best(metric, candidates):
        return min(
            candidates,
            key=lambda trial: (
                (-1 if metric in RANKING else 1) * trial["metrics"][metric],
                trial["metrics"]["winner_nll"],
                trial["id"],
            ),
        )

    winner_safe = [
        t
        for t in board
        if t["metrics"]["winner_nll"] <= incumbent["winner_nll"] + 0.003
    ]
    selected = {f"best_{name}": best(name, board)["id"] for name in METRICS}
    if winner_safe:
        selected["winner_top1_with_nll_guard"] = best("win_top1", winner_safe)["id"]
    for mode in MODES:
        target = {
            "first_only": "win_top1",
            "second_only": "top2_brier",
            "third_only": "place_brier",
            "second_and_third": "place_brier",
            "independent_stages": "place_brier",
        }.get(mode, "winner_nll")
        selected[f"best_{mode}"] = best(
            target, [trial for trial in board if trial["mode"] == mode]
        )["id"]
    return selected, [trial for trial in board if trial["id"] in set(selected.values())]


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, groups, spec, base, release, refs = _baseline()
    grid = proposals()
    reg = common.seal(
        {
            "incumbent": release["model"],
            "release_sha": release["release_sha"],
            "sources": refs,
            "development": DEVELOPMENT,
            "replays": REPLAY,
            "prior_holdout_use": "Retrospective. Previous model research inspected these years.",
            "training": "2016 through the end of evaluation year minus two. Fixed loss-to-probability decoding. No post-fit probability adjustment.",
            "market": "No same-race JRA market odds, filters or payout-based candidate selection. JRDB reference and past odds retained except in explicit ablation.",
            "odds_ablation_prefixes": ODDS_ABLATIONS,
            "odds_ablation_fallback": "An ablated variant's unspecified score stages use the shared fit on the same ablated inputs.",
            "availability": "Only known race card and JRDB history at least 7 days old. Historical workout archives are retrospective.",
            "families": FAMILIES,
            "added_features": groups,
            "modes": MODES,
            "shared_losses": SHARED,
            "checkpoints": CHECKPOINTS,
            "candidates": grid,
            "selection": "Choose by target or model structure on 2024 only.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    development, _, _ = _compare(
        DEVELOPMENT,
        rows,
        groups,
        spec,
        base[DEVELOPMENT],
        grid,
        workers,
        store,
        replay=False,
    )
    store.write_json("2024/results.json", development)
    selection, finalists = _select(development)
    frozen = common.seal(
        {"selection": selection, "candidates": finalists}, "selection_sha"
    )
    store.write_json("selection.json", frozen)
    print(f"{len(grid)} candidates, {len(finalists)} frozen for replay", flush=True)
    replays = {}
    for year in REPLAY:
        report, evaluated, predictions = _compare(
            year, rows, groups, spec, base[year], finalists, workers, store, replay=True
        )
        store.write_json(f"{year}/results.json", report)
        for name, p in predictions.items():
            store.write_parquet(
                f"{year}/predictions/{name}.parquet",
                evaluated[core.KEYS].assign(
                    **dict(zip(rank.PREDICTIONS, p.T, strict=True))
                ),
            )
        replays[str(year)] = report
    result = common.seal(
        {
            "registration_sha": reg["registration_sha"],
            "selection_sha": frozen["selection_sha"],
            "incumbent": release["model"],
            "release_sha": release["release_sha"],
            "grid_size": len(grid),
            "development_probability_outputs": len(
                {row["prediction_sha256"] for row in development["candidates"]}
            ),
            "selection": selection,
            "replays": replays,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = cli.parse_args()
    run(args.output, args.workers)
