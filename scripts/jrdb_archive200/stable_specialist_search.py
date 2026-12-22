"""Refit grouped race, single-winner, and race-specialist forecasts using JRDB."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_accuracy_search as accuracy
from . import stable_recency_pedigree as pedigree

core, rank, refine, common = (
    accuracy.core,
    accuracy.rank,
    accuracy.refine,
    accuracy.common,
)
DEVELOPMENT, REPLAYS = 2024, (2025, 2026)
OBJECTIVES = ("joint", "winner_pair", "winner_binary", "lambda_win", "lambda_top3")
PANELS = ("incumbent_features", "combined", "experience", "experience_and_pedigree")
SCOPES = {
    "debut": "experience_and_pedigree",
    "lightly_raced": "experience_and_pedigree",
    "young": "experience_and_pedigree",
    "turf": "experience",
    "dirt": "experience",
    "sprint": "experience",
    "distance_change": "experience",
    "surface_change": "experience_and_pedigree",
}
CHECKPOINTS = (30, 50)
BLEND_WEIGHTS = (0.25, 0.50, 0.75, 1.0)
TEMPERATURES = (0.85, 1.0, 1.18)
STATE = {}


def _prior_experience(rows, form):
    history = (
        form.loc[~form.abnormal_code.isin([1, 2])]
        .sort_values(["horse_id", "race_date"], kind="stable")
        .reset_index(drop=True)
    )
    horse = history.groupby("horse_id", sort=False, observed=True)
    condition = history.groupby(["horse_id", "track_code"], sort=False, observed=True)
    venue = history.race_id.str[4:6].astype("string")
    history["venue_code"] = venue
    history["last_experience_date"] = pd.to_datetime(history.race_date)
    history["total_starts"] = horse.cumcount() + 1
    history["surface_starts"] = condition.cumcount() + 1
    history["venue_starts"] = (
        history.groupby(["horse_id", "venue_code"], sort=False).cumcount() + 1
    )
    history["last_surface"] = history.track_code
    history["last_distance"] = history.distance
    history["career_wins"] = horse.win.cumsum()
    history["career_top3"] = horse.top3.cumsum()
    prior = accuracy._available_facts(
        rows,
        history,
        [
            "total_starts",
            "career_wins",
            "career_top3",
            "last_surface",
            "last_distance",
            "last_experience_date",
        ],
    )
    dates = pd.to_datetime(rows.race_date)
    history["effective_on"] = history.last_experience_date + pd.Timedelta(
        days=accuracy.LAG
    )
    by_surface = accuracy.context.ability._asof(
        rows,
        history[
            [
                "horse_id",
                "track_code",
                "effective_on",
                "surface_starts",
                "last_experience_date",
            ]
        ],
        ["horse_id", "track_code"],
        dates,
    )
    by_venue = accuracy.context.ability._asof(
        rows,
        history[["horse_id", "venue_code", "effective_on", "venue_starts"]],
        ["horse_id", "venue_code"],
        dates,
    )
    observed = prior.total_starts.notna()
    known_surface = rows.track_code.notna() & prior.last_surface.notna()
    surface_change = rows.track_code.astype(float).ne(prior.last_surface.astype(float))
    data = pd.DataFrame(
        {
            "exp_starts": prior.total_starts,
            "exp_surface_starts": by_surface.surface_starts.fillna(0).where(observed),
            "exp_venue_starts": by_venue.venue_starts.fillna(0).where(observed),
            "exp_days_same_surface": (dates - by_surface.last_experience_date).dt.days,
            "exp_career_win_rate": (prior.career_wins + 0.15)
            / (prior.total_starts + 3),
            "exp_career_top3_rate": (prior.career_top3 + 0.65)
            / (prior.total_starts + 3),
            "exp_surface_changed": surface_change.where(known_surface).astype(float),
            "exp_distance_delta": rows.distance.astype(float)
            - prior.last_distance.astype(float),
            "exp_surface_share": by_surface.surface_starts.fillna(0).div(
                prior.total_starts
            ),
            "exp_venue_share": by_venue.venue_starts.fillna(0).div(prior.total_starts),
        },
        index=rows.index,
    )
    first_history_share = (
        data.exp_starts.notna().groupby(rows.race_id, sort=False).transform("mean")
    )
    reliable = np.sqrt(data.exp_starts / (data.exp_starts + 3))
    return data.assign(
        exp_field_history_share=first_history_share,
        exp_idm_reliability=rows.idm.astype(float) * reliable,
        exp_distance_switch_limited=data.exp_distance_delta.abs() * (1 - reliable),
    )


def _gates(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    values = rows.iloc[starts]
    debut = values.joken_code.eq("A1").fillna(False).to_numpy(dtype=bool)

    def fraction(mask):
        return np.add.reduceat(np.asarray(mask, dtype=bool), starts) / sizes

    return {
        "all": np.ones(len(sizes), dtype=bool),
        "debut": debut,
        "lightly_raced": (
            fraction(rows.exp_starts.between(1, 2).fillna(False)) >= 1 / 3
        )
        & ~debut,
        "young": fraction(rows.age.eq(2).fillna(False)) == 1,
        "turf": values.track_code.astype("string")
        .eq("1")
        .fillna(False)
        .to_numpy(dtype=bool),
        "dirt": values.track_code.astype("string")
        .eq("2")
        .fillna(False)
        .to_numpy(dtype=bool),
        "sprint": values.distance.le(1400).fillna(False).to_numpy(dtype=bool),
        "distance_change": fraction(rows.exp_distance_delta.abs().ge(300).fillna(False))
        >= 1 / 3,
        "surface_change": fraction(rows.exp_surface_changed.eq(1).fillna(False))
        >= 1 / 3,
    }


def proposals():
    fits = [(panel, "all", objective) for panel in PANELS for objective in OBJECTIVES]
    fits += [(panel, scope, "joint") for scope, panel in SCOPES.items()]
    return [
        {
            "id": common.digest([panel, scope, objective, rounds, weight]),
            "panel": panel,
            "scope": scope,
            "objective": objective,
            "rounds": rounds,
            "model_weight": weight,
        }
        for panel, scope, objective in fits
        for rounds in CHECKPOINTS
        for weight in BLEND_WEIGHTS
    ]


def _pair_components(scores, winner, counts, starts):
    contrast = scores - np.repeat(scores[winner], counts)
    off = np.where(winner, 0, expit(contrast)) / np.repeat(counts - 1, counts)
    second = np.where(winner, 0, expit(contrast) * expit(-contrast)) / np.repeat(
        counts - 1, counts
    )
    off[winner] = -np.add.reduceat(off, starts)
    second[winner] = np.add.reduceat(second, starts)
    return off, second


def _loss(train, name):
    ranks, counts, starts, stages = rank._stage_layout(train)
    if name == "winner_binary":
        return (ranks == 1).astype(np.int8), "binary", {}
    if name in ("lambda_win", "lambda_top3"):
        relevance = (ranks == 1).astype(np.int8) if name == "lambda_win" else 4 - ranks
        return (
            relevance,
            "lambdarank",
            {"lambdarank_truncation_level": 1 if name == "lambda_win" else 3},
        )

    def objective(scores, _dataset):
        gradient, hessian = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, winner), weight, temp in zip(
            stages, (0.4, 0.3, 0.3), TEMPERATURES, strict=True
        ):
            probability = rank._stage_prob(scores / temp, risk, counts, starts)
            gradient += weight / temp * (probability - winner)
            hessian += weight / temp**2 * probability * (1 - probability)
        if name == "winner_pair":
            pair_g, pair_h = _pair_components(
                scores / TEMPERATURES[0], stages[0][1], counts, starts
            )
            gradient = 0.55 * gradient + 0.45 * pair_g / TEMPERATURES[0]
            hessian = 0.55 * hessian + 0.45 * pair_h / TEMPERATURES[0] ** 2
        return gradient, np.maximum(hessian, rank.race.PROFILE["hessian_floor"])

    return ranks, objective, {}


def _input():
    rows, groups, spec, baseline, release, refs = accuracy._baseline()
    form_file = refine.RELEASE / "form.parquet"
    form = pd.read_parquet(form_file)
    features = _prior_experience(rows, form)
    rows = pd.concat([rows, features], axis=1)
    rows, blood, pedigree_meta = pedigree._pedigree_features(rows)
    current = spec["numeric"]
    combined = current + [
        c for group in accuracy.FAMILIES["combined_jrdb"] for c in groups[group]
    ]
    panels = {
        "incumbent_features": current,
        "combined": combined,
        "experience": combined + features.columns.tolist(),
        "experience_and_pedigree": combined
        + features.columns.tolist()
        + blood["conditions"],
    }
    cols = list(
        dict.fromkeys(
            [
                *core.KEYS,
                *core.LABELS,
                *spec["categorical"],
                *(c for fields in panels.values() for c in fields),
            ]
        )
    )
    core.REQUIRE(
        all(set(f).isdisjoint(core.LABELS) for f in panels.values()),
        "SPECIALIST_LABEL_AS_FEATURE",
    )
    for path in (
        Path(__file__),
        Path(accuracy.__file__),
        Path(pedigree.__file__),
        pedigree.LONG,
    ):
        refs[str(path)] = common.file_sha(path)
    return rows[cols], panels, spec, baseline, release, refs, pedigree_meta


def _init(train, test, panels, spec, year):
    sizes = rank.race.sizes_from_ids(train.race_id.to_numpy())
    STATE.update(
        train=train,
        test=test,
        panels=panels,
        spec=spec,
        year=year,
        gates=_gates(train, sizes),
        sizes=sizes,
        prepared={},
    )


def _fit(fit_key, rounds, artifact_root):
    panel, scope, objective = fit_key
    prepared = STATE["prepared"]
    if (panel, scope) not in prepared:
        train = (
            STATE["train"]
            .loc[np.repeat(STATE["gates"][scope], STATE["sizes"])]
            .reset_index(drop=True)
        )
        core.REQUIRE(train.race_id.nunique() >= 300, "SPECIALIST_TRAINING_SAMPLE_SMALL")
        numeric, cats = STATE["panels"][panel], STATE["spec"]["categorical"]
        vocab, observed = accuracy.category_maps(train, cats)
        spec = {
            "numeric": numeric,
            "categorical": cats,
            "cat_maps": vocab,
            "observed_categories": observed,
        }
        test = STATE["test"]
        x, xx = [
            np.asfortranarray(accuracy.design_matrix(f, spec)) for f in (train, test)
        ]
        prepared[panel, scope] = (
            train,
            spec,
            x,
            xx,
            refine._offset(train),
            refine._offset(test),
        )
        # The worker fits one scope at a time; cap the memory occupied by prior matrices.
        if len(prepared) > 2:
            del prepared[next(iter(prepared))]
    train, spec, x, xx, offset, test_offset = prepared[panel, scope]
    labels, method, extra = _loss(train, objective)
    groups = (
        rank.race.sizes_from_ids(train.race_id.to_numpy())
        if isinstance(method, str) and method == "lambdarank"
        else None
    )
    data = lgb.Dataset(
        x,
        label=labels,
        init_score=offset,
        group=groups,
        feature_name=spec["numeric"] + spec["categorical"],
        categorical_feature=spec["categorical"],
    )
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": method,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100 if scope != "all" else 125,
            "lambda_l2": 10,
            **extra,
        },
        data,
        num_boost_round=max(rounds),
    )
    if artifact_root is not None:
        fs = ArtifactStore(artifact_root / scope / panel / objective)
        fs.write_bytes("model.txt", model.model_to_string().encode())
        fs.write_json(
            "inputs.json",
            {**spec, "tested_rounds": sorted(rounds), "reference_offset": 0.65},
        )
    predictions = {
        n: model.predict(xx, raw_score=True, num_iteration=n, num_threads=1)
        + test_offset
        for n in sorted(rounds)
    }
    print(STATE["year"], scope, panel, objective, max(rounds), flush=True)
    return predictions, {
        "train_races": train.race_id.nunique(),
        "train_last_day": train.race_date.max(),
    }


def _compose(objective, scores, incumbent_scores, sized):
    if objective in ("winner_binary", "lambda_win"):
        # Binary log-odds conditioned on one winner form a race-wise softmax.
        stages = (scores, *incumbent_scores[1:])
    else:
        stages = tuple(scores / temp for temp in TEMPERATURES)
    return core._marginals(stages, sized, (1, 1, 1))


def _mix(base, candidate, race_mask, sizes, candidate_weight):
    result = base.copy()
    runner_mask = np.repeat(race_mask, sizes)
    result[runner_mask] = (1 - candidate_weight) * base[
        runner_mask
    ] + candidate_weight * candidate[runner_mask]
    return result


def _subset(events, mask):
    return {name: (values[mask], n[mask]) for name, (values, n) in events.items()}


def _run_year(year, rows, panels, spec, baseline, grid, workers, store, replay):
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(2016, year - 2)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = test.race_date.to_numpy()[starts]
    gates = _gates(test, sizes)
    base_p, base_s = baseline
    base_events = accuracy._events(test, base_p, labels)
    grouped = {}
    for trial in grid:
        family = trial["panel"], trial["scope"], trial["objective"]
        grouped.setdefault(family, []).append(trial)
    results, metadata = [], {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init,
        initargs=(train, test, panels, spec, year),
    ) as pool:
        jobs = {
            family: pool.submit(
                _fit,
                family,
                {t["rounds"] for t in family_trials},
                store.root / "2026/models" if year == 2026 else None,
            )
            for family, family_trials in grouped.items()
        }
        for family, job in jobs.items():
            inputs, meta = job.result()
            metadata["/".join(family)] = meta
            native = {
                n: _compose(family[-1], p, base_s, sizes) for n, p in inputs.items()
            }
            for trial in grouped[family]:
                applies = gates[trial["scope"]]
                p = _mix(
                    base_p,
                    native[trial["rounds"]],
                    applies,
                    sizes,
                    trial["model_weight"],
                )
                events = accuracy._events(test, p, labels)
                item = {
                    **trial,
                    "metrics": accuracy._summarize(events),
                    "applied_races": int(applies.sum()),
                    "applied_days": len(set(days[applies])),
                    "metrics_on_scope": accuracy._summarize(_subset(events, applies)),
                    "prediction_sha256": core._hash(p),
                }
                if replay:
                    item["delta_day_bootstrap95"] = accuracy._day_bounds(
                        events, base_events, days
                    )
                    item["delta_scope_day_bootstrap95"] = accuracy._day_bounds(
                        _subset(events, applies),
                        _subset(base_events, applies),
                        days[applies],
                    )
                    store.write_parquet(
                        f"{year}/predictions/{trial['id']}.parquet",
                        test[core.KEYS].assign(
                            **dict(zip(rank.PREDICTIONS, p.T, strict=True))
                        ),
                    )
                results.append(item)
    return {
        "year": year,
        "races": len(sizes),
        "baseline_by_scope": {
            scope: {
                "races": int(mask.sum()),
                "metrics": accuracy._summarize(_subset(base_events, mask)),
            }
            for scope, mask in gates.items()
        },
        "fits": metadata,
        "trials": results,
    }


def _freeze(development):
    rows, decisions = development["trials"], {}

    def best(metric, subset, score_set):
        if subset:
            direction = -1 if metric in accuracy.RANKING else 1
            return min(
                subset,
                key=lambda record: (
                    direction * record[score_set][metric],
                    record[score_set]["winner_nll"],
                    record["id"],
                ),
            )["id"]
        return None

    broad = [t for t in rows if t["scope"] == "all"]
    current = development["baseline_by_scope"]["all"]["metrics"]
    guarded = [
        t for t in broad if t["metrics"]["winner_nll"] <= current["winner_nll"] + 0.003
    ]
    for metric in accuracy.METRICS:
        decisions[f"global_{metric}"] = best(metric, broad, "metrics")
    decisions["global_win_top1_guarded"] = best("win_top1", guarded, "metrics")
    for scope in SCOPES:
        supported = [
            t
            for t in rows
            if t["scope"] == scope
            and t["applied_races"] >= 150
            and t["applied_days"] >= 20
        ]
        decisions[f"{scope}_winner_nll"] = best(
            "winner_nll", supported, "metrics_on_scope"
        )
    chosen = {v for v in decisions.values() if v is not None}
    return decisions, [
        {
            k: t[k]
            for k in ("id", "panel", "scope", "rounds", "objective", "model_weight")
        }
        for t in rows
        if t["id"] in chosen
    ]


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, panels, spec, baseline, release, refs, pedigree_meta = _input()
    grid = proposals()
    protocol = common.seal(
        {
            "release_sha": release["release_sha"],
            "model": release["model"],
            "inputs": refs,
            "development": DEVELOPMENT,
            "replays": REPLAYS,
            "odds": "No same-race market odds. JRDB reference and past-race odds retained.",
            "availability": "Archived historical morning features plus UKC pedigree and the registered seven-day past-result rule. Historical capture time reconstructed.",
            "features": panels,
            "scopes": SCOPES,
            "objectives": OBJECTIVES,
            "decode": "No fitted post-processing. Winner-only scores use incumbent conditional second/third stages. Fixed mixtures of two full coherent distributions.",
            "pedigree": pedigree_meta,
            "candidates": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    development = _run_year(
        DEVELOPMENT,
        rows,
        panels,
        spec,
        baseline[DEVELOPMENT],
        grid,
        workers,
        store,
        replay=False,
    )
    store.write_json("2024/results.json", development)
    choices, shortlist = _freeze(development)
    selection = common.seal(
        {"selections": choices, "shortlist": shortlist}, "selection_sha"
    )
    store.write_json("selection.json", selection)
    print(len(grid), "proposals evaluated,", len(shortlist), "frozen", flush=True)
    replays = {}
    for year in REPLAYS:
        result = _run_year(
            year,
            rows,
            panels,
            spec,
            baseline[year],
            shortlist,
            workers,
            store,
            replay=True,
        )
        store.write_json(f"{year}/results.json", result)
        replays[str(year)] = result
    report = common.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "candidates": len(grid),
            "unique_development_outputs": len(
                {r["prediction_sha256"] for r in development["trials"]}
            ),
            "selections": choices,
            "replays": replays,
            "independent_prospective_holdout": False,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = cli.parse_args()
    run(args.output, args.workers)
