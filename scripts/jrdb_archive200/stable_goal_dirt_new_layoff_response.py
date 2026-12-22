"""Test pre-race evidence of a horse's response to its own earlier long breaks."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_annual_diagnostic as diagnostic
from . import stable_goal_dirt_new_peer_composition as shared


c, flat, parent, fitting = shared.c, shared.flat, shared.parent, shared.fitting
KEYS, LABELS, HEADS = shared.KEYS, shared.LABELS, shared.HEADS
OUT = shared.OUT.with_name("stable-goal-dirt-new-layoff-response-20261205-v2")
CONTROL, CANDIDATE = ARMS = ("current_margin50", "layoff_response")
HOLDOUT = 2021
DEVELOPMENT = (2024, 2025)
LAG = 7
LONG_BREAK = 140
PRE_GAP_WINDOW = 540
EPISODE_WINDOW = 1095
HALF_LIFE = 540
SHRINKAGE = 2
FORM_COLS = [*KEYS, "track_code", "finish_order", "abnormal_code"]
FEATURES = (
    "dirt_long_layoff_prior_return_support",
    "dirt_long_layoff_prior_return_effect",
    "dirt_long_layoff_latest_return_effect",
)


def _history(form):
    started = form.loc[~form.abnormal_code.isin((1, 2))].copy()
    started = started.sort_values(["horse_id", "race_date"], kind="stable")
    c.require(
        not started.duplicated(["horse_id", "race_date"]).any(),
        "DIRT_LAYOFF_FORM_DUPLICATE_DAY",
    )
    started["day"] = pd.to_datetime(started.race_date).map(pd.Timestamp.toordinal)
    started["gap"] = started.groupby("horse_id", observed=True).day.diff()
    size = started.groupby("race_id", observed=True).horse_id.transform("size")
    distance = (started.finish_order - 1).div(size - 1)
    placed = started.track_code.eq(2) & size.ge(3) & distance.between(0, 1)
    dirt = started.loc[placed, ["horse_id", "day", "gap"]].assign(
        score=1 - distance.loc[placed]
    )
    group = dirt.groupby("horse_id", observed=True)
    last_3 = pd.concat([group.score.shift(index) for index in (1, 2, 3)], axis=1)
    estimate = last_3.mean(axis=1)
    prior_exposure = group.day.diff().le(PRE_GAP_WINDOW) & last_3.count(axis=1).ge(2)
    episode = dirt.loc[dirt.gap.ge(LONG_BREAK) & prior_exposure].assign(
        response=dirt.score - estimate
    )
    return (
        {
            horse: dates.day.to_numpy(dtype=int)
            for horse, dates in started.groupby("horse_id", observed=True, sort=False)
        },
        {
            horse: episodes[["day", "gap", "response"]].to_numpy(dtype=float)
            for horse, episodes in episode.groupby(
                "horse_id", observed=True, sort=False
            )
        },
    )


def project(rows, history):
    starts, episodes = history
    dirt = rows.loc[rows.track_code.eq(2), [*KEYS, "previous_days_ago"]]
    values = np.full((len(dirt), len(FEATURES)), np.nan)
    for index, card in enumerate(dirt.itertuples(index=False)):
        dates, earlier = starts.get(card.horse_id), episodes.get(card.horse_id)
        if dates is None or earlier is None:
            continue
        day = date.fromisoformat(card.race_date).toordinal()
        available = day - LAG
        stop = np.searchsorted(dates, available, side="right")
        if stop == 0:
            continue
        gap = day - dates[stop - 1]
        # Use a known latest start on the pre-race card to avoid calling a horse
        # fresh if its official finish from the last week is still unavailable.
        if pd.notna(card.previous_days_ago):
            gap = min(gap, float(card.previous_days_ago))
        if gap < LONG_BREAK:
            continue
        dates = earlier[:, 0]
        include = earlier[
            np.searchsorted(dates, available - EPISODE_WINDOW) : np.searchsorted(
                dates, available, side="right"
            )
        ]
        if not len(include):
            continue
        age, historic_gap, response = include.T
        weights = np.exp2((available - age) / -HALF_LIFE)
        weights *= np.exp(-np.abs(np.log(gap / historic_gap)) / 0.7)
        values[index] = (
            weights.sum(),
            (weights @ response) / (SHRINKAGE + weights.sum()),
            (weights[-1] * response[-1]) / (SHRINKAGE + weights[-1]),
        )
    projected = dirt[KEYS].assign(**dict(zip(FEATURES, values.T, strict=True)))
    return flat._order(
        rows.merge(projected, on=KEYS, how="left", validate="one_to_one")
    )


def _holdout(training, pins):
    read = flat.production._doc
    manifest = read(shared.LONG / "manifest.json", "manifest_sha", pins)
    paths = manifest["years"][str(HOLDOUT)]["files"]
    native = training.loc[
        training.race_date.str.startswith(str(HOLDOUT)) & training.track_code.eq(2)
    ]
    declarations = pd.read_parquet(
        shared._file(shared.LONG, paths, "features", pins),
        columns=[*KEYS, "entry_status", "track_code"],
    )
    observed = pd.read_parquet(
        shared._file(shared.LONG, paths, "labels", pins),
        columns=[*KEYS, *LABELS, "training_eligible"],
    )
    expected = declarations.loc[
        declarations.track_code.eq(2) & declarations.entry_status.eq("started"), KEYS
    ]
    joined = flat._join(expected, observed, [*LABELS, "training_eligible"])
    joined = joined.loc[joined.training_eligible & joined.place_training_eligible]
    keys = joined.merge(
        native, on=KEYS, validate="one_to_one", suffixes=("_verified", "")
    )
    count = keys.groupby("race_id").horse_id.size()
    common = count.index[
        count.eq(expected.groupby("race_id").horse_id.size().reindex(count.index))
    ]
    rows = flat._order(keys.loc[keys.race_id.isin(common)])
    c.require(
        len(common) > 0
        and rows.field_size.eq(rows.groupby("race_id").horse_id.transform("size")).all()
        and rows.finish_order.fillna(-1)
        .eq(rows.finish_order_verified.fillna(-1))
        .all(),
        "DIRT_LAYOFF_MATCHED_FIELD",
    )
    return rows[
        list(dict.fromkeys([*native.columns, *LABELS]))
    ], expected.race_id.nunique()


def _source(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (shared, diagnostic, fitting, parent.train)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    inputs = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    diag = read(diagnostic.OUT / "report.json", "report_sha", pins)
    diag_reg = read(diagnostic.OUT / "registration.json", "registration_sha", pins)
    c.require(
        diag["registration_sha"] == diag_reg["registration_sha"]
        and diag["races"] == 3324
        and diag_reg["uses_saved_morning_results"] is False,
        "DIRT_LAYOFF_FROZEN_DIAGNOSTIC",
    )
    path = fitting.OUT / "training_full.parquet"
    rows = table(path, inputs["files"][path.name], pins)
    rows = flat._order(rows.loc[rows.race_date.lt("2026-01-01")])
    path = fitting.OUT / "dirt_archive_full.parquet"
    recent = table(path, inputs["files"][path.name], pins)
    recent = flat._order(
        recent.loc[recent.race_date.str[:4].isin(map(str, DEVELOPMENT))]
    )
    c.require(recent.race_id.nunique() == 3324, "DIRT_LAYOFF_RECENT_SCOPE")
    holdout, expected = _holdout(rows, pins)
    formal = parent.margin.flat.refinement.RELEASE / "form.parquet"
    review = read(formal.with_name("manifest.json"), "release_sha", pins)
    form = pd.read_parquet(
        flat._checked_file(formal, review["files"][formal.name], pins),
        columns=FORM_COLS,
        filters=[("race_date", "<=", "2025-12-31")],
    )
    p = shared.pace.OUT / "archive.parquet"
    old = read(shared.pace.OUT / "raw-report.json", "report_sha", pins)
    current = table(p, old["files"][p.name], pins)
    installed = parent.earlier._models(pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    c.require(
        set(FEATURES).isdisjoint(contract["numeric"] + contract["categorical"]),
        "DIRT_LAYOFF_NEW_FEATURES",
    )
    window = [
        parent.train.period(date(year, month, 1), config)
        for year in (HOLDOUT, *DEVELOPMENT)
        for month in (1, 7)
    ]
    reg = c.seal(
        {
            "candidate": CANDIDATE,
            "comparison": "training-adopted standard margin50 control, December 2026 v16 published graph not used here",
            "motivation": "Selected from 2024–25 aggregate overprediction on >140 day rests. Test within-horse past performance change after a long layoff relative to its own before-break dirt form. Existing previous_days_ago/workout/transition models lacked realized within-horse return-minus-prior-dirt-form.",
            "diagnostic_report_sha": diag["report_sha"],
            "development_years": list(DEVELOPMENT),
            "retained_annual_scope": ["2021-01-01", "2022-01-01"],
            "heldout_official_started_dirt_races": int(expected),
            "heldout_matched_races": int(holdout.race_id.nunique()),
            "heldout_exposure": "Candidate choice never used 2021 outcomes. For other preexisting approaches 2021 was seen as archive warmup and old incumbent diagnostic. 2019–20 peer-composition decision block and 2022 dirt transition block are excluded.",
            "feature_inputs": list(FEATURES),
            "formal_result_history": {
                "availability_lag_days": LAG,
                "break_days": LONG_BREAK,
                "past_dirt_window": PRE_GAP_WINDOW,
                "comeback_window": EPISODE_WINDOW,
                "half_life": HALF_LIFE,
                "shrinkage": SHRINKAGE,
            },
            "fixed_training_procedure": window,
            "saved_morning_evidence": False,
            "target_jra_odds_used": False,
            "initial_registration_sha": "e4305e4c2fb936030c26b781cf5b52cb788cee653ad49d0e2c13142b43d241b3",
            "startup_repair": "Keep NaN for turf rows in the all-flat training table. The first invocation stopped before any fit or score. Hypothesis, feature values on dirt, and the 2021 lock are unchanged.",
            "pins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg, rows, holdout, recent, form, current, installed, config, contract, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _source(store)
    return store.root / "registration.json"


def _prove_asof(rows, form, past):
    stamps = sorted(
        set(
            rows.groupby(rows.race_date.str[:4])
            .race_date.agg(["min", "max"])
            .to_numpy()
            .ravel()
        )
    )
    for stamp in stamps:
        current = rows.loc[rows.race_date.eq(stamp)].reset_index(drop=True)
        cutoff = (date.fromisoformat(stamp) - timedelta(days=LAG)).isoformat()
        truncated = _history(form.loc[form.race_date.le(cutoff)])
        pd.testing.assert_frame_equal(
            project(current, past), project(current, truncated), check_exact=True
        )
    return stamps


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    (
        reg,
        training,
        holdout,
        recent,
        form,
        expected_current,
        current,
        config,
        contract,
        pins,
    ) = _source(store)
    past = _history(form)
    dates = _prove_asof(pd.concat([holdout, recent], ignore_index=True), form, past)
    training = project(training, past)
    targets = {
        name: project(rows, past)
        for name, rows in (("holdout", holdout), ("development", recent))
    }
    proposal = {**contract, "numeric": [*contract["numeric"], *FEATURES]}
    tapes = {name: [] for name in targets}
    fits = {}
    for rules in reg["fixed_training_procedure"]:
        stamp = rules["anchor"]
        anchor = date.fromisoformat(stamp)
        use = "holdout" if anchor.year == HOLDOUT else "development"
        learn, tune = parent.train._split(
            training, "flat", rules, config, training.race_date.max()
        )
        baseline = (
            current[stamp]
            if use == "development"
            else shared._fit_components(learn, tune, contract, anchor, pins)
        )
        experiment = shared._fit_components(learn, tune, proposal, anchor, pins)
        cards = fitting._rows_for_fold(targets[use], rules)
        models = {CONTROL: baseline, CANDIDATE: experiment}
        values = shared._predict(cards, models)
        pd.testing.assert_frame_equal(
            values,
            shared._predict(cards.assign(**parent.ODDS_PROBES), models),
            check_exact=True,
        )
        if use == "development":
            heads = [f"{shared.CONTROL}_{head}" for head in HEADS]
            frozen = flat._join(cards[KEYS], expected_current, heads)
            np.testing.assert_array_equal(
                values[[f"{CONTROL}_{head}" for head in HEADS]], frozen[heads]
            )
        tapes[use].append(values)
        new = models if use == "holdout" else {CANDIDATE: experiment}
        fits[stamp] = parent._weights_files(
            store,
            stamp,
            "both_arms" if use == "holdout" else CANDIDATE,
            {
                f"{arm}/{name}": ([model], spec)
                for arm, components in new.items()
                for name, (model, spec) in components.items()
            },
        )
        print(
            stamp, use, values.race_id.nunique(), "paired forecasts sealed", flush=True
        )
    files, metrics, coverage = {}, {}, {}
    for name, parts in tapes.items():
        prediction = flat._order(pd.concat(parts, ignore_index=True))
        scope = targets[name]
        pd.testing.assert_frame_equal(
            prediction[[*KEYS, *LABELS]], scope[[*KEYS, *LABELS]], check_exact=True
        )
        path = store.write_parquet(f"{name}.parquet", prediction)
        files[path.name] = c.file_sha(path)
        metrics[name] = {
            label: fitting.measure(block, reference=CONTROL, arms=ARMS)
            for label, block in {
                "pooled": prediction,
                **dict(tuple(prediction.groupby(prediction.race_date.str[:4]))),
            }.items()
        }
        active = scope[FEATURES[0]].notna()
        coverage[name] = {
            "runners": int(active.sum()),
            "races": int(scope.loc[active].race_id.nunique()),
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "files": files,
                "stage": "raw",
                "metrics": metrics,
                "supports": coverage,
                "history_cutoff_verified_days": dates,
                "same_day_odds_mutation_bitwise": True,
                "models": fits,
                "saved_morning_evidence": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "run": run}[args.action](args.output), flush=True)
