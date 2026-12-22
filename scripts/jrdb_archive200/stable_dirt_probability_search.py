"""Compare dirt-only specialists and strictly lagged dirt features without current odds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_distance_search as distance
from . import stable_turf_band_search as turf

a, s, c = distance.accuracy, distance.specialist, distance.core
rank, refine, common = distance.rank, distance.refine, distance.common
F = c.forecast
PRIOR = distance.PRIOR
BANDS = ("short", "middle", "long")
CUTS = (0, 1400, 1800, np.inf)
SCOPES = ("all_dirt", *BANDS)
METRICS = ("winner_nll", "top2_brier", "place_brier")
PANELS = {
    "existing": (),
    "experience": ("experience",),
    "draw_pace": ("draw_pace",),
    "distance_fit": ("distance_fit",),
    "combined": ("experience", "draw_pace", "distance_fit"),
}
LOSSES = ("joint", "winner_pair", "place_tilt")
WEIGHTS = (0.125, 0.25, 0.50)
YEARS = (2024, 2025, 2026)
DIRT_REFERENCE = "7a1f91cc60f03ddf20b130f29b459936d0640d2d7c77e9fa7ec2f26c3caa206a"
MORNING_REFERENCE = (
    c.MORNING.parent.parent / "stable-turf-probability-morning-20261201-v1/report.json"
)
STATE = {}


def _bands(values):
    return pd.cut(values.astype(float), CUTS, labels=BANDS).astype("string")


def _fields(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    bands = _bands(rows.distance).to_numpy()
    c.REQUIRE(
        rows.track_code.eq(2).all()
        and not pd.isna(bands).any()
        and np.array_equal(bands, np.repeat(bands[starts], sizes)),
        "DIRT_WHOLE_FIELD_REQUIRED",
    )
    return {
        "all_dirt": np.ones(len(sizes), bool),
        **{k: bands[starts] == k for k in BANDS},
    }


def _dirt_features(rows, form):
    past = (
        form.loc[form.track_code.eq(2)]
        .sort_values(["horse_id", "race_date"], kind="stable")
        .reset_index(drop=True)
    )
    c.REQUIRE(
        not past.duplicated(["horse_id", "race_date"]).any(), "DIRT_HISTORY_DUPLICATED"
    )
    size = past.groupby("race_id", sort=False).horse_id.transform("size")
    placed = past.finish_order.notna()
    clock = past.finish_time.where(placed & past.finish_time.gt(0))
    gap = (clock - clock.groupby(past.race_id).transform("min")) / (
        past.distance / 1000
    ).where(past.distance.gt(0))
    early = 1 - past.first_3f.where(past.first_3f.between(20, 65)).groupby(
        past.race_id
    ).rank(pct=True)
    late = 1 - past.last_3f.where(past.last_3f.between(20, 65)).groupby(
        past.race_id
    ).rank(pct=True)
    # SED packs corners from the first recorded turn. A missing first turn is unknown.
    position = past.corner_1.where(past.corner_1.between(1, size))
    source_day = pd.to_datetime(past.race_date).astype("datetime64[us]")
    past = past.assign(
        venue_code=past.race_id.str[4:6].astype("string"),
        dirt_band=_bands(past.distance),
        effective_on=source_day + pd.Timedelta(days=a.LAG),
        prior_dirt_day=source_day,
        prior_dirt_distance=past.distance,
        gap=gap,
        first_speed=early,
        late_speed=late,
        front=position.le(3).astype(float).where(position.notna()),
        top3_float=past.top3.astype(float),
    )
    q = rows.assign(dirt_band=_bands(rows.distance))
    dates = pd.to_datetime(q.race_date).astype("datetime64[us]")
    history = turf._rolling_asof(
        q,
        past,
        ["horse_id"],
        ["gap", "first_speed", "late_speed", "front", "top3_float"],
        "dirt_prior",
        dates,
        additional=("prior_dirt_day", "prior_dirt_distance"),
    )
    same = turf._rolling_asof(
        q,
        past,
        ["horse_id", "dirt_band"],
        ["gap", "late_speed", "top3_float"],
        "dirt_same",
        dates,
    )
    course = turf._rolling_asof(
        q,
        past,
        ["horse_id", "venue_code", "dirt_band"],
        ["gap", "top3_float"],
        "dirt_course",
        dates,
    )
    experience = history[
        ["dirt_prior_count", "dirt_prior_gap_3", "dirt_prior_top3_float_3"]
    ].assign(
        dirt_days_since=(dates - history.prior_dirt_day).dt.days,
        dirt_first_after_turf=rows.exp_surface_changed,
        dirt_unknown_peer_share=history.dirt_prior_count.isna()
        .groupby(rows.race_id)
        .transform("mean"),
    )
    front = history.dirt_prior_front_3
    race = rows.race_id
    known = front.notna().astype(int)
    peers = known.groupby(race).transform("sum") - known
    pressure = (front.groupby(race).transform("sum") - front.fillna(0)) / peers.where(
        peers.ge(3)
    )
    draw = (rows.horse_number.astype(float) - 1) / (rows.field_size.astype(float) - 1)
    weight = rows.carried_weight.astype(float)
    draw_pace = pd.DataFrame(
        {
            "dirt_draw_fraction": draw,
            "dirt_draw_early_speed": draw * history.dirt_prior_first_speed_3,
            "dirt_rival_front": pressure,
            "dirt_outer_pressure": draw * pressure,
            "dirt_early_pressure": history.dirt_prior_first_speed_3 * pressure,
            "dirt_late_pressure": history.dirt_prior_late_speed_3 * pressure,
            "dirt_relative_weight": weight - weight.groupby(race).transform("median"),
        },
        index=rows.index,
    )
    shift = rows.distance.astype(float) - history.prior_dirt_distance.astype(float)
    fit = pd.concat([same, course], axis=1).assign(
        dirt_distance_delta=shift,
        dirt_same_band_share=same.dirt_same_count.fillna(0) / history.dirt_prior_count,
        dirt_gap_relative_to_same_band=same.dirt_same_gap_3 - history.dirt_prior_gap_3,
        dirt_extension_vs_late=shift.clip(lower=0) * history.dirt_prior_late_speed_3,
        dirt_cut_vs_early=(-shift).clip(lower=0) * history.dirt_prior_first_speed_3,
    )
    blocks = {"experience": experience, "draw_pace": draw_pace, "distance_fit": fit}
    augmented = pd.concat([rows, *blocks.values()], axis=1)
    return augmented, {k: list(v.columns) for k, v in blocks.items()}


def proposals():
    return [
        {
            "id": common.digest([scope, panel, loss, weight]),
            "scope": scope,
            "panel": panel,
            "loss": loss,
            "weight": weight,
        }
        for scope, panel, loss, weight in itertools.product(
            SCOPES, PANELS, LOSSES, WEIGHTS
        )
        if (scope, panel, loss, weight) != ("all_dirt", "existing", "joint", 0.25)
    ]


def _key(trial):
    return trial["scope"], trial["panel"], trial["loss"]


def _job_state(train, test, blocks, numeric, cats):
    sizes = rank.race.sizes_from_ids(train.race_id.to_numpy())
    STATE.update(
        train=train,
        test=test,
        blocks=blocks,
        numeric=numeric,
        cats=cats,
        sizes=sizes,
        gates=_fields(train, sizes),
        cache={},
    )


def _fit(key, output):
    scope, panel, loss = key
    cache = STATE["cache"]
    if (scope, panel) not in cache:
        train = (
            STATE["train"]
            .loc[np.repeat(STATE["gates"][scope], STATE["sizes"])]
            .reset_index(drop=True)
        )
        c.REQUIRE(
            train.race_id.nunique() >= distance.MIN_TRAINING_RACES,
            "DIRT_TRAINING_SCOPE_TOO_SMALL",
        )
        cats = STATE["cats"]
        numeric = STATE["numeric"] + [
            col for name in PANELS[panel] for col in STATE["blocks"][name]
        ]
        maps, observed = a.category_maps(train, cats)
        spec = {
            "numeric": numeric,
            "categorical": cats,
            "cat_maps": maps,
            "observed_categories": observed,
        }
        x, test_x = (
            np.asfortranarray(a.design_matrix(f, spec)) for f in (train, STATE["test"])
        )
        cache[(scope, panel)] = train, spec, x, test_x, refine._offset(train)
        if len(cache) > 2:
            del cache[next(iter(cache))]
    train, spec, x, test_x, offset = cache[(scope, panel)]
    if loss == "place_tilt":
        y, objective = turf._objective(train, np.ones(len(train)), (0.25, 0.30, 0.45))
    else:
        y, objective, _ = s._loss(train, loss)
    inputs = lgb.Dataset(
        x,
        label=y,
        init_score=offset,
        feature_name=spec["numeric"] + spec["categorical"],
        categorical_feature=spec["categorical"],
    )
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100,
            "lambda_l2": 10,
        },
        inputs,
        num_boost_round=50,
    )
    prediction = model.predict(test_x, raw_score=True, num_threads=1)
    if output is not None:
        store = ArtifactStore(output.joinpath(*key))
        model_bytes = model.model_to_string()
        c.REQUIRE(
            np.array_equal(
                prediction,
                lgb.Booster(model_str=model_bytes).predict(
                    test_x, raw_score=True, num_threads=1
                ),
            ),
            "DIRT_MODEL_RELOAD_DIFFERS",
        )
        store.write_bytes("model.txt", model_bytes.encode())
        store.write_json("inputs.json", spec)
    print("fit", *key, len(train), flush=True)
    return prediction, int(train.race_id.nunique())


def _summaries(events, gates):
    scored = {metric: events[metric] for metric in METRICS}
    return {
        name: {"races": int(mask.sum()), **a._summarize(s._subset(scored, mask))}
        for name, mask in gates.items()
        if mask.any()
    }


def _paired(events, compare, mask, days):
    intervals = a._day_bounds(
        s._subset(events, mask), s._subset(compare, mask), days[mask]
    )
    return {metric: intervals[metric] for metric in METRICS}


def _pinned_control(year, test, labels, values, reference):
    if year == 2024:
        return
    rel = f"{year}/predictions/{DIRT_REFERENCE}.parquet"
    path = PRIOR / rel
    c.REQUIRE(
        common.file_sha(path) == reference["outputs"][rel],
        "DIRT_REFERENCE_BYTES_CHANGED",
    )
    previous = pd.read_parquet(path)
    previous = previous.loc[previous.race_id.isin(test.race_id.unique())].reset_index(
        drop=True
    )
    c.REQUIRE(
        previous[c.KEYS].equals(test[c.KEYS])
        and np.allclose(previous[rank.PREDICTIONS], values, rtol=0, atol=1e-12)
        and np.isfinite(
            list(a._summarize(a._events(test, values, labels)).values())
        ).all(),
        "DIRT_REFERENCE_REPLAY_DIFFERS",
    )


def _year(year, rows, numeric, blocks, spec, baseline, grid, reference, workers, store):
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(2016, year - 2) & rows.track_code.eq(2)].reset_index(
        drop=True
    )
    year_rows = rows.loc[years.eq(year)]
    dirt = year_rows.track_code.eq(2).to_numpy()
    test = year_rows.loc[dirt].reset_index(drop=True)
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    gates = _fields(test, sizes)
    days = test.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    production = baseline[year][0][dirt]
    incumbent_scores = tuple(x[dirt] for x in baseline[year][1])
    control_key = ("all_dirt", "existing", "joint")
    specs = sorted({_key(t) for t in grid} | {control_key})
    predictions, support = {}, {}
    offset = refine._offset(test)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_job_state,
        initargs=(train, test, blocks, numeric, spec["categorical"]),
    ) as pool:
        jobs = {
            k: pool.submit(
                _fit, k, store.root / "2026/models" if year == 2026 else None
            )
            for k in specs
        }
        for k, job in jobs.items():
            score, count = job.result()
            predictions[k] = s._compose(
                "joint", score + offset, incumbent_scores, sizes
            )
            support["/".join(k)] = count
    reference_values = s._mix(
        production, predictions[control_key], gates["all_dirt"], sizes, 0.25
    )
    _pinned_control(year, test, labels, reference_values, reference)
    controls = {
        k: a._events(test, v, labels)
        for k, v in (("production", production), ("previous_dirt", reference_values))
    }
    board = []
    if year == 2026:
        for name, p in (
            ("production", production),
            ("previous_dirt", reference_values),
        ):
            store.write_parquet(
                f"2026/predictions/{name}.parquet",
                test[c.KEYS].assign(**dict(zip(rank.PREDICTIONS, p.T, strict=True))),
            )
    for trial in grid:
        mask = gates[trial["scope"]]
        values = s._mix(
            production, predictions[_key(trial)], mask, sizes, trial["weight"]
        )
        events = a._events(test, values, labels)
        cell = _summaries(events, gates)
        item = {
            **trial,
            "metrics": cell[trial["scope"]],
            "by_band": cell,
            "prediction_sha256": c._hash(values),
        }
        if year != 2024:
            item["paired_delta_day95"] = {
                name: _paired(events, ev, mask, days) for name, ev in controls.items()
            }
        if year == 2026:
            store.write_parquet(
                f"2026/predictions/{trial['id']}.parquet",
                test[c.KEYS].assign(
                    **dict(zip(rank.PREDICTIONS, values.T, strict=True))
                ),
            )
        board.append(item)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "training_races": support,
        "controls": {k: _summaries(v, gates) for k, v in controls.items()},
        "trials": board,
    }


def _select(board):
    fields = ("id", "scope", "panel", "loss", "weight")
    selections, chosen = {}, {}
    for scope in SCOPES:
        pool = [
            r
            for r in board["trials"]
            if r["scope"] == scope and r["metrics"]["races"] >= 100
        ]
        if not pool:
            continue
        selections[scope] = {}
        for metric in METRICS:
            best = min(pool, key=lambda x: (x["metrics"][metric], x["id"]))
            selections[scope][metric] = best["id"]
            chosen[best["id"]] = {k: best[k] for k in fields}
        incumbent = board["controls"]["previous_dirt"][scope]
        best = min(
            pool,
            key=lambda x: (
                max(x["metrics"][m] / incumbent[m] - 1 for m in METRICS),
                x["metrics"]["winner_nll"],
                x["id"],
            ),
        )
        selections[scope]["balanced"] = best["id"]
        chosen[best["id"]] = {k: best[k] for k in fields}
    return selections, list(chosen.values())


def _recent_form(day, cutoff, historical, saved):
    members = F._recent(day - timedelta(days=a.LAG), cutoff)
    refs = [c.morning.reference(m) for m in members]
    c.REQUIRE(
        refs == saved["recent_formal_sources"][day.isoformat()],
        "DIRT_MORNING_FORM_PROOF_CHANGED",
    )
    rows = []
    for member in members:
        raw, _ = F._result_fields(member)
        rows.append(
            raw.assign(
                win=raw.finish_order.eq(1),
                top2=raw.finish_order.le(2),
                abnormal_code=raw.abnormal_code.fillna(0).astype(int),
            )
        )
    result = pd.concat(
        [
            historical.loc[
                historical.race_date.le((day - timedelta(days=a.LAG)).isoformat())
            ],
            *rows,
        ],
        ignore_index=True,
    )
    c.REQUIRE(not result.duplicated(c.KEYS).any(), "DIRT_MORNING_FORM_DUPLICATED")
    return result, refs


def _morning(store, trials, numeric, refs):
    old_cards, form, spec, path, _, _ = a._read_inputs()
    observed, raw, temperatures, bounds, exclusions = c.observed_inputs(path, refs)
    manifest = common.read(c.MORNING)
    saved = c._sealed(c.REPLAY, "morning_sha")
    saved_cards = rank._read(c.REPLAY, saved["files"]["morning-features.parquet"], None)
    frozen = rank._read(c.REPLAY, saved["files"]["morning-targets.parquet"], c.KEYS)
    reference = c._sealed(MORNING_REFERENCE, "report_sha")
    refs[str(MORNING_REFERENCE)] = common.file_sha(MORNING_REFERENCE)
    anchor_path = MORNING_REFERENCE.with_name("candidate-probabilities.parquet")
    anchor_sha = reference["outputs"][anchor_path.name]
    c.REQUIRE(common.file_sha(anchor_path) == anchor_sha, "DIRT_MORNING_ANCHOR_CHANGED")
    refs[str(anchor_path)] = anchor_sha
    anchor_fields = pd.read_parquet(anchor_path, columns=c.KEYS)
    eligible = {
        (day, race_id): settlement
        for (day, race_id), (post, ready, _, settlement) in bounds.items()
        if ready <= datetime.fromisoformat(manifest["days"][day]["cutoff"]) < post
    }
    observed = observed.assign(_score_idx=np.arange(len(observed)))
    observed = observed.loc[
        pd.MultiIndex.from_frame(observed[["race_date", "race_id"]]).isin(eligible)
    ]
    c.REQUIRE(
        reference["all_eligible_races"] == observed.race_id.nunique() == 96
        and observed.groupby("race_date").race_id.nunique().to_dict()
        == {day: meta["races"] for day, meta in reference["observed_days"].items()}
        and list(observed[c.KEYS].itertuples(index=False, name=None))
        == list(anchor_fields.itertuples(index=False, name=None)),
        "DIRT_MORNING_REFERENCE_COHORT_DIFFERS",
    )
    frozen_ids = set(frozen.race_id)
    observed = observed.loc[observed.track_code.eq(2)]
    dirt_keys = set(
        observed[["race_date", "race_id"]].itertuples(index=False, name=None)
    )
    newly_settled = sorted(key for key in dirt_keys if key[1] not in frozen_ids)
    c.REQUIRE(
        len(newly_settled) == 5, "DIRT_MORNING_EXPECTED_SETTLEMENT_COHORT_DIFFERS"
    )
    prepared, evidence = [], {}
    for stamp, group in observed.groupby("race_date", sort=True):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        date_value = date.fromisoformat(stamp)
        c.REQUIRE(
            all(
                bounds[stamp, rid][1] <= cutoff < bounds[stamp, rid][0]
                for rid in group.race_id.unique()
            ),
            "DIRT_MORNING_ASOF_INVALID",
        )
        facts, witnesses = _recent_form(date_value, cutoff, form, saved)
        horses = set(group.horse_id)
        cards = pd.concat(
            [
                old_cards.loc[old_cards.horse_id.isin(horses)],
                saved_cards.loc[
                    saved_cards.race_date.lt(stamp) & saved_cards.horse_id.isin(horses)
                ],
                saved_cards.loc[
                    saved_cards.race_date.eq(stamp)
                    & saved_cards.race_id.isin(group.race_id.unique())
                ],
            ],
            ignore_index=True,
        )
        # Derived race context requires complete target fields. Full raw SED fields are retained.
        cards, _ = a._feature_groups(cards, facts)
        cards = cards.loc[cards.race_date.eq(stamp)].reset_index(drop=True)
        cards = pd.concat([cards, s._prior_experience(cards, facts)], axis=1)
        cards, _ = _dirt_features(cards, facts)
        names = [name for name in cards if name not in group.columns]
        hydrated = group.merge(
            cards[c.KEYS + names], on=c.KEYS, how="left", validate="one_to_one"
        )
        c.REQUIRE(
            hydrated[c.KEYS].equals(group[c.KEYS].reset_index(drop=True))
            and set(numeric) <= set(hydrated),
            "DIRT_MORNING_FIELD_CHANGED",
        )
        prepared.append(hydrated)
        evidence[stamp] = {
            "recent_formal": witnesses,
            "cutoff": cutoff.isoformat(),
            "races": int(group.race_id.nunique()),
        }
        print("observed", stamp, evidence[stamp]["races"], flush=True)
    target = pd.concat(prepared, ignore_index=True)
    c.REQUIRE(target.race_id.nunique() == 49, "DIRT_MORNING_COHORT_NOT_49")
    labels = refine.prev._fast_layout(target)
    sizes = labels[0]
    gates = _fields(target, sizes)
    days = target.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    base_scores = tuple(raw[target._score_idx.to_numpy()] / t for t in temperatures)
    production = c._marginals(base_scores, sizes, (1, 1, 1))
    offset = refine._offset(target)
    control_key = ("all_dirt", "existing", "joint")
    candidates, models = {}, {}
    for key in sorted({_key(t) for t in trials} | {control_key}):
        folder = store.root.joinpath("2026", "models", *key)
        model = lgb.Booster(model_file=str(folder / "model.txt"))
        spec = common.read(folder / "inputs.json")
        c.REQUIRE(
            model.feature_name() == spec["numeric"] + spec["categorical"],
            "DIRT_MORNING_SPEC_CHANGED",
        )
        prediction = model.predict(
            a.design_matrix(target, spec), raw_score=True, num_threads=1
        )
        candidates[key] = s._compose("joint", prediction + offset, base_scores, sizes)
        models["/".join(key)] = {
            p.name: common.file_sha(p) for p in folder.iterdir() if p.is_file()
        }
    old_dirt = s._mix(
        production, candidates[control_key], gates["all_dirt"], sizes, 0.25
    )
    controls = {
        name: a._events(target, values, labels)
        for name, values in (("production", production), ("previous_dirt", old_dirt))
    }
    forecasts = {"production": production, "previous_dirt": old_dirt}
    board = []
    for trial in trials:
        mask = gates[trial["scope"]]
        values = s._mix(
            production, candidates[_key(trial)], mask, sizes, trial["weight"]
        )
        forecasts[trial["id"]] = values
        events = a._events(target, values, labels)
        counts = _summaries(events, gates)
        if not mask.any():
            board.append({**trial, "status": "no_saved_races"})
            continue
        board.append(
            {
                **trial,
                "metrics": counts[trial["scope"]],
                "paired_delta_day95": {
                    name: _paired(events, ev, mask, days)
                    for name, ev in controls.items()
                },
            }
        )
    values = {
        f"{name}_{field}": probs[:, i]
        for name, probs in forecasts.items()
        for i, field in enumerate(rank.PREDICTIONS)
    }
    output = store.write_parquet(
        "morning/predictions.parquet", target[c.KEYS].assign(**values)
    )
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "cohort": {
            "reference_report_sha256": refs[str(MORNING_REFERENCE)],
            "eligible_all_surfaces": len(eligible),
            "original_frozen_labels_all_surfaces": len(frozen_ids),
            "eligible_dirt_with_original_frozen_label": len(dirt_keys)
            - len(newly_settled),
            "dirt_with_later_verified_settlement": [
                {"day": day, "race_id": race_id} for day, race_id in newly_settled
            ],
            "settled_dirt": [
                {
                    "day": day,
                    "race_id": race_id,
                    "settlement_sha256": eligible[day, race_id],
                }
                for day, race_id in sorted(dirt_keys)
            ],
        },
        "evidence": evidence,
        "exclusions": exclusions,
        "controls": {k: _summaries(v, gates) for k, v in controls.items()},
        "trials": board,
        "model_files": models,
        "predictions_sha256": common.file_sha(output),
    }


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, numeric, spec, baseline, release, refs = distance._input()
    reference = c._sealed(PRIOR / "report.json", "report_sha")
    c.REQUIRE(
        reference["selections"]["dirt_winner_nll"] == DIRT_REFERENCE,
        "DIRT_REFERENCE_CHANGED",
    )
    is_dirt = rows.track_code.eq(2).to_numpy(dtype=bool)
    for y, (base, scores) in list(baseline.items()):
        subset = is_dirt[rows.race_date.str.startswith(str(y)).to_numpy(dtype=bool)]
        baseline[y] = (base[subset], tuple(stage[subset] for stage in scores))
    rows = rows.loc[is_dirt].reset_index(drop=True)
    form_path = refine.RELEASE / "form.parquet"
    rows, blocks = _dirt_features(rows, pd.read_parquet(form_path))
    grid = proposals()
    refs.update(
        {
            str(p): common.file_sha(p)
            for p in (
                form_path,
                Path(__file__),
                Path(turf.__file__),
                c.MORNING,
                c.REPLAY,
                c.RESULT_EVIDENCE,
            )
        }
    )
    protocol = {
        "source_pins": refs,
        "release_sha": release["release_sha"],
        "reference": DIRT_REFERENCE,
        "market": "No same-race JRA quotes in any predictor, scope or metric. H and JRDB KYI reference retained.",
        "source_time": "JRDB past outcomes at least seven days old. Historical original availability is reconstructed. Morning uses the prior turf comparison's 96 approved original morning inputs with verified official JRA settlement.",
        "split": "Select by 2024 only. Refit through evaluation year minus two. No candidate tuning in 2025, 2026, or the 49-race saved morning replay.",
        "selection": "Fixed minima of each loss; additional balanced minimizes the worst relative loss against the previous dirt model within the scope. All use 2024 only.",
        "bands": {"short": "(0,1400]", "middle": "(1400,1800]", "long": "(1800,+inf)"},
        "scales": list(WEIGHTS),
        "heads": list(METRICS),
        "losses": list(LOSSES),
        "temperatures": s.TEMPERATURES,
        "reference_offset": 0.65,
        "blocks": blocks,
        "trials": grid,
        "model_threads": 1,
        "workers": workers,
    }
    protocol = common.seal(protocol, "registration_sha")
    store.write_json("registration.json", protocol)
    summaries = {}
    selected, finalists = {}, []
    for year in YEARS:
        result_path = store.root / f"{year}/results.json"
        if result_path.is_file():
            board = c._sealed(result_path, "results_sha")
            c.REQUIRE(
                board["registration_sha"] == protocol["registration_sha"],
                "DIRT_SAVED_STAGE_DIFFERS",
            )
        else:
            board = _year(
                year,
                rows,
                numeric,
                blocks,
                spec,
                baseline,
                grid if year == 2024 else finalists,
                reference,
                workers,
                store,
            )
            board = common.seal(
                {**board, "registration_sha": protocol["registration_sha"]},
                "results_sha",
            )
            store.write_json(f"{year}/results.json", board)
        summaries[str(year)] = board
        if year == 2024:
            selected, finalists = _select(board)
            c.REQUIRE(bool(finalists), "DIRT_DEVELOPMENT_HAS_NO_CANDIDATE")
            store.write_json(
                "selection.json",
                common.seal(
                    {
                        "heads": selected,
                        "trials": finalists,
                        "development_year": year,
                        "registration_sha": protocol["registration_sha"],
                    },
                    "selection_sha",
                ),
            )
        print("completed", year, len(board["trials"]), "patterns", flush=True)
    _finish(store, protocol, summaries, selected, finalists, numeric, refs)


def _finish(store, protocol, summaries, selected, finalists, numeric, refs):
    morning = _morning(store, finalists, numeric, refs)
    morning["source_pins"] = {
        **refs,
        str(Path(__file__)): common.file_sha(Path(__file__)),
    }
    store.write_json("morning/report.json", common.seal(morning, "morning_sha"))
    result = common.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "candidate_count": len(protocol["trials"]),
            "unique_development_outputs": len(
                {r["prediction_sha256"] for r in summaries["2024"]["trials"]}
            ),
            "selected": selected,
            "fresh_future_holdout": False,
            "replays": {year: summaries[year] for year in ("2025", "2026")},
            "morning": morning,
            "output_pins": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", result), flush=True)


def replay_saved_morning(output):
    store = ArtifactStore(output.resolve())
    protocol = c._sealed(store.root / "registration.json", "registration_sha")
    refs = protocol["source_pins"].copy()
    code = str(Path(__file__))
    for name, digest in refs.items():
        path = Path(name)
        if name == code and common.file_sha(path) != digest:
            path = store.root / "registered-source.py"
        c.REQUIRE(common.file_sha(path) == digest, "DIRT_SAVED_SOURCE_DIFFERS")
    summaries = {
        str(year): c._sealed(store.root / f"{year}/results.json", "results_sha")
        for year in YEARS
    }
    c.REQUIRE(
        all(
            board["registration_sha"] == protocol["registration_sha"]
            for board in summaries.values()
        ),
        "DIRT_SAVED_STAGE_DIFFERS",
    )
    selected, finalists = _select(summaries["2024"])
    frozen = c._sealed(store.root / "selection.json", "selection_sha")
    c.REQUIRE(
        frozen["registration_sha"] == protocol["registration_sha"]
        and frozen["heads"] == selected
        and frozen["trials"] == finalists
        and all(
            {row["id"] for row in summaries[str(year)]["trials"]}
            == {trial["id"] for trial in finalists}
            for year in (2025, 2026)
        ),
        "DIRT_SAVED_SELECTION_DIFFERS",
    )
    control = store.root / "2026/models/all_dirt/existing/joint/inputs.json"
    numeric = common.read(control)["numeric"]
    _finish(store, protocol, summaries, selected, finalists, numeric, refs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", choices=(1, 2), type=int, default=2)
    cli.add_argument("--morning-only", action="store_true")
    config = cli.parse_args()
    if config.morning_only:
        replay_saved_morning(config.output)
    else:
        run(config.output, config.workers)
