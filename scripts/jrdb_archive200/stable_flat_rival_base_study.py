"""Refit the adopted flat foundation with as-of rival histories and race-shape features."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_base_improvement as scores
from . import stable_forecast as publisher
from . import stable_v15_running_style_graph as style

flat, train, c = scores.flat, scores.production, scores.c
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = flat.production.ROOT / "stable-flat-rival-base-study-20261203-v1"
DEVELOPMENT = ("2024", "2025")
LAG = 7
FOLLOW = [
    "past_rival_follow_rank",
    "past_rival_follow_top3",
    "past_rival_follow_behind",
    "past_rival_follow_ahead",
    "past_rival_follow_close_trip",
    "past_rival_follow_support",
]
REMATCH = [
    "field_prior_rival_net",
    "field_prior_rival_ahead",
    "field_prior_rival_behind",
    "field_prior_rival_support",
]
STYLE = {
    "early_speed_neighbors": 3,
    "draw_neighbor_pressure": 3,
    "late_speed_dominance": 3,
    "tactical_flexibility": 4,
}
PACE = [f"past_style_{name}_{i}" for name, width in STYLE.items() for i in range(width)]
ARMS = {
    "control": [],
    "rival_followup": FOLLOW,
    "direct_rematch": REMATCH,
    "tactical_matchup": PACE,
    "both_rival_sources": FOLLOW + REMATCH,
    "all_rival_and_pace": FOLLOW + REMATCH + PACE,
}


def _day(frame):
    return frame.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _rivals(cards, records):
    """Use only rival outcomes observable a week before the target race."""
    ready = flat._order(records)
    horses = pd.Index(ready.horse_id.unique())
    raw_horses = horses.get_indexer(ready.horse_id)
    races = flat.refinement.odds.sizes_from_ids(ready.race_id.to_numpy())
    c.require(races.max() <= 18, "RIVAL_BASE_MAX_FIELD")
    row_size = np.repeat(races, races)
    start = np.repeat(np.r_[0, races.cumsum()[:-1]], races)
    days = _day(ready)
    trip = ready.distance.to_numpy(float, na_value=np.nan)
    ranks = ready.finish_order.to_numpy(float, na_value=np.nan)
    valid_rank = (
        (ranks >= 1)
        & (ranks <= row_size)
        & ~ready.abnormal_code.isin((3, 4, 5, 6)).to_numpy()
    )
    merit = np.where(
        valid_rank, 0.5 - (ranks - 1) / np.maximum(1, row_size - 1), np.nan
    )
    width = 100_000
    encoded = raw_horses * width + days
    seq = np.argsort(encoded, kind="stable")
    key = encoded[seq]
    c.require((np.diff(key) > 0).all(), "RIVAL_BASE_HORSE_DAY")
    next_start = np.full((len(ready), 2), -1, dtype=np.int32)
    for j in (1, 2):
        same = raw_horses[seq[:-j]] == raw_horses[seq[j:]]
        next_start[seq[:-j][same], j - 1] = seq[j:][same]

    focal = horses.get_indexer(cards.horse_id)
    target_days = _day(cards)
    target_trips = cards.distance.to_numpy(float)
    target_race = pd.factorize(cards.race_id, sort=False)[0]
    stride = len(horses) + 1
    field_key = np.sort((target_race * stride + focal)[focal >= 0])
    result = np.zeros((len(cards), len(FOLLOW) + len(REMATCH)))
    for i in range(0, len(cards), 1800):
        sl = slice(i, i + 1800)
        goal = target_days[sl] - LAG
        offsets = np.searchsorted(key, focal[sl] * width + goal, side="right")[
            :, None
        ] - np.arange(1, 5)
        past = seq[offsets.clip(min=0)]
        age = target_days[sl, None] - days[past]
        prior = (
            (offsets >= 0)
            & (focal[sl, None] == raw_horses[past])
            & (age >= LAG)
            & (age <= 540)
            & valid_rank[past]
        )
        rivals = np.minimum(start[past, None] + np.arange(18), len(ready) - 1)
        usable = (
            prior[..., None]
            & (np.arange(18) < row_size[past, None])
            & (raw_horses[rivals] != focal[sl, None, None])
            & valid_rank[rivals]
        )
        follow = next_start[rivals]
        follow_ok = follow.clip(min=0)
        elapsed = days[follow_ok] - days[rivals, None]
        known = (
            usable[..., None]
            & (follow >= 0)
            & (elapsed > 0)
            & (elapsed <= 150)
            & (days[follow_ok] <= goal[:, None, None, None])
            & valid_rank[follow_ok]
        )
        c.require(
            (
                days[follow_ok][known]
                <= np.broadcast_to(goal[:, None, None, None], known.shape)[known]
            ).all(),
            "RIVAL_BASE_OUTCOME_CUTOFF",
        )
        w = np.where(known, np.exp2(-elapsed / 90 - age[..., None, None] / 170), 0)
        ahead = ranks[rivals] < ranks[past, None]
        behind = ranks[rivals] > ranks[past, None]

        def follow_mean(value, mask=True):
            weight = w * mask
            return (weight * np.nan_to_num(value)).sum(axis=(1, 2, 3)) / (
                3 + weight.sum(axis=(1, 2, 3))
            )

        near = abs(trip[follow_ok] - target_trips[sl, None, None, None]) <= 250
        measure = merit[follow_ok]
        direct = target_race[sl, None, None] * stride + raw_horses[rivals]
        hit = np.searchsorted(field_key, direct).clip(max=len(field_key) - 1)
        rematch = usable & (field_key[hit] == direct)
        vote = rematch * np.exp2(-age[..., None].clip(0, 540) / 150)
        net = np.where(usable, merit[past, None] - merit[rivals], 0.0)
        support = vote.sum(axis=(1, 2))
        result[sl] = np.column_stack(
            (
                follow_mean(measure),
                follow_mean(
                    (ranks[follow_ok] <= 3) - 3 / np.maximum(3, row_size[follow_ok])
                ),
                follow_mean(measure, behind[..., None]),
                follow_mean(measure, ahead[..., None]),
                follow_mean(measure, near),
                np.log1p(w.sum(axis=(1, 2, 3))),
                (vote * net).sum(axis=(1, 2)) / (1 + support),
                (vote * ahead).sum(axis=(1, 2)) / (1 + support),
                (vote * behind).sum(axis=(1, 2)) / (1 + support),
                np.log1p(support),
            )
        )
    return result


def _pace(cards, records):
    facts = style._facts(records)
    blocks = []
    for _, frame in cards.groupby(cards.race_date.str[:7], sort=False):
        size = flat.refinement.odds.sizes_from_ids(frame.race_id.to_numpy())
        starts = np.r_[0, size.cumsum()[:-1]]
        layout = SimpleNamespace(
            p=np.empty(len(frame)),
            rows_by_size={
                n: starts[size == n, None] + np.arange(n) for n in np.unique(size)
            },
        )
        projected, _ = style._design(layout, frame, facts)
        blocks.append(np.column_stack([projected[group] for group in STYLE]))
    return np.vstack(blocks)


def _project(cards, raw):
    parts = []
    features = [*FOLLOW, *REMATCH, *PACE]
    for surface, entries in cards.groupby("track_code", sort=False):
        history = raw.loc[raw.track_code.eq(surface)]
        values = np.column_stack((_rivals(entries, history), _pace(entries, history)))
        c.require(np.isfinite(values).all(), "RIVAL_BASE_NONFINITE")
        parts.append(entries[KEYS].assign(**dict(zip(features, values.T, strict=True))))
    return flat._join(cards, pd.concat(parts), features)


def _load(pins):
    rows, morning, form, archive, manifest, numeric, cats, limit = flat._inputs(pins)
    active, controls = flat.production.load(pins)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, form).T, strict=True))
    )
    morning, refs = flat._clock_morning(morning, controls, form, archive, manifest)
    columns = list(dict.fromkeys([*KEYS, *style.RAW]))
    path = flat.refinement.RELEASE / "form.parquet"
    raw = pd.read_parquet(path, columns=columns)
    rows = _project(rows, raw)
    saved = []
    for stamp, frame in morning.groupby("race_date", sort=False):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        latest = date.fromisoformat(stamp) - timedelta(days=LAG)
        members = publisher._recent(latest, cutoff)
        sources = [publisher.morning.reference(member) for member in members]
        c.require(
            all(dr[stamp]["formal_sed"] == sources for dr in refs.values()),
            "RIVAL_BASE_MORNING_RECEIPTS",
        )
        prev = raw.loc[
            raw.race_date.between(
                (date.fromisoformat(stamp) - timedelta(days=600)).isoformat(),
                latest.isoformat(),
            )
        ]
        known = pd.concat(
            [prev, *(publisher._result_fields(m)[0][columns] for m in members)],
            ignore_index=True,
        )
        saved.append(_project(frame, known))
    return (
        rows,
        pd.concat(saved, ignore_index=True),
        numeric + flat.CLOCK,
        cats,
        controls,
        active,
        refs,
        limit,
    )


def _lookup(pins, anchor):
    source = flat.production._doc(scores.OUT / "report.json", "report_sha", pins)
    files = source["fits"][anchor]["small_leaves"]["files"]
    path = {
        Path(k).name: flat._checked_file(scores.OUT / k, v, pins)
        for k, v in files.items()
    }
    return lgb.Booster(model_file=str(path["model.txt"])), c.read(
        path["model-inputs.json"]
    )


def _fit(rows, saved, bounds, numeric, cats, names, config, store, pins):
    anchor = bounds["anchor"]
    learn, tune = train._split(rows, "flat", bounds, config, rows.race_date.max())
    test = rows.loc[
        rows.race_date.ge(anchor) & rows.race_date.lt(bounds["next_anchor"])
    ]
    morning = saved.loc[
        saved.race_date.ge(anchor) & saved.race_date.lt(bounds["next_anchor"])
    ]
    predictions, fits = {}, {}
    for name in names:
        cols = numeric + ARMS[name]
        if name == "control":
            model, spec = _lookup(pins, anchor)
            c.require(
                spec["numeric"] == cols and model.num_trees() == 82,
                "RIVAL_BASE_ADOPTED_CONTROL",
            )
        else:
            recipe = {
                **flat.refinement.PROFILES["deep"],
                **config["flat_recipe"]["tree_overrides"],
            }
            model, spec = train._fit_flat(
                learn,
                tune,
                {"numeric": cols, "categorical": cats, "recipe": recipe},
                date.fromisoformat(anchor),
            )
            base = f"models/{anchor}/{name}"
            path = store.write_bytes(
                f"{base}/model.txt", model.model_to_string().encode()
            )
            inputs = store.write_json(f"{base}/model-inputs.json", spec)
            fits[name] = {
                str(p.relative_to(store.root)): c.file_sha(p) for p in (path, inputs)
            }
            model = lgb.Booster(model_file=str(path))
        scored = flat._predict(model, test, spec)
        observed = flat._predict(model, morning, spec) if len(morning) else None
        if observed is not None:
            altered = morning.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
            np.testing.assert_array_equal(
                observed[HEADS], flat._predict(model, altered, spec)[HEADS]
            )
        predictions[name] = scored, observed
        print(anchor, name, flush=True)
    return predictions, fits


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(Path(f))
        for f in (
            __file__,
            scores.__file__,
            train.__file__,
            style.__file__,
            train.CONFIG,
        )
    }
    config = train.policy()
    anchors = {
        year: [train.period(date(int(year), m, 1), config) for m in (1, 7)]
        for year in (*DEVELOPMENT, "2026")
    }
    for rules in anchors.values():
        for bounds in rules:
            _lookup(pins, bounds["anchor"])
    rows, morning, numeric, cats, controls, active, refs, limit = _load(pins)
    registered = c.seal(
        {
            "source_files": pins,
            "arms": ARMS,
            "anchor_rules": anchors,
            "agenda": config["flat_recipe"],
            "baseline": "adopted 82-tree flat model fit at each half-year",
            "serving_reference": active["model_version"],
            "history_lag_days": LAG,
            "archival_input_limit": limit,
            "same_day_jra_odds_used": False,
            "selection_cohorts": DEVELOPMENT,
            "confirmation_cohorts": ["2026", "saved morning"],
            "selection_rule": "top two per surface by three-head improvement then minimax delta",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    files = {}

    def execute(years, names):
        pieces = []
        for year in years:
            for bounds in anchors[year]:
                predictions, fit = _fit(
                    rows, morning, bounds, numeric, cats, names, config, store, {}
                )
                pieces.append(predictions)
                files[bounds["anchor"]] = fit
        return scores._combine(pieces)

    development = scores._summaries(
        scores._panels(controls, DEVELOPMENT), execute(DEVELOPMENT, list(ARMS))
    )
    selected = {"control"}
    for item in development.values():
        head = {
            k: v["vs_halfyear_foundation"]["pooled"]
            for k, v in item.items()
            if k != "control"
        }
        selected.update(
            sorted(
                head,
                key=lambda k: (
                    not head[k]["all_three_improved"],
                    max(
                        head[k]["delta"][m] / head[k]["reference"][m]
                        for m in scores.METRICS
                    ),
                    k,
                ),
            )[:2]
        )
    order = [name for name in ARMS if name in selected]
    decision = c.seal(
        {
            "registration_sha": registered["registration_sha"],
            "selected": order,
            "development": development,
        },
        "selection_sha",
    )
    store.write_json("selection.json", decision)
    predictions = execute(("2026",), order)
    confirmation = scores._summaries(
        scores._panels(controls, ("2026", "morning")), predictions
    )
    tape = {}
    for name, (historic, captured) in predictions.items():
        for role, frame in (("historic", historic), ("morning", captured)):
            path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
            tape[str(path.relative_to(store.root))] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "selection_sha": decision["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "fits": files,
                "prediction_sha": tape,
                "saved_morning_source_receipts": refs,
                "same_day_odds_mutation_invariance": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
