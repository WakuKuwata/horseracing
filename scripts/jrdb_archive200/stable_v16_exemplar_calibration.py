"""Replay rank calibration learned from earlier comparable JRDB fields."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v15_research_baseline as precedent
from . import stable_v16_research_baseline as base
from .stable_v7_residual_morning_parity import _morning_raw

p, c, ROOT = precedent.p, precedent.c, precedent.ROOT
KEYS, HEADS, LABELS = precedent.KEYS, precedent.HEADS, precedent.LABELS
SURFACES = ("turf", "dirt")
PERIODS = ("2023", "2024", "2025", "2026", "morning")
CARD = ("track_code", "distance", "venue_code", "joken_code", "grade_code")
FAMILIES = (
    "size_control",
    "ordinal_forecast",
    "winner_concentration",
    "cross_head_disagreement",
    "race_conditions",
    "conditions_and_forecast",
    "course_and_forecast",
    "season_and_conditions",
)
NEIGHBORS, SHRINKAGE, SHARES = (48, 160, 360), (24, 96), (0.25, 0.55, 0.85)
SPLIT = "2022-07-01"


class Context(NamedTuple):
    field_size: np.ndarray
    condition: np.ndarray
    venue: np.ndarray
    length: np.ndarray
    month: np.ndarray
    leading_share: np.ndarray
    rank_shape: np.ndarray
    cross_head: np.ndarray


class Atlas(NamedTuple):
    context: Context
    probability: np.ndarray
    observed: np.ndarray
    ordered_rows: np.ndarray
    days: np.ndarray
    complete: np.ndarray


def _sources(pins, pairs):
    native = p.forecast.dirt.t.HISTORY
    prior_proof = precedent._doc(
        precedent.DIRECTORY / "report.json", "report_sha", pins
    )
    known = prior_proof["input_sha"][str(native)]
    c.require(c.file_sha(native) == known, "EXEMPLAR_ARCHIVED_CARD_PROOF")
    pins[str(native)] = known
    cards = pd.read_parquet(
        native, columns=[*KEYS, *CARD], filters=[("race_date", ">=", "2022-01-01")]
    )
    preflight = base.RECEIPT.parent / "flat-publisher-preflight.json"
    receipt = precedent._doc(preflight, "preflight_sha", pins)
    source = p.forecast.c.MORNING
    digest = c.file_sha(source)
    c.require(
        receipt["source_sha"][str(source)] == digest, "EXEMPLAR_MORNING_CARD_PROOF"
    )
    pins[str(source)] = digest
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    dates = sorted(
        set().union(*(set(morning.race_date) for _, morning in pairs.values()))
    )
    raw = _morning_raw(manifest, dates)
    original = []
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        current = publisher.morning.build_features(day, raw[stamp], cutoff)
        original.append(current.loc[current.entry_status.eq("started"), [*KEYS, *CARD]])
    return cards, pd.concat(original, ignore_index=True)


def _order(panel):
    index = np.lexsort((panel.rows.horse_number, -panel.p[:, 0], panel.races))
    return index


def _attach(panel, cards, surface):
    joined = panel.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
    track = pd.to_numeric(joined.track_code, errors="coerce")
    distance = pd.to_numeric(joined.distance, errors="coerce")
    venue = pd.to_numeric(joined.venue_code, errors="coerce")
    condition = joined.joken_code.astype("string").str.strip()
    grade = pd.to_numeric(joined.grade_code, errors="coerce").fillna(0).astype(int)
    c.require(
        track.eq(1 if surface == "turf" else 2).all()
        and distance.gt(0).all()
        and venue.between(1, 10).all()
        and condition.str.fullmatch("[A-Z0-9]{2}").fillna(False).all(),
        "EXEMPLAR_NATIVE_CURRENT_CARDS",
    )
    race_grade = grade.where(condition.eq("OP").fillna(False), 0)
    return joined.assign(
        distance=distance.astype(int),
        venue_code=venue.astype(int),
        condition=condition.str.cat(race_grade.astype(str), sep="/"),
    )


def _context(panel, official, order):
    cols = ["distance", "venue_code", "condition"]
    all_values = official[cols].to_numpy(object)
    c.require(
        np.array_equal(all_values, all_values[panel.starts][panel.races]),
        "EXEMPLAR_INCONSISTENT_RACE_CONDITIONS",
    )
    sorted_ = panel.p[order]
    top3 = sorted_[panel.starts[:, None] + np.arange(3)]
    max_p = top3[:, 0, 0]
    top1_gap = max_p - top3[:, 1, 0]
    top3_share = top3[:, :, 0].sum(axis=1)
    entropy = -np.add.reduceat(
        np.log(np.maximum(panel.p[:, 0], 1e-15)) * panel.p[:, 0], panel.starts
    )
    entropy = entropy / np.log(panel.sizes)
    n = panel.sizes
    # Probabilities allocated outside the three most likely winners expose differences
    # between the v16 head for first and its heads for the wider placing events.
    p2_outside = 2 - top3[:, :, 1].sum(axis=1)
    p3_outside = 3 - top3[:, :, 2].sum(axis=1)
    excess = np.maximum.reduceat(panel.p[:, 2], panel.starts) - top3[:, 0, 2]
    rank_shape = np.column_stack(
        (entropy, max_p, top3_share, top1_gap, top3[:, 1, 0] - top3[:, 2, 0])
    )
    month = np.asarray(panel.days, dtype="datetime64[M]").astype(int) % 12
    season = np.column_stack((np.cos(month * np.pi / 6), np.sin(month * np.pi / 6)))
    return Context(
        n,
        official.condition.to_numpy(dtype=str)[panel.starts],
        official.venue_code.to_numpy(int)[panel.starts],
        official.distance.to_numpy(int)[panel.starts],
        season,
        np.column_stack((max_p, top1_gap)),
        rank_shape,
        np.column_stack((p2_outside, p3_outside, excess)),
    )


def _atlas(panel, official):
    order = _order(panel)
    shape = int(np.max(panel.sizes))
    rows = np.arange(shape)[None, :] < panel.sizes[:, None]
    ranks = np.full(rows.shape, -1)
    ranks[rows] = order
    cumulative = np.column_stack(
        [panel.rows[name].to_numpy(bool) for name in ("win", "top2", "top3")]
    )
    observed = np.diff(
        np.column_stack((np.zeros(len(panel.p)), cumulative, np.ones(len(panel.p)))),
        axis=1,
    )
    forecast = np.diff(
        np.column_stack((np.zeros(len(panel.p)), panel.p, np.ones(len(panel.p)))),
        axis=1,
    )
    a = np.full((*rows.shape, 4), np.nan)
    b = a.copy()
    a[rows], b[rows] = forecast[order], observed[order]
    counts = np.add.reduceat(observed, panel.starts, axis=0)
    complete = (
        counts == np.column_stack((np.ones((len(counts), 3)), panel.sizes - 3))
    ).all(axis=1)
    return Atlas(_context(panel, official, order), a, b, ranks, panel.days, complete)


def _view(descriptor, family):
    jumps = [descriptor.field_size[:, None] / 3]
    if family in {
        "ordinal_forecast",
        "conditions_and_forecast",
        "course_and_forecast",
        "season_and_conditions",
    }:
        jumps.append(descriptor.rank_shape / np.array([0.11, 0.21, 0.23, 0.20, 0.08]))
    if family == "winner_concentration":
        jumps.append(descriptor.leading_share / np.array([0.11, 0.10]))
    if family == "cross_head_disagreement":
        jumps.append(descriptor.cross_head / np.array([0.16, 0.18, 0.025]))
    if family == "course_and_forecast":
        jumps.append(descriptor.length[:, None] / 480)
    if family == "season_and_conditions":
        jumps.append(descriptor.month * 0.72)
    return np.column_stack(jumps)


def _neighbors(before, after, family):
    ref, question = before.context, after.context
    history = np.flatnonzero(before.complete)
    c.require(
        len(history) >= max(NEIGHBORS) and before.days.max() < after.days.min(),
        "EXEMPLAR_STRICT_TRAINING_VINTAGE",
    )
    pool, target = _view(ref, family)[history], _view(question, family)
    ref_condition, ref_venue = ref.condition[history], ref.venue[history]
    selected = []
    all_weights = []
    limit = max(NEIGHBORS)
    for offset in range(0, len(target), 128):
        take = slice(offset, offset + 128)
        diff = cdist(target[take], pool, "sqeuclidean")
        if family in {
            "race_conditions",
            "conditions_and_forecast",
            "season_and_conditions",
        }:
            diff += 7 * (question.condition[take, None] != ref_condition[None, :])
        if family == "course_and_forecast":
            diff += 2.3 * (question.venue[take, None] != ref_venue[None, :])
        # Stable incremental offset resolves equal distances without relying on
        # implementation-defined neighbor ordering.
        diff += np.arange(len(history))[None, :] * 1e-10
        pick = np.argpartition(diff, limit - 1, axis=1)[:, :limit]
        closest = np.take_along_axis(diff, pick, axis=1)
        best = np.argsort(closest, axis=1, kind="stable")
        pick = np.take_along_axis(pick, best, axis=1)
        distance = np.take_along_axis(closest, best, axis=1)
        selected.append(history[pick])
        all_weights.append(np.exp(-0.50 * distance).clip(1e-10, 1))
    return np.concatenate(selected), np.concatenate(all_weights)


def _offsets(before, after, panel, family):
    nearest, weights = _neighbors(before, after, family)
    length = after.ordered_rows.shape[1]
    before_o, before_p = before.observed, before.probability
    if before_o.shape[1] < length:
        pad = ((0, 0), (0, length - before_o.shape[1]), (0, 0))
        before_o, before_p = (
            np.pad(x, pad, constant_values=np.nan) for x in (before_o, before_p)
        )
    known = after.ordered_rows >= 0
    shifts = {
        (k, prior): np.zeros((len(panel.p), 4))
        for k, prior in product(NEIGHBORS, SHRINKAGE)
    }
    for offset in range(0, len(nearest), 96):
        section = slice(offset, offset + 96)
        use = known[section]
        query = after.ordered_rows[section][use]
        candidate_base = after.probability[section][use]
        padding = nearest[section]
        for n in NEIGHBORS:
            weight = weights[section, :n, None, None]
            observed = np.nansum(before_o[padding[:, :n], :length] * weight, axis=1)[
                use
            ]
            modeled = np.nansum(before_p[padding[:, :n], :length] * weight, axis=1)[use]
            for prior in SHRINKAGE:
                expectation = prior * np.maximum(candidate_base, 0.004)
                shifts[n, prior][query] = np.log(
                    (expectation + observed) / (expectation + modeled)
                ).clip(-0.75, 0.75)
    return shifts


def _rules():
    # Each hypothesis changes a race similarity definition. Share and prior
    # mass are calibrated in the later half of the 2022 development period.
    return {
        c.digest(recipe)[:16]: recipe
        for family, n, strength, share in product(
            FAMILIES, NEIGHBORS, SHRINKAGE, SHARES
        )
        for recipe in (dict(family=family, k=n, prior=strength, share=share),)
    }


def _compute(panel, after, before, rules):
    for family in FAMILIES:
        cache = _offsets(before, after, panel, family)
        output = {k: panel._balanced(v) - panel.p for k, v in cache.items()}
        for key, params in rules.items():
            if params["family"] != family:
                continue
            probability = (
                panel.p + params["share"] * output[params["k"], params["prior"]]
            )
            panel.check(probability)
            yield key, probability


def _subset(panel, flag):
    return p.Panel(panel.rows.loc[flag[panel.races]].reset_index(drop=True))


def _surface(surface, data, cards, original, grid, store):
    history, morning = map(p.Panel, data)
    before, dev = (
        _subset(history, (history.days < "2023") & mask)
        for mask in (history.days < SPLIT, history.days >= SPLIT)
    )
    before_atlas = _atlas(before, _attach(before, cards, surface))
    dev_atlas = _atlas(dev, _attach(dev, cards, surface))

    def evidence(panel, pred):
        return (
            panel.base,
            p.accuracy._events(panel.rows, pred, panel.labels),
            panel.days,
        )

    outcomes = {
        k: evidence(dev, q) for k, q in _compute(dev, dev_atlas, before_atlas, grid)
    }

    def loss(key):
        base, candidate = map(p.accuracy._summarize, outcomes[key][:2])
        return max((candidate[m] - base[m]) / base[m] for m in p.METRICS)

    fixed = {
        min(
            (k for k, v in grid.items() if v["family"] == f), key=lambda k: (loss(k), k)
        )
        for f in FAMILIES
    }
    election = c.seal(
        {
            "surface": surface,
            "fit": "2022 H1",
            "select": "2022 H2",
            "locked": sorted(fixed),
            "worst_relative": {k: loss(k) for k in grid},
            "training_races": len(before.sizes),
            "selection_races": len(dev.sizes),
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", election)
    results, folds, vectors = {}, {}, []
    for year in PERIODS:
        last = "2025" if year == "morning" else str(int(year) - 1)
        train = _subset(history, history.days < f"{int(last) + 1}-01-01")
        now = (
            morning
            if year == "morning"
            else _subset(history, np.char.startswith(history.days.astype(str), year))
        )
        target = _attach(now, original if year == "morning" else cards, surface)
        known = _atlas(train, _attach(train, cards, surface))
        current = _atlas(now, target)
        shadow = None
        if year == "morning":
            bad = target.assign(
                win_odds=9.81,
                place_odds=807.0,
                today_win_odds=83.0,
                odds10_win=131.0,
                place_low=200.0,
                place_high=800.0,
            )
            fake = _atlas(now, bad)
            shadow = dict(_compute(now, fake, known, grid))
        changed = {}
        output = now.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        for key, q in _compute(now, current, known, grid):
            changed[key] = evidence(now, q)
            if shadow is not None:
                np.testing.assert_array_equal(q, shadow[key])
            if key in fixed:
                output[[f"{key}_{head}" for head in HEADS]] = q
        results[year] = changed
        vectors.append(output)
        folds[year] = dict(
            training_last=str(train.days.max()),
            first_eval=str(now.days.min()),
            training_races=len(train.sizes),
            examined_races=len(now.sizes),
            exact_training_rank_fields=int(known.complete.sum()),
        )
        print(surface, year, len(now.sizes), flush=True)
    score = {}
    for key in grid:
        batch = {tag: rows[key] for tag, rows in results.items()}
        score[key] = {
            period: precedent.precedent.prior._summary(batch, tags)
            for period, tags in (
                ("teacher", ("2023", "2024")),
                *((year, (year,)) for year in PERIODS),
            )
        }
    both = [
        k
        for k, e in score.items()
        if all(e[t]["all_three_improved"] for t in ("teacher", "morning"))
    ]
    paths = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    return {
        "settings": len(grid),
        "selected_before_2023": sorted(fixed),
        "frozen_passes": sorted(fixed & set(both)),
        "exploratory_passes_including_frozen": both,
        "outcomes": score,
        "folds": folds,
        "selection_sha": election["selection_sha"],
        "prediction_sha": c.file_sha(paths),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, base.__file__, precedent.__file__)
    }
    active, pairs = base.load(pins)
    earlier, morning = _sources(pins, pairs)
    grid = _rules()
    registration = c.seal(
        {
            "release_sha": active["release_sha"],
            "rules": grid,
            "source_sha": pins,
            "same_day_win_place_odds_prediction_input": False,
            "fit_and_selection": "Use the entire first half of 2022 as reference races, select one setting per family "
            "in second half. 2023–24 primary. Each year's reference atlas is frozen before it begins. "
            "Snapshot forecast uses signed v16 and a reference atlas through end 2025.",
            "method": "Match earlier fields by specific declared race eligibility, venue, season or relative v16 "
            "prediction shape. Pool observed and expected categorical outcomes at ordinal rank among predictions, "
            "regularize toward an unchanged forecast, preserve per-field rank masses at inference.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    details = {
        s: _surface(s, pairs[s], earlier, morning, grid, store) for s in SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": registration["registration_sha"],
                "surfaces": details,
                "same_day_odds_mutation_bitwise_invariant": True,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
