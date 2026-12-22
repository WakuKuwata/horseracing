"""Validate odds-free course and distance transition residuals against v15."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_v4_joint_scores as scores
from . import stable_v15_research_baseline as base
from .stable_v7_residual_morning_parity import _morning_raw

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
PERIODS = ("2023", "2024", "2025", "2026", "morning")
CARDS = ("track_code", "venue_code", "distance", "joken_code")
LAG, MAX_DAYS, MAX_STARTS = 7, 730, 12
SPLIT = "2022-07-01"
FAMILIES = (
    "destination_length",
    "course_return",
    "direction_of_length_change",
    "same_travel_sequence",
    "return_after_diversion",
    "surface_transition",
    "class_adjusted_destination",
    "all_route_history",
)
DECAY, PENALTIES, SHARES = (145, 330), (0.025, 0.12), (0.20, 0.50, 0.80)


def _cards(pins, forecasts):
    native = p.forecast.dirt.t.HISTORY
    source = base._doc(base.DIRECTORY / "report.json", "report_sha", pins)
    pin = c.file_sha(native)
    c.require(source["input_sha"][str(native)] == pin, "V15_SEQUENCE_ARCHIVE_CARDS")
    pins[str(native)] = pin
    archived = pd.read_parquet(
        native,
        columns=[*KEYS, *CARDS],
        filters=[("race_date", ">=", "2022"), ("track_code", "in", [1, 2])],
    )
    path = p.forecast.c.MORNING
    test = base._doc(
        base.RECEIPT.parent / "flat-publisher-preflight.json", "preflight_sha", pins
    )
    pin = c.file_sha(path)
    c.require(pin == test["source_sha"][str(path)], "V15_SEQUENCE_MORNING_CARDS")
    pins[str(path)] = pin
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    days = sorted(
        set().union(*(set(saved.race_date) for _, saved in forecasts.values()))
    )
    raw = _morning_raw(manifest, days)
    saved = []
    for d in days:
        cutoff = datetime.fromisoformat(manifest["days"][d]["cutoff"])
        rows = publisher.morning.build_features(date.fromisoformat(d), raw[d], cutoff)
        saved.append(rows.loc[rows.entry_status.eq("started"), [*KEYS, *CARDS]])
    return archived, pd.concat(saved, ignore_index=True)


def _align(frame, entries, surface):
    cards = frame.merge(entries, on=KEYS, how="left", validate="one_to_one")
    cards = cards.assign(
        **{name: pd.to_numeric(cards[name], errors="coerce") for name in CARDS[:3]}
    )
    c.require(
        len(cards) == len(frame)
        and cards.track_code.eq({"turf": 1, "dirt": 2}[surface]).all()
        and cards.distance.gt(0).all()
        and cards.venue_code.between(1, 10).all(),
        "V15_SEQUENCE_CARD_COVERAGE",
    )
    card_class = cards.joken_code.astype("string").str.strip()
    return cards.assign(joken_code=card_class.mask(card_class.eq("")).fillna("?"))


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _classes(values):
    return values.astype("string").fillna("?").to_numpy(dtype=str)


def _direction(a, b):
    change = a - b
    return np.where(np.abs(change) < 200, 0, np.sign(change)).astype(np.int8)


def _material(panel, ledger, cutoff):
    """Compare the as-of target route to successive runs by the same horse."""
    q = panel.rows
    first = np.datetime_as_string(
        np.datetime64(panel.days.min(), "D") - np.timedelta64(MAX_DAYS * 2, "D")
    )
    hist = ledger.loc[ledger.race_date.le(cutoff) & ledger.race_date.ge(first)]
    identity = pd.concat([hist.horse_id, q.horse_id], ignore_index=True)
    old_horse, new_horse = np.split(pd.factorize(identity, sort=True)[0], [len(hist)])
    old_date, new_date = _days(hist.race_date), _days(q.race_date)
    stride = 100_000
    c.require((old_horse >= 0).all() and (new_date < stride).all(), "V15_SEQUENCE_KEYS")
    older = old_horse * stride + old_date
    ordering = np.argsort(older, kind="stable")
    older = older[ordering]
    c.require(
        len(older) and len(np.unique(older)) == len(older),
        "V15_SEQUENCE_UNIQUE_HORSE_DAY",
    )
    today = new_horse * stride + new_date
    windows = np.searchsorted(older, today - LAG, side="left")[:, None] - np.arange(
        1, MAX_STARTS + 1
    )
    ordered_prev = np.searchsorted(older, older - LAG, side="left") - 1
    hcode = old_horse[ordering]
    prev_ok = (ordered_prev >= 0) & (hcode[ordered_prev.clip(0)] == hcode)
    idx = windows.clip(0)
    take = (windows >= 0) & (hcode[idx] == new_horse[:, None])
    day_gap = new_date[:, None] - old_date[ordering][idx]
    c.require(np.all(day_gap[take] > LAG), "V15_SEQUENCE_ASOF")
    keep = take & (day_gap <= MAX_DAYS)
    prev_idx = ordered_prev[idx].clip(0)
    has_origin = prev_ok[idx] & keep
    track, venue, distance = (hist[k].to_numpy(int)[ordering] for k in CARDS[:3])
    curr_track, curr_venue, curr_distance = (
        q[k].to_numpy(int)[:, None] for k in CARDS[:3]
    )
    old_track, old_venue, old_dist = (x[idx] for x in (track, venue, distance))
    departure_track, departure_venue, departure_distance = (
        x[prev_idx] for x in (track, venue, distance)
    )
    origin_track, origin_venue, origin_dist = (
        x[:, :1] for x in (old_track, old_venue, old_dist)
    )
    origin_known = keep[:, :1]
    same_surface = old_track == curr_track
    same_venue = old_venue == curr_venue
    destination_near = np.abs(old_dist - curr_distance) <= 240
    destination_match = same_surface & destination_near
    actual_change = _direction(curr_distance, origin_dist)
    old_change = _direction(old_dist, departure_distance)
    same_direction = (old_change == actual_change) & has_origin & origin_known
    move_today = origin_track != curr_track
    known_origin = origin_known & has_origin
    switch_then = departure_track != old_track
    similar_origin = (departure_track == origin_track) & (
        np.abs(departure_distance - origin_dist) <= 400
    )
    recently_different = (
        (origin_track != curr_track)
        | (origin_venue != curr_venue)
        | (np.abs(origin_dist - curr_distance) > 300)
    ) & origin_known
    returned_then = (
        (departure_track != old_track)
        | (departure_venue != old_venue)
        | (np.abs(departure_distance - old_dist) > 300)
    )
    old_class = _classes(hist.joken_code)[ordering][idx]
    current_class = _classes(q.joken_code)[:, None]
    same_class = (old_class == current_class) & (old_class != "?")
    current_class_known = current_class != "?"
    actual = hist[["win", "top2", "top3"]].to_numpy(float)
    old_probabilities = hist[HEADS].to_numpy(float)
    residual = (actual - old_probabilities)[ordering][idx]
    return {
        "keep": keep,
        "gap": day_gap,
        "residual": residual,
        "contrast": {
            "destination_length": (
                destination_match,
                same_surface & ~destination_near,
                2.0,
            ),
            "course_return": (
                destination_match & same_venue,
                destination_match & ~same_venue,
                2.0,
            ),
            "direction_of_length_change": (
                same_surface & same_direction & (actual_change != 0),
                same_surface & known_origin & ~same_direction & (actual_change != 0),
                2.5,
            ),
            "same_travel_sequence": (
                destination_match & similar_origin & known_origin & same_direction,
                destination_match & known_origin & (~similar_origin | ~same_direction),
                2.5,
            ),
            "return_after_diversion": (
                destination_match
                & same_venue
                & returned_then
                & known_origin
                & recently_different,
                destination_match
                & same_venue
                & ~returned_then
                & known_origin
                & recently_different,
                2.0,
            ),
            "surface_transition": (
                destination_match
                & known_origin
                & move_today
                & switch_then
                & (departure_track == origin_track),
                destination_match & known_origin & move_today & ~switch_then,
                2.5,
            ),
            "class_adjusted_destination": (
                destination_match & same_class,
                destination_match
                & current_class_known
                & (old_class != "?")
                & ~same_class,
                3.0,
            ),
        },
    }


def _features(panel, raw, decay):
    weight = np.where(raw["keep"], np.exp2(-raw["gap"].clip(0, MAX_DAYS) / decay), 0.0)
    vectors, coverage = {}, {}
    for name, (current, other, prior) in raw["contrast"].items():

        def mean(allowed):
            w = weight * allowed
            count = w.sum(axis=1, keepdims=True)
            return (raw["residual"] * w[:, :, None]).sum(axis=1) / (
                prior + count
            ), count

        first, support = mean(current)
        alternative, _ = mean(other)
        correction = first - support / (prior + support) * alternative
        vectors[name] = base.precedent.prior._center(panel, correction)
        coverage[name] = int((support > 0).sum())
    vectors["all_route_history"] = np.column_stack(tuple(vectors.values()))
    coverage["all_route_history"] = int(
        np.any(np.abs(vectors["all_route_history"]) > 1e-12, axis=1).sum()
    )
    return vectors, coverage


def _catalog():
    configurations = (
        dict(family=family, half_life=decay, penalty=penalty, blend=share)
        for family, decay, penalty, share in product(FAMILIES, DECAY, PENALTIES, SHARES)
    )
    return {c.digest(r)[:16]: r for r in configurations}


def _fit(data, extracted):
    return {
        (family, decay, penalty): scores._fit(
            data, values, "runner_calibrated", penalty
        )
        for decay, families in extracted.items()
        for family, values in families.items()
        for penalty in PENALTIES
    }


def _predict(panel, extracts, config, fits):
    cache = {}
    for key, info in config.items():
        family, decay, penalty = (info[k] for k in ("family", "half_life", "penalty"))
        t = family, decay, penalty
        if t not in cache:
            cache[t] = panel._balanced(extracts[decay][family] @ fits[t]) - panel.p
        values = panel.p + info["blend"] * cache[t]
        panel.check(values)
        yield key, values


def _forecast(panel, extracts, config, fits):
    return {
        r: (panel.base, base.precedent.prior._vector_scores(panel, matrix), panel.days)
        for r, matrix in _predict(panel, extracts, config, fits)
    }


def _surface(surface, frames, history, config, store):
    arch, morning = frames[surface]
    panels = {
        y: p.Panel(arch.loc[arch.race_date.str.startswith(y)]) for y in base.YEARS
    }
    panels["morning"] = p.Panel(morning)
    fit, dev = (
        p.Panel(arch.loc[arch.race_date.str.startswith("2022") & gate])
        for gate in (arch.race_date.lt(SPLIT), arch.race_date.ge(SPLIT))
    )

    def describe(panel, cutoff):
        material = _material(panel, history, cutoff)
        tasks = {d: _features(panel, material, d) for d in DECAY}
        return ({d: x[0] for d, x in tasks.items()}, tasks[DECAY[0]][1])

    fits = _fit(fit, describe(fit, "2022-12-31")[0])
    development = _forecast(dev, describe(dev, "2022-12-31")[0], config, fits)

    def loss(key):
        old, new = map(p.accuracy._summarize, development[key][:2])
        return max((new[m] - old[m]) / old[m] for m in p.METRICS)

    locked = {
        min(
            (key for key in config if config[key]["family"] == f),
            key=lambda key: (loss(key), key),
        )
        for f in FAMILIES
    }
    report = c.seal(
        {
            "fit": "2022 H1",
            "select": "2022 H2",
            "chosen": sorted(locked),
            "worst_relative": {k: loss(k) for k in config},
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", report)
    design, coverage = {}, {}
    for y, panel in panels.items():
        cutoff = "2025-12-31" if y == "morning" else f"{y}-12-31"
        design[y], coverage[y] = describe(panel, cutoff)
    collected, vectors = {}, []
    for year in PERIODS:
        current = panels[year]
        last = "2025" if year == "morning" else str(int(year) - 1)
        years = [y for y in base.YEARS if y <= last]
        source = p.Panel(arch.loc[arch.race_date.le(f"{last}-12-31")])
        c.require(source.days.max() < current.days.min(), "V15_SEQUENCE_FIT_CHRONOLOGY")
        if year != "morning":
            fit_design = {
                d: {
                    f: np.concatenate([design[y][d][f] for y in years])
                    for f in FAMILIES
                }
                for d in DECAY
            }
            fits = _fit(source, fit_design)
        before = current.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        collected[year] = {}
        test = None
        if year == "morning":
            shadow = p.Panel(
                morning.assign(
                    win_odds=922.0,
                    place_odds=209.0,
                    market_rank=1,
                    place_low=21.0,
                    place_high=57.0,
                    odds10_win=9.0,
                )
            )
            test = dict(
                _predict(shadow, describe(shadow, "2025-12-31")[0], config, fits)
            )
        for key, matrix in _predict(current, design[year], config, fits):
            if test is not None:
                np.testing.assert_array_equal(matrix, test[key])
            collected[year][key] = (
                current.base,
                base.precedent.prior._vector_scores(current, matrix),
                current.days,
            )
            if key in locked:
                before[[f"{key}_{h}" for h in HEADS]] = matrix
        vectors.append(before)
        print(surface, year, len(current.days), flush=True)
    out = {}
    for key in config:
        table = {year: events[key] for year, events in collected.items()}
        periods = {
            "teacher": ("2023", "2024"),
            "morning": ("morning",),
            **{y: (y,) for y in PERIODS[:-1]},
        }
        out[key] = {
            period: base.precedent.prior._summary(table, years)
            for period, years in periods.items()
        }
    found = [
        k
        for k, r in out.items()
        if all(r[q]["all_three_improved"] for q in ("teacher", "morning"))
    ]
    filename = f"{surface}-frozen-predictions.parquet"
    return {
        "settings": len(config),
        "frozen": sorted(locked),
        "frozen_pass": [k for k in found if k in locked],
        "exploratory_passes_including_frozen": found,
        "results": out,
        "past_exact_profile_runners": coverage,
        "selection_sha": report["selection_sha"],
        "frozen_predictions_sha": c.file_sha(
            store.write_parquet(filename, pd.concat(vectors, ignore_index=True))
        ),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m)): c.file_sha(Path(m))
        for m in (__file__, base.__file__, scores.__file__)
    }
    current, baseline = base.load(pins)
    older, morning_cards = _cards(pins, baseline)
    data = {
        surface: (_align(archive, older, surface), _align(am, morning_cards, surface))
        for surface, (archive, am) in baseline.items()
    }
    history = pd.concat([x[0] for x in data.values()], ignore_index=True)
    grid = _catalog()
    registered = c.seal(
        {
            "production_release_sha": current["release_sha"],
            "rules": grid,
            "input_sha": pins,
            "odds_used_in_probability_input": False,
            "lookback_days": MAX_DAYS,
            "prior_outcome_lag_days": LAG,
            "method": "Compare each horse's out-of-year v15 expected outcomes to earlier official results. "
            "Use course, distance, condition and origin-to-destination match from signed cards. "
            "History strictly older than target D-7. Morning history capped at 2025-12-31.",
            "chronology": "2022 H1 fit, 2022 H2 lock one per family, 2023–24 teacher test, 2025–26 seasonal checks. "
            "2022 baseline is parent-v14 warmup; historic 2023–26 v15 recipes use prior-time fit; exact v15 saved morning.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    result = {
        surface: _surface(surface, data, history, grid, store)
        for surface in base.SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "production_release_sha": current["release_sha"],
                "registration_sha": registered["registration_sha"],
                "same_day_odds_mutation_bitwise_invariant": True,
                "production_changed": False,
                "results": result,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
