"""Test time-lagged connection effects after removing the v14 expected outcomes."""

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
from . import stable_v14_conditional_order as base
from .stable_v7_residual_morning_parity import _morning_raw

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, HEADS, LABELS, METRICS = base.KEYS, base.HEADS, base.LABELS, base.METRICS
CARDS = (
    "track_code",
    "distance",
    "venue_code",
    "jockey_id",
    "trainer_id",
    "sire_line",
    "damsire_line",
    "age",
)
PROPERTIES = {
    "jockey_effect": (("jockey_id", "track_code"), 18),
    "trainer_effect": (("trainer_id", "track_code"), 18),
    "rider_trainer_pair": (("jockey_id", "trainer_id", "track_code"), 10),
    "rider_all": (("jockey_id",), 24),
    "trainer_all": (("trainer_id",), 24),
    "rider_venue": (("jockey_id", "venue_code", "track_code"), 14),
    "trainer_venue": (("trainer_id", "venue_code", "track_code"), 14),
    "horse_rider": (("horse_id", "jockey_id", "track_code"), 3),
    "horse_only": (("horse_id", "track_code"), 4),
    "sire_context": (("sire_line", "distance_band", "track_code", "age_band"), 30),
    "sire_surface": (("sire_line", "track_code"), 30),
    "damsire_context": (
        ("damsire_line", "distance_band", "track_code", "age_band"),
        30,
    ),
    "damsire_surface": (("damsire_line", "track_code"), 30),
}
FAMILIES = (
    "jockey_and_trainer",
    "pair_beyond_individuals",
    "venue_beyond_individuals",
    "repeat_horse_rider",
    "lineage_by_distance_age",
    "cross_surface_connections",
    "pair_and_race_strength",
    "all_connections",
)
PENALTIES, SHARES = (0.025, 0.12), (0.20, 0.50, 0.80)
HALF_LIVES = (105, 315)
MONTH_LIMIT = 730
CUT = "2022-07-01"


def _sources(pins, frames):
    native = p.forecast.dirt.t.HISTORY
    proof = base._document(base.prior.TURF / "report.json", "report_sha", pins)
    digest = c.file_sha(native)
    c.require(
        digest == proof["source_sha"][str(native)], "V14_CONNECTION_ARCHIVED_CARD_SHA"
    )
    pins[str(native)] = digest
    archive = pd.read_parquet(
        native,
        columns=[*KEYS, *CARDS],
        filters=[("race_date", ">=", "2022-01-01"), ("track_code", "in", [1, 2])],
    )
    snapshot = p.forecast.c.MORNING
    preflight_path = base.RECEIPT.parent / "flat-publisher-preflight.json"
    preflight = base._document(preflight_path, "preflight_sha", pins)
    actual = c.file_sha(snapshot)
    c.require(
        actual == preflight["source_sha"][str(snapshot)],
        "V14_CONNECTION_MORNING_CARD_SHA",
    )
    pins[str(snapshot)] = actual
    manifest = publisher.rank._manifest(snapshot, "jrdb-morning-dataset-v1")
    stamps = sorted(
        set().union(*(set(saved.race_date) for _, saved in frames.values()))
    )
    original = _morning_raw(manifest, stamps)
    cards = []
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = publisher.morning.build_features(day, original[stamp], cutoff)
        cards.append(card.loc[card.entry_status.eq("started"), [*KEYS, *CARDS]])
    return archive, pd.concat(cards, ignore_index=True)


def _attach(rows, cards, surface):
    result = rows.merge(cards, on=KEYS, how="left", validate="one_to_one")
    c.require(
        len(result) == len(rows)
        and result.track_code.eq({"turf": 1, "dirt": 2}[surface]).all()
        and result.distance.gt(0).all(),
        "V14_CONNECTION_JOIN_COVERAGE",
    )
    return result.assign(
        age_band=pd.Series(
            np.where(result.age.le(3).fillna(False), "under4", "adult"), dtype="string"
        ).where(result.age.notna()),
        distance_band=np.digitize(result.distance.to_numpy(float), (1401, 1801, 2201)),
    )


def _day(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _estimate(panel, ledger, columns, shrinkage, timescale):
    history, target = ledger[list(columns)], panel.rows[list(columns)]
    entries = pd.concat([history, target], ignore_index=True)
    verified = entries.notna().all(axis=1).to_numpy(bool)
    cats = entries.astype("string")
    bad = cats.apply(
        lambda x: x.isin(
            ("", "unknown", "nan", "None", "<NA>")
            + (("0", "00", "000", "00000") if x.name.endswith(("_id", "_line")) else ())
        )
    )
    verified = verified & ~bad.any(axis=1).to_numpy(bool)
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(cats), sort=False)
    old_code, new_code = np.split(codes, [len(ledger)])
    old_ok, new_ok = np.split(verified, [len(ledger)])
    raw_day = _day(ledger.race_date)[old_ok]
    origin = _day(["2022-01-01"])[0]
    source_date, query = raw_day - origin, _day(panel.rows.race_date) - origin
    stride = 100_000
    key = old_code[old_ok] * stride + source_date
    order = np.argsort(key, kind="stable")
    dates = source_date[order]
    keys = key[order]
    static = new_code * stride + query
    lo = np.searchsorted(keys, static - MONTH_LIMIT, side="left")
    hi = np.searchsorted(keys, static - base.prior.LAG, side="left")
    has_history = hi > lo
    c.require(
        np.all(query[has_history] - dates[hi[has_history] - 1] > base.prior.LAG),
        "V14_CONNECTION_FUTURE_LABEL",
    )
    labels = ledger[["win", "top2", "top3"]].to_numpy(float)[old_ok][order]
    forecasts = ledger[HEADS].to_numpy(float)[old_ok][order]
    weight = np.exp2(dates / timescale)
    facts = np.column_stack((np.ones(len(labels)), labels - forecasts))
    category = old_code[old_ok][order]
    sums = (
        pd.DataFrame(facts * weight[:, None])
        .groupby(category, sort=False)
        .cumsum()
        .to_numpy()
    )
    include = has_history & new_ok
    recency = np.zeros((len(target), facts.shape[1]))
    recency[include] = sums[hi[include] - 1]
    nonempty = np.flatnonzero(include & (lo > 0))
    internal = nonempty[category[lo[nonempty] - 1] == new_code[nonempty]]
    recency[internal] -= sums[lo[internal] - 1]
    recency /= np.exp2(query[:, None] / timescale)
    support = np.maximum(recency[:, :1], 0)
    return recency[:, 1:] / (shrinkage + support), support


def _design(panel, ledger, timescale):
    first = np.datetime_as_string(
        np.datetime64(panel.days.min(), "D") - np.timedelta64(MONTH_LIMIT, "D")
    )
    ledger = ledger.loc[
        ledger.race_date.ge(first) & ledger.race_date.lt(panel.days.max())
    ]
    profiles = {
        name: _estimate(panel, ledger, cols, shrink, timescale)
        for name, (cols, shrink) in PROPERTIES.items()
    }
    arr = {k: v[0] for k, v in profiles.items()}
    support = {k: v[1] for k, v in profiles.items()}

    def delta(name, reference):
        amount = support[name] / (support[name] + PROPERTIES[name][1])
        # Use the shrunk local residual and remove marginal signal in the same proportion.
        return arr[name] - amount * reference

    persons = np.column_stack((arr["jockey_effect"], arr["trainer_effect"]))
    pair = delta("rider_trainer_pair", arr["jockey_effect"] + arr["trainer_effect"])
    venue = np.column_stack(
        (
            delta("rider_venue", arr["jockey_effect"]),
            delta("trainer_venue", arr["trainer_effect"]),
        )
    )
    repeat = delta("horse_rider", arr["horse_only"] + arr["jockey_effect"])
    lineage = np.column_stack(
        (
            delta("sire_context", arr["sire_surface"]),
            delta("damsire_context", arr["damsire_surface"]),
        )
    )
    transfer = np.column_stack(
        (
            arr["rider_all"] - arr["jockey_effect"],
            arr["trainer_all"] - arr["trainer_effect"],
        )
    )
    pair_shape = np.column_stack(
        (pair, pair * np.tanh(panel.p * panel.sizes[panel.races, None] - 1))
    )
    designs = dict(
        zip(
            FAMILIES,
            (
                persons,
                pair,
                venue,
                repeat,
                lineage,
                transfer,
                pair_shape,
                np.column_stack((persons, pair, venue, repeat, lineage, transfer)),
            ),
            strict=True,
        )
    )
    return {name: base.prior._center(panel, data) for name, data in designs.items()}


def _rules():
    records = (
        dict(family=f, half_life=d, penalty=p, share=s)
        for f, d, p, s in product(FAMILIES, HALF_LIVES, PENALTIES, SHARES)
    )
    return {c.digest(record)[:16]: record for record in records}


def _parameters(train, education):
    return {
        (family, d, penalty): scores._fit(train, values, "runner_calibrated", penalty)
        for d, features in education.items()
        for family, values in features.items()
        for penalty in PENALTIES
    }


def _forecast(panel, features, rules, fit):
    loaded = {}
    for key, rule in rules.items():
        family, d, penalty = (rule[x] for x in ("family", "half_life", "penalty"))
        k = family, d, penalty
        if k not in loaded:
            loaded[k] = panel._balanced(features[d][family] @ fit[k]) - panel.p
        output = panel.p + rule["share"] * loaded[k]
        panel.check(output)
        yield key, output


def _score(panel, generated):
    return {
        key: (panel.base, base.prior._vector_scores(panel, probs), panel.days)
        for key, probs in generated
    }


def _surface(surface, frames, ledger, rules, store):
    history, morning = frames[surface]
    evaluations = {"morning": p.Panel(morning)}
    evaluations.update(
        {
            str(y): p.Panel(history.loc[history.race_date.str.startswith(str(y))])
            for y in range(2022, 2027)
        }
    )
    train = p.Panel(history.loc[history.race_date.lt(CUT)])
    dev = p.Panel(
        history.loc[
            history.race_date.ge(CUT) & history.race_date.str.startswith("2022")
        ]
    )
    restricted = ledger.loc[ledger.race_date.lt("2026")]
    panel_features = {
        y: {
            d: _design(panel, restricted if y == "morning" else ledger, d)
            for d in HALF_LIVES
        }
        for y, panel in evaluations.items()
    }
    learn = _parameters(train, {d: _design(train, ledger, d) for d in HALF_LIVES})
    features = {d: _design(dev, ledger, d) for d in HALF_LIVES}
    development = _score(dev, _forecast(dev, features, rules, learn))

    def rank(key):
        old, new = map(p.accuracy._summarize, development[key][:2])
        return max((new[m] - old[m]) / old[m] for m in METRICS)

    locked = {
        min(
            (k for k, r in rules.items() if r["family"] == f),
            key=lambda k: (rank(k), k),
        )
        for f in FAMILIES
    }
    report = c.seal(
        {
            "selection": "2022 H2",
            "previous_fit": "2022 H1",
            "locked": sorted(locked),
            "worst_relative": {key: rank(key) for key in rules},
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", report)

    results, outputs = {}, []
    for year in base.PERIODS:
        current = evaluations[year]
        last = "2025" if year == "morning" else str(int(year) - 1)
        years = [y for y in ("2022", "2023", "2024", "2025") if y <= last]
        source = p.Panel(history.loc[history.race_date.le(last + "-12-31")])
        assert source.days.max() < current.days.min()
        if year != "morning":
            x = {
                d: {
                    f: np.concatenate([panel_features[y][d][f] for y in years])
                    for f in FAMILIES
                }
                for d in HALF_LIVES
            }
            learn = _parameters(source, x)
        features = panel_features[year]
        results[year] = {}
        selected = current.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        if year == "morning":
            altered = p.Panel(
                morning.assign(
                    win_odds=900.0,
                    place_odds=71.0,
                    place_low=8.0,
                    place_high=82.0,
                    odds10_win=4.0,
                    market_rank=1,
                )
            )
            shadow = {d: _design(altered, restricted, d) for d in HALF_LIVES}
            for d in HALF_LIVES:
                for f in FAMILIES:
                    np.testing.assert_array_equal(features[d][f], shadow[d][f])
        for key, probs in _forecast(current, features, rules, learn):
            results[year][key] = (
                current.base,
                base.prior._vector_scores(current, probs),
                current.days,
            )
            if key in locked:
                selected[[f"{key}_{h}" for h in HEADS]] = probs
        outputs.append(selected)
        print(surface, year, len(current.days), flush=True)
    board = {}
    for key in rules:
        by_year = {y: d[key] for y, d in results.items()}
        cohorts = {
            "teacher": ("2023", "2024"),
            "morning": ("morning",),
            **{y: (y,) for y in base.PERIODS[:-1]},
        }
        board[key] = {
            name: base.prior._summary(by_year, labels)
            for name, labels in cohorts.items()
        }
    hits = [
        k
        for k, z in board.items()
        if all(z[name]["all_three_improved"] for name in ("teacher", "morning"))
    ]
    asset = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(outputs, ignore_index=True)
    )
    return dict(
        round_settings=len(rules),
        frozen=len(locked),
        frozen_pass=[k for k in hits if k in locked],
        exploratory_pass_including_frozen=hits,
        evaluation=board,
        output_sha=c.file_sha(asset),
        selection_sha=report["selection_sha"],
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(name)): c.file_sha(Path(name))
        for name in (__file__, base.__file__, scores.__file__)
    }
    active, forecasts = base._inputs(pins)
    cards, saved = _sources(pins, forecasts)
    frames = {
        name: (_attach(old, cards, name), _attach(morning, saved, name))
        for name, (old, morning) in forecasts.items()
    }
    ledger = pd.concat([frames[name][0] for name in base.SURFACES], ignore_index=True)
    c.require(not ledger.duplicated(KEYS).any(), "V14_CONNECTION_DUPLICATED_LEDGER")
    rules = _rules()
    registration = c.seal(
        {
            "flat_release_sha": active["release_sha"],
            "sources": pins,
            "rules": rules,
            "inputs_knowable": "Only sealed JRDB current-card identities and prior D-8 or earlier finish residuals. "
            "Warmup begins 2022, before 2023–24 holdout. Saved-morning ledger is capped at 2025-12-31.",
            "objective": "Incremental exact rank margins relative to v14; only 2022-H2 selections are primary.",
            "target_market_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    outcome = {
        name: _surface(name, frames, ledger, rules, store) for name in base.SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "flat_release_sha": active["release_sha"],
                "registration_sha": registration["registration_sha"],
                "identical_predictions_under_same_day_odds_mutation": True,
                "adopted": False,
                "results": outcome,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
