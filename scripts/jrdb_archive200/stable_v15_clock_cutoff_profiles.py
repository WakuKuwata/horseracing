"""Test the clock context of a horse's prior finish and missed placing boundaries."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_v4_joint_scores as scoring
from . import stable_v15_finish_uncertainty as clocks
from . import stable_v15_research_baseline as base
from . import stable_v15_running_style_graph as source

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
FIELDS = clocks.FIELDS
CARD = ("track_code", "distance")
FAMILIES = (
    "near_misses_at_win",
    "near_misses_at_place",
    "clean_vs_clear_placing",
    "clock_quality_conditional_on_rank",
    "particular_course_distance",
    "near_miss_vs_wider_loss",
    "joined_margin_profile",
)
DECAY = (120, 300)
PENALTIES, SHARES = (0.025, 0.12), (0.20, 0.50, 0.80)
SPLIT = "2022-07-01"
LOOKBACK, LAG = 540, 7
ROLES = ("2023", "2024", "2025", "2026", "morning")


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _facts(raw):
    c.require(not raw.duplicated(KEYS).any(), "V15_CLOCK_PROFILE_KEYS")
    frame = raw.loc[raw.track_code.isin((1, 2))].copy()
    rate = 1000 * frame.finish_time / frame.distance
    valid = (
        rate.between(45, 95)
        & frame.finish_order.between(1, 18)
        & ~frame.abnormal_code.isin((3, 4, 5, 6))
    )
    frame = frame.loc[valid].assign(rate=rate[valid])
    groups = frame.groupby(KEYS[:2], sort=False, observed=True)
    scale = (groups.rate.transform("median") - groups.rate.transform("min")).clip(
        0.15, 2.7
    )
    cardinal = ((groups.rate.transform("median") - frame.rate) / scale).clip(-3, 1)
    frank = (
        1
        - 2
        * (frame.finish_order - 1)
        / (groups.rate.transform("size") - 1).clip(lower=1)
    ).clip(-1, 1)
    terms = {}
    for cutoff in (1, 2, 3):
        left = (
            groups.rate.transform("min")
            if cutoff == 1
            else frame.rate.where(frame.finish_order.eq(cutoff))
            .groupby([frame[k] for k in KEYS[:2]], sort=False)
            .transform("min")
        )
        right = (
            frame.rate.where(frame.finish_order.eq(cutoff + 1))
            .groupby([frame[k] for k in KEYS[:2]], sort=False)
            .transform("min")
        )
        # Distinguish a confirmed non-placing close call from a wider defeat and a clear placing.
        gap = frame.rate - (left + right) / 2
        stamped = left.notna() & right.notna() & right.ge(left)
        closeness = np.exp(-abs(gap) / scale.clip(0.10, 0.65)).where(stamped)
        good = frame.finish_order.le(cutoff)
        terms[f"near{cutoff}"] = closeness.where(~good, 0).where(stamped)
        terms[f"clear{cutoff}"] = (1 - closeness).where(good, 0).where(stamped)
        terms[f"wider{cutoff}"] = (1 - closeness).where(~good, 0).where(stamped)
    return frame[[*KEYS, *CARD]].assign(
        **terms, rank_clock=cardinal - frank, field_gap=scale
    )


def _features(panel, card, ledger):
    identity = pd.concat([ledger.horse_id, card.horse_id], ignore_index=True)
    old, current = np.split(pd.factorize(identity, sort=True)[0], [len(ledger)])
    days, target_days = _days(ledger.race_date), _days(card.race_date)
    order = np.argsort(old * 100_000 + days, kind="stable")
    key = (old * 100_000 + days)[order]
    ends = np.searchsorted(key, current * 100_000 + target_days - LAG, side="right")
    slice_ = ends[:, None] - np.arange(1, 13)
    idx = order[slice_.clip(0)]
    elapsed = target_days[:, None] - days[idx]
    verified = (slice_ >= 0) & (old[idx] == current[:, None])
    c.require((elapsed[verified] >= LAG).all(), "V15_CLOCK_PROFILE_CUTOFF")
    same = (
        verified
        & (elapsed <= LOOKBACK)
        & (
            ledger.track_code.to_numpy(int)[idx]
            == card.track_code.to_numpy(int)[:, None]
        )
    )
    close = (
        abs(ledger.distance.to_numpy(int)[idx] - card.distance.to_numpy(int)[:, None])
        <= 300
    )
    same_venue = (
        ledger.race_id.str[4:6].to_numpy()[idx]
        == card.race_id.str[4:6].to_numpy()[:, None]
    )
    valid = [
        "near1",
        "near2",
        "near3",
        "clear1",
        "clear2",
        "clear3",
        "wider1",
        "wider2",
        "wider3",
        "rank_clock",
        "field_gap",
    ]
    x = ledger[valid].to_numpy(float)[idx]
    sets = {}
    for age in DECAY:
        temp = np.where(same, np.exp2(-elapsed.clip(0, LOOKBACK) / age), 0)

        def mean(mask):
            weight = (temp * mask)[:, :, None]
            return (weight * np.nan_to_num(x)).sum(axis=1) / (
                2 + (weight * np.isfinite(x)).sum(axis=1)
            )

        all_races = mean(True)
        route = mean(close & same_venue)
        proximity = mean(close)
        volumes = (
            all_races[:, [0, 3]],
            all_races[:, [1, 2]],
            all_races[:, 3:6],
            all_races[:, 9:11],
            np.column_stack(
                (route[:, [0, 2, 9]] - proximity[:, [0, 2, 9]], proximity[:, [1, 2]])
            ),
            all_races[:, :3] - 0.5 * all_races[:, 6:9],
        )
        sets[age] = {
            name: base.precedent.prior._center(panel, f)
            for name, f in zip(
                FAMILIES, (*volumes, np.column_stack(volumes)), strict=True
            )
        }
    return sets


def _attach(panel, card, surface):
    table = panel.rows[KEYS].merge(
        card[[*KEYS, *CARD]], on=KEYS, how="left", validate="one_to_one"
    )
    c.require(
        table.track_code.eq({"turf": 1, "dirt": 2}[surface]).all()
        and table.distance.gt(0).all(),
        "V15_CLOCK_PROFILE_CARD",
    )
    return table


def _morning(panel, surf, form, archive, manifest):
    stamps = sorted(set(panel.days))
    originals = source.form_study._morning_raw(manifest, stamps)
    blocks = {}
    receipts = {}
    for s in stamps:
        day = date.fromisoformat(s)
        cutoff = datetime.fromisoformat(manifest["days"][s]["cutoff"])
        c.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "V15_CLOCK_PROFILE_ARCHIVE_ASOF",
        )
        end = day - timedelta(days=LAG)
        actual = source.publisher.morning.build_features(day, originals[s], cutoff)
        members = source.publisher._recent(end, cutoff)
        raw = pd.concat(
            [
                form.loc[form.race_date.le(end.isoformat())],
                *(
                    source.publisher._result_fields(m)[0][[*KEYS, *FIELDS]]
                    for m in members
                ),
            ],
            ignore_index=True,
        )
        only = scoring._subset(panel, panel.days == s)
        cards = _attach(only, actual, surf)
        ledger = _facts(
            raw.loc[raw.race_date.ge((day - timedelta(days=LOOKBACK)).isoformat())]
        )
        values = _features(only, cards, ledger)
        exposed = cards.assign(
            win_odds=908.0,
            place_odds=95.0,
            odds10_win=1.01,
            place_low=55.2,
            place_high=88.7,
        )
        mutant = _features(only, exposed, ledger)
        for age in DECAY:
            for k in FAMILIES:
                np.testing.assert_array_equal(values[age][k], mutant[age][k])
        blocks[s] = values
        receipts[s] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": [source.publisher.morning.reference(m) for m in members],
        }
    return {
        age: {k: np.concatenate([x[age][k] for x in blocks.values()]) for k in FAMILIES}
        for age in DECAY
    }, receipts


def _catalog():
    rules = (
        dict(family=f, half_life=h, penalty=r, share=s)
        for f, h, r, s in product(FAMILIES, DECAY, PENALTIES, SHARES)
    )
    return {c.digest(x)[:16]: x for x in rules}


def _fit(panel, design):
    return {
        (f, age, pen): scoring._fit(panel, x, "runner_calibrated", pen)
        for age, v in design.items()
        for f, x in v.items()
        for pen in PENALTIES
    }


def _compute(panel, design, rules, fit):
    cache = {}
    for key, rule in rules.items():
        f, h, l2 = tuple(rule[x] for x in ("family", "half_life", "penalty"))
        if (f, h, l2) not in cache:
            cache[f, h, l2] = panel._balanced(design[h][f] @ fit[f, h, l2]) - panel.p
        prob = panel.p + rule["share"] * cache[f, h, l2]
        panel.check(prob)
        yield key, prob


def _study(surface, pair, card, form, archive, manifest, grid, store):
    historic, morning = map(p.Panel, pair)
    ledger = _facts(form)
    pre = _features(historic, _attach(historic, card, surface), ledger)
    live, receipts = _morning(morning, surface, form, archive, manifest)

    def subset(mask):
        return scoring._subset(historic, mask), {
            age: {k: x[mask[historic.races]] for k, x in fields.items()}
            for age, fields in pre.items()
        }

    train, features = subset(historic.days < SPLIT)
    fit = _fit(train, features)
    dev, features = subset((historic.days >= SPLIT) & (historic.days < "2023"))
    selection = {
        k: scoring._score(dev, q, np.ones(len(dev.sizes), bool))
        for k, q in _compute(dev, features, grid, fit)
    }
    fixed = {
        min(
            (k for k, r in grid.items() if r["family"] == f),
            key=lambda k: (selection[k]["worst_relative"], k),
        )
        for f in FAMILIES
    }
    decision = c.seal(
        {
            "fit": "2022 H1",
            "select": "2022 H2",
            "frozen": sorted(fixed),
            "selection": selection,
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", decision)
    output, vectors = {}, []
    for y in ROLES:
        train_until = "2025-12-31" if y == "morning" else f"{int(y) - 1}-12-31"
        prior, features = subset(historic.days <= train_until)
        if y != "morning":
            panel, design = subset(np.char.startswith(historic.days.astype(str), y))
            fit = _fit(prior, features)
        else:
            panel, design = morning, live
        c.require(prior.days.max() < panel.days.min(), "V15_CLOCK_PROFILE_CHRONOLOGY")
        output[y] = {}
        snapshot = panel.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=y)
        for k, q in _compute(panel, design, grid, fit):
            output[y][k] = (
                panel.base,
                base.precedent.prior._vector_scores(panel, q),
                panel.days,
            )
            if k in fixed:
                snapshot[[f"{k}_{h}" for h in HEADS]] = q
        vectors.append(snapshot)
        print(surface, y, len(panel.sizes), flush=True)
    result = {}
    for k in grid:
        ev = {y: output[y][k] for y in ROLES}
        summary = {y: base.precedent.prior._summary(ev, (y,)) for y in ROLES}
        summary["teacher"] = base.precedent.prior._summary(ev, ("2023", "2024"))
        result[k] = summary
    passed = [
        k
        for k, r in result.items()
        if all(r[q]["all_three_improved"] for q in ("teacher", "morning"))
    ]
    filename = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    return dict(
        settings=len(grid),
        frozen_pass=sorted(fixed & set(passed)),
        all_pass=passed,
        results=result,
        selection_sha=decision["selection_sha"],
        prediction_sha=c.file_sha(filename),
        saved_source=receipts,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(s)): c.file_sha(Path(s))
        for s in (__file__, base.__file__, source.__file__)
    }
    active, frames = base.load(pins)
    cards, _, archive, manifest = source._sources(pins)
    path = source.RELEASE_ROOT / "release/form.parquet"
    form = pd.read_parquet(
        path, columns=[*KEYS, *FIELDS], filters=[("race_date", ">=", "2020-07-01")]
    )
    grid = _catalog()
    note = c.seal(
        {
            "release_sha": active["release_sha"],
            "inputs": pins,
            "rules": grid,
            "same_day_odds_input": False,
            "design": "Compare historical median-relative clock, actual finishing rank, and distances to time "
            "boundaries around first, second and third place. Full signed official JRDB fields before target D-7, "
            "including actually received formal originals for morning. Train with 2022 H1, select 2022 H2, evaluate 2023–24 and 2026 exact AM.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", note)
    scores = {
        s: _study(s, frames[s], cards, form, archive, manifest, grid, store)
        for s in base.SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": note["registration_sha"],
                "results": scores,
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
