"""Test odds-free competition between JRDB-stable and pedigree-line co-entrants."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_v4_joint_scores as joint
from . import stable_v14_connection_residuals as originals
from . import stable_v16_research_baseline as base

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
CARD = ("trainer_id", "sire_line", "damsire_line", "track_code")
FAMILIES = (
    "stablemate_count_mass",
    "stablemate_head_similarity",
    "stablemate_rank_order",
    "stablemate_draw_separation",
    "opponents_from_multi_entry_stables",
    "same_sire_line_peers",
    "same_damsire_line_peers",
    "both_line_groups",
    "profile_density_control",
    "joint_roster_groups",
)
PENALTIES, SHARES = (0.025, 0.12), (0.20, 0.50, 0.80)
GATES = ("all", "direct_evidence")
SPLIT = "2022-07-01"
ROLES = ("2023", "2024", "2025", "2026", "morning")


def _attach(panel, source, side):
    card = panel.rows[KEYS].merge(
        source[[*KEYS, *CARD]], on=KEYS, how="left", validate="one_to_one"
    )
    c.require(
        card.track_code.eq({"turf": 1, "dirt": 2}[side]).fillna(False).all()
        and card.trainer_id.notna().all(),
        "V16_ROSTER_CARDS",
    )
    return card


def _distinct_labels(values):
    valid = values.notna()
    names = values.astype("string").str.strip().fillna("").to_numpy(str)
    valid = valid.to_numpy() & ~np.isin(
        names, ("", "0", "00", "000", "00000", "unknown", "?")
    )
    return names, valid


def _comparisons(card, rows, column, diagonal):
    names, active = _distinct_labels(card[column])
    q, known = names[rows], active[rows]
    return (
        (q[:, :, None] == q[:, None, :])
        & (known[:, :, None] & known[:, None, :])
        & ~diagonal
    )


def _fractions(matrix, probabilities):
    count = matrix.sum(axis=2)
    scale = np.maximum(count, 1)[..., None]
    mass = np.einsum("rhj,rjk->rhk", matrix, probabilities)
    return count, mass, mass / scale


def _features(panel, card):
    layouts, gate_arrays = {}, {}
    for n, rows in panel.rows_by_size.items():
        probabilities = panel.p[rows]
        self_ = np.eye(n, dtype=bool)[None, :, :]
        trainer = _comparisons(card, rows, "trainer_id", self_)
        sire = _comparisons(card, rows, "sire_line", self_)
        dam = _comparisons(card, rows, "damsire_line", self_)
        strength = (probabilities * n).clip(0, 5)
        affinity = np.exp(
            -np.abs(strength[:, :, None, :] - strength[:, None, :, :]).mean(axis=3)
        )
        affinity = affinity * ~self_
        tc, tm, ta = _fractions(trainer, probabilities)
        sc, sm, sa = _fractions(sire, probabilities)
        dc, dm, da = _fractions(dam, probabilities)
        member = tc > 0
        grouped_probability = np.einsum("ri,rik->rk", member, probabilities)
        # Competition from other multi-entry stables, applied to every runner.
        removed = np.where(member[:, :, None], tm + probabilities, 0.0)
        other_group_mass = np.clip(grouped_probability[:, None, :] - removed, 0, 3)
        draw = panel.rows.horse_number.to_numpy(int)[rows]
        separation = np.abs(draw[:, :, None] - draw[:, None, :]) / np.maximum(
            draw.max(axis=1)[:, None, None] - 1, 1
        )
        near = np.exp(-4 * separation)
        tied = strength[:, :, None, 0] == strength[:, None, :, 0]
        stronger = (strength[:, :, None, 0] < strength[:, None, :, 0]) | (
            tied & (draw[:, :, None] > draw[:, None, :])
        )
        stable_rival_density = np.sum(trainer * affinity, axis=2) / np.maximum(tc, 1)
        overall_crowding = np.sum(affinity, axis=2) / (n - 1)
        lineage_gate = (sc > 0) | (dc > 0)
        dimensions = (
            np.concatenate(
                (np.log1p(tc)[..., None], tm, ta - strength / n * member[..., None]),
                axis=2,
            ),
            np.concatenate(
                (
                    stable_rival_density[..., None],
                    (tm * n).clip(0, 5) * stable_rival_density[..., None],
                ),
                axis=2,
            ),
            np.concatenate(
                (
                    (stronger & trainer).sum(axis=2, keepdims=True)
                    / np.maximum(tc, 1)[..., None],
                    (ta * n - strength) * member[..., None],
                ),
                axis=2,
            ),
            np.stack(
                (
                    (trainer * near).sum(axis=2),
                    (trainer * separation).sum(axis=2),
                    (trainer * near * probabilities[:, None, :, 0]).sum(axis=2),
                ),
                axis=2,
            ),
            np.concatenate(
                (other_group_mass, other_group_mass * np.tanh(strength - 1)), axis=2
            ),
            np.concatenate(
                (
                    np.log1p(sc)[..., None],
                    sm,
                    (sa * n - strength) * (sc > 0)[..., None],
                ),
                axis=2,
            ),
            np.concatenate(
                (
                    np.log1p(dc)[..., None],
                    dm,
                    (da * n - strength) * (dc > 0)[..., None],
                ),
                axis=2,
            ),
            np.concatenate(
                ((sc * dc > 0)[..., None], (sm + dm), np.minimum(sm, dm)), axis=2
            ),
            np.concatenate(
                (
                    overall_crowding[..., None],
                    np.tanh(strength - 1) * overall_crowding[..., None],
                ),
                axis=2,
            ),
        )
        composite = np.concatenate(dimensions[:7], axis=2)
        cohort_has_stable = member.any(axis=1)
        cohort_has_line = lineage_gate.any(axis=1)
        overlap = np.logical_and(cohort_has_stable, cohort_has_line)
        observed = (
            (cohort_has_stable,) * 5
            + (cohort_has_line,) * 3
            + (np.ones(len(rows), bool), overlap)
        )
        for name, raw, good_race in zip(
            FAMILIES, (*dimensions, composite), observed, strict=True
        ):
            if name not in layouts:
                layouts[name] = np.empty((len(panel.p), raw.shape[2]))
                gate_arrays[name] = np.zeros(len(panel.sizes), bool)
            layouts[name][rows] = raw
            gate_arrays[name][panel.races[rows[:, 0]]] = good_race
    return {
        k: base.earlier.precedent.prior._center(panel, v) for k, v in layouts.items()
    }, gate_arrays


def _rules():
    parts = (
        dict(family=f, penalty=q, share=s, gate=g)
        for f, q, s, g in product(FAMILIES, PENALTIES, SHARES, GATES)
        if f != "profile_density_control" or g == "all"
    )
    return {c.digest(v)[:16]: v for v in parts}


def _fit(panel, features):
    return {
        (name, pen): joint._fit(panel, field, "runner_calibrated", pen)
        for name, field in features.items()
        for pen in PENALTIES
    }


def _predict(panel, design, gate, rules, fit):
    keys = {}
    for token, r in rules.items():
        identity = r["family"], r["penalty"]
        if identity not in keys:
            keys[identity] = (
                panel._balanced(design[identity[0]] @ fit[identity]) - panel.p
            )
        apply = 1 if r["gate"] == "all" else gate[r["family"]][panel.races, None]
        after = panel.p + r["share"] * apply * keys[identity]
        panel.check(after)
        yield token, after


def _study(side, pair, archive_cards, morning_cards, grid, store):
    older, morning = map(p.Panel, pair)

    def characterize(panel, source):
        return _features(panel, _attach(panel, source, side))

    older_design, older_gate = characterize(older, archive_cards)
    live, live_gate = characterize(morning, morning_cards)
    prices = morning_cards.assign(
        win_odds=217.0,
        place_odds=8.1,
        place_low=1.5,
        place_high=301.0,
        odds10_win=27.0,
        market_rank=1,
    )
    bits, gates = characterize(morning, prices)
    for name in FAMILIES:
        np.testing.assert_array_equal(bits[name], live[name])
        np.testing.assert_array_equal(gates[name], live_gate[name])

    def subset(mask):
        return (
            joint._subset(older, mask),
            {k: v[mask[older.races]] for k, v in older_design.items()},
            {k: v[mask] for k, v in older_gate.items()},
        )

    start, ft, _ = subset(older.days < SPLIT)
    first = _fit(start, ft)
    dev, fd, gd = subset((older.days >= SPLIT) & (older.days < "2023"))
    check = {
        k: joint._score(dev, q, np.ones(len(dev.sizes), bool))
        for k, q in _predict(dev, fd, gd, grid, first)
    }
    frozen = {
        min(
            (k for k, r in grid.items() if r["family"] == f),
            key=lambda k: (check[k]["worst_relative"], k),
        )
        for f in FAMILIES
    }
    selection = c.seal(
        {
            "fit": "2022 H1",
            "selection": "2022 H2",
            "frozen": sorted(frozen),
            "development_scores": check,
        },
        "selection_sha",
    )
    store.write_json(f"{side}-selection.json", selection)
    all_rows, estimates, group_coverage = [], {}, {}
    fit = None
    for year in ROLES:
        until = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        ref, x, _ = subset(older.days <= until)
        if year != "morning":
            fit = _fit(ref, x)
            current, design, gate = subset(
                np.char.startswith(older.days.astype(str), year)
            )
        else:
            current, design, gate = morning, live, live_gate
        c.require(ref.days.max() < current.days.min(), "V16_ROSTER_CHRONOLOGY")
        group_coverage[year] = {k: int(v.sum()) for k, v in gate.items()}
        saved = current.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        estimates[year] = {}
        for k, q in _predict(current, design, gate, grid, fit):
            estimates[year][k] = (
                current.base,
                base.earlier.precedent.prior._vector_scores(current, q),
                current.days,
            )
            if k in frozen:
                saved[[f"{k}_{h}" for h in HEADS]] = q
        all_rows.append(saved)
        print(side, year, len(current.sizes), flush=True)

    def summarize(rule):
        values = {y: book[rule] for y, book in estimates.items()}
        years = {"teacher": ("2023", "2024"), **{y: (y,) for y in ROLES}}
        return {
            k: base.earlier.precedent.prior._summary(values, cohort)
            for k, cohort in years.items()
        }

    result = {k: summarize(k) for k in grid}
    passing = [
        k
        for k, v in result.items()
        if all(v[p]["all_three_improved"] for p in ("teacher", "morning"))
    ]
    tape = store.write_parquet(
        f"{side}-frozen-predictions.parquet", pd.concat(all_rows, ignore_index=True)
    )
    return {
        "settings": len(grid),
        "frozen_pass": sorted(frozen.intersection(passing)),
        "frozen": sorted(frozen),
        "all_pass": passing,
        "results": result,
        "race_coverage": group_coverage,
        "prediction_sha": c.file_sha(tape),
        "selection_sha": selection["selection_sha"],
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(x)): c.file_sha(Path(x))
        for x in (__file__, base.__file__, originals.__file__, joint.__file__)
    }
    active, frames = base.load(pins)
    historic, morning = originals._sources(pins, frames)
    rules = _rules()
    registration = c.seal(
        {
            "release_sha": active["release_sha"],
            "rules": rules,
            "inputs_sha": pins,
            "same_day_win_place_odds_prediction_input": False,
            "method": "Use known JRDB trainer ID, sire/damsire lineage and draw, with v16 premarket head shape. "
            "Compare peer-group strength and sizes within the same field, never race-day outcomes. "
            "Same-line is a JRDB lineage category, not evidence of the same sire or dam.",
            "selection": "Fit 2022 H1, choose one rule per family during 2022 H2. Evaluate 2023–24 and exact signed morning; 2025/26 annual diagnostics.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    findings = {
        s: _study(s, frames[s], historic, morning, rules, store) for s in base.SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": registration["registration_sha"],
                "production_changed": False,
                "same_day_odds_mutation_bitwise_invariant": True,
                "results": findings,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
