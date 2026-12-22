"""Replay evidence-gated within-field winner transfers on the fixed hurdle hierarchy."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_partial_transfer as previous

hierarchy, risk, ref = previous.prior, previous.risk, previous.ref
source, common, v1 = previous.source, previous.common, risk.v1
KEYS, HEADS = previous.KEYS, previous.HEADS
STUDY = ref.ROOT / "stable-obstacle-v4-partial-transfer-20261202-v1"
SUPPORT = "support_shrink"
RULES = {
    "uniform_40": ("uniform", 0.40, 0.40, 0.40),
    "uniform_70": ("uniform", 0.70, 0.70, 0.70),
    "dual_selective": ("confirmation", 0.95, 0.45, 0.20),
    "dual_gradual": ("confirmation", 1.0, 0.65, 0.35),
    "dual_veto": ("confirmation", 1.0, 1.0, 0.25),
    "dual_required": ("confirmation", 1.0, 0.30, 0.10),
}
EVIDENCE_THRESHOLD = 0.035
LAG = risk.LAG


class EvidenceBook:
    """Create orthogonal observations by using disjoint alternating starts."""

    def __init__(self, history, horse_ids):
        book = risk._ledger(history, horse_ids)
        self.by_horse = book.groupby("horse_id", sort=False).indices
        self.day = risk.study._stamps(book.race_date)
        self.jump = book.track_code.eq(3).to_numpy(bool)
        self.distance = book.distance.to_numpy(float)
        self.quality = book.quality.to_numpy(float) - 0.5

    def project(self, rows):
        cutoff = risk.study._stamps(rows.race_date) - LAG
        result = np.full((len(rows), 5), np.nan)
        for i, row in enumerate(rows.itertuples(index=False)):
            prior = self.by_horse.get(row.horse_id)
            if prior is None:
                continue
            eligible = prior[
                : np.searchsorted(self.day[prior], cutoff[i], side="right")
            ]
            jump = eligible[self.jump[eligible]]
            use_jump = bool(len(jump))
            starts = (jump if use_jump else eligible)[-12:][::-1]
            if len(starts) < 2:
                continue
            home = (
                np.abs(self.distance[starts] - row.distance) <= 350
                if use_jump
                else np.ones(len(starts))
            )
            weight = np.exp2((self.day[starts] - cutoff[i]) / 300.0) * (
                0.5 + 0.5 * home
            )
            for j in range(2):
                split = slice(j, None, 2)
                support = weight[split].sum()
                result[i, j] = (weight[split] @ self.quality[starts[split]]) / (
                    support + 2.0
                )
                result[i, j + 2] = support
            result[i, 4] = int(use_jump)
        return result


def _saved_evidence(panel, history, dataset, receipts):
    chunks = []
    for stamp, rows in panel.rows.groupby("race_date", sort=True):
        race_day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset["morning_form"][stamp]["cutoff"])
        parts = v1.inputs._recent_members(
            risk.ROOT, race_day - timedelta(days=LAG), cutoff
        )
        common.require(
            [v1.inputs.morning.reference(item) for item in parts] == receipts[stamp],
            "PAIR_CONFIRMATION_FORMAL_SOURCES",
        )
        archived = [
            v1.inputs._history_frame(v1.inputs.sed_history(item))[
                risk.study.HISTORY_COLUMNS
            ]
            for item in parts
        ]
        book = EvidenceBook(
            pd.concat([history, *archived], ignore_index=True),
            pd.Index(rows.horse_id.unique()),
        )
        chunks.append(book.project(rows))
    return np.concatenate(chunks)


def _pair_weights(evidence, receivers, donors, recipe):
    family, high, neutral, low = recipe
    if family == "uniform":
        return np.full((len(receivers), len(donors)), neutral)
    given, paid = evidence[receivers], evidence[donors]
    confirmed = (
        np.equal(given[:, None, 4], paid[None, :, 4])
        & (given[:, 2:4].min(axis=1)[:, None] >= 0.55)
        & (paid[:, 2:4].min(axis=1)[None, :] >= 0.55)
    )
    difference = given[:, None, :2] - paid[None, :, :2]
    up = confirmed & (difference > EVIDENCE_THRESHOLD).all(axis=2)
    down = confirmed & (difference < -EVIDENCE_THRESHOLD).all(axis=2)
    return np.where(up, high, np.where(down, low, neutral))


def _apply(panel, guard, anchor, evidence, recipe):
    output = anchor.copy()
    counts = {
        "eligible_fields": 0,
        "changed_fields": 0,
        "cap_fallback_fields": 0,
        "confirmed_pairs": 0,
        "opposing_pairs": 0,
        "total_pairs": 0,
    }
    for start, size in zip(panel.starts, panel.sizes, strict=True):
        stop = start + size
        use = slice(start, stop)
        if not guard[start]:
            continue
        base = panel.p[use, 0]
        upper = anchor[use, 1]
        if np.any(base > upper):
            counts["cap_fallback_fields"] += 1
            continue
        counts["eligible_fields"] += 1
        delta = anchor[use, 0] - base
        donors = np.flatnonzero(delta < 0)
        receivers = np.flatnonzero(delta > 0)
        if not len(donors) or not len(receivers):
            continue
        raw_transfer = np.outer(delta[receivers], -delta[donors]) / (
            -delta[donors].sum()
        )
        weight = _pair_weights(evidence[use], receivers, donors, recipe)
        transfer = raw_transfer * weight
        chosen = base.copy()
        chosen[receivers] += transfer.sum(axis=1)
        chosen[donors] -= transfer.sum(axis=0)
        output[use, 0] = chosen
        counts["changed_fields"] += int(np.max(np.abs(chosen - anchor[use, 0])) > 1e-12)
        counts["total_pairs"] += weight.size
        if recipe[0] == "confirmation":
            counts["confirmed_pairs"] += (
                int((weight == recipe[1]).sum()) if recipe[1] != recipe[2] else 0
            )
            counts["opposing_pairs"] += (
                int((weight == recipe[3]).sum()) if recipe[3] != recipe[2] else 0
            )
    panel.check(output)
    np.testing.assert_array_equal(output[:, 1:], anchor[:, 1:])
    np.testing.assert_array_equal(output[~guard], panel.p[~guard])
    return output, counts


def _assess(period, prev_state, evidence, rules):
    panel, guard, _ = period
    values = previous._predictions(period, prev_state)
    anchor = values[SUPPORT]
    results = {}
    for name, recipe in rules.items():
        prediction, counts = _apply(panel, guard, anchor, evidence, recipe)
        values[name] = prediction
        results[name] = {"counts": counts}
    for name, prediction in values.items():
        results.setdefault(name, {})
        results[name].update(
            v4=hierarchy._score(panel, prediction, panel.p, name),
            support_shrink=hierarchy._score(panel, prediction, anchor, name),
        )
    return values, results


def _older(rules, inputs, pins):
    _, _, published, base, _, evidence, coef, history, rows = inputs
    learning = hierarchy.reminders.older._older_training(
        rows, history, coef[3], base, evidence, pins
    )
    fitted = previous._fit(
        learning, (SUPPORT,), hierarchy._fit(learning, (previous.FROZEN,))
    )
    panels, clock = hierarchy.vintages._base_vintages(
        rows, history, coef, base, evidence, published, pins
    )
    book = risk._ledger(history, pd.Index(rows.horse_id.unique()))
    options = {
        str(y): (panel, guard, risk._form(book, panel.rows))
        for y, (panel, guard) in panels.items()
    }
    for name, years in (
        ("older_pooled", hierarchy.vintages.EARLY),
        ("middle_pooled", hierarchy.vintages.MIDDLE),
    ):
        options[name] = hierarchy._combine([options[str(y)] for y in years])
    look = EvidenceBook(history, pd.Index(rows.horse_id.unique()))
    return {
        k: _assess(period, fitted, look.project(period[0].rows), rules)[1]
        for k, period in options.items()
    }, clock


def _synthetic(history, rows):
    selected = next(
        row
        for _, row in rows.groupby("horse_id", sort=False)
        if row.horse_id.iloc[0] in set(history.horse_id)
    )
    horse = selected.horse_id.iloc[0]
    item = selected.iloc[[0]]
    start = date.fromisoformat(item.race_date.iloc[0])
    raw = history.loc[history.horse_id.eq(horse)].iloc[[0]].copy()
    # Keep a complete field in the ledger and patch only its date; both horses at this
    # artificial date could have existed in a finished archived field.
    stock = history.loc[history.race_id.eq(raw.race_id.iloc[0])].copy()
    earlier = stock.assign(
        race_date=(start - timedelta(days=LAG + 2)).isoformat(),
        race_id="pair_fixture_early",
    )
    exact = stock.assign(
        race_date=(start - timedelta(days=LAG)).isoformat(),
        race_id="pair_fixture_exact",
    )
    future = stock.assign(
        race_date=(start - timedelta(days=LAG - 1)).isoformat(),
        race_id="pair_fixture_late",
    )
    books = [
        pd.concat([earlier, second], ignore_index=True)
        for second in (earlier.iloc[0:0], exact, future)
    ]
    versions = [EvidenceBook(p, pd.Index([horse])).project(item) for p in books]
    np.testing.assert_array_equal(versions[0], versions[2])
    common.require(
        np.isfinite(versions[1]).all() and not np.array_equal(versions[0], versions[1]),
        "PAIR_CONFIRMATION_HISTORY_LAG",
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(x)): common.file_sha(Path(x))
        for x in (__file__, previous.__file__, hierarchy.__file__, risk.__file__)
    }
    anchor, _, periods, receipts, previous_hierarchy = previous._active(pins)
    report0 = source._read(STUDY / "report.json", "report_sha", pins)
    choice = source._read(STUDY / "selection.json", "selection_sha", pins)
    common.require(
        report0["v4_release_sha"] == anchor["release_sha"]
        and choice["selection_sha"] == report0["selection_sha"]
        and report0["same_day_odds_used"] is False
        and SUPPORT in choice["chosen"],
        "PAIR_CONFIRMATION_REFERENCE",
    )
    state = (
        {SUPPORT: np.array(choice["coefficients"][SUPPORT])},
        choice["support"],
        previous_hierarchy,
    )
    inputs = hierarchy.reminders._signed_prior(pins)
    _, _, _, _, dataset, _, _, history, rows = inputs
    look = EvidenceBook(history, pd.Index(rows.horse_id.unique()))
    _synthetic(history, periods["morning"][0].rows)
    morning = periods["morning"]
    training = periods["2023"]
    saved = source._parquet(
        STUDY / "morning-predictions.parquet", report0["morning_predictions_sha"], pins
    )
    pd.testing.assert_frame_equal(morning[0].rows[KEYS], saved[KEYS], check_exact=True)
    np.testing.assert_array_equal(
        morning[0].p, saved[[f"v4_{h}" for h in HEADS]].to_numpy()
    )
    np.testing.assert_allclose(
        previous._predictions(morning, state)[SUPPORT],
        saved[[f"{SUPPORT}_{h}" for h in HEADS]].to_numpy(),
        atol=1e-12,
        rtol=0,
    )
    protocol = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "support_shrink_report_sha": report0["report_sha"],
            "rules": RULES,
            "evidence_threshold": EVIDENCE_THRESHOLD,
            "selection_year": 2023,
            "selection": "From each family, freeze the worst relative four-loss score versus v4.",
            "input_lag_days": LAG,
            "source_sha": dict(pins),
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    evidence = look.project(training[0].rows)
    _, dev = _assess(training, state, evidence, RULES)
    fixed = {
        k: RULES[k]
        for family in ("uniform", "confirmation")
        for k in [
            min(
                (name for name, rule in RULES.items() if rule[0] == family),
                key=lambda name: previous._ranking(training[0], dev, name),
            )
        ]
    }
    selection = common.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "fixed": fixed,
            "development": dev,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    evidence_saved = _saved_evidence(morning[0], history, dataset, receipts)
    reports = {}
    for name in (*map(str, risk.CHECK), "recent_pooled", "morning"):
        panel, guard, form = period = periods[name]
        signals = evidence_saved if name == "morning" else look.project(panel.rows)
        forecasts, reports[name] = _assess(period, state, signals, fixed)
        if name == "morning":
            shock = ref._panel(
                panel.rows.assign(win_odds=99.9, place_low=1.0, place_high=777.0),
                panel.p,
            )
            checked = previous._predictions((shock, guard, form), state)
            for rule, recipe in fixed.items():
                prediction, _ = _apply(shock, guard, checked[SUPPORT], signals, recipe)
                np.testing.assert_array_equal(prediction, forecasts[rule])
            labels = ["win", "top2", "top3", "place", "place_training_eligible"]
            frame = panel.rows[KEYS + labels].assign(
                **{
                    f"{tag}_{head}": block[:, j]
                    for tag, block in (("v4", panel.p), *forecasts.items())
                    for j, head in enumerate(HEADS)
                }
            )
    vectors = store.write_parquet("morning-predictions.parquet", frame)
    older, clock = _older(fixed, inputs, pins)
    oldest = store.write_json(
        "older-diagnostic.json",
        common.seal(
            {
                "selection_sha": selection["selection_sha"],
                "v4_release_sha": anchor["release_sha"],
                "cutoff_ledger": clock,
                "results": older,
                "same_day_odds_used": False,
            },
            "report_sha",
        ),
    )
    final = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "reference_report_sha": report0["report_sha"],
            "registration_sha": protocol["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "frozen_support_morning_exact": True,
            "late_history_mutation_invariant": True,
            "quote_mutation_invariant": True,
            "same_day_odds_used": False,
            "screened": len(RULES),
            "selected": fixed,
            "results": reports,
            "morning_predictions_sha": common.file_sha(vectors),
            "older_diagnostic_sha": common.file_sha(oldest),
            "source_sha": pins,
            "limitations": [
                "The saved six races and vintage analogues were previously examined.",
                "Nonoverlapping horse results need not be statistically independent.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", final), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args().output)
