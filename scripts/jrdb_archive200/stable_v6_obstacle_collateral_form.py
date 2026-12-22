"""Replay subsequent-rival form against the signed odds-free obstacle v6 release."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v6_obstacle_outcome_dispersion as prior

v6, scoring, common, ref = prior.v6, prior.scoring, prior.common, prior.ref
KEYS, HEADS, METRICS = prior.KEYS, prior.HEADS, prior.METRICS
FAMILIES = (
    "previous_opponent_strength_control",
    "subsequent_hurdle_merit",
    "subsequent_progress",
    "close_finish_confirmation",
    "future_winners_reliability",
    "same_route_class_conditions",
    "flat_crossover_confirmation",
    "coverage_and_shared_context",
    "freshness_of_subsequent_evidence",
    "combined_confirmation",
)
HALF_LIVES = (120, 365)
OBJECTIVES = ("balanced", "paid_place")
PENALTIES = (0.025, 0.12)
SHARES = (0.20, 0.50, 0.80)
WINDOW = 720
MAX_OWN = 8
MAX_RIVAL = 5
LAG = prior.risk.LAG
MORNING = "morning"
TEACHER = prior.FROZEN
FIT_LAST = prior.FIT_LAST


class CollateralBook:
    """Attach separately observed subsequent form to one encounter per external rival."""

    def __init__(self, source):
        rows = source.sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        common.require(not rows.duplicated(KEYS).any(), "COLLATERAL_SOURCE_KEYS")
        self.day = self.day_index(rows.race_date)
        self.horse = rows.horse_id.to_numpy(str)
        self.track = rows.track_code.to_numpy(int)
        self.course = rows.venue_code.to_numpy(int)
        self.distance = rows.distance.to_numpy(float)
        self.rank = rows.finish_order.to_numpy(float, na_value=np.nan)
        self.completed = rows.result_status.eq("finished").to_numpy() & np.isfinite(
            self.rank
        )
        size = rows.field_size.to_numpy(float)
        frac = np.clip(1 - (self.rank - 1) / np.maximum(size - 1, 1), 0, 1)
        self.quality = np.where(self.completed, frac - 0.5, 0.0)
        self.records = rows.groupby("horse_id", sort=False).indices
        sizes = v6.v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
        self.bounds = np.r_[0, sizes.cumsum()]
        self.race_index = np.repeat(np.arange(len(sizes)), sizes)

    @staticmethod
    def day_index(values):
        return np.asarray(values, dtype="datetime64[D]").astype(int)

    def _race(self, index):
        group = self.race_index[index]
        return slice(self.bounds[group], self.bounds[group + 1])

    def _rival_terms(
        self, rival, focal, encounter, cutoff, current_day, course, distance
    ):
        track_dates = self.day[rival]
        upper = np.searchsorted(track_dates, cutoff, side="right")
        lower = np.searchsorted(track_dates, self.day[encounter], side="right")
        post = rival[lower:upper]
        if not len(post):
            return None
        # A repeated meeting with the focal horse cannot serve as independent confirmation.
        clean = np.fromiter(
            (focal not in self.horse[self._race(i)] for i in post), bool
        )
        post = post[clean]
        if not len(post):
            return None
        jump = post[self.track[post] == 3][-MAX_RIVAL:]
        flat = post[self.track[post] != 3][-MAX_RIVAL:]
        if not len(jump) and not len(flat):
            return None
        earlier = np.searchsorted(track_dates, self.day[encounter] - LAG, side="right")
        prefix = rival[:earlier]
        prefix = prefix[
            (self.track[prefix] == 3)
            & self.completed[prefix]
            & (self.day[prefix] >= self.day[encounter] - WINDOW)
        ][-MAX_RIVAL:]
        original = self.quality[prefix].sum() / (len(prefix) + 2)
        result = []
        for horizon in HALF_LIVES:

            def weight(indices):
                return np.exp2((self.day[indices] - current_day) / horizon)

            known_weight = weight(jump)
            finished = self.completed[jump]
            weights = known_weight * finished
            quality = np.dot(weights, self.quality[jump]) / (weights.sum() + 0.75)
            route = np.exp(-np.abs(distance - self.distance[jump]) / 425)
            route *= 0.4 + 0.6 * (course == self.course[jump])
            context = np.dot(weights * route, self.quality[jump]) / (
                (weights * route).sum() + 0.75
            )
            flat_w = weight(flat) * self.completed[flat]
            flat_quality = np.dot(flat_w, self.quality[flat]) / (flat_w.sum() + 1.0)
            jump_usage = weights.sum() / (0.75 + weights.sum())
            fresh = self.day[jump].max() if len(jump) else 0
            result.append(
                [
                    original,
                    quality,
                    quality - original * jump_usage,
                    context,
                    flat_quality,
                    jump_usage,
                    np.dot(known_weight, ~finished) / (known_weight.sum() + 1.0),
                    np.dot(weights, self.quality[jump] >= 0.35) / (weights.sum() + 1.0),
                    (np.exp2((fresh - current_day) / 90) if fresh else 0.0),
                ]
            )
        return np.array(result)

    def project(self, panel):
        rows = panel.rows
        output = np.zeros((len(rows), len(HALF_LIVES), 17))
        days = self.day_index(rows.race_date)
        horses = rows.horse_id.to_numpy(str)
        venues = rows.venue.to_numpy(int)
        distances = rows.distance.to_numpy(float)
        for start, size in zip(panel.starts, panel.sizes, strict=True):
            excluded = set(horses[start : start + size])
            day = days[start]
            upper_date = day - LAG
            for idx in range(start, start + size):
                focal = horses[idx]
                owned = self.records.get(focal)
                if owned is None:
                    continue
                owned = owned[
                    (self.day[owned] >= day - WINDOW)
                    & (self.day[owned] <= upper_date)
                    & (self.track[owned] == 3)
                    & self.completed[owned]
                ][-MAX_OWN:]
                observed, contributions, encounters = set(), [], set()
                for run in reversed(owned):
                    race = self._race(run)
                    for i in range(race.start, race.stop):
                        rival = self.horse[i]
                        if (
                            rival in excluded
                            or rival in observed
                            or not self.completed[i]
                        ):
                            continue
                        terms = self._rival_terms(
                            self.records[rival],
                            focal,
                            run,
                            upper_date,
                            day,
                            venues[idx],
                            distances[idx],
                        )
                        if terms is None:
                            continue
                        observed.add(rival)
                        encounters.add(run)
                        # Higher values mean the focal runner beat this specific external rival.
                        delta = np.clip((self.rank[i] - self.rank[run]) / 5, -1, 1)
                        route = np.exp(-abs(distances[idx] - self.distance[run]) / 450)
                        age = day - self.day[run]
                        weight = np.exp2(-age / np.array(HALF_LIVES)) * (
                            0.5 + 0.5 * route
                        )
                        close = float(abs(self.rank[i] - self.rank[run]) <= 3)
                        (
                            before,
                            merit,
                            progress,
                            context,
                            flat,
                            support,
                            risk,
                            wins,
                            fresh,
                        ) = terms.T
                        contributions.append(
                            (
                                weight,
                                np.column_stack(
                                    [
                                        before * support,
                                        before * delta * support,
                                        merit,
                                        progress,
                                        merit * delta,
                                        merit * close,
                                        progress * close,
                                        context,
                                        flat * delta,
                                        flat,
                                        wins * delta,
                                        risk,
                                        support,
                                        merit * fresh,
                                        progress * fresh,
                                        np.sign(merit) * np.sign(before) * support,
                                    ]
                                ),
                            )
                        )
                if contributions:
                    weights, marks = (
                        np.stack(x) for x in zip(*contributions, strict=True)
                    )
                    output[idx, :, :16] = np.sum(weights[..., None] * marks, axis=0) / (
                        weights.sum(axis=0, keepdims=True).T + 2.0
                    )
                    output[idx, :, 16] = np.log1p(len(encounters)) / 2
        common.require(np.isfinite(output).all(), "COLLATERAL_NONFINITE_FEATURE")
        return output


def _design(panel, values):
    def calculate(x):
        n = panel.sizes[panel.races]
        strength = np.log(np.maximum(n * panel.p[:, 0], 1e-9)).clip(-3, 3)
        exposure = prior._average(panel, x[:, [12, 16]])
        opened = panel.rows.open_race.fillna(0).to_numpy(float)
        families = (
            x[:, [0, 1]],
            x[:, [2, 4, 11]],
            np.column_stack([x[:, [3, 6, 15]], x[:, 3] * strength]),
            x[:, [4, 5, 6]],
            np.column_stack([x[:, [7, 10, 11]], x[:, 10] * strength]),
            np.column_stack([x[:, [2, 7]], x[:, 7] * opened, x[:, 6] * (1 - opened)]),
            x[:, [8, 9]],
            np.column_stack(
                [x[:, [12, 16]], x[:, 4] * exposure[:, 0], x[:, 3] * exposure[:, 1]]
            ),
            np.column_stack([x[:, [13, 14]], x[:, 13] * strength]),
        )
        features = (*families, np.column_stack(families))
        return {
            name: 5 * (x - prior._average(panel, x))
            for name, x in zip(FAMILIES, features, strict=True)
        }

    return dict(zip(HALF_LIVES, map(calculate, values.transpose(1, 0, 2)), strict=True))


def _project_morning(panel, raw, formal, dataset):
    output = np.empty((len(panel.rows), len(HALF_LIVES), 17))
    for stamp, block in panel.rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset["morning_form"][stamp]["cutoff"])
        members = v6.src._recent_members(v6.ROOT, day - timedelta(days=LAG), cutoff)
        common.require(
            [v6.src.morning.reference(m) for m in members] == formal[stamp],
            "COLLATERAL_SAVED_FORMAL_RECEIPTS",
        )
        extra = [v6.src._history_frame(v6.src.sed_history(m)) for m in members]
        usable_date = (day - timedelta(days=LAG)).isoformat()
        first = (day - timedelta(days=3 * WINDOW)).isoformat()
        available = pd.concat(
            [raw.loc[raw.race_date.between(first, usable_date)], *extra],
            ignore_index=True,
        )
        common.require(
            available.race_date.max() <= usable_date,
            "COLLATERAL_SAVED_HISTORY_AFTER_CUTOFF",
        )
        block_panel = ref._panel(block.reset_index(drop=True), panel.p[block.index])
        output[block.index] = CollateralBook(available).project(block_panel)
    return output


def _fit(item):
    panel, features, guard = item
    sample = ref._panel(panel.rows.loc[guard].reset_index(drop=True), panel.p[guard])
    design = _design(panel, features)
    return {
        (f, d, o, p): scoring._fit(sample, design[d][f][guard], o, p)
        for f, d, o, p in product(FAMILIES, HALF_LIVES, OBJECTIVES, PENALTIES)
    }


def _predict(item, rules, fits):
    panel, features, guard = item
    design = _design(panel, features)
    cache = {}
    for key, rule in rules.items():
        spec = tuple(rule[k] for k in ("family", "half_life", "objective", "penalty"))
        if spec not in cache:
            f, d = spec[:2]
            cache[spec] = panel._balanced(design[d][f] @ fits[spec]) - panel.p
        result = np.where(
            guard[:, None], panel.p + rule["share"] * cache[spec], panel.p
        )
        panel.check(result)
        yield key, result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p)): common.file_sha(Path(p))
        for p in (__file__, prior.__file__, v6.__file__, scoring.__file__)
    }
    release, baselines, _, formal = prior._load(pins)
    dataset = v6.v1._read(ref.DATA / "manifest.json", "manifest_sha")
    history_path = v6.v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(history_path)] = common.file_sha(history_path)
    raw = pd.read_parquet(history_path, columns=v6.src.HISTORY)
    rules = {}
    for f, h, o, p, s in product(FAMILIES, HALF_LIVES, OBJECTIVES, PENALTIES, SHARES):
        recipe = dict(family=f, half_life=h, objective=o, penalty=p, share=s)
        rules[common.digest(recipe)[:16]] = recipe
    registration = common.seal(
        {
            "v6_release_sha": release["release_sha"],
            "rules": rules,
            "source_sha": pins,
            "fit_last": FIT_LAST,
            "selection": "2023 H2 only",
            "teacher": prior.TEACHER,
            "same_day_odds_prediction_input": False,
            "lag_days": LAG,
            "morning_formal_sed": formal,
            "history_policy": "Use the subsequent starts of external opponents after the shared hurdle race, only through D−7. Remove current starters and exclude subsequent encounters with the focal horse. Use a single encounter per external rival.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    source = raw.loc[raw.race_date.ge("2019-01-01")]
    book = CollateralBook(source)
    items, coverage = {}, {}
    max_lag_difference = 0.0
    for name, (panel, _, guard) in baselines.items():
        projected = (
            _project_morning(panel, raw, formal, dataset)
            if name == MORNING
            else book.project(panel)
        )
        if name in prior.TEACHER:
            stamp = panel.rows.race_date.iloc[len(panel.rows) // 2]
            cutoff = (date.fromisoformat(stamp) - timedelta(days=LAG)).isoformat()
            mask = panel.rows.race_date.eq(stamp).to_numpy()
            cut_panel = ref._panel(
                panel.rows.loc[mask].reset_index(drop=True), panel.p[mask]
            )
            other = CollateralBook(source.loc[source.race_date.le(cutoff)]).project(
                cut_panel
            )
            np.testing.assert_array_equal(projected[mask], other)
            max_lag_difference = max(
                max_lag_difference, float(np.max(abs(projected[mask] - other)))
            )
        items[name] = panel, projected, guard
        coverage[name] = dict(
            races=len(panel.sizes),
            runners=len(panel.rows),
            collateral_runners=int((projected[:, 0, 16] > 0).sum()),
            verified_hurdle_followups=int((projected[:, 0, 12] > 0).sum()),
        )
        print(name, coverage[name], flush=True)
    dev = items.pop("2023")
    train = prior._subset(dev, dev[0].days <= FIT_LAST)
    tune = prior._subset(dev, dev[0].days > FIT_LAST)
    common.require(
        train[0].days.max() < tune[0].days.min() < items["2024"][0].days.min(),
        "COLLATERAL_TRAIN_SELECTION_TEST_ORDER",
    )
    fits = _fit(train)

    def score(panel, pred, detail=False):
        return scoring._score(
            panel, pred, np.ones(len(panel.sizes), bool), detail=detail
        )

    tune_scores = {k: score(tune[0], pred) for k, pred in _predict(tune, rules, fits)}
    frozen = {
        name: min(
            (key for key, rule in rules.items() if rule["family"] == name),
            key=lambda k: (tune_scores[k]["worst_relative"], k),
        )
        for name in FAMILIES
    }
    select = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "frozen_before_teacher_and_morning": frozen,
            "fit_races": len(train[0].sizes),
            "selection_races": len(tune[0].sizes),
            "coefficients": {
                ":".join(map(str, key)): fit.tolist() for key, fit in fits.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", select)
    items[TEACHER] = prior._combine([items[year] for year in prior.TEACHER])
    predictions = {
        name: dict(_predict(item, rules, fits)) for name, item in items.items()
    }
    scores = {"selection": tune_scores}
    for name, values in predictions.items():
        scores[name] = {k: score(items[name][0], p) for k, p in values.items()}
    panel, features, guard = items[MORNING]
    mutant = ref._panel(
        panel.rows.assign(
            win_odds=9999.0,
            place_odds=1.01,
            odds10_win=50.0,
            place_low=21.2,
            place_high=350.9,
            jra_win_odds=200.0,
        ),
        panel.p,
    )
    for key, estimate in _predict((mutant, features, guard), rules, fits):
        np.testing.assert_array_equal(estimate, predictions[MORNING][key])

    teacher = {key for key, result in scores[TEACHER].items() if prior._better(result)}
    morning = {key for key, result in scores[MORNING].items() if prior._better(result)}
    both = teacher & morning
    chosen = both | set(frozen.values())
    detailed = {
        key: {
            name: score(item[0], predictions[name][key], detail=True)
            for name, item in items.items()
        }
        for key in sorted(chosen)
    }
    sources = [
        prior.prior.archive._vectors(
            item[0],
            {key: predictions[name][key] for key in sorted(chosen)},
            "v6",
            name,
        ).rename(columns={f"v4_{head}": f"v6_{head}" for head in HEADS})
        for name, item in items.items()
        if name != TEACHER
    ]
    path = store.write_parquet(
        "predictions.parquet", pd.concat(sources, ignore_index=True)
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "v6_release_sha": release["release_sha"],
                "registration_sha": registration["registration_sha"],
                "selection_sha": select["selection_sha"],
                "predictions_sha": common.file_sha(path),
                "evaluated_count": len(rules),
                "frozen_candidates": frozen,
                "cohorts": coverage,
                "teacher_all_three": len(teacher),
                "morning_all_three": len(morning),
                "both_after_scoring": sorted(both),
                "both_frozen": sorted(both & set(frozen.values())),
                "scores": scores,
                "detailed": detailed,
                "saved_morning_exact_v6": True,
                "same_day_odds_prediction_input": False,
                "odds_mutation_bitwise": True,
                "physical_archive_truncation_max_abs": max_lag_difference,
                "limitation": "2024/25 use chronological reconstructed v6 analogues. Morning uses actual installed v6 probabilities on six previously used races. Archived estimate families were fixed using 2023 only.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
