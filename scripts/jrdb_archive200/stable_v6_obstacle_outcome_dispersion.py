"""Test horse-level uncertainty using strictly lagged JRDB hurdle and flat results."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_shift_release as v6
from . import stable_v5_obstacle_graph as prior
from . import stable_v12_v4_joint_scores as scoring

risk, ref, common = prior.risk, prior.ref, prior.common
KEYS, HEADS, METRICS = prior.KEYS, prior.HEADS, prior.METRICS
REPORTS = ref.ROOT / v6.STUDY
FIT_LAST = "2023-06-30"
TEACHER = ("2024", "2025")
HORIZONS = (120, 360)
OBJECTIVES = ("balanced", "paid_place")
RIDGES = (0.06, 0.24)
SHARES = (0.2, 0.5, 0.8)
FAMILIES = (
    "clean_outcome_dispersion",
    "upside_and_downside",
    "hot_cold_runs",
    "course_variance",
    "return_after_underperformance",
    "flat_jump_variance_gap",
    "field_variance_contrast",
    "joint_distribution",
)
FROZEN = "teacher_2024_2025"
LIMIT = 10


class History:
    """Score earlier runs against a strictly earlier personal form estimate."""

    def __init__(self, source):
        rows = source.sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        common.require(
            not rows.duplicated(KEYS).any(), "HURDLE_DISPERSION_HISTORY_KEYS"
        )
        self.rows = rows
        self.day = rows.race_date.to_numpy(dtype="datetime64[D]").astype(int)
        self.horse = rows.horse_id.to_numpy(str)
        self.track = rows.track_code.to_numpy(int)
        self.distance = rows.distance.to_numpy(float)
        self.venue = rows.venue_code.to_numpy(int)
        pos = rows.finish_order.to_numpy(float, na_value=np.nan)
        self.finished = rows.result_status.eq("finished").to_numpy() & np.isfinite(pos)
        size = rows.field_size.to_numpy(float)
        self.rank = np.nan_to_num(
            np.clip(1 - (pos - 1) / np.maximum(size - 1, 1), 0, 1)
        )
        self.by_horse = rows.groupby("horse_id", sort=False).indices
        residual = np.zeros(len(rows))
        support = np.zeros(len(rows))
        for group in self.by_horse.values():
            for track in (False, True):
                idx = group[(self.track[group] == 3) == track]
                valid = self.finished[idx].astype(float)
                observed = self.rank[idx] * valid
                left = np.searchsorted(self.day[idx], self.day[idx] - 540, side="left")
                right = np.searchsorted(
                    self.day[idx], self.day[idx] - risk.LAG, side="right"
                )
                denom = np.r_[0.0, valid.cumsum()]
                mean = np.r_[0.0, observed.cumsum()]
                mass = denom[right] - denom[left]
                forecast = (mean[right] - mean[left] + 1.5) / (mass + 3.0)
                residual[idx] = self.rank[idx] - forecast
                support[idx] = mass
        self.residual = residual
        self.support = support

    def bridge_gate(self, panel):
        """Recreate the released common-opponent gate in its historical approximation."""
        tail = self.rows.track_code.eq(3)
        jump = self.rows.loc[tail, [*KEYS, "track_code", "venue_code", "distance"]]
        out = {}
        for stamp, fields in panel.rows.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            lo = (day - timedelta(days=v6.GATE_DAYS)).isoformat()
            hi = (day - timedelta(days=risk.LAG)).isoformat()
            # Keep the full own-run prefix for the gate's tail limit. Older runs are filtered by age.
            prior_rows = jump.loc[jump.race_date.between(lo, hi)]
            card = fields.assign(venue_code=fields.venue)
            out.update(v6._bridged(card, prior_rows, day))
        return out

    def project(self, target):
        output = np.zeros((len(target), len(HORIZONS), 24))
        dates = target.race_date.to_numpy(dtype="datetime64[D]").astype(int)
        for i, (key, day, distance, venue) in enumerate(
            zip(target.horse_id, dates, target.distance, target.venue, strict=True)
        ):
            appearances = self.by_horse.get(key)
            if appearances is None:
                continue
            boundary = np.searchsorted(
                self.day[appearances], day - risk.LAG, side="right"
            )
            eligible = appearances[max(0, boundary - 32) : boundary]
            jumps = eligible[self.track[eligible] == 3][-14:]
            flat = eligible[self.track[eligible] != 3][-14:]
            for j, half_life in enumerate(HORIZONS):
                output[i, j] = self._summaries(
                    jumps, flat, day, distance, venue, half_life
                )
        return output

    def _summaries(self, jump, flat, day, distance, venue, half_life):
        def summarize(idx):
            age = day - self.day[idx]
            recency = np.exp2(-age / half_life) * (age <= 720)
            clean = (
                recency
                * self.finished[idx]
                * self.support[idx]
                / (self.support[idx] + 1)
            )
            residual = self.residual[idx]
            mass = clean.sum()
            average = np.dot(clean, residual) / (mass + 2.0)
            sigma = np.sqrt(np.dot(clean, np.square(residual - average)) / (mass + 2))
            up = np.dot(clean, np.maximum(0, residual) ** 2) / (mass + 2.0)
            down = np.dot(clean, np.minimum(0, residual) ** 2) / (mass + 2.0)
            return sigma, up, down, average, recency, clean, residual, mass

        sigma, up, down, center, recency, clean, residual, mass = summarize(jump)
        flat_sigma, flat_up, flat_down, flat_mean, _, _, _, flat_mass = summarize(flat)
        route = np.exp(-abs(self.distance[jump] - distance) / 450)
        match = (0.35 + 0.65 * (self.venue[jump] == venue)) * route
        context = clean * match
        local = context.sum()
        context_sigma = np.sqrt(np.dot(context, (residual - center) ** 2) / (local + 2))
        context_up = np.dot(context, np.maximum(0, residual) ** 2) / (local + 2)
        context_down = np.dot(context, np.minimum(0, residual) ** 2) / (local + 2)
        dnf = np.dot(recency, ~self.finished[jump]) / (recency.sum() + 2)
        if not len(jump):
            current = last_bad = after_bad = after_good = switching = 0.0
        else:
            current = residual[-1] * clean[-1]
            last_bad = np.dot(recency[-2:], ~self.finished[jump[-2:]]) / 2
            pair = np.sqrt(clean[1:] * clean[:-1])
            sign = residual[:-1] < -0.2
            anti = residual[:-1] > 0.2
            after_bad = np.dot(pair * sign, residual[1:]) / (np.dot(pair, sign) + 2.0)
            after_good = np.dot(pair * anti, residual[1:]) / (np.dot(pair, anti) + 2.0)
            switching = np.dot(pair, residual[1:] * residual[:-1]) / (pair.sum() + 2.0)
        return [
            sigma,
            up,
            down,
            center,
            np.log1p(mass),
            context_sigma,
            context_up,
            context_down,
            np.log1p(local),
            dnf,
            current,
            last_bad,
            after_bad,
            after_good,
            switching,
            flat_sigma,
            flat_up,
            flat_down,
            flat_mean,
            np.log1p(flat_mass),
            flat_sigma - sigma,
            np.sqrt(up * down),
            np.prod([up, down, np.sign(center)]),
            context_sigma - sigma * (local / (mass + 1e-10)),
        ]


def _load(pins):
    read = risk.reference._read
    manifest_path = v6.release_path(v6.ROOT)
    active_path = v6.serving.obstacle_shift_activation_path(v6.ROOT)
    active = read(active_path, "active_sha", pins)
    release = read(manifest_path, "release_sha", pins)
    common.require(
        active
        == v6.serving.obstacle_release_for(
            v6.ROOT, date.fromisoformat(active["effective_date"]), now=datetime.now(UTC)
        )
        and active["release_sha"] == release["release_sha"],
        "HURDLE_DISPERSION_ACTIVE_V6",
    )
    parent, (_, _, (beta, meta)), coefficients = v6.verify_release(v6.ROOT, release)
    parents = read(REPORTS / "report.json", "report_sha", pins)
    study_pred = risk.reference._parquet(
        REPORTS / "predictions.parquet", parents["predictions_sha"], pins
    )
    saved = risk.reference._parquet(
        manifest_path.with_name("morning-predictions.parquet"),
        release["files"]["morning-predictions.parquet"],
        pins,
    )
    common.require(
        parents["report_sha"] == v6.RESEARCH_SHA
        and parents["v5_release_sha"] == parent["release_sha"],
        "HURDLE_DISPERSION_SIGNED_V6",
    )
    serving = v6.serving
    skipped = {
        serving.obstacle_shift_activation_path(v6.ROOT),
        serving.obstacle_support_activation_path(v6.ROOT),
    }
    read_activation = serving._surface_activation

    def legacy_activation(path, model, *, now):
        return None if path in skipped else read_activation(path, model, now=now)

    with patch.object(serving, "_surface_activation", legacy_activation):
        _, evidence, periods, formal = risk._periods(pins)
    common.require(
        read(active_path, "active_sha", pins) == active,
        "HURDLE_DISPERSION_ACTIVE_CHANGED",
    )
    dataset = v6.v1._read(ref.DATA / "manifest.json", "manifest_sha")
    history_path = v6.v1._manifest_file(ref.DATA, dataset, "history.parquet")
    raw = pd.read_parquet(history_path, columns=v6.src.HISTORY)
    ledger = History(raw)
    panels, coverage = {}, {}
    for name in ("2023", *TEACHER, "2026", "morning"):
        old, guard, form = periods[name]
        if name == "2023":
            incumbent, replay_fallback = v6.v5._apply(
                old.rows, old.p, (beta, meta), projected=(old.rows, form)
            )
            common.require(
                set(replay_fallback) <= set(old.rows.loc[~guard, "race_id"]),
                "HURDLE_DISPERSION_V5_REPLAY",
            )
            incumbent = np.where(guard[:, None], incumbent, old.p)
            candidate, fallback, _ = v6._apply(
                old.rows,
                incumbent,
                old.p,
                coefficients,
                bridged=ledger.bridge_gate(old),
                parent_fallback={key: "v4" for key in old.rows.loc[~guard, "race_id"]},
            )
            common.require(
                set(fallback) <= set(old.rows.loc[~guard, "race_id"]),
                "HURDLE_DISPERSION_V6_REPLAY",
            )
        else:
            expected = study_pred.loc[study_pred.period.eq(name)].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                old.rows[KEYS], expected[KEYS], check_exact=True
            )
            cols = [f"{v6.RULE}_{head}" for head in HEADS]
            candidate = expected[cols].to_numpy(float)
            if name == "morning":
                pd.testing.assert_frame_equal(
                    old.rows[KEYS], saved[KEYS], check_exact=True
                )
                values = saved[[f"candidate_{head}" for head in HEADS]].to_numpy(float)
                np.testing.assert_allclose(values, candidate, rtol=0, atol=1e-12)
                candidate = values
        panel = ref._panel(old.rows, candidate)
        if name == "morning":
            fragments = []
            for stamp, block in panel.rows.groupby("race_date", sort=True):
                day = date.fromisoformat(stamp)
                cutoff = datetime.fromisoformat(
                    evidence["saved_morning_cutoffs"][stamp]["cutoff"]
                )
                members = v6.src._recent_members(
                    v6.ROOT, day - timedelta(days=risk.LAG), cutoff
                )
                common.require(
                    [v6.src.morning.reference(m) for m in members] == formal[stamp],
                    "HURDLE_DISPERSION_FORMAL_RECEIPT",
                )
                horses = block.horse_id.unique()
                extra = [v6.src._history_frame(v6.src.sed_history(m)) for m in members]
                subset = pd.concat(
                    [
                        raw.loc[raw.horse_id.isin(horses)],
                        *(x.loc[x.horse_id.isin(horses)] for x in extra),
                    ],
                    ignore_index=True,
                )
                fragments.append(History(subset).project(block))
            signals = np.concatenate(fragments)
        else:
            signals = ledger.project(panel.rows)
        coverage[name] = dict(
            runners=int(len(candidate)),
            races=int(len(panel.sizes)),
            with_completed_jump_pair=int((signals[:, 0, 4] > 0).sum()),
            with_completed_flat_pair=int((signals[:, 0, 19] > 0).sum()),
        )
        panels[name] = panel, signals, guard
        print(name, coverage[name], flush=True)
    return release, panels, coverage, formal


def _subset(item, keep):
    panel, signals, guard = item
    use = keep[panel.races]
    return (
        ref._panel(panel.rows.loc[use].reset_index(drop=True), panel.p[use]),
        signals[use],
        guard[use],
    )


def _combine(items):
    return (
        ref._panel(
            pd.concat([value[0].rows for value in items], ignore_index=True),
            np.concatenate([value[0].p for value in items]),
        ),
        np.concatenate([value[1] for value in items]),
        np.concatenate([value[2] for value in items]),
    )


def _average(panel, x):
    return (np.add.reduceat(x, panel.starts, axis=0) / panel.sizes[:, None])[
        panel.races
    ]


def _design(panel, values):
    width = panel.sizes[panel.races]
    strength = np.log(np.maximum(width * panel.p[:, 0], 1e-8)).clip(-3, 3)

    def prepare(x):
        local = _average(panel, x[:, [0, 4, 9, 15]])
        support = (x[:, 4] > 0).astype(float)
        tail = x[:, 1] - x[:, 2]
        known = {
            FAMILIES[0]: np.column_stack([x[:, 0], x[:, 4], x[:, 0] * strength]),
            FAMILIES[1]: np.column_stack([x[:, 1:4], tail * strength, x[:, 21]]),
            FAMILIES[2]: np.column_stack(
                [x[:, 10], x[:, 14], x[:, 22], x[:, 10] * strength]
            ),
            FAMILIES[3]: np.column_stack([x[:, 5:9], x[:, 23], x[:, 23] * strength]),
            FAMILIES[4]: np.column_stack(
                [x[:, 9:15], x[:, 12] * np.maximum(-x[:, 10], x[:, 11])]
            ),
            FAMILIES[5]: np.column_stack(
                [x[:, 15:21], x[:, 20] * support, x[:, 15] * (1 - support)]
            ),
            FAMILIES[6]: np.column_stack(
                [
                    x[:, 0] * local[:, 0],
                    x[:, 9] * local[:, 2],
                    tail * local[:, 1],
                    x[:, 15] * local[:, 3],
                    x[:, 0] * strength * local[:, 0],
                ]
            ),
        }
        known[FAMILIES[7]] = np.column_stack([known[k] for k in FAMILIES[:7]])
        return {k: (m - _average(panel, m)) * 3 for k, m in known.items()}

    return dict(
        zip(
            HORIZONS, (prepare(values[:, i]) for i in range(len(HORIZONS))), strict=True
        )
    )


def _recipes():
    out = (
        dict(family=f, half_life=window, objective=o, penalty=r, share=q)
        for f, window, o, r, q in product(
            FAMILIES, HORIZONS, OBJECTIVES, RIDGES, SHARES
        )
    )
    return {common.digest(rule)[:16]: rule for rule in out}


def _fit(ready):
    panel, values, guard = ready
    sample = ref._panel(panel.rows.loc[guard].reset_index(drop=True), panel.p[guard])
    matrix = _design(panel, values)
    return {
        (f, window, o, r): scoring._fit(sample, matrix[window][f][guard], o, r)
        for f, window, o, r in product(FAMILIES, HORIZONS, OBJECTIVES, RIDGES)
    }


def _predict(item, recipes, fits):
    panel, values, guard = item
    design = _design(panel, values)
    cached = {}
    for key, rule in recipes.items():
        f, window, objective, ridge, share = (
            rule[x] for x in ("family", "half_life", "objective", "penalty", "share")
        )
        name = f, window, objective, ridge
        if name not in cached:
            cached[name] = panel._balanced(design[window][f] @ fits[name]) - panel.p
        prediction = np.where(guard[:, None], panel.p + share * cached[name], panel.p)
        panel.check(prediction)
        yield key, prediction


def _better(score):
    return all(score["delta"][metric] < -1e-12 for metric in METRICS)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module)): common.file_sha(Path(module))
        for module in (
            __file__,
            v6.__file__,
            v6.v5.__file__,
            risk.__file__,
            scoring.__file__,
        )
    }
    release, periods, coverage, formal = _load(pins)
    recipes = _recipes()
    registration = common.seal(
        {
            "v6_release_sha": release["release_sha"],
            "file_hashes": pins,
            "recipes": recipes,
            "fit_last": FIT_LAST,
            "selection": "2023 H2 only",
            "teacher": TEACHER,
            "morning_formal_sed": formal,
            "lag_days": risk.LAG,
            "same_day_odds_prediction_input": False,
            "mechanisms": "Prior-only completed-run residual distributions, conditional course residual dispersion, alternating outcomes, and field-dependent mixture of habitual execution risk.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    split = periods.pop("2023")
    days = split[0].days
    learn, tune = _subset(split, days <= FIT_LAST), _subset(split, days > FIT_LAST)
    common.require(
        learn[0].days.max() < tune[0].days.min(),
        "HURDLE_DISPERSION_FIT_SELECTION_ORDER",
    )
    scores, predictions = {}, {}
    fits = _fit(learn)

    def evaluate(name, item):
        panel = item[0]
        predictions[name] = dict(_predict(item, recipes, fits))
        scores[name] = {
            k: scoring._score(panel, p, np.ones(len(panel.sizes), bool))
            for k, p in predictions[name].items()
        }

    evaluate("selection", tune)
    fixed = {
        f: min(
            (key for key, r in recipes.items() if r["family"] == f),
            key=lambda key: (scores["selection"][key]["worst_relative"], key),
        )
        for f in FAMILIES
    }
    choice = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "frozen_before_teacher_and_morning": fixed,
            "fit_first": str(learn[0].days.min()),
            "fit_last": str(learn[0].days.max()),
            "selection_first": str(tune[0].days.min()),
            "selection_last": str(tune[0].days.max()),
            "fit_races": len(learn[0].sizes),
            "selection_races": len(tune[0].sizes),
            "coefficients": {
                ":".join(map(str, k)): matrix.tolist() for k, matrix in fits.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", choice)
    periods[FROZEN] = _combine([periods[y] for y in TEACHER])
    common.require(
        tune[0].days.max() < periods[FROZEN][0].days.min(),
        "HURDLE_DISPERSION_EVAL_ORDER",
    )
    for name, item in periods.items():
        evaluate(name, item)

    morning, signals, guard = periods["morning"]
    mutations = {
        k: float(i + 300)
        for i, k in enumerate(
            (
                "win_odds",
                "win_price",
                "odds10_win",
                "place_odds",
                "place_low",
                "place_high",
                "place_price_low",
                "place_price_high",
                "odds10_place_low",
                "odds10_place_high",
                "jra_win_odds",
                "jra_place_odds_low",
                "jra_place_odds_high",
            )
        )
    }
    mutant = ref._panel(morning.rows.assign(**mutations), morning.p)
    for key, p in _predict((mutant, signals, guard), recipes, fits):
        np.testing.assert_array_equal(p, predictions["morning"][key])

    teacher_pass = {k for k, score in scores[FROZEN].items() if _better(score)}
    morning_pass = {k for k, score in scores["morning"].items() if _better(score)}
    overlap = teacher_pass & morning_pass
    shortlist = sorted(
        overlap
        | set(fixed.values())
        | set(
            sorted(teacher_pass, key=lambda k: scores[FROZEN][k]["worst_relative"])[
                :LIMIT
            ]
        )
    )
    details = {
        k: {
            name: scoring._score(
                item[0],
                predictions[name][k],
                np.ones(len(item[0].sizes), bool),
                detail=True,
            )
            for name, item in periods.items()
        }
        for k in shortlist
    }
    vectors = [
        prior.archive._vectors(
            periods[n][0], {key: predictions[n][key] for key in shortlist}, "v6", n
        ).rename(columns={f"v4_{head}": f"v6_{head}" for head in HEADS})
        for n in (*TEACHER, "2026", "morning")
    ]
    result = store.write_parquet(
        "predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "v6_release_sha": release["release_sha"],
                "registration_sha": registration["registration_sha"],
                "selection_sha": choice["selection_sha"],
                "predictions_sha": common.file_sha(result),
                "evaluated_count": len(recipes),
                "frozen_candidates": fixed,
                "cohorts": coverage,
                "teacher_all_three": len(teacher_pass),
                "morning_all_three": len(morning_pass),
                "both_after_scoring": sorted(overlap),
                "both_frozen": sorted(overlap & set(fixed.values())),
                "scores": scores,
                "detailed": details,
                "same_day_odds_prediction_input": False,
                "odds_mutation_bitwise": True,
                "saved_morning_exact_v6": True,
                "limitations": [
                    "2023 v6 baseline is reconstructed; 2024–25 uses signed historic recipes. Saved morning baseline is the installed release.",
                    "Only six saved morning races on five days and all were used in earlier studies, so the holdout is reused.",
                    "The challenger is fit only on 2023 H1, and historical fractional finish ranks use only JRDB outcomes known by D-7.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
