"""Fit and screen 100 dirt probability models on the entire three-year cohort."""

from __future__ import annotations

from datetime import date, timedelta
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_three_year_inputs as source

flat, c, base = source.flat, source.c, source.campaign
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = source.OUT.with_name("stable-dirt-three-year-rounds-20261204-v1")
METRICS = ("winner_nll", "top2_brier", "place_brier")
GROUPS = {
    "quick_late_recent": (
        "form_last3f_frac_last",
        "form_finish_gain_frac_last",
        "form_time_gap_km_last",
    ),
    "clock_form_disagreement": (
        "form_time_gap_km_mean3",
        "previous_top3_rate_last3_observed",
        "relative_idm_rank",
    ),
    "gate_and_front_position": (
        "frame",
        "form_early_pos_frac_last",
        "early_fast_share",
    ),
    "gate_and_opposition": (
        "frame",
        "relative_idm_gap",
        "past_field_clock_spread_300d",
    ),
    "speed_and_weight": (
        "carried_weight",
        "form_time_gap_km_mean3",
        "early_late_balance",
    ),
    "stamina_on_stretch": (
        "form_last_distance_gap",
        "form_last3f_frac_mean3",
        "finish_gain_vs_field",
    ),
    "distance_and_pressure": (
        "form_last_distance_gap",
        "early_pressure",
        "relative_late_rank",
    ),
    "stable_workout_disagreement": (
        "cyb_finish_index",
        "workout_rank",
        "form_finish_frac_last",
    ),
    "workout_after_layoff": (
        "cha_workout_days_ago",
        "previous_days_ago",
        "workout_relative_finish",
    ),
    "race_rhythm_consistency": (
        "form_early_pos_frac_mean3",
        "form_finish_gain_frac_mean3",
        "form_finish_frac_mean3",
    ),
    "field_style_mix": (
        "early_observed_share",
        "early_fast_share",
        "finish_gain_vs_field",
    ),
    "seasonal_experience": ("age", "form_surface_starts", "form_surface_top3_mean3"),
    "switch_against_installed": (
        "form_last_same_surface",
        "idm_vs_field",
        "relative_last_clock_rank",
    ),
    "switch_and_past_place": (
        "form_last_same_surface",
        "past_final_place_mean3",
        "form_last_distance_gap",
    ),
    "recent_position_variance": (
        "form_early_pos_frac_last",
        "form_early_pos_frac_mean3",
        "early_pressure",
    ),
    "firm_previous_placing": (
        "form_finish_frac_last",
        "relative_last_clock_rank",
        "relative_late_rank",
    ),
    "fade_when_pressured": (
        "form_first3f_frac_mean3",
        "form_finish_gain_frac_last",
        "early_pressure",
    ),
    "lightly_raced_workouts": (
        "form_surface_starts",
        "cyb_workout_index",
        "workout_available_share",
    ),
    "relative_race_class": (
        "relative_idm_spread",
        "past_relative_clock_rank_300d",
        "form_surface_top3_mean3",
    ),
    "archived_price_drift": (
        "past_win_move_mean3",
        "past_place_move_last",
        "past_final_place_mean3",
    ),
}
FITS = (
    "ordinal_nonlinear",
    "joint_probability_error",
    "placing_boundary",
    "class_interactions",
    "changing_form_weight",
)
ROUNDS = tuple(product(GROUPS, FITS))


class Cohort:
    def __init__(self, rows):
        self.rows = flat._order(rows)
        self.sizes = flat.refinement.odds.sizes_from_ids(self.rows.race_id.to_numpy())
        self.starts = np.r_[0, self.sizes.cumsum()[:-1]]
        self.races = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.rows_by_size = {
            size: self.starts[self.sizes == size, None] + np.arange(size)
            for size in np.unique(self.sizes)
        }
        self.win = self.rows.win.to_numpy(bool)
        self.top2 = self.rows.top2.to_numpy(bool)
        self.top3 = self.rows.top3.to_numpy(bool)
        self.place = self.rows.place.to_numpy(bool, na_value=False)
        self.paid = self.rows.place_training_eligible.to_numpy(bool)
        paid_depth = np.logical_or.reduceat(
            self.paid & self.place & ~self.top2, self.starts
        )
        is_three = paid_depth | (
            ~np.logical_or.reduceat(self.paid & (self.place != self.top3), self.starts)
            & (self.sizes >= 8)
        )
        self.depth = np.repeat(1 + is_three, self.sizes)
        self.p = self.rows[HEADS].to_numpy(float)
        self.days = self.rows.race_date.to_numpy()[self.starts]
        self.anchor = np.where(
            self.rows.race_date.str[5:7].lt("07"),
            self.rows.race_date.str[:4] + "-01-01",
            self.rows.race_date.str[:4] + "-07-01",
        )
        self.true = np.column_stack((self.win, self.top2, self.top3))
        self.true = self.true / np.maximum(
            1,
            np.add.reduceat(self.true, self.starts, axis=0)[self.races]
            / np.arange(1, 4),
        )
        self.indices = np.arange(len(self.rows))
        flat.p.Panel.check(self, self.p)

    def design(self):
        features = {name for signals in GROUPS.values() for name in signals}
        result = {}
        for feature in sorted(features):
            raw = pd.to_numeric(self.rows[feature], errors="coerce")
            races = raw.groupby(self.races, sort=False)
            rank = races.rank(pct=True).to_numpy(float)
            number = raw.to_numpy(float, na_value=np.nan)
            center = races.transform("median").to_numpy(float, na_value=np.nan)
            spread = races.transform("std").to_numpy(float, na_value=np.nan)
            result[feature] = np.column_stack(
                (
                    np.nan_to_num(2 * rank - 1),
                    np.nan_to_num(
                        np.clip((number - center) / np.maximum(spread, 1e-9), -1, 1)
                    ),
                    ~np.isfinite(number),
                )
            )
        return result

    def measure(self, prob):
        wins = np.add.reduceat(prob[:, 0] * self.win, self.starts)
        top2 = (prob[:, 1] - self.top2) ** 2
        place = (prob[self.indices, self.depth] - self.place) ** 2
        events = np.column_stack(
            (
                -np.log(wins.clip(min=1e-14)),
                np.add.reduceat(top2, self.starts),
                np.add.reduceat(np.where(self.paid, place, 0), self.starts),
            )
        )
        sizes = np.column_stack(
            (
                np.ones_like(self.sizes),
                self.sizes,
                np.add.reduceat(self.paid.astype(int), self.starts),
            )
        )
        return events, sizes

    def transform(self, parent, shifts):
        stage = SimpleNamespace(
            p=parent, mass=base._mass(parent), rows_by_size=self.rows_by_size
        )
        candidate = flat.p.Panel._balanced(stage, np.clip(shifts, -0.32, 0.32))
        flat.p.Panel.check(self, candidate)
        return candidate


def _matrix(rows, data, names, method):
    x = np.column_stack([data[name][:, :2] for name in names])
    ranks = x[:, ::2]
    if method == "ordinal_nonlinear":
        x = np.column_stack(
            (x, *(ranks[:, i] * ranks[:, j] for i, j in ((0, 1), (0, 2), (1, 2))))
        )
    if method == "class_interactions":
        distance = np.tanh((rows.distance.to_numpy(float) - 1500) / 300)
        season = np.cos((rows.race_date.str[5:7].astype(int) - 1) * np.pi / 6)
        x = np.column_stack(
            (x, x * distance[:, None], ranks * season.to_numpy()[:, None])
        )
    if method == "changing_form_weight":
        x = np.column_stack((x, *(data[name][:, 2] for name in names)))
    return x


def _fit(cohort, design, reference, method, anchor):
    cutoff = (date.fromisoformat(anchor) - timedelta(days=8)).isoformat()
    mask = cohort.rows.race_date.le(cutoff).to_numpy()
    x = design[mask]
    p = reference[mask]
    error = cohort.true[mask] - p
    weight = np.ones(len(x))
    if method == "changing_form_weight":
        age = np.datetime64(cutoff) - cohort.rows.race_date[mask].to_numpy(
            "datetime64[D]"
        )
        weight = np.exp2(-age.astype(float) / 420)
    c.require(len(weight) > 1000, "DIRT_ROUND_NOT_ENOUGH_PRIOR_RUNNERS")
    output = np.zeros((x.shape[1], 4))
    for head in range(3):
        variance = p[:, head] * (1 - p[:, head])
        w = weight.copy()
        if method == "joint_probability_error":
            w *= np.maximum(variance, 0.05)
        if method == "placing_boundary" and head > 0:
            w *= np.where(cohort.depth[mask] == head, 1.0, 0.15)
        if method == "class_interactions":
            w *= 0.5 + 2 * variance
        lhs = x.T @ (x * (w * variance)[:, None]) + (0.018 * w.sum()) * np.eye(
            x.shape[1]
        )
        output[:, : head + 1] += (
            np.linalg.solve(lhs, x.T @ (w * error[:, head]))[:, None] / 2
        )
    return output


def _compare(cohort, before, after):
    reference, size = cohort.measure(before)
    competing, _ = cohort.measure(after)
    result = {}
    for name in ("2023", "2024", "2025", "2026", "all"):
        mask = (
            np.char.startswith(cohort.days.astype(str), name)
            if name != "all"
            else slice(None)
        )
        if name != "all" and not mask.any():
            continue
        delta = (competing[mask] - reference[mask]).sum(axis=0) / size[mask].sum(axis=0)
        result[name] = dict(zip(METRICS, delta.tolist(), strict=True))
    return result


@threadpool_limits.wrap(limits=1)
def run():
    pins = {}
    historical = flat.production._doc(source.OUT / "report.json", "report_sha", pins)
    full = flat.production._table(
        source.OUT / "historical.parquet", historical["historical_prediction_sha"], pins
    )
    existing = flat.production._doc(base.inputs.OUT / "report.json", "report_sha", pins)

    def existing_frame(role):
        return flat.production._table(
            base.inputs.OUT / f"{role}.parquet",
            existing["predictions_sha"][f"{role}.parquet"],
            pins,
        )

    prior = existing_frame("development")
    morning = Cohort(existing_frame("morning"))
    reserve = Cohort(existing_frame("reserve"))
    warmup = existing_frame("warmup")
    prior = prior.loc[prior.race_date.lt(source.universe.START.isoformat())]
    replay = Cohort(pd.concat((warmup, prior, full), ignore_index=True))
    final = Cohort(full)
    store = ArtifactStore(OUT)
    registration = c.seal(
        {
            "files": pins,
            "all_races": historical["historical_races"],
            "features": GROUPS,
            "rounds": ROUNDS,
            "inputs_include_same_day_actual_odds": False,
            "working_selection_years": ["2024", "2025"],
            "adoption_evidence_basis": [
                "2019 warmup",
                "2020–21 locked confirmation",
                "reused saved morning",
            ],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    parent, working, am_parent = final.p.copy(), replay.p.copy(), morning.p.copy()
    replay_design, final_design, morning_design = (
        replay.design(),
        final.design(),
        morning.design(),
    )
    records, chain = [], []
    for index, (hypothesis, method) in enumerate(ROUNDS, 1):
        keys = GROUPS[hypothesis]
        x = _matrix(replay.rows, replay_design, keys, method)
        xt = _matrix(final.rows, final_design, keys, method)
        xs = _matrix(morning.rows, morning_design, keys, method)
        shift, history_shift = (
            np.zeros((len(final.rows), 4)),
            np.zeros((len(replay.rows), 4)),
        )
        fits = {}
        for anchor in sorted(set(final.anchor)):
            weights = _fit(replay, x, working, method, anchor)
            fits[anchor] = weights.tolist()
            live, history = final.anchor == anchor, replay.anchor == anchor
            shift[live] = xt[live] @ weights
            history_shift[history] = x[history] @ weights
        am_shift = xs @ np.array(fits["2026-07-01"])
        raw, am_raw = (
            final.transform(parent, shift),
            morning.transform(am_parent, am_shift),
        )
        candidate = (parent + raw) / 2
        am_candidate = (am_parent + am_raw) / 2
        delta = _compare(final, parent, candidate)
        am_delta = _compare(morning, am_parent, am_candidate)["all"]
        accept = all(
            v < 0 for slice_ in ("2024", "2025") for v in delta[slice_].values()
        )
        if accept:
            updated = (working + replay.transform(working, history_shift)) / 2
            working, parent, am_parent = updated, candidate, am_candidate
            chain.append(index)
        record = {
            "round": index,
            "parent_round": chain[-2 if accept else -1]
            if len(chain) > int(accept)
            else None,
            "hypothesis": hypothesis,
            "method": method,
            "fits": fits,
            "delta_vs_working_parent": delta,
            "saved_morning_delta": am_delta,
            "working_acceptance": accept,
        }
        store.write_json(f"rounds/{index:03d}.json", c.seal(record, "round_sha"))
        records.append(record["working_acceptance"])
        print(f"dirt {index}/100 races={len(final.sizes)} working={accept}", flush=True)
    final_delta = _compare(final, final.p, parent)
    morning_delta = _compare(morning, morning.p, am_parent)["all"]
    confirmation = reserve.p.copy()
    if chain:
        early = Cohort(warmup)
        early_features, reserved_features = early.design(), reserve.design()
        for step in chain:
            hypothesis, method = ROUNDS[step - 1]
            keys = GROUPS[hypothesis]
            x = _matrix(early.rows, early_features, keys, method)
            xt = _matrix(reserve.rows, reserved_features, keys, method)
            shifts = np.zeros((len(reserve.rows), 4))
            for anchor in sorted(set(reserve.anchor)):
                fitted = _fit(early, x, early.p, method, anchor)
                mask = reserve.anchor == anchor
                shifts[mask] = xt[mask] @ fitted
            confirmation = (confirmation + reserve.transform(confirmation, shifts)) / 2
    reserve_delta = _compare(reserve, reserve.p, confirmation)["all"]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "completed_rounds": len(records),
                "races": len(final.sizes),
                "saved_morning_races": len(morning.sizes),
                "working_chain": chain,
                "final_delta_vs_adopted": final_delta,
                "saved_morning_delta_vs_adopted": morning_delta,
                "fixed_2020_21_delta_vs_adopted": reserve_delta,
                "fixed_2020_21_races": len(reserve.sizes),
                "qualified_for_same_correction_verification": bool(chain)
                and all(
                    v < 0
                    for result in (final_delta["2026"], reserve_delta, morning_delta)
                    for v in result.values()
                ),
                "same_correction_live_holdout_available": False,
                "production_activation": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
