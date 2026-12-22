"""Run the second batch's fixed dirt training-objective experiments."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_goal_batch100_dirt as previous


c, flat, engine, replay, peer = previous.c, previous.flat, previous.engine, previous.replay, previous.peer
latest, v24, fitting = engine.latest, engine.v24, engine.fitting
KEYS, LABELS, HEADS, CONTROL = engine.KEYS, engine.LABELS, engine.HEADS, engine.CONTROL
train, ranker = v24.retained.train, flat.refinement.rank
margin, adopted = peer.parent.margin, peer.parent.adopted
OUT = previous.OUT.parent.with_name("stable-goal-batch100-round2-20261205-v1") / "dirt"

COHORTS = {
    "compact_recent_ramp": "Emphasize progressively recent dirt races with a compact 3-year ramp over a retained old-history floor.",
    "dual_history_horizon": "Combine short and long exponential decay so current condition changes retain a long historical anchor.",
    "same_halfyear_meetings": "Give modest priority to past meetings in the calendar half served by this vintage.",
    "same_season_circular_kernel": "Match gradual calendar season around the midpoint of the forecast half-year.",
    "equalize_dense_meeting_days": "Diminish sample dominance of days with unusually many dirt races.",
    "balance_track_quarter": "Balance scarce venue-quarter configurations gently within each venue.",
    "balance_venue_distance": "Balance uncommon distances within a venue without discarding its common races.",
    "balance_dirt_class": "Reduce concentration in frequent dirt class codes while retaining rank information from all classes.",
    "balance_field_depth": "Give less frequent field-size categories a modest representation increase.",
    "early_career_context": "Give more learning weight to fields dominated by horses with few signed past dirt starts.",
    "mixed_surface_transition_fit": "Weight mixed fields where dirt returners race against horses continuing on dirt.",
    "coach_on_complete_clocks": "Prefer prior results whose first four have complete valid clocks and no result irregularities.",
}
STAGES = {
    "active_opponent_normalization": "Balance conditional PL phases by the square root of active risk-set size.",
    "official_top2_paid_focus": "In certified two-paid races, shift some weight from third to second in the original loss.",
    "official_top3_paid_focus": "In certified three-paid races, shift some weight from second to third.",
    "tight_first_rank_alternative_depth": "Transfer part of first-stage supervision to the later phases for officially close finishes.",
    "tight_top2_alternative_depth": "Move some weight off the uncertain second-place ordering across a small second-to-third clock gap.",
    "tight_paid_boundary_robustness": "Shift loss from the official paid cutoff stage if the nearest non-paid finisher has nearly the same valid clock.",
    "regulated_stewards_field": "Shift supervision away from later ordinal stages when a non-podium runner has an irregular classified result.",
    "full_card_reference_uncertainty": "Reduce first-stage weight when authentic card IDM is present for most runners but tightly clustered.",
}
PAIRS = {
    "winner_runnerup_only": "Augment PL with a direct winner-versus-runner-up comparison.",
    "runnerup_third_boundary": "Teach a direct second-versus-third ordering difference alongside PL.",
    "third_fourth_boundary": "Teach the actual third-versus-fourth difference only where fourth is unique.",
    "certified_paid_cutoff_neighbors": "Compare the last official paid finisher against the first non-paid finisher directly.",
    "winner_against_first_nonpaid": "Compare the win target against the closest official non-paid opponent.",
    "all_paid_unpaid_discrimination": "Average all official paid-versus-unpaid ranking pairs within a certified race.",
    "podium_order_comparisons": "Use the three pair comparisons within the actual podium alongside PL.",
    "steward_clean_clock_pair_strength": "Use adjacent ordinal pairs only with valid clocks and weight the pairs by the measured time difference.",
}
OTHER = {
    "brier_first_phase": "Add an exact conditional probability Brier gradient to the first PL phase.",
    "brier_paid_phase": "Add a conditional Brier gradient at the certified paid boundary phase.",
    "brier_all_podium_phases": "Add the proper conditional Brier gradient in each of the three PL phases.",
    "equal_clock_first_pair": "Relax the winner target toward the uniquely ranked runner-up when their valid clocks are recorded equal.",
    "equal_clock_paid_pair": "Relax official paid-edge supervision across the tied recorded clock at the paid boundary.",
    "omit_retirement_from_risk": "Learn ordinal finish competition among finishers by omitting documented nonfinishers from the risk sets where the podium remains valid.",
}
TRIALS = {
    name: {"family": family, "hypothesis": note}
    for family, choices in (("cohort", COHORTS), ("stage", STAGES), ("pair", PAIRS), ("loss", OTHER))
    for name, note in choices.items()
}
HESSIAN_FLOOR = ranker.race.PROFILE["hessian_floor"]


def _label_source(pins):
    feature = flat.SOURCE / "features.parquet"
    origin = flat.production._doc(feature.with_name("registration.json"), "registration_sha", pins)
    path = flat._checked_file(feature, origin["sources"][str(feature)], pins)
    cert = pd.read_parquet(
        path, columns=[*KEYS, "place", "place_training_eligible", "finish_order"]
    ).rename(columns={"place": "paid_event", "finish_order": "signed_rank"})
    c.require(not cert.duplicated(KEYS).any(), "DIRT_OBJECTIVE_BATCH_PAID_KEY_DUPLICATES")
    folder = flat.refinement.RELEASE
    release = flat.production._doc(folder / "manifest.json", "release_sha", pins)
    flat._checked_file(folder / "form.parquet", release["files"]["form.parquet"], pins)
    return cert


def _limited_balance(*keys):
    counts = pd.DataFrame({str(i): field for i, field in enumerate(keys)})
    counts["size"] = 1
    freq = counts.groupby(list(counts.columns[:-1]), dropna=False)["size"].transform("sum").to_numpy(float)
    return np.clip(np.sqrt((np.median(freq) + 8) / (freq + 8)), .65, 1.45)


class FitInput:
    """Freeze the roster geometry and labels once per training vintage."""

    def __init__(self, fitted, tune, contract, cert, pins, anchor):
        self.rows = fitted
        self.anchor = anchor
        self.ranks, self.sizes, self.starts, self.phases = ranker._stage_layout(fitted)
        self.group = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.field = fitted.iloc[self.starts].reset_index(drop=True)
        self.dirt = self.field.track_code.eq(2).to_numpy(bool)
        teacher = margin._join_teacher(fitted, pins)
        self.margin = margin._targets(teacher, self.sizes, self.starts, self.phases,
                                      margin.ARMS[adopted.MARGIN])
        self.ordinal = tuple((risk, label, 1 / 3) for risk, label in self.phases)
        self.standard = {
            adopted.CONTROL: flat.refinement._weighted_objective(
                fitted, "reference_residual", None, anchor.year
            )[1],
            adopted.MARGIN: margin._objective(teacher, margin.ARMS[adopted.MARGIN])[1],
        }
        data = fitted[[*KEYS, "finish_order"]].merge(cert, on=KEYS, how="left", validate="one_to_one")
        pd.testing.assert_frame_equal(data[KEYS], fitted[KEYS], check_exact=True, check_dtype=False)
        rank_agrees = data.signed_rank.eq(data.finish_order).fillna(False).to_numpy(bool)
        certified = data.place_training_eligible.eq(True).fillna(False).to_numpy(bool) & rank_agrees
        self.paid_mask = data.paid_event.eq(True).fillna(False).to_numpy(bool)
        official = self.dirt & np.logical_and.reduceat(certified, self.starts)
        depths = np.add.reduceat(self.paid_mask, self.starts)
        finish = fitted.finish_order.to_numpy(float, na_value=np.nan)
        self.paid_depth = np.where(
            official & np.isin(depths, [2, 3]) &
            np.logical_and.reduceat(self.paid_mask == (finish <= depths[self.group]), self.starts),
            depths, 0,
        )
        self.positions = {
            k: np.where(np.add.reduceat(finish == k, self.starts) == 1,
                        np.maximum.reduceat(np.where(finish == k, np.arange(len(finish)), -1), self.starts), -1)
            for k in (1, 2, 3, 4)
        }
        self.finish = finish
        self.incident = teacher.training_result_incident.to_numpy(float, na_value=np.nan)
        self.clock = teacher.training_finish_seconds.to_numpy(float, na_value=np.nan)
        self.valid_clock = (np.isfinite(self.clock) & np.isin(self.incident, (0, 1, 2))
                            & (self.clock * 1000 / fitted.distance.to_numpy(float) >= 44)
                            & (self.clock * 1000 / fitted.distance.to_numpy(float) <= 96))
        self.day = pd.to_datetime(self.field.race_date)
        self.cohort = self._cohorts()
        self.stage = self._stages()
        self.numeric, self.categorical = contract["numeric"], contract["categorical"]
        maps, records = train.category_maps(fitted, self.categorical)
        self.spec = {"numeric": self.numeric, "categorical": self.categorical, "cat_maps": maps,
                     "observed_categories": records, "reference_offset": .65}
        self.params = {**ranker.PARAMS, **{k: contract["recipe"][k] for k in
                       ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")}}
        self.iterations = contract["recipe"]["trees"]
        self.tune = tune
        self.validation = train.design_matrix(tune, self.spec)
        self.validation_offset = flat.refinement._offset(tune)
        self.dataset = lgb.Dataset(
            np.asfortranarray(train.design_matrix(fitted, self.spec)), label=self.ranks,
            init_score=flat.refinement._offset(fitted), feature_name=self.numeric + self.categorical,
            categorical_feature=self.categorical,
        )

    def _mean_by_race(self, values):
        return np.add.reduceat(values, self.starts) / self.sizes

    def _gap(self, first, second):
        a, b = self.positions[first], self.positions[second]
        good = (a >= 0) & (b >= 0) & self.valid_clock[a] & self.valid_clock[b]
        return np.where(good, self.clock[b] - self.clock[a], np.nan)

    def _cohorts(self):
        age = (pd.Timestamp(self.anchor) - self.day).dt.days.to_numpy(float) / 365.25
        midpoint = (pd.Timestamp(self.anchor) + pd.Timedelta(days=91)).dayofyear
        season = self.day.dt.dayofyear.to_numpy()
        distance = self.field.distance.to_numpy(float)
        band = np.searchsorted([1400, 1800], distance)
        venue = self.field.venue_code.to_numpy()
        days = self.day.map(self.day[self.dirt].value_counts()).fillna(1).to_numpy(float)
        dirt_starts = self.rows.form_surface_starts.to_numpy(float, na_value=np.nan)
        continuing = self.rows.form_last_same_surface.to_numpy(float, na_value=np.nan)
        novice = self._mean_by_race(np.isfinite(dirt_starts) & (dirt_starts <= 2))
        switches = self._mean_by_race(continuing == 0)
        mixed = switches * self._mean_by_race(continuing == 1)
        verified = np.logical_and.reduce([(
            self.positions[i] >= 0
        ) & self.valid_clock[self.positions[i]] for i in (1, 2, 3, 4)])
        return {
            "compact_recent_ramp": .55 + .75 * np.maximum(0, 1 - age / 3),
            "dual_history_horizon": .55 + .75 * (.60 * np.exp2(-age / .8) + .40 * np.exp2(-age / 7)),
            "same_halfyear_meetings": np.where(self.day.dt.month.le(6).to_numpy() == (self.anchor.month == 1), 1.23, .88),
            "same_season_circular_kernel": 1 + .18 * np.cos((season - midpoint) * (2 * np.pi / 365.25)),
            "equalize_dense_meeting_days": np.clip(np.sqrt(np.median(days[self.dirt]) / days), .65, 1.45),
            "balance_track_quarter": _limited_balance(venue, self.day.dt.quarter, self.field.track_code),
            "balance_venue_distance": _limited_balance(venue, band, self.field.track_code),
            "balance_dirt_class": _limited_balance(self.field.joken_code, self.field.track_code),
            "balance_field_depth": _limited_balance(np.searchsorted([8, 12, 16], self.sizes), self.field.track_code),
            "early_career_context": 1 + .35 * novice,
            "mixed_surface_transition_fit": 1 + .90 * mixed,
            "coach_on_complete_clocks": np.where(verified, 1.16, .77),
        }

    def _stages(self):
        n = len(self.starts)
        scale = np.ones((3, n))
        exposure = (self.sizes[None, :] - np.arange(3)[:, None]) ** -.5
        exposure /= exposure.mean(axis=0)
        one, two, three = (self._gap(1, 2), self._gap(2, 3), self._gap(3, 4))
        edge = np.where(self.paid_depth == 2, two, three)
        idm = self.rows.idm.to_numpy(float, na_value=np.nan)
        known = np.isfinite(idm)
        average = self._mean_by_race(np.nan_to_num(idm))
        power = self._mean_by_race(np.square(np.nan_to_num(idm)))
        spread = np.sqrt(np.maximum(power - average ** 2, 0))
        conditions = {
            "official_top2_paid_focus": (self.paid_depth == 2, (1, 1.23, .77)),
            "official_top3_paid_focus": (self.paid_depth == 3, (1, .88, 1.12)),
            "tight_first_rank_alternative_depth": ((one >= 0) & (one <= .12), (.68, 1.16, 1.16)),
            "tight_top2_alternative_depth": ((two >= 0) & (two <= .12), (1.15, .70, 1.15)),
            "regulated_stewards_field": (
                np.logical_or.reduceat(np.isin(self.incident, (4, 5, 6)) & (self.ranks >= 4), self.starts),
                (1.24, .93, .83),
            ),
            "full_card_reference_uncertainty": ((self._mean_by_race(known) == 1) & (spread < 4.5), (.78, 1.11, 1.11)),
        }
        result = {"active_opponent_normalization": exposure}
        for name, (mask, weights) in conditions.items():
            result[name] = np.where(mask, np.asarray(weights)[:, None], scale)
        for depth in (2, 3):
            close = (self.paid_depth == depth) & (edge >= 0) & (edge <= .12)
            targets = np.array([1.15, 1.15, 1.15])
            targets[depth - 1] = .70
            scale[:, close] = targets[:, None]
        result["tight_paid_boundary_robustness"] = scale
        return result

    def _pair_lane(self, name):
        edge_a = np.where(self.paid_depth == 2, self.positions[2], self.positions[3])
        edge_b = np.where(self.paid_depth == 2, self.positions[3], self.positions[4])
        edge_a = np.where(self.paid_depth > 0, edge_a, -1)
        edge_b = np.where(self.paid_depth > 0, edge_b, -1)
        levels = self.positions
        endpoints = {
            "winner_runnerup_only": [(levels[1], levels[2])],
            "runnerup_third_boundary": [(levels[2], levels[3])],
            "third_fourth_boundary": [(levels[3], levels[4])],
            "certified_paid_cutoff_neighbors": [(edge_a, edge_b)],
            "winner_against_first_nonpaid": [(levels[1], edge_b)],
            "podium_order_comparisons": [(levels[1], levels[2]), (levels[1], levels[3]), (levels[2], levels[3])],
            "steward_clean_clock_pair_strength": [(levels[k], levels[k + 1]) for k in (1, 2, 3)],
        }
        if name == "all_paid_unpaid_discrimination":
            pair_data = []
            for group_index in np.flatnonzero(self.paid_depth):
                start = self.starts[group_index]
                runners = start + np.arange(self.sizes[group_index])
                good = self.paid_mask[runners]
                pair_data.append((np.repeat(runners[good], np.count_nonzero(~good)),
                                  np.tile(runners[~good], np.count_nonzero(good))))
            if not pair_data:
                return np.empty(0, int), np.empty(0, int), np.empty(0), np.zeros(len(self.rows), bool)
            left, right = (np.concatenate(side) for side in zip(*pair_data, strict=True))
        else:
            a, b = (np.concatenate(side) for side in zip(*endpoints[name], strict=True))
            ok = (a >= 0) & (b >= 0) & self.dirt[self.group[a]]
            if name == "steward_clean_clock_pair_strength":
                ok &= self.valid_clock[a] & self.valid_clock[b] & (self.clock[b] >= self.clock[a])
            left, right = a[ok], b[ok]
        ties = self.group[left]
        strength = np.ones(len(left))
        if name == "steward_clean_clock_pair_strength":
            strength = .25 + np.clip((self.clock[right] - self.clock[left]) / .45, 0, 1)
        total = np.bincount(ties, weights=strength, minlength=len(self.starts))
        return left, right, strength / total[ties], (total > 0)[self.group]

    def objective(self, case, role):
        if case == "exact_ordinary_aa":
            return self.standard[role]
        base = self.ordinal if role == adopted.CONTROL else self.margin
        dirt = self.dirt[self.group]
        active = np.broadcast_to(False, (3, len(dirt)))
        scales = np.ones((3, len(dirt)))
        if case in COHORTS:
            weights = self.cohort[case]
            weights = np.where(self.dirt, weights / weights[self.dirt].mean(), 1)
            scales = np.broadcast_to(weights[self.group], (3, len(dirt)))
        if case in STAGES:
            scales = np.where(self.dirt, self.stage[case], 1)[:, self.group]
        lane = self._pair_lane(case) if case in PAIRS else None
        if case == "brier_first_phase":
            active = np.vstack((dirt, np.zeros_like(dirt), np.zeros_like(dirt)))
        if case == "brier_all_podium_phases":
            active = np.broadcast_to(dirt, (3, len(dirt)))
        if case == "brier_paid_phase":
            active = np.array([(self.paid_depth == k)[self.group] for k in (1, 2, 3)])
        phases = []
        for j, (risk, truth, baseline_weight) in enumerate(base):
            if j == 0 and case == "equal_clock_first_pair":
                equivalence = (self._gap(1, 2) == 0) & self.dirt
            elif case == "equal_clock_paid_pair" and j in (1, 2):
                equivalence = (self._gap(j + 1, j + 2) == 0) & (self.paid_depth == j + 1)
            else:
                equivalence = None
            if equivalence is not None:
                truth = truth.astype(float, copy=True)
                truth[self.positions[j + 1][equivalence]] *= .75
                truth[self.positions[j + 2][equivalence]] += .25
            if case == "omit_retirement_from_risk":
                risk = risk & ~(dirt & (self.incident == 3) & (self.ranks == 4))
            phases.append((risk, truth, scales[j] * baseline_weight))

        def loss(scores, data):
            c.require(np.array_equal(data.get_label(), self.ranks), "DIRT_OBJECTIVE_BATCH_RANK_ORDER")
            gradient = np.zeros_like(scores)
            hessian = np.zeros_like(scores)
            for j, (risk, truth, weight) in enumerate(phases):
                prob = ranker._stage_prob(scores, risk, self.sizes, self.starts)
                g = prob - truth
                h = prob * (1 - prob)
                if active[j].any():
                    dot = np.add.reduceat(prob * g, self.starts)
                    squared = np.add.reduceat(prob ** 2, self.starts)
                    g = np.where(active[j], .75 * g + .25 * prob * (g - dot[self.group]), g)
                    h = np.where(active[j], .75 * h + .25 * prob ** 2 * (1 - 2 * prob + squared[self.group]), h)
                gradient += weight * g
                if active[j].any():
                    hessian += np.where(active[j], weight * h, weight * prob * (1 - prob))
                else:
                    hessian += weight * prob * (1 - prob)
            if lane is not None:
                winner, loser, factor, touched = lane
                probability = expit(scores[winner] - scores[loser])
                delta = factor * (probability - 1)
                slope = factor * probability * (1 - probability)
                gradient[touched] *= .85
                hessian[touched] *= .85
                gradient += .15 * (np.bincount(winner, delta, len(scores)) - np.bincount(loser, delta, len(scores)))
                hessian += .15 * np.bincount(winner, slope, len(scores))
                hessian += .15 * np.bincount(loser, slope, len(scores))
            return gradient, np.maximum(hessian, HESSIAN_FLOOR)

        return loss

    def fit(self, case, role):
        model = lgb.train({**self.params, "objective": self.objective(case, role)}, self.dataset,
                          num_boost_round=self.iterations)
        raw = model.predict(self.validation, raw_score=True, num_threads=1)
        spec = {**self.spec, "temperatures": flat.refinement._temperatures(raw + self.validation_offset, self.tune, "stage")}
        return model, spec


def _register(store):
    with TemporaryDirectory(prefix="round2-dirt-") as temp:
        base, registered = replay.prior._register(ArtifactStore(Path(temp)))
    old, context, *_ = registered
    pins = context[-1]
    for source in (__file__, train.__file__, margin.__file__):
        pins[str(Path(source).resolve())] = c.file_sha(source)
    campaign = c.sealed(c.read(OUT.parent / "registration.json"), "campaign_sha")
    c.require(len(TRIALS) == campaign["allocation"]["dirt"], "DIRT_OBJECTIVE_BATCH_CARDINALITY")
    doc = c.seal({
        "campaign_sha": campaign["campaign_sha"],
        "score_scope": base["fixed_period_inclusive_exclusive"],
        "fixed_roster": base["official_roster_sha"],
        "reference": base["unchanged_v24_release"], "dated_v24": base["exact_v24_paired_reference"],
        "fixed_windows": old["chronological_windows"], "trials": TRIALS, "round_order": list(TRIALS),
        "unchanged_experts_and_projection": base["fixed_correction_coefficients"],
        "learning": "Same train/temperature splits, features, tree parameters and blend. Candidate objectives differ on dirt races only. No current target JRA odds. Verified actual historical paid-place certification and official clock labels used strictly in dated fit.",
        "comparison_gate": engine.ASSESSMENT,
        "confirmation": "Replay the unchanged qualifying candidates on full 2021 dated v24 reconstruction, with earlier train/calibration for each vintage. Its scores did not enter definition, screening, or choice of cutoff thresholds for the round-2 candidates.",
        "earlier_scope": "Both modern and 2021 panels have measured other fixed experiments. A latest-calendar screening win alone is not fresh deployment evidence.",
        "pins": dict(pins),
    }, "registration_sha")
    store.write_json("registration.json", doc)
    return doc, registered


def _prepare(store, plan, registered):
    old, context, _, witness, active, turn, exposure = registered
    before, eligible, schedule, foundation, contract, baseline, pins = context
    base, through, learning, target, inherited = latest._inputs(before, eligible, schedule, foundation, pins)
    cert = _label_source(pins)
    cols = [*peer.FEATURES, *v24.retained.v20.NEW, *v24.retained.paired.july.AGE]
    reference = witness["raw"].rename(columns={
        f"{v24.exposure.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS
    })
    key_columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    evidence, fits = {}, {}
    for period in old["chronological_windows"]:
        stamp = period["anchor"]
        earlier, paths = baseline[stamp]
        learn, tune = (
            flat._join(rows, learning, cols)
            for rows in train._split(base, "flat", period, schedule, through)
        )
        c.require(len(learn) == earlier["train_rows"] and len(tune) == earlier["calibration_rows"]
                  and learn.race_date.max() == earlier["train_last"] and tune.race_date.max() == earlier["calibration_last"],
                  "DIRT_OBJECTIVE_BATCH_LEARNING_ROSTER")
        state = FitInput(learn, tune, contract, cert, pins, date.fromisoformat(stamp))
        incumbent = latest._models(paths)
        experts = tuple(latest._models(x[stamp]) for x in (turn, exposure))
        field = fitting._rows_for_fold(target, period)
        pd.testing.assert_frame_equal(
            field.loc[v24.gate.applies(field), KEYS].reset_index(drop=True),
            fitting._rows_for_fold(active, period)[KEYS], check_dtype=False, check_exact=True,
        )
        # Test that reuse of the same compiled LightGBM Dataset preserves the known learner and calibration.
        controls = {role: state.fit("exact_ordinary_aa", role) for role in incumbent}
        for role, (tree, spec) in controls.items():
            old_tree, old_spec = incumbent[role]
            c.require(tree.model_to_string() == old_tree.model_to_string()
                      and spec["temperatures"] == old_spec["temperatures"],
                      "DIRT_OBJECTIVE_BATCH_REUSED_BINARY_DATASET_AA")
        expected = fitting._rows_for_fold(reference, period)
        pd.testing.assert_frame_equal(
            replay._score(field, {CONTROL: controls}, experts)[key_columns], expected[key_columns],
            check_dtype=False, check_exact=True,
        )
        evidence[stamp] = {
            "actual_aa_component_refits": len(controls), "exact_tree_temperature_and_forecasts": True,
            "training_rows": len(learn), "calibration_rows": len(tune),
            "fit_through": learn.race_date.max(), "calibration_through": tune.race_date.max(),
            "training_dirt_fields": int(state.dirt.sum()),
            "certified_two_paid": int(np.count_nonzero(state.paid_depth == 2)),
            "certified_three_paid": int(np.count_nonzero(state.paid_depth == 3)),
        }
        fits[stamp] = state, incumbent, experts, field, expected
        print(stamp, "shared training matrix proved identical to both current fit components", flush=True)
    proof = c.seal({
        "registration_sha": plan["registration_sha"], "dated_matrix_baseline_a_a": evidence,
        "before_any_candidate_scoring": True, "same_route": inherited["target_gate"],
        "source_pins": dict(pins),
    }, "projection_sha")
    store.write_json("source-projection.json", proof)
    return fits, proof


def _round(store, plan, registered, training, proof, name):
    _, context, _, witness, *_ = registered
    _, eligible, *_, pins = context
    pieces, receipts = [], {}
    control_columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    for stamp, (state, control, experts, field, expected) in training.items():
        models = {role: state.fit(name, role) for role in control}
        candidate = {CONTROL: control, name: models}
        scores = replay._score(field, candidate, experts)
        pd.testing.assert_frame_equal(
            scores, replay._score(field.assign(**peer.parent.ODDS_PROBES), candidate, experts), check_exact=True
        )
        pd.testing.assert_frame_equal(scores[control_columns], expected[control_columns],
                                      check_dtype=False, check_exact=True)
        files = peer.parent._weights_files(
            store, stamp, name, {role: ([tree], spec) for role, (tree, spec) in models.items()}
        )
        fit_sha = c.seal({
            "registration_sha": plan["registration_sha"], "arm": name, "anchor": stamp,
            "actual_new_fits": len(models), "training_rows": len(state.rows),
            "models": files, "current_reference_bitwise": True, "market_quote_probe_bitwise": True,
        }, "fit_sha")
        store.write_json(f"fits/{stamp}/{name}/receipt.json", fit_sha)
        receipts[stamp] = fit_sha["fit_sha"]
        pieces.append(scores)
    raw = flat._order(pd.concat(pieces, ignore_index=True))
    arms = (CONTROL, name)
    with patch.multiple(v24.retained.paired, ARMS=arms, CONTROL=CONTROL):
        corrected = v24.retained.paired._correct(raw, pins)
    np.testing.assert_array_equal(
        corrected[[f"{CONTROL}_{head}" for head in HEADS]],
        witness["corrected"][[f"{v24.exposure.CANDIDATE}_{head}" for head in HEADS]],
    )
    results, paths = {}, {}
    for stage, frame in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(frame[KEYS], eligible, check_dtype=False, check_exact=True)
        results[stage] = fitting.measure(frame, reference=CONTROL, arms=arms)
        out = store.write_parquet(f"{name}/{stage}.parquet", frame)
        paths[stage] = c.file_sha(out)
    passed = all(max(result["arms"][name]["delta"].values()) < 0 for result in results.values())
    report = c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": proof["projection_sha"],
        "arm": name, "actual_new_fits": 2 * len(receipts), "receipts": receipts,
        "scores": results, "files": paths, "all_three_improve_before_and_after": passed,
        "raw_and_corrected_reference_exact": True, "same_day_jra_odds_mutation_exact_all_stages": True,
        "production_changed": False,
    }, "report_sha")
    store.write_json(f"{name}/report.json", report)
    return report


@threadpool_limits.wrap(limits=1)
def run(output, register_only, start, through):
    store = ArtifactStore(output.resolve())
    plan, data = _register(store)
    if register_only:
        return store.root / "registration.json"
    training, proof = _prepare(store, plan, data)
    arms = {}
    for number, name in enumerate(plan["round_order"], 1):
        path = store.root / name / "report.json"
        if path.exists():
            existing = c.sealed(c.read(path), "report_sha")
            c.require(existing["registration_sha"] == plan["registration_sha"]
                      and existing["projection_sha"] == proof["projection_sha"],
                      "DIRT_OBJECTIVE_BATCH_RESUME_BASELINE_CHANGED")
            arms[name] = existing
        elif start <= number <= through:
            arms[name] = _round(store, plan, data, training, proof, name)
            print(f"dirt round2 {number}/34 {name}, screen pass={arms[name]['all_three_improve_before_and_after']}", flush=True)
    if len(arms) != len(TRIALS):
        return None
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "projection_sha": proof["projection_sha"],
        "rounds": {name: rec["report_sha"] for name, rec in arms.items()},
        "rounds_complete": len(arms),
        "actual_new_fits": sum(rec["actual_new_fits"] for rec in arms.values()),
        "actual_baseline_a_a_refits": 2 * len(training),
        "screen_pass": [name for name, rec in arms.items() if rec["all_three_improve_before_and_after"]],
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--register-only", action="store_true")
    cli.add_argument("--start", type=int, default=1)
    cli.add_argument("--through", type=int, default=34)
    a = cli.parse_args()
    print(run(a.output, a.register_only, a.start, a.through), flush=True)
