"""Evaluate causal Bradley–Terry form ratings for obstacle forecasts without market inputs."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as replay

ref, v1, common = replay.frozen, replay.baseline, replay.common
FIT_YEARS = (2018, 2019, 2020, 2021, 2022)
OLDER_FIT = (2009, 2010, 2011, 2012, 2013)
OLDER_CHECK = (2015, 2016, 2017)
FAMILIES = ("jump_skill", "strength_of_schedule", "flat_transfer", "limited_exposure")
PROFILES = (
    (.65, 180, 0., True), (.65, 540, 0., True), (1.3, 360, 0., True),
    (.65, 360, .35, True), (.95, 360, .65, True), (.95, 540, .35, True),
    (.95, 360, .35, False), (.95, 360, 0., False),
)
PENALTIES = (.04, .16)
MIXES = (.125, .25, .50, .75)


class Ratings:
    def __init__(self, count):
        self.flat = np.zeros(count)
        self.flat_day = np.zeros(count, dtype=int)
        shape = (len(PROFILES), count)
        self.jump = np.zeros(shape)
        self.jump_day = np.zeros(shape, dtype=int)
        self.jump_count = np.zeros(shape)
        self.rival = np.zeros(shape)
        self.step, self.half_life, self.transfer, self.include_stopped = (
            np.asarray(x)[:, None] for x in zip(*PROFILES, strict=True)
        )

    def copy(self):
        cloned = Ratings(len(self.flat))
        for name in ("flat", "flat_day", "jump", "jump_day", "jump_count", "rival"):
            setattr(cloned, name, getattr(self, name).copy())
        return cloned

    def flat_score(self, ids, day):
        return self.flat[ids] * np.exp2((self.flat_day[ids] - day) / 365.)

    def odds_free_scores(self, ids, day):
        flat = self.flat_score(ids, day)
        exposure = self.jump_count[:, ids]
        decay = np.exp2((self.jump_day[:, ids] - day) / self.half_life)
        skill = self.jump[:, ids] * decay
        prior = self.transfer * flat / (1 + exposure / 3)
        return skill, prior, exposure, flat

    def update(self, ids, ranks, finished, day, track):
        if track != 3:
            ids, ranks = ids[finished], ranks[finished]
            if len(ids) < 2:
                return
            score = self.flat_score(ids, day)
            target = (ranks[:, None] < ranks[None, :]) + .5 * (ranks[:, None] == ranks[None, :])
            change = (target - expit(score[:, None] - score[None, :])).sum(axis=1) / (len(ids) - 1)
            self.flat[ids] = score + .8 * change
            self.flat_day[ids] = day
            return
        skill, prior, n, _ = self.odds_free_scores(ids, day)
        active = self.include_stopped | finished[None, :]
        active &= active.sum(axis=1, keepdims=True) >= 2
        count = active.sum(axis=1, keepdims=True)
        score = skill + prior
        ranks = np.where(finished, ranks, 100.)
        target = (ranks[:, None] < ranks[None, :]) + .5 * (ranks[:, None] == ranks[None, :])
        expected = expit(score[:, :, None] - score[:, None, :])
        divisor = np.maximum(count - 1, 1)
        change = ((target - expected) * active[:, None, :]).sum(axis=2) / divisor
        rivals = ((score * active).sum(axis=1, keepdims=True) - score) / divisor
        self.jump[:, ids] = np.where(active, skill + self.step * change, self.jump[:, ids])
        self.jump_day[:, ids] = np.where(active, day, self.jump_day[:, ids])
        self.rival[:, ids] = np.where(active, np.where(n > 0, .65 * self.rival[:, ids] + .35 * rivals, rivals),
                                     self.rival[:, ids])
        self.jump_count[:, ids] += active

    def features(self, ids, day):
        skill, prior, n, flat = self.odds_free_scores(ids, day)
        value = skill + prior
        recent_rivals = self.rival[:, ids] * np.exp2((self.jump_day[:, ids] - day) / self.half_life)
        return np.stack((value, recent_rivals, skill, n, np.broadcast_to(flat, value.shape)), axis=-1).transpose(1, 0, 2)


def ordinal(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype(int) + 25000


def events(history, indices):
    if history.empty:
        return
    history = history.sort_values(["race_date", "race_id", "horse_number"], kind="stable")
    common.require(not history.duplicated(["race_date", "horse_id"]).any(), "OBSTACLE_RATINGS_RESULT_KEY")
    day = ordinal(history.race_date)
    track = history.track_code.to_numpy(int)
    ids = history.horse_id.map(indices).to_numpy(int)
    ranks = history.finish_order.to_numpy(float)
    completed = history.result_status.eq("finished").to_numpy(bool) & np.isfinite(ranks)
    sizes = v1.ranking.race.sizes_from_ids(history.race_id.to_numpy())
    boundaries = np.r_[0, sizes.cumsum()]
    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        yield day[lo], (ids[lo:hi], ranks[lo:hi], completed[lo:hi], day[lo], track[lo])


def archived_features(rows, history, indices):
    ledger = Ratings(len(indices))
    iterator = iter(events(history, indices))
    pending = next(iterator, None)
    features = np.empty((len(rows), len(PROFILES), 5))
    for stamp, group in rows.groupby("race_date", sort=True):
        day = ordinal([stamp])[0]
        while pending is not None and pending[0] <= day - v1.inputs.LAG_DAYS:
            ledger.update(*pending[1])
            pending = next(iterator, None)
        features[group.index] = ledger.features(group.horse_id.map(indices).to_numpy(int), day)
    while pending is not None:
        ledger.update(*pending[1])
        pending = next(iterator, None)
    return features, ledger


def observed_features(rows, frozen_history, frozen_ledger, indices, dataset):
    output = np.empty((len(rows), len(PROFILES), 5))
    receipts = {}
    for stamp, group in rows.groupby("race_date", sort=True):
        before = dataset["morning_form"][stamp]
        cutoff = datetime.fromisoformat(before["cutoff"])
        day = date.fromisoformat(stamp)
        history, proof = v1.inputs.production_history(v1.ROOT, day, cutoff, frozen_history,
                                                       archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]))
        common.require(proof == before["formal_sed"] and history.race_date.max() <=
                       (pd.Timestamp(day) - pd.Timedelta(days=v1.inputs.LAG_DAYS)).date().isoformat(),
                       "OBSTACLE_RATINGS_MORNING_SOURCE")
        # Every observed race is at least seven days beyond the signed archive boundary.
        common.require(day.toordinal() - v1.inputs.ARCHIVE_END.toordinal() >= v1.inputs.LAG_DAYS,
                       "OBSTACLE_RATINGS_ARCHIVE_BOUNDARY")
        above = history.loc[history.race_date.gt(v1.inputs.ARCHIVE_END.isoformat())]
        ledger = frozen_ledger.copy()
        local_indices = indices | {horse: j for j, horse in enumerate(sorted(set(above.horse_id) - indices.keys()), len(indices))}
        if len(local_indices) > len(indices):
            pad = len(local_indices) - len(indices)
            for name in ("flat", "flat_day", "jump", "jump_day", "jump_count", "rival"):
                value = getattr(ledger, name)
                setattr(ledger, name, np.pad(value, [(0, 0)] * (value.ndim - 1) + [(0, pad)]))
        for _, event in events(above, local_indices):
            ledger.update(*event)
        output[group.index] = ledger.features(group.horse_id.map(indices).to_numpy(int), ordinal([stamp])[0])
        receipts[stamp] = proof
    return output, receipts


def design(panel, ratings, family):
    jump, rivals, hurdle_only, starts, flat = ratings.T
    exposure = starts / (starts + 2)
    strength = np.log(np.maximum(panel.p[:, 0] * panel.sizes[panel.races], 1e-10)).clip(-3, 3)
    bands = {
        "jump_skill": (jump, jump * strength),
        "strength_of_schedule": (jump, rivals, exposure * rivals, rivals * strength),
        "flat_transfer": (hurdle_only, (1 - exposure) * flat, exposure * flat, (1 - exposure) * flat * strength),
        "limited_exposure": (jump, jump * exposure, jump * (1 - exposure) * strength, (1 - exposure) * flat),
    }
    values = np.column_stack(bands[family])
    field = np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None]
    return (values - field[panel.races]).clip(-4, 4)


def pack(items):
    return tuple(np.concatenate([item[i] for item in items]) if i else pd.concat(
        [item[i] for item in items], ignore_index=True) for i in range(3))


def fit(items, cases):
    rows, base, ratings = pack(items)
    panel = ref._panel(rows, base)
    keys = {(case["profile"], case["family"], case["penalty"]) for case in cases}
    weights = 1 / panel.sizes[panel.races]
    return {(i, family, penalty): ref.adjustment._fit(panel, design(panel, ratings[:, i], family), weights, penalty)
            for i, family, penalty in sorted(keys)}


def predict(rows, base, anchor, ratings, fitted, cases):
    design_panel = ref._panel(rows, base)
    anchor_panel = ref._panel(rows, anchor)
    computed = {}
    for key, case in cases.items():
        i, family, penalty = (case[name] for name in ("profile", "family", "penalty"))
        spec = i, family, penalty
        if spec not in computed:
            computed[spec] = anchor_panel._balanced(design(design_panel, ratings[:, i], family) @ fitted[spec])
        p = anchor + case["share"] * (computed[spec] - anchor)
        anchor_panel.check(p)
        yield key, p


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = ref._paths(pins)
    v1._verified_release(v1.ROOT, release)
    previous, anchor_rule, slopes = replay._recipe(pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    hist_path = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(hist_path)] = common.file_sha(hist_path)
    history = pd.read_parquet(hist_path)
    morning = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    morning = morning.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    indices = {horse: i for i, horse in enumerate(pd.unique(pd.concat([history.horse_id, rows.horse_id, morning.horse_id])))}
    configs = [dict(profile=i, family=f, penalty=p, share=s) for i, f, p, s in
               product(range(len(PROFILES)), FAMILIES, PENALTIES, MIXES)]
    cases = {common.digest(case): case for case in configs}
    registration = common.seal({
        "source_pins": pins, "cases": cases, "profiles": PROFILES,
        "profile_columns": ["update_step", "half_life_days", "flat_transfer", "include_nonfinishers"],
        "fit_years": FIT_YEARS, "selection_year": 2023, "holdout": ref.HOLDOUT_YEARS,
        "older_fit_years": OLDER_FIT, "older_holdout": OLDER_CHECK, "current_odds_inputs": [],
        "chronology": "Apply verified prior results only through D−7. Morning clips by actual formal SED receipts; historical grades are reconstructed. 2023 chooses one rule per family against c7. Later and saved observations were also used in previous studies.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    print("Replay JRDB opponents", flush=True)
    all_ratings, frozen_ledger = archived_features(rows, history, indices)

    def annual(year):
        mask = rows.race_date.str[:4].eq(str(year)).to_numpy(bool)
        frame, base, _ = ref._historical(rows, release, evidence, year)
        common.require(frame[v1.KEYS].equals(rows.loc[mask, v1.KEYS].reset_index(drop=True)), "OBSTACLE_RATINGS_KEYS")
        return frame, base, all_ratings[mask]

    def anchor(frame, base, coeff=slopes):
        return replay.apply_frozen_overlay(frame, base, coeff, anchor_rule["share"], anchor_rule["family"])

    fits = fit([annual(y) for y in FIT_YEARS], cases.values())
    dev, base, ratings = annual(2023)
    incumbent = anchor(dev, base)
    layout = v1.labels._fast_layout(dev)
    scores, digests = {}, set()
    for key, p in predict(dev, base, incumbent, ratings, fits, cases):
        scores[key] = v1.labels._scores(p, layout)
        digests.add(p.round(12).tobytes())
    control = v1.labels._scores(incumbent, layout)

    def order(key):
        relative = [scores[key][m] / control[m] - 1 for m in v1.METRICS]
        return max(relative), sum(relative), key

    frozen = {min((k for k, v in cases.items() if v["family"] == family), key=order) for family in FAMILIES}
    choices = {key: cases[key] for key in sorted(frozen)}
    selection = common.seal({"registration_sha": registration["registration_sha"], "selected": choices,
                             "development": scores, "c7": control, "distinct": len(digests)}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"{len(cases)} trials, {len(digests)} distinct, {len(choices)} frozen", flush=True)

    def evaluate(items, coeffs, offset):
        checks = []
        for frame, p, feat in items:
            baseline = anchor(frame, p, offset)
            checks.append((frame, {"v1": p, "c7": baseline}, dict(predict(frame, p, baseline, feat, coeffs, choices))))
        return checks

    def quality(item):
        frame, controls, predictions = item
        return {key: v1._quality(frame, p, controls) for key, p in predictions.items()}

    def summarize(pool):
        return quality((pd.concat([z[0] for z in pool], ignore_index=True),
                        {k: np.concatenate([z[1][k] for z in pool]) for k in ("v1", "c7")},
                        {k: np.concatenate([z[2][k] for z in pool]) for k in choices}))

    holdout = evaluate([annual(y) for y in ref.HOLDOUT_YEARS], fits, slopes)
    for year, item in zip(ref.HOLDOUT_YEARS, holdout, strict=True):
        frame, controls, _ = item
        score = ref._score(ref._panel(frame, controls["v1"]), controls["c7"])
        common.require(score["prediction_sha"] == previous["results"][str(year)]["trials"][anchor_rule["id"]]["prediction_sha"],
                       "OBSTACLE_RATINGS_ANCHOR_CHANGED")
    reports = {str(year): quality(item) for year, item in zip(ref.HOLDOUT_YEARS, holdout, strict=True)}
    reports["pooled"] = summarize(holdout)
    print("Saved morning replay", flush=True)
    ratings, receipts = observed_features(morning, history, frozen_ledger, indices, dataset)
    booster = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    base = v1._probabilities(booster, morning, spec)
    official, supplement = replay._outcomes(dataset, pins)
    rows_morning = morning.merge(official, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(len(rows_morning) == len(morning) == 65 and rows_morning.training_eligible.all(),
                   "OBSTACLE_RATINGS_MORNING_SETTLEMENT")
    [item] = evaluate([(rows_morning, base, ratings)], fits, slopes)
    old_path = ref.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1" / "report.json"
    old = v1._read(old_path, "replay_sha")
    common.require(ref._score(ref._panel(rows_morning, base), item[1]["c7"])["prediction_sha"] ==
                   old["all_six_fields"]["prediction_sha"], "OBSTACLE_RATINGS_MORNING_ANCHOR_CHANGED")
    reports["morning"] = quality(item)

    earlier_fit = [annual(y) for y in OLDER_FIT]
    old_rows, old_p, _ = pack(earlier_fit)
    old_panel = ref._panel(old_rows, old_p)
    previous_slopes = ref.adjustment._fit(old_panel, ref._design(old_panel)[anchor_rule["family"]],
                                          1 / old_panel.sizes[old_panel.races], anchor_rule["penalty"])
    older_fits = fit(earlier_fit, choices.values())
    older = evaluate([annual(y) for y in OLDER_CHECK], older_fits, previous_slopes)
    reports.update({str(year): quality(item) for year, item in zip(OLDER_CHECK, older, strict=True)})
    reports["older_pooled"] = summarize(older)
    changes = {key: {scope: {name: {m: info[key]["metrics"]["candidate"][m] - info[key]["metrics"][name][m]
                                   for m in v1.METRICS} for name in ("v1", "c7")}
                     for scope, info in reports.items()} for key in choices}
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "historical_result_rows": len(history),
        "trials": len(cases), "distinct": len(digests), "morning_settlement_sha": supplement["manifest_sha"],
        "formal_morning_receipts": receipts, "delta": changes, "reports": reports,
        "older_control_refit_on_old_years_only": True,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
